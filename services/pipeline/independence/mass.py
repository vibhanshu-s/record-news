"""Dependence-corrected evidence aggregation.

Retrieval-based verifiers almost universally treat retrieved passages as
conditionally independent evidence given the claim, and aggregate by counting
or by averaging stance. On the open web that assumption fails in two ways:
naturally (one wire report republished by fifty outlets) and adversarially
(manufacturing corroboration is cheap).

**Prior art, stated plainly.** Correcting vote counts for estimated copying is
not new. Dong, Berti-Equille & Srivastava (PVLDB 2009) introduced Bayesian
copy detection between sources and weighted voting by independent sources
(ACCUCOPY); the 2010 follow-up handles transitive and co-copying. Pochampally
et al. (SIGMOD 2014) estimate joint accuracy of correlated source sets.
TruthFinder (KDD 2007) already damped inter-site influence. In IR, "Beyond
Independent Relevance" (SIGIR 2003) and alpha-nDCG (SIGIR 2008) discount
redundant evidence, and MMR ships in every RAG library. The quantity computed
here is the survey-statistics *design effect* (Kish 1965).

**What is actually different.** Structured data fusion detects copying via
*shared errors* over (entity, attribute, value) tuples. That signal does not
exist for free-text passages. What this module attempts is derivation
estimation over unstructured retrieved text, plus two asymmetries the truth
discovery literature never needed because it assumed *benign* copying:

  * ``prior_presence`` -- a domain with no indexed coverage of this entity
    predating the claim contributes a hard-capped fraction of a unit. Aging a
    domain is cheap; aging topic-specific coverage across every entity you
    might later target is not.
  * ``cites_unlocatable_primary`` -- N documents citing N *distinct* primaries,
    none of which resolve to a real artefact, is a farm signature rather than
    independence. It *reduces* mass. Naive clustering reads it as N independent
    sources, which inverts the statistic exactly when it matters.

Both classical and corrected quantities are computed side by side so the
ablation is honest: if `design_effect_neff` performs as well as `evidence_mass`,
the correction adds nothing and should be dropped.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field

from services.pipeline.contracts.types import (
    HIGH_PRECISION_RELATIONS,
    DerivationEdge,
    DerivationRelation,
    EvidenceItem,
    SourceTier,
)

# --------------------------------------------------------------------------
# Tunables. Every one of these is a hypothesis, not a constant; they live in
# configs/thresholds.yaml in deployment and are fitted on the annotated
# derivation gold set, not hand-picked.
# --------------------------------------------------------------------------

SHINGLE_K = 5
NEAR_DUPLICATE_JACCARD = 0.55
QUOTE_MIN_TOKENS = 12
#: Sublinear credit for within-cluster redundancy. Fifty republications of one
#: wire story are weak extra evidence that it was not retracted -- but they are
#: not fifty observations. alpha=0 reproduces strict collapse-to-one.
REDUNDANCY_ALPHA = 0.15
#: A domain with no pre-claim coverage of the entity cannot contribute a full
#: unit no matter how well written it is.
NO_PRIOR_PRESENCE_CAP = 0.35
UNLOCATABLE_PRIMARY_PENALTY = 0.5

TIER_WEIGHT: dict[SourceTier, float] = {
    SourceTier.PRIMARY: 1.0,
    SourceTier.ESTABLISHED: 0.9,
    SourceTier.UNKNOWN: 0.6,
    SourceTier.LOW_TRUST: 0.2,
}

#: Coordinated-inauthentic-evidence trigger. Many apparently independent
#: clusters, none with prior standing on the topic, is a positive detection --
#: not an absence of evidence. Reported rather than silently down-weighted.
COORDINATION_MIN_CLUSTERS = 4
COORDINATION_NO_PRESENCE_FRACTION = 0.8

_ATTRIBUTION_PATTERNS = [
    re.compile(r"according to ([A-Z][\w.&'-]*(?:\s+[A-Z][\w.&'-]*){0,3})"),
    re.compile(r"(?:reported|said|stated|confirmed) by ([A-Z][\w.&'-]*(?:\s+[A-Z][\w.&'-]*){0,3})"),
    re.compile(r"([A-Z][\w.&'-]*(?:\s+[A-Z][\w.&'-]*){0,3})\s+(?:reported|said|told reporters)"),
    re.compile(r"cites?\s+([A-Z][\w.&'-]*(?:\s+[A-Z][\w.&'-]*){0,3})"),
]

_WORD_RE = re.compile(r"\w+", re.UNICODE)


# --------------------------------------------------------------------------
# Text similarity primitives
# --------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def shingles(text: str, k: int = SHINGLE_K) -> set[int]:
    """Hashed word k-grams. Cheap stand-in for MinHash at per-analysis scale.

    At 20-50 passages per analysis, exact Jaccard over hashed shingles is both
    faster and more accurate than a MinHash sketch. The sketch only pays off
    when the precomputed cross-analysis syndication index is built.
    """
    toks = tokenize(text)
    if len(toks) < k:
        return {_h(" ".join(toks))} if toks else set()
    return {_h(" ".join(toks[i : i + k])) for i in range(len(toks) - k + 1)}


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def jaccard(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def longest_common_token_run(a: str, b: str) -> int:
    """Longest verbatim shared token run — the quotation signal.

    Rolling-hash comparison over token n-grams; O(n*m) worst case on token
    counts, which is fine for the passage lengths involved (<1k tokens).
    """
    ta, tb = tokenize(a), tokenize(b)
    if not ta or not tb:
        return 0
    prev = [0] * (len(tb) + 1)
    best = 0
    for i in range(1, len(ta) + 1):
        cur = [0] * (len(tb) + 1)
        ai = ta[i - 1]
        for j in range(1, len(tb) + 1):
            if ai == tb[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def extract_upstream_attribution(text: str) -> set[str]:
    """Sources this passage credits ("according to Reuters")."""
    found: set[str] = set()
    for pat in _ATTRIBUTION_PATTERNS:
        for m in pat.finditer(text):
            name = m.group(1).strip().rstrip(".,;:")
            if len(name) > 2:
                found.add(name.lower())
    return found


# --------------------------------------------------------------------------
# Derivation graph
# --------------------------------------------------------------------------


def build_derivation_graph(
    items: list[EvidenceItem],
    *,
    high_precision_only: bool = True,
) -> list[DerivationEdge]:
    """Estimate derivation relations between retrieved passages.

    ``high_precision_only`` ships the relations we can detect reliably today.
    Edge precision is measured independently against the annotated gold set,
    because an imprecise edge set makes the corrected mass *worse* than the raw
    count -- forged or hallucinated edges are a censorship primitive, collapsing
    two genuinely independent sources into one and forcing an abstention.
    """
    edges: list[DerivationEdge] = []
    if len(items) < 2:
        return edges

    sh = {it.id: shingles(f"{it.title} {it.passage}") for it in items}
    attrib = {it.id: extract_upstream_attribution(it.passage) for it in items}

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]

            sim = jaccard(sh[a.id], sh[b.id])
            if sim >= NEAR_DUPLICATE_JACCARD:
                edges.append(
                    DerivationEdge(a.id, b.id, DerivationRelation.NEAR_DUPLICATE, round(sim, 4))
                )
                continue  # strongest relation; no need to test weaker ones

            run = longest_common_token_run(a.passage, b.passage)
            if run >= QUOTE_MIN_TOKENS:
                conf = min(1.0, run / (QUOTE_MIN_TOKENS * 2))
                edges.append(DerivationEdge(a.id, b.id, DerivationRelation.QUOTES, round(conf, 4)))
                continue

            shared = attrib[a.id] & attrib[b.id]
            if shared:
                edges.append(
                    DerivationEdge(
                        a.id, b.id, DerivationRelation.SHARES_UPSTREAM_SOURCE, min(1.0, len(shared) / 2)
                    )
                )

    if high_precision_only:
        edges = [e for e in edges if e.relation in HIGH_PRECISION_RELATIONS]
    return edges


class _UnionFind:
    __slots__ = ("parent",)

    def __init__(self, ids: list[str]) -> None:
        self.parent = {i: i for i in ids}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_items(
    items: list[EvidenceItem], edges: list[DerivationEdge], *, min_confidence: float = 0.5
) -> list[list[EvidenceItem]]:
    """Collapse the derivation graph into dependence clusters."""
    if not items:
        return []
    by_id = {it.id: it for it in items}
    uf = _UnionFind(list(by_id))
    for e in edges:
        if e.confidence >= min_confidence and e.src in by_id and e.dst in by_id:
            uf.union(e.src, e.dst)

    groups: dict[str, list[EvidenceItem]] = {}
    for it in items:
        groups.setdefault(uf.find(it.id), []).append(it)
    return list(groups.values())


# --------------------------------------------------------------------------
# Mass
# --------------------------------------------------------------------------


def item_quality(item: EvidenceItem) -> float:
    """How much independent mass a single item may contribute, at most."""
    q = TIER_WEIGHT.get(item.source_tier, 0.6)
    if not item.prior_presence:
        q = min(q, NO_PRIOR_PRESENCE_CAP)
    if item.cites_unlocatable_primary:
        q *= UNLOCATABLE_PRIMARY_PENALTY
    return max(0.0, min(1.0, q))


@dataclass(slots=True)
class MassReport:
    """Everything the aggregator and the explanation generator need.

    The counts are user-facing: "6 sites carry this; all 6 trace to one wire
    report" is the single most useful sentence this system can produce, and it
    requires no verdict at all.
    """

    mass: float = 0.0
    raw_count: int = 0
    cluster_count: int = 0
    largest_cluster: int = 0
    design_effect_neff: float = 0.0
    coordinated: bool = False
    no_prior_presence_fraction: float = 0.0
    clusters: list[list[str]] = field(default_factory=list)

    @property
    def collapse_ratio(self) -> float:
        """1.0 = fully independent; near 0 = one source wearing many hats."""
        return self.cluster_count / self.raw_count if self.raw_count else 0.0


def design_effect_neff(clusters: list[list[EvidenceItem]]) -> float:
    """Classical Kish effective sample size: n / (1 + (m-1) * rho).

    The unweighted prior-art baseline, computed alongside the corrected mass so
    the ablation can show whether the correction earns its complexity. Intra-
    cluster correlation is taken as 1.0 (members of a derivation cluster carry
    the same underlying observation), which reduces to "count the clusters" --
    exactly what naive dedup does, and precisely the baseline reviewers ask for.
    """
    n = sum(len(c) for c in clusters)
    if n == 0:
        return 0.0
    m = n / len(clusters)
    return n / (1.0 + (m - 1.0) * 1.0)


def evidence_mass(items: list[EvidenceItem], edges: list[DerivationEdge]) -> MassReport:
    """Dependence-corrected, quality-weighted independent evidence mass."""
    admissible = [it for it in items if it.admissible]
    if not admissible:
        return MassReport()

    clusters = cluster_items(admissible, edges)

    total = 0.0
    for c in clusters:
        qualities = sorted((item_quality(it) for it in c), reverse=True)
        best = qualities[0]
        # Sublinear credit for redundancy within a cluster. Republication is
        # weak evidence of non-retraction, not an independent observation.
        redundancy = REDUNDANCY_ALPHA * math.log1p(len(c) - 1) if len(c) > 1 else 0.0
        total += best * (1.0 + redundancy)

    no_presence = sum(1 for it in admissible if not it.prior_presence)
    frac = no_presence / len(admissible)
    coordinated = (
        len(clusters) >= COORDINATION_MIN_CLUSTERS and frac >= COORDINATION_NO_PRESENCE_FRACTION
    )

    return MassReport(
        mass=round(total, 4),
        raw_count=len(admissible),
        cluster_count=len(clusters),
        largest_cluster=max((len(c) for c in clusters), default=0),
        design_effect_neff=round(design_effect_neff(clusters), 4),
        coordinated=coordinated,
        no_prior_presence_fraction=round(frac, 4),
        clusters=[[it.id for it in c] for c in clusters],
    )


def stance_mass(
    items: list[EvidenceItem], edges: list[DerivationEdge]
) -> dict[str, MassReport]:
    """Mass computed per stance.

    Aggregation needs supporting and refuting mass separately -- a claim with
    mass 4.0 split 2.0/2.0 is a genuine conflict, while 4.0/0.0 is not, and a
    single scalar cannot express the difference.
    """
    from services.pipeline.contracts.types import Stance

    out: dict[str, MassReport] = {}
    for stance in (Stance.SUPPORTS, Stance.REFUTES, Stance.NEUTRAL):
        subset = [it for it in items if it.stance is stance]
        subset_ids = {it.id for it in subset}
        sub_edges = [e for e in edges if e.src in subset_ids and e.dst in subset_ids]
        out[stance.value] = evidence_mass(subset, sub_edges)
    return out
