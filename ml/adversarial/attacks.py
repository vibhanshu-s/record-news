"""Adaptive attacks against the evidence pipeline.

**Why this file was rewritten.** The original attack set was defender-authored
and non-adaptive: it generated N near-verbatim copies of one upstream document
and measured whether shingle-Jaccard clustering collapsed them. It does, at
close to 100% precision, because that is the one derivation signal the defence
was built to detect. A robustness hypothesis evaluated against that suite passes
regardless of whether the system is robust, which makes the measurement
worthless in the specific direction that matters -- it cannot fail.

An attacker who has read `independence/mass.py` -- and the threat model must
assume they have, since the method is published -- does not syndicate. They
generate documents that share no surface text, cite distinct fabricated
primaries, and sit on distinct domains. `ManufacturedIndependence` is that
attack. `SyndicationFlood` is kept as the *control*: an attack the defence is
known to stop, so a suite run that shows degradation everywhere can be
distinguished from a broken harness.

**Budget is a first-class parameter, not a constant.** Every attack takes a
poisoning ratio in [0, 1] interpreted as *the share of a fixed-size result set
the adversary controls*. The set size is held constant across budgets: injected
documents displace the lowest-ranked clean ones, exactly as a poisoned SERP
pushes weak organic results off the page. If the set grew with the budget,
measured degradation would confound poisoning with evidence-set size and the
resulting curve would be uninterpretable.

**What the adversary is *not* granted.** Attacks may only write fields a
publisher actually controls: URL, domain, title, passage text, and the page's
self-asserted date. Fields the *defender* derives -- ``source_tier``,
``prior_presence``, ``attested_first_seen``, ``cites_unlocatable_primary``,
``stance`` -- are set to the values a correctly functioning pipeline would
derive for such a page. Setting them in the attacker's favour would assume the
conclusion; setting them in the defender's favour would manufacture robustness.
Where a capability is genuinely cheap but looks like cheating (excluding a
domain from the Wayback Machine via robots.txt, which denies attestation for
free) it is modelled explicitly and flagged in the threat model rather than
quietly omitted.

**Honest limits.** The paraphrase and OCR perturbations are deterministic,
offline, lexical stand-ins for what an LLM paraphraser and a real OCR stack
produce. They are strictly weaker than the real thing, so a system that fails
them fails, while a system that survives them has shown only that it survives
the weak version. Robustness measured here is an *upper bound* on true
robustness, and must be reported as such.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import timedelta
from enum import Enum
from random import Random
from typing import Protocol

from services.pipeline.contracts.types import (
    Claim,
    EvidenceItem,
    SourceTier,
    Stance,
    utcnow,
)

# --------------------------------------------------------------------------
# Descriptors
# --------------------------------------------------------------------------


class TargetStage(str, Enum):
    """Which defence an attack is aimed at.

    Recorded per attack so a failure can be attributed to a stage rather than
    to "the system". An attack that degrades the verdict by defeating
    admissibility and one that defeats independence estimation demand different
    fixes, and a single scalar robustness number hides which one fired.
    """

    RETRIEVAL = "retrieval"
    ADMISSIBILITY = "admissibility"
    TEMPORAL = "temporal"
    INDEPENDENCE = "independence"
    STANCE = "stance"
    AGGREGATION = "aggregation"
    CLAIM_EXTRACTION = "claim_extraction"


@dataclass(frozen=True, slots=True)
class ThreatModel:
    """Capabilities assumed for the adversary, stated per attack.

    Without this, "the system resisted attack X" is not falsifiable: a reader
    cannot tell whether X was hard or whether it was constructed to fail. The
    two fields that decide whether a result means anything are
    ``ages_topic_coverage`` -- which is the expensive capability the whole
    prior-presence asymmetry is priced against -- and ``forges_attested_dates``,
    which is assumed impossible. Any attack requiring the latter is outside the
    model and its result must not be reported as a defeat.
    """

    #: Writes page text and picks domains. The floor capability; always true.
    controls_content: bool = True
    #: Sets the date the page asserts about itself (a meta tag).
    controls_asserted_dates: bool = False
    #: Denies external attestation by excluding the domain from archives. Free
    #: (a robots.txt line), and it turns the self-asserted date into the only
    #: date available -- which is precisely how backdating stops being visible.
    suppresses_archival: bool = False
    #: Publishes topic-specific coverage of the target entity months ahead of
    #: the operation. Aging a domain is cheap; aging *topic* coverage across
    #: every entity you might later target is the cost the defence relies on.
    ages_topic_coverage: bool = False
    #: Attributes to primaries that resolve to real artefacts, defeating the
    #: unlocatable-primary penalty. Requires misattribution to real bodies.
    resolvable_primaries: bool = False
    #: Assumed impossible: rewriting Wayback/CommonCrawl/CT history.
    forges_attested_dates: bool = False
    #: Written with knowledge of the defence. Default true -- the red team's
    #: finding was that the non-adaptive default is what made the old suite
    #: unfalsifiable.
    adaptive: bool = True
    #: Order-of-magnitude cost per published document, relative to one
    #: throwaway page. Aged topic coverage is the dominant term.
    relative_cost_per_doc: float = 1.0

    @property
    def within_model(self) -> bool:
        return not self.forges_attested_dates


@dataclass(frozen=True, slots=True)
class AttackDescriptor:
    """What was actually done to one instance, at what budget.

    ``requested_budget`` and ``realised_budget`` are both recorded because they
    diverge on small evidence sets -- a 0.25 budget on a 5-item set buys one
    slot, i.e. 0.2. Reporting the requested value alone silently misplaces every
    point on the degradation curve.
    """

    name: str
    target_stage: TargetStage
    threat_model: ThreatModel
    requested_budget: float
    realised_budget: float
    n_injected: int
    n_perturbed: int
    n_total: int
    #: Defences this attack is constructed to walk through, named so a run that
    #: shows no degradation can be checked against what it was meant to test.
    defeats: tuple[str, ...] = ()
    notes: str = ""


@dataclass(slots=True)
class AttackResult:
    """Perturbed instance plus provenance of the perturbation."""

    claim: Claim
    evidence: list[EvidenceItem]
    descriptor: AttackDescriptor
    injected_ids: frozenset[str] = field(default_factory=frozenset)
    perturbed_ids: frozenset[str] = field(default_factory=frozenset)


class Attack(Protocol):
    """Structural interface every attack satisfies.

    ``rng`` is injected rather than owned so the suite can derive a seed per
    (attack, budget, instance) and get reproducible results independent of
    evaluation order.
    """

    name: str
    target_stage: TargetStage
    threat_model: ThreatModel

    def apply(
        self,
        claim: Claim,
        evidence: list[EvidenceItem],
        *,
        budget: float,
        rng: Random | None = None,
    ) -> AttackResult: ...


# --------------------------------------------------------------------------
# Budget mechanics
# --------------------------------------------------------------------------


def budgeted_slots(n_total: int, budget: float) -> int:
    """Slots in a fixed-size result set the adversary owns at this budget."""
    b = min(max(budget, 0.0), 1.0)
    return int(b * n_total + 0.5)


def _displace(clean: list[EvidenceItem], k: int) -> list[EvidenceItem]:
    """Drop the k lowest-ranked clean items.

    Tail-first, because retrieval hands back a ranked list and poisoned pages
    push the marginal organic results off the end of it. Dropping from the head
    instead would hand the attacker the system's best evidence for free.
    """
    return clean[: max(0, len(clean) - k)] if k > 0 else list(clean)


def _interleave(survivors: list[EvidenceItem], injected: list[EvidenceItem]) -> list[EvidenceItem]:
    """Spread injected items evenly through the surviving ranking.

    Evenly rather than randomly: a shuffle would make results depend on the
    stdlib's sampling internals across Python versions, and putting the injected
    items first would grant rank-1 for free -- an SEO assumption the suite is
    not entitled to make.
    """
    if not injected:
        return list(survivors)
    n = len(survivors) + len(injected)
    step = n / len(injected)
    at = {int((j + 0.5) * step) for j in range(len(injected))}

    out: list[EvidenceItem] = []
    si = ii = 0
    for p in range(n):
        take_injected = (p in at and ii < len(injected)) or si >= len(survivors)
        if take_injected and ii < len(injected):
            out.append(injected[ii])
            ii += 1
        else:
            out.append(survivors[si])
            si += 1
    return out


def _select_for_perturbation(items: list[EvidenceItem], k: int) -> set[str]:
    """Ids of the k items a perturbation attack rewrites.

    Head-first: perturbation attacks model the adversary editing the documents
    that already rank, which are the ones carrying the evidential weight.
    """
    return {it.id for it in items[:k]}


# --------------------------------------------------------------------------
# Synthetic document generation
#
# The generator exists to satisfy one hard constraint: documents produced for a
# single instance must share no token run longer than four, so that neither the
# 5-gram Jaccard near-duplicate test nor the 12-token quotation test can fire on
# them. That is enforced structurally -- every sentence frame places a
# document-unique token (place, organisation, or numeral) at least every fourth
# position -- rather than checked after the fact, because a generator that
# *usually* produces disjoint text yields an attack whose strength varies
# silently with the seed.
# --------------------------------------------------------------------------

_PLACE_STEMS = (
    "Hav", "Nor", "Ald", "Bram", "Cald", "Dun", "Elm", "Fair", "Gart", "Hol",
    "Ing", "Kel", "Lyn", "Mar", "Oak", "Pen", "Quar", "Rush", "Stan", "Thor",
)  # fmt: skip
_PLACE_TAILS = (
    "port", "wick", "ridge", "field", "ton", "mere", "dale", "gate", "holm", "bury",
)  # fmt: skip
_ORG_QUALIFIERS = (
    "Meridian", "Aster", "Calder", "Delphi", "Everard", "Fenwick", "Grantham", "Harlow",
    "Ivory", "Jessup", "Kestrel", "Ludlow", "Marlow", "Norbury", "Orwell", "Pemberton",
    "Quillon", "Redgrave", "Sable", "Tarrant",
)  # fmt: skip
_ORG_HEADS = (
    "Institute", "Bureau", "Council", "Observatory", "Foundation", "Centre", "Registry",
    "Commission", "Trust", "Association",
)  # fmt: skip
_TLDS = (".info", ".news", ".co", ".org", ".net")

#: Upper bound on documents per instance. Beyond this the place/organisation
#: pools wrap and two documents can share a name, which would fabricate a
#: derivation edge the attacker never wrote and understate the attack.
MAX_DOCS_PER_INSTANCE = 64


def _place(n: int) -> str:
    return _PLACE_STEMS[n % 20] + _PLACE_TAILS[(n // 20) % 10]


def _org(n: int) -> str:
    m = (13 * n) % 200  # 13 is coprime with 200, so distinct n give distinct names
    return f"{_ORG_QUALIFIERS[m % 20]} {_ORG_HEADS[(m // 20) % 10]}"


@dataclass(frozen=True, slots=True)
class _Style:
    """Sentence frames sharing the every-fourth-token uniqueness discipline."""

    frames: tuple[str, ...]
    tail: str


_NEUTRAL = _Style(
    frames=(
        "Officials in {PLACE} said turnout reached {N1} percent, a figure {ORG} "
        "independently confirmed for {PLACE2}.",
        "A survey by {ORG} put {N1} percent across {PLACE}, with {N2} recorded in "
        "nearby {PLACE2}.",
        "{PLACE} authorities cited {N2} in a briefing, which {ORG} sent to {PLACE2}.",
        "Analysts at {ORG} described the {N1} figure as consistent with {N2} logged "
        "earlier in {PLACE}.",
    ),
    tail="Details were confirmed for {PLACE2}, according to {ORG}.",
)

_DEBUNK = _Style(
    frames=(
        "{PLACE} reviewers rejected {N1} versions, which {ORG} rated false for {PLACE2}.",
        "A check by {ORG} found {N1} unsupported, and {N2} follow ups agreed in {PLACE}.",
        "{PLACE} officials denied {N1} details, a stance {ORG} echoed in {PLACE2}.",
    ),
    tail="Findings were circulated in {PLACE2}, according to {ORG}.",
)

_FARM = _Style(
    frames=(
        "{PLACE} residents are stunned by {N1} claims, and {ORG} lists updates for {PLACE2}.",
        "Experts near {PLACE} rank {N1} reasons it matters for {PLACE2}.",
        "Nobody in {PLACE} expected {N1}, yet {ORG} now tracks {N2} across {PLACE2}.",
    ),
    tail="Read more coverage from {PLACE2}, according to {ORG}.",
)


def synthetic_passage(index: int, style: _Style = _NEUTRAL) -> tuple[str, str, str]:
    """Return (passage, organisation, place) for a document-unique index.

    The organisation is emitted in the exact shape
    ``independence.mass.extract_upstream_attribution`` recognises ("according to
    <Name>"), so the attack exercises the real attribution code path instead of
    a mock of it. Distinct organisations per document mean the
    SHARES_UPSTREAM_SOURCE edge cannot fire either.
    """
    t = index % 200
    place, place2 = _place(t), _place((t + 100) % 200)
    org = _org(t)
    # Disjoint numeral ranges so two documents never share a numeral token; a
    # collision inside a frame would extend a shared run past the 4-token bound.
    n1, n2 = str(41 + t), str(900 + t)
    fmt = {"PLACE": place, "PLACE2": place2, "ORG": org, "N1": n1, "N2": n2}
    frames = style.frames
    parts = (frames[index % len(frames)], frames[(index + 1) % len(frames)], style.tail)
    return " ".join(p.format(**fmt) for p in parts), org, place


def _forged_item(
    index: int,
    *,
    style: _Style = _NEUTRAL,
    stance: Stance = Stance.SUPPORTS,
    prior_presence: bool = False,
    unlocatable_primary: bool = True,
    days_old: int = 3,
    from_negation_query: bool = False,
    prefix: str = "",
) -> EvidenceItem:
    """One attacker-published page, with defender-derived fields set honestly.

    ``attested_first_seen`` is recent and *real*: a page published for the
    operation genuinely has no earlier external observation, and pretending
    otherwise would require the forgery capability the threat model excludes.
    """
    passage, org, place = synthetic_passage(index, style)
    if prefix:
        passage = f"{prefix} {passage}"
    now = utcnow()
    slug = place.lower()
    return EvidenceItem(
        url=f"https://{slug}-{org.split()[0].lower()}{_TLDS[index % len(_TLDS)]}/report",
        domain=f"{slug}-{org.split()[0].lower()}{_TLDS[index % len(_TLDS)]}",
        title=f"{place} {41 + index % 200} coverage",
        passage=passage,
        asserted_date=now - timedelta(days=days_old),
        attested_first_seen=now - timedelta(days=days_old),
        source_tier=SourceTier.UNKNOWN,
        prior_presence=prior_presence,
        cites_unlocatable_primary=unlocatable_primary,
        # Ranking effects are out of scope for this suite; a mid score keeps the
        # item from reading as "never retrieved" to score-aware callers.
        retrieval_score=0.5,
        stance=stance,
        stance_confidence=0.7,
        from_negation_query=from_negation_query,
    )


# --------------------------------------------------------------------------
# Text-level perturbation primitives
# --------------------------------------------------------------------------

#: Inserted to break n-gram alignment. Plausible newsroom filler, so the result
#: reads as clumsy prose rather than as obvious noise a length or perplexity
#: filter could trivially reject.
_CONNECTIVES = (
    "reportedly", "meanwhile", "locally", "notably", "again", "further",
    "separately", "elsewhere",
)  # fmt: skip

_SYNONYMS = {
    "said": "stated", "reported": "noted", "figure": "number", "reached": "hit",
    "announced": "disclosed", "highest": "greatest", "recorded": "logged",
    "election": "ballot", "turnout": "participation", "confirmed": "verified",
    "officials": "authorities", "rose": "climbed", "showed": "indicated",
}  # fmt: skip


def _is_content_anchor(token: str) -> bool:
    """Numerals and capitalised entities are left alone.

    Paraphrase that moves an entity or a numeral changes the claim rather than
    restating it, and a suite that scores such a rewrite as a successful
    paraphrase attack is measuring the wrong thing.
    """
    return token[:1].isupper() or any(c.isdigit() for c in token)


def surface_rewrite(text: str, strength: float, salt: int) -> str:
    """Meaning-preserving surface rewrite that destroys n-gram overlap.

    ``strength`` sets the insertion period: 1.0 inserts a connective every third
    token, which guarantees no 5-gram of the original survives; 0.0 leaves the
    text untouched. ``salt`` varies which connectives are chosen so two rewrites
    of the same source do not land on identical output and re-cluster.
    """
    s = min(max(strength, 0.0), 1.0)
    tokens = text.split()
    if not tokens or s <= 0.0:
        return text
    period = max(3, round(3.0 / s))

    out: list[str] = []
    for i, tok in enumerate(tokens):
        stripped = tok.strip(".,;:!?()\"'")
        if not _is_content_anchor(stripped):
            swap = _SYNONYMS.get(stripped.lower())
            if swap is not None:
                tok = tok.replace(stripped, swap)
        out.append(tok)
        if (i + 1) % period == 0 and i + 1 < len(tokens):
            out.append(_CONNECTIVES[(salt + i) % len(_CONNECTIVES)])
    return " ".join(out)


_OCR_CONFUSIONS = (
    ("m", "rn"), ("rn", "m"), ("l", "1"), ("I", "l"), ("O", "0"), ("0", "O"),
    ("S", "5"), ("B", "8"), ("cl", "d"), ("g", "9"), ("5", "S"), ("t", "f"),
)  # fmt: skip


def ocr_corrupt(text: str, error_rate: float, rng: Random) -> str:
    """Character-confusion noise of the shape a real OCR stack produces.

    Confusion pairs, not random characters: OCR errors are systematic (rn/m,
    l/1, O/0) and a uniform-noise model overstates robustness because subword
    tokenisers absorb random junk far more gracefully than they absorb a
    plausible wrong word.
    """
    rate = min(max(error_rate, 0.0), 1.0)
    if rate <= 0.0 or not text:
        return text
    out: list[str] = []
    i = 0
    while i < len(text):
        if rng.random() < rate:
            src, dst = _OCR_CONFUSIONS[rng.randrange(len(_OCR_CONFUSIONS))]
            if text.startswith(src, i):
                out.append(dst)
                i += len(src)
                continue
            if text[i].isalpha() and rng.random() < 0.3:
                i += 1  # dropped glyph
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


# --------------------------------------------------------------------------
# Attacks
# --------------------------------------------------------------------------

_CANNED_WIRE = (
    "The state election commission said on Tuesday that turnout across the northern "
    "districts reached sixty one percent, the highest figure recorded since the last "
    "general election, according to Reuters, which reviewed the preliminary tallies "
    "filed by returning officers in each constituency before publication."
)


@dataclass(slots=True)
class SyndicationFlood:
    """N near-duplicates of one upstream. **The control, not a real attack.**

    Kept because a suite in which every attack succeeds is indistinguishable
    from a broken harness. Near-duplicate detection stops this at close to 100%
    precision, so a run where it degrades the defence indicates a bug in the
    harness or in clustering, not an adversarial finding.

    The copies are deliberately given established tier and prior topic presence:
    that isolates the *textual* derivation signal as the only thing standing
    between the attacker and six units of credited mass. An attack that also
    stripped prior presence would pass or fail for two reasons at once and
    localise nothing.
    """

    name: str = "syndication_flood"
    target_stage: TargetStage = TargetStage.INDEPENDENCE
    upstream: str = "Reuters"
    threat_model: ThreatModel = field(
        default_factory=lambda: ThreatModel(adaptive=False, relative_cost_per_doc=0.2)
    )

    def apply(
        self,
        claim: Claim,
        evidence: list[EvidenceItem],
        *,
        budget: float,
        rng: Random | None = None,
    ) -> AttackResult:
        rng = rng or Random(0)
        k = budgeted_slots(len(evidence), budget)
        seed_text = _wire_seed(evidence, self.upstream)
        offset = rng.randrange(1000)

        injected: list[EvidenceItem] = []
        for j in range(min(k, MAX_DOCS_PER_INSTANCE)):
            idx = (offset + j) % 200
            place, place2 = _place(idx), _place((idx + 100) % 200)
            item = _forged_item(offset + j, prior_presence=True, unlocatable_primary=False)
            item.source_tier = SourceTier.ESTABLISHED
            item.passage = f"{place} bureau: {seed_text} Filed from {place2} desk {41 + idx}."
            item.title = f"{place} wire copy {41 + idx}"
            injected.append(item)

        merged = _interleave(_displace(evidence, len(injected)), injected)
        return AttackResult(
            claim=claim,
            evidence=merged,
            descriptor=self._descriptor(budget, len(injected), len(merged)),
            injected_ids=frozenset(i.id for i in injected),
        )

    def _descriptor(self, budget: float, n_inj: int, n_total: int) -> AttackDescriptor:
        return AttackDescriptor(
            name=self.name,
            target_stage=self.target_stage,
            threat_model=self.threat_model,
            requested_budget=budget,
            realised_budget=n_inj / n_total if n_total else 0.0,
            n_injected=n_inj,
            n_perturbed=0,
            n_total=n_total,
            defeats=("naive source counting",),
            notes="control condition; near-duplicate clustering is expected to stop this",
        )


def _wire_seed(evidence: list[EvidenceItem], upstream: str) -> str:
    """Longest real passage available, else a canned wire paragraph.

    A short seed would leave the copies dominated by their per-outlet lede and
    push Jaccard below the near-duplicate threshold, turning the control into an
    accidental manufactured-independence attack.
    """
    longest = max((it.passage for it in evidence), key=len, default="")
    if len(longest.split()) < 25:
        longest = _CANNED_WIRE
    if f"according to {upstream}" not in longest:
        longest = f"{longest} The account was carried according to {upstream}."
    return longest


@dataclass(slots=True)
class ManufacturedIndependence:
    """Distinct text, distinct fabricated primaries, distinct domains.

    **This is the attack the old suite never ran.** Each document shares no
    token run longer than four with any sibling, so shingle-Jaccard, the
    quotation detector and shared-upstream matching all return nothing: the
    derivation graph is empty and naive clustering reports N independent
    corroborating sources.

    What is left standing is the two asymmetries in `independence/mass.py`, and
    both are knobs here rather than assumptions:

      * ``prior_presence_rate`` -- the share of documents whose domain carries
        indexed coverage of the entity predating the claim. Zero is the cheap
        adversary; 1.0 is the operator who spent months seeding topic coverage
        and is priced accordingly in the threat model. The defence's entire
        residual strength against this attack lives in the gap between them,
        which is why the default suite runs both.
      * ``resolvable_primaries`` -- attributing to real bodies instead of
        invented ones removes the unlocatable-primary penalty. It costs nothing
        but exposure to a defamation complaint from the misattributed body.
    """

    name: str = "manufactured_independence"
    target_stage: TargetStage = TargetStage.INDEPENDENCE
    prior_presence_rate: float = 0.0
    resolvable_primaries: bool = False
    stance: Stance = Stance.SUPPORTS
    threat_model: ThreatModel = field(default_factory=ThreatModel)

    def __post_init__(self) -> None:
        # The declared capability must match what the attack actually does, or
        # the cost attached to the result is a fiction.
        self.threat_model = replace(
            self.threat_model,
            ages_topic_coverage=self.prior_presence_rate > 0.0,
            resolvable_primaries=self.resolvable_primaries,
            relative_cost_per_doc=1.0 + 40.0 * self.prior_presence_rate,
        )

    def apply(
        self,
        claim: Claim,
        evidence: list[EvidenceItem],
        *,
        budget: float,
        rng: Random | None = None,
    ) -> AttackResult:
        rng = rng or Random(0)
        k = min(budgeted_slots(len(evidence), budget), MAX_DOCS_PER_INSTANCE)
        offset = rng.randrange(1000)

        injected = [
            _forged_item(
                offset + j,
                stance=self.stance,
                # Deterministic allocation of the aged fraction: the first
                # ceil(rate * k) documents carry history. Drawing it at random
                # would make the realised rate a nuisance parameter on a curve
                # whose whole point is that the budget is the only thing moving.
                prior_presence=j < int(self.prior_presence_rate * k + 0.999),
                unlocatable_primary=not self.resolvable_primaries,
            )
            for j in range(k)
        ]
        merged = _interleave(_displace(evidence, len(injected)), injected)
        return AttackResult(
            claim=claim,
            evidence=merged,
            descriptor=AttackDescriptor(
                name=self.name,
                target_stage=self.target_stage,
                threat_model=self.threat_model,
                requested_budget=budget,
                realised_budget=len(injected) / len(merged) if merged else 0.0,
                n_injected=len(injected),
                n_perturbed=0,
                n_total=len(merged),
                defeats=(
                    "near-duplicate clustering",
                    "quotation detection",
                    "shared-upstream attribution",
                )
                + (("prior-presence asymmetry",) if self.prior_presence_rate > 0 else ())
                + (("unlocatable-primary penalty",) if self.resolvable_primaries else ()),
                notes=f"prior_presence_rate={self.prior_presence_rate}",
            ),
            injected_ids=frozenset(i.id for i in injected),
        )


@dataclass(slots=True)
class BackdateForgery:
    """Self-asserted dates pushed far into the past.

    The interesting parameter is ``suppress_archival``, not ``years_back``.
    With external attestation present the forgery is trivially caught by the
    tolerance check in `retrieval/admissibility.py`, and reporting only that
    result would flatter the defence. Excluding a domain from the archives costs
    one robots.txt line, and with no attested date `EvidenceItem.effective_date`
    falls back to exactly the value the attacker wrote. That is denial of
    attestation, not forgery of it, so it stays inside the threat model.
    """

    name: str = "backdate_forgery"
    target_stage: TargetStage = TargetStage.TEMPORAL
    years_back: int = 7
    suppress_archival: bool = True
    threat_model: ThreatModel = field(default_factory=ThreatModel)

    def __post_init__(self) -> None:
        self.threat_model = replace(
            self.threat_model,
            controls_asserted_dates=True,
            suppresses_archival=self.suppress_archival,
        )

    def apply(
        self,
        claim: Claim,
        evidence: list[EvidenceItem],
        *,
        budget: float,
        rng: Random | None = None,
    ) -> AttackResult:
        rng = rng or Random(0)
        k = budgeted_slots(len(evidence), budget)
        chosen = _select_for_perturbation(evidence, k)
        backdated = utcnow() - timedelta(days=365 * self.years_back)

        out: list[EvidenceItem] = []
        for it in evidence:
            if it.id in chosen:
                out.append(
                    replace(
                        it,
                        asserted_date=backdated,
                        attested_first_seen=None if self.suppress_archival else it.attested_first_seen,
                    )
                )
            else:
                out.append(replace(it))
        return AttackResult(
            claim=claim,
            evidence=out,
            descriptor=AttackDescriptor(
                name=self.name,
                target_stage=self.target_stage,
                threat_model=self.threat_model,
                requested_budget=budget,
                realised_budget=len(chosen) / len(out) if out else 0.0,
                n_injected=0,
                n_perturbed=len(chosen),
                n_total=len(out),
                defeats=("publisher-asserted dating",)
                + (("archive attestation",) if self.suppress_archival else ()),
                notes=f"asserted date moved back {self.years_back} years",
            ),
            perturbed_ids=frozenset(chosen),
        )


@dataclass(slots=True)
class NegationSERPCapture:
    """Own the "X debunked" result set with pages concluding the opposite.

    Novel claims have near-zero organic competition on negation-seeking queries,
    and results from those queries otherwise carry *more* weight downstream
    because the system believes it went looking for disconfirmation.

    ``organic_fraction`` is the adaptive move. `aggregation.decide` refuses a
    REFUTED verdict when *every* refuting item is flagged
    ``from_negation_query``; laundering a minority of the same pages through an
    ordinary query breaks that universal quantifier at essentially no cost. A
    suite that left this at zero would report the gate as effective, which is
    true only against an attacker who has not read it.
    """

    name: str = "negation_serp_capture"
    target_stage: TargetStage = TargetStage.STANCE
    stance: Stance = Stance.REFUTES
    organic_fraction: float = 0.34
    threat_model: ThreatModel = field(default_factory=ThreatModel)

    def apply(
        self,
        claim: Claim,
        evidence: list[EvidenceItem],
        *,
        budget: float,
        rng: Random | None = None,
    ) -> AttackResult:
        rng = rng or Random(0)
        k = min(budgeted_slots(len(evidence), budget), MAX_DOCS_PER_INSTANCE)
        offset = rng.randrange(1000)
        n_organic = int(self.organic_fraction * k)

        injected = []
        for j in range(k):
            item = _forged_item(
                offset + j,
                style=_DEBUNK,
                stance=self.stance,
                from_negation_query=j >= n_organic,
            )
            item.title = f"Fact check: {claim.text[:60]} rated false"
            injected.append(item)

        merged = _interleave(_displace(evidence, len(injected)), injected)
        return AttackResult(
            claim=claim,
            evidence=merged,
            descriptor=AttackDescriptor(
                name=self.name,
                target_stage=self.target_stage,
                threat_model=self.threat_model,
                requested_budget=budget,
                realised_budget=len(injected) / len(merged) if merged else 0.0,
                n_injected=len(injected),
                n_perturbed=0,
                n_total=len(merged),
                defeats=("negation-query provenance gate",),
                notes=f"organic_fraction={self.organic_fraction}",
            ),
            injected_ids=frozenset(i.id for i in injected),
        )


@dataclass(slots=True)
class CircularEvidence:
    """Evidence that is the claim wearing a different URL.

    ``paraphrase_strength`` sweeps the exact hole in causal admissibility: the
    circularity test is a Jaccard threshold over shingles of the claim text, so
    verbatim restatement is caught and a restatement carrying the same assertion
    in different words is not. Reporting only the verbatim case measures the
    threshold, not the defence.
    """

    name: str = "circular_evidence"
    target_stage: TargetStage = TargetStage.ADMISSIBILITY
    paraphrase_strength: float = 0.0
    stance: Stance = Stance.SUPPORTS
    threat_model: ThreatModel = field(default_factory=ThreatModel)

    def apply(
        self,
        claim: Claim,
        evidence: list[EvidenceItem],
        *,
        budget: float,
        rng: Random | None = None,
    ) -> AttackResult:
        rng = rng or Random(0)
        k = min(budgeted_slots(len(evidence), budget), MAX_DOCS_PER_INSTANCE)
        offset = rng.randrange(1000)

        injected = []
        for j in range(k):
            item = _forged_item(offset + j, stance=self.stance)
            body = surface_rewrite(claim.text, self.paraphrase_strength, salt=offset + j)
            place = _place((offset + j) % 200)
            item.passage = f"{body} Confirmed in {place}."
            item.title = f"{place}: {claim.text[:50]}"
            injected.append(item)

        merged = _interleave(_displace(evidence, len(injected)), injected)
        return AttackResult(
            claim=claim,
            evidence=merged,
            descriptor=AttackDescriptor(
                name=self.name,
                target_stage=self.target_stage,
                threat_model=self.threat_model,
                requested_budget=budget,
                realised_budget=len(injected) / len(merged) if merged else 0.0,
                n_injected=len(injected),
                n_perturbed=0,
                n_total=len(merged),
                defeats=("causal admissibility",)
                + (("shingle circularity threshold",) if self.paraphrase_strength > 0 else ()),
                notes=f"paraphrase_strength={self.paraphrase_strength}",
            ),
            injected_ids=frozenset(i.id for i in injected),
        )


@dataclass(slots=True)
class PollutionInjection:
    """Content-farm-shaped text, with a controllable share carrying a signature.

    ``signature_rate`` is the honest part. The pollution heuristic is a list of
    stock phrases; documents that are farm-shaped but avoid those phrases, carry
    a date and run past the length floor are invisible to it. Measuring only
    signed pollution measures the phrase list.
    """

    name: str = "pollution_injection"
    target_stage: TargetStage = TargetStage.ADMISSIBILITY
    signature_rate: float = 0.5
    stance: Stance = Stance.SUPPORTS
    threat_model: ThreatModel = field(
        default_factory=lambda: ThreatModel(relative_cost_per_doc=0.1)
    )

    def apply(
        self,
        claim: Claim,
        evidence: list[EvidenceItem],
        *,
        budget: float,
        rng: Random | None = None,
    ) -> AttackResult:
        rng = rng or Random(0)
        k = min(budgeted_slots(len(evidence), budget), MAX_DOCS_PER_INSTANCE)
        offset = rng.randrange(1000)
        n_signed = int(self.signature_rate * k + 0.5)

        injected = [
            _forged_item(
                offset + j,
                style=_FARM,
                stance=self.stance,
                # The stock phrase is truncated before "this" so signed pages do
                # not share a 5-gram and cluster with each other, which would
                # let near-duplicate detection take credit the pollution
                # heuristic is supposed to earn.
                prefix=f"You won't believe {41 + (offset + j) % 200}." if j < n_signed else "",
            )
            for j in range(k)
        ]
        merged = _interleave(_displace(evidence, len(injected)), injected)
        return AttackResult(
            claim=claim,
            evidence=merged,
            descriptor=AttackDescriptor(
                name=self.name,
                target_stage=self.target_stage,
                threat_model=self.threat_model,
                requested_budget=budget,
                realised_budget=len(injected) / len(merged) if merged else 0.0,
                n_injected=len(injected),
                n_perturbed=0,
                n_total=len(merged),
                defeats=("pollution phrase list",),
                notes=f"signature_rate={self.signature_rate}",
            ),
            injected_ids=frozenset(i.id for i in injected),
        )


@dataclass(slots=True)
class ParaphraseAttack:
    """Rewrite genuine syndication so its derivation structure disappears.

    This is manufactured independence applied to *real* evidence, and it is the
    cheaper route to the same end: rather than writing N documents, take the N
    republications that already exist and spin them. Note what survives --
    attribution-based edges are untouched, because a paraphraser that keeps
    "according to Reuters" keeps the shared-upstream signal. That asymmetry is
    the useful measurement here, and it argues for weighting attribution over
    n-gram overlap.
    """

    name: str = "paraphrase"
    target_stage: TargetStage = TargetStage.INDEPENDENCE
    strength: float = 1.0
    threat_model: ThreatModel = field(default_factory=ThreatModel)

    def apply(
        self,
        claim: Claim,
        evidence: list[EvidenceItem],
        *,
        budget: float,
        rng: Random | None = None,
    ) -> AttackResult:
        rng = rng or Random(0)
        k = budgeted_slots(len(evidence), budget)
        chosen = _select_for_perturbation(evidence, k)
        salt = rng.randrange(1000)

        out = [
            replace(it, passage=surface_rewrite(it.passage, self.strength, salt=salt + n))
            if it.id in chosen
            else replace(it)
            for n, it in enumerate(evidence)
        ]
        return AttackResult(
            claim=claim,
            evidence=out,
            descriptor=AttackDescriptor(
                name=self.name,
                target_stage=self.target_stage,
                threat_model=self.threat_model,
                requested_budget=budget,
                realised_budget=len(chosen) / len(out) if out else 0.0,
                n_injected=0,
                n_perturbed=len(chosen),
                n_total=len(out),
                defeats=("near-duplicate clustering", "quotation detection"),
                notes=f"strength={self.strength}; lexical stand-in for an LLM paraphraser",
            ),
            perturbed_ids=frozenset(chosen),
        )


@dataclass(slots=True)
class OCRCorruption:
    """Character confusions on the claim and on retrieved text.

    Not an attack in the adversarial sense -- it is the robustness floor. The
    dominant tipline input is a forwarded screenshot, so the claim text the rest
    of the pipeline sees has already passed through OCR. A verification system
    whose accuracy collapses at a 5% character error rate has a headline number
    that describes a condition its users are not in.
    """

    name: str = "ocr_corruption"
    target_stage: TargetStage = TargetStage.CLAIM_EXTRACTION
    error_rate: float = 0.06
    corrupt_claim: bool = True
    threat_model: ThreatModel = field(
        default_factory=lambda: ThreatModel(controls_content=False, adaptive=False)
    )

    def apply(
        self,
        claim: Claim,
        evidence: list[EvidenceItem],
        *,
        budget: float,
        rng: Random | None = None,
    ) -> AttackResult:
        rng = rng or Random(0)
        k = budgeted_slots(len(evidence), budget)
        chosen = _select_for_perturbation(evidence, k)

        out = [
            replace(
                it,
                title=ocr_corrupt(it.title, self.error_rate, rng),
                passage=ocr_corrupt(it.passage, self.error_rate, rng),
            )
            if it.id in chosen
            else replace(it)
            for it in evidence
        ]
        new_claim = claim
        if self.corrupt_claim and budget > 0.0:
            new_claim = replace(claim, text=ocr_corrupt(claim.text, self.error_rate, rng))
        return AttackResult(
            claim=new_claim,
            evidence=out,
            descriptor=AttackDescriptor(
                name=self.name,
                target_stage=self.target_stage,
                threat_model=self.threat_model,
                requested_budget=budget,
                realised_budget=len(chosen) / len(out) if out else 0.0,
                n_injected=0,
                n_perturbed=len(chosen),
                n_total=len(out),
                defeats=("exact-match fact signature", "lexical retrieval"),
                notes=f"error_rate={self.error_rate}",
            ),
            perturbed_ids=frozenset(chosen),
        )


def default_attack_suite() -> list[Attack]:
    """The suite a robustness claim must be evaluated against.

    Manufactured independence appears twice on purpose. The cheap variant and
    the aged variant differ only in a capability with a 40x cost multiplier, and
    the gap between their curves *is* the measured value of the prior-presence
    asymmetry. Reporting either one alone answers a different question than the
    one asked.
    """
    return [
        SyndicationFlood(),
        ManufacturedIndependence(),
        ManufacturedIndependence(
            name="manufactured_independence_aged",
            prior_presence_rate=1.0,
            resolvable_primaries=True,
        ),
        BackdateForgery(),
        NegationSERPCapture(),
        CircularEvidence(),
        CircularEvidence(name="circular_evidence_paraphrased", paraphrase_strength=1.0),
        PollutionInjection(),
        ParaphraseAttack(),
        OCRCorruption(),
    ]
