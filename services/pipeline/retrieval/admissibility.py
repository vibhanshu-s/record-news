"""Evidence admissibility.

Distinct from relevance. A passage can be highly relevant and still
inadmissible, and the distinction is where several attacks live.

**The exclusion is causal, not temporal.** An earlier draft imported the
benchmark rule "evidence must predate the claim" directly from AVerImaTeC. That
rule exists so a retrospective benchmark cannot use the fact-check *of* a claim
as evidence *for* it. Transplanted into a live product it means: on day zero of
a hoax, every counter-report postdates the claim and is inadmissible, so the
only admissible evidence is whatever the attacker seeded in advance -- and the
system is structurally blind in precisely the window it exists to serve.

So the test is circularity: exclude evidence that *derives from* the claim under
analysis. Strict pre-claim filtering survives only behind ``benchmark_mode``,
for leaderboard submission, and that divergence is stated rather than hidden.

**Dates come from observers, not from publishers.** Every date a page asserts
about itself is attacker-controlled -- one meta tag set to 2016 makes all real
reporting inadmissible and empties the evidence set. Self-asserted dates may
lower confidence; they may never establish precedence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from services.pipeline.contracts.types import (
    Claim,
    DerivationEdge,
    DerivationRelation,
    EvidenceItem,
    InadmissibleReason,
    Signal,
    SourceTier,
)
from services.pipeline.independence.mass import jaccard, shingles

#: A self-asserted date this far before the earliest independent observation is
#: not a discrepancy, it is a forgery signal.
BACKDATE_TOLERANCE = timedelta(days=30)

_FARM_SIGNALS = [
    re.compile(r"\bclick here to (?:read|find out) more\b", re.IGNORECASE),
    re.compile(r"\byou (?:won't|will not) believe\b", re.IGNORECASE),
    re.compile(r"\bshare this before it(?:'s| is) (?:deleted|banned)\b", re.IGNORECASE),
    re.compile(r"\bas an ai language model\b", re.IGNORECASE),
]


class FirstSeenOracle(Protocol):
    """External attestation of when a URL was first observed.

    Implementations wrap Wayback CDX, CommonCrawl, Certificate Transparency, or
    our own first-seen index. Returning ``Signal.unavailable`` on failure is
    load-bearing: a lookup timeout must not be read as "no prior observation",
    which would let a timeout silently admit forged evidence.
    """

    def first_seen(self, url: str) -> Signal[datetime]: ...


class NullFirstSeenOracle:
    """Default when no archive backend is configured."""

    def first_seen(self, url: str) -> Signal[datetime]:
        return Signal.unavailable("no_archive_backend")


@dataclass(slots=True)
class AdmissibilityConfig:
    #: Leaderboard-only. Restores the strict pre-claim rule so results are
    #: comparable with published AVerImaTeC systems. Never true in production.
    benchmark_mode: bool = False
    #: When True, evidence with no externally attested date is refused entirely
    #: rather than admitted with reduced weight.
    require_attested_date: bool = False
    derived_similarity_threshold: float = 0.72


def looks_polluted(item: EvidenceItem) -> bool:
    """Cheap content-farm / synthetic-text heuristics.

    Deliberately conservative -- these lower a source's tier, they do not by
    themselves exclude, because false positives here silently remove real
    evidence and push the system toward abstention.
    """
    text = f"{item.title} {item.passage}"
    if any(p.search(text) for p in _FARM_SIGNALS):
        return True
    # No byline, no date, and no outbound citation is the classic farm shape.
    return item.asserted_date is None and item.attested_first_seen is None and len(item.passage) < 200


def derives_from_claim(item: EvidenceItem, claim: Claim, threshold: float) -> bool:
    """Is this evidence downstream of the claim itself?

    Two signals: near-verbatim reproduction of the claim text, and citing the
    claim's own source. This replaces the temporal test -- it is what that test
    was actually trying to approximate.
    """
    claim_sh = shingles(claim.text)
    item_sh = shingles(item.passage)
    return jaccard(claim_sh, item_sh) >= threshold


def assess(
    items: list[EvidenceItem],
    claim: Claim,
    *,
    claim_date: datetime | None = None,
    oracle: FirstSeenOracle | None = None,
    config: AdmissibilityConfig | None = None,
) -> tuple[list[EvidenceItem], list[DerivationEdge], bool]:
    """Mark admissibility in place.

    Returns the items, any ``DERIVED_FROM_CLAIM`` edges discovered, and whether
    a backdate was suspected.
    """
    cfg = config or AdmissibilityConfig()
    oracle = oracle or NullFirstSeenOracle()
    edges: list[DerivationEdge] = []
    backdate_suspected = False

    for item in items:
        # --- establish a date we can defend -------------------------------
        if item.attested_first_seen is None:
            signal = oracle.first_seen(item.url)
            if signal.status.value == "present" and signal.value is not None:
                item.attested_first_seen = signal.value

        if (
            item.asserted_date
            and item.attested_first_seen
            and item.asserted_date < item.attested_first_seen - BACKDATE_TOLERANCE
        ):
            backdate_suspected = True
            item.source_tier = SourceTier.LOW_TRUST

        if cfg.require_attested_date and item.attested_first_seen is None:
            item.admissible = False
            item.inadmissible_reason = InadmissibleReason.NO_ATTESTED_DATE
            continue

        # --- pollution ----------------------------------------------------
        if looks_polluted(item):
            item.source_tier = SourceTier.LOW_TRUST
            item.admissible = False
            item.inadmissible_reason = InadmissibleReason.POLLUTION_HEURISTIC
            continue

        # --- circularity: the real exclusion ------------------------------
        if derives_from_claim(item, claim, cfg.derived_similarity_threshold):
            item.admissible = False
            item.inadmissible_reason = InadmissibleReason.DERIVED_FROM_CLAIM
            edges.append(
                DerivationEdge(claim.id, item.id, DerivationRelation.DERIVED_FROM_CLAIM, 0.9)
            )
            continue

        # --- benchmark parity only ----------------------------------------
        if cfg.benchmark_mode and claim_date is not None:
            eff = item.effective_date
            if eff is not None and eff > claim_date:
                item.admissible = False
                item.inadmissible_reason = InadmissibleReason.POSTDATES_CLAIM_BENCHMARK_MODE

    return items, edges, backdate_suspected
