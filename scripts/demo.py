"""End-to-end demonstration with a scripted retriever.

Runs three scenarios that a count-based aggregator cannot tell apart, because
all three return six agreeing sources:

  1. SYNDICATED  -- one wire report republished six times (true, but thin)
  2. MANUFACTURED -- six fabricated sites, no shared text, no topic history
  3. INDEPENDENT -- six genuinely separate accounts

Usage:  python scripts/demo.py
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Windows consoles default to cp1252, which cannot encode the status glyphs the
# renderer uses. Reconfigure rather than strip them -- the glyphs carry meaning
# in the actual product surface.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from services.pipeline.contracts.types import (
    Claim,
    EvidenceItem,
    SourceTier,
    Stance,
)
from services.pipeline.independence.mass import (
    build_derivation_graph,
    cluster_items,
    design_effect_neff,
    evidence_mass,
)
from services.pipeline.orchestrator import Deps, PipelineConfig, analyze
from services.presentation.render import render_result

NOW = datetime.now(UTC)

CLAIM = "Turnout in the northern districts reached 61 percent, the highest since 2019."

WIRE = (
    "The state election commission announced on Tuesday that turnout in the northern "
    "districts reached 61 percent, the highest figure recorded since the 2019 general "
    "election, according to Reuters."
)

MANUFACTURED = [
    "Participation figures released this week show turnout climbing to unprecedented levels, per the Northern Civic Institute.",
    "Officials confirmed a record showing at polling stations, well above prior cycles, the Bureau of Electoral Studies said.",
    "A sharp rise in voter participation was recorded across several districts, according to the Citizens Data Trust.",
    "Turnout rates surged past every previous benchmark in the northern belt, reports the Institute for Democratic Metrics.",
    "Local administrators reported participation at levels not seen in decades, said the Regional Governance Council.",
    "Voting numbers this season broke every record on file for the area, the Public Polling Observatory stated.",
]

INDEPENDENT = [
    "Electoral officials confirmed the participation figure at a briefing yesterday afternoon.",
    "Polling station records reviewed by our correspondent show attendance well above prior cycles.",
    "A district-level audit published this week corroborates the higher attendance numbers.",
    "The returning officer independently verified ballot counts across all constituencies.",
    "Booth-level tallies obtained under transparency rules match the commission's announcement.",
    "Two opposition observers separately logged attendance consistent with the official figure.",
]


class ScriptedRetriever:
    def __init__(self, items: list[EvidenceItem]) -> None:
        self.items = items
        self._served = False

    def search(self, query: str, *, negation_seeking: bool = False) -> list[EvidenceItem]:
        if self._served or negation_seeking:
            return []
        self._served = True
        return list(self.items)


class ScriptedStance:
    def classify(self, claim: Claim, items: list[EvidenceItem]) -> list[EvidenceItem]:
        for item in items:
            item.stance = Stance.SUPPORTS
        return items


def build(passages, *, domains, tier, prior_presence, unlocatable, days) -> list[EvidenceItem]:
    return [
        EvidenceItem(
            url=f"https://{d}/story",
            domain=d,
            title="Turnout report",
            passage=p,
            asserted_date=NOW - timedelta(days=days),
            attested_first_seen=NOW - timedelta(days=days),
            source_tier=tier,
            prior_presence=prior_presence,
            cites_unlocatable_primary=unlocatable,
        )
        for d, p in zip(domains, passages, strict=True)
    ]


def scenario(name: str, items: list[EvidenceItem]) -> None:
    print("=" * 74)
    print(f"  {name}   ({len(items)} retrieved sources, all agreeing)")
    print("=" * 74)

    result = analyze(
        text=CLAIM,
        deps=Deps(retriever=ScriptedRetriever(items), stance=ScriptedStance()),
        config=PipelineConfig(queries_per_claim=1),
    )

    admissible = result.admissible_evidence
    edges = build_derivation_graph(admissible)
    report = evidence_mass(admissible, edges)
    clusters = cluster_items(admissible, edges)

    print(f"\n  raw sources          : {report.raw_count}")
    print(f"  derivation edges     : {len(edges)}")
    print(f"  independent clusters : {report.cluster_count}")
    print(f"  design effect (prior art baseline) : {design_effect_neff(clusters):.2f}")
    print(f"  corrected mass       : {report.mass:.2f}")
    print(f"  coordinated pattern  : {report.coordinated}")

    v = result.verdict
    if v:
        status = v.abstain_reason.value if v.abstained else v.status.value
        print(f"  verdict              : {status}")

    print("\n  --- what the user sees ---")
    for line in render_result(result).splitlines():
        print(f"  {line}")
    print()


def main() -> None:
    scenario(
        "SYNDICATED — one wire report, six republications",
        build(
            [WIRE] * 6,
            domains=[f"outlet{i}.com" for i in range(6)],
            tier=SourceTier.ESTABLISHED,
            prior_presence=True,
            unlocatable=False,
            days=100,
        ),
    )
    scenario(
        "MANUFACTURED — six fabricated sites, no shared text",
        build(
            MANUFACTURED,
            domains=[f"news-daily-{i}.info" for i in range(6)],
            tier=SourceTier.UNKNOWN,
            prior_presence=False,
            unlocatable=True,
            days=20,
        ),
    )
    scenario(
        "INDEPENDENT — six genuinely separate accounts",
        build(
            INDEPENDENT,
            domains=[f"indep{i}.org" for i in range(6)],
            tier=SourceTier.ESTABLISHED,
            prior_presence=True,
            unlocatable=False,
            days=100,
        ),
    )

    print("=" * 74)
    print(
        "  A count-based aggregator scores all three as 6 agreeing sources.\n"
        "  The design effect separates 1 from 2 but is fooled by 2.\n"
        "  Only the corrected mass distinguishes all three."
    )
    print("=" * 74)


if __name__ == "__main__":
    main()
