"""Pipeline orchestration.

Implements the two-gate structure. Gate A (context) is unconditional; Gate B
(verdict) is cost-gated. That split exists because an earlier design gated
*everything* on whether a verdict looked reachable, which meant the cases where
context restoration is most valuable -- the murky ones the user actually came
with -- returned an empty screen.

So: abstention means "no epistemic label". It never means "no output".

Every stage records its own failure into ``Analysis.degradation`` rather than
raising, so that a partial pipeline produces an explicitly degraded analysis
instead of a confident one built on silently-missing signals.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from services.config import settings
from services.pipeline.aggregation.decide import AggregationConfig, decide
from services.pipeline.claims.extract import (
    LexicalCheckWorthiness,
    depiction_claim,
    extract_claims,
)
from services.pipeline.contracts.types import (
    Analysis,
    Claim,
    ClaimSource,
    EvidenceItem,
    FrameFlag,
    InputKind,
    Signal,
)
from services.pipeline.explanation.faithfulness import GateOutcome, render_template, verify
from services.pipeline.independence.mass import build_derivation_graph, evidence_mass
from services.pipeline.retrieval.admissibility import (
    AdmissibilityConfig,
    FirstSeenOracle,
    NullFirstSeenOracle,
    assess,
)

log = logging.getLogger(__name__)

PIPELINE_VERSION = "1.0.0"


class Retriever(Protocol):
    def search(self, query: str, *, negation_seeking: bool = False) -> list[EvidenceItem]: ...


class StanceClassifier(Protocol):
    def classify(self, claim: Claim, items: list[EvidenceItem]) -> list[EvidenceItem]: ...


class OCREngine(Protocol):
    def extract_text(self, image: bytes) -> Signal[str]: ...


class ReverseImageSearch(Protocol):
    def first_seen(self, image: bytes) -> Signal[datetime]: ...


@dataclass(slots=True)
class PipelineConfig:
    max_claims: int = 3
    queries_per_claim: int = 2
    check_worthiness_threshold: float = 0.35
    admissibility: AdmissibilityConfig | None = None
    aggregation: AggregationConfig | None = None
    #: Gate B. Below this check-worthiness, we still return context (Gate A) but
    #: do not spend on retrieval and verdict.
    verdict_gate_threshold: float = 0.45


@dataclass(slots=True)
class Deps:
    """Every backend is optional. Missing ones degrade explicitly."""

    retriever: Retriever | None = None
    stance: StanceClassifier | None = None
    ocr: OCREngine | None = None
    reverse_image: ReverseImageSearch | None = None
    first_seen_oracle: FirstSeenOracle | None = None


def _queries(claim: Claim, n: int) -> list[tuple[str, bool]]:
    """Templated query generation -- deliberately not an LLM call.

    The three families are string templates over already-extracted entities and
    dates. Generating them with a model added roughly two seconds of p95 and a
    heavy-tailed external dependency for no measurable quality gain.

    The negation-seeking family is flagged so downstream aggregation can hold
    its results to a higher bar: novel fabricated claims have near-zero organic
    competition on "<claim> debunked", making those SERPs cheap to own.
    """
    entity_part = " ".join(claim.entities[:3]) if claim.entities else claim.text[:60]
    out: list[tuple[str, bool]] = [(claim.text[:120], False)]
    if n > 1:
        out.append((f"{entity_part} fact check debunked", True))
    if n > 2 and claim.dates:
        out.append((f"{entity_part} {claim.dates[0]}", False))
    return out[:n]


def analyze(
    *,
    text: str = "",
    image: bytes | None = None,
    input_kind: InputKind = InputKind.TEXT,
    deps: Deps | None = None,
    config: PipelineConfig | None = None,
    language: str = "en",
) -> Analysis:
    """Run the pipeline. Never raises for a backend failure; degrades instead."""
    cfg = config or PipelineConfig()
    d = deps or Deps()
    analysis = Analysis(input_kind=input_kind, pipeline_version=settings().pipeline_version)

    # ---- Gate A: context. Unconditional. ---------------------------------
    working_text = text

    if image is not None:
        if d.ocr is not None:
            try:
                ocr = d.ocr.extract_text(image)
                if ocr.status.value == "present" and ocr.value:
                    working_text = f"{text}\n{ocr.value}".strip()
            except Exception as exc:
                log.warning("ocr failed: %s", exc)
                analysis.degradation.record("ocr", type(exc).__name__)
        else:
            analysis.degradation.record("ocr", "not_configured")

        # First-seen dating is the highest-precision output the system has, and
        # unlike a verdict it does not require resolving truth at all.
        if d.reverse_image is not None:
            try:
                analysis.first_seen = d.reverse_image.first_seen(image)
            except Exception as exc:
                log.warning("reverse image failed: %s", exc)
                analysis.first_seen = Signal.unavailable(type(exc).__name__)
                analysis.degradation.record("reverse_image", type(exc).__name__)
        else:
            analysis.degradation.record("reverse_image", "not_configured")

        if text.strip():
            analysis.claims.append(depiction_claim(text))

    origin = ClaimSource.OCR if (image is not None and working_text != text) else ClaimSource.TEXT
    analysis.claims.extend(
        extract_claims(
            working_text,
            origin=origin,
            scorer=LexicalCheckWorthiness(),
            threshold=cfg.check_worthiness_threshold,
            max_claims=cfg.max_claims,
        )
    )

    if not analysis.claims and working_text.strip() and language != "en":
        analysis.claims.append(
            Claim(text=working_text[:2000], context=working_text[:4000], check_worthiness=0.5)
        )

    verifiable = [c for c in analysis.claims if not c.is_depiction_claim]
    if not verifiable:
        analysis.verdict = decide(analysis, cfg.aggregation)
        return analysis

    # ---- Gate B: verdict. Cost-gated. ------------------------------------
    top = max(verifiable, key=lambda c: c.check_worthiness)
    if top.check_worthiness < cfg.verdict_gate_threshold or d.retriever is None:
        if d.retriever is None:
            analysis.degradation.record("retriever", "not_configured")
        analysis.verdict = decide(analysis, cfg.aggregation)
        return analysis

    items: list[EvidenceItem] = []
    for query, negation in _queries(top, cfg.queries_per_claim):
        try:
            found = d.retriever.search(query, negation_seeking=negation)
            for it in found:
                it.from_negation_query = negation
            items.extend(found)
        except Exception as exc:
            log.warning("retrieval failed for %r: %s", query, exc)
            analysis.degradation.record("retrieval", type(exc).__name__)

    unique: dict[str, EvidenceItem] = {}
    for item in items:
        key = item.url or item.id
        if key in unique:
            unique[key].from_negation_query &= item.from_negation_query
        else:
            unique[key] = item
    items = list(unique.values())

    if getattr(d.retriever, "metadata_attested", True) is False and items:
        analysis.degradation.record("source_independence", "not_attested")

    if not items:
        analysis.verdict = decide(analysis, cfg.aggregation)
        return analysis

    items, derived_edges, backdated = assess(
        items,
        top,
        oracle=d.first_seen_oracle or NullFirstSeenOracle(),
        config=cfg.admissibility or AdmissibilityConfig(),
    )
    if backdated:
        analysis.frame_flags.add(FrameFlag.BACKDATE_SUSPECTED)

    if d.stance is not None:
        try:
            items = d.stance.classify(top, items)
        except Exception as exc:
            log.warning("stance failed: %s", exc)
            analysis.degradation.record("stance", type(exc).__name__)
    else:
        analysis.degradation.record("stance", "not_configured")

    analysis.evidence = items
    analysis.edges = derived_edges + build_derivation_graph([i for i in items if i.admissible])
    analysis.verdict = decide(analysis, cfg.aggregation)
    return analysis


def explain(analysis: Analysis, generated: str | None = None) -> str:
    """Render a user-facing explanation, gated or templated.

    With no generated prose, the template path runs -- which is the default and
    is perfectly serviceable. The gate exists for when a model is wired in.
    """
    report = evidence_mass(analysis.admissible_evidence, analysis.edges)
    computed = {
        "sources": str(report.raw_count),
        "independent": str(report.cluster_count),
    }
    if analysis.first_seen.status.value == "present" and analysis.first_seen.value:
        computed["first_seen"] = analysis.first_seen.value.date().isoformat()

    if generated is None:
        return render_template(analysis.evidence, computed)

    gate = verify(generated, analysis.admissible_evidence, computed)
    if gate.outcome is GateOutcome.TEMPLATE_FALLBACK:
        return render_template(analysis.evidence, computed)
    return gate.text
