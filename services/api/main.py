"""HTTP API.

Model-agnostic by construction: the request/response schema names claims,
evidence, and provenance -- never model outputs -- so backends can be swapped
without a breaking change.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from services.ingest.safety import SafetyGate
from services.pipeline.contracts.types import Analysis, InputKind
from services.pipeline.orchestrator import PIPELINE_VERSION, Deps, PipelineConfig, explain
from services.presentation.render import render_result
from services.rag.runtime import get_index as get_index
from services.rag.runtime import get_selector as get_selector
from services.runtime_settings import runtime_settings

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application):
    from services.api.handlers import runtime

    runtime(application)
    get_index()
    try:
        yield
    finally:
        current = getattr(application.state, "record", None)
        if current:
            current.pool.shutdown(wait=True, cancel_futures=True)
            current.store.close()
            del application.state.record


app = FastAPI(
    title="misinfo-intel",
    version=PIPELINE_VERSION,
    lifespan=lifespan,
    description="Evidence-grounded misinformation verification. Returns evidence and context; "
    "withholds verdicts by design when the record does not support one.",
)

EXTENSION_ORIGIN = "chrome-extension://babbfdkblbpojimiabihmmiioakcfjnc"

app.add_middleware(
    CORSMiddleware,
    allow_origins=runtime_settings().origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)

_DEPS = Deps()
_CONFIG = PipelineConfig()
_SAFETY = SafetyGate(scanners=[])


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=3, max_length=12_000)
    url: str | None = None
    input_kind: InputKind = InputKind.TEXT
    language: str = "auto"
    use_web: bool = True


class ClaimOut(BaseModel):
    id: str
    text: str
    origin: str
    check_worthiness: float
    entities: list[str]
    is_depiction_claim: bool


class EvidenceOut(BaseModel):
    id: str
    url: str
    domain: str
    title: str
    stance: str
    source_tier: str
    admissible: bool
    inadmissible_reason: str | None
    effective_date: datetime | None
    prior_presence: bool


class VerdictOut(BaseModel):
    status: str
    abstained: bool
    abstain_reason: str | None
    evidence_mass: float
    raw_evidence_count: int
    posterior: dict[str, float]


class AnalyzeResponse(BaseModel):
    id: str
    input_kind: str
    pipeline_version: str
    claims: list[ClaimOut]
    evidence: list[EvidenceOut]
    verdict: VerdictOut | None
    frame_flags: list[str]
    explanation: str
    rendered: str
    degraded: bool
    degradation: list[str]
    cacheable: bool
    pii_redacted: dict[str, int]
    language: str = "en"
    rag: dict[str, Any] | None = None


def _serialize(analysis: Analysis, pii: dict[str, int]) -> AnalyzeResponse:
    v = analysis.verdict
    return AnalyzeResponse(
        id=analysis.id,
        input_kind=analysis.input_kind.value,
        pipeline_version=analysis.pipeline_version,
        claims=[
            ClaimOut(
                id=c.id,
                text=c.text,
                origin=c.origin.value,
                check_worthiness=round(c.check_worthiness, 4),
                entities=list(c.entities),
                is_depiction_claim=c.is_depiction_claim,
            )
            for c in analysis.claims
        ],
        evidence=[
            EvidenceOut(
                id=e.id,
                url=e.url,
                domain=e.domain,
                title=e.title,
                stance=e.stance.value,
                source_tier=e.source_tier.value,
                admissible=e.admissible,
                inadmissible_reason=(
                    e.inadmissible_reason.value if e.inadmissible_reason else None
                ),
                effective_date=e.effective_date,
                prior_presence=e.prior_presence,
            )
            for e in analysis.evidence
        ],
        verdict=(
            VerdictOut(
                status=v.status.value,
                abstained=v.abstained,
                abstain_reason=v.abstain_reason.value if v.abstain_reason else None,
                evidence_mass=v.evidence_mass,
                raw_evidence_count=v.raw_evidence_count,
                posterior={k.value: round(p, 4) for k, p in v.posterior.items()},
            )
            if v
            else None
        ),
        frame_flags=[f.value for f in analysis.frame_flags],
        explanation=explain(analysis),
        rendered=render_result(analysis),
        degraded=analysis.degradation.count > 0,
        degradation=list(analysis.degradation.failures),
        cacheable=analysis.cacheable,
        pii_redacted=pii,
    )


from services.api.handlers import install  # noqa: E402

install(app)
