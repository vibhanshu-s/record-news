"""Core domain types.

Tier-agnostic. Every pipeline stage speaks these and nothing else, so the
Telegram bot, the HTTP API, and the (deferred) browser extension share one
vocabulary.

Two invariants are enforced structurally rather than by convention:

1.  **Three-valued signals.** Every signal distinguishes "absent and that means
    something" from "absent because a component failed". Naive Bayesian fusion
    treats a crashed cross-modal check as affirmative evidence of consistency;
    `SignalStatus` makes that impossible to express by accident.

2.  **Two orthogonal axes.** Epistemic status (what the record says) is separate
    from communicative frame (how it is presented). Satire is *literally*
    refuted and *communicatively* non-deceptive; collapsing those into one label
    is the error the whole taxonomy exists to avoid.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Generic, TypeVar

T = TypeVar("T")


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------


class InputKind(str, Enum):
    """The five shapes a tipline actually receives.

    These are not cosmetic. They determine which half of the architecture
    carries the load: IMAGE is dominated by provenance ("when is this from?",
    which has a checkable answer) while TEXT and LINK run into the open-domain
    verification ceiling.
    """

    IMAGE = "image"
    TEXT = "text"
    LINK = "link"
    VIDEO = "video"
    VOICE = "voice"


# --------------------------------------------------------------------------
# Axis 1 — epistemic status (mutually exclusive)
# --------------------------------------------------------------------------


class EpistemicStatus(str, Enum):
    SUPPORTED = "supported"
    REFUTED = "refuted"
    MIXED = "mixed"  # cherry-picked / conflicting
    UNFALSIFIABLE_BY_CONSTRUCTION = "unfalsifiable_by_construction"  # opinion, value, normative
    NOT_YET_RESOLVABLE = "not_yet_resolvable"  # empirical but occluded or not yet occurred
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"  # checkable; record silent or unreachable


#: Statuses a *model* may predict as a class. `INSUFFICIENT_EVIDENCE` is
#: deliberately excluded: it is produced by the abstention policy, not by the
#: classifier. Conflating gold-NEI with system abstention makes accuracy and
#: coverage incomparable, so they are kept apart at the type level.
PREDICTABLE_STATUSES: frozenset[EpistemicStatus] = frozenset(
    {
        EpistemicStatus.SUPPORTED,
        EpistemicStatus.REFUTED,
        EpistemicStatus.MIXED,
        EpistemicStatus.NOT_YET_RESOLVABLE,
    }
)


class AbstainReason(str, Enum):
    NO_ADMISSIBLE_EVIDENCE = "no_admissible_evidence"
    LOW_EVIDENCE_MASS = "low_evidence_mass"
    HIGH_ENTROPY = "high_entropy"
    COORDINATED_SOURCE_PATTERN = "coordinated_source_pattern"
    CONTESTED_AMONG_EXPERTS = "contested_among_experts"
    DEGRADED = "degraded"  # a component failed; NEVER cached
    RETRIEVAL_UNAVAILABLE = "retrieval_unavailable"  # outage; NEVER cached, short TTL


#: Abstentions that describe *our* failure rather than the world's silence.
#: These must never be cached — a search outage is not evidence that the record
#: is empty, and serving it from cache turns a transient fault into a verdict.
UNCACHEABLE_ABSTAINS: frozenset[AbstainReason] = frozenset(
    {AbstainReason.DEGRADED, AbstainReason.RETRIEVAL_UNAVAILABLE}
)


# --------------------------------------------------------------------------
# Axis 2 — communicative frame (independent, co-occurring)
# --------------------------------------------------------------------------


class FrameFlag(str, Enum):
    SATIRE_MARKED = "satire_marked"  # satirical cues survive in the artefact
    SATIRE_ORIGIN_STRIPPED = "satire_origin_stripped"  # registry match, no surviving marker
    OPINION = "opinion"
    MISLEADING_FRAME = "misleading_frame"
    TEMPORALLY_DISPLACED = "temporally_displaced"
    OUT_OF_CONTEXT_MEDIA = "out_of_context_media"
    MANIPULATED_MEDIA = "manipulated_media"
    SYNTHETIC_MEDIA = "synthetic_media"
    SYNTHETIC_TEXT = "synthetic_text"
    CONTESTED_AMONG_EXPERTS = "contested_among_experts"
    UNVERIFIED_ATTRIBUTION = "unverified_attribution"  # claim asserted inside a screenshot
    COORDINATED_SOURCE_PATTERN = "coordinated_source_pattern"
    BACKDATE_SUSPECTED = "backdate_suspected"


#: Flags that are a property of *this presentation*, not of the claim. They are
#: never cached and never inherited across presentations — otherwise a satire
#: flag earned by a marked original launders a cropped repost that carries no
#: marker at all.
PRESENTATION_SCOPED_FLAGS: frozenset[FrameFlag] = frozenset(
    {
        FrameFlag.SATIRE_MARKED,
        FrameFlag.SATIRE_ORIGIN_STRIPPED,
        FrameFlag.UNVERIFIED_ATTRIBUTION,
        FrameFlag.OUT_OF_CONTEXT_MEDIA,
    }
)


# --------------------------------------------------------------------------
# Three-valued signals
# --------------------------------------------------------------------------


class SignalStatus(str, Enum):
    PRESENT = "present"
    #: Genuinely absent, and the absence carries information (e.g. an image with
    #: no C2PA manifest, where absence is weak-but-real evidence).
    ABSENT_INFORMATIVE = "absent_informative"
    #: Absent because something failed — timeout, OOM, load-shed, model not
    #: installed. Must be marginalised out of the posterior, never scored.
    ABSENT_UNINFORMATIVE = "absent_uninformative"


@dataclass(frozen=True, slots=True)
class Signal(Generic[T]):
    status: SignalStatus
    value: T | None = None
    reason_code: str | None = None

    @classmethod
    def present(cls, value: T) -> Signal[T]:
        return cls(SignalStatus.PRESENT, value)

    @classmethod
    def absent_informative(cls, reason: str) -> Signal[T]:
        return cls(SignalStatus.ABSENT_INFORMATIVE, None, reason)

    @classmethod
    def unavailable(cls, reason: str) -> Signal[T]:
        return cls(SignalStatus.ABSENT_UNINFORMATIVE, None, reason)

    @property
    def is_usable(self) -> bool:
        """True when this signal may enter the posterior at all."""
        return self.status is not SignalStatus.ABSENT_UNINFORMATIVE

    @property
    def degraded(self) -> bool:
        return self.status is SignalStatus.ABSENT_UNINFORMATIVE


# --------------------------------------------------------------------------
# Claims
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Attribution:
    """`X said Y` is two independent claims: did X say it, and is it true.

    A flat taxonomy resolves an accurate quotation of a falsehood to SUPPORTED
    and thereby endorses the post. Both slots must be filled before display.
    """

    speaker: str
    utterance: str


@dataclass(frozen=True, slots=True)
class FactSignature:
    """Exact-match component of the cache key.

    Dense embeddings are weakest on precisely the tokens that flip a verdict:
    numerals, entities, dates and negation. "1 in 10,000" and "1 in 1,000" sit
    at cosine ~0.98 with opposite correct answers. Semantic proximity may
    therefore only *narrow* a cache lookup; this signature must match exactly.
    """

    entities: tuple[str, ...]
    numerals: tuple[str, ...]
    temporal_anchor: str | None
    negated: bool

    def key(self) -> str:
        import hashlib

        raw = "|".join(
            [
                ",".join(sorted(self.entities)),
                ",".join(sorted(self.numerals)),
                self.temporal_anchor or "",
                "neg" if self.negated else "pos",
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class ClaimSource(str, Enum):
    TEXT = "text"
    OCR = "ocr"
    ASR = "asr"
    PRESUPPOSITION = "presupposition"
    DEPICTION = "depiction"


@dataclass(slots=True)
class Claim:
    id: str = field(default_factory=lambda: new_id("clm"))
    text: str = ""
    #: Surrounding text. A decontextualised claim is unverifiable, and stripping
    #: context is the mechanism behind the documented harms of aggressive
    #: decomposition.
    context: str = ""
    origin: ClaimSource = ClaimSource.TEXT
    entities: tuple[str, ...] = ()
    numerals: tuple[str, ...] = ()
    dates: tuple[str, ...] = ()
    negated: bool = False
    check_worthiness: float = 0.0
    attribution: Attribution | None = None
    #: True for the implicit assertion carried by every posted photograph:
    #: "this image is a photographic record of the thing described".
    is_depiction_claim: bool = False

    def signature(self) -> FactSignature:
        return FactSignature(
            entities=tuple(sorted(self.entities)),
            numerals=tuple(sorted(self.numerals)),
            temporal_anchor=self.dates[0] if self.dates else None,
            negated=self.negated,
        )


# --------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------


class Stance(str, Enum):
    SUPPORTS = "supports"
    REFUTES = "refutes"
    NEUTRAL = "neutral"
    INSUFFICIENT = "insufficient"


class SourceTier(str, Enum):
    """Deliberately coarse and deliberately not a single reliability scalar.

    Domain reputation must never be the sole reason a claim is called false: a
    reputable outlet can publish an error and a low-reputation one can be right.
    Tier bounds how much *independent mass* an item may contribute; it does not
    decide the verdict.
    """

    PRIMARY = "primary"  # the entity itself, official registry, court record
    ESTABLISHED = "established"  # named byline, corrections record
    UNKNOWN = "unknown"  # default; UGC surfaces never inherit their host's tier
    LOW_TRUST = "low_trust"  # content-farm / pollution signals


class InadmissibleReason(str, Enum):
    #: Content derives from the claim under analysis. This — not recency — is
    #: the correct exclusion. A strict "must predate the claim" rule empties the
    #: evidence set for any breaking story, which is the exact window the
    #: product exists to serve.
    DERIVED_FROM_CLAIM = "derived_from_claim"
    NO_ATTESTED_DATE = "no_attested_date"
    POLLUTION_HEURISTIC = "pollution_heuristic"
    #: Only applied under the AVerImaTeC benchmark flag, never in production.
    POSTDATES_CLAIM_BENCHMARK_MODE = "postdates_claim_benchmark_mode"


@dataclass(slots=True)
class EvidenceItem:
    id: str = field(default_factory=lambda: new_id("ev"))
    url: str = ""
    domain: str = ""
    title: str = ""
    passage: str = ""
    #: What the page claims about itself. Attacker-controlled; may lower
    #: confidence but may never establish precedence.
    asserted_date: datetime | None = None
    #: Minimum over independent observers (archive first-capture, CommonCrawl,
    #: our own first-seen index, RDAP, Certificate Transparency).
    attested_first_seen: datetime | None = None
    source_tier: SourceTier = SourceTier.UNKNOWN
    #: Does this domain have indexed coverage of this entity dated *before* the
    #: claim? Aging a domain is cheap; aging topic-specific coverage across
    #: every entity you might later target is not.
    prior_presence: bool = False
    cites_unlocatable_primary: bool = False
    retrieval_score: float = 0.0
    rerank_score: float = 0.0
    stance: Stance = Stance.INSUFFICIENT
    stance_confidence: float = 0.0
    #: True when this item was reached only by a negation-seeking query
    #: ("X debunked"). Such queries have near-zero organic competition on novel
    #: claims, so their results may never alone license a REFUTED verdict.
    from_negation_query: bool = False
    admissible: bool = True
    inadmissible_reason: InadmissibleReason | None = None
    retrieved_at: datetime = field(default_factory=utcnow)

    @property
    def effective_date(self) -> datetime | None:
        """Attested observation wins; self-assertion is never authoritative."""
        return self.attested_first_seen or self.asserted_date


class DerivationRelation(str, Enum):
    NEAR_DUPLICATE = "near_duplicate"
    QUOTES = "quotes"
    TRANSLATES = "translates"
    SHARES_UPSTREAM_SOURCE = "shares_upstream_source"
    DERIVED_FROM_CLAIM = "derived_from_claim"


#: Relations detectable at high precision today. `TRANSLATES` and LLM-mediated
#: paraphrase detection are research problems and stay off the critical path
#: until edge-level precision is measured against the annotated gold set.
HIGH_PRECISION_RELATIONS: frozenset[DerivationRelation] = frozenset(
    {
        DerivationRelation.NEAR_DUPLICATE,
        DerivationRelation.QUOTES,
        DerivationRelation.SHARES_UPSTREAM_SOURCE,
    }
)


@dataclass(frozen=True, slots=True)
class DerivationEdge:
    src: str
    dst: str
    relation: DerivationRelation
    confidence: float


# --------------------------------------------------------------------------
# Verdict & analysis
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Verdict:
    status: EpistemicStatus
    posterior: dict[EpistemicStatus, float]
    #: Dependence-corrected evidence mass (see independence.mass). Reported
    #: separately from the posterior because it is the quantity the user can
    #: actually act on: "6 sites, all tracing to one wire report".
    evidence_mass: float = 0.0
    raw_evidence_count: int = 0
    abstained: bool = False
    abstain_reason: AbstainReason | None = None

    @property
    def cacheable(self) -> bool:
        return not (self.abstained and self.abstain_reason in UNCACHEABLE_ABSTAINS)


@dataclass(slots=True)
class Degradation:
    """Which components failed, so the aggregator can refuse rather than guess."""

    failures: list[str] = field(default_factory=list)

    def record(self, component: str, reason: str) -> None:
        self.failures.append(f"{component}:{reason}")

    @property
    def count(self) -> int:
        return len(self.failures)


@dataclass(slots=True)
class Analysis:
    id: str = field(default_factory=lambda: new_id("ana"))
    input_kind: InputKind = InputKind.TEXT
    claims: list[Claim] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    edges: list[DerivationEdge] = field(default_factory=list)
    verdict: Verdict | None = None
    frame_flags: set[FrameFlag] = field(default_factory=set)
    degradation: Degradation = field(default_factory=Degradation)
    #: Populated for image inputs. The highest-precision output the system
    #: produces, and the one that does not depend on resolving truth at all.
    first_seen: Signal[datetime] = field(default_factory=lambda: Signal.unavailable("not_run"))
    created_at: datetime = field(default_factory=utcnow)
    pipeline_version: str = "0"

    @property
    def admissible_evidence(self) -> list[EvidenceItem]:
        return [e for e in self.evidence if e.admissible]

    @property
    def cacheable(self) -> bool:
        if self.degradation.count > 0:
            return False
        return self.verdict is None or self.verdict.cacheable
