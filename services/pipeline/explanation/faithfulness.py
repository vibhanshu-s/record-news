"""Citation faithfulness gate.

Named precisely, because the name it had before overclaimed. This gate
certifies that every assertion shown to a user traces to a retrieved evidence
object or a computed field. **It says nothing about whether those objects are
true.** An injection sitting inside a retrieved page *is* a real evidence object
with a real id: it cites cleanly, entails cleanly, and passes. Defence against
evidence-level injection lives in admissibility and independence, not here, and
conflating the two produces a false sense of coverage.

Three design details that matter:

*   **Two assertion classes.** Evidence-derived assertions must entail from a
    cited object. System-derived assertions ("6 sources, all tracing to one
    upstream") must match a *computed field* -- they are checked against the
    record, not by entailment, because no retrieved passage will ever contain
    them. Without this split the system structurally cannot state its own
    independence finding.

*   **Discourse-aware dropping.** Dropping an unsupported clause is not
    meaning-preserving. "Three outlets report X, though none independently
    confirmed it" minus its second clause is *more* wrong than silence. Failing
    spans that are negations, hedges, or contrastive clauses escalate to
    whole-explanation replacement rather than partial removal.

*   **Honest metrics.** Measuring faithfulness on post-drop output, using the
    component that did the dropping, reports ~1.0 by construction -- including
    when the gate is broken. Pre-drop faithfulness and drop rate are reported
    separately, and the acceptance criterion is a human audit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from services.pipeline.contracts.types import EvidenceItem

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CITATION = re.compile(r"\[(ev_[a-f0-9]+)\]")

#: Markers whose removal inverts or unbalances meaning.
_CONTRASTIVE = re.compile(
    r"\b(?:however|though|although|but|yet|nonetheless|nevertheless|whereas|"
    r"despite|in contrast|on the other hand)\b",
    re.IGNORECASE,
)
_HEDGE = re.compile(
    r"\b(?:may|might|could|possibly|reportedly|allegedly|appears|seems|"
    r"unconfirmed|not independently|no evidence)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(r"\b(?:not|no|never|none|neither|nor|without|failed to)\b", re.IGNORECASE)


class AssertionClass(str, Enum):
    EVIDENCE_DERIVED = "evidence_derived"
    SYSTEM_DERIVED = "system_derived"


class GateOutcome(str, Enum):
    PASSED = "passed"
    PARTIAL_DROP = "partial_drop"
    #: Too much removed, or a meaning-critical span failed. The generated prose
    #: is discarded and the evidence table is rendered from a template instead.
    TEMPLATE_FALLBACK = "template_fallback"


@dataclass(slots=True)
class Assertion:
    text: str
    cls: AssertionClass
    cited_ids: tuple[str, ...] = ()
    supported: bool = False
    meaning_critical: bool = False
    reason: str = ""


@dataclass(slots=True)
class GateReport:
    outcome: GateOutcome
    text: str
    assertions: list[Assertion] = field(default_factory=list)
    #: Faithfulness of what the model actually produced, before any removal.
    #: This is the number that measures the generator; the post-gate number
    #: measures only the gate.
    pre_drop_faithfulness: float = 1.0
    drop_rate: float = 0.0

    @property
    def dropped(self) -> list[Assertion]:
        return [a for a in self.assertions if not a.supported]


class EntailmentChecker(Protocol):
    """Swap point for an NLI model. The default is lexical overlap."""

    def entails(self, premise: str, hypothesis: str) -> bool: ...


class LexicalEntailment:
    """Conservative overlap check.

    Errs toward *rejecting*: an unsupported assertion that survives is shown to
    a user as cited fact, while a wrongly-dropped one costs only fluency.
    """

    def __init__(self, threshold: float = 0.55) -> None:
        self.threshold = threshold

    def entails(self, premise: str, hypothesis: str) -> bool:
        p = set(re.findall(r"\w+", premise.lower()))
        h = set(re.findall(r"\w+", hypothesis.lower()))
        h = {t for t in h if len(t) > 2}
        if not h:
            return False
        return len(p & h) / len(h) >= self.threshold


def classify(sentence: str) -> AssertionClass:
    """System-derived assertions talk about the evidence set, not the world."""
    lowered = sentence.lower()
    markers = (
        "independent source",
        "trace to",
        "traces to",
        "first seen",
        "first appeared",
        "sources carry",
        "sites carry",
        "evidence mass",
        "no fact-check",
        "coordinated",
        "syndicat",
    )
    return (
        AssertionClass.SYSTEM_DERIVED
        if any(m in lowered for m in markers)
        else AssertionClass.EVIDENCE_DERIVED
    )


def is_meaning_critical(sentence: str) -> bool:
    return bool(
        _CONTRASTIVE.search(sentence) or _HEDGE.search(sentence) or _NEGATION.search(sentence)
    )


def verify(
    explanation: str,
    evidence: list[EvidenceItem],
    computed_fields: dict[str, str] | None = None,
    *,
    checker: EntailmentChecker | None = None,
    max_drop_rate: float = 0.30,
) -> GateReport:
    """Verify an explanation against evidence objects and computed fields."""
    checker = checker or LexicalEntailment()
    computed = computed_fields or {}
    by_id = {e.id: e for e in evidence}

    sentences = [s.strip() for s in _SENT_SPLIT.split(explanation) if s.strip()]
    if not sentences:
        return GateReport(GateOutcome.TEMPLATE_FALLBACK, "", [], 0.0, 1.0)

    assertions: list[Assertion] = []
    for sentence in sentences:
        cls = classify(sentence)
        cited = tuple(_CITATION.findall(sentence))
        bare = _CITATION.sub("", sentence).strip()
        critical = is_meaning_critical(sentence)

        if cls is AssertionClass.SYSTEM_DERIVED:
            # Checked against the record. Every numeric literal in the sentence
            # must appear among the computed fields.
            numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", bare))
            known = set(computed.values())
            supported = not numbers or numbers.issubset(known)
            reason = "" if supported else "system-derived value not in computed record"
        else:
            if not cited:
                supported, reason = False, "no citation"
            else:
                premises = [by_id[c].passage for c in cited if c in by_id]
                if not premises:
                    supported, reason = False, "citation does not resolve to a retrieved object"
                else:
                    supported = any(checker.entails(p, bare) for p in premises)
                    reason = "" if supported else "not entailed by cited evidence"

        assertions.append(
            Assertion(sentence, cls, cited, supported, critical, reason)
        )

    total = len(assertions)
    failed = [a for a in assertions if not a.supported]
    drop_rate = len(failed) / total
    pre_drop = 1.0 - drop_rate

    # A meaning-critical failure cannot be repaired by deletion.
    if any(a.meaning_critical for a in failed):
        return GateReport(
            GateOutcome.TEMPLATE_FALLBACK, "", assertions, pre_drop, drop_rate
        )

    if drop_rate > max_drop_rate:
        return GateReport(
            GateOutcome.TEMPLATE_FALLBACK, "", assertions, pre_drop, drop_rate
        )

    kept = " ".join(a.text for a in assertions if a.supported)
    outcome = GateOutcome.PASSED if not failed else GateOutcome.PARTIAL_DROP
    return GateReport(outcome, kept, assertions, pre_drop, drop_rate)


def render_template(
    evidence: list[EvidenceItem], computed_fields: dict[str, str] | None = None
) -> str:
    """Deterministic fallback. No model, no prose, no room to hallucinate."""
    computed = computed_fields or {}
    lines: list[str] = []

    if "first_seen" in computed:
        lines.append(f"First seen online: {computed['first_seen']}.")
    if "sources" in computed and "independent" in computed:
        lines.append(
            f"{computed['sources']} sources carry this; "
            f"{computed['independent']} independent after tracing republication."
        )

    admissible = [e for e in evidence if e.admissible][:5]
    if admissible:
        lines.append("Evidence:")
        for e in admissible:
            date = e.effective_date.date().isoformat() if e.effective_date else "date unknown"
            lines.append(f"  - [{e.stance.value}] {e.domain} ({date}): {e.title[:90]}")
    else:
        lines.append("No admissible evidence was found. This is not the same as the claim being false.")

    return "\n".join(lines)
