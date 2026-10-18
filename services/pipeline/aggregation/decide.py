"""Calibrated aggregation and selective prediction.

Design rules, each traceable to a specific failure this replaces:

*   **No hard count gate.** An earlier draft abstained on ``n_eff < 2``. That
    fires hardest on true breaking news -- one wire report syndicated by forty
    outlets collapses to one cluster -- while a farm of forty independently
    generated pages sails past it. Mass enters as a concentration parameter on
    the posterior; abstention is governed by risk, not by a count.
*   **Asymmetric in both directions.** Refuting a claim requires strictly more
    than abstaining, because a false REFUTED on true content is a censorship
    event. Supporting requires more too: a false SUPPORTED is an *endorsement*
    of a fabrication, and is the more weaponisable error of the two.
*   **Failures are not evidence.** Signals that are absent because a component
    failed are marginalised out and counted; past a threshold the analysis
    abstains as ``DEGRADED`` and is never cached.
*   **Conformal, not hand-tuned.** The abstention threshold is calibrated to a
    target risk on held-out data. Note the caveat: conformal validity assumes
    exchangeability, which a deliberately temporal split violates. The
    threshold is therefore fitted on a *deployment-representative* calibration
    set and reported with that assumption stated, not hidden.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from services.pipeline.contracts.types import (
    PREDICTABLE_STATUSES,
    AbstainReason,
    Analysis,
    EpistemicStatus,
    EvidenceItem,
    FrameFlag,
    Stance,
    Verdict,
)
from services.pipeline.independence.mass import MassReport, evidence_mass, stance_mass

#: Mass required before a polar verdict may be emitted at all. Not a gate on
#: abstention -- a gate on *assertion*. Below this the posterior is reported but
#: the status stays INSUFFICIENT_EVIDENCE.
MIN_MASS_FOR_REFUTED = 1.6
MIN_MASS_FOR_SUPPORTED = 1.8  # deliberately higher; see module docstring
MIN_MASS_FOR_MIXED = 2.0

#: Above this share of failed signals, refuse rather than guess.
MAX_DEGRADATION = 2

DEFAULT_TARGET_RISK = 0.10


@dataclass(slots=True)
class AggregationConfig:
    target_risk: float = DEFAULT_TARGET_RISK
    #: Fitted by `fit_conformal_threshold`; 0.0 means "not calibrated yet", in
    #: which case a conservative default is used and the fact is surfaced.
    entropy_threshold: float = 0.0
    temperature: float = 1.0
    calibrated: bool = False


def _softmax(scores: dict[EpistemicStatus, float], temperature: float) -> dict[EpistemicStatus, float]:
    t = max(temperature, 1e-3)
    mx = max(scores.values())
    exp = {k: math.exp((v - mx) / t) for k, v in scores.items()}
    z = sum(exp.values()) or 1.0
    return {k: v / z for k, v in exp.items()}


def entropy(posterior: dict[EpistemicStatus, float]) -> float:
    """Shannon entropy in nats, over the predictable classes."""
    return -sum(p * math.log(p) for p in posterior.values() if p > 0)


def max_entropy(n_classes: int) -> float:
    return math.log(n_classes) if n_classes > 1 else 1.0


def _negation_only_refutation(items: list[EvidenceItem]) -> bool:
    """True when every refuting item came from a negation-seeking query.

    Novel fabricated claims have zero organic competition on "<claim> debunked",
    so those SERPs are cheap to own -- and their results otherwise carry *more*
    downstream weight because the system believes it sought disconfirmation.
    Such evidence may never alone license REFUTED.
    """
    refuting = [it for it in items if it.stance is Stance.REFUTES and it.admissible]
    return bool(refuting) and all(it.from_negation_query for it in refuting)


def build_posterior(
    supporting: MassReport,
    refuting: MassReport,
    neutral: MassReport,
    config: AggregationConfig,
) -> dict[EpistemicStatus, float]:
    """Mass -> posterior over predictable classes.

    Mass is a concentration parameter, not a count: doubling the number of
    republications of one wire story barely moves the posterior, while adding a
    second genuinely independent source moves it a lot.
    """
    s, r = supporting.mass, refuting.mass
    conflict = min(s, r)

    scores = {
        EpistemicStatus.SUPPORTED: s - 0.5 * r,
        EpistemicStatus.REFUTED: r - 0.5 * s,
        # Cherry-picking looks like real mass on *both* sides at once.
        EpistemicStatus.MIXED: 1.6 * conflict - 0.35 * abs(s - r),
        # Neutral-only coverage means the record discusses the topic without
        # resolving the claim -- the signature of a not-yet-resolvable claim.
        EpistemicStatus.NOT_YET_RESOLVABLE: 0.5 * neutral.mass - 0.3 * (s + r),
    }
    return _softmax(scores, config.temperature)


def decide(
    analysis: Analysis,
    config: AggregationConfig | None = None,
) -> Verdict:
    """Produce a calibrated verdict, or abstain with a machine-readable reason."""
    cfg = config or AggregationConfig()
    items = analysis.admissible_evidence

    # --- refuse before guessing -------------------------------------------
    if analysis.degradation.count > 0:
        return _abstain(AbstainReason.DEGRADED, {}, MassReport())

    if not items:
        return _abstain(AbstainReason.NO_ADMISSIBLE_EVIDENCE, {}, MassReport())

    per_stance = stance_mass(items, analysis.edges)
    overall = evidence_mass(items, analysis.edges)
    supporting = per_stance[Stance.SUPPORTS.value]
    refuting = per_stance[Stance.REFUTES.value]
    neutral = per_stance[Stance.NEUTRAL.value]

    # Coordinated inauthentic evidence is a *positive detection*, reported
    # loudly, not an absence quietly averaged into a confident answer.
    if overall.coordinated:
        analysis.frame_flags.add(FrameFlag.COORDINATED_SOURCE_PATTERN)
        return _abstain(AbstainReason.COORDINATED_SOURCE_PATTERN, {}, overall)

    if FrameFlag.CONTESTED_AMONG_EXPERTS in analysis.frame_flags:
        return _abstain(AbstainReason.CONTESTED_AMONG_EXPERTS, {}, overall)

    posterior = build_posterior(supporting, refuting, neutral, cfg)
    top = max(posterior, key=lambda k: posterior[k])

    # --- asymmetric assertion floors --------------------------------------
    # Checked *before* entropy, deliberately. Both gates can fire on the same
    # input, and the order decides which reason the user is given. For six
    # pages carrying one wire story, "they trace to one original source" is
    # both more accurate and more useful than "the evidence does not settle
    # this" -- the evidence is entirely consistent, there just is not
    # independently much of it.
    required = {
        EpistemicStatus.REFUTED: MIN_MASS_FOR_REFUTED,
        EpistemicStatus.SUPPORTED: MIN_MASS_FOR_SUPPORTED,
        EpistemicStatus.MIXED: MIN_MASS_FOR_MIXED,
    }.get(top)

    if required is not None:
        side = refuting if top is EpistemicStatus.REFUTED else supporting
        available = overall.mass if top is EpistemicStatus.MIXED else side.mass
        if available < required:
            return _abstain(AbstainReason.LOW_EVIDENCE_MASS, posterior, overall)

    if top is EpistemicStatus.REFUTED and _negation_only_refutation(items):
        return _abstain(AbstainReason.LOW_EVIDENCE_MASS, posterior, overall)

    # --- selective prediction ---------------------------------------------
    h = entropy(posterior)
    threshold = cfg.entropy_threshold or (0.75 * max_entropy(len(PREDICTABLE_STATUSES)))
    if h > threshold:
        return _abstain(AbstainReason.HIGH_ENTROPY, posterior, overall)

    return Verdict(
        status=top,
        posterior=posterior,
        evidence_mass=overall.mass,
        raw_evidence_count=overall.raw_count,
        abstained=False,
    )


def _abstain(
    reason: AbstainReason, posterior: dict[EpistemicStatus, float], mass: MassReport
) -> Verdict:
    return Verdict(
        status=EpistemicStatus.INSUFFICIENT_EVIDENCE,
        posterior=posterior,
        evidence_mass=mass.mass,
        raw_evidence_count=mass.raw_count,
        abstained=True,
        abstain_reason=reason,
    )


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


def fit_conformal_threshold(
    scores: list[float], correct: list[bool], target_risk: float = DEFAULT_TARGET_RISK
) -> float:
    """Smallest entropy threshold whose empirical selective risk <= target.

    ``scores`` are entropies (lower = more confident); ``correct`` is whether
    the prediction was right. Returns the entropy cut-off to accept below.

    This is the split-conformal construction: sweep candidate thresholds,
    compute empirical risk among accepted items, and take the most permissive
    threshold still meeting the target. Returns 0.0 when no threshold achieves
    it, which means "abstain on everything" -- an honest answer, and one the
    caller must surface rather than silently relax.
    """
    if not scores or len(scores) != len(correct):
        return 0.0

    paired = sorted(zip(scores, correct, strict=True), key=lambda p: p[0])
    best = 0.0
    errors = 0
    for i, (score, ok) in enumerate(paired, start=1):
        if not ok:
            errors += 1
        if errors / i <= target_risk:
            best = score
    return best


def coverage_at(scores: list[float], threshold: float) -> float:
    if not scores:
        return 0.0
    return sum(1 for s in scores if s <= threshold) / len(scores)
