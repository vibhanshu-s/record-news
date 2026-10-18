"""Evaluation metrics for selective, calibrated verification.

Written to answer specific methodological objections rather than to produce
publishable-looking numbers:

*   **Risk-coverage / AURC is the headline**, not accuracy. Given a published
    ceiling around 0.63 on real-world claim verification, the honest question is
    not "how accurate?" but "at what coverage can error be held below X?".
*   **ECE is a diagnostic, never a gate.** The plug-in binned estimator is
    biased; under *perfect* calibration at n=500 with 10 equal-width bins it
    reads ~0.05, so a threshold of "ECE <= 0.05" is decidable by choosing the
    bin count. Equal-mass binning plus a bootstrap CI plus an explicit noise
    floor make that visible. Brier is the gate, because it is unbiased and
    strictly proper.
*   **Murphy decomposition is reported alongside Brier.** Shrinkage buys
    reliability by destroying resolution. A bare Brier or ECE improvement is
    exactly what a free temperature scalar produces, with no independence
    modelling anywhere -- which is the confound that makes an uncontrolled
    calibration claim worthless.
*   **Every delta ships with a paired bootstrap CI, and every null result ships
    with its MDE**, so "no difference" is distinguishable from "no power".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

Array = np.ndarray


# --------------------------------------------------------------------------
# Selective prediction
# --------------------------------------------------------------------------


@dataclass(slots=True)
class RiskCoveragePoint:
    coverage: float
    risk: float
    threshold: float


@dataclass(slots=True)
class RiskCoverageCurve:
    points: list[RiskCoveragePoint] = field(default_factory=list)
    aurc: float = 0.0

    def risk_at_coverage(self, target: float) -> float | None:
        """Empirical risk at the largest coverage <= target."""
        eligible = [p for p in self.points if p.coverage <= target]
        return max(eligible, key=lambda p: p.coverage).risk if eligible else None

    def coverage_at_risk(self, max_risk: float) -> float:
        """Largest coverage whose risk stays within budget. The product number."""
        ok = [p for p in self.points if p.risk <= max_risk]
        return max((p.coverage for p in ok), default=0.0)


def risk_coverage_curve(confidence: Array, correct: Array) -> RiskCoverageCurve:
    """Sweep an accept-threshold over confidence, most-confident first.

    ``confidence`` is higher-is-more-confident. Pass ``-entropy`` if working
    from entropies.
    """
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    if confidence.size == 0:
        return RiskCoverageCurve()

    order = np.argsort(-confidence)
    ordered_correct = correct[order]
    ordered_conf = confidence[order]

    n = len(ordered_correct)
    cum_err = np.cumsum(~ordered_correct)
    k = np.arange(1, n + 1)
    risks = cum_err / k
    coverages = k / n

    points = [
        RiskCoveragePoint(float(c), float(r), float(t))
        for c, r, t in zip(coverages, risks, ordered_conf, strict=True)
    ]
    # AURC = mean risk over all coverage levels (Geifman & El-Yaniv).
    aurc = float(np.mean(risks))
    return RiskCoverageCurve(points=points, aurc=aurc)


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


@dataclass(slots=True)
class CalibrationReport:
    brier: float
    ece: float
    ece_ci: tuple[float, float]
    #: Expected ECE of a *perfectly calibrated* system at this n and bin count.
    #: An ECE at or below this is indistinguishable from perfect.
    ece_noise_floor: float
    reliability: float
    resolution: float
    uncertainty: float
    n: int
    n_bins: int

    @property
    def ece_is_meaningful(self) -> bool:
        return self.ece > self.ece_noise_floor

    def summary(self) -> str:
        flag = "" if self.ece_is_meaningful else "  (at/below noise floor -- not meaningful)"
        return (
            f"n={self.n}  Brier={self.brier:.4f}  "
            f"ECE={self.ece:.4f} [{self.ece_ci[0]:.4f}, {self.ece_ci[1]:.4f}] "
            f"floor={self.ece_noise_floor:.4f}{flag}\n"
            f"  Murphy: reliability={self.reliability:.4f} (lower better)  "
            f"resolution={self.resolution:.4f} (higher better)  "
            f"uncertainty={self.uncertainty:.4f}"
        )


def brier_score(probs: Array, outcomes: Array) -> float:
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    return float(np.mean((probs - outcomes) ** 2))


def equal_mass_bins(probs: Array, n_bins: int) -> list[Array]:
    """Equal-mass (adaptive) binning.

    Equal-width bins leave most bins nearly empty when predictions concentrate,
    which inflates ECE variance and is the main lever that makes a naive ECE
    threshold gameable.
    """
    probs = np.asarray(probs, dtype=float)
    n = len(probs)
    if n == 0:
        return []
    n_bins = max(1, min(n_bins, n))
    order = np.argsort(probs)
    return [np.asarray(chunk) for chunk in np.array_split(order, n_bins) if len(chunk) > 0]


def expected_calibration_error(probs: Array, outcomes: Array, n_bins: int = 10) -> float:
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    n = len(probs)
    if n == 0:
        return 0.0
    total = 0.0
    for idx in equal_mass_bins(probs, n_bins):
        conf = float(np.mean(probs[idx]))
        acc = float(np.mean(outcomes[idx]))
        total += (len(idx) / n) * abs(conf - acc)
    return total


def ece_noise_floor(
    probs: Array,
    n_bins: int = 10,
    trials: int = 200,
    seed: int = 0,
    percentile: float = 95.0,
) -> float:
    """ECE a *perfectly calibrated* system would still report, by simulation.

    Draws synthetic outcomes from the predicted probabilities themselves -- so
    the simulated system is calibrated by construction -- and measures what the
    estimator reports anyway.

    Returns a high percentile rather than the mean: a single evaluation run is
    one draw from this distribution, so comparing it against the *mean* flags
    roughly half of all perfectly-calibrated systems as miscalibrated. The 95th
    percentile answers the question actually being asked -- is this ECE beyond
    what estimator noise plausibly produces?
    """
    probs = np.asarray(probs, dtype=float)
    if probs.size == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    vals = [
        expected_calibration_error(probs, rng.binomial(1, probs).astype(float), n_bins)
        for _ in range(trials)
    ]
    return float(np.percentile(vals, percentile))


def murphy_decomposition(
    probs: Array, outcomes: Array, n_bins: int = 10
) -> tuple[float, float, float]:
    """Brier = reliability - resolution + uncertainty.

    Reported because a system that shrinks everything toward the base rate
    improves reliability while destroying resolution, and a headline Brier hides
    the trade entirely.
    """
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    n = len(probs)
    if n == 0:
        return 0.0, 0.0, 0.0

    base = float(np.mean(outcomes))
    uncertainty = base * (1 - base)

    reliability = 0.0
    resolution = 0.0
    for idx in equal_mass_bins(probs, n_bins):
        w = len(idx) / n
        conf = float(np.mean(probs[idx]))
        acc = float(np.mean(outcomes[idx]))
        reliability += w * (conf - acc) ** 2
        resolution += w * (acc - base) ** 2
    return reliability, resolution, uncertainty


def calibration_report(
    probs: Array, outcomes: Array, n_bins: int = 10, n_boot: int = 2000, seed: int = 0
) -> CalibrationReport:
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    n = len(probs)

    ece = expected_calibration_error(probs, outcomes, n_bins)
    rel, res, unc = murphy_decomposition(probs, outcomes, n_bins)

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot if n > 1 else 0):
        idx = rng.integers(0, n, n)
        boots.append(expected_calibration_error(probs[idx], outcomes[idx], n_bins))
    ci = (
        (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
        if boots
        else (0.0, 0.0)
    )

    return CalibrationReport(
        brier=brier_score(probs, outcomes),
        ece=ece,
        ece_ci=ci,
        ece_noise_floor=ece_noise_floor(probs, n_bins, seed=seed),
        reliability=rel,
        resolution=res,
        uncertainty=unc,
        n=n,
        n_bins=n_bins,
    )


# --------------------------------------------------------------------------
# Significance and power
# --------------------------------------------------------------------------


@dataclass(slots=True)
class ComparisonResult:
    delta: float
    ci: tuple[float, float]
    p_value: float
    n: int
    mde: float
    significant: bool

    def summary(self) -> str:
        verdict = "significant" if self.significant else "NOT significant"
        return (
            f"delta={self.delta:+.4f}  95% CI [{self.ci[0]:+.4f}, {self.ci[1]:+.4f}]  "
            f"p={self.p_value:.4f}  n={self.n}  MDE={self.mde:.4f}  -> {verdict}"
        )


def paired_bootstrap(
    a_correct: Array, b_correct: Array, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05
) -> ComparisonResult:
    """Paired bootstrap over items -- the correct test for two systems on one set."""
    a = np.asarray(a_correct, dtype=float)
    b = np.asarray(b_correct, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired comparison requires equal-length arrays")
    n = len(a)
    if n == 0:
        return ComparisonResult(0.0, (0.0, 0.0), 1.0, 0, 0.0, False)

    observed = float(np.mean(a) - np.mean(b))
    rng = np.random.default_rng(seed)
    diffs = a - b
    boots = np.array([np.mean(diffs[rng.integers(0, n, n)]) for _ in range(n_boot)])

    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    # Two-sided bootstrap p: how often the resampled difference crosses zero.
    p = float(2 * min(np.mean(boots <= 0), np.mean(boots >= 0)))
    p = min(1.0, p)

    return ComparisonResult(
        delta=observed,
        ci=(lo, hi),
        p_value=p,
        n=n,
        mde=mcnemar_mde(n, discordance=float(np.mean(diffs != 0)) or 0.15),
        significant=(lo > 0 or hi < 0),
    )


def mcnemar_test(a_correct: Array, b_correct: Array) -> float:
    """Exact-ish McNemar p-value on discordant pairs (binomial, two-sided)."""
    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    # Two-sided binomial tail at p=0.5.
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def mcnemar_mde(n: int, discordance: float = 0.15, alpha: float = 0.05, power: float = 0.80) -> float:
    """Minimum detectable effect for a paired design.

    Reported next to every null result. Without it, "no significant difference"
    is indistinguishable from "we could never have detected one" -- and at the
    sample sizes public fact-verification datasets provide, it usually is the
    latter.
    """
    if n <= 0 or discordance <= 0:
        return 1.0
    z_a, z_b = 1.959963985, 0.8416212336  # alpha=.05 two-sided, power=.80
    return float((z_a + z_b) * math.sqrt(discordance / n))


def required_n(mde: float, discordance: float = 0.15, alpha: float = 0.05, power: float = 0.80) -> int:
    """Inverse of `mcnemar_mde` -- size the test set from the effect you need."""
    if mde <= 0:
        return 0
    z_a, z_b = 1.959963985, 0.8416212336
    return math.ceil(discordance * ((z_a + z_b) / mde) ** 2)


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Holm-Bonferroni for the confirmatory family.

    Confirmatory hypotheses go here; everything else is exploratory and belongs
    under FDR control. With ~8 ablations x 4 metrics x 6 splits, uncorrected
    testing yields roughly ten spurious 'significant' results -- which will be
    found, and believed.
    """
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, bool] = {}
    rejected_so_far = True
    for i, (name, p) in enumerate(ordered):
        threshold = alpha / (m - i)
        if rejected_so_far and p <= threshold:
            out[name] = True
        else:
            rejected_so_far = False
            out[name] = False
    return out


def benjamini_hochberg(p_values: dict[str, float], q: float = 0.10) -> dict[str, bool]:
    """BH-FDR for the exploratory family."""
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    cutoff_idx = -1
    for i, (_, p) in enumerate(ordered, start=1):
        if p <= (i / m) * q:
            cutoff_idx = i
    return {name: (i <= cutoff_idx) for i, (name, _) in enumerate(ordered, start=1)}
