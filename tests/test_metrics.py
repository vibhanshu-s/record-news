"""Evaluation metrics.

These tests exist to keep the evaluation honest rather than to check
arithmetic. The ECE noise-floor tests in particular encode a finding from
review: a threshold of "ECE <= 0.05" is met or missed by choosing the bin
count at the sample sizes public fact-verification datasets actually provide.
"""

from __future__ import annotations

import numpy as np

from ml.evaluation.metrics import (
    benjamini_hochberg,
    brier_score,
    calibration_report,
    ece_noise_floor,
    expected_calibration_error,
    holm_bonferroni,
    mcnemar_mde,
    mcnemar_test,
    murphy_decomposition,
    paired_bootstrap,
    required_n,
    risk_coverage_curve,
)


class TestRiskCoverage:
    def test_perfect_ranking_gives_zero_risk_at_low_coverage(self):
        conf = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
        correct = np.array([True, True, True, False, False])
        curve = risk_coverage_curve(conf, correct)
        assert curve.risk_at_coverage(0.6) == 0.0

    def test_coverage_at_risk_is_the_product_number(self):
        conf = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
        correct = np.array([True, True, True, False, False])
        curve = risk_coverage_curve(conf, correct)
        assert curve.coverage_at_risk(0.0) == 0.6

    def test_aurc_penalises_bad_ranking(self):
        conf = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
        good = risk_coverage_curve(conf, np.array([True, True, True, False, False]))
        bad = risk_coverage_curve(conf, np.array([False, False, True, True, True]))
        assert good.aurc < bad.aurc

    def test_empty_input_is_safe(self):
        assert risk_coverage_curve(np.array([]), np.array([])).aurc == 0.0


class TestCalibration:
    def test_brier_is_zero_for_perfect_prediction(self):
        assert brier_score(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 0.0

    def test_ece_detects_overconfidence(self):
        rng = np.random.default_rng(0)
        probs = np.full(400, 0.95)
        outcomes = rng.binomial(1, 0.55, 400).astype(float)
        assert expected_calibration_error(probs, outcomes) > 0.3

    def test_noise_floor_is_nonzero_at_realistic_n(self):
        """A perfectly calibrated system does not score ECE=0."""
        rng = np.random.default_rng(1)
        probs = rng.uniform(0.05, 0.95, 500)
        floor = ece_noise_floor(probs, n_bins=10, trials=60)
        assert floor > 0.02, "estimator bias must be visible, not hidden"

    def test_calibrated_system_is_flagged_as_at_noise_floor(self):
        rng = np.random.default_rng(2)
        probs = rng.uniform(0.05, 0.95, 400)
        outcomes = rng.binomial(1, probs).astype(float)  # calibrated by construction
        report = calibration_report(probs, outcomes, n_boot=200)
        assert not report.ece_is_meaningful, (
            "a calibrated system must not be reported as miscalibrated"
        )

    def test_murphy_decomposition_reconstructs_brier(self):
        rng = np.random.default_rng(3)
        probs = rng.uniform(0.05, 0.95, 600)
        outcomes = rng.binomial(1, probs).astype(float)
        rel, res, unc = murphy_decomposition(probs, outcomes, n_bins=10)
        # Brier ~= reliability - resolution + uncertainty, up to binning error.
        assert abs((rel - res + unc) - brier_score(probs, outcomes)) < 0.05

    def test_shrinkage_alone_improves_ece_on_an_overconfident_system(self):
        """The confound that makes an uncontrolled calibration claim worthless.

        Any monotone down-weighting improves ECE when the base system is
        overconfident. So an ablation that removes a down-weighting mechanism
        and observes worse ECE has shown nothing about that mechanism -- a free
        temperature scalar reproduces the whole effect with no independence
        modelling anywhere. This is why the ablation suite must include a
        temperature-matched control.
        """
        rng = np.random.default_rng(4)
        true_p = rng.uniform(0.2, 0.8, 800)
        outcomes = rng.binomial(1, true_p).astype(float)
        overconfident = np.clip(0.5 + (true_p - 0.5) * 2.5, 0.01, 0.99)
        shrunk = 0.5 + (overconfident - 0.5) * 0.4

        assert expected_calibration_error(shrunk, outcomes) < expected_calibration_error(
            overconfident, outcomes
        )

    def test_binned_resolution_is_blind_to_monotone_shrinkage(self):
        """Documented estimator property, not a bug.

        Equal-mass bins are rank-based, so a monotone transform leaves every
        bin's membership -- and therefore its accuracy -- unchanged. Resolution
        cannot detect shrinkage; reliability and Brier must be read alongside it.
        """
        rng = np.random.default_rng(7)
        probs = rng.uniform(0.05, 0.95, 800)
        outcomes = rng.binomial(1, probs).astype(float)
        shrunk = 0.5 + (probs - 0.5) * 0.2

        _, res_sharp, _ = murphy_decomposition(probs, outcomes)
        _, res_shrunk, _ = murphy_decomposition(shrunk, outcomes)
        assert res_shrunk == res_sharp

        rel_sharp, _, _ = murphy_decomposition(probs, outcomes)
        rel_shrunk, _, _ = murphy_decomposition(shrunk, outcomes)
        assert rel_shrunk > rel_sharp, "shrinking a calibrated system hurts reliability"

    def test_report_includes_bootstrap_ci(self):
        rng = np.random.default_rng(5)
        probs = rng.uniform(0.1, 0.9, 200)
        outcomes = rng.binomial(1, probs).astype(float)
        report = calibration_report(probs, outcomes, n_boot=300)
        lo, hi = report.ece_ci
        assert lo <= report.ece <= hi
        assert "Murphy" in report.summary()


class TestSignificanceAndPower:
    def test_identical_systems_are_not_significant(self):
        a = np.array([True, False] * 50)
        result = paired_bootstrap(a, a.copy(), n_boot=500)
        assert result.delta == 0.0
        assert not result.significant

    def test_large_consistent_gain_is_significant(self):
        a = np.array([True] * 90 + [False] * 10)
        b = np.array([False] * 90 + [True] * 10)
        result = paired_bootstrap(a, b, n_boot=1000)
        assert result.delta > 0.5
        assert result.significant

    def test_mde_reported_alongside_null_result(self):
        """Without an MDE, 'no difference' is indistinguishable from 'no power'."""
        rng = np.random.default_rng(6)
        a = rng.random(50) > 0.5
        b = rng.random(50) > 0.5
        result = paired_bootstrap(a, b, n_boot=400)
        assert result.mde > 0
        assert "MDE" in result.summary()

    def test_mde_shrinks_with_sample_size(self):
        assert mcnemar_mde(500) > mcnemar_mde(2000)

    def test_mde_at_500_exceeds_a_three_point_effect(self):
        """Public claim-verification test sets cannot resolve small effects."""
        assert mcnemar_mde(500, discordance=0.15) > 0.03

    def test_required_n_inverts_mde(self):
        n = required_n(0.03, discordance=0.15)
        assert n > 1000
        assert abs(mcnemar_mde(n, discordance=0.15) - 0.03) < 0.002

    def test_mcnemar_on_no_discordance(self):
        a = np.array([True, True, False])
        assert mcnemar_test(a, a.copy()) == 1.0

    def test_mcnemar_detects_one_sided_discordance(self):
        a = np.array([True] * 12 + [False] * 2)
        b = np.array([False] * 12 + [False] * 2)
        assert mcnemar_test(a, b) < 0.05


class TestMultipleComparisons:
    def test_holm_is_stricter_than_uncorrected(self):
        p = {"h1": 0.01, "h2": 0.04, "h3": 0.045}
        result = holm_bonferroni(p, alpha=0.05)
        assert result["h1"] is True
        # 0.04 > 0.05/2 -> not rejected, and Holm stops there.
        assert result["h2"] is False
        assert result["h3"] is False

    def test_holm_rejects_all_when_all_tiny(self):
        result = holm_bonferroni({"a": 0.0001, "b": 0.0002, "c": 0.0003}, alpha=0.05)
        assert all(result.values())

    def test_bh_is_more_permissive_than_holm(self):
        p = {f"h{i}": v for i, v in enumerate([0.001, 0.02, 0.03, 0.04])}
        holm = sum(holm_bonferroni(p, alpha=0.05).values())
        bh = sum(benjamini_hochberg(p, q=0.10).values())
        assert bh >= holm
