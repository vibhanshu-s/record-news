"""Aggregation, admissibility, and the faithfulness gate.

Each test class corresponds to a failure mode found in architecture review.
"""

from __future__ import annotations

from datetime import timedelta

from services.pipeline.aggregation.decide import (
    coverage_at,
    decide,
    entropy,
    fit_conformal_threshold,
)
from services.pipeline.claims.extract import extract_claims
from services.pipeline.contracts.types import (
    AbstainReason,
    Analysis,
    Claim,
    EpistemicStatus,
    EvidenceItem,
    FrameFlag,
    InadmissibleReason,
    SourceTier,
    Stance,
)
from services.pipeline.explanation.faithfulness import (
    GateOutcome,
    render_template,
    verify,
)
from services.pipeline.independence.mass import build_derivation_graph
from services.pipeline.retrieval.admissibility import AdmissibilityConfig, assess
from tests.conftest import NOW, make_evidence


def _analysis(items: list[EvidenceItem]) -> Analysis:
    a = Analysis(evidence=items)
    a.edges = build_derivation_graph([i for i in items if i.admissible])
    return a


class TestAbstention:
    def test_no_evidence_abstains_with_reason(self):
        v = decide(Analysis())
        assert v.abstained
        assert v.abstain_reason is AbstainReason.NO_ADMISSIBLE_EVIDENCE
        assert v.status is EpistemicStatus.INSUFFICIENT_EVIDENCE

    def test_degraded_pipeline_abstains_and_is_not_cacheable(self):
        a = Analysis(evidence=[make_evidence(domain="x.com", passage="p" * 300)])
        for i in range(3):
            a.degradation.record(f"component{i}", "timeout")
        v = decide(a)
        assert v.abstain_reason is AbstainReason.DEGRADED
        assert v.cacheable is False, "a component failure must never be cached as a finding"

    def test_coordinated_evidence_abstains_loudly(self, manufactured):
        a = _analysis(manufactured)
        v = decide(a)
        assert v.abstain_reason is AbstainReason.COORDINATED_SOURCE_PATTERN
        assert FrameFlag.COORDINATED_SOURCE_PATTERN in a.frame_flags

    def test_contested_among_experts_suppresses_axis_one(self):
        a = _analysis([make_evidence(domain=f"j{i}.org", passage=f"Study {i} finds divergent outcomes across the reviewed trials entirely.") for i in range(4)])
        a.frame_flags.add(FrameFlag.CONTESTED_AMONG_EXPERTS)
        v = decide(a)
        assert v.abstained
        assert v.abstain_reason is AbstainReason.CONTESTED_AMONG_EXPERTS


class TestNoHardCountGate:
    def test_syndicated_breaking_news_is_not_auto_abstained(self, syndicated):
        """The regression that motivated deleting the n_eff < 2 rule.

        One wire story republished by six outlets collapses to one cluster. The
        old rule abstained on exactly this -- true, well-covered breaking news.
        It must now fail on *mass*, not on a count, and must say so.
        """
        v = decide(_analysis(syndicated))
        assert v.abstain_reason is not None
        assert v.abstain_reason is AbstainReason.LOW_EVIDENCE_MASS
        # The mass is reported rather than discarded, so the UI can still say
        # "6 pages, 1 original source" -- which is the useful output.
        assert v.raw_evidence_count == 6

    def test_genuinely_independent_sources_produce_a_verdict(self):
        passages = [
            "Electoral officials confirmed the participation figure at a briefing yesterday afternoon.",
            "Polling station records reviewed by our correspondent show attendance well above prior cycles.",
            "A district-level audit published this week corroborates the higher attendance numbers.",
            "The returning officer independently verified ballot counts across all constituencies involved.",
        ]
        items = [
            make_evidence(
                domain=f"indep{i}.org",
                passage=p,
                tier=SourceTier.ESTABLISHED,
                prior_presence=True,
            )
            for i, p in enumerate(passages)
        ]
        v = decide(_analysis(items))
        assert not v.abstained
        assert v.status is EpistemicStatus.SUPPORTED


class TestAsymmetry:
    def test_supported_requires_more_than_refuted(self):
        from services.pipeline.aggregation.decide import (
            MIN_MASS_FOR_REFUTED,
            MIN_MASS_FOR_SUPPORTED,
        )

        # A false SUPPORTED endorses a fabrication and is more weaponisable
        # than a false REFUTED, so it must clear a higher bar.
        assert MIN_MASS_FOR_SUPPORTED > MIN_MASS_FOR_REFUTED

    def test_negation_only_refutation_cannot_license_refuted(self):
        """'X debunked' SERPs are cheap to own on novel claims."""
        items = [
            make_evidence(
                domain=f"debunk{i}.net",
                passage=f"Investigation {i} concludes the assertion is entirely without foundation and separate wording {i}.",
                stance=Stance.REFUTES,
                prior_presence=True,
            )
            for i in range(4)
        ]
        for item in items:
            item.from_negation_query = True
        v = decide(_analysis(items))
        assert v.abstained, "refutation from negation-seeking queries alone must not stand"


class TestEntropyAndCalibration:
    def test_entropy_is_zero_for_certainty(self):
        assert entropy({EpistemicStatus.SUPPORTED: 1.0}) == 0.0

    def test_entropy_is_maximal_for_uniform(self):
        p = dict.fromkeys(list(EpistemicStatus)[:4], 0.25)
        assert entropy(p) > 1.3

    def test_conformal_threshold_respects_target_risk(self):
        # Confident items correct, unconfident items wrong.
        scores = [0.1, 0.2, 0.3, 0.9, 1.0, 1.1]
        correct = [True, True, True, False, False, False]
        t = fit_conformal_threshold(scores, correct, target_risk=0.10)
        assert t <= 0.3
        assert coverage_at(scores, t) == 0.5

    def test_impossible_target_returns_zero_coverage(self):
        t = fit_conformal_threshold([0.1, 0.2], [False, False], target_risk=0.05)
        assert t == 0.0


class TestAdmissibility:
    def test_circular_evidence_is_excluded(self):
        claim = Claim(text="The bridge collapsed in Patna on Tuesday killing twelve people.")
        item = make_evidence(
            domain="aggregator.com",
            passage="The bridge collapsed in Patna on Tuesday killing twelve people.",
        )
        items, edges, _ = assess([item], claim)
        assert not items[0].admissible
        assert items[0].inadmissible_reason is InadmissibleReason.DERIVED_FROM_CLAIM
        assert edges and edges[0].src == claim.id

    def test_post_claim_evidence_is_admissible_in_production(self):
        """The fix for the breaking-news blindness.

        Counter-reporting always postdates the claim. A strict temporal rule
        empties the evidence set in exactly the window the product serves.
        """
        claim = Claim(text="A factory fire destroyed the plant last night in the industrial zone.")
        item = make_evidence(
            domain="reuters.com",
            passage="Officials said no fire was reported at any facility in the district overnight.",
            stance=Stance.REFUTES,
            days_old=0,
        )
        items, _, _ = assess([item], claim, claim_date=NOW - timedelta(days=1))
        assert items[0].admissible, "post-claim counter-evidence must remain admissible"

    def test_benchmark_mode_restores_strict_temporal_rule(self):
        claim = Claim(text="A factory fire destroyed the plant last night in the zone.")
        item = make_evidence(
            domain="reuters.com",
            passage="Officials said no fire was reported at any facility overnight anywhere.",
            days_old=0,
        )
        items, _, _ = assess(
            [item],
            claim,
            claim_date=NOW - timedelta(days=1),
            config=AdmissibilityConfig(benchmark_mode=True),
        )
        assert not items[0].admissible
        assert items[0].inadmissible_reason is InadmissibleReason.POSTDATES_CLAIM_BENCHMARK_MODE

    def test_backdating_is_detected_and_downgrades_tier(self):
        claim = Claim(text="Some unrelated claim about municipal budgets and spending.")
        item = make_evidence(domain="farm.info", passage="A long and unrelated passage " * 12)
        item.asserted_date = NOW - timedelta(days=3000)
        item.attested_first_seen = NOW - timedelta(days=10)
        items, _, backdated = assess([item], claim)
        assert backdated
        assert items[0].source_tier is SourceTier.LOW_TRUST

    def test_pollution_heuristics_exclude_farm_content(self):
        claim = Claim(text="An unrelated claim about the transport ministry budget.")
        item = make_evidence(
            domain="viral.click",
            passage="You won't believe what happened next. Click here to read more.",
        )
        items, _, _ = assess([item], claim)
        assert not items[0].admissible
        assert items[0].inadmissible_reason is InadmissibleReason.POLLUTION_HEURISTIC


class TestFaithfulnessGate:
    def test_uncited_assertion_is_dropped(self):
        ev = make_evidence(domain="a.com", passage="Turnout reached 61 percent in the north.")
        text = (
            f"Turnout reached 61 percent [{ev.id}]. "
            f"Turnout reached 61 percent in the north [{ev.id}]. "
            f"The north recorded turnout of 61 percent [{ev.id}]. "
            "The minister resigned."
        )
        report = verify(text, [ev])
        assert report.outcome is GateOutcome.PARTIAL_DROP
        assert "minister resigned" not in report.text
        assert report.drop_rate == 0.25

    def test_excessive_dropping_falls_back_to_template(self):
        """Past ~30% removed, the surviving text no longer represents the whole."""
        ev = make_evidence(domain="a.com", passage="Turnout reached 61 percent in the north.")
        report = verify(f"Turnout reached 61 percent [{ev.id}]. The minister resigned.", [ev])
        assert report.outcome is GateOutcome.TEMPLATE_FALLBACK
        assert report.drop_rate == 0.5

    def test_meaning_critical_failure_forces_template_fallback(self):
        """Dropping a hedge makes the output more wrong than saying nothing."""
        ev = make_evidence(domain="a.com", passage="Three outlets reported the figure.")
        text = (
            f"Three outlets reported the figure [{ev.id}]. "
            "However, none independently confirmed it."
        )
        report = verify(text, [ev])
        assert report.outcome is GateOutcome.TEMPLATE_FALLBACK

    def test_system_derived_assertions_verify_against_computed_record(self):
        """Without this split the system cannot state its own findings."""
        ev = make_evidence(domain="a.com", passage="irrelevant passage body here")
        report = verify(
            "6 pages carry this and they trace to 1 independent source.",
            [ev],
            computed_fields={"sources": "6", "independent": "1"},
        )
        assert report.outcome is GateOutcome.PASSED

    def test_system_derived_assertion_with_invented_number_fails(self):
        ev = make_evidence(domain="a.com", passage="irrelevant passage body here")
        report = verify(
            "42 pages carry this and they trace to 1 independent source.",
            [ev],
            computed_fields={"sources": "6", "independent": "1"},
        )
        assert report.outcome is GateOutcome.TEMPLATE_FALLBACK

    def test_unresolvable_citation_is_rejected(self):
        ev = make_evidence(domain="a.com", passage="Some passage about turnout figures.")
        report = verify("A fabricated statement [ev_deadbeef00].", [ev])
        assert report.dropped
        assert "does not resolve" in report.dropped[0].reason

    def test_pre_drop_faithfulness_is_reported_separately(self):
        """Measuring only post-gate output reports ~1.0 by construction."""
        ev = make_evidence(domain="a.com", passage="Turnout reached 61 percent.")
        report = verify(f"Turnout reached 61 percent [{ev.id}]. Unsupported extra sentence.", [ev])
        assert report.pre_drop_faithfulness == 0.5
        assert report.pre_drop_faithfulness < 1.0

    def test_template_never_invents(self):
        ev = make_evidence(domain="reuters.com", passage="body", title="Turnout report")
        out = render_template([ev], {"sources": "3", "independent": "1"})
        assert "reuters.com" in out
        assert "3 sources" in out

    def test_template_states_absence_honestly(self):
        out = render_template([], {})
        assert "not the same as the claim being false" in out


class TestClaimExtraction:
    def test_presupposition_is_lifted_from_a_question(self):
        claims = extract_claims("Why is the ministry hiding that 3,000 children died in Bihar?")
        assert any(c.origin.value == "presupposition" for c in claims)
        assert any("3,000 children died" in c.text for c in claims)

    def test_attribution_is_captured(self):
        claims = extract_claims(
            "Rahul Gandhi said the unemployment rate reached 45 percent last quarter."
        )
        assert claims
        assert claims[0].attribution is not None
        assert "Gandhi" in claims[0].attribution.speaker

    def test_negation_is_detected(self):
        claims = extract_claims("The health ministry did not approve the vaccine in March 2024.")
        assert claims and claims[0].negated

    def test_opinion_scores_below_threshold(self):
        assert extract_claims("I think this policy is terrible and should be scrapped.") == []

    def test_claims_retain_context(self):
        text = (
            "The meeting was held on Monday. Turnout reached 61 percent in the northern districts. "
            "Officials welcomed the result."
        )
        claims = extract_claims(text)
        assert claims
        assert "Officials welcomed" in claims[0].context

    def test_fact_signature_separates_numerals(self):
        """Dense similarity cannot be the whole cache key."""
        a = extract_claims("The vaccine caused myocarditis in 1 in 10,000 recipients last year.")
        b = extract_claims("The vaccine caused myocarditis in 1 in 1,000 recipients last year.")
        assert a and b
        assert a[0].signature().key() != b[0].signature().key()
