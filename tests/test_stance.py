"""Tests for per-passage stance.

The invariants encoded here, in order of how much damage their violation does:

1.  A backend failure never produces an affirmative label. If `TestModelBackend`
    starts returning SUPPORTS when the model is missing or throwing, a crashed
    component is being read as evidence and the aggregator has no defence.
2.  Circular restatement is not support. `TestCircularRestatement` is the
    single most common false-support pattern in retrieval-based verification.
3.  Low confidence surfaces as INSUFFICIENT, never NEUTRAL. They mean different
    things to `aggregation.decide` -- one is our silence, the other is the
    record's.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import ClassVar

import pytest

from services.pipeline.contracts.types import Claim, EvidenceItem, Stance
from services.pipeline.stance.classify import (
    DEFAULT_MODEL_ID,
    LexicalStance,
    ModelStance,
    Quantity,
    StanceConfig,
    compare_quantities,
    extract_features,
    label_order,
    parse_quantities,
)

NOW = datetime(2026, 8, 14, tzinfo=UTC)

TURNOUT = "Turnout reached 61 percent in the northern districts."
VACCINE = "The vaccine causes infertility in young women."


def ev(passage: str, *, title: str = "") -> EvidenceItem:
    return EvidenceItem(
        url="https://example.org/story",
        domain="example.org",
        title=title,
        passage=passage,
        attested_first_seen=NOW - timedelta(days=30),
    )


def fixed_model(entailment: float, contradiction: float, neutral: float):
    """An `EntailmentModel` with an opinion fixed in advance."""

    def predict(premise: str, hypothesis: str) -> tuple[float, float, float]:
        return (entailment, contradiction, neutral)

    return predict


class ExplodingLoader:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.calls = 0

    def __call__(self, model_id: str):
        self.calls += 1
        raise self.exc


class CountingLoader:
    def __init__(self, model) -> None:
        self.model = model
        self.calls = 0

    def __call__(self, model_id: str):
        self.calls += 1
        return self.model


# --------------------------------------------------------------------------


class TestTopicality:
    def test_off_topic_abstains_rather_than_asserting_neutral(self):
        score = LexicalStance().score(
            Claim(text=TURNOUT),
            ev("A new bridge in the southern province opened to traffic on Monday morning."),
        )
        assert score.stance is Stance.INSUFFICIENT
        assert score.basis == "off_topic"

    def test_on_topic_but_unresolved_is_neutral(self):
        score = LexicalStance().score(
            Claim(text=TURNOUT),
            ev("Analysts continue to discuss turnout patterns across districts ahead of the count."),
        )
        assert score.stance is Stance.NEUTRAL

    def test_empty_passage_abstains(self):
        assert LexicalStance().score(Claim(text=TURNOUT), ev("")).stance is Stance.INSUFFICIENT

    def test_empty_claim_abstains(self):
        assert LexicalStance().score(Claim(text=""), ev(TURNOUT)).stance is Stance.INSUFFICIENT

    def test_every_item_is_labelled_in_place(self):
        items = [ev(TURNOUT), ev("Unrelated prose about maritime navigation charts and tides.")]
        returned = LexicalStance().classify(Claim(text=TURNOUT), items)
        assert returned is items
        assert all(returned[i] is items[i] for i in range(len(items)))
        assert all(0.0 <= it.stance_confidence <= 1.0 for it in items)

    def test_no_item_keeps_a_zero_confidence(self):
        """A label without a confidence is a hard verdict, which stance may not emit."""
        items = [ev(TURNOUT), ev("Something else entirely, about shipping lanes.")]
        LexicalStance().classify(Claim(text=TURNOUT), items)
        assert all(it.stance_confidence > 0.0 for it in items)


class TestCircularRestatement:
    def test_verbatim_restatement_is_not_support(self):
        score = LexicalStance().score(Claim(text=TURNOUT), ev(TURNOUT))
        assert score.stance is Stance.INSUFFICIENT
        assert score.basis == "circular_restatement"

    def test_reworded_restatement_is_not_support(self):
        score = LexicalStance().score(
            Claim(text=TURNOUT), ev("Turnout hit 61 percent in the northern district.")
        )
        assert score.stance is Stance.INSUFFICIENT

    def test_restatement_plus_independent_content_supports(self):
        score = LexicalStance().score(
            Claim(text=TURNOUT),
            ev(
                "Official figures released by the state commission put turnout in the northern "
                "districts at 61 percent, up sharply from the previous cycle and the highest "
                "recorded since the last general election."
            ),
        )
        assert score.stance is Stance.SUPPORTS
        assert score.features.novelty > 0.35

    def test_restatement_used_to_rebut_stays_refuting(self):
        """The guard must not swallow a fact-check that quotes the claim in full."""
        score = LexicalStance().score(
            Claim(text=VACCINE),
            ev(
                "The claim that the vaccine causes infertility in young women has been debunked "
                "by three separate reviews of clinical trial data."
            ),
        )
        assert score.stance is Stance.REFUTES

    def test_restatement_confidence_is_confidence_in_abstaining(self):
        score = LexicalStance().score(Claim(text=TURNOUT), ev(TURNOUT))
        assert score.confidence == pytest.approx(score.posterior[Stance.INSUFFICIENT])
        assert score.posterior[Stance.SUPPORTS] < 0.1


class TestNegationPolarity:
    def test_flipped_polarity_refutes(self):
        score = LexicalStance().score(
            Claim(text=VACCINE),
            ev("There is no evidence that the vaccine causes infertility in young women."),
        )
        assert score.stance is Stance.REFUTES
        assert score.features.polarity_flip is True

    def test_agreeing_polarity_does_not_refute(self):
        claim = Claim(text="The minister did not resign after the audit was published.", negated=True)
        score = LexicalStance().score(
            claim,
            ev(
                "The minister did not resign after the audit was published, officials confirmed "
                "on Wednesday evening in a short written statement."
            ),
        )
        assert score.stance is not Stance.REFUTES
        assert score.features.polarity_flip is False

    def test_negated_claim_contradicted_by_affirmation(self):
        claim = Claim(text="The minister did not resign after the audit was published.", negated=True)
        score = LexicalStance().score(
            claim,
            ev(
                "The minister resigned on Wednesday, hours after the audit was published by the "
                "comptroller general of accounts."
            ),
        )
        assert score.stance is Stance.REFUTES
        assert score.basis == "polarity_flip"

    def test_stray_distant_negation_does_not_invert_support(self):
        score = LexicalStance().score(
            Claim(text=TURNOUT),
            ev(
                "Official figures released by the state commission put turnout in the northern "
                "districts at 61 percent, a sharp rise. The chairman added a scheduling remark "
                "that observers did not find surprising in any way whatsoever."
            ),
        )
        assert score.features.polarity_flip is False
        assert score.stance is Stance.SUPPORTS


class TestRefutationCues:
    @pytest.mark.parametrize(
        "passage",
        [
            "There is no evidence for the claim that turnout reached 61 percent in the north.",
            "Fact checkers debunked the viral message about turnout in the northern districts.",
            "The turnout figure circulating for the northern districts is misleading and old.",
        ],
    )
    def test_cue_bearing_passages_refute(self, passage: str):
        assert LexicalStance().score(Claim(text=TURNOUT), ev(passage)).stance is Stance.REFUTES

    def test_cue_present_in_the_claim_is_discounted(self):
        """Users forward debunks too. A claim about a fake video is not self-refuting."""
        claim = Claim(text="This video of the flood in Chennai is fake and was made with AI.")
        score = LexicalStance().score(
            claim,
            ev(
                "Analysis of the video of the flood in Chennai confirms it is fake and was "
                "generated with AI tools, forensic examiners said in their published report."
            ),
        )
        assert score.features.cue_strength == 0.0
        assert score.stance is Stance.SUPPORTS

    def test_cue_on_an_unrelated_passage_does_not_refute(self):
        score = LexicalStance().score(
            Claim(text=TURNOUT),
            ev("Our fact check desk debunked several fabricated images of a bridge collapse."),
        )
        assert score.stance is not Stance.REFUTES


class TestNumerals:
    def test_percent_is_parsed_with_its_unit(self):
        assert parse_quantities("turnout of 61 percent") == [Quantity(61.0, "%")]

    def test_indian_and_western_scales_normalise_to_the_same_value(self):
        crore = parse_quantities("1.5 crore doses")[0]
        million = parse_quantities("15 million doses")[0]
        assert crore.value == pytest.approx(million.value)
        assert crore.unit == million.unit == ""

    def test_four_digit_years_are_their_own_unit(self):
        assert parse_quantities("the 2019 general election")[0] == Quantity(2019.0, "year")

    def test_different_figure_for_the_same_quantity_refutes(self):
        score = LexicalStance().score(
            Claim(text=TURNOUT),
            ev("Official figures put turnout in the northern districts at 48 percent."),
        )
        assert score.stance is Stance.REFUTES
        assert score.basis == "numeral_contradiction"

    def test_matching_figure_supports(self):
        score = LexicalStance().score(
            Claim(text=TURNOUT),
            ev(
                "Official figures released by the state commission put turnout in the northern "
                "districts at 61 percent, the highest recorded in a decade of polling."
            ),
        )
        assert score.stance is Stance.SUPPORTS
        assert score.features.numeral_agreement > 0.0

    def test_rounding_is_agreement_not_contradiction(self):
        agree, contra = compare_quantities([Quantity(61.0, "%")], [Quantity(60.8, "%")])
        assert agree == 1.0
        assert contra == 0.0

    def test_incomparable_magnitudes_are_not_a_contradiction(self):
        """'61 percent turnout' against 'a 3 percent margin' is two quantities."""
        agree, contra = compare_quantities([Quantity(61.0, "%")], [Quantity(3.0, "%")])
        assert (agree, contra) == (0.0, 0.0)

    def test_silence_about_a_figure_is_not_disagreement(self):
        agree, contra = compare_quantities([Quantity(61.0, "%")], [Quantity(2019.0, "year")])
        assert (agree, contra) == (0.0, 0.0)

    def test_year_mismatch_is_discounted_below_a_unit_mismatch(self):
        _, year_contra = compare_quantities([Quantity(2019.0, "year")], [Quantity(2024.0, "year")])
        _, unit_contra = compare_quantities([Quantity(61.0, "%")], [Quantity(48.0, "%")])
        assert 0.0 < year_contra < unit_contra


class TestConfidenceContract:
    CORPUS: ClassVar[list] = [
        (Claim(text=TURNOUT), TURNOUT),
        (Claim(text=TURNOUT), "Official figures put turnout in the northern districts at 48 percent."),
        (Claim(text=TURNOUT), "A bridge in the southern province opened to traffic on Monday."),
        (Claim(text=VACCINE), "There is no evidence that the vaccine causes infertility."),
        (Claim(text=VACCINE), "Analysts continue to discuss vaccine safety in young women."),
    ]

    def test_posterior_is_a_distribution(self):
        for claim, passage in self.CORPUS:
            score = LexicalStance().score(claim, ev(passage))
            assert sum(score.posterior.values()) == pytest.approx(1.0)
            assert set(score.posterior) == set(Stance)

    def test_lexical_confidence_never_reaches_certainty(self):
        cfg = StanceConfig()
        ceiling = (1.0 - cfg.shrinkage) + cfg.shrinkage / len(Stance)
        for claim, passage in self.CORPUS:
            assert LexicalStance().score(claim, ev(passage)).confidence <= ceiling

    def test_polar_labels_always_clear_their_floors(self):
        cfg = StanceConfig()
        floors = {
            Stance.SUPPORTS: cfg.min_confidence_supports,
            Stance.REFUTES: cfg.min_confidence_refutes,
            Stance.NEUTRAL: cfg.min_confidence_neutral,
        }
        for claim, passage in self.CORPUS:
            score = LexicalStance().score(claim, ev(passage))
            if score.stance in floors:
                assert score.confidence >= floors[score.stance]

    def test_a_label_below_its_floor_degrades_to_insufficient_not_neutral(self):
        strict = StanceConfig(min_confidence_neutral=0.99, min_confidence_supports=0.99)
        score = LexicalStance(strict).score(
            Claim(text=TURNOUT),
            ev("Analysts continue to discuss turnout patterns across districts ahead of the count."),
        )
        assert score.stance is Stance.INSUFFICIENT
        assert score.basis == "low_margin"

    def test_supporting_a_claim_costs_more_than_refuting_it(self):
        """Mirrors the asymmetry in aggregation.decide: a false SUPPORTS endorses."""
        cfg = StanceConfig()
        assert cfg.min_confidence_supports > cfg.min_confidence_refutes > cfg.min_confidence_neutral


class TestModelBackend:
    def test_optional_dependency_is_absent_and_says_so(self):
        status = ModelStance().available()
        assert status.degraded is True
        assert status.reason_code is not None
        assert status.reason_code.startswith("optional_dependency_missing")

    def test_missing_model_degrades_to_identical_lexical_labels(self):
        claim = Claim(text=TURNOUT)
        passages = [TURNOUT, "Official figures put turnout in the northern districts at 48 percent."]
        lexical = LexicalStance().classify(claim, [ev(p) for p in passages])
        degraded = ModelStance().classify(claim, [ev(p) for p in passages])
        assert [i.stance for i in degraded] == [i.stance for i in lexical]
        assert [i.stance_confidence for i in degraded] == [i.stance_confidence for i in lexical]

    def test_a_failed_backend_never_produces_support(self):
        """The load-bearing invariant: a crash must not read as affirmative."""
        loader = ExplodingLoader(RuntimeError("cuda not available"))
        backend = ModelStance(loader=loader)
        items = backend.classify(Claim(text=TURNOUT), [ev("Wholly unrelated prose about tides.")])
        assert items[0].stance is Stance.INSUFFICIENT
        assert backend.available().degraded is True
        assert backend.available().reason_code == "model_load_failed:RuntimeError"

    def test_import_error_is_reported_as_a_missing_dependency(self):
        backend = ModelStance(loader=ExplodingLoader(ImportError("no module named torch")))
        assert backend.available().degraded is True
        assert backend.classify(Claim(text=TURNOUT), [ev(TURNOUT)])[0].stance is not None

    def test_the_model_opinion_is_used_when_it_loads(self):
        backend = ModelStance(loader=lambda _: fixed_model(0.05, 0.90, 0.05))
        score = backend.score(
            Claim(text=TURNOUT),
            ev("Official figures put turnout in the northern districts far below that level."),
        )
        assert score.stance is Stance.REFUTES
        assert score.basis.startswith("model:")

    def test_model_entailment_on_a_restatement_is_overruled(self):
        """The guard runs after the head: P entails P is true and worthless."""
        backend = ModelStance(loader=lambda _: fixed_model(0.99, 0.005, 0.005))
        score = backend.score(Claim(text=TURNOUT), ev(TURNOUT))
        assert score.stance is Stance.INSUFFICIENT
        assert score.basis == "circular_restatement"

    def test_numeral_contradiction_vetoes_model_support(self):
        backend = ModelStance(loader=lambda _: fixed_model(0.95, 0.02, 0.03))
        score = backend.score(
            Claim(text=TURNOUT),
            ev("Official figures put turnout in the northern districts at 48 percent."),
        )
        assert score.stance is Stance.INSUFFICIENT
        assert score.basis == "numeral_contradiction_veto"

    def test_a_model_raising_mid_batch_falls_the_whole_batch_back(self):
        def angry(premise: str, hypothesis: str) -> tuple[float, float, float]:
            raise ValueError("tokenizer overflow")

        backend = ModelStance(loader=lambda _: angry)
        claim = Claim(text=TURNOUT)
        items = backend.classify(claim, [ev(TURNOUT), ev("Unrelated prose about tides.")])
        expected = LexicalStance().classify(claim, [ev(TURNOUT), ev("Unrelated prose about tides.")])
        assert [i.stance for i in items] == [i.stance for i in expected]
        assert backend.available().reason_code == "model_call_failed:ValueError"

    def test_model_confidence_is_shrunk_too(self):
        cfg = StanceConfig()
        backend = ModelStance(loader=lambda _: fixed_model(0.999, 0.0005, 0.0005), config=cfg)
        score = backend.score(
            Claim(text=VACCINE),
            ev(
                "A large cohort study reported that the vaccine causes infertility in young "
                "women, with effects observed across every measured age band and site."
            ),
        )
        ceiling = (1.0 - cfg.model_shrinkage) + cfg.model_shrinkage / len(Stance)
        assert score.confidence <= ceiling

    def test_loading_is_attempted_exactly_once(self):
        loader = CountingLoader(fixed_model(0.3, 0.3, 0.4))
        backend = ModelStance(loader=loader)
        backend.available()
        backend.classify(Claim(text=TURNOUT), [ev(TURNOUT), ev(TURNOUT)])
        backend.available()
        assert loader.calls == 1

    def test_default_model_id_is_an_nli_head(self):
        assert "mnli" in DEFAULT_MODEL_ID.lower()


class TestLabelOrder:
    def test_order_is_read_from_the_config(self):
        assert label_order({0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}) == (2, 0, 1)

    def test_a_checkpoint_with_a_different_order_is_not_inverted(self):
        entail, contra, neutral = label_order({0: "entailment", 1: "neutral", 2: "contradiction"})
        assert (entail, contra, neutral) == (0, 2, 1)

    def test_an_unreadable_config_fails_loudly_at_load_time(self):
        with pytest.raises(KeyError):
            label_order({0: "positive", 1: "negative"})

    def test_an_unreadable_config_degrades_rather_than_crashing_the_pipeline(self):
        def loader(model_id: str):
            label_order({0: "positive", 1: "negative"})
            raise AssertionError("unreachable")

        backend = ModelStance(loader=loader)
        assert backend.available().reason_code == "model_load_failed:KeyError"


class TestFeatures:
    def test_features_are_exposed_for_error_analysis(self):
        features = extract_features(Claim(text=TURNOUT), ev(TURNOUT))
        assert features.topicality == pytest.approx(1.0)
        assert features.novelty == pytest.approx(0.0)
        assert features.restatement is True

    def test_entities_weigh_on_topicality(self):
        claim = Claim(text=TURNOUT, entities=("Election Commission",))
        with_entity = extract_features(claim, ev(f"The Election Commission said {TURNOUT}"))
        without = extract_features(claim, ev(TURNOUT))
        assert with_entity.topicality > without.topicality


class TestOrchestratorContract:
    def test_lexical_stance_drives_the_pipeline_without_degrading_it(self):
        from services.pipeline.contracts.types import InputKind
        from services.pipeline.orchestrator import Deps, analyze

        class FakeRetriever:
            def search(self, query: str, *, negation_seeking: bool = False):
                return [
                    ev(
                        "Official figures released by the state commission put turnout in the "
                        "northern districts at 61 percent, up sharply from the previous cycle "
                        "and the highest recorded since the last general election was held.",
                        title="State commission publishes turnout data",
                    )
                ]

        analysis = analyze(
            text="The Election Commission said turnout reached 61 percent in the northern districts in 2019.",
            input_kind=InputKind.TEXT,
            deps=Deps(retriever=FakeRetriever(), stance=LexicalStance()),
        )
        assert not any(f.startswith("stance") for f in analysis.degradation.failures)
        assert analysis.evidence
        assert all(it.stance_confidence > 0.0 for it in analysis.evidence)
