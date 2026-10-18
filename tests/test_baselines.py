"""Baseline suite B0-B4.

These tests are written against the two things the suite exists to do, not
against its arithmetic:

1.  **Fail closed.** A baseline whose backend dies, whose output is the wrong
    length, or whose confidence is out of range must leave the comparison table
    entirely. Scoring it at whatever its wreckage happens to yield inflates
    every delta measured against it, which is the direction that manufactures a
    positive result.
2.  **Say what the numbers mean.** A strong claim-only probe is a statement
    about the dataset; a null result without an MDE is not a result; a missing
    MUSE row makes the rest of the table uninterpretable. All three have to
    reach the reader attached to the table.

The synthetic datasets below are built so that exactly one family of baselines
can solve each of them. A suite that scores everything highly on everything is
not measuring what it claims to measure.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from ml.baselines.runners import (
    Baseline,
    EvalItem,
    HashingVectoriser,
    LexicalOverlap,
    MajorityClass,
    MuseBaseline,
    Prediction,
    SimilarityBaseline,
    SoftmaxRegression,
    TfidfLogisticRegression,
    TfidfVectoriser,
    default_baselines,
    encode_corpus,
    load_embedding_backend,
    macro_f1,
    run_baseline,
    run_suite,
)
from services.pipeline.contracts.types import EpistemicStatus, SignalStatus

SUP = EpistemicStatus.SUPPORTED
REF = EpistemicStatus.REFUTED

TOPICS = ("turnout", "rainfall", "subsidy", "bridge", "harvest", "tariff", "census", "canal")
REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------
# Synthetic splits. Each is solvable by exactly one family.
# --------------------------------------------------------------------------


def _neutral_claim(i: int) -> tuple[str, str]:
    topic = TOPICS[i % len(TOPICS)]
    return f"the {topic} figure for district {i % 11} was {40 + i % 30} percent last year", topic


def style_artefact_split(n: int = 160, seed: int = 0) -> list[EvalItem]:
    """Label is written into the *claim's* style; evidence carries nothing.

    The FEVER/NLI hypothesis-only failure mode in miniature. Only B1 should
    solve it, and when it does the suite must call the dataset broken.
    """
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n):
        label = REF if i % 2 else SUP
        text, _topic = _neutral_claim(i)
        tell = "shocking secret exposed plot" if label is REF else "routine official record filed"
        # Evidence drawn independently of the label, identical in count.
        pool = TOPICS[int(rng.integers(0, len(TOPICS)))]
        items.append(
            EvalItem(
                claim=f"{tell} {text}",
                label=label,
                evidence=(f"a report about {pool} in some district", f"more notes on {pool}"),
                group_id=f"g{i}",
            )
        )
    return items


def overlap_split(n: int = 160, seed: int = 1) -> list[EvalItem]:
    """Label lives in claim-evidence agreement; the claim's wording is neutral.

    B2/B3/B4 should solve it. B1, which never sees evidence, must not.
    """
    rng = np.random.default_rng(seed)
    # Alternating labels leak through TOPICS[i % 8] and the numeric slots.
    labels = [SUP if i % 2 else REF for i in rng.permutation(n)]
    items = []
    for i in range(n):
        label = labels[i]
        text, topic = _neutral_claim(i)
        other = TOPICS[int(rng.integers(0, len(TOPICS)))]
        if label is SUP:
            evidence = (
                f"the {topic} figure for district {i % 11} was {40 + i % 30} percent",
                f"officials published the {topic} figure for district {i % 11}",
            )
        else:
            evidence = (
                f"an unrelated note about {other} pricing in another state entirely",
                f"a second unrelated note about {other} logistics elsewhere",
            )
        items.append(EvalItem(claim=text, label=label, evidence=evidence, group_id=f"g{i}"))
    return items


def null_split(n: int = 160, seed: int = 2) -> list[EvalItem]:
    """Labels independent of everything. Nothing should beat the floor."""
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n):
        text, topic = _neutral_claim(i)
        items.append(
            EvalItem(
                claim=text,
                label=SUP if rng.random() < 0.5 else REF,
                evidence=(f"a note about {topic}", "a second note"),
                group_id=f"g{i}",
            )
        )
    return items


def split(items: list[EvalItem], frac: float = 0.7) -> tuple[list[EvalItem], list[EvalItem]]:
    cut = int(len(items) * frac)
    return items[:cut], items[cut:]


def accuracy(baseline: Baseline, train: list[EvalItem], test: list[EvalItem]) -> float:
    signal = run_baseline(baseline, train, test)
    assert signal.status is SignalStatus.PRESENT, signal.reason_code
    assert signal.value is not None
    return float(np.mean([p.label is i.label for p, i in zip(signal.value, test, strict=True)]))


def suite(train: list[EvalItem], test: list[EvalItem], **kwargs):
    kwargs.setdefault("n_boot", 200)
    kwargs.setdefault("calibration_boot", 60)
    return run_suite(train, test, **kwargs)


# --------------------------------------------------------------------------
# Deliberately broken baselines
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Exploding:
    name: ClassVar[str] = "X_explodes"
    degraded_reason: str | None = None

    def fit(self, items):
        raise RuntimeError("backend on fire")

    def predict(self, items):
        return []


@dataclass(slots=True)
class Truncating:
    name: ClassVar[str] = "X_truncates"
    degraded_reason: str | None = None

    def fit(self, items):
        return None

    def predict(self, items):
        return [Prediction(SUP, 0.9) for _ in items[:-1]]


@dataclass(slots=True)
class OutOfRange:
    name: ClassVar[str] = "X_out_of_range"
    degraded_reason: str | None = None

    def fit(self, items):
        return None

    def predict(self, items):
        return [Prediction(SUP, 1.5) for _ in items]


# --------------------------------------------------------------------------


class TestContract:
    def test_every_default_baseline_satisfies_the_protocol(self):
        members = default_baselines()
        assert len(members) == 5
        assert all(isinstance(b, Baseline) for b in members)

    def test_default_names_are_unique_and_ordered_b0_to_b4(self):
        names = [b.name for b in default_baselines()]
        assert names == sorted(names)
        assert len(set(names)) == 5

    def test_predictions_stay_inside_the_training_label_space(self):
        train, test = split(overlap_split())
        seen = {i.label for i in train}
        for baseline in default_baselines():
            signal = run_baseline(baseline, train, test)
            assert signal.value is not None
            assert all(p.label in seen for p in signal.value)
            assert all(0.0 <= p.confidence <= 1.0 for p in signal.value)


class TestMajorityClass:
    def test_predicts_one_constant_label(self):
        train = [EvalItem(claim="a", label=SUP)] * 7 + [EvalItem(claim="b", label=REF)] * 3
        b = MajorityClass()
        b.fit(train)
        preds = b.predict(train)
        assert {p.label for p in preds} == {SUP}

    def test_confidence_is_the_training_prior_not_certainty(self):
        """A flat curve is the right null: no ability to rank its own errors.

        Emitting 1.0 would make the floor look like a confident system and put
        its Brier score somewhere no real system should be compared against.
        """
        train = [EvalItem(claim="a", label=SUP)] * 7 + [EvalItem(claim="b", label=REF)] * 3
        b = MajorityClass()
        b.fit(train)
        confidences = {p.confidence for p in b.predict(train)}
        assert confidences == {0.7}

    def test_empty_training_set_degrades_rather_than_guesses(self):
        b = MajorityClass()
        signal = run_baseline(b, [], [EvalItem(claim="x", label=SUP)])
        assert signal.status is SignalStatus.ABSENT_UNINFORMATIVE
        assert not signal.is_usable


class TestTfidfValidityProbe:
    def test_detects_a_pure_style_artefact(self):
        train, test = split(style_artefact_split())
        assert accuracy(TfidfLogisticRegression(), train, test) > 0.95

    def test_is_blind_to_evidence_by_construction(self):
        """Feeding it evidence would turn a validity probe into a weak retriever.

        Two items with the same claim and contradicting evidence must receive
        the same prediction, or B1's score no longer means "predictable from
        surface style alone".
        """
        train, _ = split(style_artefact_split())
        b = TfidfLogisticRegression()
        b.fit(train)
        claim = train[0].claim
        pair = [
            EvalItem(claim=claim, label=SUP, evidence=("this is entirely true and confirmed",)),
            EvalItem(claim=claim, label=SUP, evidence=("this was debunked and retracted",)),
        ]
        first, second = b.predict(pair)
        assert first == second

    def test_stays_near_the_floor_when_the_claim_carries_no_signal(self):
        train, test = split(overlap_split())
        assert accuracy(TfidfLogisticRegression(), train, test) < 0.7


class TestLexicalOverlap:
    def test_separates_agreeing_from_unrelated_evidence(self):
        train, test = split(overlap_split())
        assert accuracy(LexicalOverlap(), train, test) > 0.85

    def test_rare_shared_tokens_outweigh_ubiquitous_ones(self):
        """Plain Jaccard is dominated by function words; IDF weighting is why
        the probe measures agreement rather than passage length."""
        corpus = [
            EvalItem(claim=f"the figure for the district was the {t} value", label=SUP,
                     evidence=(f"the {t} report for the district",))
            for t in TOPICS
        ]
        b = LexicalOverlap()
        b.fit(corpus)
        rare = EvalItem(claim="the value was the canal figure", label=SUP,
                        evidence=("the canal record",))
        common = EvalItem(claim="the value was the canal figure", label=SUP,
                          evidence=("the the the the record",))
        assert b.features(rare)[3] > b.features(common)[3]


class TestSimilarity:
    def test_separates_on_injected_embeddings(self):
        train, test = split(overlap_split())
        assert accuracy(SimilarityBaseline(), train, test) > 0.85

    def test_a_failing_encoder_degrades_and_never_raises(self):
        """The load-bearing invariant: a dead backend is an absence, not a score."""

        def broken(texts):
            raise ConnectionError("embedding service unreachable")

        train, test = split(overlap_split(40))
        b = SimilarityBaseline(vectoriser=broken)
        signal = run_baseline(b, train, test)
        assert signal.status is SignalStatus.ABSENT_UNINFORMATIVE
        assert "ConnectionError" in (signal.reason_code or "")

    def test_a_misshapen_encoder_is_rejected_rather_than_misaligned(self):
        """Wrong row count silently misaligns every item against every other."""
        train, test = split(overlap_split(40))
        b = SimilarityBaseline(vectoriser=lambda texts: np.zeros((len(texts) + 1, 4)))
        signal = run_baseline(b, train, test)
        assert signal.status is SignalStatus.ABSENT_UNINFORMATIVE
        assert "shape" in (signal.reason_code or "")

    def test_non_finite_embeddings_are_rejected(self):
        train, test = split(overlap_split(40))
        b = SimilarityBaseline(vectoriser=lambda texts: np.full((len(texts), 4), np.nan))
        assert run_baseline(b, train, test).status is SignalStatus.ABSENT_UNINFORMATIVE


class TestMuse:
    def test_solves_a_split_using_similarity_alone(self):
        """The published negative result, reproduced in miniature.

        MUSE performs no entailment, stance or factual reasoning of any kind.
        That it still tracks the label is the reason it is mandatory: a system
        claiming to reason has to beat this before the claim means anything.
        """
        train, test = split(overlap_split())
        assert accuracy(MuseBaseline(), train, test) > 0.85

    def test_runs_text_only_when_no_image_modality_is_present(self):
        train, test = split(overlap_split(80))
        signal = run_baseline(MuseBaseline(), train, test)
        assert signal.status is SignalStatus.PRESENT
        assert signal.value is not None
        assert len(signal.value) == len(test)

    def test_absent_modality_is_distinguishable_from_an_orthogonal_one(self):
        """"We could not look" and "we looked and found nothing related" are
        opposite situations. Encoding both as similarity 0.0 collapses them --
        the same error `SignalStatus` exists to prevent one layer up.

        Every embedding here is the zero vector, so every similarity feature is
        exactly 0.0 in both groups and only the presence indicator differs. If
        MUSE can still separate them, the indicator is doing its job.
        """
        items = [
            EvalItem(
                claim="a claim",
                label=SUP if i % 2 else REF,
                evidence=("some evidence",),
                image_ref="blank" if i % 2 else None,
            )
            for i in range(80)
        ]
        train, test = split(items)
        b = MuseBaseline(vectoriser=lambda texts: np.zeros((len(texts), 8)))
        assert accuracy(b, train, test) == 1.0


class TestSuiteReporting:
    def test_every_delta_ships_with_a_ci_and_an_mde(self):
        train, test = split(overlap_split())
        report = suite(train, test)
        assert len(report.rows) == 5
        non_reference = [r for r in report.rows if r.name != report.reference]
        assert len(non_reference) == 4
        for row in non_reference:
            assert row.delta is not None
            assert row.delta.ci[0] <= row.delta.ci[1]
            assert row.delta.mde > 0
            assert row.delta.n == len(test)

    def test_table_carries_the_caveats_next_to_the_numbers(self):
        train, test = split(overlap_split())
        text = suite(train, test).table()
        assert "MDE" in text and "CI[" in text
        assert "B4_muse" in text

    def test_a_strong_claim_only_probe_is_reported_as_a_dataset_defect(self):
        train, test = split(style_artefact_split())
        report = suite(train, test)
        assert any("BENCHMARK VALIDITY" in w for w in report.warnings)

    def test_a_null_probe_is_reported_with_its_mde(self):
        """Without the MDE, 'no artefact' is indistinguishable from 'no power'."""
        train, test = split(null_split())
        report = suite(train, test)
        assert any("MDE=" in w and "invisible" in w for w in report.warnings)
        assert not any("BENCHMARK VALIDITY" in w for w in report.warnings)

    def test_missing_muse_is_a_warning_not_a_silent_omission(self):
        train, test = split(overlap_split(60))
        report = suite(train, test, baselines=[MajorityClass(), TfidfLogisticRegression()])
        assert any("MANDATORY BASELINE MISSING" in w for w in report.warnings)

    def test_default_suite_contains_muse_and_does_not_warn(self):
        train, test = split(overlap_split(60))
        report = suite(train, test)
        assert not any("MANDATORY BASELINE MISSING" in w for w in report.warnings)

    def test_group_overlap_between_train_and_test_is_flagged(self):
        items = overlap_split(80)
        train, test = split(items)
        leaky = [*test[:-5], *train[:5]]
        report = suite(train, leaky)
        assert any("SPLIT LEAKAGE" in w for w in report.warnings)

    def test_gold_nei_is_excluded_and_counted(self):
        """gold-NEI is produced by the abstention policy, never predicted as a
        class, so leaving it in the denominator makes accuracy a function of NEI
        prevalence while pretending to measure the classifier."""
        train, test = split(overlap_split(80))
        nei = [
            EvalItem(claim="unresolvable", label=EpistemicStatus.INSUFFICIENT_EVIDENCE)
            for _ in range(6)
        ]
        report = suite(train, [*test, *nei])
        assert report.gold_nei_excluded == 6
        assert report.n_items == len(test)
        assert "gold-NEI" in report.table()

    def test_holm_correction_is_available_over_the_delta_family(self):
        train, test = split(overlap_split())
        report = suite(train, test)
        corrected = report.corrected_significance()
        assert set(corrected) == {r.name for r in report.rows if r.delta is not None}

    def test_pairwise_comparison_is_available_on_demand(self):
        train, test = split(overlap_split(80))
        report = suite(train, test)
        result = report.compare("B4_muse", "B3_similarity", n_boot=200)
        assert result is not None
        assert result.n == len(test)
        assert report.compare("B4_muse", "nope") is None

    def test_the_suite_is_deterministic(self):
        train, test = split(overlap_split(80))
        assert suite(train, test).table() == suite(train, test).table()

    def test_empty_evaluation_set_is_reported_not_crashed(self):
        train, _ = split(overlap_split(40))
        report = suite(train, [])
        assert report.rows == []
        assert any("EMPTY EVALUATION SET" in w for w in report.warnings)


class TestFailClosed:
    def test_a_crashing_baseline_leaves_the_table_and_the_suite_survives(self):
        train, test = split(overlap_split(80))
        report = suite(train, test, baselines=[MajorityClass(), MuseBaseline(), Exploding()])
        assert "X_explodes" in report.unavailable
        assert "RuntimeError" in report.unavailable["X_explodes"]
        assert {r.name for r in report.rows} == {"B0_majority_class", "B4_muse"}
        assert "UNAVAILABLE" in report.table()

    def test_a_truncated_prediction_list_is_never_scored(self):
        train, test = split(overlap_split(60))
        signal = run_baseline(Truncating(), train, test)
        assert signal.status is SignalStatus.ABSENT_UNINFORMATIVE

    def test_an_out_of_range_confidence_is_never_scored(self):
        """A garbage confidence would poison risk-coverage and calibration for
        the whole table, and read as an affirmative result while doing it."""
        train, test = split(overlap_split(60))
        signal = run_baseline(OutOfRange(), train, test)
        assert signal.status is SignalStatus.ABSENT_UNINFORMATIVE
        assert "confidence" in (signal.reason_code or "")

    def test_a_broken_reference_does_not_silently_reroute_the_deltas(self):
        train, test = split(overlap_split(60))
        report = suite(train, test, baselines=[Exploding(), MuseBaseline()], reference="X_explodes")
        assert report.reference == "B4_muse"
        assert any("REFERENCE MISSING" in w for w in report.warnings)


class TestVectorisers:
    def test_identical_text_is_maximally_similar_and_disjoint_text_is_not(self):
        vec = HashingVectoriser(n_features=2048)
        corpus = encode_corpus(vec, ["turnout reached sixty one percent", "turnout reached sixty one percent", "quarterly bridge maintenance schedule"])
        assert corpus.value is not None
        rows = corpus.value.matrix
        assert float(rows[0] @ rows[0]) == pytest.approx(1.0)
        assert abs(float(rows[0] @ rows[1])) < 0.2

    def test_hashing_is_stable_across_processes(self):
        """PYTHONHASHSEED-dependent features silently change every run, which
        shows up only as unexplained variance between two runs of one seed."""
        code = (
            "from ml.baselines.runners import HashingVectoriser;"
            "import numpy as np;"
            "print(int(np.argmax(HashingVectoriser(n_features=512)(['turnout'])[0] != 0)))"
        )
        outs = []
        for seed in ("0", "1"):
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=REPO_ROOT,
                env={"PYTHONHASHSEED": seed, "PATH": "", "SYSTEMROOT": "C:\\Windows"},
                capture_output=True,
                text=True,
                check=True,
            )
            outs.append(proc.stdout.strip())
        assert outs[0] == outs[1]

    def test_optional_encoder_backend_is_a_signal_and_never_raises(self):
        """Not installed in the default environment -- and that is a degraded
        signal, not an exception, so the harness still runs."""
        signal = load_embedding_backend()
        assert signal.status in {SignalStatus.PRESENT, SignalStatus.ABSENT_UNINFORMATIVE}
        if signal.degraded:
            assert "sentence_transformers" in (signal.reason_code or "")

    def test_tfidf_rows_are_l2_normalised(self):
        vec = TfidfVectoriser()
        docs = [f"the {t} figure was published today" for t in TOPICS]
        vec.fit(docs)
        norms = np.linalg.norm(vec.transform(docs), axis=1)
        assert np.allclose(norms, 1.0)

    def test_tfidf_vocabulary_does_not_depend_on_corpus_order(self):
        docs = [f"the {t} figure was published" for t in TOPICS]
        a, b = TfidfVectoriser(), TfidfVectoriser()
        a.fit(docs)
        b.fit(list(reversed(docs)))
        assert a.vocabulary_ == b.vocabulary_
        assert np.allclose(a.idf_, b.idf_)

    def test_tfidf_discounts_a_term_that_appears_everywhere(self):
        docs = [f"ubiquitous {t} token" for t in TOPICS]
        vec = TfidfVectoriser()
        vec.fit(docs)
        weights = vec.idf_
        assert weights[vec.vocabulary_["ubiquitous"]] < weights[vec.vocabulary_["canal"]]


class TestSoftmaxHead:
    def test_probabilities_are_a_distribution(self):
        head = SoftmaxRegression()
        x = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.9, 0.1]])
        head.fit(x, [SUP, REF, SUP, REF])
        probs = head.predict_proba(x)
        assert np.allclose(probs.sum(axis=1), 1.0)

    def test_fits_separable_data(self):
        rng = np.random.default_rng(0)
        x = np.vstack([rng.normal(2.0, 0.3, (60, 3)), rng.normal(-2.0, 0.3, (60, 3))])
        labels = [SUP] * 60 + [REF] * 60
        head = SoftmaxRegression(standardize=True)
        head.fit(x, labels)
        assert np.mean([p.label is y for p, y in zip(head.predict(x), labels, strict=True)]) > 0.95

    def test_single_class_training_is_certain_rather_than_undefined(self):
        head = SoftmaxRegression()
        head.fit(np.zeros((5, 2)), [SUP] * 5)
        preds = head.predict(np.zeros((2, 2)))
        assert [p.label for p in preds] == [SUP, SUP]
        assert all(p.confidence == pytest.approx(1.0) for p in preds)

    def test_a_constant_feature_does_not_produce_nan(self):
        """Standardising a zero-variance column would divide by zero and take
        every other feature with it."""
        x = np.hstack([np.ones((20, 1)), np.linspace(0, 1, 20).reshape(-1, 1)])
        head = SoftmaxRegression(standardize=True)
        head.fit(x, [SUP] * 10 + [REF] * 10)
        assert np.all(np.isfinite(head.predict_proba(x)))


class TestMacroF1:
    def test_averages_only_over_classes_present_in_gold(self):
        gold = [SUP, SUP, REF, REF]
        assert macro_f1(gold, gold) == pytest.approx(1.0)

    def test_a_constant_predictor_is_punished(self):
        gold = [SUP, SUP, REF, REF]
        assert macro_f1(gold, [SUP] * 4) < 0.5

    def test_empty_input_is_safe(self):
        assert macro_f1([], []) == 0.0
