"""Baseline suite B0-B4 for the verification evaluation harness.

A baseline suite is not a formality here. Two of its five members are
falsification tools, and both were chosen because they have already embarrassed
published work in this exact task family.

**B4 (MUSE) is mandatory.** Papadopoulos et al. (2024), *"Similarity over
Factuality: Are We Making Progress on Multimodal Out-of-Context Misinformation
Detection?"*, show that plain similarity between an image-text pair and
retrieved external evidence -- with no factual reasoning of any kind -- competes
with or beats purpose-built multimodal out-of-context detectors on
NewsCLIPpings and VERITE. Any number this project reports on a multimodal split
is uninterpretable without MUSE in the same table, so `run_suite` warns loudly
when it is absent instead of quietly emitting a suite that cannot support its
own conclusion.

**B1 (claim-only TF-IDF) is a benchmark-validity probe, not a model.** It sees
the claim text and nothing else -- no evidence, by construction. If it scores
well, what has been measured is the dataset, not the classifier: the result
replicates hypothesis-only NLI baselines (Poliak et al. 2018; Gururangan et al.
2018) and claim-only FEVER baselines (Schuster et al. 2019), where surface style
predicts the label far above the majority rate. A strong B1 *lowers* the ceiling
on what any result from that split can claim, so it is surfaced as a warning
rather than as a leaderboard row.

The other three bracket the space between: B0 fixes the floor, B2 measures how
much is reachable from lexical overlap alone, and B3 isolates embedding
similarity from MUSE's multimodal evidence structure -- so a MUSE-over-B3 gap is
attributable to the evidence modality rather than to "embeddings work".

**Everything here runs offline with no heavy dependencies.** The default
embedding backend is a signed hashing vectoriser (Weinberger et al. 2009) in
pure numpy; a real encoder is *injected*, never downloaded.
`load_embedding_backend` exists for that injection and returns
`Signal.unavailable` rather than raising when the optional dependency is
missing, consistent with the invariant that governs the rest of the system: a
failed component must never be readable as an affirmative result. The same rule
applies one level up -- `run_baseline` converts any failure, malformed
prediction, or out-of-range confidence into an explicit absence, because a
baseline that crashed halfway and returned garbage would otherwise enter the
comparison table as a *beaten* system and inflate every delta in it.

**Scoring convention.** Every baseline emits `(label, confidence)` per item,
where confidence is top-label confidence. `ml.evaluation.metrics` then consumes
`(confidence, correct)` for risk-coverage and the same pair as
`(probs, outcomes)` for calibration -- i.e. calibration is *top-label*
calibration, which is the quantity a selective-prediction system with an
abstention policy actually has to be calibrated on.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Protocol, runtime_checkable

import numpy as np

from ml.evaluation.metrics import (
    CalibrationReport,
    ComparisonResult,
    RiskCoverageCurve,
    calibration_report,
    holm_bonferroni,
    paired_bootstrap,
    risk_coverage_curve,
)
from services.pipeline.contracts.types import (
    PREDICTABLE_STATUSES,
    EpistemicStatus,
    Signal,
    new_id,
)
from services.pipeline.independence.mass import tokenize

log = logging.getLogger(__name__)

Array = np.ndarray

#: Maps a batch of strings to a row-per-string matrix. Deliberately a plain
#: callable rather than a class: the offline default, a cached CLIP encoder and
#: a remote embedding service all satisfy it, and tests can pass a lambda.
Vectoriser = Callable[[Sequence[str]], Array]


# --------------------------------------------------------------------------
# Data contract
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EvalItem:
    """One scored unit. Frozen because a baseline must not be able to edit the
    evaluation set it is being scored on -- an easy and silent way to leak.

    The two evidence fields mirror MUSE's asymmetric retrieval: ``evidence`` is
    textual evidence (in the published setup, retrieved by *image* search) and
    ``image_evidence`` is visual evidence (retrieved by *text* search). Both are
    strings, and so is ``image_ref``, because every modality reaches this module
    through the injected vectoriser: with the offline default those strings are
    literal text, and with a multimodal encoder ``image_ref`` is whatever key
    that encoder resolves to pixels. Keeping one string-in/vector-out interface
    is what lets the text-only default and the published multimodal setup run
    the *same* feature code rather than two implementations that drift.
    """

    claim: str
    label: EpistemicStatus
    evidence: tuple[str, ...] = ()
    image_evidence: tuple[str, ...] = ()
    image_ref: str | None = None
    id: str = field(default_factory=lambda: new_id("item"))
    #: Cluster key for cluster-aware splitting. Carried here so `run_suite` can
    #: detect a train/test group overlap and mark the whole table optimistic;
    #: near-duplicate claims across a split are the standard way these datasets
    #: over-report.
    group_id: str | None = None


@dataclass(frozen=True, slots=True)
class Prediction:
    label: EpistemicStatus
    #: Top-label probability, in [0, 1]. Not a margin and not a logit: the
    #: metric suite treats it as a probability of correctness.
    confidence: float


@runtime_checkable
class Baseline(Protocol):
    """Every baseline is fit on train and emits one `Prediction` per test item.

    ``degraded_reason`` is part of the contract rather than an implementation
    detail: a baseline whose injected backend failed must be able to say so
    without raising and without returning predictions, so that `run_baseline`
    can drop it from the table instead of scoring a degraded system as though
    it had been beaten.
    """

    degraded_reason: str | None

    @property
    def name(self) -> str: ...

    def fit(self, items: Sequence[EvalItem]) -> None: ...

    def predict(self, items: Sequence[EvalItem]) -> list[Prediction]: ...


# --------------------------------------------------------------------------
# Embedding backends
# --------------------------------------------------------------------------


def _stable_hash(token: str) -> int:
    """blake2b, not `hash()`.

    Python salts `hash()` per process (PYTHONHASHSEED), so a vectoriser built on
    it silently produces different features on every run -- which turns a
    reproducibility claim into a lie that only shows up as unexplained variance
    between two runs of the same seed.
    """
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")


@dataclass(slots=True)
class HashingVectoriser:
    """Signed hashing trick (Weinberger et al. 2009), pure numpy, zero downloads.

    The sign bit makes collision cross-terms cancel in expectation, so inner
    products are unbiased estimates of the exact bag-of-words inner product --
    which is the only reason a 4k-dimensional sketch is usable as a similarity
    surrogate at all.

    **Read the caveat before quoting a number from it.** This is bag-of-words
    cosine wearing an embedding's clothes: it has no synonymy, no word order and
    no cross-modal alignment. B3 and B4 running on it measure lexical overlap in
    a projected space, so they are a *lower* bound on the published similarity
    baselines, not a reproduction of them. Injecting a real encoder is required
    before a MUSE comparison is reportable; the default exists so the suite runs
    offline in CI and so a missing model never blocks the harness.
    """

    n_features: int = 4096

    def __call__(self, texts: Sequence[str]) -> Array:
        out = np.zeros((len(texts), self.n_features), dtype=float)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                h = _stable_hash(token)
                out[row, h % self.n_features] += 1.0 if (h >> 63) & 1 else -1.0
        return out


def load_embedding_backend(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Signal[Vectoriser]:
    """Try to build a real sentence encoder; never raise, never download here.

    The import is lazy and guarded because `sentence-transformers` is an
    optional extra and is not installed in the default environment. The returned
    closure constructs the model on *first call*, which is the step that may
    touch the network -- so resolving this Signal is cheap and offline, and only
    a caller that actually uses the vectoriser pays for the model. The default
    suite never takes this path.
    """
    try:
        import sentence_transformers  # noqa: F401  (probe only; model built lazily)
    except Exception as exc:
        return Signal.unavailable(f"sentence_transformers_unavailable:{type(exc).__name__}")

    state: dict[str, object] = {}

    def encode(texts: Sequence[str]) -> Array:
        if "model" not in state:
            from sentence_transformers import SentenceTransformer

            state["model"] = SentenceTransformer(model_name)
        model = state["model"]
        return np.asarray(model.encode(list(texts)), dtype=float)  # type: ignore[attr-defined]

    return Signal.present(encode)


def _l2_normalise(matrix: Array) -> Array:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0.0, 1.0, norms)


@dataclass(slots=True)
class _EncodedCorpus:
    """Unique-text encoding cache with L2-normalised rows, so every similarity
    downstream is a dot product.

    De-duplication is not a micro-optimisation: an injected encoder may be a
    network service or a GPU model, and the same claim string appears in every
    feature group of MUSE. Encoding the corpus once per call bounds the cost at
    one pass over the distinct strings.
    """

    matrix: Array
    index: dict[str, int]

    def row(self, text: str) -> Array:
        return self.matrix[self.index[text]]

    def rows(self, texts: Sequence[str]) -> Array:
        if not texts:
            return np.zeros((0, self.matrix.shape[1]), dtype=float)
        return self.matrix[[self.index[t] for t in texts]]


def encode_corpus(vectoriser: Vectoriser, texts: Sequence[str]) -> Signal[_EncodedCorpus]:
    """Encode a corpus, returning an explicit absence when the backend fails.

    Shape is validated rather than trusted: a vectoriser that silently returns
    the wrong row count would misalign every item's features against every other
    item's, producing a plausible-looking but meaningless accuracy.
    """
    unique = list(dict.fromkeys(texts))
    if not unique:
        return Signal.present(_EncodedCorpus(np.zeros((0, 1), dtype=float), {}))
    try:
        matrix = np.asarray(vectoriser(unique), dtype=float)
    except Exception as exc:
        return Signal.unavailable(f"vectoriser_failed:{type(exc).__name__}")
    if matrix.ndim != 2 or matrix.shape[0] != len(unique):
        return Signal.unavailable(f"vectoriser_shape:{getattr(matrix, 'shape', None)}")
    if not np.all(np.isfinite(matrix)):
        return Signal.unavailable("vectoriser_non_finite")
    index = {text: i for i, text in enumerate(unique)}
    return Signal.present(_EncodedCorpus(_l2_normalise(matrix), index))


# --------------------------------------------------------------------------
# TF-IDF
# --------------------------------------------------------------------------


@dataclass(slots=True)
class TfidfVectoriser:
    """Smoothed TF-IDF over the shared tokeniser, dense numpy.

    Dense because evaluation splits are thousands of rows, not millions, and a
    sparse implementation without scipy would cost more in bugs than it saves in
    memory. `max_features` is the guard: at the default the matrix is bounded at
    roughly n x 20k float64s regardless of how long the corpus is.

    The tokeniser is imported from `independence.mass` rather than redefined, so
    B2's overlap numbers and the derivation graph's Jaccard are computed over the
    same notion of a token. Two tokenisers means the lexical baseline and the
    dependence correction disagree about what a shared word is, and the
    comparison between them stops meaning anything.
    """

    max_features: int = 20_000
    min_df: int = 1
    sublinear_tf: bool = True
    vocabulary_: dict[str, int] = field(default_factory=dict)
    idf_: Array = field(default_factory=lambda: np.zeros(0, dtype=float))

    def fit(self, docs: Sequence[str]) -> None:
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(tokenize(doc)))
        n = max(1, len(docs))

        kept = [t for t, c in df.items() if c >= self.min_df]
        # Deterministic truncation. Sorting by descending df with a lexical
        # tie-break means the vocabulary does not depend on the order the split
        # happened to be shuffled into -- otherwise a reshuffle silently changes
        # which features exist and the "same seed" run is not the same run.
        kept.sort(key=lambda t: (-df[t], t))
        kept = sorted(kept[: self.max_features])

        self.vocabulary_ = {t: i for i, t in enumerate(kept)}
        self.idf_ = np.array([math.log((1 + n) / (1 + df[t])) + 1.0 for t in kept], dtype=float)

    def transform(self, docs: Sequence[str]) -> Array:
        out = np.zeros((len(docs), len(self.vocabulary_)), dtype=float)
        for row, doc in enumerate(docs):
            for token in tokenize(doc):
                col = self.vocabulary_.get(token)
                if col is not None:
                    out[row, col] += 1.0
        if self.sublinear_tf:
            # log1p rather than 1+log(tf): the zero-preserving variant, so an
            # absent term stays exactly zero instead of becoming -inf.
            np.log1p(out, out=out)
        out *= self.idf_
        return _l2_normalise(out)


# --------------------------------------------------------------------------
# Shared classifier head
# --------------------------------------------------------------------------


def _softmax(logits: Array) -> Array:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


@dataclass(slots=True)
class SoftmaxRegression:
    """Multinomial logistic regression by full-batch gradient descent, numpy only.

    One head serves every baseline that produces features, which is what makes
    B1-B4 comparable: a difference between them is a difference in *features*,
    not in optimiser, regularisation or capacity. It is also the most
    conservative reading of the MUSE result -- if similarity features alone
    suffice, a linear head on them should show it, and any extra capacity would
    confound "similarity is enough" with "the classifier was big enough".

    Step size uses a bold-driver rule (halve on an uphill step, grow 5% on a
    downhill one) because the same head takes L2-normalised TF-IDF rows and
    standardised similarity features, whose gradient scales differ by orders of
    magnitude; one fixed learning rate either diverges on the first or crawls on
    the second, and a crawling baseline understates the artefact it exists to
    detect.
    """

    lr: float = 0.5
    epochs: int = 500
    l2: float = 1e-4
    tol: float = 1e-8
    standardize: bool = False
    classes_: tuple[EpistemicStatus, ...] = ()
    weights_: Array = field(default_factory=lambda: np.zeros((0, 0), dtype=float))
    bias_: Array = field(default_factory=lambda: np.zeros(0, dtype=float))
    mean_: Array = field(default_factory=lambda: np.zeros(0, dtype=float))
    scale_: Array = field(default_factory=lambda: np.ones(0, dtype=float))

    def _scaled(self, x: Array) -> Array:
        if not self.standardize or self.mean_.size == 0:
            return x
        return (x - self.mean_) / self.scale_

    def fit(self, x: Array, labels: Sequence[EpistemicStatus]) -> None:
        x = np.asarray(x, dtype=float)
        n, d = x.shape
        # Lexical class ordering, again for reproducibility: the class index a
        # weight column belongs to must not depend on row order.
        self.classes_ = tuple(sorted(set(labels), key=lambda s: s.value))
        k = len(self.classes_)
        if n == 0 or k == 0:
            self.weights_ = np.zeros((d, max(k, 1)), dtype=float)
            self.bias_ = np.zeros(max(k, 1), dtype=float)
            return

        if self.standardize:
            self.mean_ = x.mean(axis=0)
            std = x.std(axis=0)
            # A constant feature carries no information; dividing by its zero
            # spread would turn it into inf and destroy every other feature.
            self.scale_ = np.where(std < 1e-12, 1.0, std)
        xs = self._scaled(x)

        pos = {c: i for i, c in enumerate(self.classes_)}
        onehot = np.zeros((n, k), dtype=float)
        onehot[np.arange(n), [pos[c] for c in labels]] = 1.0

        w = np.zeros((d, k), dtype=float)
        b = np.zeros(k, dtype=float)

        def loss(weights: Array, bias: Array) -> float:
            logits = xs @ weights + bias
            shifted = logits - logits.max(axis=1, keepdims=True)
            log_norm = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
            log_p = shifted - log_norm
            return float(-(onehot * log_p).sum() / n + 0.5 * self.l2 * float((weights**2).sum()))

        current = loss(w, b)
        lr = self.lr
        for _ in range(self.epochs):
            grad = (_softmax(xs @ w + b) - onehot) / n
            cand_w = w - lr * (xs.T @ grad + self.l2 * w)
            cand_b = b - lr * grad.sum(axis=0)
            cand_loss = loss(cand_w, cand_b)
            if cand_loss > current:
                lr *= 0.5
                if lr < 1e-10:
                    break
                continue
            improved = current - cand_loss
            w, b, current = cand_w, cand_b, cand_loss
            if improved < self.tol:
                break
            lr *= 1.05

        self.weights_, self.bias_ = w, b

    def predict_proba(self, x: Array) -> Array:
        x = np.asarray(x, dtype=float)
        if not self.classes_ or x.shape[0] == 0:
            return np.zeros((x.shape[0], max(len(self.classes_), 1)), dtype=float)
        return _softmax(self._scaled(x) @ self.weights_ + self.bias_)

    def predict(self, x: Array) -> list[Prediction]:
        probs = self.predict_proba(x)
        if not self.classes_:
            return []
        idx = probs.argmax(axis=1)
        return [
            Prediction(self.classes_[int(i)], float(probs[r, int(i)])) for r, i in enumerate(idx)
        ]


# --------------------------------------------------------------------------
# B0 -- majority class
# --------------------------------------------------------------------------


@dataclass(slots=True)
class MajorityClass:
    """B0. The floor every other number is read against.

    Confidence is the *training prior*, not 1.0. A constant confidence gives a
    flat risk-coverage curve, which is the correct null for selective
    prediction: no ability whatsoever to rank its own errors. Emitting 1.0 would
    make the floor look like a perfectly confident system rather than a
    perfectly uninformative one, and would put B0's Brier score in a range no
    real system should ever be compared against.
    """

    name: ClassVar[str] = "B0_majority_class"
    degraded_reason: str | None = None
    label_: EpistemicStatus | None = None
    prior_: float = 0.0

    def fit(self, items: Sequence[EvalItem]) -> None:
        counts = Counter(item.label for item in items)
        if not counts:
            self.degraded_reason = "empty_training_set"
            return
        self.degraded_reason = None
        # Lexical tie-break: a 50/50 split must not resolve differently because
        # the loader shuffled the rows the other way.
        self.label_ = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].value))[0][0]
        self.prior_ = counts[self.label_] / sum(counts.values())

    def predict(self, items: Sequence[EvalItem]) -> list[Prediction]:
        if self.degraded_reason or self.label_ is None:
            return []
        return [Prediction(self.label_, self.prior_) for _ in items]


# --------------------------------------------------------------------------
# B1 -- claim-only TF-IDF + logistic regression (validity probe)
# --------------------------------------------------------------------------


@dataclass(slots=True)
class TfidfLogisticRegression:
    """B1. Shortcut probe: claim text in, label out, no evidence anywhere.

    `use_evidence` defaults to False and should stay there. The point of this
    baseline is *not* to verify claims -- it cannot -- but to measure how much of
    a split is predictable from the writing style of the claim alone. Feeding it
    evidence turns a validity probe into a weak retrieval model and destroys the
    only reading its score supports.

    What a high score means, concretely: the benchmark contains a surface
    correlate of the label (fabricated claims phrased more sensationally, real
    ones lifted from wire copy, a generator with a tell). A system that beats B1
    by a few points on such a split has not been shown to verify anything; it has
    been shown to exploit the same correlate slightly better. The suite therefore
    treats a strong B1 as a *warning about the data*, not a row to beat.
    """

    name: ClassVar[str] = "B1_tfidf_logreg"
    use_evidence: bool = False
    max_features: int = 20_000
    min_df: int = 1
    l2: float = 1e-3
    epochs: int = 500
    degraded_reason: str | None = None
    tfidf_: TfidfVectoriser = field(default_factory=TfidfVectoriser)
    head_: SoftmaxRegression = field(default_factory=SoftmaxRegression)

    def _text(self, item: EvalItem) -> str:
        if not self.use_evidence:
            return item.claim
        return " ".join([item.claim, *item.evidence])

    def fit(self, items: Sequence[EvalItem]) -> None:
        if not items:
            self.degraded_reason = "empty_training_set"
            return
        self.degraded_reason = None
        self.tfidf_ = TfidfVectoriser(max_features=self.max_features, min_df=self.min_df)
        docs = [self._text(i) for i in items]
        self.tfidf_.fit(docs)
        self.head_ = SoftmaxRegression(lr=1.0, epochs=self.epochs, l2=self.l2, standardize=False)
        self.head_.fit(self.tfidf_.transform(docs), [i.label for i in items])

    def predict(self, items: Sequence[EvalItem]) -> list[Prediction]:
        if self.degraded_reason or not items:
            return []
        return self.head_.predict(self.tfidf_.transform([self._text(i) for i in items]))


# --------------------------------------------------------------------------
# B2 -- lexical overlap
# --------------------------------------------------------------------------


@dataclass(slots=True)
class LexicalOverlap:
    """B2. How far claim-evidence word overlap alone gets you.

    Overlap is measured four ways because the naive one is misleading. Plain
    Jaccard is dominated by function words, so an IDF-weighted claim coverage is
    computed alongside it: a claim whose *rare* tokens all appear in the evidence
    is a materially different situation from one that merely shares "the" and
    "of" with a long passage.

    The evidence *count* is included as a feature on purpose. In several public
    sets, how much evidence a claim has is itself correlated with its label -- an
    artefact of how the set was built, not a property of the world. Making it an
    explicit feature means the probe reports that artefact instead of hiding it
    inside an accuracy number nobody can decompose.
    """

    name: ClassVar[str] = "B2_lexical_overlap"
    l2: float = 1e-3
    epochs: int = 400
    degraded_reason: str | None = None
    idf_: dict[str, float] = field(default_factory=dict)
    default_idf_: float = 1.0
    head_: SoftmaxRegression = field(default_factory=SoftmaxRegression)

    def _fit_idf(self, items: Sequence[EvalItem]) -> None:
        df: Counter[str] = Counter()
        n_docs = 0
        for item in items:
            for text in (item.claim, *item.evidence):
                df.update(set(tokenize(text)))
                n_docs += 1
        n_docs = max(1, n_docs)
        self.idf_ = {t: math.log((1 + n_docs) / (1 + c)) + 1.0 for t, c in df.items()}
        # An unseen token is rarer than anything observed, so it gets the
        # maximum observed IDF rather than a neutral 1.0 -- otherwise every
        # out-of-vocabulary entity in the test split silently reads as common.
        self.default_idf_ = max(self.idf_.values(), default=1.0)

    def features(self, item: EvalItem) -> Array:
        claim = set(tokenize(item.claim))
        jaccards: list[float] = []
        coverages: list[float] = []
        weighted: list[float] = []
        claim_mass = sum(self.idf_.get(t, self.default_idf_) for t in claim) or 1.0

        for passage in item.evidence:
            tokens = set(tokenize(passage))
            union = claim | tokens
            shared = claim & tokens
            jaccards.append(len(shared) / len(union) if union else 0.0)
            coverages.append(len(shared) / len(claim) if claim else 0.0)
            weighted.append(
                sum(self.idf_.get(t, self.default_idf_) for t in shared) / claim_mass
            )

        return np.array(
            [
                max(jaccards, default=0.0),
                float(np.mean(jaccards)) if jaccards else 0.0,
                max(coverages, default=0.0),
                max(weighted, default=0.0),
                math.log1p(len(item.evidence)),
                1.0 if item.evidence else 0.0,
            ],
            dtype=float,
        )

    def fit(self, items: Sequence[EvalItem]) -> None:
        if not items:
            self.degraded_reason = "empty_training_set"
            return
        self.degraded_reason = None
        self._fit_idf(items)
        x = np.vstack([self.features(i) for i in items])
        self.head_ = SoftmaxRegression(lr=0.5, epochs=self.epochs, l2=self.l2, standardize=True)
        self.head_.fit(x, [i.label for i in items])

    def predict(self, items: Sequence[EvalItem]) -> list[Prediction]:
        if self.degraded_reason or not items:
            return []
        return self.head_.predict(np.vstack([self.features(i) for i in items]))


# --------------------------------------------------------------------------
# B3 -- embedding similarity
# --------------------------------------------------------------------------


@dataclass(slots=True)
class SimilarityBaseline:
    """B3. Cosine between claim and evidence under an injectable encoder.

    This is MUSE with the multimodal evidence structure removed, and that is its
    entire purpose: if B4 beats B3, the gain is attributable to the cross-modal
    evidence groups rather than to "embeddings beat words", which is the
    confound a single similarity baseline cannot rule out.

    Aggregation keeps max, mean and a top-k mean separately. Max alone is
    dominated by one lucky near-duplicate passage; mean alone is diluted to
    nothing by a long tail of irrelevant retrievals. The presence indicator is
    not decoration -- see the note in `MuseBaseline` on why a missing modality
    must never be encoded as similarity 0.
    """

    name: ClassVar[str] = "B3_similarity"
    vectoriser: Vectoriser = field(default_factory=HashingVectoriser)
    top_k: int = 3
    l2: float = 1e-3
    epochs: int = 400
    degraded_reason: str | None = None
    head_: SoftmaxRegression = field(default_factory=SoftmaxRegression)

    def _corpus(self, items: Sequence[EvalItem]) -> Signal[_EncodedCorpus]:
        texts: list[str] = []
        for item in items:
            texts.append(item.claim)
            texts.extend(item.evidence)
        return encode_corpus(self.vectoriser, texts)

    def _features(self, item: EvalItem, corpus: _EncodedCorpus) -> Array:
        sims = corpus.rows(item.evidence) @ corpus.row(item.claim)
        top, mean, topk = _aggregate(sims, self.top_k)
        return np.array([top, mean, topk, 1.0 if sims.size else 0.0], dtype=float)

    def fit(self, items: Sequence[EvalItem]) -> None:
        if not items:
            self.degraded_reason = "empty_training_set"
            return
        corpus = self._corpus(items)
        if corpus.degraded or corpus.value is None:
            self.degraded_reason = corpus.reason_code or "encoder_unavailable"
            return
        self.degraded_reason = None
        x = np.vstack([self._features(i, corpus.value) for i in items])
        self.head_ = SoftmaxRegression(lr=0.5, epochs=self.epochs, l2=self.l2, standardize=True)
        self.head_.fit(x, [i.label for i in items])

    def predict(self, items: Sequence[EvalItem]) -> list[Prediction]:
        if self.degraded_reason or not items:
            return []
        corpus = self._corpus(items)
        if corpus.degraded or corpus.value is None:
            self.degraded_reason = corpus.reason_code or "encoder_unavailable"
            return []
        return self.head_.predict(np.vstack([self._features(i, corpus.value) for i in items]))


# --------------------------------------------------------------------------
# B4 -- MUSE
# --------------------------------------------------------------------------


def _aggregate(sims: Array, top_k: int) -> tuple[float, float, float]:
    if sims.size == 0:
        return 0.0, 0.0, 0.0
    ordered = np.sort(sims)[::-1][: max(1, top_k)]
    return float(sims.max()), float(sims.mean()), float(ordered.mean())


@dataclass(slots=True)
class MuseBaseline:
    """B4. MUSE -- the mandatory comparator.

    **What was implemented.** Following Papadopoulos et al. (2024): given a pair
    (image I, caption C) and two retrieved evidence sets -- textual evidence T
    and visual evidence V -- encode everything into one space and build a feature
    vector of cosine similarities only, then classify. Five groups are used:

      * ``s(I, C)``            -- pair-internal coherence
      * ``s(C, T)``            -- caption against textual evidence
      * ``s(I, V)``            -- image against visual evidence
      * ``s(I, T)``            -- cross-modal, image against textual evidence
      * ``s(C, V)``            -- cross-modal, caption against visual evidence

    each aggregated by max and mean, plus one presence indicator per modality.
    No factuality, entailment, stance or reasoning step exists anywhere in the
    computation, which is the whole point: the published result is that this is
    competitive with purpose-built out-of-context detectors, so a system claiming
    to *reason* has to beat it before that claim means anything.

    **Deviations, stated plainly.**

      1. *Encoder.* The paper uses CLIP. The default here is the offline hashing
         vectoriser, so the default run is a text-only lower bound and is NOT a
         reproduction. Injecting a CLIP-style encoder that resolves `image_ref`
         to pixels makes this the published computation.
      2. *Head.* A linear softmax head replaces the paper's small trained
         network. Deliberately conservative: it removes classifier capacity as an
         explanation for MUSE's performance, at the cost of possibly
         *understating* it. An understated mandatory comparator is the dangerous
         direction, so this is recorded as a known bias, not a neutral choice.
      3. *Labels.* Predictions are `EpistemicStatus`, not the binary
         pristine/falsified target. VERITE's out-of-context and miscaptioned
         classes both map to REFUTED on this axis; separating them is an Axis-2
         (`FrameFlag`) evaluation and is out of scope for this suite.
      4. *Aggregation.* Max and mean over each group; the paper's exact top-k
         schedule over evidence is not reproduced.

    **Why the presence indicators exist.** A missing modality encoded as
    similarity 0.0 is indistinguishable from a modality that is present and
    perfectly orthogonal. Those are opposite situations -- "we could not look" vs
    "we looked and found nothing related" -- and collapsing them is the same
    error `SignalStatus` exists to prevent one layer up. Without the indicator, a
    text-only split silently trains the head to read absence as dissimilarity.
    """

    name: ClassVar[str] = "B4_muse"
    vectoriser: Vectoriser = field(default_factory=HashingVectoriser)
    l2: float = 1e-3
    epochs: int = 400
    degraded_reason: str | None = None
    head_: SoftmaxRegression = field(default_factory=SoftmaxRegression)

    def _corpus(self, items: Sequence[EvalItem]) -> Signal[_EncodedCorpus]:
        texts: list[str] = []
        for item in items:
            texts.append(item.claim)
            texts.extend(item.evidence)
            texts.extend(item.image_evidence)
            if item.image_ref is not None:
                texts.append(item.image_ref)
        return encode_corpus(self.vectoriser, texts)

    def features(self, item: EvalItem, corpus: _EncodedCorpus) -> Array:
        caption = corpus.row(item.claim)
        textual = corpus.rows(item.evidence)
        visual = corpus.rows(item.image_evidence)
        has_image = item.image_ref is not None
        image = corpus.row(item.image_ref) if has_image else np.zeros_like(caption)

        pair = float(image @ caption) if has_image else 0.0
        ct_max, ct_mean, _ = _aggregate(textual @ caption, 1)
        iv_max, iv_mean, _ = _aggregate(visual @ image, 1) if has_image else (0.0, 0.0, 0.0)
        it_max, it_mean, _ = _aggregate(textual @ image, 1) if has_image else (0.0, 0.0, 0.0)
        cv_max, cv_mean, _ = _aggregate(visual @ caption, 1)

        return np.array(
            [
                pair,
                ct_max,
                ct_mean,
                iv_max,
                iv_mean,
                it_max,
                it_mean,
                cv_max,
                cv_mean,
                1.0 if has_image else 0.0,
                1.0 if textual.shape[0] else 0.0,
                1.0 if visual.shape[0] else 0.0,
            ],
            dtype=float,
        )

    def fit(self, items: Sequence[EvalItem]) -> None:
        if not items:
            self.degraded_reason = "empty_training_set"
            return
        corpus = self._corpus(items)
        if corpus.degraded or corpus.value is None:
            self.degraded_reason = corpus.reason_code or "encoder_unavailable"
            return
        self.degraded_reason = None
        x = np.vstack([self.features(i, corpus.value) for i in items])
        self.head_ = SoftmaxRegression(lr=0.5, epochs=self.epochs, l2=self.l2, standardize=True)
        self.head_.fit(x, [i.label for i in items])

    def predict(self, items: Sequence[EvalItem]) -> list[Prediction]:
        if self.degraded_reason or not items:
            return []
        corpus = self._corpus(items)
        if corpus.degraded or corpus.value is None:
            self.degraded_reason = corpus.reason_code or "encoder_unavailable"
            return []
        return self.head_.predict(np.vstack([self.features(i, corpus.value) for i in items]))


def default_baselines(vectoriser: Vectoriser | None = None) -> list[Baseline]:
    """B0-B4 with the offline defaults. MUSE is included and must stay included."""
    vec: Vectoriser = vectoriser if vectoriser is not None else HashingVectoriser()
    return [
        MajorityClass(),
        TfidfLogisticRegression(),
        LexicalOverlap(),
        SimilarityBaseline(vectoriser=vec),
        MuseBaseline(vectoriser=vec),
    ]


# --------------------------------------------------------------------------
# Running the suite
# --------------------------------------------------------------------------


def run_baseline(
    baseline: Baseline, train: Sequence[EvalItem], test: Sequence[EvalItem]
) -> Signal[list[Prediction]]:
    """Fit and predict, converting every failure into an explicit absence.

    This is the enforcement point for the invariant that a crashed component
    must never read as an affirmative signal. A baseline that raises, that
    reports a degraded backend, that returns the wrong number of predictions, or
    that emits a confidence outside [0, 1] is *removed from the table* -- not
    scored at whatever accuracy its partial output happens to yield. Scoring it
    would be worse than dropping it: a broken comparator with near-chance output
    inflates every delta measured against it, which is precisely the direction
    that manufactures a positive result.
    """
    try:
        baseline.fit(train)
        predictions = list(baseline.predict(test))

        reason = getattr(baseline, "degraded_reason", None)
        if reason:
            return Signal.unavailable(str(reason))
        if len(predictions) != len(test):
            return Signal.unavailable(f"expected {len(test)} predictions, got {len(predictions)}")
        for p in predictions:
            if not isinstance(p.label, EpistemicStatus):
                return Signal.unavailable(f"label outside the vocabulary: {p.label!r}")
            if not math.isfinite(p.confidence) or not 0.0 <= p.confidence <= 1.0:
                return Signal.unavailable(f"confidence out of range: {p.confidence!r}")
        return Signal.present(predictions)
    except Exception as exc:
        log.warning("baseline %s failed: %s", getattr(baseline, "name", "?"), exc)
        return Signal.unavailable(f"{type(exc).__name__}: {exc}")


def macro_f1(gold: Sequence[EpistemicStatus], predicted: Sequence[EpistemicStatus]) -> float:
    """Macro-F1 over classes *present in the gold labels*.

    Averaging over the full `EpistemicStatus` space instead would score a system
    zero on categories the split never contained, which makes macro-F1 a function
    of the enum's size rather than of the system.
    """
    classes = sorted(set(gold), key=lambda s: s.value)
    if not classes:
        return 0.0
    scores = []
    for c in classes:
        tp = sum(1 for g, p in zip(gold, predicted, strict=True) if g is c and p is c)
        fp = sum(1 for g, p in zip(gold, predicted, strict=True) if g is not c and p is c)
        fn = sum(1 for g, p in zip(gold, predicted, strict=True) if g is c and p is not c)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(scores))


@dataclass(slots=True)
class BaselineRow:
    name: str
    n: int
    accuracy: float
    macro_f1: float
    aurc: float
    coverage_at_risk: float
    calibration: CalibrationReport
    curve: RiskCoverageCurve
    predictions: tuple[Prediction, ...]
    correct: Array
    confidence: Array
    #: None only for the reference row itself.
    delta: ComparisonResult | None = None


@dataclass(slots=True)
class SuiteReport:
    """The comparison table, plus everything needed to read it honestly.

    `warnings` is not cosmetic and is printed with the table: a suite whose
    claim-only probe is strong, whose split leaks, or whose mandatory comparator
    is missing produces numbers that cannot mean what they appear to mean, and
    that has to travel with the numbers rather than in a separate document
    nobody opens.
    """

    rows: list[BaselineRow] = field(default_factory=list)
    unavailable: dict[str, str] = field(default_factory=dict)
    reference: str = ""
    n_items: int = 0
    risk_budget: float = 0.2
    gold_nei_excluded: int = 0
    warnings: list[str] = field(default_factory=list)

    def row(self, name: str) -> BaselineRow | None:
        return next((r for r in self.rows if r.name == name), None)

    def compare(
        self, a: str, b: str, *, n_boot: int = 2000, seed: int = 0
    ) -> ComparisonResult | None:
        """Paired bootstrap between any two scored baselines, computed on demand.

        All-pairs is not precomputed: with k baselines it is k^2 bootstraps, and
        every one of them that nobody asked for is another test in a family that
        `corrected_significance` then has to pay for.
        """
        ra, rb = self.row(a), self.row(b)
        if ra is None or rb is None:
            return None
        return paired_bootstrap(ra.correct, rb.correct, n_boot=n_boot, seed=seed)

    def corrected_significance(self, alpha: float = 0.05) -> dict[str, bool]:
        """Holm-Bonferroni over the family of deltas against the reference.

        Four baselines against one reference is four tests; reporting each at
        alpha=0.05 is how a suite finds a significant result on pure noise about
        one run in five.
        """
        p_values = {r.name: r.delta.p_value for r in self.rows if r.delta is not None}
        return holm_bonferroni(p_values, alpha=alpha) if p_values else {}

    def table(self) -> str:
        header = (
            f"{'baseline':<24}{'n':>6}{'acc':>8}{'macroF1':>9}{'AURC':>8}"
            f"{'cov@r<=' + format(self.risk_budget, '.2f'):>12}{'Brier':>9}{'ECE':>8}"
            f"  delta vs {self.reference}"
        )
        lines = [header, "-" * len(header)]
        corrected = self.corrected_significance()
        for r in self.rows:
            cell = "reference"
            if r.delta is not None:
                mark = " HOLM*" if corrected.get(r.name) else (" *" if r.delta.significant else "")
                cell = (
                    f"{r.delta.delta:+.4f} "
                    f"CI[{r.delta.ci[0]:+.4f},{r.delta.ci[1]:+.4f}] "
                    f"p={r.delta.p_value:.4f} MDE={r.delta.mde:.4f}{mark}"
                )
            lines.append(
                f"{r.name:<24}{r.n:>6}{r.accuracy:>8.4f}{r.macro_f1:>9.4f}{r.aurc:>8.4f}"
                f"{r.coverage_at_risk:>12.4f}{r.calibration.brier:>9.4f}"
                f"{r.calibration.ece:>8.4f}  {cell}"
            )
        for name, reason in sorted(self.unavailable.items()):
            lines.append(f"{name:<24}{'--':>6}  UNAVAILABLE: {reason}")
        if self.gold_nei_excluded:
            lines.append(
                f"\ngold-NEI items excluded from fit and scoring: {self.gold_nei_excluded}"
            )
        if self.warnings:
            lines.append("")
            lines.extend(f"! {w}" for w in self.warnings)
        return "\n".join(lines)


def run_suite(
    train: Sequence[EvalItem],
    test: Sequence[EvalItem],
    *,
    baselines: Sequence[Baseline] | None = None,
    reference: str = MajorityClass.name,
    risk_budget: float = 0.2,
    n_boot: int = 2000,
    calibration_boot: int = 500,
    artefact_delta: float = 0.05,
    seed: int = 0,
) -> SuiteReport:
    """Evaluate every baseline on one split and return the comparison table.

    The split is taken as given -- cluster-aware splitting belongs to the dataset
    loader, not here -- but the *consequences* of a bad split are checked: group
    overlap between train and test is reported as leakage, and gold-NEI items are
    dropped from both sides with an explicit count. Gold-NEI is dropped because
    `PREDICTABLE_STATUSES` excludes it by design: it is produced by the abstention
    policy, not predicted as a class, and leaving it in the denominator makes
    accuracy a function of NEI prevalence while pretending to measure the
    classifier.

    Every non-reference row carries a paired bootstrap delta with a CI and an
    MDE, so a null result is legible as "no effect" or "no power" rather than
    being reported as the former when it is the latter.
    """
    members = list(baselines) if baselines is not None else default_baselines()

    fit_items, dropped_train = _drop_gold_nei(train)
    eval_items, dropped_test = _drop_gold_nei(test)

    report = SuiteReport(
        reference=reference,
        n_items=len(eval_items),
        risk_budget=risk_budget,
        gold_nei_excluded=dropped_train + dropped_test,
    )
    report.warnings.extend(_split_warnings(fit_items, eval_items, members))
    if not eval_items:
        report.warnings.append("EMPTY EVALUATION SET: nothing was scored.")
        return report

    gold = [i.label for i in eval_items]
    seen: Counter[str] = Counter()
    for baseline in members:
        # Names collide when a caller passes two configurations of the same
        # baseline; silently overwriting one of them would drop a row from the
        # table without saying so.
        raw = getattr(baseline, "name", type(baseline).__name__)
        seen[raw] += 1
        name = raw if seen[raw] == 1 else f"{raw}#{seen[raw]}"

        signal = run_baseline(baseline, fit_items, eval_items)
        if signal.degraded or signal.value is None:
            report.unavailable[name] = signal.reason_code or "unavailable"
            continue

        predictions = signal.value
        correct = np.array([p.label is g for p, g in zip(predictions, gold, strict=True)])
        confidence = np.array([p.confidence for p in predictions], dtype=float)
        curve = risk_coverage_curve(confidence, correct)
        report.rows.append(
            BaselineRow(
                name=name,
                n=len(eval_items),
                accuracy=float(correct.mean()),
                macro_f1=macro_f1(gold, [p.label for p in predictions]),
                aurc=curve.aurc,
                coverage_at_risk=curve.coverage_at_risk(risk_budget),
                calibration=calibration_report(
                    confidence, correct.astype(float), n_boot=calibration_boot, seed=seed
                ),
                curve=curve,
                predictions=tuple(predictions),
                correct=correct,
                confidence=confidence,
            )
        )

    _attach_deltas(report, n_boot=n_boot, seed=seed)
    report.warnings.extend(_validity_warnings(report, artefact_delta))
    return report


def _drop_gold_nei(items: Sequence[EvalItem]) -> tuple[list[EvalItem], int]:
    kept = [i for i in items if i.label in PREDICTABLE_STATUSES]
    return kept, len(items) - len(kept)


def _split_warnings(
    train: Sequence[EvalItem], test: Sequence[EvalItem], members: Sequence[Baseline]
) -> list[str]:
    out: list[str] = []
    if not any(isinstance(b, MuseBaseline) for b in members):
        out.append(
            "MANDATORY BASELINE MISSING: MUSE (B4) is absent. A plain similarity "
            "comparison is published as competitive with SOTA multimodal out-of-context "
            "detectors, so no result in this table is interpretable without it."
        )
    train_groups = {i.group_id for i in train if i.group_id is not None}
    test_groups = {i.group_id for i in test if i.group_id is not None}
    leaked = sorted(test_groups & train_groups)
    if leaked:
        out.append(
            f"SPLIT LEAKAGE: {len(leaked)} group(s) appear in both train and test "
            f"(e.g. {leaked[0]!r}). Every number below is optimistic."
        )
    return out


def _attach_deltas(report: SuiteReport, *, n_boot: int, seed: int) -> None:
    ref = report.row(report.reference)
    if ref is None:
        if not report.rows:
            return
        requested, ref = report.reference, report.rows[0]
        report.reference = ref.name
        report.warnings.append(
            f"REFERENCE MISSING: {requested!r} produced no scored row; every delta below is "
            f"against {ref.name!r} instead, which is not the intended floor."
        )
    for row in report.rows:
        if row.name == ref.name:
            continue
        row.delta = paired_bootstrap(row.correct, ref.correct, n_boot=n_boot, seed=seed)


def _validity_warnings(report: SuiteReport, artefact_delta: float) -> list[str]:
    """Turn a strong claim-only probe into a statement about the benchmark.

    Both branches matter. A significant, sizeable B1 gain says the split has a
    surface shortcut. A null says nothing at all unless the MDE is quoted next to
    it -- at the sample sizes public fact-verification sets provide, "no artefact
    detected" is usually "no power to detect one".
    """
    out: list[str] = []
    probe = report.row(TfidfLogisticRegression.name)
    if probe is None or probe.delta is None:
        return out
    d = probe.delta
    if d.significant and d.delta >= artefact_delta:
        out.append(
            f"BENCHMARK VALIDITY: {probe.name} sees claim text only -- no evidence -- and beats "
            f"{report.reference} by {d.delta:+.4f} (95% CI [{d.ci[0]:+.4f}, {d.ci[1]:+.4f}], "
            f"n={d.n}). That much of this split is predictable from surface style alone. A "
            f"system's gain must be read against this probe, not against chance; if it is "
            f"comparable, the benchmark has been measured rather than the model."
        )
    else:
        out.append(
            f"No claim-only shortcut detected (delta={d.delta:+.4f}, "
            f"95% CI [{d.ci[0]:+.4f}, {d.ci[1]:+.4f}]), but MDE={d.mde:.4f} at n={d.n}: an "
            f"artefact smaller than the MDE is invisible here and must not be reported absent."
        )
    return out
