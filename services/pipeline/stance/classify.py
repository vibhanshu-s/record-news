"""Per-passage stance, and the two places every stance model lies.

Stance is a **feature, never a verdict**. The label written onto an
``EvidenceItem`` is read only by ``independence.mass.stance_mass`` and from
there by ``aggregation.decide``, which weighs it against derivation structure,
source tier and prior presence before any epistemic status is emitted. Nothing
in this module may shortcut that path: a confident SUPPORTS is one term in a
posterior, not an answer, and no code here writes an ``EpistemicStatus``.

**Prior art.** The SUPPORTS / REFUTES / NEUTRAL shape comes from FEVER (Thorne
et al. 2018) and, before it, from sentence-pair entailment (SNLI, Bowman 2015;
MNLI, Williams 2018) and the stance-detection shared tasks (SemEval-2016 Task
6, FNC-1, RumourEval). What none of them supply is a per-passage abstention:
FEVER's NOT ENOUGH INFO is a property of the *evidence set*, decided after
retrieval, whereas a passage-level classifier needs a way to say "this passage
licenses no label at all" -- a different statement with a different downstream
consequence.

So there are four labels, and the distinction between two of them is
load-bearing:

*   ``NEUTRAL`` is an assertion: the passage is on topic and does not resolve
    the claim. That is the signature of a genuinely open question, and
    ``decide`` reads accumulated neutral mass as evidence for
    ``NOT_YET_RESOLVABLE``.
*   ``INSUFFICIENT`` is an abstention: *this classifier* has no purchase here.
    It contributes to no mass on any side.

Collapsing them lets classifier failure masquerade as an open question -- the
text-side version of the crashed-signal-reads-as-affirmative bug that
``SignalStatus`` exists to make inexpressible.

**The failure this module is mostly built around is circular restatement.** The
most common false-support pattern in retrieval-based verification is a passage
that repeats the claim and adds nothing: an aggregator scrape, a syndicated
blurb, a forum quote. Every entailment model scores that near 1.0 entailment,
correctly and uselessly, because P entails P. Admissibility already removes the
near-verbatim band (``DERIVED_FROM_CLAIM``, Jaccard >= 0.72); what is left is
the *reworded* band underneath it, where a passage cannot be proven downstream
of the claim yet still carries no independent content. Restatement is scored
INSUFFICIENT, and the guard runs *after* whichever backend produced the label,
model included, because the model is the component most confidently wrong here.

**Numerals and negation get hand-written treatment on purpose.** They are
exactly the tokens distributed representations are weakest on and exactly the
tokens verdicts turn on -- the same argument that makes ``FactSignature`` an
exact-match key rather than a nearest neighbour. "1 in 10,000" and "1 in 1,000"
sit at cosine ~0.98 with opposite correct answers. A passage stating a
different figure for the same quantity is refuting, not supporting, so the
numeral test is computed lexically on every path and is allowed to *veto* a
model's SUPPORTS.

**Confidence is shrunk toward uniform, not clipped.** Mixing each backend's
distribution with the uniform prior keeps it a distribution while bounding what
the backend may claim. The lexical backend's ceiling is ~0.81: token overlap
cannot justify more, and a 0.99 out of a bag of words is a lie the aggregator
has no way to detect. Fine-tuned transformers are badly overconfident off
their training distribution (Desai & Durrett 2020), which is the only
distribution this system ever sees, so the model path is shrunk too -- less,
but never to zero.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from services.pipeline.contracts.types import Claim, EvidenceItem, Signal, Stance
from services.pipeline.independence.mass import tokenize

log = logging.getLogger(__name__)

BACKEND_LEXICAL = "lexical-v1"
#: A three-way MNLI head, not a generative model. Never downloaded by the
#: default path; ``ModelStance`` degrades to ``LexicalStance`` when absent.
DEFAULT_MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


# --------------------------------------------------------------------------
# Tunables. Hypotheses, not constants: these belong in configs/thresholds.yaml
# and should be fitted on the annotated stance slice of the gold set. The
# cold-start defaults below are deliberately biased toward abstention, because
# a wrong stance is laundered into a verdict while a missing one is not.
# --------------------------------------------------------------------------

#: Support may only be earned by covering the claim, and only well above the
#: coverage floor -- partial topical overlap is what NEUTRAL is for.
W_SUPPORT_COVERAGE = 2.0
W_NUMERAL_AGREEMENT = 0.8
#: A covered claim whose polarity is flipped is the cleanest refutation signal
#: available lexically, so it is weighted level with total coverage.
W_POLARITY_FLIP = 2.0
W_REFUTATION_CUE = 1.8
W_NUMERAL_CONTRADICTION = 1.6
W_NEUTRAL = 1.6
W_OFF_TOPIC = 1.6
W_RESTATEMENT = 2.4
#: INSUFFICIENT is always a live option. Without a standing baseline the
#: argmax is forced to choose among three assertions even when every one of
#: them scores near zero.
SCORE_INSUFFICIENT_BASE = 0.35
#: Model probabilities are in [0, 1]; scaled so a decisive head clears the
#: INSUFFICIENT baseline rather than tying with it.
MODEL_SCORE_SCALE = 3.0

#: Two figures are the same figure within this relative tolerance. Absorbs
#: rounding ("60.8 percent" vs "61 percent"), not disagreement.
NUMERAL_TOLERANCE = 0.01
#: Two figures describe the same quantity only within an order of magnitude of
#: each other. Without this, "61 percent turnout" and "a 3 percent margin"
#: read as a contradiction.
NUMERAL_COMPARABLE_RATIO = 0.1
#: A year is a numeral whose mismatch is genuinely informative -- temporal
#: displacement is a core tipline failure mode -- but passages mention
#: background years constantly, so a year mismatch is worth less than a
#: unit-bearing one and cannot alone reach REFUTES.
YEAR_CONTRADICTION_DISCOUNT = 0.5

_MULTIPLIER: dict[str, float] = {
    "thousand": 1e3,
    "k": 1e3,
    "lakh": 1e5,
    "million": 1e6,
    "crore": 1e7,
    "billion": 1e9,
}
_UNIT_ALIAS: dict[str, str] = {
    "%": "%",
    "percent": "%",
    "per cent": "%",
    "kg": "kg",
    "km": "km",
}
_QUANTITY = re.compile(
    r"(?P<value>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit>%|per cent|percent|crore|lakh|million|billion|thousand|kg|km|k\b)?",
    re.IGNORECASE,
)

#: Function words carry no topical evidence and inflate overlap between any two
#: pieces of English prose.
_STOPWORDS = frozenset(
    ["a", "an", "the", "this", "that", "these", "those", "of", "in", "on", "at", "to", "for", "from", "by", "with", "about", "into", "over", "after", "before", "between", "under", "above", "and", "or", "but", "if", "then", "than", "so", "as", "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did", "done", "have", "has", "had", "having", "will", "would", "shall", "should", "can", "could", "may", "might", "must", "it", "its", "he", "she", "they", "them", "his", "her", "their", "our", "your", "my", "we", "you", "i", "us", "me", "who", "whom", "which", "what", "when", "where", "how", "there", "here", "also", "very", "just", "more", "most", "other", "some", "any", "all", "each", "both", "such", "only", "own", "same", "too", "new", "said", "says", "say", "per"]
)

#: Deliberately a superset of ``claims.extract._NEGATION``. That set classifies
#: a whole sentence; this one is matched positionally inside a window, so it can
#: afford tokens ("without", "denies") that would be too aggressive applied to
#: an entire sentence. Contraction fragments are listed because the shared
#: tokenizer splits "isn't" into "isn" + "t".
_NEGATION_CUES = frozenset(
    ["not", "no", "never", "none", "neither", "nor", "cannot", "without", "denies", "denied", "deny", "refutes", "refuted", "dont", "doesnt", "didnt", "isnt", "wasnt", "arent", "werent", "hasnt", "havent", "hadnt", "wont", "couldnt", "shouldnt", "wouldnt", "dont", "isn", "wasn", "aren", "weren", "hasn", "haven", "hadn", "won", "couldn", "shouldn", "wouldn", "didn", "doesn", "don", "ain", "nahi", "nahin", "mat", "na"]
)

#: Refutation vocabulary, weighted by how rarely each term appears in prose that
#: is *not* refuting something. "no evidence" and "debunked" are near-exclusive
#: to refutation; "denied" appears in ordinary reporting and is worth less.
#: Romanised Hindi is included because that is what this tipline's users type.
_REFUTATION_CUES: list[tuple[re.Pattern[str], float]] = [
    (re.compile(r"\bno evidence\b", re.IGNORECASE), 1.0),
    (re.compile(r"\bdebunk(?:ed|s)?\b", re.IGNORECASE), 1.0),
    (re.compile(r"\b(?:did not|never) (?:happen|occur|say|said|take place|exist)\b", re.IGNORECASE), 0.9),
    (re.compile(r"\b(?:false|untrue|fabricated|fake|hoax|bogus)\b", re.IGNORECASE), 0.8),
    (re.compile(r"\b(?:doctored|digitally altered|manipulated|morphed)\b", re.IGNORECASE), 0.8),
    (re.compile(r"\bmisattribut(?:ed|ion)\b", re.IGNORECASE), 0.8),
    (re.compile(r"\b(?:galat|jhoot|jhootha|afwah|bhramak)\b", re.IGNORECASE), 0.8),
    (re.compile(r"\bmislead(?:ing|s)?\b", re.IGNORECASE), 0.7),
    (re.compile(r"\b(?:baseless|unfounded|discredited)\b", re.IGNORECASE), 0.7),
    (re.compile(r"\bout of context\b", re.IGNORECASE), 0.7),
    (re.compile(r"\b(?:old|unrelated) (?:video|image|photo|clip|footage)\b", re.IGNORECASE), 0.7),
    (re.compile(r"\b(?:denied|denies|deny)\b", re.IGNORECASE), 0.6),
    (re.compile(r"\bthere is no\b", re.IGNORECASE), 0.5),
]


@dataclass(slots=True)
class StanceConfig:
    """Every field here is a defence against a named failure."""

    #: Below this, the passage is not about the claim and no label is licensed.
    #: The abstention is INSUFFICIENT rather than NEUTRAL: we are not asserting
    #: that the record is silent, only that this passage does not speak to it.
    min_topicality: float = 0.22
    #: Support requires near-total coverage of the claim's content. Anything
    #: less is topical company, and reading it as support is how retrieval
    #: systems talk themselves into endorsing fabrications.
    support_coverage_floor: float = 0.55
    #: Restatement band. Sits *below* the admissibility cut (0.72 Jaccard):
    #: those items are already excluded as derived. This catches the reworded
    #: repeat that survives admissibility and would otherwise read as support.
    restatement_coverage: float = 0.70
    restatement_max_novelty: float = 0.35
    #: Tokens either side of a claim-content mention within which a negation is
    #: taken to scope over it. Wider windows collect stray negations from
    #: neighbouring sentences and invert the label.
    negation_window: int = 6
    #: A lone "not" somewhere in a long passage is not a polarity flip. The
    #: flip requires this share of the claim's mentions to be negated.
    negation_fraction: float = 0.34
    temperature: float = 0.6
    #: Mixing weight toward the uniform prior. Bounds the lexical backend at
    #: ~0.81 confidence.
    shrinkage: float = 0.25
    #: Smaller for a trained head, but never zero: NLI models are sharply
    #: overconfident outside their training distribution, which is the only
    #: distribution a tipline ever presents.
    model_shrinkage: float = 0.10
    #: Assertion floors, mirroring the asymmetry in ``aggregation.decide``: a
    #: false SUPPORTS endorses a fabrication and is the more weaponisable
    #: error, so it costs more than a false REFUTES, which in turn costs more
    #: than declining to label. Below a floor the label degrades to
    #: INSUFFICIENT -- never to NEUTRAL, which would be an assertion we have
    #: not earned.
    min_confidence_supports: float = 0.50
    min_confidence_refutes: float = 0.45
    min_confidence_neutral: float = 0.35


# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Quantity:
    """A numeral normalised to (value, unit) so scales compare.

    "1.5 crore" and "15 million" are the same quantity written two ways, and a
    tipline serving the Indian market sees both in the same thread.
    """

    value: float
    unit: str


@dataclass(frozen=True, slots=True)
class StanceFeatures:
    """The evidence behind a label, exposed so the label can be argued with."""

    topicality: float
    #: Coverage above ``support_coverage_floor``, renormalised to [0, 1].
    coverage: float
    novelty: float
    polarity_flip: bool
    cue_strength: float
    numeral_agreement: float
    numeral_contradiction: float
    restatement: bool


@dataclass(frozen=True, slots=True)
class StanceScore:
    stance: Stance
    confidence: float
    posterior: dict[Stance, float]
    #: Machine-readable why-code. Explanation rendering and error analysis both
    #: need to know *which* signal carried a label, not just what it was.
    basis: str
    features: StanceFeatures


def _stem(token: str) -> str:
    """Crude suffix stripping, applied identically to both sides.

    A real stemmer is language-specific and this pipeline must survive
    Hindi/Hinglish code-mixing, where an English stemmer is wrong and no
    lightweight alternative exists. Crude-but-symmetric costs a little recall
    and cannot introduce a spurious *match* that a proper stemmer would not.
    """
    if len(token) > 4:
        for suffix in ("ies", "ing", "ed", "es", "s"):
            if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                return token[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return token


def content_tokens(text: str) -> list[str]:
    """Stemmed content words. Negation cues are excluded deliberately.

    Left in, "not" counts as shared content between a claim and its own
    refutation, which inflates topicality on exactly the pairs where the
    polarity signal is supposed to be doing the work.
    """
    return [
        _stem(t)
        for t in tokenize(text)
        if len(t) > 1 and t not in _STOPWORDS and t not in _NEGATION_CUES
    ]


def document_text(item: EvidenceItem) -> str:
    return f"{item.title} {item.passage}".strip()


def parse_quantities(text: str) -> list[Quantity]:
    """Numerals normalised to comparable (value, unit) pairs."""
    out: list[Quantity] = []
    for match in _QUANTITY.finditer(text):
        raw = match.group("value")
        try:
            value = float(raw.replace(",", ""))
        except ValueError:  # pragma: no cover - regex guarantees a numeric run
            continue
        unit = (match.group("unit") or "").lower().strip()
        multiplier = _MULTIPLIER.get(unit)
        if multiplier is not None:
            value *= multiplier
            unit = ""
        else:
            unit = _UNIT_ALIAS.get(unit, "")
        # A bare four-digit integer in the modern range is a year, not a count.
        # Kept as its own unit so it is never compared against a magnitude.
        if not unit and "." not in raw and 1000 <= value <= 2999 and len(raw) == 4:
            unit = "year"
        out.append(Quantity(value, unit))
    return out


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= NUMERAL_TOLERANCE * max(abs(a), abs(b), 1.0)


def _comparable(a: float, b: float) -> bool:
    """Same order of magnitude, so the two plausibly describe one quantity."""
    lo, hi = min(abs(a), abs(b)), max(abs(a), abs(b))
    if hi == 0.0:
        return True
    return lo / hi >= NUMERAL_COMPARABLE_RATIO


def compare_quantities(
    claim_quantities: list[Quantity], passage_quantities: list[Quantity]
) -> tuple[float, float]:
    """Return (agreement, contradiction), each in [0, 1].

    A contradiction requires the passage to discuss *the same quantity* -- same
    unit, comparable magnitude -- and give a different figure. A passage that
    simply never mentions the number produces neither signal, because silence
    about a figure is not disagreement with it.
    """
    if not claim_quantities or not passage_quantities:
        return 0.0, 0.0

    considered = 0
    agree = 0.0
    contradict = 0.0
    for claim_q in claim_quantities:
        same_unit = [p for p in passage_quantities if p.unit == claim_q.unit]
        if not same_unit:
            continue
        considered += 1
        if any((claim_q.value == p.value if claim_q.unit == "year" else _close(claim_q.value, p.value)) for p in same_unit):
            agree += 1.0
        elif any(_comparable(claim_q.value, p.value) for p in same_unit):
            weight = YEAR_CONTRADICTION_DISCOUNT if claim_q.unit == "year" else 1.0
            contradict += weight

    if considered == 0:
        return 0.0, 0.0
    return agree / considered, contradict / considered


def _negated_fraction(tokens: list[str], anchors: set[str], window: int) -> float:
    """Share of the claim's content mentions that sit inside a negation's scope.

    Graded rather than boolean because a single stray "not" in a long
    supporting passage would otherwise invert the label -- the highest-frequency
    false REFUTES in lexical stance detection.
    """
    stemmed = [_stem(t) for t in tokens]
    positions = [i for i, t in enumerate(stemmed) if t in anchors]
    if not positions:
        return 0.0
    negated = 0
    for i in positions:
        lo, hi = max(0, i - window), min(len(tokens), i + window + 1)
        if any(tokens[j] in _NEGATION_CUES for j in range(lo, hi)):
            negated += 1
    return negated / len(positions)


def refutation_cue_strength(passage: str, claim_text: str) -> float:
    """Saturating weight of refutation vocabulary the *passage* introduces.

    Cues already present in the claim are subtracted. Without that, the claim
    "This video is fake" turns every passage confirming it into a REFUTES,
    because the confirming passage necessarily repeats the word "fake". Claims
    about falsehood are common in a tipline -- users forward debunks too.
    """
    total = 0.0
    for pattern, weight in _REFUTATION_CUES:
        if pattern.search(passage) and not pattern.search(claim_text):
            total += weight
    return min(1.0, total)


def extract_features(
    claim: Claim, item: EvidenceItem, config: StanceConfig | None = None
) -> StanceFeatures:
    """All lexical signals for one (claim, passage) pair.

    Computed on every path, including the model path, because the model is
    consulted for entailment and vetoed on numerals and restatement.
    """
    cfg = config or StanceConfig()
    document = document_text(item)

    claim_tokens = set(content_tokens(claim.text))
    passage_token_list = tokenize(document)
    passage_tokens = set(content_tokens(document))

    overlap = len(claim_tokens & passage_tokens) / len(claim_tokens) if claim_tokens else 0.0

    # Entities are weighted separately from bare tokens: they are what makes a
    # passage about *this* event rather than about the topic in general.
    entities = [e for e in claim.entities if len(e) > 2]
    if entities:
        haystack = document.lower()
        entity_coverage = sum(1 for e in entities if e.lower() in haystack) / len(entities)
        topicality = 0.6 * overlap + 0.4 * entity_coverage
    else:
        topicality = overlap

    coverage = max(0.0, topicality - cfg.support_coverage_floor) / max(
        1e-6, 1.0 - cfg.support_coverage_floor
    )
    novelty = (
        len(passage_tokens - claim_tokens) / len(passage_tokens) if passage_tokens else 0.0
    )

    on_topic = min(1.0, topicality / cfg.min_topicality) if cfg.min_topicality > 0 else 1.0

    negated = (
        _negated_fraction(passage_token_list, claim_tokens, cfg.negation_window)
        >= cfg.negation_fraction
    )
    polarity_flip = bool(negated != claim.negated) and topicality >= cfg.min_topicality

    cue_strength = refutation_cue_strength(document, claim.text) * on_topic

    claim_quantities = parse_quantities(claim.text)
    seen = {(q.value, q.unit) for q in claim_quantities}
    for extra in claim.numerals:
        for q in parse_quantities(extra):
            if (q.value, q.unit) not in seen:
                seen.add((q.value, q.unit))
                claim_quantities.append(q)
    agreement, contradiction = compare_quantities(claim_quantities, parse_quantities(document))

    # Restatement is only restatement when there is nothing else going on. A
    # passage that repeats the claim in order to knock it down carries cues or
    # a flipped polarity, and must stay refuting.
    restatement = (
        topicality >= cfg.restatement_coverage
        and novelty <= cfg.restatement_max_novelty
        and cue_strength == 0.0
        and not polarity_flip
        and contradiction == 0.0
    )

    return StanceFeatures(
        topicality=topicality,
        coverage=coverage,
        novelty=novelty,
        polarity_flip=polarity_flip,
        cue_strength=cue_strength,
        numeral_agreement=agreement * on_topic,
        numeral_contradiction=contradiction * on_topic,
        restatement=restatement,
    )


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def _posterior(scores: dict[Stance, float], temperature: float, shrinkage: float) -> dict[Stance, float]:
    """Softmax, then shrink toward uniform.

    Shrinkage is applied to the distribution rather than clipped off the top so
    the result stays a distribution and stays interpretable: the reported number
    is still P(label), just under a prior that says a cheap classifier is not
    allowed to be certain.
    """
    t = max(temperature, 1e-3)
    mx = max(scores.values())
    exponentials = {k: math.exp((v - mx) / t) for k, v in scores.items()}
    z = sum(exponentials.values()) or 1.0
    n = len(scores)
    s = min(max(shrinkage, 0.0), 1.0)
    return {k: (v / z) * (1.0 - s) + s / n for k, v in exponentials.items()}


def _basis(features: StanceFeatures, stance: Stance, cfg: StanceConfig, fallback: str) -> str:
    if features.restatement:
        return "circular_restatement"
    if stance is Stance.REFUTES:
        contributions = {
            "numeral_contradiction": W_NUMERAL_CONTRADICTION * features.numeral_contradiction,
            "polarity_flip": W_POLARITY_FLIP * (features.topicality if features.polarity_flip else 0.0),
            "refutation_cue": W_REFUTATION_CUE * features.cue_strength,
        }
        top = max(contributions, key=lambda k: contributions[k])
        return top if contributions[top] > 0 else fallback
    if stance is Stance.SUPPORTS:
        if features.coverage <= 0.0 and features.numeral_agreement > 0:
            return "numeral_agreement"
        return "content_overlap"
    if stance is Stance.NEUTRAL:
        return "topical_no_polarity"
    if features.topicality < cfg.min_topicality:
        return "off_topic"
    return fallback


def _decide(
    posterior: dict[Stance, float], features: StanceFeatures, cfg: StanceConfig
) -> tuple[Stance, float, str]:
    """Argmax, then apply the assertion floors.

    The floors are policy, not probability: the distribution already says how
    close the call was, and this decides whether we are willing to say it out
    loud. A label that fails its floor becomes INSUFFICIENT, and the confidence
    reported is the confidence in *that* label -- reporting the rejected
    label's probability would be a number describing something we did not say.
    """
    floors = {
        Stance.SUPPORTS: cfg.min_confidence_supports,
        Stance.REFUTES: cfg.min_confidence_refutes,
        Stance.NEUTRAL: cfg.min_confidence_neutral,
    }
    stance = max(posterior, key=lambda k: posterior[k])
    confidence = posterior[stance]
    basis = _basis(features, stance, cfg, fallback="posterior")

    floor = floors.get(stance)
    if floor is not None and confidence < floor:
        return Stance.INSUFFICIENT, posterior[Stance.INSUFFICIENT], "low_margin"
    return stance, confidence, basis


def score_lexical(features: StanceFeatures, config: StanceConfig | None = None) -> StanceScore:
    """Features -> a four-way distribution.

    NEUTRAL peaks in the middle band and decays as coverage rises, because
    "on topic but unresolved" and "says exactly what the claim says" are
    mutually exclusive descriptions of the same passage.
    """
    cfg = config or StanceConfig()

    support = W_SUPPORT_COVERAGE * features.coverage + W_NUMERAL_AGREEMENT * features.numeral_agreement
    # Refutation vocabulary and a contradicted figure *discount* coverage rather
    # than merely competing with it. A fact-check article quotes the claim in
    # full before knocking it down: that is total coverage and zero support, and
    # letting the two terms fight it out lands both below their floors and
    # returns INSUFFICIENT on the most clearly refuting passages in the corpus.
    support *= max(0.0, 1.0 - features.cue_strength)
    support *= max(0.0, 1.0 - features.numeral_contradiction)
    if features.polarity_flip or features.restatement:
        support = 0.0

    refute = (
        W_POLARITY_FLIP * (features.topicality if features.polarity_flip else 0.0)
        + W_REFUTATION_CUE * features.cue_strength
        + W_NUMERAL_CONTRADICTION * features.numeral_contradiction
    )

    neutral = W_NEUTRAL * features.topicality * (1.0 - features.coverage)

    shortfall = max(0.0, cfg.min_topicality - features.topicality) / max(1e-6, cfg.min_topicality)
    insufficient = SCORE_INSUFFICIENT_BASE + W_OFF_TOPIC * shortfall
    if features.restatement:
        insufficient += W_RESTATEMENT

    posterior = _posterior(
        {
            Stance.SUPPORTS: support,
            Stance.REFUTES: refute,
            Stance.NEUTRAL: neutral,
            Stance.INSUFFICIENT: insufficient,
        },
        cfg.temperature,
        cfg.shrinkage,
    )
    stance, confidence, basis = _decide(posterior, features, cfg)
    return StanceScore(stance, confidence, posterior, basis, features)


def apply_score(item: EvidenceItem, score: StanceScore) -> None:
    """Write a label onto an item. The only mutation this module performs."""
    item.stance = score.stance
    item.stance_confidence = round(score.confidence, 4)


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------


class StanceBackend(Protocol):
    """Structurally satisfies ``orchestrator.StanceClassifier``, plus ``available``.

    ``available`` returns a ``Signal`` rather than a bool so the caller can tell
    "no model configured" from "model configured and broken" and record the
    latter as a degradation. A backend that cannot load must never be silently
    equivalent to one that loaded and found nothing.
    """

    def available(self) -> Signal[str]: ...

    def classify(self, claim: Claim, items: list[EvidenceItem]) -> list[EvidenceItem]: ...


class LexicalStance:
    """The default backend: pure Python, no downloads, no network, no numpy.

    It is not a placeholder. On the shapes that matter to a tipline -- a
    numeral swapped, a negation flipped, a debunk phrased as a debunk -- it is
    close to what a fine-tuned head gives you, and it is the only backend whose
    errors are inspectable. Where it genuinely loses is paraphrase without
    lexical overlap ("fertility rates were unchanged" against "the vaccine
    causes infertility"), which it scores NEUTRAL. That is the honest answer
    for a bag of words and it is the case ``ModelStance`` exists to improve.
    """

    def __init__(self, config: StanceConfig | None = None) -> None:
        self.config = config or StanceConfig()

    def available(self) -> Signal[str]:
        """Always present. Nothing to load, so nothing to fail."""
        return Signal.present(BACKEND_LEXICAL)

    def score(self, claim: Claim, item: EvidenceItem) -> StanceScore:
        return score_lexical(extract_features(claim, item, self.config), self.config)

    def classify(self, claim: Claim, items: list[EvidenceItem]) -> list[EvidenceItem]:
        """Label in place and return the same list, mirroring ``admissibility.assess``."""
        for item in items:
            apply_score(item, self.score(claim, item))
        return items


class EntailmentModel(Protocol):
    """(premise, hypothesis) -> (entailment, contradiction, neutral).

    Deliberately not a transformers type. Anything that maps a sentence pair to
    three probabilities satisfies this, which keeps the tests offline and keeps
    the optional dependency out of the type signatures.
    """

    def __call__(self, premise: str, hypothesis: str) -> tuple[float, float, float]: ...


ModelLoader = Callable[[str], EntailmentModel]


def label_order(id2label: dict[int, str]) -> tuple[int, int, int]:
    """Read (entailment, contradiction, neutral) indices out of a model config.

    Hard-coding ``roberta-large-mnli``'s order and pointing a different
    checkpoint at it silently swaps SUPPORTS and REFUTES. That failure produces
    confidently inverted labels rather than an exception, and inverted stance on
    a refuting corpus is the single most dangerous output this system can
    generate. So the order is read, and a config that does not name all three
    classes raises here -- at load time, inside the try/except that turns it
    into ``Signal.unavailable`` -- rather than being guessed at.
    """
    lookup = {str(v).lower().strip(): k for k, v in id2label.items()}
    return (lookup["entailment"], lookup["contradiction"], lookup["neutral"])


def _transformers_loader(model_id: str) -> EntailmentModel:
    """Lazy import of the optional NLI stack. Never touched by the default path.

    The import lives inside the function because ``transformers`` pulls in
    torch, which is not a dependency of this project and must not be imported
    at module scope: doing so would make importing the pipeline fail on a
    machine that has never installed it, turning an optional enhancement into a
    hard requirement.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()
    order = label_order(dict(model.config.id2label))

    def predict(premise: str, hypothesis: str) -> tuple[float, float, float]:
        encoded = tokenizer(
            premise, hypothesis, truncation=True, max_length=512, return_tensors="pt"
        )
        with torch.no_grad():
            probabilities = model(**encoded).logits.softmax(dim=-1)[0].tolist()
        return (probabilities[order[0]], probabilities[order[1]], probabilities[order[2]])

    return predict


class ModelStance:
    """NLI head in front, lexical backend underneath, guards over both.

    Three behaviours are non-negotiable and are what most of this class is:

    1.  **A missing dependency is not a missing answer.** If the optional stack
        is absent the whole batch is classified lexically. Degrading to no
        stance at all would leave every item at the ``INSUFFICIENT`` default,
        which the aggregator reads as an empty record rather than as our own
        failure.
    2.  **A raised exception never escapes.** A model that throws mid-batch
        falls the *entire* batch back to lexical rather than continuing
        item-by-item: a half-model, half-lexical batch mixes two confidence
        scales inside one posterior, and the aggregator has no way to know.
    3.  **The guards outrank the model.** Circular restatement and numeral
        contradiction are computed lexically and applied after the head,
        because those are precisely the two inputs on which a fine-tuned MNLI
        model is confidently wrong.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        loader: ModelLoader | None = None,
        fallback: StanceBackend | None = None,
        config: StanceConfig | None = None,
    ) -> None:
        self.model_id = model_id
        self.config = config or StanceConfig()
        self._loader: ModelLoader = loader or _transformers_loader
        self._fallback: StanceBackend = fallback or LexicalStance(self.config)
        self._model: EntailmentModel | None = None
        self._status: Signal[str] | None = None

    def available(self) -> Signal[str]:
        """Load once, memoise the outcome, and never raise while doing it."""
        if self._status is None:
            self._status = self._load()
        return self._status

    def _load(self) -> Signal[str]:
        try:
            self._model = self._loader(self.model_id)
        except ImportError as exc:
            return Signal.unavailable(f"optional_dependency_missing:{exc.name or 'unknown'}")
        except Exception as exc:
            return Signal.unavailable(f"model_load_failed:{type(exc).__name__}")
        return Signal.present(self.model_id)

    def score(self, claim: Claim, item: EvidenceItem) -> StanceScore:
        self.available()
        model = self._model
        if model is None:
            return self._fallback_score(claim, item)

        features = extract_features(claim, item, self.config)
        premise = document_text(item)
        entailment, contradiction, neutral = model(premise, claim.text)

        support = MODEL_SCORE_SCALE * entailment
        if features.restatement:
            support = 0.0

        shortfall = max(0.0, self.config.min_topicality - features.topicality) / max(
            1e-6, self.config.min_topicality
        )
        insufficient = SCORE_INSUFFICIENT_BASE + W_OFF_TOPIC * shortfall
        if features.restatement:
            insufficient += W_RESTATEMENT

        posterior = _posterior(
            {
                Stance.SUPPORTS: support,
                Stance.REFUTES: MODEL_SCORE_SCALE * contradiction,
                Stance.NEUTRAL: MODEL_SCORE_SCALE * neutral,
                Stance.INSUFFICIENT: insufficient,
            },
            self.config.temperature,
            self.config.model_shrinkage,
        )
        stance, confidence, basis = _decide(posterior, features, self.config)
        if not features.restatement and basis != "low_margin":
            basis = f"model:{basis}"

        # The veto. A different figure for the same quantity withdraws support;
        # it does not manufacture a counter-assertion, because REFUTED on true
        # content is a censorship event and one numeral is not enough to
        # overrule a head that read the sentence.
        if stance is Stance.SUPPORTS and features.numeral_contradiction > 0.0:
            return StanceScore(
                Stance.INSUFFICIENT,
                posterior[Stance.INSUFFICIENT],
                posterior,
                "numeral_contradiction_veto",
                features,
            )
        return StanceScore(stance, confidence, posterior, basis, features)

    def _fallback_score(self, claim: Claim, item: EvidenceItem) -> StanceScore:
        scorer = getattr(self._fallback, "score", None)
        if callable(scorer):
            return scorer(claim, item)
        return score_lexical(extract_features(claim, item, self.config), self.config)

    def classify(self, claim: Claim, items: list[EvidenceItem]) -> list[EvidenceItem]:
        if not self.available().is_usable or self._model is None:
            return self._fallback.classify(claim, items)

        scores: list[StanceScore] = []
        for item in items:
            try:
                scores.append(self.score(claim, item))
            except Exception as exc:
                log.warning("stance model failed on %s: %s", item.id, exc)
                self._status = Signal.unavailable(f"model_call_failed:{type(exc).__name__}")
                self._model = None
                return self._fallback.classify(claim, items)

        for item, score in zip(items, scores, strict=True):
            apply_score(item, score)
        return items
