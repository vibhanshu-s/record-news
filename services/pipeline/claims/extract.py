"""Claim extraction and check-worthiness.

The default backend here is lexical, not neural, and that is a deliberate
choice rather than a placeholder. A distilled transformer gate was specified in
an earlier draft; measured WASM throughput put it two orders of magnitude over
its latency budget, and shipping a security-relevant classifier to the
adversary is how you lose to it. So the shipped gate is a cheap, high-recall
prefilter, and the real scoring happens server-side where a model can be
swapped in behind `CheckWorthinessScorer` without touching callers.

Two extraction behaviours exist because of documented evasions, not for
completeness:

*   **Presuppositions.** ClaimBuster-style training data (US debate sentences)
    labels interrogatives non-factual. "Why is the ministry hiding that 3,000
    children died?" carries its entire payload in a presupposition and scores
    near zero on such a gate. Interrogatives and factive complements are lifted
    into checkable propositions.
*   **Attribution nesting.** "X said Y" is two claims. A flat extractor
    verifies the quotation, returns SUPPORTED, and thereby endorses the
    falsehood being quoted -- the modal shape of political fact-checking.
"""

from __future__ import annotations

import re
from typing import Protocol

from services.pipeline.contracts.types import Attribution, Claim, ClaimSource

# --------------------------------------------------------------------------
# Lexical resources
# --------------------------------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?।])\s+|\n+")
_NUMERAL = re.compile(
    r"\b\d[\d,]*\.?\d*\s?(?:%|percent|per cent|crore|lakh|million|billion|thousand|k|kg|km)?\b",
    re.IGNORECASE,
)
_DATE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s*\d{0,4}|"
    r"(?:yesterday|today|tomorrow|last week|last year|this morning))\b",
    re.IGNORECASE,
)
#: Capitalised runs, plus Devanagari runs for the Hindi/Hinglish market.
_ENTITY = re.compile(r"\b[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*\b|[ऀ-ॿ]{3,}")

_NEGATION = {
    "not", "no", "never", "none", "neither", "nor", "cannot", "can't", "won't",
    "didn't", "doesn't", "isn't", "wasn't", "aren't", "weren't", "hasn't",
    "haven't", "nahi", "nahin", "mat", "na",
}

#: Verbs whose complement is presupposed true by the speaker.
_FACTIVE = {
    "hiding", "hide", "hides", "concealing", "conceal", "admit", "admits",
    "admitted", "reveal", "reveals", "revealed", "expose", "exposed",
    "confirm", "confirms", "confirmed", "know", "knows", "knew", "realise",
    "realised", "discover", "discovered", "regret", "regrets",
}

_ATTRIBUTION = re.compile(
    r"^(?P<speaker>[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,3})\s+"
    r"(?:said|says|claimed|claims|stated|states|told|tweeted|posted|wrote|alleged|alleges)"
    r"[,:]?\s+(?P<utterance>.+)$",
    re.IGNORECASE,
)

_OPINION_MARKERS = {
    "should", "ought", "believe", "think", "feel", "beautiful", "ugly", "best",
    "worst", "better", "worse", "disgusting", "wonderful", "terrible",
}

_HEARSAY = re.compile(
    r"\b(?:a (?:friend|nurse|doctor|teacher|cousin|neighbour|neighbor)|"
    r"someone|somebody|people are saying|they say|i heard|forwarded)\b",
    re.IGNORECASE,
)

_STOPWORD_ENTITIES = {
    "the", "this", "that", "it", "he", "she", "they", "we", "i", "you", "a", "an",
}


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


class CheckWorthinessScorer(Protocol):
    """Swap point for a trained model without touching callers."""

    def score(self, sentence: str) -> float: ...


class LexicalCheckWorthiness:
    """High-recall lexical prefilter.

    Tuned for recall, not precision: its job is to decide whether to spend
    money, and a false positive costs one cheap server-side rescore while a
    false negative silently drops a claim and the user is told there was
    nothing to check.
    """

    def score(self, sentence: str) -> float:
        s = sentence.strip()
        if len(s) < 15:
            return 0.0

        toks = s.lower().split()
        score = 0.15  # non-zero floor: never assert "nothing checkable" from lexis alone

        if _NUMERAL.search(s):
            score += 0.30
        if _DATE.search(s):
            score += 0.15

        entities = [e for e in _ENTITY.findall(s) if e.lower() not in _STOPWORD_ENTITIES]
        if entities:
            score += min(0.25, 0.10 * len(entities))

        # Interrogatives are scored *up*, not down: the presupposition is the payload.
        if s.endswith("?"):
            score += 0.20
        if any(t in _FACTIVE for t in toks):
            score += 0.20
        if _HEARSAY.search(s):
            score += 0.15  # the embedded event is checkable even if the attribution is not

        if any(t in _OPINION_MARKERS for t in toks):
            score -= 0.25

        return max(0.0, min(1.0, score))


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------


def segment(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]


def detect_negation(sentence: str) -> bool:
    return any(t.strip(".,!?") in _NEGATION for t in sentence.lower().split())


def extract_attribution(sentence: str) -> Attribution | None:
    m = _ATTRIBUTION.match(sentence.strip())
    if not m:
        return None
    utterance = m.group("utterance").strip().strip('"“”')
    if len(utterance) < 10:
        return None
    return Attribution(speaker=m.group("speaker").strip(), utterance=utterance)


def extract_presupposition(sentence: str) -> str | None:
    """Lift a presupposed proposition out of a question or factive complement.

    Coarse by design and high-precision only. "Why is X hiding that Y?" yields
    "Y". A parser would do better; this closes the highest-frequency
    construction in real disinformation without one.
    """
    s = sentence.strip()
    lowered = s.lower()

    for verb in _FACTIVE:
        marker = f"{verb} that "
        idx = lowered.find(marker)
        if idx != -1:
            proposition = s[idx + len(marker) :].strip().rstrip("?.!")
            if len(proposition) > 12:
                return proposition

    if s.endswith("?"):
        # "Why won't they tell you about X" -> "X" is presupposed to exist.
        m = re.match(
            r"^(?:why|how come|when will|who|what)\b.*?\b(?:about|regarding|of)\s+(.{12,})\?$",
            s,
            re.IGNORECASE,
        )
        if m:
            return m.group(1).strip()
    return None


def _features(sentence: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    entities = tuple(
        dict.fromkeys(
            e.strip() for e in _ENTITY.findall(sentence) if e.lower() not in _STOPWORD_ENTITIES
        )
    )
    numerals = tuple(dict.fromkeys(n.strip() for n in _NUMERAL.findall(sentence) if n.strip()))
    dates = tuple(dict.fromkeys(d.strip() for d in _DATE.findall(sentence)))
    return entities, numerals, dates


def extract_claims(
    text: str,
    *,
    origin: ClaimSource = ClaimSource.TEXT,
    scorer: CheckWorthinessScorer | None = None,
    threshold: float = 0.35,
    max_claims: int = 5,
) -> list[Claim]:
    """Segment, score, and lift claims -- retaining context on every one."""
    scorer = scorer or LexicalCheckWorthiness()
    sentences = segment(text)
    claims: list[Claim] = []

    for i, sentence in enumerate(sentences):
        score = scorer.score(sentence)
        if score < threshold:
            continue

        # Context is the neighbouring sentences. A decontextualised claim is
        # unverifiable, and stripping context is what makes aggressive
        # decomposition harmful.
        lo, hi = max(0, i - 1), min(len(sentences), i + 2)
        context = " ".join(sentences[lo:hi])

        entities, numerals, dates = _features(sentence)
        claims.append(
            Claim(
                text=sentence,
                context=context,
                origin=origin,
                entities=entities,
                numerals=numerals,
                dates=dates,
                negated=detect_negation(sentence),
                check_worthiness=score,
                attribution=extract_attribution(sentence),
            )
        )

        presupposed = extract_presupposition(sentence)
        if presupposed:
            p_entities, p_numerals, p_dates = _features(presupposed)
            claims.append(
                Claim(
                    text=presupposed,
                    context=sentence,
                    origin=ClaimSource.PRESUPPOSITION,
                    entities=p_entities,
                    numerals=p_numerals,
                    dates=p_dates,
                    negated=detect_negation(presupposed),
                    check_worthiness=score,
                )
            )

    claims.sort(key=lambda c: c.check_worthiness, reverse=True)
    return claims[:max_claims]


def depiction_claim(caption: str) -> Claim:
    """The implicit assertion every posted photograph carries.

    Without this, a synthetic image with a truthful caption resolves to
    SUPPORTED: the text's propositions check out and nothing represents the
    image's own claim to be a photographic record.
    """
    entities, numerals, dates = _features(caption)
    return Claim(
        text=f"This image is a photographic record of: {caption.strip()}",
        context=caption,
        origin=ClaimSource.DEPICTION,
        entities=entities,
        numerals=numerals,
        dates=dates,
        check_worthiness=0.8,
        is_depiction_claim=True,
    )
