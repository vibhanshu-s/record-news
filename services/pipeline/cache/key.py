"""Cache keys for the shared analysis cache.

The cache is the one component every other stage consults *before* it runs, and
in a tipline it is written from anonymous input. A security review named it the
trust boundary the design never drew and the highest-value target in the system:
poison one entry and you rewrite the verdict every later user sees, for the
price of a single request.

**The mandatory conjunct.** Lookups are keyed on ``FactSignature`` -- normalised
entity set, every numeral, temporal anchor, negation polarity -- and that
component must match *exactly*. Embedding proximity is admitted only as an
additional conjunct layered on top, never as an alternative to it. Dense
encoders are weakest on precisely the tokens that flip a verdict: "1 in 10,000"
and "1 in 1,000" sit at cosine ~0.98 with opposite correct answers, and an
attacker holding an open-weights encoder has white-box gradient access for
constructing collisions on purpose (Zhong et al., *Poisoning Retrieval Corpora
by Injecting Adversarial Passages*, EMNLP 2023; Song et al., *Adversarial
Semantic Collisions*, EMNLP 2020). Under a conjunctive key a semantic near-miss
can only *lose* a hit -- it costs money, never correctness. That asymmetry is
the entire design, and it is why the default embedder below can afford to be
crude.

**Normalisation here is adversarial input handling, not tidying.** Zero-width
joiners, soft hyphens and fullwidth digits are free cache-miss generators (a
cost-amplification lever) and, worse, free *invalidation evasion*: a correction
that purges "1 in 10,000" should not be dodged by re-submitting the same claim
with a U+200B inside it. NFKC plus format-character removal closes the cheap
half of that. Confusable folding (Cyrillic U+0430 to Latin "a") is deliberately not
done, because it merges genuinely distinct entity names and any merge *widens*
the mandatory conjunct -- the one direction that trades correctness for hit
rate.

**pipeline_version in the key.** A threshold change silently invalidates nothing
otherwise, and the cache goes on serving conclusions the current system would no
longer reach. ``Settings.pipeline_version`` already hashes the model registry
and every threshold that can move a verdict; carrying it in the key costs a
namespace today and saves a data migration later.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass
from itertools import pairwise
from typing import Protocol

from services.pipeline.contracts.types import Claim, FactSignature, Signal

#: Dense unit-ish vector. Deliberately a plain tuple: the store treats it as
#: opaque, so a real encoder drops in without touching anything downstream.
Vector = tuple[float, ...]

#: Feature-hashing dimension for the default embedder. The vector's only job is
#: to discriminate *predicates within a signature bucket* -- entities, numerals
#: and dates are already pinned by the exact-match conjunct -- so 256 is ample.
EMBED_DIM = 256

_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_POSSESSIVE_RE = re.compile(r"(?:'|\u2019)s\b")
#: Digit-group separators. Only the comma survives to this point: NFKC has
#: already folded NBSP and narrow-NBSP to an ordinary space, and merging digits
#: across an ordinary space is unsafe -- "in 2019 100 people" would become
#: "2019100".
_NUM_GROUP_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_EDGE_PUNCT = " \t\n\r\"'\u201c\u201d\u2018\u2019()[]{}.,;:!?"


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Fold the variation that carries no meaning, and nothing more.

    Order matters: NFKC first (so fullwidth and ligature forms become their
    ASCII equivalents), then strip Unicode ``C*`` categories -- control, format,
    surrogate, private-use. Those are invisible in every renderer, so they are
    pure key entropy for an attacker and pure cache misses for everyone else.
    """
    folded = unicodedata.normalize("NFKC", text)
    stripped = "".join(ch for ch in folded if unicodedata.category(ch)[0] != "C")
    return _WS_RE.sub(" ", stripped).strip().casefold()


def normalize_entity(entity: str) -> str:
    """Normalise an entity mention for the exact-match conjunct.

    Kept minimal on purpose. Every rule that *merges* two surface forms widens
    the conjunct, and a widened conjunct is exactly the cache-straddle attack:
    publish a claim that normalises onto a true one and inherit its verdict for
    free. Possessives and edge punctuation are safe (no pair of distinct
    entities differs only by a trailing apostrophe-s); article stripping is not
    ("The Hindu" is not "Hindu"), so it is not done.
    """
    text = _POSSESSIVE_RE.sub("", normalize_text(entity))
    return text.strip(_EDGE_PUNCT)


def normalize_numeral(numeral: str) -> str:
    """Normalise a numeral, preserving units and magnitude.

    Group separators are removed so "10,000" and "10000" collide -- they are the
    same number rendered two ways. Nothing else is touched: "40%" must not
    become "40", and "1,000" must not come anywhere near "10,000". Collapsing
    the *rendering* of a number is safe; collapsing its *value* is the failure
    this whole module exists to prevent.
    """
    text = _NUM_GROUP_RE.sub("", normalize_text(numeral))
    return text.strip(_EDGE_PUNCT)


def normalized_signature(claim: Claim) -> FactSignature:
    """Build the exact-match conjunct from a claim.

    Entities are de-duplicated (a repeated mention is the same entity) while
    numerals are not (a repeated value is a second assertion: "fell 40% then
    rose 40%" is not "fell 40%"). The asymmetry keeps the numeral conjunct
    strictly narrower, which is the safe direction.
    """
    entities = {normalize_entity(e) for e in claim.entities}
    numerals = [normalize_numeral(n) for n in claim.numerals]
    anchor = normalize_text(claim.dates[0]) if claim.dates else ""
    return FactSignature(
        entities=tuple(sorted(e for e in entities if e)),
        numerals=tuple(sorted(n for n in numerals if n)),
        temporal_anchor=anchor or None,
        negated=claim.negated,
    )


def content_hash(text: str) -> str:
    """Exact-match hash over normalised claim text.

    Distinct from ``services.ingest.safety.content_hash``, which digests raw
    media bytes for the pHash/dedup path. This one keys *claims*; conflating the
    two would let one submission's media provenance answer another's.
    """
    return hashlib.blake2b(normalize_text(text).encode("utf-8"), digest_size=16).hexdigest()


# --------------------------------------------------------------------------
# The key
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CacheKey:
    """Three nested scopes, from strictest to loosest.

    ``exact`` is the full key. ``bucket`` is the widest scope any read is ever
    allowed to reach: everything sharing a bucket shares an identical fact
    signature under an identical pipeline version. ``signature`` alone is
    version-free and is used only by *invalidation*, which must cross versions
    -- an appeal is against a claim, not against a build.
    """

    pipeline_version: str
    signature: str
    content: str

    @property
    def bucket(self) -> str:
        return f"{self.pipeline_version}/{self.signature}"

    @property
    def exact(self) -> str:
        return f"{self.pipeline_version}/{self.signature}/{self.content}"


def build_key(claim: Claim, pipeline_version: str) -> CacheKey:
    """Compose the compound key. Never raises; an empty version namespaces to
    ``"0"``, matching ``Analysis.pipeline_version``'s default rather than
    silently sharing a namespace with every other unversioned build."""
    return CacheKey(
        pipeline_version=pipeline_version.strip() or "0",
        signature=normalized_signature(claim).key(),
        content=content_hash(claim.text),
    )


# --------------------------------------------------------------------------
# Embedding, in its strictly narrowing role
# --------------------------------------------------------------------------


class Embedder(Protocol):
    """Encoders return a three-valued ``Signal``, never an exception.

    A failed encode must degrade the lookup, not abort it, and must never be
    read as "distance zero" -- which would turn a model OOM into a wildcard
    cache hit. Returning ``Signal.unavailable`` is the only way to say "no
    opinion" that the store can act on safely.
    """

    name: str

    def encode(self, text: str) -> Signal[Vector]: ...


def cosine(a: Vector, b: Vector) -> float:
    """Full cosine, not a dot product: a third-party encoder is under no
    obligation to return unit vectors, and silently assuming it does turns a
    magnitude difference into a similarity difference."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _feature(token: str) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=5).digest()
    index = int.from_bytes(digest[:4], "big")
    sign = 1.0 if digest[4] & 1 else -1.0
    return index, sign


class HashingEmbedder:
    """Signed feature hashing over unigrams and bigrams (Weinberger et al. 2009).

    This is the default, and it is not a placeholder for a "real" encoder --
    it is the right tool for the only job the vector has here. Semantic
    similarity may only narrow a lookup, so the encoder's failure mode is a
    missed hit (money) rather than a wrong hit (correctness), and a lexical
    sketch is *better* at the actual discrimination task: within a bucket the
    entities, numerals and dates are already identical, so what remains to
    separate is the predicate, which is where surface tokens carry the signal
    and where a dense paraphrase model deliberately throws it away.

    Bigrams are included because shared entity tokens inflate unigram overlap
    inside a bucket; word order is what is left to distinguish "X funded Y" from
    "Y funded X". Pure Python, no downloads, no network, deterministic across
    processes (blake2b, not ``hash()``).
    """

    name = "hashing"

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = max(8, dim)

    def encode(self, text: str) -> Signal[Vector]:
        tokens = _TOKEN_RE.findall(normalize_text(text))
        if not tokens:
            return Signal.unavailable("empty_text")
        vec = [0.0] * self.dim
        grams = tokens + [f"{a}_{b}" for a, b in pairwise(tokens)]
        for gram in grams:
            index, sign = _feature(gram)
            vec[index % self.dim] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return Signal.unavailable("degenerate_vector")
        return Signal.present(tuple(v / norm for v in vec))


class NullEmbedder:
    """Disables the semantic conjunct. Lookups fall back to signature scope.

    Provided as a type rather than a ``None`` so that "no semantic narrowing"
    is an explicit, injectable decision that shows up in the stats, instead of
    an absence somewhere in the constructor.
    """

    name = "null"

    def encode(self, text: str) -> Signal[Vector]:
        return Signal.unavailable("embedder_disabled")


class SentenceTransformerEmbedder:
    """Optional dense backend. Import is lazy and failure is a ``Signal``.

    Constructing this class touches nothing; the import and the model load
    happen on first ``encode`` and are wrapped, so a machine without
    ``sentence-transformers`` (the default, including CI) degrades to
    signature-scope lookups rather than failing a request. Instantiating it at
    all is an explicit opt-in to a process that may download weights -- the
    default path never does.

    Note what a stronger encoder does and does not buy: it can only make the
    narrowing conjunct sharper. It can never widen a lookup past the fact
    signature, which is the property that makes it safe to swap encoders
    without re-reasoning about cache poisoning.
    """

    name = "sentence_transformer"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model
        self._model: object | None = None
        self._failed: str | None = None

    def _load(self) -> object | None:
        if self._model is not None or self._failed is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            self._failed = f"import_failed:{type(exc).__name__}"
            return None
        try:
            self._model = SentenceTransformer(self.model_name)
        except Exception as exc:
            self._failed = f"load_failed:{type(exc).__name__}"
            return None
        return self._model

    def encode(self, text: str) -> Signal[Vector]:
        model = self._load()
        if model is None:
            return Signal.unavailable(self._failed or "unavailable")
        try:
            raw = model.encode(text)  # type: ignore[attr-defined]
            return Signal.present(tuple(float(x) for x in raw))
        except Exception as exc:
            return Signal.unavailable(f"encode_failed:{type(exc).__name__}")
