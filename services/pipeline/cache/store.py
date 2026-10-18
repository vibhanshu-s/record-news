"""The analysis cache.

Viral forwards are extremely concentrated -- the same image reaches thousands of
users -- which is the one place the cost model's hit-rate assumption becomes
defensible. It is also the one place where a single write is amplified across
thousands of reads, which is why this module is written as a trust boundary
rather than as a memo table.

Four rules, each traceable to a specific failure:

*   **Reads narrow, invalidations widen.** A read must satisfy the fact
    signature exactly *and* clear the similarity floor; either one failing is a
    miss. An invalidation takes the content hash, its whole signature bucket,
    and everything within a deliberately looser radius, across every pipeline
    version. Over-invalidating costs a recompute. Under-invalidating keeps
    serving a verdict somebody already appealed.

*   **Only an exact-hash hit may return a verdict.** Signature and semantic hits
    return the *evidence set* with stances cleared, forcing the caller to re-run
    stance against the claim actually in hand. An identical fact signature pins
    the entities, numerals and polarity but not the predicate: "X's revenue was
    40bn in 2024" and "X's losses were 40bn in 2024" share every component of
    the signature. Reusing retrieval there is a genuine saving; reusing the
    conclusion is a fabrication.

*   **Perishability follows the label, not just the topic.** ``INSUFFICIENT_
    EVIDENCE`` is the shortest-lived verdict in the system. It is not a
    statement about the world -- it is a statement about what our retrieval
    could see at time *t*. Caching it for as long as a resolved verdict converts
    a thin news minute into a lasting "we can't tell", and does it hardest on
    breaking events, which is exactly when the record is filling in fastest.

*   **A failure is never a cache entry.** Degraded analyses and abstentions
    whose reason is in ``UNCACHEABLE_ABSTAINS`` are refused at write. A search
    outage is not evidence that the record is empty, and writing it down
    promotes a transient fault into a durable verdict served to everyone.

Storage is in-memory behind ``CacheBackend``. The two secondary indices are the
ones a Redis or Postgres implementation needs anyway (a set per bucket, a set
per content hash); the only method that does not map cleanly is ``items()``,
used for the semantic-neighbourhood sweep, which becomes a pgvector radius query
behind the same signature.
"""

from __future__ import annotations

import copy
import logging
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Protocol

from services.pipeline.cache.key import (
    CacheKey,
    Embedder,
    HashingEmbedder,
    Vector,
    build_key,
    content_hash,
    cosine,
)
from services.pipeline.contracts.types import (
    PRESENTATION_SCOPED_FLAGS,
    UNCACHEABLE_ABSTAINS,
    Analysis,
    Claim,
    DerivationRelation,
    EpistemicStatus,
    Signal,
    SignalStatus,
    Stance,
    Verdict,
    utcnow,
)

log = logging.getLogger(__name__)

#: Injectable wall clock. Wall time, not monotonic: TTLs are compared against
#: ``Analysis.created_at`` and surfaced to the user as staleness, so the two
#: must be on the same scale.
Clock = Callable[[], datetime]


# --------------------------------------------------------------------------
# Volatility and TTL
# --------------------------------------------------------------------------


class VolatilityClass(str, Enum):
    """How fast the *record* about a claim moves, independent of the verdict."""

    BREAKING = "breaking"
    EVENT_LINKED = "event_linked"
    EVERGREEN = "evergreen"


_BREAKING_CUES = re.compile(
    r"\b("
    r"breaking|just\s+in|live\s+updates?|developing|unfolding|happening\s+now|"
    r"moments?\s+ago|minutes\s+ago|right\s+now|urgent|"
    # Romanised Hindi/Hinglish. The launch market forwards in both scripts and
    # a Latin-only cue list silently classifies half the traffic as calm.
    r"abhi\s+abhi|taaza|taza|breaking\s+news"
    r")\b",
    re.IGNORECASE,
)


def classify_volatility(claim: Claim) -> VolatilityClass:
    """Cheap lexical default. Never returns ``EVERGREEN``.

    The misclassification costs are wildly asymmetric. Calling a breaking claim
    evergreen serves a verdict computed in the first confused hour of an event
    for the following week; calling an evergreen claim event-linked costs one
    recompute every six hours. So the inference floor is ``EVENT_LINKED``, and
    ``EVERGREEN`` is only ever *asserted* by a caller that knows something this
    function cannot see -- a fact-check-index hit on a claim first debunked
    years ago being the motivating case.

    This is a placeholder for a classifier, and it is deliberately the kind of
    placeholder that fails toward spending money rather than toward being wrong.
    """
    text = f"{claim.text} {claim.context}"
    if _BREAKING_CUES.search(text):
        return VolatilityClass.BREAKING
    return VolatilityClass.EVENT_LINKED


@dataclass(frozen=True, slots=True)
class TTLPolicy:
    """TTL as a function of (volatility class, verdict label).

    Seconds rather than ``timedelta`` so the whole policy round-trips through
    ``configs/*.yaml`` unchanged, matching the existing threshold convention.
    """

    breaking_seconds: float = 300.0
    event_linked_seconds: float = 6 * 3600.0
    evergreen_seconds: float = 7 * 86400.0

    #: The most perishable verdict in the system. It describes our retrieval at
    #: time t, not the world, and the world is usually the thing that changed.
    insufficient_evidence_multiplier: float = 0.05
    #: Absolute ceiling for that label, whatever the class. An evergreen claim
    #: we could not resolve is still an unresolved claim.
    insufficient_evidence_cap_seconds: float = 900.0
    #: "Not yet" carries its own expiry date by construction.
    not_yet_resolvable_multiplier: float = 0.25
    #: A claim unfalsifiable by its logical form does not decay with retrieval;
    #: its status is a property of the sentence, not of the record.
    unfalsifiable_multiplier: float = 4.0

    #: Nothing is immortal: an appeal or correction has to be able to reach
    #: every entry within a bounded window even if invalidation never fires.
    max_seconds: float = 30 * 86400.0
    #: Guard against a misconfiguration multiplying the cache out of existence
    #: without anyone noticing a zero in a config file.
    min_seconds: float = 15.0

    def base_seconds(self, volatility: VolatilityClass) -> float:
        return {
            VolatilityClass.BREAKING: self.breaking_seconds,
            VolatilityClass.EVENT_LINKED: self.event_linked_seconds,
            VolatilityClass.EVERGREEN: self.evergreen_seconds,
        }[volatility]

    def ttl_for(self, volatility: VolatilityClass, verdict: Verdict | None) -> timedelta:
        base = self.base_seconds(volatility)
        # No verdict means Gate A ran and Gate B did not. Like an abstention,
        # that records what we spent at time t rather than anything about the
        # world, so it perishes on the same clock.
        status = verdict.status if verdict else EpistemicStatus.INSUFFICIENT_EVIDENCE

        if status is EpistemicStatus.INSUFFICIENT_EVIDENCE:
            seconds = min(
                base * self.insufficient_evidence_multiplier,
                self.insufficient_evidence_cap_seconds,
            )
        elif status is EpistemicStatus.NOT_YET_RESOLVABLE:
            seconds = base * self.not_yet_resolvable_multiplier
        elif status is EpistemicStatus.UNFALSIFIABLE_BY_CONSTRUCTION:
            seconds = base * self.unfalsifiable_multiplier
        else:
            seconds = base
        return timedelta(seconds=max(self.min_seconds, min(seconds, self.max_seconds)))


# --------------------------------------------------------------------------
# Hits, entries, outcomes
# --------------------------------------------------------------------------


class HitTier(str, Enum):
    """Which conjunct carried the hit. Instrumented because the cost model
    depends on this breakdown and currently assumes it."""

    EXACT_HASH = "exact_hash"
    SIGNATURE = "signature"
    SEMANTIC = "semantic"


class ReuseScope(str, Enum):
    FULL = "full"
    #: Evidence only, stances cleared. See the module docstring.
    EVIDENCE_ONLY = "evidence_only"


class WriteRefusal(str, Enum):
    DEGRADED = "degraded"
    UNCACHEABLE_ABSTAIN = "uncacheable_abstain"
    #: A recent invalidation is still in force. Without this, an appeal is
    #: undone by the very recompute it triggers.
    TOMBSTONED = "tombstoned"
    EMPTY_CLAIM = "empty_claim"


@dataclass(slots=True)
class CacheEntry:
    key: CacheKey
    analysis: Analysis
    volatility: VolatilityClass
    stored_at: datetime
    expires_at: datetime
    #: When the verdict was computed, not when it was written. The UI shows
    #: this; "checked 3 days ago" and "cached 3 days ago" are different claims.
    verdict_as_of: datetime
    vector: Vector | None = None
    hits: int = 0

    def expired(self, now: datetime) -> bool:
        return now >= self.expires_at


@dataclass(frozen=True, slots=True)
class CacheHit:
    analysis: Analysis
    tier: HitTier
    scope: ReuseScope
    verdict_as_of: datetime
    stored_at: datetime
    expires_at: datetime
    age_seconds: float
    similarity: float | None = None

    @property
    def verdict(self) -> Verdict | None:
        """``None`` on anything but an exact-hash hit, structurally: the
        analysis handed back has already had its verdict removed."""
        return self.analysis.verdict


@dataclass(frozen=True, slots=True)
class PutOutcome:
    stored: bool
    refusal: WriteRefusal | None = None
    expires_at: datetime | None = None

    def __bool__(self) -> bool:
        return self.stored


@dataclass(frozen=True, slots=True)
class InvalidationReport:
    removed: int = 0
    by_content: int = 0
    by_signature: int = 0
    by_semantic: int = 0
    signatures: tuple[str, ...] = ()


@dataclass(slots=True)
class CacheStats:
    """Hit rate broken down by tier, because the blended number hides the
    question that matters: how much of the saving comes from the exact-hash
    path (free and safe) versus the semantic path (which costs an encode and
    only ever returns evidence)."""

    lookups: int = 0
    hits: Counter[str] = field(default_factory=Counter)
    misses: int = 0
    #: Found, but past TTL. High values mean the TTL policy is too tight for
    #: the traffic, not that the cache is cold.
    expired: int = 0
    #: Missed, but the same claim exists under a different pipeline version.
    #: This is the running price of putting the version in the key, and it is
    #: the number to look at before arguing about that decision.
    version_invalidated: int = 0
    #: Candidates that matched the signature and were rejected by the
    #: similarity floor. The narrowing conjunct doing its job.
    semantic_narrowed: int = 0
    #: Encodes that produced no vector, whether the encoder was disabled by
    #: configuration or failed. Not separated, because the operational question
    #: is the same either way: how many lookups ran without narrowing.
    embedder_unavailable: int = 0
    writes: int = 0
    refusals: Counter[str] = field(default_factory=Counter)
    invalidations: int = 0
    invalidated_entries: int = 0
    evictions: int = 0

    @property
    def hit_count(self) -> int:
        return sum(self.hits.values())

    @property
    def hit_rate(self) -> float:
        return self.hit_count / self.lookups if self.lookups else 0.0

    def rate_for(self, tier: HitTier) -> float:
        return self.hits[tier.value] / self.lookups if self.lookups else 0.0

    def snapshot(self) -> dict[str, float | int]:
        out: dict[str, float | int] = {
            "lookups": self.lookups,
            "hits": self.hit_count,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 4),
            "expired": self.expired,
            "version_invalidated": self.version_invalidated,
            "semantic_narrowed": self.semantic_narrowed,
            "embedder_unavailable": self.embedder_unavailable,
            "writes": self.writes,
            "invalidations": self.invalidations,
            "invalidated_entries": self.invalidated_entries,
            "evictions": self.evictions,
        }
        for tier in HitTier:
            out[f"hit_rate_{tier.value}"] = round(self.rate_for(tier), 4)
            out[f"hits_{tier.value}"] = self.hits[tier.value]
        for refusal in WriteRefusal:
            out[f"refused_{refusal.value}"] = self.refusals[refusal.value]
        return out


# --------------------------------------------------------------------------
# Backend
# --------------------------------------------------------------------------


class CacheBackend(Protocol):
    """Storage, with the two secondary indices the lookup and invalidation
    paths need. Sized for a Redis translation: ``keys_for_bucket`` is a set
    member lookup, ``keys_for_content`` is another, and ``put`` returns the
    keys it evicted so accounting does not need a second round trip."""

    def get(self, key: str) -> CacheEntry | None: ...

    def put(self, key: str, entry: CacheEntry) -> tuple[str, ...]: ...

    def delete(self, key: str) -> bool: ...

    def keys_for_bucket(self, bucket: str) -> tuple[str, ...]: ...

    def keys_for_content(self, content: str) -> tuple[str, ...]: ...

    def items(self) -> tuple[tuple[str, CacheEntry], ...]: ...

    def clear(self) -> None: ...

    def __len__(self) -> int: ...


class InMemoryBackend:
    """Bounded LRU dictionary with the two indices maintained inline.

    Bounded because an unbounded cache in a long-running bot process is both a
    leak and a cost-amplification lever: unique claims are free to generate and
    each one buys a permanent allocation.
    """

    __slots__ = ("_by_bucket", "_by_content", "_entries", "max_entries")

    def __init__(self, max_entries: int = 10_000) -> None:
        self.max_entries = max(1, max_entries)
        self._entries: dict[str, CacheEntry] = {}
        self._by_bucket: dict[str, set[str]] = {}
        self._by_content: dict[str, set[str]] = {}

    def get(self, key: str) -> CacheEntry | None:
        entry = self._entries.get(key)
        if entry is not None:
            # Re-insert at the tail: dict preserves insertion order, so the
            # head is always the least recently used.
            self._entries[key] = self._entries.pop(key)
        return entry

    def put(self, key: str, entry: CacheEntry) -> tuple[str, ...]:
        if key in self._entries:
            self.delete(key)
        self._entries[key] = entry
        self._by_bucket.setdefault(entry.key.bucket, set()).add(key)
        self._by_content.setdefault(entry.key.content, set()).add(key)

        evicted: list[str] = []
        while len(self._entries) > self.max_entries:
            oldest = next(iter(self._entries))
            self.delete(oldest)
            evicted.append(oldest)
        return tuple(evicted)

    def delete(self, key: str) -> bool:
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        indices = ((self._by_bucket, entry.key.bucket), (self._by_content, entry.key.content))
        for index, name in indices:
            members = index.get(name)
            if members is not None:
                members.discard(key)
                if not members:
                    del index[name]
        return True

    def keys_for_bucket(self, bucket: str) -> tuple[str, ...]:
        return tuple(self._by_bucket.get(bucket, ()))

    def keys_for_content(self, content: str) -> tuple[str, ...]:
        return tuple(self._by_content.get(content, ()))

    def items(self) -> tuple[tuple[str, CacheEntry], ...]:
        return tuple(self._entries.items())

    def clear(self) -> None:
        self._entries.clear()
        self._by_bucket.clear()
        self._by_content.clear()

    def __len__(self) -> int:
        return len(self._entries)


# --------------------------------------------------------------------------
# Storage hygiene
# --------------------------------------------------------------------------


def _strip_for_storage(analysis: Analysis) -> None:
    """Remove everything that belongs to *this submission* rather than to the
    claim, before the entry is shared with other users.

    ``first_seen`` is the sharp one. It is media provenance, and this key has no
    media component: two different photographs with the same OCR'd sentence hash
    to the same entry, so serving a cached first-seen date would attach one
    image's history to another. That path is keyed by perceptual hash and lives
    elsewhere. Presentation-scoped frame flags go for the documented reason --
    a satire flag earned by a marked original must not launder a cropped repost.
    """
    analysis.frame_flags = {f for f in analysis.frame_flags if f not in PRESENTATION_SCOPED_FLAGS}
    analysis.first_seen = Signal.unavailable("media_scoped_not_cached")


def _restrict_to_evidence(analysis: Analysis) -> None:
    """Downgrade a cached analysis to a reusable evidence set.

    Clearing stance is what makes forgetting to re-run it fail *safe*: an
    untouched evidence set carries zero supporting and zero refuting mass, so a
    caller that skips the re-run gets an abstention rather than another claim's
    conclusion. ``DERIVED_FROM_CLAIM`` edges name a claim id that is not the
    incoming one and are dropped; item-to-item derivation edges are claim
    independent, and keeping them is most of the saving, since building that
    graph is quadratic in the passage count.
    """
    analysis.verdict = None
    analysis.edges = [
        e for e in analysis.edges if e.relation is not DerivationRelation.DERIVED_FROM_CLAIM
    ]
    for item in analysis.evidence:
        item.stance = Stance.INSUFFICIENT
        item.stance_confidence = 0.0


# --------------------------------------------------------------------------
# The cache
# --------------------------------------------------------------------------


class AnalysisCache:
    """Claim-keyed analysis cache with a conjunctive key and asymmetric scopes.

    ``clock`` is injectable so TTL behaviour is testable without sleeping, and
    so a deployment can pin the same clock the rest of the request uses.

    ``semantic_threshold`` and ``invalidation_threshold`` are deliberately not
    the same number and deliberately ordered the way they are: reads require
    high similarity (narrow), invalidations accept low similarity (wide). Both
    are hypotheses to be fitted against measured hit rate and appeal outcomes.
    """

    __slots__ = (
        "_backend",
        "_clock",
        "_embedder",
        "_invalidation_cooldown",
        "_tombstones",
        "invalidation_threshold",
        "semantic_threshold",
        "stats",
        "ttl",
    )

    def __init__(
        self,
        *,
        backend: CacheBackend | None = None,
        ttl: TTLPolicy | None = None,
        embedder: Embedder | None = None,
        semantic_threshold: float = 0.55,
        invalidation_threshold: float = 0.35,
        invalidation_cooldown_seconds: float = 300.0,
        clock: Clock | None = None,
    ) -> None:
        self._backend: CacheBackend = backend or InMemoryBackend()
        self.ttl = ttl or TTLPolicy()
        self._embedder: Embedder = embedder or HashingEmbedder()
        self.semantic_threshold = semantic_threshold
        self.invalidation_threshold = invalidation_threshold
        self._invalidation_cooldown = timedelta(seconds=max(0.0, invalidation_cooldown_seconds))
        self._clock: Clock = clock or utcnow
        self._tombstones: dict[str, datetime] = {}
        self.stats = CacheStats()

    # -- reads -------------------------------------------------------------

    def get(self, claim: Claim, *, pipeline_version: str) -> CacheHit | None:
        """Look up a claim. Returns ``None`` on any doubt whatsoever.

        Three tiers, tried strictest first. Only the first returns a verdict.
        """
        now = self._now()
        self.stats.lookups += 1

        if not claim.text.strip():
            self.stats.misses += 1
            return None

        key = build_key(claim, pipeline_version)

        entry = self._live(key.exact, now)
        if entry is not None:
            return self._hit(entry, HitTier.EXACT_HASH, ReuseScope.FULL, None, now)

        candidates = [
            live
            for candidate in self._backend.keys_for_bucket(key.bucket)
            if (live := self._live(candidate, now)) is not None
        ]
        if not candidates:
            self._miss(key)
            return None

        vector = self._encode(claim.text)
        if vector is None:
            # No narrowing available. Fall back to signature scope and take the
            # most recently computed member of the bucket -- still bounded by
            # the exact-match conjunct, still evidence-only.
            entry = max(candidates, key=lambda e: e.verdict_as_of)
            return self._hit(entry, HitTier.SIGNATURE, ReuseScope.EVIDENCE_ONLY, None, now)

        # Entries written while the encoder was unavailable carry no vector.
        # They are *not* promoted to a signature hit here: falling back would
        # widen the lookup, and widening is the one thing this key must never
        # do. They stay reachable by exact hash, and by signature scope once
        # the encoder is disabled outright.
        scored = [(cosine(vector, e.vector), e) for e in candidates if e.vector is not None]
        if not scored:
            return self._miss(key)

        similarity, best = max(scored, key=lambda pair: pair[0])
        if similarity < self.semantic_threshold:
            self.stats.semantic_narrowed += 1
            return self._miss(key)
        return self._hit(best, HitTier.SEMANTIC, ReuseScope.EVIDENCE_ONLY, similarity, now)

    # -- writes ------------------------------------------------------------

    def put(
        self,
        claim: Claim,
        analysis: Analysis,
        *,
        pipeline_version: str | None = None,
        volatility: VolatilityClass | None = None,
    ) -> PutOutcome:
        """Store an analysis, or refuse with a machine-readable reason.

        The two refusals at the top are the load-bearing invariant of the
        system. ``Analysis.cacheable`` already encodes them; they are re-derived
        here on purpose, so that a future change to that property cannot quietly
        open the hole from the other side of the boundary. Defence in depth is
        cheap when the check is two comparisons.
        """
        now = self._now()

        if analysis.degradation.count > 0 or not analysis.cacheable:
            refusal = (
                WriteRefusal.DEGRADED
                if analysis.degradation.count > 0
                else WriteRefusal.UNCACHEABLE_ABSTAIN
            )
            return self._refuse(refusal, analysis)

        verdict = analysis.verdict
        if verdict is not None and verdict.abstained and verdict.abstain_reason in UNCACHEABLE_ABSTAINS:
            return self._refuse(WriteRefusal.UNCACHEABLE_ABSTAIN, analysis)

        if not claim.text.strip():
            return self._refuse(WriteRefusal.EMPTY_CLAIM, analysis)

        key = build_key(claim, pipeline_version or analysis.pipeline_version)
        if self._tombstoned(key.signature, now):
            return self._refuse(WriteRefusal.TOMBSTONED, analysis)

        klass = volatility or classify_volatility(claim)
        expires_at = now + self.ttl.ttl_for(klass, verdict)

        # Deep copy in both directions. The caller keeps mutating its Analysis
        # after this returns -- the orchestrator does exactly that -- and a
        # shared reference would let a post-write mutation rewrite a cached
        # verdict. It also makes in-memory behaviour identical to a serialising
        # backend, so swapping in Redis does not change semantics.
        stored = copy.deepcopy(analysis)
        _strip_for_storage(stored)

        entry = CacheEntry(
            key=key,
            analysis=stored,
            volatility=klass,
            stored_at=now,
            expires_at=expires_at,
            verdict_as_of=analysis.created_at,
            vector=self._encode(claim.text),
        )
        evicted = self._backend.put(key.exact, entry)
        self.stats.evictions += len(evicted)
        self.stats.writes += 1
        return PutOutcome(stored=True, expires_at=expires_at)

    # -- invalidation ------------------------------------------------------

    def invalidate(
        self,
        content: str,
        *,
        reason: str = "appeal",
        radius: float | None = None,
    ) -> InvalidationReport:
        """Purge a content hash, its signature bucket, and its neighbourhood.

        Widening here is the mirror image of narrowing on read, and for the same
        reason: the errors are not symmetric. An over-broad invalidation costs
        recomputes. An under-broad one keeps serving a verdict that a human has
        already ruled wrong -- which is the failure that makes the appeal path
        decorative.

        Three sweeps: the content hash **across every pipeline version** (an
        appeal is against a claim, not against a build), then every entry
        sharing a fact signature with it, then every entry within a loose cosine
        radius regardless of signature. A signature-scoped tombstone then blocks
        re-writes for a cooldown, without which the recompute that the
        invalidation triggers immediately restores what it removed.
        """
        now = self._now()
        threshold = self.invalidation_threshold if radius is None else radius

        seeds = [
            entry
            for key in self._backend.keys_for_content(content)
            if (entry := self._backend.get(key)) is not None
        ]
        by_content = sum(1 for entry in seeds if self._backend.delete(entry.key.exact))

        buckets = {entry.key.bucket for entry in seeds}
        signatures = {entry.key.signature for entry in seeds}
        by_signature = 0
        for bucket in buckets:
            for key in self._backend.keys_for_bucket(bucket):
                if self._backend.delete(key):
                    by_signature += 1

        by_semantic = 0
        vectors = [entry.vector for entry in seeds if entry.vector is not None]
        if vectors:
            for key, entry in self._backend.items():
                if entry.vector is None:
                    continue
                if any(cosine(vector, entry.vector) >= threshold for vector in vectors):
                    signatures.add(entry.key.signature)
                    if self._backend.delete(key):
                        by_semantic += 1

        for signature in signatures:
            self._tombstones[signature] = now + self._invalidation_cooldown

        removed = by_content + by_signature + by_semantic
        self.stats.invalidations += 1
        self.stats.invalidated_entries += removed
        log.info("cache invalidation (%s): %d entries, %d signatures", reason, removed, len(signatures))
        return InvalidationReport(
            removed=removed,
            by_content=by_content,
            by_signature=by_signature,
            by_semantic=by_semantic,
            signatures=tuple(sorted(signatures)),
        )

    def invalidate_claim(self, claim: Claim, *, reason: str = "correction") -> InvalidationReport:
        """Convenience wrapper for the appeal path, which holds a claim rather
        than a hash."""
        return self.invalidate(content_hash(claim.text), reason=reason)

    # -- maintenance -------------------------------------------------------

    def purge_expired(self) -> int:
        """Drop expired entries eagerly.

        Lookups already treat an expired entry as a miss, so this only reclaims
        memory -- including entries stranded under a superseded
        ``pipeline_version``, which are unreachable but still resident.
        """
        now = self._now()
        stale = [key for key, entry in self._backend.items() if entry.expired(now)]
        for key in stale:
            self._backend.delete(key)
        return len(stale)

    def clear(self) -> None:
        self._backend.clear()
        self._tombstones.clear()

    def __len__(self) -> int:
        return len(self._backend)

    # -- internals ---------------------------------------------------------

    def _now(self) -> datetime:
        return self._clock()  # type: ignore[operator]

    def _live(self, key: str, now: datetime) -> CacheEntry | None:
        entry = self._backend.get(key)
        if entry is None:
            return None
        if entry.expired(now):
            self._backend.delete(key)
            self.stats.expired += 1
            return None
        return entry

    def _encode(self, text: str) -> Vector | None:
        try:
            signal = self._embedder.encode(text)
        except Exception as exc:
            # An encoder that raises is a degraded encoder, not a wildcard.
            log.warning("embedder %s raised: %s", self._embedder.name, exc)
            self.stats.embedder_unavailable += 1
            return None
        if signal.status is SignalStatus.PRESENT and signal.value:
            return tuple(signal.value)
        self.stats.embedder_unavailable += 1
        return None

    def _hit(
        self,
        entry: CacheEntry,
        tier: HitTier,
        scope: ReuseScope,
        similarity: float | None,
        now: datetime,
    ) -> CacheHit:
        entry.hits += 1
        self.stats.hits[tier.value] += 1
        analysis = copy.deepcopy(entry.analysis)
        if scope is ReuseScope.EVIDENCE_ONLY:
            _restrict_to_evidence(analysis)
        return CacheHit(
            analysis=analysis,
            tier=tier,
            scope=scope,
            verdict_as_of=entry.verdict_as_of,
            stored_at=entry.stored_at,
            expires_at=entry.expires_at,
            age_seconds=max(0.0, (now - entry.verdict_as_of).total_seconds()),
            similarity=similarity,
        )

    def _miss(self, key: CacheKey) -> None:
        self.stats.misses += 1
        # Counted separately from a cold miss: this is the standing cost of
        # putting the pipeline version in the key, and it is the only honest
        # input to the "was that worth it" argument.
        if self._backend.keys_for_content(key.content):
            self.stats.version_invalidated += 1
        return None

    def _refuse(self, refusal: WriteRefusal, analysis: Analysis) -> PutOutcome:
        self.stats.refusals[refusal.value] += 1
        log.debug("cache write refused (%s) for analysis %s", refusal.value, analysis.id)
        return PutOutcome(stored=False, refusal=refusal)

    def _tombstoned(self, signature: str, now: datetime) -> bool:
        until = self._tombstones.get(signature)
        if until is None:
            return False
        if now >= until:
            del self._tombstones[signature]
            return False
        return True
