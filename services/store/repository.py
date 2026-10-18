"""Analysis persistence on stdlib ``sqlite3``.

No ORM. The schema is small, the write path is one transaction, and the
retention and deletion obligations in ``docs/02-architecture-v2.md`` §7 (S4,
S5, S7) are legal commitments — they need to be readable as SQL by someone who
is not a Python programmer, which is not true of a mapper's emitted DDL.

Three decisions carry most of the weight here.

**Reads fail soft, writes fail loud.** A read that raises kills the pipeline; a
cache miss never does, and "miss" is always a truthful answer to a lookup. So
every query path swallows ``sqlite3.Error`` and returns ``None``/``[]``. Writes
do the opposite and propagate: a silently dropped save means the retention
sweep has nothing to sweep and the evidence snapshot has nothing to hang off,
so both obligations are quietly unmet. That is the failure mode you discover
during a subpoena.

**Decoding is conservative in the direction of abstention.** A row whose
``first_seen`` status does not parse decodes to ``Signal.unavailable``, never to
``PRESENT``. This is the same invariant ``SignalStatus`` enforces in memory,
extended across the storage boundary: database corruption, a partial write, or
a row from a future schema must not read as an affirmative signal. The one
place this is not merely defensive is the cache probe — a stored analysis
served as a fresh result is a verdict, and it must clear the same bar.

**Cacheability is a stored column, not a computed filter.** ``Analysis.cacheable``
folds in ``UNCACHEABLE_ABSTAINS`` and the degradation count. Recomputing it after
loading would mean the row was already in hand — and a retrieval outage cached
and re-served is a transient fault promoted to a verdict. It is written at save
time and filtered on in SQL so the uncacheable row is never a candidate.

The two stores in this package are designed to be able to share one database
file, so schema versions live in a ``store_schema_version`` table rather than in
``PRAGMA user_version`` — there is exactly one ``user_version`` per file and two
components would overwrite each other's migration state.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

from services.pipeline.contracts.types import (
    PRESENTATION_SCOPED_FLAGS,
    AbstainReason,
    Analysis,
    Attribution,
    Claim,
    ClaimSource,
    Degradation,
    DerivationEdge,
    DerivationRelation,
    EpistemicStatus,
    EvidenceItem,
    FactSignature,
    FrameFlag,
    InadmissibleReason,
    InputKind,
    Signal,
    SignalStatus,
    SourceTier,
    Stance,
    Verdict,
    utcnow,
)

log = logging.getLogger(__name__)

#: S4: "Default retention on raw media: hours, not days." Mirrors
#: ``safety.media_retention_seconds`` in configs/default.yaml. The sweep takes
#: the TTL as an argument so the deployed value is the config's, not this one;
#: this default exists so an unconfigured caller sweeps aggressively rather than
#: not at all.
DEFAULT_RAW_TTL_SECONDS = 3600

COMPONENT = "analysis"

E = TypeVar("E", bound=Enum)


# --------------------------------------------------------------------------
# Shared storage primitives. ``snapshot`` imports these so that connection
# pragmas and the ISO-8601 encoding have one definition; the two stores must
# agree on both to be able to share a file.
# --------------------------------------------------------------------------


def connect(target: str | Path | sqlite3.Connection) -> sqlite3.Connection:
    """Open a connection with the pragmas both stores depend on.

    ``check_same_thread=False`` because the API runs sync handlers in a
    threadpool and a repository built at startup would otherwise be unusable
    from any of them. Safety comes from the per-store ``RLock``, not from
    sqlite3's thread check, which only detects the mistake rather than
    preventing it.
    """
    if isinstance(target, sqlite3.Connection):
        target.row_factory = sqlite3.Row
        return target
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # WAL is a no-op for :memory: and returns the current mode rather than
    # failing, so this is safe to run unconditionally.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


_VERSION_TABLE = """
CREATE TABLE IF NOT EXISTS store_schema_version (
    component TEXT PRIMARY KEY,
    version   INTEGER NOT NULL
)
"""


def apply_migrations(
    conn: sqlite3.Connection,
    component: str,
    migrations: tuple[tuple[int, tuple[str, ...]], ...],
) -> int:
    """Apply every migration newer than the recorded version, in one transaction.

    A database written by a *newer* build is refused outright. Continuing would
    mean writing rows through an older encoder into a schema that has since
    changed meaning — the corruption is silent and only shows up when the newer
    build reads its own data back.
    """
    latest = migrations[-1][0]
    with conn:
        conn.execute(_VERSION_TABLE)
        row = conn.execute(
            "SELECT version FROM store_schema_version WHERE component=?", (component,)
        ).fetchone()
        current = int(row["version"]) if row else 0
        if current > latest:
            raise RuntimeError(
                f"{component} schema is at version {current}; this build understands {latest}"
            )
        for version, statements in migrations:
            if version <= current:
                continue
            for statement in statements:
                conn.execute(statement)
            current = version
        conn.execute(
            "INSERT INTO store_schema_version(component, version) VALUES(?, ?) "
            "ON CONFLICT(component) DO UPDATE SET version=excluded.version",
            (component, current),
        )
    return current


def to_iso(value: datetime | None) -> str | None:
    """ISO-8601, normalised to UTC.

    The offset is deliberately normalised away rather than preserved. Every
    consumer compares timestamps *across* sources — an archive first-capture
    against a publisher's asserted date — and a table holding mixed offsets
    makes the obvious string comparison quietly wrong. A naive input is assumed
    UTC: the pipeline only produces aware values, so a naive one is an upstream
    bug, and coercing it loses less than refusing the save.
    """
    if value is None:
        return None
    aware = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return aware.astimezone(UTC).isoformat()


def from_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except (TypeError, ValueError):
        log.warning("undecodable timestamp in store: %r", raw)
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def epoch(value: datetime | None) -> int | None:
    """Integer seconds, stored alongside the ISO text for range predicates.

    Lexicographic ordering of these ISO strings happens to be chronological, but
    only because the offset is fixed and `isoformat` drops microseconds when
    they are zero. Deletion paths must not rest on an accident of formatting, so
    every range comparison uses this column and the text stays presentational.
    """
    if value is None:
        return None
    aware = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return int(aware.timestamp())


# --------------------------------------------------------------------------
# Encoding helpers
# --------------------------------------------------------------------------


def _enum(cls: type[E], raw: Any, default: E) -> E:
    """Decode an enum, falling back rather than raising.

    Every default passed here is the conservative member — the one that makes
    the record contribute less, not more. An unreadable byte in a text column
    must never be the reason a verdict got stronger.
    """
    try:
        return cls(raw)
    except (TypeError, ValueError):
        log.warning("unknown %s value %r in store; using %s", cls.__name__, raw, default)
        return default


def _opt_enum(cls: type[E], raw: Any) -> E | None:
    if raw is None:
        return None
    try:
        return cls(raw)
    except (TypeError, ValueError):
        # Reason codes are diagnostic. Dropping an unreadable one loses an
        # explanation; guessing one fabricates a justification.
        log.warning("unknown %s value %r in store; dropping", cls.__name__, raw)
        return None


def _dump(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _load_list(raw: Any) -> list[Any]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        log.warning("undecodable json list in store: %r", raw)
        return []
    return parsed if isinstance(parsed, list) else []


def _strs(raw: Any) -> tuple[str, ...]:
    return tuple(str(x) for x in _load_list(raw))


def _bool(raw: Any) -> bool:
    return bool(raw)


# --------------------------------------------------------------------------
# Envelope
# --------------------------------------------------------------------------


@dataclass(slots=True)
class StoredAnalysis:
    """An analysis plus the submission envelope the domain types do not carry.

    ``Analysis`` is deliberately free of user identity and content hashing —
    it is the pipeline's vocabulary and the pipeline has no business knowing
    who asked. Both are needed here and nowhere else: the hash to probe the
    cache, the user id to honour ``/forget``.
    """

    analysis: Analysis
    user_id: str | None = None
    content_hash: str | None = None
    #: Redacted submission text, or an object-storage key for media. Raw bytes
    #: never land in this table. Cleared by the retention sweep; the hash and
    #: the extracted claims survive it (S4).
    raw_content: str | None = None
    raw_purged: bool = False
    saved_at: datetime | None = None


@dataclass(slots=True)
class PurgeReport:
    user_id: str
    analyses: int = 0
    claims: int = 0
    evidence: int = 0
    edges: int = 0
    #: Handed back so the caller can decide the snapshot question explicitly.
    #: Evidence snapshots are third-party published text retained to
    #: substantiate a statement made about someone *else*; whether a submitter's
    #: erasure request reaches them is a legal call, and this repository refuses
    #: to make it silently in either direction.
    analysis_ids: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return self.analyses == 0


@dataclass(slots=True)
class RetentionReport:
    scanned: int = 0
    raw_purged: int = 0
    chars_freed: int = 0


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------

_V1: tuple[str, ...] = (
    """
    CREATE TABLE analyses (
        id                     TEXT PRIMARY KEY,
        input_kind             TEXT NOT NULL,
        pipeline_version       TEXT NOT NULL,
        created_at             TEXT NOT NULL,
        created_epoch          INTEGER NOT NULL,
        saved_at               TEXT NOT NULL,
        saved_epoch            INTEGER NOT NULL,
        user_id                TEXT,
        content_hash           TEXT,
        raw_content            TEXT,
        raw_purged             INTEGER NOT NULL DEFAULT 0,
        cacheable              INTEGER NOT NULL DEFAULT 0,
        frame_flags            TEXT NOT NULL DEFAULT '[]',
        degradation            TEXT NOT NULL DEFAULT '[]',
        first_seen_status      TEXT NOT NULL,
        first_seen_value       TEXT,
        first_seen_reason      TEXT,
        verdict_status         TEXT,
        verdict_posterior      TEXT,
        verdict_mass           REAL,
        verdict_raw_count      INTEGER,
        verdict_abstained      INTEGER,
        verdict_abstain_reason TEXT
    )
    """,
    "CREATE INDEX idx_analyses_hash ON analyses(content_hash, pipeline_version, saved_epoch)",
    "CREATE INDEX idx_analyses_user ON analyses(user_id)",
    "CREATE INDEX idx_analyses_raw ON analyses(raw_purged, created_epoch)",
    """
    CREATE TABLE claims (
        analysis_id        TEXT NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
        id                 TEXT NOT NULL,
        ordinal            INTEGER NOT NULL,
        text               TEXT NOT NULL,
        context            TEXT NOT NULL,
        origin             TEXT NOT NULL,
        entities           TEXT NOT NULL,
        numerals           TEXT NOT NULL,
        dates              TEXT NOT NULL,
        negated            INTEGER NOT NULL,
        check_worthiness   REAL NOT NULL,
        attribution        TEXT,
        is_depiction_claim INTEGER NOT NULL,
        fact_signature     TEXT NOT NULL,
        PRIMARY KEY (analysis_id, id)
    )
    """,
    "CREATE INDEX idx_claims_signature ON claims(fact_signature)",
    """
    CREATE TABLE evidence (
        analysis_id               TEXT NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
        id                        TEXT NOT NULL,
        ordinal                   INTEGER NOT NULL,
        url                       TEXT NOT NULL,
        domain                    TEXT NOT NULL,
        title                     TEXT NOT NULL,
        passage                   TEXT NOT NULL,
        asserted_date             TEXT,
        attested_first_seen       TEXT,
        source_tier               TEXT NOT NULL,
        prior_presence            INTEGER NOT NULL,
        cites_unlocatable_primary INTEGER NOT NULL,
        retrieval_score           REAL NOT NULL,
        rerank_score              REAL NOT NULL,
        stance                    TEXT NOT NULL,
        stance_confidence         REAL NOT NULL,
        from_negation_query       INTEGER NOT NULL,
        admissible                INTEGER NOT NULL,
        inadmissible_reason       TEXT,
        retrieved_at              TEXT NOT NULL,
        PRIMARY KEY (analysis_id, id)
    )
    """,
    """
    CREATE TABLE derivation_edges (
        analysis_id TEXT NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
        ordinal     INTEGER NOT NULL,
        src         TEXT NOT NULL,
        dst         TEXT NOT NULL,
        relation    TEXT NOT NULL,
        confidence  REAL NOT NULL,
        PRIMARY KEY (analysis_id, ordinal)
    )
    """,
)

MIGRATIONS: tuple[tuple[int, tuple[str, ...]], ...] = ((1, _V1),)


# --------------------------------------------------------------------------
# Repository
# --------------------------------------------------------------------------


@dataclass(slots=True)
class _Children:
    claims: list[Claim] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    edges: list[DerivationEdge] = field(default_factory=list)


class AnalysisRepository:
    """Lossless storage for ``Analysis`` and everything hanging off it.

    Round-tripping is exact for every field in ``contracts/types.py`` with one
    deliberate exception: datetimes come back as the same instant in UTC rather
    than in their original offset (see :func:`to_iso`). Aware datetimes compare
    equal across offsets, so this is invisible to ``==`` and visible only to
    code inspecting ``tzinfo``, which nothing downstream does.
    """

    def __init__(self, target: str | Path | sqlite3.Connection = ":memory:") -> None:
        self._conn = connect(target)
        self._lock = threading.RLock()
        self.schema_version = apply_migrations(self._conn, COMPONENT, MIGRATIONS)

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> AnalysisRepository:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- write -------------------------------------------------------------

    def save(
        self,
        analysis: Analysis,
        *,
        user_id: str | None = None,
        content_hash: str | None = None,
        raw_content: str | None = None,
    ) -> str:
        """Upsert an analysis and its children in one transaction.

        Re-saving an analysis whose raw content the retention sweep already
        cleared will not write it back. A deletion that a later write silently
        undoes is not a deletion, and re-analysis of a cached submission is a
        completely ordinary event.
        """
        now = utcnow()
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT raw_purged FROM analyses WHERE id=?", (analysis.id,)
            ).fetchone()
            purged = bool(existing["raw_purged"]) if existing else False
            if purged:
                raw_content = None

            self._conn.execute("DELETE FROM claims WHERE analysis_id=?", (analysis.id,))
            self._conn.execute("DELETE FROM evidence WHERE analysis_id=?", (analysis.id,))
            self._conn.execute(
                "DELETE FROM derivation_edges WHERE analysis_id=?", (analysis.id,)
            )
            self._conn.execute(
                """
                INSERT INTO analyses (
                    id, input_kind, pipeline_version, created_at, created_epoch,
                    saved_at, saved_epoch, user_id, content_hash, raw_content, raw_purged,
                    cacheable, frame_flags, degradation,
                    first_seen_status, first_seen_value, first_seen_reason,
                    verdict_status, verdict_posterior, verdict_mass, verdict_raw_count,
                    verdict_abstained, verdict_abstain_reason
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                    input_kind=excluded.input_kind,
                    pipeline_version=excluded.pipeline_version,
                    created_at=excluded.created_at,
                    created_epoch=excluded.created_epoch,
                    saved_at=excluded.saved_at,
                    saved_epoch=excluded.saved_epoch,
                    user_id=excluded.user_id,
                    content_hash=excluded.content_hash,
                    raw_content=excluded.raw_content,
                    cacheable=excluded.cacheable,
                    frame_flags=excluded.frame_flags,
                    degradation=excluded.degradation,
                    first_seen_status=excluded.first_seen_status,
                    first_seen_value=excluded.first_seen_value,
                    first_seen_reason=excluded.first_seen_reason,
                    verdict_status=excluded.verdict_status,
                    verdict_posterior=excluded.verdict_posterior,
                    verdict_mass=excluded.verdict_mass,
                    verdict_raw_count=excluded.verdict_raw_count,
                    verdict_abstained=excluded.verdict_abstained,
                    verdict_abstain_reason=excluded.verdict_abstain_reason
                """,
                self._analysis_row(analysis, now, user_id, content_hash, raw_content),
            )
            self._conn.executemany(
                """
                INSERT INTO claims (
                    analysis_id, id, ordinal, text, context, origin, entities, numerals,
                    dates, negated, check_worthiness, attribution, is_depiction_claim,
                    fact_signature
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                [self._claim_row(analysis.id, i, c) for i, c in enumerate(analysis.claims)],
            )
            self._conn.executemany(
                """
                INSERT INTO evidence (
                    analysis_id, id, ordinal, url, domain, title, passage, asserted_date,
                    attested_first_seen, source_tier, prior_presence, cites_unlocatable_primary,
                    retrieval_score, rerank_score, stance, stance_confidence,
                    from_negation_query, admissible, inadmissible_reason, retrieved_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                [self._evidence_row(analysis.id, i, e) for i, e in enumerate(analysis.evidence)],
            )
            self._conn.executemany(
                """
                INSERT INTO derivation_edges (analysis_id, ordinal, src, dst, relation, confidence)
                VALUES (?,?,?,?,?,?)
                """,
                [
                    (analysis.id, i, e.src, e.dst, e.relation.value, e.confidence)
                    for i, e in enumerate(analysis.edges)
                ],
            )
        return analysis.id

    @staticmethod
    def _analysis_row(
        analysis: Analysis,
        now: datetime,
        user_id: str | None,
        content_hash: str | None,
        raw_content: str | None,
    ) -> tuple[Any, ...]:
        verdict = analysis.verdict
        return (
            analysis.id,
            analysis.input_kind.value,
            analysis.pipeline_version,
            to_iso(analysis.created_at),
            epoch(analysis.created_at),
            to_iso(now),
            epoch(now),
            user_id,
            content_hash,
            raw_content,
            0,
            int(analysis.cacheable),
            _dump(sorted(f.value for f in analysis.frame_flags)),
            _dump(list(analysis.degradation.failures)),
            analysis.first_seen.status.value,
            to_iso(analysis.first_seen.value),
            analysis.first_seen.reason_code,
            verdict.status.value if verdict else None,
            _dump({k.value: v for k, v in verdict.posterior.items()}) if verdict else None,
            verdict.evidence_mass if verdict else None,
            verdict.raw_evidence_count if verdict else None,
            int(verdict.abstained) if verdict else None,
            (verdict.abstain_reason.value if verdict.abstain_reason else None) if verdict else None,
        )

    @staticmethod
    def _claim_row(analysis_id: str, ordinal: int, claim: Claim) -> tuple[Any, ...]:
        attribution = (
            _dump({"speaker": claim.attribution.speaker, "utterance": claim.attribution.utterance})
            if claim.attribution is not None
            else None
        )
        return (
            analysis_id,
            claim.id,
            ordinal,
            claim.text,
            claim.context,
            claim.origin.value,
            _dump(list(claim.entities)),
            _dump(list(claim.numerals)),
            _dump(list(claim.dates)),
            int(claim.negated),
            claim.check_worthiness,
            attribution,
            int(claim.is_depiction_claim),
            claim.signature().key(),
        )

    @staticmethod
    def _evidence_row(analysis_id: str, ordinal: int, item: EvidenceItem) -> tuple[Any, ...]:
        return (
            analysis_id,
            item.id,
            ordinal,
            item.url,
            item.domain,
            item.title,
            item.passage,
            to_iso(item.asserted_date),
            to_iso(item.attested_first_seen),
            item.source_tier.value,
            int(item.prior_presence),
            int(item.cites_unlocatable_primary),
            item.retrieval_score,
            item.rerank_score,
            item.stance.value,
            item.stance_confidence,
            int(item.from_negation_query),
            int(item.admissible),
            item.inadmissible_reason.value if item.inadmissible_reason else None,
            to_iso(item.retrieved_at),
        )

    # -- read --------------------------------------------------------------

    def load(self, analysis_id: str) -> StoredAnalysis | None:
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT * FROM analyses WHERE id=?", (analysis_id,)
                ).fetchone()
                return self._hydrate(row) if row else None
        except sqlite3.Error as exc:
            log.warning("load(%s) failed: %s", analysis_id, exc)
            return None

    def find_by_content_hash(
        self,
        content_hash: str,
        *,
        pipeline_version: str | None = None,
        cacheable_only: bool = True,
    ) -> StoredAnalysis | None:
        """Exact-content cache probe. Newest matching row wins.

        ``pipeline_version`` is part of the key by default in deployment (see
        ``services/config.py``): a threshold change must invalidate results
        computed under the old value, or the cache serves conclusions the
        current system would not reach. It is optional here because the
        evaluation harness deliberately reads across versions.

        Presentation-scoped frame flags are *kept*: an exact content-hash match
        is the same artefact, so its satire marker or screenshot attribution
        still applies.
        """
        sql = "SELECT * FROM analyses WHERE content_hash=?"
        params: list[Any] = [content_hash]
        if pipeline_version is not None:
            sql += " AND pipeline_version=?"
            params.append(pipeline_version)
        if cacheable_only:
            sql += " AND cacheable=1"
        sql += " ORDER BY saved_epoch DESC, rowid DESC LIMIT 1"
        try:
            with self._lock:
                row = self._conn.execute(sql, params).fetchone()
                return self._hydrate(row) if row else None
        except sqlite3.Error as exc:
            log.warning("content-hash lookup failed: %s", exc)
            return None

    def find_by_fact_signature(
        self,
        signature: FactSignature | str,
        *,
        cacheable_only: bool = True,
        strip_presentation_flags: bool = True,
        limit: int = 10,
    ) -> list[StoredAnalysis]:
        """Look up prior analyses of the *same fact*, in any presentation.

        The signature is the exact-match half of the compound cache key:
        entities, numerals, temporal anchor and polarity must all agree, because
        dense retrieval is weakest on precisely those tokens ("1 in 10,000" and
        "1 in 1,000" sit at cosine 0.98 with opposite answers).

        Presentation-scoped flags are stripped by default, and that is the whole
        reason this is a different method from the content-hash probe. A satire
        marker earned by a labelled original does not transfer to a cropped
        repost that carries no marker; inheriting it launders the repost.
        """
        key = signature.key() if isinstance(signature, FactSignature) else signature
        sql = (
            "SELECT a.* FROM analyses a JOIN claims c ON c.analysis_id = a.id "
            "WHERE c.fact_signature = ?"
        )
        params: list[Any] = [key]
        if cacheable_only:
            sql += " AND a.cacheable=1"
        sql += " GROUP BY a.id ORDER BY a.saved_epoch DESC, a.rowid DESC LIMIT ?"
        params.append(limit)
        try:
            with self._lock:
                rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            log.warning("fact-signature lookup failed: %s", exc)
            return []

        out: list[StoredAnalysis] = []
        for row in rows:
            stored = self._hydrate(row)
            if strip_presentation_flags:
                stored.analysis.frame_flags -= PRESENTATION_SCOPED_FLAGS
            out.append(stored)
        return out

    def count(self) -> int:
        try:
            with self._lock:
                return int(self._conn.execute("SELECT COUNT(*) AS n FROM analyses").fetchone()["n"])
        except sqlite3.Error:
            return 0

    # -- hydration ---------------------------------------------------------

    def _hydrate(self, row: sqlite3.Row) -> StoredAnalysis:
        analysis_id = row["id"]
        children = self._children(analysis_id)
        analysis = Analysis(
            id=analysis_id,
            input_kind=_enum(InputKind, row["input_kind"], InputKind.TEXT),
            claims=children.claims,
            evidence=children.evidence,
            edges=children.edges,
            verdict=self._verdict(row),
            frame_flags={
                flag
                for flag in (_opt_enum(FrameFlag, v) for v in _strs(row["frame_flags"]))
                if flag is not None
            },
            degradation=Degradation(failures=[str(f) for f in _load_list(row["degradation"])]),
            first_seen=self._first_seen(row),
            created_at=from_iso(row["created_at"]) or utcnow(),
            pipeline_version=row["pipeline_version"],
        )
        return StoredAnalysis(
            analysis=analysis,
            user_id=row["user_id"],
            content_hash=row["content_hash"],
            raw_content=row["raw_content"],
            raw_purged=_bool(row["raw_purged"]),
            saved_at=from_iso(row["saved_at"]),
        )

    @staticmethod
    def _first_seen(row: sqlite3.Row) -> Signal[datetime]:
        """Decode the three-valued signal, defaulting to unavailable.

        The default is the load-bearing part. An unreadable status must not
        become ``PRESENT`` — that would let a corrupt row assert an image's
        first-seen date, which is the single highest-precision claim this
        system makes and the one users trust most.
        """
        status = _enum(
            SignalStatus, row["first_seen_status"], SignalStatus.ABSENT_UNINFORMATIVE
        )
        if status is not SignalStatus.PRESENT:
            return Signal(status, None, row["first_seen_reason"])
        value = from_iso(row["first_seen_value"])
        if value is None:
            return Signal.unavailable("stored_first_seen_undecodable")
        return Signal(SignalStatus.PRESENT, value, row["first_seen_reason"])

    @staticmethod
    def _verdict(row: sqlite3.Row) -> Verdict | None:
        raw_status = row["verdict_status"]
        if raw_status is None:
            return None
        posterior: dict[EpistemicStatus, float] = {}
        try:
            loaded = json.loads(row["verdict_posterior"] or "{}")
        except (TypeError, ValueError):
            loaded = {}
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                member = _opt_enum(EpistemicStatus, key)
                if member is not None:
                    posterior[member] = float(value)
        abstained = _bool(row["verdict_abstained"])
        reason = _opt_enum(AbstainReason, row["verdict_abstain_reason"])
        if abstained and reason is None:
            # An abstention with no readable reason is treated as our failure,
            # which also makes it uncacheable. The alternative -- inventing a
            # world-shaped reason like "the record is silent" -- would let a
            # storage fault masquerade as an epistemic finding.
            reason = AbstainReason.DEGRADED
        return Verdict(
            status=_enum(
                EpistemicStatus, raw_status, EpistemicStatus.INSUFFICIENT_EVIDENCE
            ),
            posterior=posterior,
            evidence_mass=float(row["verdict_mass"] or 0.0),
            raw_evidence_count=int(row["verdict_raw_count"] or 0),
            abstained=abstained,
            abstain_reason=reason,
        )

    def _children(self, analysis_id: str) -> _Children:
        claims = [
            Claim(
                id=r["id"],
                text=r["text"],
                context=r["context"],
                origin=_enum(ClaimSource, r["origin"], ClaimSource.TEXT),
                entities=_strs(r["entities"]),
                numerals=_strs(r["numerals"]),
                dates=_strs(r["dates"]),
                negated=_bool(r["negated"]),
                check_worthiness=float(r["check_worthiness"]),
                attribution=_attribution(r["attribution"]),
                is_depiction_claim=_bool(r["is_depiction_claim"]),
            )
            for r in self._conn.execute(
                "SELECT * FROM claims WHERE analysis_id=? ORDER BY ordinal", (analysis_id,)
            )
        ]
        evidence = [
            EvidenceItem(
                id=r["id"],
                url=r["url"],
                domain=r["domain"],
                title=r["title"],
                passage=r["passage"],
                asserted_date=from_iso(r["asserted_date"]),
                attested_first_seen=from_iso(r["attested_first_seen"]),
                source_tier=_enum(SourceTier, r["source_tier"], SourceTier.UNKNOWN),
                prior_presence=_bool(r["prior_presence"]),
                cites_unlocatable_primary=_bool(r["cites_unlocatable_primary"]),
                retrieval_score=float(r["retrieval_score"]),
                rerank_score=float(r["rerank_score"]),
                # INSUFFICIENT is the neutral element of the stance fusion: an
                # unreadable stance contributes to neither side.
                stance=_enum(Stance, r["stance"], Stance.INSUFFICIENT),
                stance_confidence=float(r["stance_confidence"]),
                from_negation_query=_bool(r["from_negation_query"]),
                admissible=_bool(r["admissible"]),
                inadmissible_reason=_opt_enum(InadmissibleReason, r["inadmissible_reason"]),
                retrieved_at=from_iso(r["retrieved_at"]) or utcnow(),
            )
            for r in self._conn.execute(
                "SELECT * FROM evidence WHERE analysis_id=? ORDER BY ordinal", (analysis_id,)
            )
        ]
        edges = [
            DerivationEdge(
                src=r["src"],
                dst=r["dst"],
                # An unreadable relation collapses to NEAR_DUPLICATE, which
                # merges the two items into one cluster. Forged edges are a
                # censorship primitive, so the safe direction is the one that
                # lowers evidence mass and pushes towards abstention.
                relation=_enum(
                    DerivationRelation, r["relation"], DerivationRelation.NEAR_DUPLICATE
                ),
                confidence=float(r["confidence"]),
            )
            for r in self._conn.execute(
                "SELECT * FROM derivation_edges WHERE analysis_id=? ORDER BY ordinal",
                (analysis_id,),
            )
        ]
        return _Children(claims=claims, evidence=evidence, edges=edges)

    # -- deletion & retention ---------------------------------------------

    def purge_user(self, user_id: str) -> PurgeReport:
        """``/forget``: remove everything linked to a user. S5.

        Children are deleted explicitly rather than left to ``ON DELETE
        CASCADE``, because the cascade depends on ``PRAGMA foreign_keys`` being
        on for *this* connection. A deletion obligation that silently becomes a
        no-op when a pragma is missed is not one we can claim to honour.
        """
        with self._lock, self._conn:
            ids = tuple(
                r["id"]
                for r in self._conn.execute(
                    "SELECT id FROM analyses WHERE user_id=?", (user_id,)
                )
            )
            if not ids:
                return PurgeReport(user_id=user_id)
            placeholders = ",".join("?" for _ in ids)
            claims = self._conn.execute(
                f"DELETE FROM claims WHERE analysis_id IN ({placeholders})", ids
            ).rowcount
            evidence = self._conn.execute(
                f"DELETE FROM evidence WHERE analysis_id IN ({placeholders})", ids
            ).rowcount
            edges = self._conn.execute(
                f"DELETE FROM derivation_edges WHERE analysis_id IN ({placeholders})", ids
            ).rowcount
            analyses = self._conn.execute(
                "DELETE FROM analyses WHERE user_id=?", (user_id,)
            ).rowcount
        return PurgeReport(
            user_id=user_id,
            analyses=analyses,
            claims=claims,
            evidence=evidence,
            edges=edges,
            analysis_ids=ids,
        )

    def sweep_retention(
        self,
        ttl_seconds: int = DEFAULT_RAW_TTL_SECONDS,
        *,
        now: datetime | None = None,
    ) -> RetentionReport:
        """S4: drop raw submissions past their TTL, keep hash and claims.

        What survives is exactly what the product needs after the fact — the
        content hash for cache and dedup, and the extracted claims for the
        derivation and evaluation work. What goes is the thing we have no
        continuing reason to hold and every reason not to: the user's own copy
        of whatever they forwarded.

        The purge is a flag *and* a NULL. The flag is what stops a later
        re-analysis writing the content back in (see :meth:`save`); without it
        the sweep would be undone by ordinary traffic.
        """
        cutoff = epoch((now or utcnow()) - timedelta(seconds=max(ttl_seconds, 0)))
        with self._lock, self._conn:
            scanned = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM analyses WHERE created_epoch < ?", (cutoff,)
                ).fetchone()["n"]
            )
            freed = int(
                self._conn.execute(
                    "SELECT COALESCE(SUM(LENGTH(raw_content)), 0) AS n FROM analyses "
                    "WHERE created_epoch < ? AND raw_content IS NOT NULL",
                    (cutoff,),
                ).fetchone()["n"]
            )
            purged = self._conn.execute(
                "UPDATE analyses SET raw_content=NULL, raw_purged=1 "
                "WHERE created_epoch < ? AND (raw_content IS NOT NULL OR raw_purged=0)",
                (cutoff,),
            ).rowcount
        return RetentionReport(scanned=scanned, raw_purged=purged, chars_freed=freed)


def _attribution(raw: Any) -> Attribution | None:
    """``X said Y`` is two claims; the envelope must survive storage intact.

    Stored as JSON rather than two columns so that ``Attribution("", "")`` — an
    attributed claim whose speaker could not be resolved — stays distinguishable
    from no attribution at all. Collapsing those two makes an unverified
    attribution look like a direct assertion, which is the error
    ``UNVERIFIED_ATTRIBUTION`` exists to flag.
    """
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        log.warning("undecodable attribution in store: %r", raw)
        return None
    if not isinstance(parsed, dict):
        return None
    return Attribution(
        speaker=str(parsed.get("speaker", "")), utterance=str(parsed.get("utterance", ""))
    )
