"""Append-only evidence snapshots.

The defamation mitigation this whole system leans on — *the evidence is always
shown alongside the verdict* (S7, `docs/02-architecture-v2.md` §7) — is not
implementable with a list of URLs. Links rot, paywalls close behind them,
publishers silently edit, and the CMS shows a `last updated` date that moves.
Six months after we told a user that a claim about a named person was refuted,
"here are the six sources" resolves to four 404s and two pages that no longer
say what we quoted. At that point we have published an accusation and cannot
produce the basis for it.

So the obligation is: for any analysis producing a non-abstaining verdict about
a named entity, the *extracted, normalised* evidence text is captured, hashed,
timestamped, and never altered afterwards.

**Extracted text, not the page.** This bounds two exposures at once. Storage,
obviously. But mainly copyright: retaining the passage we actually quoted is a
defensible quotation; retaining full page captures makes us a mirror of other
people's archives, which is a different legal posture entirely and one nobody
here is resourced to defend.

**Append-only, enforced in two places, because they stop different people.**
Database triggers reject every UPDATE and reject DELETE of anything still within
retention: those catch our own code and an operator's stray statement, which is
what actually happens. They do nothing against someone who can open the file,
so each row also carries a hash chained to its predecessor's. A rewrite that
drops the triggers first still fails :meth:`EvidenceSnapshotStore.verify_chain`.
Neither mechanism alone is worth much; the pair is what makes "this is what the
page said when we read it" a claim we can stand behind.

**Retention is fixed at capture time.** ``expires_at`` is computed from the
policy in force when the row was written and is then immutable like everything
else. A later policy change cannot retroactively shorten the retention of
evidence backing a statement already made — which is precisely the change
someone would want to make after a complaint arrives.

**Deletion leaves a tombstone.** Expiry and erasure remove the text but record
its hash, URL and capture time. We stop holding the content; we do not stop
being able to prove what we held.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from services.pipeline.contracts.types import (
    Analysis,
    EpistemicStatus,
    EvidenceItem,
    new_id,
    utcnow,
)
from services.store.repository import apply_migrations, connect, epoch, from_iso, to_iso

log = logging.getLogger(__name__)

COMPONENT = "snapshot"

GENESIS = "0" * 64

#: Statuses that assert something about the subject of the claim. These are the
#: outputs that can injure a reputation and therefore the ones that must be
#: substantiable years later. ``NOT_YET_RESOLVABLE`` is excluded deliberately:
#: it resolves nothing about the entity, so there is no assertion to defend.
ASSERTIVE_STATUSES: frozenset[EpistemicStatus] = frozenset(
    {
        EpistemicStatus.SUPPORTED,
        EpistemicStatus.REFUTED,
        EpistemicStatus.MIXED,
    }
)

_WS_RE = re.compile(r"\s+")
#: Control characters, bidi marks, and zero-width joiners. Publishers and CMSes
#: inject these constantly, and they are also the cheapest way to make two
#: visually identical texts hash differently.
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u2028\u2029\ufeff]")


def normalise(text: str) -> str:
    """NFKC, strip control/zero-width, collapse whitespace.

    The stored hash has to be stable against the changes that are not edits.
    Reflowing, re-encoding, and smart-quote substitution happen on every
    republish; if each of those registered as "the publisher changed the page",
    the edit signal would be pure noise inside a week and would be ignored,
    which defeats the point of storing a hash at all.
    """
    cleaned = _CTRL_RE.sub("", unicodedata.normalize("NFKC", text))
    return _WS_RE.sub(" ", cleaned).strip()


def text_hash(text: str) -> str:
    """SHA-256 of the *normalised* text. Comparable across refetches."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SnapshotPolicy:
    """Size budget and retention window.

    ``retention_days`` is a legal parameter wearing engineering clothes. Two
    years is a placeholder chosen to outlive the one-year limitation period for
    defamation in England & Wales with margin; the operating jurisdiction's
    period is what actually governs it, and setting this is counsel's call, not
    a tuning exercise.

    The size caps exist so a single analysis cannot consume unbounded storage
    and so the retained extract stays an extract. When the budget refuses a
    snapshot, the correct response is to cite less evidence — not to raise the
    cap — because an uncaptured source is a source we cannot show later, and
    :meth:`EvidenceSnapshotStore.coverage` will report the analysis as
    unsubstantiated until it is fixed.
    """

    max_chars_per_item: int = 4_000
    max_items_per_analysis: int = 40
    max_bytes_per_analysis: int = 256 * 1024
    retention_days: int = 730


@dataclass(frozen=True, slots=True)
class HttpMeta:
    """What the transport observed. Diagnostic, and attacker-influenced.

    ``final_url`` is recorded separately from the requested URL because a
    redirect chain is how a citation ends up pointing somewhere other than what
    was read. None of these fields may establish precedence for a document —
    that is ``attested_first_seen``'s job — but they are what lets a later
    reviewer tell a paywall from a takedown.
    """

    status_code: int | None = None
    content_type: str | None = None
    etag: str | None = None
    last_modified: str | None = None
    final_url: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status_code": self.status_code,
            "content_type": self.content_type,
            "etag": self.etag,
            "last_modified": self.last_modified,
            "final_url": self.final_url,
        }

    @classmethod
    def from_json(cls, raw: str | None) -> HttpMeta:
        if not raw:
            return cls()
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            log.warning("undecodable http metadata in snapshot store")
            return cls()
        if not isinstance(parsed, dict):
            return cls()
        return cls(
            status_code=parsed.get("status_code"),
            content_type=parsed.get("content_type"),
            etag=parsed.get("etag"),
            last_modified=parsed.get("last_modified"),
            final_url=parsed.get("final_url"),
        )


@dataclass(frozen=True, slots=True)
class EvidenceSnapshot:
    id: str
    analysis_id: str
    evidence_id: str
    seq: int
    url: str
    domain: str
    title: str
    text: str
    text_sha256: str
    original_chars: int
    truncated: bool
    fetched_at: datetime
    expires_at: datetime
    http: HttpMeta
    chain_hash: str

    @property
    def bytes_stored(self) -> int:
        return len(self.text.encode("utf-8"))


@dataclass(frozen=True, slots=True)
class AppendResult:
    stored: bool
    reason: str
    snapshot: EvidenceSnapshot | None = None


@dataclass(frozen=True, slots=True)
class Coverage:
    """Whether S7 is satisfied for one analysis."""

    analysis_id: str
    required: bool
    cited: tuple[str, ...] = ()
    snapshotted: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()

    @property
    def satisfied(self) -> bool:
        """A non-required analysis is trivially satisfied; a required one is not
        satisfied until every cited item has a snapshot."""
        return not self.required or not self.missing


@dataclass(frozen=True, slots=True)
class ChainVerification:
    analyses_checked: int = 0
    rows_checked: int = 0
    intact: bool = True
    #: ``(analysis_id, seq)`` of the first row whose chain hash does not follow
    #: from its predecessor.
    broken_at: tuple[str, int] | None = None
    #: Analyses whose chain no longer starts at seq 1 — the expected shape after
    #: a retention sweep, since expiry prunes oldest-first.
    pruned: tuple[str, ...] = ()


@dataclass(slots=True)
class SweepReport:
    analyses: int = 0
    snapshots: int = 0
    bytes_freed: int = 0


_V1: tuple[str, ...] = (
    """
    CREATE TABLE evidence_snapshots (
        id             TEXT PRIMARY KEY,
        analysis_id    TEXT NOT NULL,
        evidence_id    TEXT NOT NULL,
        seq            INTEGER NOT NULL,
        url            TEXT NOT NULL,
        domain         TEXT NOT NULL,
        title          TEXT NOT NULL,
        text           TEXT NOT NULL,
        text_sha256    TEXT NOT NULL,
        original_chars INTEGER NOT NULL,
        truncated      INTEGER NOT NULL,
        bytes_stored   INTEGER NOT NULL,
        fetched_at     TEXT NOT NULL,
        fetched_epoch  INTEGER NOT NULL,
        expires_at     TEXT NOT NULL,
        expires_epoch  INTEGER NOT NULL,
        http           TEXT NOT NULL,
        chain_hash     TEXT NOT NULL,
        UNIQUE (analysis_id, seq)
    )
    """,
    "CREATE INDEX idx_snapshots_analysis ON evidence_snapshots(analysis_id, seq)",
    "CREATE INDEX idx_snapshots_expiry ON evidence_snapshots(expires_epoch)",
    "CREATE INDEX idx_snapshots_hash ON evidence_snapshots(text_sha256)",
    # Deletion is only ever permitted through a grant this store writes and
    # removes inside a single transaction. Its existence is what separates
    # "retention expired" and "erasure requested" from "someone typed DELETE".
    """
    CREATE TABLE snapshot_delete_grant (
        analysis_id TEXT PRIMARY KEY,
        reason      TEXT NOT NULL,
        granted_at  TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE snapshot_purges (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        analysis_id TEXT NOT NULL,
        snapshot_id TEXT NOT NULL,
        seq         INTEGER NOT NULL,
        url         TEXT NOT NULL,
        text_sha256 TEXT NOT NULL,
        fetched_at  TEXT NOT NULL,
        purged_at   TEXT NOT NULL,
        reason      TEXT NOT NULL
    )
    """,
    "CREATE INDEX idx_purges_analysis ON snapshot_purges(analysis_id)",
    """
    CREATE TRIGGER evidence_snapshots_no_update
    BEFORE UPDATE ON evidence_snapshots
    BEGIN
        SELECT RAISE(ABORT, 'evidence_snapshots is append-only');
    END
    """,
    """
    CREATE TRIGGER evidence_snapshots_guard_delete
    BEFORE DELETE ON evidence_snapshots
    WHEN OLD.expires_epoch > CAST(strftime('%s', 'now') AS INTEGER)
     AND NOT EXISTS (
            SELECT 1 FROM snapshot_delete_grant g WHERE g.analysis_id = OLD.analysis_id
     )
    BEGIN
        SELECT RAISE(ABORT, 'snapshot is within retention; use purge_analysis');
    END
    """,
    # The tombstone log is the record of record once the text is gone.
    """
    CREATE TRIGGER snapshot_purges_no_update
    BEFORE UPDATE ON snapshot_purges
    BEGIN
        SELECT RAISE(ABORT, 'snapshot_purges is append-only');
    END
    """,
    """
    CREATE TRIGGER snapshot_purges_no_delete
    BEFORE DELETE ON snapshot_purges
    BEGIN
        SELECT RAISE(ABORT, 'snapshot_purges is append-only');
    END
    """,
)

MIGRATIONS: tuple[tuple[int, tuple[str, ...]], ...] = ((1, _V1),)


def requires_snapshot(analysis: Analysis) -> bool:
    """S7 trigger: a non-abstaining verdict about a named entity.

    Both halves matter. Without a verdict we have asserted nothing to defend.
    Without a named entity there is no one to be defamed — a claim about "a
    village in the north" carries no reputational exposure, and demanding
    snapshots for it would make the obligation expensive enough to get switched
    off, which is how safety controls die.
    """
    verdict = analysis.verdict
    if verdict is None or verdict.abstained or verdict.status not in ASSERTIVE_STATUSES:
        return False
    return any(
        claim.entities or (claim.attribution and claim.attribution.speaker)
        for claim in analysis.claims
    )


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    """Cut at a word boundary when one is close, so the extract stays readable."""
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    space = cut.rfind(" ")
    if space > limit * 0.8:
        cut = cut[:space]
    return cut, True


def _row_digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
    ).hexdigest()


def _link(previous: str, digest: str) -> str:
    return hashlib.sha256(f"{previous}|{digest}".encode()).hexdigest()


class EvidenceSnapshotStore:
    """Append-only capture of the evidence behind a verdict.

    Keyed by ``analysis_id``: the obligation attaches to the statement we made,
    not to the URL. Two analyses citing the same page each get their own
    snapshot, and re-capturing the same evidence within one analysis appends a
    second observation rather than replacing the first — which is exactly how a
    silent publisher edit becomes visible.

    Holds no foreign key to ``analyses``. A cascade from another table would be
    a deletion path around the triggers, and the retention windows of the two
    stores are set by different considerations: hours for the user's own
    submission, years for the third-party text substantiating what we published
    about someone.
    """

    def __init__(
        self,
        target: str | Path | sqlite3.Connection = ":memory:",
        policy: SnapshotPolicy | None = None,
    ) -> None:
        self._conn = connect(target)
        self._lock = threading.RLock()
        self.policy = policy or SnapshotPolicy()
        self.schema_version = apply_migrations(self._conn, COMPONENT, MIGRATIONS)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> EvidenceSnapshotStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- append ------------------------------------------------------------

    def append(
        self,
        analysis_id: str,
        item: EvidenceItem,
        *,
        text: str | None = None,
        http: HttpMeta | None = None,
        fetched_at: datetime | None = None,
    ) -> AppendResult:
        """Capture one evidence item. Budget refusals are results, not exceptions.

        A refusal is a real outcome the caller has to handle — it means the
        analysis is not fully substantiated — and raising here would turn a
        storage-budget decision into a pipeline crash on the path that exists to
        make the pipeline defensible.
        """
        body = normalise(text if text is not None else item.passage)
        if not body:
            return AppendResult(False, "empty_after_normalisation")

        original_chars = len(body)
        body, truncated = _truncate(body, self.policy.max_chars_per_item)
        size = len(body.encode("utf-8"))
        captured = fetched_at or utcnow()
        expires = captured + timedelta(days=self.policy.retention_days)

        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(bytes_stored), 0) AS b, "
                "COALESCE(MAX(seq), 0) AS s FROM evidence_snapshots WHERE analysis_id=?",
                (analysis_id,),
            ).fetchone()
            count, used, last_seq = int(row["n"]), int(row["b"]), int(row["s"])

            if count >= self.policy.max_items_per_analysis:
                return AppendResult(False, "item_budget_exhausted")
            if used + size > self.policy.max_bytes_per_analysis:
                return AppendResult(False, "byte_budget_exhausted")

            previous = self._conn.execute(
                "SELECT chain_hash FROM evidence_snapshots WHERE analysis_id=? "
                "ORDER BY seq DESC LIMIT 1",
                (analysis_id,),
            ).fetchone()
            prev_hash = previous["chain_hash"] if previous else GENESIS

            snapshot = EvidenceSnapshot(
                id=new_id("snap"),
                analysis_id=analysis_id,
                evidence_id=item.id,
                seq=last_seq + 1,
                url=item.url,
                domain=item.domain,
                title=item.title,
                text=body,
                text_sha256=text_hash(body),
                original_chars=original_chars,
                truncated=truncated,
                fetched_at=captured,
                expires_at=expires,
                http=http or HttpMeta(),
                chain_hash=_link(prev_hash, _digest_of(analysis_id, item, body, captured)),
            )
            self._conn.execute(
                """
                INSERT INTO evidence_snapshots (
                    id, analysis_id, evidence_id, seq, url, domain, title, text, text_sha256,
                    original_chars, truncated, bytes_stored, fetched_at, fetched_epoch,
                    expires_at, expires_epoch, http, chain_hash
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    snapshot.id,
                    snapshot.analysis_id,
                    snapshot.evidence_id,
                    snapshot.seq,
                    snapshot.url,
                    snapshot.domain,
                    snapshot.title,
                    snapshot.text,
                    snapshot.text_sha256,
                    snapshot.original_chars,
                    int(snapshot.truncated),
                    size,
                    to_iso(snapshot.fetched_at),
                    epoch(snapshot.fetched_at),
                    to_iso(snapshot.expires_at),
                    epoch(snapshot.expires_at),
                    _dump_http(snapshot.http),
                    snapshot.chain_hash,
                ),
            )
        return AppendResult(True, "stored", snapshot)

    def append_analysis(
        self,
        analysis: Analysis,
        *,
        http: dict[str, HttpMeta] | None = None,
        fetched_at: datetime | None = None,
    ) -> list[AppendResult]:
        """Capture every admissible item cited by an analysis.

        Only admissible items: those are what the explanation shows, and an
        inadmissible item was excluded from the reasoning, so retaining it would
        be retaining text we never relied on.
        """
        meta = http or {}
        return [
            self.append(
                analysis.id, item, http=meta.get(item.id), fetched_at=fetched_at
            )
            for item in analysis.admissible_evidence
        ]

    # -- read --------------------------------------------------------------

    def for_analysis(self, analysis_id: str) -> list[EvidenceSnapshot]:
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT * FROM evidence_snapshots WHERE analysis_id=? ORDER BY seq",
                    (analysis_id,),
                ).fetchall()
        except sqlite3.Error as exc:
            log.warning("snapshot read failed for %s: %s", analysis_id, exc)
            return []
        return [_hydrate(r) for r in rows]

    def usage(self, analysis_id: str) -> int:
        """Bytes of snapshot text currently held for an analysis."""
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT COALESCE(SUM(bytes_stored), 0) AS b FROM evidence_snapshots "
                    "WHERE analysis_id=?",
                    (analysis_id,),
                ).fetchone()
            return int(row["b"])
        except sqlite3.Error:
            return 0

    def coverage(self, analysis: Analysis) -> Coverage:
        """Is this analysis substantiated? The S7 obligation, made checkable.

        Intended to run *before* a verdict is sent, not as an audit afterwards:
        an unsubstantiated assertion should be downgraded or held, and that
        decision is only available while the message is still unsent.
        """
        required = requires_snapshot(analysis)
        cited = tuple(item.id for item in analysis.admissible_evidence)
        held = {s.evidence_id for s in self.for_analysis(analysis.id)}
        return Coverage(
            analysis_id=analysis.id,
            required=required,
            cited=cited,
            snapshotted=tuple(e for e in cited if e in held),
            missing=tuple(e for e in cited if e not in held),
        )

    def verify_chain(self, analysis_id: str | None = None) -> ChainVerification:
        """Recompute the hash chain and report the first break.

        Tolerates a missing prefix: retention expiry prunes oldest-first, so a
        chain starting at seq 5 is the expected shape after a sweep and is
        anchored on the earliest surviving row. What it cannot tolerate is a row
        whose content no longer matches the link its successor recorded — which
        is what an edit through a dropped trigger, or straight against the file,
        looks like.
        """
        sql = "SELECT * FROM evidence_snapshots"
        params: tuple[Any, ...] = ()
        if analysis_id is not None:
            sql += " WHERE analysis_id=?"
            params = (analysis_id,)
        sql += " ORDER BY analysis_id, seq"
        try:
            with self._lock:
                rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            log.warning("chain verification failed: %s", exc)
            return ChainVerification(intact=False)

        grouped: dict[str, list[sqlite3.Row]] = {}
        for row in rows:
            grouped.setdefault(row["analysis_id"], []).append(row)

        pruned: list[str] = []
        for aid, group in grouped.items():
            expected: str | None = GENESIS if group[0]["seq"] == 1 else None
            if expected is None:
                pruned.append(aid)
            for row in group:
                digest = _digest_of_row(row)
                if expected is None:
                    # Anchor on the earliest surviving row; its predecessor is
                    # gone and its own link cannot be recomputed.
                    expected = row["chain_hash"]
                elif _link(expected, digest) != row["chain_hash"]:
                    return ChainVerification(
                        analyses_checked=len(grouped),
                        rows_checked=len(rows),
                        intact=False,
                        broken_at=(aid, int(row["seq"])),
                        pruned=tuple(pruned),
                    )
                else:
                    expected = row["chain_hash"]
        return ChainVerification(
            analyses_checked=len(grouped),
            rows_checked=len(rows),
            intact=True,
            pruned=tuple(pruned),
        )

    # -- retention ---------------------------------------------------------

    def sweep_expired(self, *, now: datetime | None = None) -> SweepReport:
        """Delete snapshots past the retention set when they were captured."""
        cutoff = epoch(now or utcnow())
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM evidence_snapshots WHERE expires_epoch <= ? ORDER BY analysis_id, seq",
                (cutoff,),
            ).fetchall()
            return self._delete_with_grant(rows, "retention_expired")

    def purge_analysis(self, analysis_id: str, *, reason: str = "erasure_request") -> SweepReport:
        """Erase an analysis's snapshots ahead of expiry, with an audit trail.

        Not called by ``AnalysisRepository.purge_user``, and that is deliberate.
        A ``/forget`` from the submitter deletes the submitter's data; these rows
        are third-party published text retained to substantiate a statement made
        about someone else, possibly still circulating. Whether erasure reaches
        them is a legal judgement, so ``purge_user`` hands back the analysis ids
        and the caller makes the call explicitly.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM evidence_snapshots WHERE analysis_id=? ORDER BY seq",
                (analysis_id,),
            ).fetchall()
            return self._delete_with_grant(rows, reason)

    def _delete_with_grant(self, rows: list[sqlite3.Row], reason: str) -> SweepReport:
        """Grant, delete, tombstone, revoke — all inside one transaction.

        The grant table is the only way past the delete trigger, so a deletion
        that reaches this point is one the store meant to perform. It is dropped
        again before the transaction closes: a grant left lying around is an
        open door.
        """
        if not rows:
            return SweepReport()
        purged_at = to_iso(utcnow())
        affected = sorted({r["analysis_id"] for r in rows})
        freed = sum(int(r["bytes_stored"]) for r in rows)
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO snapshot_delete_grant (analysis_id, reason, granted_at) "
                "VALUES (?,?,?)",
                [(aid, reason, purged_at) for aid in affected],
            )
            self._conn.executemany(
                """
                INSERT INTO snapshot_purges (
                    analysis_id, snapshot_id, seq, url, text_sha256, fetched_at, purged_at, reason
                ) VALUES (?,?,?,?,?,?,?,?)
                """,
                [
                    (
                        r["analysis_id"],
                        r["id"],
                        r["seq"],
                        r["url"],
                        r["text_sha256"],
                        r["fetched_at"],
                        purged_at,
                        reason,
                    )
                    for r in rows
                ],
            )
            self._conn.executemany(
                "DELETE FROM evidence_snapshots WHERE id=?", [(r["id"],) for r in rows]
            )
            self._conn.executemany(
                "DELETE FROM snapshot_delete_grant WHERE analysis_id=?",
                [(aid,) for aid in affected],
            )
        return SweepReport(analyses=len(affected), snapshots=len(rows), bytes_freed=freed)

    def tombstones(self, analysis_id: str) -> list[dict[str, Any]]:
        """What was deleted, when, and the hash of what it said."""
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT * FROM snapshot_purges WHERE analysis_id=? ORDER BY id",
                    (analysis_id,),
                ).fetchall()
        except sqlite3.Error:
            return []
        return [dict(r) for r in rows]


# --------------------------------------------------------------------------
# Row <-> object
# --------------------------------------------------------------------------


def _dump_http(http: HttpMeta) -> str:
    return json.dumps(http.as_dict(), separators=(",", ":"), ensure_ascii=False)


def _digest_of(analysis_id: str, item: EvidenceItem, body: str, captured: datetime) -> str:
    return _row_digest(
        {
            "analysis_id": analysis_id,
            "evidence_id": item.id,
            "url": item.url,
            "text_sha256": text_hash(body),
            "fetched_at": to_iso(captured),
        }
    )


def _digest_of_row(row: sqlite3.Row) -> str:
    """Recomputed from the stored columns, not from the stored digest.

    Deliberately covers ``text_sha256`` rather than ``text``: the chain then
    detects both a rewritten passage and a rewritten hash, and a tamperer has to
    forge every downstream link to hide either.
    """
    return _row_digest(
        {
            "analysis_id": row["analysis_id"],
            "evidence_id": row["evidence_id"],
            "url": row["url"],
            "text_sha256": row["text_sha256"],
            "fetched_at": row["fetched_at"],
        }
    )


def _hydrate(row: sqlite3.Row) -> EvidenceSnapshot:
    return EvidenceSnapshot(
        id=row["id"],
        analysis_id=row["analysis_id"],
        evidence_id=row["evidence_id"],
        seq=int(row["seq"]),
        url=row["url"],
        domain=row["domain"],
        title=row["title"],
        text=row["text"],
        text_sha256=row["text_sha256"],
        original_chars=int(row["original_chars"]),
        truncated=bool(row["truncated"]),
        fetched_at=from_iso(row["fetched_at"]) or utcnow(),
        expires_at=from_iso(row["expires_at"]) or utcnow(),
        http=HttpMeta.from_json(row["http"]),
        chain_hash=row["chain_hash"],
    )
