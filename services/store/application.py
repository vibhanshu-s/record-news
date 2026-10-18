"""Durable owner-scoped history, credentials, quotas and job state.

SQLite WAL is suitable for the documented single-node deployment. Each operation
uses a short transaction; no model or network call holds the database lock.
Tokens are stored as SHA-256 digests and revealed only by their creation command.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from services.store.database import Database


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class ApplicationStore:
    def __init__(self, path: str | Path):
        if str(path) != ":memory:" and not str(path).startswith(("postgres://", "postgresql://")):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = Database(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=15000")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS app_keys (
                id TEXT PRIMARY KEY, digest TEXT UNIQUE NOT NULL, label TEXT NOT NULL,
                created REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS app_results (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, created REAL NOT NULL,
                title TEXT NOT NULL, language TEXT NOT NULL, payload TEXT NOT NULL,
                evidence TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS app_owner_results ON app_results(owner,created DESC);
            CREATE TABLE IF NOT EXISTS app_jobs (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, state TEXT NOT NULL,
                created REAL NOT NULL, updated REAL NOT NULL, request TEXT NOT NULL,
                result_id TEXT, error TEXT, result_payload TEXT
            );
            CREATE INDEX IF NOT EXISTS app_owner_jobs ON app_jobs(owner,created DESC);
            CREATE TABLE IF NOT EXISTS app_messages (
                id INTEGER PRIMARY KEY, analysis_id TEXT NOT NULL, owner TEXT NOT NULL,
                created REAL NOT NULL, question TEXT NOT NULL, payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS app_quota (
                owner TEXT NOT NULL, window INTEGER NOT NULL, hits INTEGER NOT NULL,
                PRIMARY KEY(owner,window)
            );
        """)
        if self.db.dialect == "postgres":
            self.db.execute("ALTER TABLE app_jobs ADD COLUMN IF NOT EXISTS result_payload TEXT")
        elif "result_payload" not in {
            row["name"] for row in self.db.execute("PRAGMA table_info(app_jobs)")
        }:
            self.db.execute("ALTER TABLE app_jobs ADD COLUMN result_payload TEXT")

    def close(self):
        self.db.close()

    def create_key(self, label: str) -> dict:
        token = "record_" + secrets.token_urlsafe(32)
        key_id = "key_" + secrets.token_hex(12)
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO app_keys(id,digest,label,created) VALUES(?,?,?,?)",
                (key_id, token_digest(token), label[:100], time.time()),
            )
        return {"id": key_id, "key": token, "label": label[:100]}

    def authenticate(self, token: str) -> str | None:
        if not token:
            return None
        with self.lock:
            row = self.db.execute(
                "SELECT id FROM app_keys WHERE digest=? AND revoked=0", (token_digest(token),)
            ).fetchone()
        return row[0] if row else None

    def list_keys(self) -> list[dict]:
        with self.lock:
            return [
                dict(row)
                for row in self.db.execute(
                    "SELECT id,label,created,revoked FROM app_keys ORDER BY created DESC"
                )
            ]

    def revoke_key(self, key_id: str) -> bool:
        with self.lock, self.db:
            return (
                self.db.execute("UPDATE app_keys SET revoked=1 WHERE id=?", (key_id,)).rowcount > 0
            )

    def allow(self, owner: str, limit: int, now: float | None = None) -> bool:
        window = int((now or time.time()) // 60)
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO app_quota VALUES(?,?,1) ON CONFLICT(owner,window) DO UPDATE SET hits=app_quota.hits+1",
                (owner, window),
            )
            hits = self.db.execute(
                "SELECT hits FROM app_quota WHERE owner=? AND window=?", (owner, window)
            ).fetchone()[0]
            self.db.execute("DELETE FROM app_quota WHERE window<?", (window - 2,))
        return hits <= limit

    def save_result(self, owner: str, payload: dict, evidence: dict) -> None:
        title = next(iter(payload.get("claims", [])), {}).get("text", "News context")
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO app_results VALUES(?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload,evidence=excluded.evidence",
                (
                    payload["id"],
                    owner,
                    time.time(),
                    title[:180],
                    payload["language"],
                    json.dumps(payload, ensure_ascii=False),
                    json.dumps(evidence, ensure_ascii=False),
                ),
            )

    def result(self, owner: str, result_id: str, *, evidence: bool = False) -> dict | None:
        with self.lock:
            row = self.db.execute(
                "SELECT payload,evidence FROM app_results WHERE owner=? AND id=?",
                (owner, result_id),
            ).fetchone()
        return json.loads(row[1 if evidence else 0]) if row else None

    def history(self, owner: str, limit: int = 30, before: float | None = None) -> list[dict]:
        with self.lock:
            return [
                dict(row)
                for row in self.db.execute(
                    "SELECT id,title,language,created FROM app_results WHERE owner=? AND created<? ORDER BY created DESC LIMIT ?",
                    (owner, before or time.time() + 1, min(limit, 100)),
                )
            ]

    def delete_result(self, owner: str, result_id: str) -> bool:
        with self.lock, self.db:
            self.db.execute(
                "DELETE FROM app_messages WHERE owner=? AND analysis_id=?", (owner, result_id)
            )
            self.db.execute(
                "DELETE FROM app_jobs WHERE owner=? AND result_id=?", (owner, result_id)
            )
            return (
                self.db.execute(
                    "DELETE FROM app_results WHERE owner=? AND id=?", (owner, result_id)
                ).rowcount
                > 0
            )

    def erase_owner(self, owner: str) -> dict:
        with self.lock, self.db:
            counts = {}
            for table in ("app_results", "app_jobs", "app_messages"):
                counts[table.removeprefix("app_")] = self.db.execute(
                    f"DELETE FROM {table} WHERE owner=?", (owner,)
                ).rowcount
        return counts

    def add_message(self, owner: str, result_id: str, question: str, payload: dict):
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO app_messages(analysis_id,owner,created,question,payload) VALUES(?,?,?,?,?)",
                (result_id, owner, time.time(), question, json.dumps(payload, ensure_ascii=False)),
            )

    def messages(self, owner: str, result_id: str) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT created,question,payload FROM app_messages WHERE owner=? AND analysis_id=? ORDER BY id LIMIT 100",
                (owner, result_id),
            ).fetchall()
        return [
            {"created": row[0], "question": row[1], "answer": json.loads(row[2])} for row in rows
        ]

    def create_job(self, owner: str, request: dict, max_pending: int) -> str | None:
        job_id, now = "job_" + secrets.token_hex(12), time.time()
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.dialect == "postgres":
                self.db.execute("SELECT pg_advisory_xact_lock(72914002)")
            pending = self.db.execute(
                "SELECT count(*) FROM app_jobs WHERE state IN ('queued','running')"
            ).fetchone()[0]
            if pending >= max_pending:
                return None
            self.db.execute(
                "INSERT INTO app_jobs(id,owner,state,created,updated,request,result_id) VALUES(?,?,?,?,?,?,?)",
                (
                    job_id,
                    owner,
                    "queued",
                    now,
                    now,
                    json.dumps(request, ensure_ascii=False),
                    request.get("analysis_id"),
                ),
            )
        return job_id

    def job(self, owner: str, job_id: str) -> dict | None:
        with self.lock:
            row = self.db.execute(
                "SELECT id,state,created,updated,result_id,error,result_payload FROM app_jobs WHERE owner=? AND id=?",
                (owner, job_id),
            ).fetchone()
        if not row:
            return None
        result = dict(row)
        payload = result.pop("result_payload")
        if payload:
            result["result"] = json.loads(payload)
        return result

    def complete_job(self, owner: str, job_id: str, payload: dict, result_id: str | None = None):
        with self.lock, self.db:
            self.db.execute(
                "UPDATE app_jobs SET state='completed',updated=?,result_id=?,request='{}',result_payload=? WHERE owner=? AND id=?",
                (time.time(), result_id, json.dumps(payload, ensure_ascii=False), owner, job_id),
            )

    def delete_job(self, owner: str, job_id: str) -> bool:
        with self.lock, self.db:
            return (
                self.db.execute(
                    "DELETE FROM app_jobs WHERE owner=? AND id=?", (owner, job_id)
                ).rowcount
                > 0
            )

    def update_job(
        self,
        owner: str,
        job_id: str,
        state: str,
        result_id: str | None = None,
        error: str | None = None,
    ):
        with self.lock, self.db:
            self.db.execute(
                "UPDATE app_jobs SET state=?,updated=?,result_id=?,error=?,request='{}' WHERE owner=? AND id=?",
                (state, time.time(), result_id, error, owner, job_id),
            )

    def recover_jobs(self):
        with self.lock, self.db:
            self.db.execute(
                "UPDATE app_jobs SET state='failed',error='server_restarted',request='{}',updated=? WHERE state IN ('queued','running')",
                (time.time(),),
            )

    def prune(self, days: int) -> dict[str, Any]:
        cutoff = time.time() - days * 86400
        with self.lock, self.db:
            self.db.execute("DELETE FROM app_messages WHERE created<?", (cutoff,))
            self.db.execute("DELETE FROM app_jobs WHERE created<?", (cutoff,))
            removed = self.db.execute("DELETE FROM app_results WHERE created<?", (cutoff,)).rowcount
        return {"removed": removed, "retention_days": days}

    def backup(self, destination: str | Path):
        with self.lock, sqlite3.connect(str(destination)) as target:
            self.db.backup(target)
