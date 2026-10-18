"""Persistent multilingual passage retrieval with optional dense reranking.

Unicode letters, marks and decimal digits stay together, including Indic vowel
signs. Character trigrams complement word matching. Neither lexical matching
nor the optional encoder establishes whether a source is correct.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from services.store.database import Database

_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "from",
        "with",
        "and",
        "or",
        "this",
        "that",
        "it",
        "does",
        "do",
        "did",
        "what",
        "how",
        "why",
        "when",
        "where",
        "about",
    ]
)


def tokens(text: str) -> list[str]:
    words, current = [], []
    for char in unicodedata.normalize("NFKC", text).casefold():
        if unicodedata.category(char)[0] in "LMN":
            current.append(char)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def features(text: str) -> Counter:
    words = [word for word in tokens(text) if word not in _STOP]
    result = Counter(f"w:{word}" for word in words)
    for word in words:
        if len(word) >= 4:
            result.update(f"c:{word[i : i + 3]}" for i in range(len(word) - 2))
    return result


def chunk_text(text: str, size: int = 1100, overlap: int = 180) -> list[str]:
    text = text.strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


@dataclass(frozen=True)
class Passage:
    id: str
    document_id: str
    url: str
    title: str
    text: str
    language: str
    score: float = 0.0
    source_kind: str = "indexed"
    fetched_at: str | None = None
    content_hash: str = ""


class EvidenceIndex:
    def __init__(self, path: str | Path = ":memory:", encoder=None) -> None:
        if str(path) != ":memory:" and not str(path).startswith(("postgres://", "postgresql://")):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = Database(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=15000")
        self.lock = threading.RLock()
        self.encoder = encoder
        self._vectors: dict[str, object] = {}
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS rag_documents (
                id TEXT PRIMARY KEY, url TEXT UNIQUE NOT NULL, title TEXT NOT NULL,
                text TEXT NOT NULL, language TEXT NOT NULL,
                indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS rag_chunks (
                id TEXT PRIMARY KEY, document_id TEXT NOT NULL, text TEXT NOT NULL,
                features TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS rag_document_chunks ON rag_chunks(document_id);
        """)
        if self.db.dialect == "postgres":
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS rag_fts(id TEXT PRIMARY KEY, terms TEXT NOT NULL, search_vector tsvector GENERATED ALWAYS AS (to_tsvector('simple', terms)) STORED)"
            )
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS rag_fts_gin ON rag_fts USING GIN(search_vector)"
            )
        else:
            self.db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS rag_fts USING fts5(id UNINDEXED, terms)"
            )
        if (
            self.db.execute("SELECT count(*) FROM rag_fts").fetchone()[0]
            != self.db.execute("SELECT count(*) FROM rag_chunks").fetchone()[0]
        ):
            with self.db:
                self.db.execute("DELETE FROM rag_fts")
                for row in self.db.execute("SELECT id,features FROM rag_chunks").fetchall():
                    self.db.execute(
                        "INSERT INTO rag_fts(id,terms) VALUES(?,?)",
                        (row["id"], _index_terms(json.loads(row["features"]))),
                    )

    def close(self) -> None:
        self.db.close()

    def stats(self) -> dict:
        with self.lock:
            return {
                "documents": self.db.execute("SELECT count(*) FROM rag_documents").fetchone()[0],
                "chunks": self.db.execute("SELECT count(*) FROM rag_chunks").fetchone()[0],
                "retrieval": "hybrid" if self.encoder is not None else "unicode_lexical",
                "index": "postgres_gin" if self.db.dialect == "postgres" else "sqlite_fts5",
            }

    def upsert(self, *, url: str, title: str, text: str, language: str = "en") -> str:
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            raise ValueError("evidence needs an http(s) source URL without credentials")
        if not text.strip() or len(text) > 200_000:
            raise ValueError("evidence text must contain 1 to 200000 characters")
        doc_id = "doc_" + hashlib.sha256(url.encode()).hexdigest()[:24]
        chunks = chunk_text(text)
        with self.lock, self.db:
            existing = self.db.execute(
                "SELECT count(*) FROM rag_chunks WHERE document_id=?", (doc_id,)
            ).fetchone()[0]
            total = self.db.execute("SELECT count(*) FROM rag_chunks").fetchone()[0]
            capacity = 10000 if self.encoder is not None else 100000
            if total - existing + len(chunks) > capacity:
                raise ValueError(
                    f"index capacity is {capacity} chunks; configure a scalable retrieval backend"
                )
            self.db.execute(
                "DELETE FROM rag_fts WHERE id IN (SELECT id FROM rag_chunks WHERE document_id=?)",
                (doc_id,),
            )
            self.db.execute("DELETE FROM rag_chunks WHERE document_id=?", (doc_id,))
            self.db.execute(
                "INSERT INTO rag_documents(id,url,title,text,language) VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET title=excluded.title,text=excluded.text,language=excluded.language,indexed_at=CAST(CURRENT_TIMESTAMP AS TEXT)",
                (doc_id, url, title[:500], text, language),
            )
            for number, passage in enumerate(chunks):
                chunk_id = f"{doc_id}_{number}_{hashlib.sha256(passage.encode()).hexdigest()[:12]}"
                self._vectors.pop(chunk_id, None)
                self.db.execute(
                    "INSERT INTO rag_chunks VALUES(?,?,?,?)",
                    (chunk_id, doc_id, passage, json.dumps(features(f"{title} {passage}"))),
                )
                self.db.execute(
                    "INSERT INTO rag_fts(id,terms) VALUES(?,?)",
                    (chunk_id, _index_terms(features(f"{title} {passage}"))),
                )
        return doc_id

    def search(self, query: str, *, limit: int = 6, language: str | None = None) -> list[Passage]:
        q = features(query)
        if not q:
            return []
        with self.lock:
            if self.encoder is None:
                terms = sorted(
                    q, key=lambda term: (term.startswith("w:"), len(term)), reverse=True
                )[:64]
                match = " OR ".join(_term(term) for term in terms)
                if self.db.dialect == "postgres":
                    query_terms = " | ".join(_term(term) for term in terms)
                    rows = self.db.execute(
                        """
                        SELECT c.*,d.url,d.title,d.language FROM rag_fts f
                        JOIN rag_chunks c ON c.id=f.id JOIN rag_documents d ON c.document_id=d.id
                        WHERE f.search_vector @@ to_tsquery('simple',?) AND (CAST(? AS TEXT) IS NULL OR d.language=?)
                        ORDER BY ts_rank_cd(f.search_vector,to_tsquery('simple',?)) DESC LIMIT 160
                    """,
                        (query_terms, language, language, query_terms),
                    ).fetchall()
                else:
                    rows = self.db.execute(
                        """
                    SELECT c.*,d.url,d.title,d.language FROM rag_fts f
                    JOIN rag_chunks c ON c.id=f.id JOIN rag_documents d ON c.document_id=d.id
                    WHERE rag_fts MATCH ? AND (? IS NULL OR d.language=?)
                    ORDER BY bm25(rag_fts) LIMIT 160
                    """,
                        (match, language, language),
                    ).fetchall()
            else:
                rows = self.db.execute("""
                SELECT c.*,d.url,d.title,d.language FROM rag_chunks c
                JOIN rag_documents d ON c.document_id=d.id ORDER BY c.id
                LIMIT 10000
                """).fetchall()
        if language and self.encoder is None:
            rows = [row for row in rows if row["language"] == language]
        if not rows:
            return []
        counters = [json.loads(row["features"]) for row in rows]
        df = Counter(term for counter in counters for term in q if term in counter)
        average = sum(sum(c.values()) for c in counters) / len(counters)
        scores = []
        for counter in counters:
            length = sum(counter.values())
            score = 0.0
            for term in q.keys() & counter.keys():
                freq = counter[term]
                idf = math.log(1 + (len(rows) - df[term] + 0.5) / (df[term] + 0.5))
                weight = 1.0 if term.startswith("w:") else 0.2
                score += weight * idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * length / average))
            common = q.keys() & counter.keys()
            word_match = any(term.startswith("w:") for term in common)
            char_query = {term for term in q if term.startswith("c:")}
            char_overlap = len(char_query & counter.keys())
            if not word_match and (
                char_overlap < 2 or char_overlap / max(len(char_query), 1) < 0.6
            ):
                score = 0.0
            scores.append(score)
        if self.encoder is not None:
            import numpy as np

            missing = [row for row in rows if row["id"] not in self._vectors]
            if missing:
                vectors = self.encoder.encode(
                    [row["text"] for row in missing], normalize_embeddings=True
                )
                self._vectors.update(
                    {row["id"]: v for row, v in zip(missing, vectors, strict=True)}
                )
            query_vector = self.encoder.encode([query], normalize_embeddings=True)[0]
            for i, row in enumerate(rows):
                similarity = float(np.dot(query_vector, self._vectors[row["id"]]))
                # A dense-only hit needs a minimum semantic similarity.
                if similarity >= 0.35:
                    scores[i] += 5 * similarity
        ranked = sorted(zip(rows, scores, strict=True), key=lambda pair: pair[1], reverse=True)
        result, per_document = [], Counter()
        for row, score in ranked:
            if score <= 0 or per_document[row["document_id"]] >= 2:
                continue
            result.append(
                Passage(
                    row["id"],
                    row["document_id"],
                    row["url"],
                    row["title"],
                    row["text"],
                    row["language"],
                    round(score, 5),
                )
            )
            per_document[row["document_id"]] += 1
            if len(result) >= limit:
                break
        return result

    def documents(self, limit: int = 100) -> list[dict]:
        with self.lock:
            return [
                dict(row)
                for row in self.db.execute(
                    "SELECT id,url,title,language,indexed_at FROM rag_documents ORDER BY indexed_at DESC LIMIT ?",
                    (min(limit, 100),),
                )
            ]

    def delete_document(self, document_id: str) -> bool:
        with self.lock, self.db:
            self.db.execute(
                "DELETE FROM rag_fts WHERE id IN (SELECT id FROM rag_chunks WHERE document_id=?)",
                (document_id,),
            )
            self.db.execute("DELETE FROM rag_chunks WHERE document_id=?", (document_id,))
            self._vectors.clear()
            return (
                self.db.execute("DELETE FROM rag_documents WHERE id=?", (document_id,)).rowcount > 0
            )


def _term(value: str) -> str:
    return "t" + hashlib.blake2b(value.encode(), digest_size=12).hexdigest()


def _index_terms(counter: dict) -> str:
    return " ".join(_term(value) for value in counter)
