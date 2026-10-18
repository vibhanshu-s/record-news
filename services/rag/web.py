"""Live search is discovery; only successfully fetched public pages are evidence."""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import urlsplit, urlunsplit

import httpx

from services.i18n import resolve_language
from services.pipeline.retrieval.fetch import PageFetcher
from services.rag.store import Passage, chunk_text, features
from services.runtime_settings import RuntimeSettings


def canonical_url(value: str) -> str:
    try:
        parts = urlsplit(value)
        if (
            parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username
            or parts.password
        ):
            return ""
        return urlunsplit(
            (parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), parts.query, "")
        )
    except ValueError:
        return ""


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str


class WebSearch:
    def __init__(self, config: RuntimeSettings, client: httpx.Client | None = None):
        self.config = config
        self.client = client

    def search(self, query: str, language: str) -> list[SearchHit]:
        config = self.config
        own_client = self.client is None
        client = self.client or httpx.Client(timeout=12, follow_redirects=False, trust_env=False)
        try:
            if config.record_search_provider == "brave":
                response = client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    params={
                        "q": query[:400],
                        "count": config.record_search_results,
                        "country": "IN",
                    },
                    headers={
                        "X-Subscription-Token": config.brave_search_api_key.get_secret_value(),
                        "Accept": "application/json",
                    },
                )
                response.raise_for_status()
                records = response.json().get("web", {}).get("results", [])
            elif config.record_search_provider == "searxng":
                response = client.get(
                    config.searxng_url.rstrip("/") + "/search",
                    params={"q": query[:400], "format": "json", "language": "all", "safesearch": 1},
                )
                response.raise_for_status()
                records = response.json().get("results", [])
            elif config.record_search_provider == "gdelt":
                # Discovery over recent news; short terms avoid interpreting user
                # punctuation as GDELT query operators. Search snippets are not evidence.
                from services.rag.store import tokens

                terms = [term for term in tokens(query) if len(term) >= 3][:8]
                response = client.get(
                    "https://api.gdeltproject.org/api/v2/doc/doc",
                    params={
                        "query": " ".join(terms),
                        "mode": "artlist",
                        "format": "json",
                        "maxrecords": config.record_search_results,
                        "timespan": "1month",
                        "sort": "hybridrel",
                    },
                )
                response.raise_for_status()
                records = response.json().get("articles", [])
            else:
                return []
            hits, seen = [], set()
            for record in records:
                url = canonical_url(record.get("url", ""))
                if url and url not in seen:
                    hits.append(SearchHit(url, str(record.get("title", ""))[:500]))
                    seen.add(url)
                if len(hits) >= config.record_search_results:
                    break
            return hits
        finally:
            if own_client:
                client.close()


class LiveRetriever:
    def __init__(
        self,
        config: RuntimeSettings,
        search: WebSearch | None = None,
        fetcher: PageFetcher | None = None,
    ):
        self.config = config
        self.search = search or WebSearch(config)
        self.fetcher = fetcher or PageFetcher()
        self._search_lock = threading.Lock()
        self._next_search = 0.0

    def retrieve(
        self, query: str, language: str, exclude_url: str | None = None
    ) -> tuple[list[Passage], dict]:
        if self.config.record_search_provider == "none":
            return [], {"status": "disabled", "provider": "none", "warnings": [], "fetched": 0}
        warnings = []
        try:
            with self._search_lock:
                delay = self._next_search - time.monotonic()
                if delay > 0:
                    time.sleep(min(delay, 5))
                try:
                    hits = self.search.search(query, language)
                finally:
                    if self.config.record_search_provider == "gdelt":
                        self._next_search = time.monotonic() + 5
        except Exception as exc:
            return [], {
                "status": "unavailable",
                "provider": self.config.record_search_provider,
                "warnings": [f"search_unavailable:{type(exc).__name__}"],
                "fetched": 0,
            }
        excluded = canonical_url(exclude_url or "")
        urls = [hit.url for hit in hits if hit.url != excluded]
        passages = []
        started = time.monotonic()
        # Shared wall-clock budget prevents slow result hosts multiplying costs.
        pages = self.fetcher.fetch_many(urls, deadline_seconds=self.config.record_fetch_budget)
        q = features(query)
        fetched = 0
        for page in pages:
            if not page.ok or not page.text.strip():
                warnings.append(f"source_fetch:{page.reason or 'empty'}")
                continue
            final = canonical_url(page.final_url or page.url)
            if not final or final == excluded:
                continue
            fetched += 1
            doc_id = "web_" + hashlib.sha256(final.encode()).hexdigest()[:24]
            chunks = chunk_text(page.text[:80000])
            ranked = sorted(
                chunks, key=lambda text: sum((features(text) & q).values()), reverse=True
            )
            for i, text in enumerate(ranked[:2]):
                passages.append(
                    Passage(
                        id=f"{doc_id}_{i}",
                        document_id=doc_id,
                        url=final,
                        title=page.title or final,
                        text=text,
                        language=resolve_language(text),
                        score=float(sum((features(text) & q).values())),
                        source_kind="live_web",
                        fetched_at=datetime.now(UTC).isoformat(),
                        content_hash=hashlib.sha256(text.encode()).hexdigest(),
                    )
                )
            if page.partial:
                warnings.append("source_content_truncated")
        status = "ok" if not warnings else ("partial" if fetched else "unavailable")
        return passages, {
            "status": status,
            "provider": self.config.record_search_provider,
            "warnings": warnings,
            "fetched": fetched,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
