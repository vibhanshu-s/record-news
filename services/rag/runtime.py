"""Lazy setup of the evidence index shared by every client."""

from __future__ import annotations

import threading
from urllib.parse import urlsplit

from services.pipeline.contracts.types import EvidenceItem
from services.rag.answer import HostedQuoteSelector, OllamaQuoteSelector
from services.rag.store import EvidenceIndex
from services.runtime_settings import runtime_settings

_INDEX: EvidenceIndex | None = None
_LOCK = threading.Lock()


def get_index() -> EvidenceIndex:
    global _INDEX
    with _LOCK:
        if _INDEX is None:
            encoder = None
            config = runtime_settings()
            model = config.rag_embedding_model
            if model:
                from sentence_transformers import SentenceTransformer

                encoder = SentenceTransformer(model)
            _INDEX = EvidenceIndex(config.index_path, encoder)
    return _INDEX


def get_selector() -> OllamaQuoteSelector | None:
    config = runtime_settings()
    if config.record_llm_provider == "compatible":
        return HostedQuoteSelector(
            config.record_llm_model,
            config.record_llm_base_url,
            config.record_llm_api_key.get_secret_value(),
            timeout=config.record_llm_timeout,
            summarize=config.record_generate_summary,
        )
    return (
        OllamaQuoteSelector(
            config.ollama_model,
            config.ollama_base_url,
            timeout=config.record_llm_timeout,
            summarize=config.record_generate_summary,
        )
        if config.ollama_model
        else None
    )


class IndexedRetriever:
    metadata_attested = False

    def __init__(self, index: EvidenceIndex) -> None:
        self.index = index

    def search(self, query: str, *, negation_seeking: bool = False) -> list[EvidenceItem]:
        # Multiple chunks of one document are not independent sources.
        result, seen = [], set()
        for hit in self.index.search(query):
            if hit.document_id in seen:
                continue
            seen.add(hit.document_id)
            result.append(
                EvidenceItem(
                    id="ev_" + hit.document_id.removeprefix("doc_"),
                    url=hit.url,
                    domain=urlsplit(hit.url).hostname or "",
                    title=hit.title,
                    passage=hit.text,
                    retrieval_score=hit.score,
                    from_negation_query=negation_seeking,
                )
            )
        return result
