"""Deployment contracts on SQLite and, when supplied, real Postgres."""

from __future__ import annotations

import os
import time
from typing import ClassVar

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from services.rag.store import EvidenceIndex, Passage
from services.rag.web import LiveRetriever, SearchHit, WebSearch
from services.runtime_settings import RuntimeSettings
from services.store.application import ApplicationStore


@pytest.fixture(
    params=["sqlite", "postgres"] if os.environ.get("TEST_POSTGRES_URL") else ["sqlite"]
)
def database_target(request, tmp_path):
    if request.param == "postgres":
        # CI and local embedded runs use an isolated disposable database.
        return os.environ["TEST_POSTGRES_URL"]
    return str(tmp_path / "application.sqlite3")


def test_durable_owner_isolation_keys_quota_and_deletion(database_target):
    store = ApplicationStore(database_target)
    key = store.create_key("deployment-test")
    assert store.authenticate(key["key"]) == key["id"]
    assert key["key"] not in str(store.list_keys())
    payload = {
        "id": "ana_test",
        "language": "hi",
        "claims": [{"text": "परीक्षण समाचार"}],
        "rag": {"citations": [{"quote": "स्रोत"}]},
    }
    store.save_result(key["id"], payload, {"source_hash": "abc"})
    assert store.result("another-owner", "ana_test") is None
    assert store.history("another-owner") == []
    store.close()
    reopened = ApplicationStore(database_target)
    assert reopened.result(key["id"], "ana_test") == payload
    assert reopened.result(key["id"], "ana_test", evidence=True) == {"source_hash": "abc"}
    assert reopened.allow(key["id"], 1)
    assert not reopened.allow(key["id"], 1)
    reopened.erase_owner(key["id"])
    assert not reopened.allow(key["id"], 1), (
        "history deletion must not bypass the active quota window"
    )
    reopened.save_result(key["id"], payload, {"source_hash": "abc"})
    reopened.add_message(key["id"], "ana_test", "Question?", {"answer": "quoted"})
    assert reopened.messages(key["id"], "ana_test")[0]["question"] == "Question?"
    assert reopened.delete_result(key["id"], "ana_test")
    assert not reopened.result(key["id"], "ana_test")
    assert not reopened.messages(key["id"], "ana_test")
    assert reopened.revoke_key(key["id"])
    assert reopened.authenticate(key["key"]) is None
    reopened.close()


def test_index_postgres_and_sqlite_migration_search_replace_delete(database_target):
    index = EvidenceIndex(database_target)
    doc_id = index.upsert(
        url="https://example.org/hi-contract",
        title="हिन्दी समाचार",
        text="उत्तरी जिलों में मतदान 61 प्रतिशत रहा।",
        language="hi",
    )
    assert index.search("मतदान प्रतिशत", language="hi")
    assert not index.search("मतदान", language="ta")
    index.upsert(
        url="https://example.org/hi-contract",
        title="नया विवरण",
        text="रेलवे स्टेशन का उद्घाटन हुआ।",
        language="hi",
    )
    assert not index.search("मतदान", language="hi")
    assert index.search("रेलवे", language="hi")
    index.close()
    reopened = EvidenceIndex(database_target)
    assert reopened.search("रेलवे", language="hi")
    assert reopened.delete_document(doc_id)
    assert not reopened.search("रेलवे", language="hi")
    reopened.close()


def test_jobs_recovery_and_retention(database_target):
    store = ApplicationStore(database_target)
    store.recover_jobs()
    job_id = store.create_job("job-owner", {"text": "news"}, max_pending=1)
    assert job_id
    assert store.create_job("job-owner", {"text": "news"}, max_pending=1) is None
    assert store.job("other", job_id) is None
    store.update_job("job-owner", job_id, "running")
    store.close()
    restarted = ApplicationStore(database_target)
    restarted.recover_jobs()
    assert restarted.job("job-owner", job_id)["error"] == "server_restarted"
    another = restarted.create_job("job-owner", {"text": "news"}, max_pending=1)
    restarted.complete_job("job-owner", another, {"answer": "quoted"})
    assert restarted.job("job-owner", another)["result"]["answer"] == "quoted"
    restarted.erase_owner("job-owner")
    assert restarted.job("job-owner", another) is None
    restarted.close()


def test_production_refuses_weak_secrets_and_ephemeral_database():
    with pytest.raises(ValidationError):
        RuntimeSettings(_env_file=None, record_env="production", record_admin_key="short")
    with pytest.raises(ValidationError):
        RuntimeSettings(
            _env_file=None, record_env="production", record_admin_key="a" * 40, database_url=""
        )
    settings = RuntimeSettings(
        _env_file=None,
        record_env="production",
        record_admin_key="a" * 40,
        database_url="postgresql://test:test@localhost/test",
    )
    assert settings.index_path.startswith("postgresql:")


@pytest.mark.parametrize(
    "provider,payload",
    [
        (
            "brave",
            {"web": {"results": [{"url": "https://publisher.example/article", "title": "Report"}]}},
        ),
        ("searxng", {"results": [{"url": "https://publisher.example/article", "title": "Report"}]}),
        ("gdelt", {"articles": [{"url": "https://publisher.example/article", "title": "Report"}]}),
    ],
)
def test_search_adapters_do_not_treat_snippets_as_evidence(provider, payload):
    def handler(request):
        if provider == "brave":
            assert request.headers["X-Subscription-Token"] == "test-provider-key"
        return httpx.Response(200, json=payload)

    config = RuntimeSettings(
        _env_file=None, record_search_provider=provider, brave_search_api_key="test-provider-key"
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        hits = WebSearch(config, client).search("district turnout", "en")
    assert hits == [SearchHit("https://publisher.example/article", "Report")]
    assert not hasattr(hits[0], "passage")


def test_live_fetch_excludes_checked_page_and_records_fetch_failure():
    from services.pipeline.retrieval.fetch import FetchedPage

    class Search:
        def search(self, *_):
            return [
                SearchHit("https://example.org/claim", "Claim"),
                SearchHit("https://example.org/report", "Independent source"),
                SearchHit("https://example.org/bad", "Bad"),
            ]

    class Fetcher:
        def fetch_many(self, urls, **_):
            assert "https://example.org/claim" not in urls
            return [
                FetchedPage(
                    url=urls[0],
                    ok=True,
                    text="The election office published district turnout figures from its final register.",
                    title="Report",
                ),
                FetchedPage(url=urls[1], ok=False, reason="private_address"),
            ]

    config = RuntimeSettings(_env_file=None, record_search_provider="gdelt")
    passages, trace = LiveRetriever(config, Search(), Fetcher()).retrieve(
        "district turnout", "en", "https://example.org/claim#fragment"
    )
    assert len(passages) == 1 and trace["status"] == "partial"
    assert passages[0].content_hash and passages[0].fetched_at
    assert trace["warnings"] == ["source_fetch:private_address"]


def test_model_synthesis_is_labelled_and_invented_citation_is_dropped():
    from services.rag.answer import answer

    index = EvidenceIndex()
    passage = Passage(
        "test-1",
        "doc-1",
        "https://example.org/report",
        "Report",
        "District turnout was 61 percent according to the register.",
        "en",
    )

    class Selector:
        summary: ClassVar[list] = [
            {"text": "The register reports 61 percent turnout.", "source_ids": ["test-1"]},
            {"text": "Invented", "source_ids": ["unknown"]},
        ]

        def select(self, *_):
            return [{"id": "test-1", "quote": passage.text}]

    result = answer("turnout", "en", index, Selector(), passages=[passage])
    assert len(result["summary"]) == 1
    assert result["summary_status"] == "model_generated_not_independently_verified"
    assert not result["truth_verified"]
    index.close()


def test_authenticated_api_jobs_and_history(tmp_path, monkeypatch, database_target):
    from services.api import handlers, main

    config = RuntimeSettings(
        _env_file=None,
        record_data_dir=tmp_path,
        database_url=database_target if database_target.startswith("postgres") else "",
        record_admin_key="a" * 40,
    ).model_copy(update={"record_env": "production"})
    monkeypatch.setattr(handlers, "runtime_settings", lambda: config)
    index = EvidenceIndex()
    index.upsert(
        url="https://example.org/r",
        title="Test report",
        text="The election office published district turnout figures from its final register. Turnout was 61 percent.",
    )
    monkeypatch.setattr(main, "get_index", lambda: index)
    monkeypatch.setattr(main, "get_selector", lambda: None)
    current = handlers.AppRuntime()
    main.app.state.record = current
    client = TestClient(main.app)
    try:
        assert client.post("/v1/jobs", json={"text": "turnout"}).status_code == 401
        created = client.post(
            "/v1/admin/keys",
            json={"label": "browser"},
            headers={"Authorization": "Bearer " + "a" * 40},
        )
        assert created.status_code == 201
        headers = {"Authorization": "Bearer " + created.json()["key"]}
        assert client.get("/v1/admin/keys", headers=headers).status_code == 403
        job = client.post(
            "/v1/jobs",
            json={"text": "The election office confirmed turnout of 61 percent.", "use_web": False},
            headers=headers,
        )
        assert job.status_code == 202
        deadline = time.monotonic() + 5
        result = None
        while time.monotonic() < deadline:
            status = client.get("/v1/jobs/" + job.json()["id"], headers=headers).json()
            if status["state"] == "completed":
                result = status["result"]
                break
            assert status["state"] != "failed", status
            time.sleep(0.03)
        assert result and result["rag"]["citations"]
        assert (
            client.get("/v1/history", headers=headers).json()["analyses"][0]["id"] == result["id"]
        )
        assert (
            client.get(
                "/v1/analysis/" + result["id"], headers={"Authorization": "Bearer " + "a" * 40}
            ).status_code
            == 404
        )
        assert client.delete("/v1/history", headers=headers).status_code == 200
        assert client.get("/v1/history", headers=headers).json()["analyses"] == []
        assert client.post("/v1/jobs", content=b"x" * 230000, headers=headers).status_code == 413
    finally:
        current.pool.shutdown(wait=True)
        current.store.close()
        del main.app.state.record
        index.close()


def test_erasing_running_job_never_recreates_private_history(tmp_path, monkeypatch):
    import threading

    from services.api import handlers, main

    config = RuntimeSettings(_env_file=None, record_data_dir=tmp_path)
    monkeypatch.setattr(handlers, "runtime_settings", lambda: config)
    started, finish = threading.Event(), threading.Event()

    def delayed_analysis(*_):
        started.set()
        assert finish.wait(4)
        return {"id": "ana_late", "language": "en", "claims": []}, {}

    monkeypatch.setattr(handlers, "process_analysis", delayed_analysis)
    current = handlers.AppRuntime()
    main.app.state.record = current
    client = TestClient(main.app)
    try:
        job = client.post(
            "/v1/jobs", json={"text": "A news check is running.", "use_web": False}
        ).json()
        assert started.wait(2)
        assert client.delete("/v1/history").status_code == 200
        finish.set()
        current.pool.shutdown(wait=True)
        assert client.get("/v1/jobs/" + job["id"]).status_code == 404
        assert client.get("/v1/history").json()["analyses"] == []
    finally:
        finish.set()
        current.pool.shutdown(wait=True)
        current.store.close()
        del main.app.state.record


def test_hosted_model_protocol_and_invalid_numeric_synthesis(monkeypatch):
    import json

    from services.rag.answer import HostedQuoteSelector, answer

    passage = Passage(
        "source-1",
        "doc-1",
        "https://example.org/source",
        "Turnout report",
        "The final register recorded district turnout at 61 percent.",
        "en",
    )
    client_type = httpx.Client

    def server(request):
        assert str(request.url) == "https://provider.example/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-only-provider-key"
        assert json.loads(request.content)["response_format"] == {"type": "json_object"}
        payload = {
            "citations": [{"id": passage.id, "quote": passage.text}],
            "summary": [{"text": "The report recorded 99 percent.", "source_ids": [passage.id]}],
        }
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(payload)}}]}
        )

    monkeypatch.setattr(
        httpx, "Client", lambda **_: client_type(transport=httpx.MockTransport(server))
    )
    index = EvidenceIndex()
    result = answer(
        "turnout",
        "en",
        index,
        HostedQuoteSelector("test-model", "https://provider.example/v1", "test-only-provider-key"),
        passages=[passage],
    )
    assert result["mode"] == "hosted_grounded_quotes"
    assert result["citations"] and result["summary"] == []
    index.close()
