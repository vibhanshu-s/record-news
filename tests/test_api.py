"""API and bot surface tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from services.api.main import app
from services.pipeline.contracts.types import AbstainReason, Analysis, EpistemicStatus, Verdict
from services.presentation.render import render_first_reply, render_result

client = TestClient(app)


class TestAPI:
    def test_health_reports_backend_and_safety_state(self):
        body = client.get("/healthz").json()
        assert body["status"] == "ok"
        # An operator must be able to see that media ingest is closed.
        assert body["safety_enforced"] is False
        assert body["backends"]["retriever"] is False

    def test_analyze_returns_claims_and_abstains_without_a_retriever(self):
        body = client.post(
            "/v1/analyze",
            json={"text": "The health ministry confirmed 3,000 deaths in Bihar in March 2024."},
        ).json()
        assert body["claims"]
        assert body["verdict"]["abstained"] is True
        assert body["degraded"] is True
        assert "retriever:not_configured" in body["degradation"]

    def test_degraded_analysis_is_not_cacheable(self):
        body = client.post("/v1/analyze", json={"text": "Turnout hit 61 percent in 2024."}).json()
        assert body["cacheable"] is False

    def test_pii_is_redacted_before_analysis(self):
        body = client.post(
            "/v1/analyze",
            json={
                "text": "Contact ravi@example.com — the ministry confirmed 3,000 deaths in 2024."
            },
        ).json()
        assert body["pii_redacted"].get("EMAIL") == 1
        assert "ravi@example.com" not in str(body["claims"])

    def test_media_ingest_is_refused_until_scanner_configured(self):
        resp = client.post("/v1/analyze/media")
        assert resp.status_code == 503
        assert "CSAM" in resp.json()["detail"]

    def test_analysis_is_retrievable_by_id(self):
        created = client.post(
            "/v1/analyze", json={"text": "Turnout reached 61 percent in 2024."}
        ).json()
        fetched = client.get(f"/v1/analysis/{created['id']}").json()
        assert fetched["id"] == created["id"]

    def test_missing_analysis_is_404(self):
        assert client.get("/v1/analysis/ana_missing").status_code == 404

    def test_evidence_endpoint_exposes_derivation_graph(self):
        created = client.post(
            "/v1/analyze", json={"text": "Turnout reached 61 percent in 2024."}
        ).json()
        body = client.get(f"/v1/evidence/{created['id']}").json()
        assert "derivation_edges" in body
        assert "retrieved_at" in body

    def test_oversized_text_is_rejected(self):
        assert client.post("/v1/analyze", json={"text": "x" * 100_001}).status_code == 422


class TestRendering:
    def test_no_claims_renders_an_explicit_null_not_silence(self):
        out = render_first_reply(Analysis())
        assert "Nothing here is a checkable factual claim" in out
        assert "not* the same as it being true" in out

    def test_abstention_states_are_distinguishable(self):
        a = Analysis()
        a.verdict = Verdict(
            status=EpistemicStatus.INSUFFICIENT_EVIDENCE,
            posterior={},
            abstained=True,
            abstain_reason=AbstainReason.NO_ADMISSIBLE_EVIDENCE,
        )
        silent = render_result(a)

        b = Analysis()
        b.verdict = Verdict(
            status=EpistemicStatus.INSUFFICIENT_EVIDENCE,
            posterior={},
            abstained=True,
            abstain_reason=AbstainReason.RETRIEVAL_UNAVAILABLE,
        )
        unreachable = render_result(b)

        assert silent != unreachable
        assert "record is silent" in silent
        assert "problem on our side" in unreachable

    def test_supported_never_renders_as_a_green_badge(self, syndicated):
        """A checkmark transfers authority from one claim to the whole post."""
        a = Analysis(evidence=syndicated)
        a.verdict = Verdict(
            status=EpistemicStatus.SUPPORTED, posterior={}, abstained=False, raw_evidence_count=6
        )
        out = render_result(a)
        assert "✅" not in out
        assert "VERIFIED" not in out.upper()
        assert "independent source" in out

    def test_scope_is_always_stated(self):
        out = render_result(Analysis())
        assert "not assessed" in out

    def test_syndication_is_surfaced_to_the_user(self, syndicated):
        a = Analysis(evidence=syndicated)
        from services.pipeline.independence.mass import build_derivation_graph

        a.edges = build_derivation_graph(syndicated)
        out = render_result(a)
        assert "Repetition is not confirmation" in out

    def test_degradation_is_disclosed(self):
        a = Analysis()
        a.degradation.record("stance", "timeout")
        assert "did not complete" in render_result(a)
