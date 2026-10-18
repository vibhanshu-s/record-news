from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from services.pipeline.contracts.types import EvidenceItem, SourceTier, Stance

NOW = datetime(2026, 8, 14, tzinfo=UTC)


@pytest.fixture(autouse=True)
def isolated_api_state(request, tmp_path, monkeypatch):
    """API tests must never write sample history into the user's local database."""
    if request.node.path.name not in {"test_api.py", "test_rag.py"}:
        yield
        return
    from services.api import main
    from services.rag import runtime as rag_runtime
    from services.runtime_settings import runtime_settings

    monkeypatch.setenv("RECORD_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_DB_PATH", str(tmp_path / "evidence.sqlite3"))
    monkeypatch.setenv("RECORD_ENV", "development")
    monkeypatch.setenv("RECORD_SEARCH_PROVIDER", "none")
    runtime_settings.cache_clear()
    if rag_runtime._INDEX is not None:
        rag_runtime._INDEX.close()
        rag_runtime._INDEX = None
    yield
    current = getattr(main.app.state, "record", None)
    if current:
        current.pool.shutdown(wait=True)
        current.store.close()
        del main.app.state.record
    if rag_runtime._INDEX is not None:
        rag_runtime._INDEX.close()
        rag_runtime._INDEX = None
    runtime_settings.cache_clear()


WIRE_TEXT = (
    "The state election commission announced on Tuesday that turnout in the "
    "northern districts reached 61 percent, the highest figure recorded since "
    "the 2019 general election, according to Reuters."
)


def make_evidence(
    *,
    domain: str,
    passage: str,
    stance: Stance = Stance.SUPPORTS,
    tier: SourceTier = SourceTier.ESTABLISHED,
    prior_presence: bool = True,
    unlocatable_primary: bool = False,
    days_old: int = 100,
    title: str = "",
) -> EvidenceItem:
    return EvidenceItem(
        url=f"https://{domain}/story",
        domain=domain,
        title=title or f"{domain} report",
        passage=passage,
        asserted_date=NOW - timedelta(days=days_old),
        attested_first_seen=NOW - timedelta(days=days_old),
        source_tier=tier,
        prior_presence=prior_presence,
        cites_unlocatable_primary=unlocatable_primary,
        stance=stance,
        stance_confidence=0.8,
    )


@pytest.fixture
def syndicated() -> list[EvidenceItem]:
    """One wire story republished near-verbatim. Should collapse to ~1."""
    return [make_evidence(domain=f"outlet{i}.com", passage=WIRE_TEXT) for i in range(6)]


@pytest.fixture
def manufactured() -> list[EvidenceItem]:
    """The attack: distinct text, distinct fabricated primaries, no history.

    Zero detectable derivation edges. Naive clustering reads six independent
    corroborating sources; the corrected mass must not.
    """
    passages = [
        "Turnout figures released this week show participation climbing to unprecedented levels in the region, per the Northern Civic Institute.",
        "Officials confirmed a record showing at polling stations, with numbers well above prior cycles, the Bureau of Electoral Studies said.",
        "A dramatic rise in voter participation was recorded across several districts this cycle, according to the Citizens Data Trust.",
        "Participation rates surged past every previous benchmark in the northern belt, reports the Institute for Democratic Metrics.",
        "Local administrators reported turnout at levels not seen in living memory, said the Regional Governance Council.",
        "Voting numbers this season broke every record on file for the area, the Public Polling Observatory stated.",
    ]
    return [
        make_evidence(
            domain=f"news-daily-{i}.info",
            passage=p,
            tier=SourceTier.UNKNOWN,
            prior_presence=False,
            unlocatable_primary=True,
            days_old=20,
        )
        for i, p in enumerate(passages)
    ]
