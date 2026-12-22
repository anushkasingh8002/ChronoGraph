"""Tests for backend/app/memory.py and POST /chat in backend/app/main.py."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib
import importlib.util
import json
import sys
import types
from typing import Any

from fastapi.testclient import TestClient
import pytest

from backend.app.memory import SessionMemory


class FakeNeo4jDateTime:
    def __init__(self, dt: datetime) -> None:
        self._dt = dt

    def isoformat(self) -> str:
        return self._dt.isoformat()

    def to_native(self) -> datetime:
        return self._dt


class FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def __iter__(self):
        return iter(self._rows)


class FakeChatTransaction:
    def __init__(self, driver: FakeChatDriver) -> None:
        self._driver = driver

    def run(self, query: str, **params: Any) -> FakeResult:
        self._driver.executed.append((query, params))

        if "MATCH (c:Community)" in query:
            return FakeResult(self._driver.communities)

        entities = set(params.get("entities") or [])
        start = (
            datetime.fromisoformat(params["start_date"])
            if params.get("start_date")
            else None
        )
        end = (
            datetime.fromisoformat(params["end_date"])
            if params.get("end_date")
            else None
        )

        matched: list[dict[str, Any]] = []
        for row in self._driver.events:
            if entities and row["technology"] not in entities and row["person"] not in entities:
                continue
            ts = row["timestamp"]
            native_ts = ts.to_native() if hasattr(ts, "to_native") else ts
            if start is not None and native_ts < start:
                continue
            if end is not None and native_ts > end:
                continue
            matched.append(row)
        return FakeResult(matched)


class FakeChatSession:
    def __init__(self, driver: FakeChatDriver) -> None:
        self._driver = driver

    def __enter__(self) -> FakeChatSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def execute_read(self, fn, *args: Any, **kwargs: Any) -> Any:
        return fn(FakeChatTransaction(self._driver), *args, **kwargs)


class FakeChatDriver:
    def __init__(
        self,
        *,
        events: list[dict[str, Any]] | None = None,
        communities: list[dict[str, Any]] | None = None,
    ) -> None:
        self.events = events or []
        self.communities = communities or []
        self.executed: list[tuple[str, dict[str, Any]]] = []

    def session(self, database: str | None = None) -> FakeChatSession:
        return FakeChatSession(self)


class ScriptedLLM:
    def __init__(self, responses: list[str] | None = None, *, error: Exception | None = None) -> None:
        self._responses = list(responses or [])
        self._error = error
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> types.SimpleNamespace:
        self.prompts.append(prompt)
        if self._error is not None:
            raise self._error
        content = self._responses.pop(0) if self._responses else ""
        return types.SimpleNamespace(content=content)


@pytest.fixture
def chat_app(monkeypatch: pytest.MonkeyPatch):
    """Import backend.app.main with clean stubs when neo4j/langchain_openai are absent."""
    stubbed = False
    if importlib.util.find_spec("neo4j") is None:
        stubbed = True
        fake_neo4j = types.ModuleType("neo4j")
        fake_neo4j.Driver = object
        fake_neo4j.GraphDatabase = types.SimpleNamespace(driver=lambda *a, **kw: None)
        monkeypatch.setitem(sys.modules, "neo4j", fake_neo4j)

    if importlib.util.find_spec("langchain_openai") is None:
        stubbed = True
        fake_lc_openai = types.ModuleType("langchain_openai")

        class FakeChatOpenAI:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

            def invoke(self, prompt: str):
                return types.SimpleNamespace(content="{}")

        fake_lc_openai.ChatOpenAI = FakeChatOpenAI
        monkeypatch.setitem(sys.modules, "langchain_openai", fake_lc_openai)

    reset_mods = (
        "backend.app.main",
        "backend.app.retrieval",
        "backend.app.narrative",
        "backend.app.llm",
        "db",
    )
    if stubbed:
        for mod_name in reset_mods:
            sys.modules.pop(mod_name, None)

    main_mod = importlib.import_module("backend.app.main")
    memory = SessionMemory()
    main_mod.app.dependency_overrides[main_mod.get_session_memory] = lambda: memory
    try:
        yield main_mod, memory
    finally:
        main_mod.app.dependency_overrides.clear()
        if stubbed:
            for mod_name in reset_mods:
                sys.modules.pop(mod_name, None)


def _sample_db_events() -> list[dict[str, Any]]:
    return [
        {
            "timestamp": FakeNeo4jDateTime(
                datetime(2023, 3, 14, 10, 42, tzinfo=timezone.utc)
            ),
            "person": "Priya Nair",
            "relation": "ARGUED_AGAINST",
            "technology": "GCP",
            "source_id": "slack-2023-03-14-0042",
        },
        {
            "timestamp": FakeNeo4jDateTime(
                datetime(2023, 5, 5, 14, 50, tzinfo=timezone.utc)
            ),
            "person": "Priya Nair",
            "relation": "ADVOCATED_FOR",
            "technology": "GCP",
            "source_id": "slack-2023-05-05-0052",
        },
        {
            "timestamp": FakeNeo4jDateTime(
                datetime(2023, 6, 8, 14, 30, tzinfo=timezone.utc)
            ),
            "person": "Sofia Alvarez",
            "relation": "APPROVED",
            "technology": "ADR-2023-06",
            "source_id": "slack-2023-06-08-0058",
        },
    ]


def test_session_memory_stores_copies_and_clears() -> None:
    store = SessionMemory()
    assert store.get("missing") is None

    entities = ["AWS", "GCP"]
    events = [{"source_id": "slack-1", "person": "Priya Nair"}]
    store.save(
        "s1",
        entities=entities,
        start_date="2023-01-01",
        end_date="2023-12-31",
        events=events,
    )

    # Mutating caller objects must not alter stored session context
    entities.append("Azure")
    events[0]["person"] = "Changed"

    saved = store.get("s1")
    assert saved is not None
    assert saved.entities == ["AWS", "GCP"]
    assert saved.start_date == "2023-01-01"
    assert saved.end_date == "2023-12-31"
    assert saved.events == [{"source_id": "slack-1", "person": "Priya Nair"}]

    store.clear("s1")
    assert store.get("s1") is None

    with pytest.raises(ValueError, match="session_id"):
        store.save("   ", entities=[])


def test_chat_happy_path_validates_citations_and_persists_session(chat_app) -> None:
    main_mod, memory = chat_app
    driver = FakeChatDriver(events=_sample_db_events())
    intent_llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "intent": "why",
                    "entities": ["AWS", "Google Cloud"],
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                }
            )
        ]
    )
    narrative_llm = ScriptedLLM(
        [
            "In March 2023, Priya argued against GCP [slack-2023-03-14-0042]. "
            "She switched to supporting GCP in May [slack-2023-05-05-0052]. "
            "An ungrounded claim [git-hallucinated-999]."
        ]
    )

    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    main_mod.app.dependency_overrides[main_mod.get_intent_llm] = lambda: intent_llm
    main_mod.app.dependency_overrides[main_mod.get_narrative_llm] = lambda: narrative_llm
    client = TestClient(main_mod.app)

    resp = client.post(
        "/chat",
        json={"question": "Why did we switch from AWS to GCP in 2023?", "session_id": "sess-1"},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert "slack-2023-03-14-0042" in body["answer"]
    assert len(body["events"]) == 2
    assert [e["source_id"] for e in body["events"]] == [
        "slack-2023-03-14-0042",
        "slack-2023-05-05-0052",
    ]
    assert {n["id"] for n in body["graph"]["nodes"]} == {"Priya Nair", "GCP"}
    assert len(body["graph"]["edges"]) == 2
    assert body["citations"] == [
        "slack-2023-03-14-0042",
        "slack-2023-05-05-0052",
        "git-hallucinated-999",
    ]
    assert body["invalid_citations"] == ["git-hallucinated-999"]

    ctx = memory.get("sess-1")
    assert ctx is not None
    assert ctx.entities == ["AWS", "GCP"]
    assert ctx.start_date == "2023-01-01"
    assert ctx.end_date == "2023-12-31"
    assert len(ctx.events) == 2


def test_chat_followup_reuses_stored_entities_and_dates(chat_app) -> None:
    main_mod, _ = chat_app
    driver = FakeChatDriver(events=_sample_db_events())
    intent_llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "intent": "why",
                    "entities": ["AWS", "GCP"],
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                }
            ),
            # Follow-up question returns empty entities and null dates
            json.dumps(
                {
                    "intent": "who",
                    "entities": [],
                    "start_date": None,
                    "end_date": None,
                }
            ),
        ]
    )
    narrative_llm = ScriptedLLM(
        [
            "Priya argued against GCP [slack-2023-03-14-0042].",
            "Priya Nair disagreed with GCP in March [slack-2023-03-14-0042].",
        ]
    )

    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    main_mod.app.dependency_overrides[main_mod.get_intent_llm] = lambda: intent_llm
    main_mod.app.dependency_overrides[main_mod.get_narrative_llm] = lambda: narrative_llm
    client = TestClient(main_mod.app)

    r1 = client.post(
        "/chat",
        json={"question": "Why did we switch from AWS to GCP in 2023?", "session_id": "sess-2"},
    )
    assert r1.status_code == 200

    r2 = client.post(
        "/chat",
        json={"question": "who disagreed?", "session_id": "sess-2"},
    )
    assert r2.status_code == 200

    # Second Cypher query must have inherited ["AWS", "GCP"] and 2023 date bounds
    _, second_params = driver.executed[-1]
    assert second_params["entities"] == ["AWS", "GCP"]
    assert second_params["start_date"].startswith("2023-01-01")
    assert second_params["end_date"].startswith("2023-12-31")
    assert len(r2.json()["events"]) == 2


def test_chat_handles_empty_results_with_clear_message(chat_app) -> None:
    main_mod, _ = chat_app
    driver = FakeChatDriver(events=[])
    intent_llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "intent": "timeline",
                    "entities": ["Kubernetes"],
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                }
            )
        ]
    )
    narrative_llm = ScriptedLLM(["Should not be called"])

    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    main_mod.app.dependency_overrides[main_mod.get_intent_llm] = lambda: intent_llm
    main_mod.app.dependency_overrides[main_mod.get_narrative_llm] = lambda: narrative_llm
    client = TestClient(main_mod.app)

    resp = client.post(
        "/chat",
        json={"question": "What happened with Kubernetes in 2023?", "session_id": "sess-empty"},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert "no matching events" in body["answer"].lower()
    assert body["events"] == []
    assert body["graph"] == {"nodes": [], "edges": []}
    assert body["citations"] == []
    assert body["invalid_citations"] == []
    assert narrative_llm.prompts == []


def test_chat_handles_narrative_and_intent_llm_failures_returning_events(chat_app) -> None:
    main_mod, _ = chat_app
    driver = FakeChatDriver(events=_sample_db_events())

    # Case 1: narrative LLM fails while intent LLM succeeds
    intent_llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "intent": "why",
                    "entities": ["GCP"],
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                }
            )
        ]
    )
    failing_narrative_llm = ScriptedLLM(error=TimeoutError("OpenAI timeout"))

    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    main_mod.app.dependency_overrides[main_mod.get_intent_llm] = lambda: intent_llm
    main_mod.app.dependency_overrides[main_mod.get_narrative_llm] = lambda: failing_narrative_llm
    client = TestClient(main_mod.app)

    resp1 = client.post(
        "/chat",
        json={"question": "Why GCP in 2023?", "session_id": "sess-fail-1"},
    )
    assert resp1.status_code == 200
    b1 = resp1.json()
    assert len(b1["events"]) == 2
    assert "unavailable" in b1["answer"].lower() or "failed" in b1["answer"].lower()
    assert b1["citations"] == []
    assert b1["invalid_citations"] == []

    # Case 2: intent LLM itself fails -> fallback heuristic extracts GCP + 2023 and returns events
    failing_intent_llm = ScriptedLLM(error=RuntimeError("OpenAI 503"))
    main_mod.app.dependency_overrides[main_mod.get_intent_llm] = lambda: failing_intent_llm

    resp2 = client.post(
        "/chat",
        json={"question": "Why did we switch from AWS to GCP in 2023?", "session_id": "sess-fail-2"},
    )
    assert resp2.status_code == 200
    b2 = resp2.json()
    assert len(b2["events"]) == 2
    assert len(b2["graph"]["edges"]) == 2


def test_chat_limits_large_results_and_uses_community_summaries_when_available(
    chat_app,
) -> None:
    main_mod, _ = chat_app
    many_events = [
        {
            "timestamp": FakeNeo4jDateTime(
                datetime(2023, m, 1, 10, 0, tzinfo=timezone.utc)
            ),
            "person": "Arjun Mehta",
            "relation": "ADVOCATED_FOR",
            "technology": "GCP",
            "source_id": f"slack-2023-{m:02d}-000{m}",
        }
        for m in range(1, 5)
    ]
    communities = [
        {
            "timestamp": FakeNeo4jDateTime(
                datetime(2023, 2, 1, 0, 0, tzinfo=timezone.utc)
            ),
            "topic": "GCP migration Q1-Q2",
            "summary": "Arjun consistently advocated for GCP across Q1 and Q2.",
            "source_ids": ["slack-2023-01-0001", "slack-2023-04-0004"],
        }
    ]
    driver = FakeChatDriver(events=many_events, communities=communities)
    intent_llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "intent": "timeline",
                    "entities": ["GCP"],
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                }
            )
        ]
    )
    narrative_llm = ScriptedLLM(
        ["Arjun advocated for GCP across early 2023 [slack-2023-04-0004]."]
    )

    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    main_mod.app.dependency_overrides[main_mod.get_intent_llm] = lambda: intent_llm
    main_mod.app.dependency_overrides[main_mod.get_narrative_llm] = lambda: narrative_llm
    main_mod.app.dependency_overrides[main_mod.get_chat_event_limit] = lambda: 2
    client = TestClient(main_mod.app)

    resp = client.post(
        "/chat",
        json={"question": "Summarise GCP events in 2023", "session_id": "sess-large"},
    )

    assert resp.status_code == 200
    body = resp.json()
    # Response events capped at 2
    assert len(body["events"]) == 2
    # Community summary was fed to narrative LLM and covered source_id validates cleanly
    assert "Arjun consistently advocated for GCP across Q1 and Q2." in narrative_llm.prompts[0]
    assert body["citations"] == ["slack-2023-04-0004"]
    assert body["invalid_citations"] == []


def test_session_memory_expires_entries_after_ttl() -> None:
    clock = [100.0]
    store = SessionMemory(ttl_seconds=60.0, time_fn=lambda: clock[0])
    store.save(
        "s-ttl",
        entities=["GCP"],
        start_date="2023-01-01",
        end_date="2023-12-31",
        events=[{"source_id": "slack-1"}],
    )

    clock[0] = 159.9
    assert store.get("s-ttl") is not None

    clock[0] = 160.0
    assert store.get("s-ttl") is None

    # Saving another session sweeps any remaining expired sessions cleanly
    store.save("s-old", entities=["AWS"], events=[])
    clock[0] = 225.0
    store.save("s-new", entities=["BigQuery"], events=[])
    assert store.get("s-old") is None
    assert store.get("s-new") is not None

    with pytest.raises(ValueError, match="ttl_seconds"):
        SessionMemory(ttl_seconds=0)


def test_chat_topic_change_clears_old_entities_and_does_not_leak_dates(chat_app) -> None:
    main_mod, memory = chat_app
    driver = FakeChatDriver(
        events=_sample_db_events()
        + [
            {
                "timestamp": FakeNeo4jDateTime(
                    datetime(2022, 11, 4, 9, 15, tzinfo=timezone.utc)
                ),
                "person": "Elena Rostova",
                "person_type": "Person",
                "relation": "ARGUED_AGAINST",
                "technology": "Cloud SQL",
                "technology_type": "Technology",
                "source_id": "slack-2022-11-04-0019",
            }
        ]
    )
    intent_llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "intent": "why",
                    "entities": ["AWS", "GCP"],
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                }
            ),
            # Disjoint new entity topic without dates -> must NOT reuse 2023 dates
            json.dumps(
                {
                    "intent": "who",
                    "entities": ["Cloud SQL"],
                    "start_date": None,
                    "end_date": None,
                }
            ),
            # Explicit topic change returning empty entities -> must NOT reuse Cloud SQL
            json.dumps(
                {
                    "intent": "timeline",
                    "entities": [],
                    "start_date": None,
                    "end_date": None,
                }
            ),
        ]
    )
    narrative_llm = ScriptedLLM(
        [
            "Priya argued against GCP [slack-2023-03-14-0042].",
            "Elena flagged Cloud SQL risks in 2022 [slack-2022-11-04-0019].",
            "Events across AWS, GCP, and Cloud SQL occurred [slack-2022-11-04-0019].",
        ]
    )

    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    main_mod.app.dependency_overrides[main_mod.get_intent_llm] = lambda: intent_llm
    main_mod.app.dependency_overrides[main_mod.get_narrative_llm] = lambda: narrative_llm
    client = TestClient(main_mod.app)

    assert (
        client.post(
            "/chat",
            json={"question": "Why switch from AWS to GCP in 2023?", "session_id": "sess-topic"},
        ).status_code
        == 200
    )

    r_disjoint = client.post(
        "/chat",
        json={"question": "What happened with Cloud SQL?", "session_id": "sess-topic"},
    )
    assert r_disjoint.status_code == 200
    _, disjoint_params = driver.executed[-1]
    assert disjoint_params["entities"] == ["Cloud SQL"]
    assert disjoint_params["start_date"] is None
    assert disjoint_params["end_date"] is None
    assert [e["source_id"] for e in r_disjoint.json()["events"]] == ["slack-2022-11-04-0019"]

    ctx_after_disjoint = memory.get("sess-topic")
    assert ctx_after_disjoint is not None
    assert ctx_after_disjoint.entities == ["Cloud SQL"]

    r_reset = client.post(
        "/chat",
        json={"question": "New topic: show all recorded events.", "session_id": "sess-topic"},
    )
    assert r_reset.status_code == 200
    _, reset_params = driver.executed[-1]
    assert reset_params["entities"] == []
    assert reset_params["start_date"] is None
    assert reset_params["end_date"] is None


def test_chat_graph_uses_real_neo4j_node_labels_from_retrieve(chat_app) -> None:
    main_mod, _ = chat_app
    driver = FakeChatDriver(
        events=[
            {
                "timestamp": FakeNeo4jDateTime(
                    datetime(2023, 6, 8, 14, 30, tzinfo=timezone.utc)
                ),
                "person": "Core Infra",
                "person_type": "Team",
                "relation": "APPROVED",
                "technology": "Cloud Migration Charter",
                "technology_type": "Decision",
                "source_id": "jira-2023-06-08-0022",
            }
        ]
    )
    intent_llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "intent": "who",
                    "entities": ["Cloud Migration Charter"],
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                }
            )
        ]
    )
    narrative_llm = ScriptedLLM(
        ["Core Infra approved Cloud Migration Charter [jira-2023-06-08-0022]."]
    )

    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    main_mod.app.dependency_overrides[main_mod.get_intent_llm] = lambda: intent_llm
    main_mod.app.dependency_overrides[main_mod.get_narrative_llm] = lambda: narrative_llm
    client = TestClient(main_mod.app)

    resp = client.post(
        "/chat",
        json={"question": "Who approved the migration charter?", "session_id": "sess-labels"},
    )

    assert resp.status_code == 200
    nodes_by_id = {node["id"]: node for node in resp.json()["graph"]["nodes"]}
    assert nodes_by_id["Core Infra"]["type"] == "Team"
    assert nodes_by_id["Cloud Migration Charter"]["type"] == "Decision"
