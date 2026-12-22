"""Tests for backend/app/retrieval.py."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib
import importlib.util
import json
import sys
import types
from typing import Any

import pytest


class FakeNeo4jDateTime:
    """Mimics neo4j.time.DateTime returned by the official driver."""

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


class FakeReadTransaction:
    def __init__(self, driver: FakeRetrievalDriver) -> None:
        self._driver = driver

    def run(self, query: str, **params: Any) -> FakeResult:
        self._driver.executed.append((query, params))
        if "MATCH (c:Community)" in query:
            entities = list(params.get("entities") or [])
            if not entities:
                return FakeResult(self._driver.communities)
            matched_communities = [
                c
                for c in self._driver.communities
                if any(
                    e in (c.get("entities") or [])
                    or c.get("topic") == e
                    or c.get("technology") == e
                    for e in entities
                )
            ]
            return FakeResult(matched_communities)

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

        filtered: list[dict[str, Any]] = []
        for row in self._driver.rows:
            if entities and row["technology"] not in entities and row["person"] not in entities:
                continue
            ts = row["timestamp"]
            native_ts = ts.to_native() if hasattr(ts, "to_native") else ts
            if start is not None and native_ts < start:
                continue
            if end is not None and native_ts > end:
                continue
            filtered.append(row)
        return FakeResult(filtered)


class FakeReadSession:
    def __init__(self, driver: FakeRetrievalDriver) -> None:
        self._driver = driver

    def __enter__(self) -> FakeReadSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def execute_read(self, fn, *args: Any, **kwargs: Any) -> Any:
        return fn(FakeReadTransaction(self._driver), *args, **kwargs)

    def execute_write(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Retrieval must never execute write transactions")


class FakeRetrievalDriver:
    def __init__(
        self,
        rows: list[dict[str, Any]],
        communities: list[dict[str, Any]] | None = None,
    ) -> None:
        self.rows = rows
        self.communities = communities or []
        self.executed: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    def __enter__(self) -> FakeRetrievalDriver:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def session(self, database: str | None = None) -> FakeReadSession:
        return FakeReadSession(self)

    def close(self) -> None:
        self.closed = True


class ScriptedChatLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> types.SimpleNamespace:
        self.prompts.append(prompt)
        content = self._responses.pop(0) if self._responses else "{}"
        return types.SimpleNamespace(content=content)


@pytest.fixture
def retrieval_module(monkeypatch: pytest.MonkeyPatch):
    """Import backend.app.retrieval, stubbing langchain_openai and neo4j if absent."""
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

    for mod_name in ("backend.app.retrieval", "db"):
        sys.modules.pop(mod_name, None)

    mod = importlib.import_module("backend.app.retrieval")
    try:
        yield mod
    finally:
        if stubbed:
            for mod_name in ("backend.app.retrieval", "db"):
                sys.modules.pop(mod_name, None)


def test_detect_intent_parses_json_and_normalises_aliases(retrieval_module) -> None:
    llm = ScriptedChatLLM(
        [
            '```json\n'
            + json.dumps(
                {
                    "intent": "WHY",
                    "entities": ["Amazon Web Services", "Google Cloud", "gcloud", "Priya"],
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                }
            )
            + "\n```"
        ]
    )

    result = retrieval_module.detect_intent(
        "Why did we switch from Amazon Web Services to Google Cloud in 2023?",
        llm=llm,
    )

    assert result == {
        "intent": "why",
        "entities": ["AWS", "GCP", "Priya Nair"],
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
    }


def test_all_intent_templates_filter_dates_end_with_order_by_and_pass_safety(
    retrieval_module,
) -> None:
    assert set(retrieval_module.INTENT_QUERIES) == {"why", "who", "timeline", "summary"}
    for intent_name, cypher in retrieval_module.INTENT_QUERIES.items():
        assert "$start_date" in cypher, f"{intent_name} missing $start_date filter"
        assert "$end_date" in cypher, f"{intent_name} missing $end_date filter"
        assert cypher.strip().endswith("ORDER BY r.timestamp"), (
            f"{intent_name} must end with ORDER BY r.timestamp"
        )
        assert retrieval_module.validate_cypher(cypher) == cypher.strip()


@pytest.mark.parametrize(
    "unsafe_query",
    [
        "CREATE (n:Person {name: 'Mallory'}) RETURN n",
        "MATCH (n) MERGE (n)-[:HACKED]->(:System) RETURN n",
        "MATCH (n) DETACH DELETE n",
        "MATCH (p:Person) SET p.admin = true RETURN p",
        "MATCH (p:Person) REMOVE p.team RETURN p",
        "DROP CONSTRAINT person_name",
        "CALL db.labels() YIELD label RETURN label",
        "```cypher\nmatch (n) call apoc.export.json.all('out.json', {})\n```",
        "MATCH (n) RETURN n; DELETE n",
        "LOAD CSV FROM 'file:///etc/passwd' AS row RETURN row",
    ],
)
def test_validate_cypher_rejects_unsafe_queries(
    retrieval_module,
    unsafe_query: str,
) -> None:
    with pytest.raises(retrieval_module.UnsafeCypherError):
        retrieval_module.validate_cypher(unsafe_query)


def test_validate_cypher_allows_safe_substrings_and_read_queries(retrieval_module) -> None:
    safe_query = (
        "MATCH (p:Person)-[r:ADVOCATED_FOR]->(t:Technology) "
        "WHERE t.name = 'GCP' AND r.timestamp >= datetime($start_date) "
        "RETURN r.timestamp AS timestamp, p.name AS person, type(r) AS relation, "
        "t.name AS technology, r.source_id AS source_id "
        "ORDER BY r.timestamp"
    )
    assert retrieval_module.validate_cypher(safe_query) == safe_query


def test_generate_cypher_rejects_unsafe_llm_output_and_retrieve_blocks_execution(
    retrieval_module,
) -> None:
    unsafe_llm = ScriptedChatLLM(
        [
            json.dumps(
                {
                    "intent": "why",
                    "entities": ["GCP"],
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                }
            ),
            "MATCH (p:Person) SET p.compromised = true RETURN p",
        ]
    )
    driver = FakeRetrievalDriver(rows=[])

    with pytest.raises(retrieval_module.UnsafeCypherError):
        retrieval_module.retrieve(
            "Why did we move to GCP in 2023?",
            llm=unsafe_llm,
            driver=driver,
            use_text_to_cypher=True,
        )

    assert driver.executed == []


def test_retrieve_aws_to_gcp_2023_returns_events_in_ascending_time_order(
    retrieval_module,
) -> None:
    llm = ScriptedChatLLM(
        [
            json.dumps(
                {
                    "intent": "why",
                    "entities": ["Amazon Web Services", "Google Cloud"],
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                }
            )
        ]
    )

    # Supply rows intentionally out of chronological order + one 2022 out-of-range row.
    driver = FakeRetrievalDriver(
        rows=[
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
                    datetime(2022, 1, 14, 11, 30, tzinfo=timezone.utc)
                ),
                "person": "Arjun Mehta",
                "relation": "ADVOCATED_FOR",
                "technology": "GCP",
                "source_id": "slack-2022-01-14-0002",
            },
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
                    datetime(2023, 1, 9, 9, 50, tzinfo=timezone.utc)
                ),
                "person": "Arjun Mehta",
                "relation": "ADVOCATED_FOR",
                "technology": "GCP",
                "source_id": "slack-2023-01-09-0030",
            },
        ]
    )

    events = retrieval_module.retrieve(
        "Why did we switch from AWS to GCP in 2023?",
        llm=llm,
        driver=driver,
    )

    assert len(events) == 3
    assert [e["source_id"] for e in events] == [
        "slack-2023-01-09-0030",
        "slack-2023-03-14-0042",
        "slack-2023-05-05-0052",
    ]
    timestamps = [datetime.fromisoformat(e["timestamp"]) for e in events]
    assert timestamps == sorted(timestamps)

    assert set(events[0]) == {
        "timestamp",
        "person",
        "person_type",
        "relation",
        "technology",
        "technology_type",
        "source_id",
    }
    assert events[1]["person"] == "Priya Nair"
    assert events[1]["relation"] == "ARGUED_AGAINST"
    assert events[1]["technology"] == "GCP"

    executed_query, executed_params = driver.executed[0]
    assert executed_query.endswith("ORDER BY r.timestamp")
    assert executed_params["entities"] == ["AWS", "GCP"]
    assert not driver.closed


def test_retrieve_uses_readonly_driver_when_none_passed(
    retrieval_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedChatLLM(
        [
            json.dumps(
                {
                    "intent": "timeline",
                    "entities": ["GCP"],
                    "start_date": None,
                    "end_date": None,
                }
            )
        ]
    )
    managed_driver = FakeRetrievalDriver(rows=[])
    monkeypatch.setattr(retrieval_module, "get_readonly_driver", lambda: managed_driver)

    events = retrieval_module.retrieve("Give me the GCP timeline", llm=llm)

    assert events == []
    assert managed_driver.closed


def test_retrieve_uses_community_summaries_when_more_than_n_events_match(
    retrieval_module,
) -> None:
    llm = ScriptedChatLLM(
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
    raw_rows = [
        {
            "timestamp": FakeNeo4jDateTime(
                datetime(2023, m, 10, 10, 0, tzinfo=timezone.utc)
            ),
            "person": "Priya Nair",
            "relation": "ADVOCATED_FOR",
            "technology": "GCP",
            "source_id": f"slack-2023-{m:02d}-10-000{m}",
        }
        for m in range(1, 5)
    ]
    communities = [
        {
            "timestamp": FakeNeo4jDateTime(
                datetime(2023, 1, 10, 10, 0, tzinfo=timezone.utc)
            ),
            "topic": "GCP",
            "technology": "GCP",
            "summary": "Priya Nair and Arjun Mehta evaluated GCP in Q1-Q2 2023.",
            "source_ids": [
                "slack-2023-01-10-0001",
                "slack-2023-02-10-0002",
                "slack-2023-03-10-0003",
                "slack-2023-04-10-0004",
            ],
        }
    ]
    driver = FakeRetrievalDriver(rows=raw_rows, communities=communities)

    results = retrieval_module.retrieve(
        "Give me the GCP timeline in 2023",
        llm=llm,
        driver=driver,
        summary_threshold=2,
    )

    assert len(results) == 1
    assert results[0]["relation"] == "SUMMARISED"
    assert results[0]["summary"] == "Priya Nair and Arjun Mehta evaluated GCP in Q1-Q2 2023."
    assert results[0]["source_ids"] == [
        "slack-2023-01-10-0001",
        "slack-2023-02-10-0002",
        "slack-2023-03-10-0003",
        "slack-2023-04-10-0004",
    ]


def test_retrieve_falls_back_to_raw_events_when_no_community_summaries_exist(
    retrieval_module,
) -> None:
    llm = ScriptedChatLLM(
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
    raw_rows = [
        {
            "timestamp": FakeNeo4jDateTime(
                datetime(2023, m, 10, 10, 0, tzinfo=timezone.utc)
            ),
            "person": "Arjun Mehta",
            "relation": "ADVOCATED_FOR",
            "technology": "GCP",
            "source_id": f"slack-2023-{m:02d}-10-000{m}",
        }
        for m in range(1, 5)
    ]
    driver = FakeRetrievalDriver(rows=raw_rows, communities=[])

    results = retrieval_module.retrieve(
        "Give me the GCP timeline in 2023",
        llm=llm,
        driver=driver,
        summary_threshold=2,
        limit=2,
    )

    assert len(results) == 2
    assert results[0]["source_id"] == "slack-2023-01-10-0001"
    assert results[1]["source_id"] == "slack-2023-02-10-0002"


def test_retrieve_normalises_direct_intent_info_entities_and_uses_overlap_query(
    retrieval_module,
) -> None:
    driver = FakeRetrievalDriver(rows=[])
    retrieval_module.retrieve(
        "Ignored when intent_info supplied",
        driver=driver,
        intent_info={
            "intent": "why",
            "entities": ["Google Cloud", "gcloud", "Amazon Web Services"],
            "start_date": "2023-03-10",
            "end_date": "2023-03-31",
        },
    )

    _, params = driver.executed[-1]
    assert params["entities"] == ["GCP", "AWS"]
    assert "coalesce(c.end_timestamp, c.timestamp)" in retrieval_module.COMMUNITY_SUMMARY_QUERY
    assert "coalesce(c.start_timestamp, c.timestamp)" in retrieval_module.COMMUNITY_SUMMARY_QUERY


def test_retrieve_preserves_real_neo4j_node_labels_without_guessing(
    retrieval_module,
) -> None:
    for cypher in retrieval_module.INTENT_QUERIES.values():
        assert "labels(p)[0]" in cypher
        assert "labels(t)[0]" in cypher

    driver = FakeRetrievalDriver(
        rows=[
            {
                "timestamp": FakeNeo4jDateTime(
                    datetime(2023, 6, 1, 12, 0, tzinfo=timezone.utc)
                ),
                "person": "Core Infra",
                "person_type": "Team",
                "relation": "APPROVED",
                "technology": "Cloud Migration Charter",
                "technology_type": "Decision",
                "source_id": "jira-2023-06-01-0010",
            }
        ]
    )

    events = retrieval_module.retrieve(
        "Ignored",
        driver=driver,
        intent_info={
            "intent": "who",
            "entities": ["Core Infra"],
            "start_date": "2023-01-01",
            "end_date": "2023-12-31",
        },
    )

    assert len(events) == 1
    assert events[0]["person"] == "Core Infra"
    assert events[0]["person_type"] == "Team"
    assert events[0]["technology"] == "Cloud Migration Charter"
    assert events[0]["technology_type"] == "Decision"


def test_community_summary_query_avoids_contains_and_uses_exact_entity_match(
    retrieval_module,
) -> None:
    query = retrieval_module.COMMUNITY_SUMMARY_QUERY
    assert "CONTAINS" not in query.upper()
    assert "e IN coalesce(c.entities, [])" in query
    assert "coalesce(c.topic, '') = e" in query

    driver = FakeRetrievalDriver(
        rows=[],
        communities=[
            {
                "timestamp": FakeNeo4jDateTime(datetime(2023, 7, 1, 0, 0, tzinfo=timezone.utc)),
                "topic": "ECS3",
                "technology": "ECS3",
                "entities": ["ECS3", "Marcus Chen"],
                "summary": "Unrelated ECS3 summary.",
                "source_ids": ["slack-ecs3-1"],
            },
            {
                "timestamp": FakeNeo4jDateTime(datetime(2023, 8, 1, 0, 0, tzinfo=timezone.utc)),
                "topic": "S3",
                "technology": "S3",
                "entities": ["S3", "Marcus Chen"],
                "summary": "Exact S3 summary.",
                "source_ids": ["slack-s3-1"],
            },
        ],
    )

    results = retrieval_module.fetch_community_summaries(["S3"], driver=driver)
    assert len(results) == 1
    assert results[0]["summary"] == "Exact S3 summary."
    assert results[0]["source_ids"] == ["slack-s3-1"]
