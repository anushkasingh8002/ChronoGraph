"""FastAPI TestClient suite for backend/app/main.py."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib
import importlib.util
import sys
import types
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest


class FakeNeo4jDateTime:
    """Mimics neo4j.time.DateTime with isoformat() and to_native()."""

    def __init__(self, dt: datetime) -> None:
        self._dt = dt

    def isoformat(self) -> str:
        return self._dt.isoformat()

    def to_native(self) -> datetime:
        return self._dt


class FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def single(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def __iter__(self):
        return iter(self._rows)


class FakeReadTransaction:
    def __init__(
        self,
        *,
        documents: dict[str, dict[str, Any]],
        edges: list[dict[str, Any]],
        queries_seen: list[tuple[str, dict[str, Any]]],
    ) -> None:
        self._documents = documents
        self._edges = edges
        self._queries_seen = queries_seen

    def run(self, query: str, **params: Any) -> FakeResult:
        self._queries_seen.append((query, params))

        if query.strip() == "RETURN 1 AS ok":
            return FakeResult([{"ok": 1}])

        if "MATCH (d:Document {id: $source_id})" in query:
            doc = self._documents.get(params["source_id"])
            return FakeResult([doc] if doc is not None else [])

        if "MATCH (a)-[r]->(b)" in query:
            requested = set(params["entities"])
            include_documents = bool(params.get("include_documents", False))
            start = (
                datetime.fromisoformat(params["start"])
                if params.get("start")
                else None
            )
            end = (
                datetime.fromisoformat(params["end"])
                if params.get("end")
                else None
            )
            matched: list[dict[str, Any]] = []
            for edge in self._edges:
                if not include_documents and (
                    edge.get("source_type") == "Document"
                    or edge.get("target_type") == "Document"
                ):
                    continue
                if edge["source"] not in requested and edge["target"] not in requested:
                    continue
                ts = edge["timestamp"]
                native_ts = ts.to_native() if hasattr(ts, "to_native") else ts
                if start is not None and native_ts < start:
                    continue
                if end is not None and native_ts > end:
                    continue
                matched.append(edge)
            return FakeResult(matched)

        raise AssertionError(f"Unexpected query: {query}")


class FakeReadSession:
    def __init__(self, driver: FakeReadDriver) -> None:
        self._driver = driver

    def __enter__(self) -> FakeReadSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def execute_read(self, fn, *args: Any, **kwargs: Any) -> Any:
        self._driver.read_tx_count += 1
        tx = FakeReadTransaction(
            documents=self._driver.documents,
            edges=self._driver.edges,
            queries_seen=self._driver.queries_seen,
        )
        return fn(tx, *args, **kwargs)

    def execute_write(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Read-only API endpoints must never call execute_write")


class FakeReadDriver:
    def __init__(
        self,
        *,
        documents: dict[str, dict[str, Any]] | None = None,
        edges: list[dict[str, Any]] | None = None,
        connectivity_error: Exception | None = None,
    ) -> None:
        self.documents = documents or {}
        self.edges = edges or []
        self.connectivity_error = connectivity_error
        self.queries_seen: list[tuple[str, dict[str, Any]]] = []
        self.read_tx_count = 0
        self.closed = False

    def __enter__(self) -> FakeReadDriver:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def verify_connectivity(self) -> None:
        if self.connectivity_error is not None:
            raise self.connectivity_error

    def session(self) -> FakeReadSession:
        return FakeReadSession(self)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def api_module(monkeypatch: pytest.MonkeyPatch):
    """Import backend.app.main, stubbing neo4j and langchain_openai only if absent."""
    stubbed_neo4j = False
    stubbed_lc = False
    driver_factory = MagicMock(name="GraphDatabase.driver")

    if importlib.util.find_spec("neo4j") is None:
        stubbed_neo4j = True
        fake_neo4j = types.ModuleType("neo4j")
        fake_neo4j.Driver = object
        fake_neo4j.GraphDatabase = types.SimpleNamespace(driver=driver_factory)
        monkeypatch.setitem(sys.modules, "neo4j", fake_neo4j)

    if importlib.util.find_spec("langchain_openai") is None:
        stubbed_lc = True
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
    if stubbed_neo4j or stubbed_lc:
        for mod_name in reset_mods:
            sys.modules.pop(mod_name, None)

    main_mod = importlib.import_module("backend.app.main")
    if not stubbed_neo4j:
        db_mod = importlib.import_module("db")
        monkeypatch.setattr(db_mod.GraphDatabase, "driver", driver_factory)

    try:
        yield main_mod, driver_factory
    finally:
        main_mod.app.dependency_overrides.clear()
        if stubbed_neo4j or stubbed_lc:
            for mod_name in reset_mods:
                sys.modules.pop(mod_name, None)


def test_readonly_credentials_used_by_get_db_driver(
    api_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_mod, driver_factory = api_module
    fake_driver = FakeReadDriver()
    driver_factory.return_value = fake_driver

    monkeypatch.setenv("NEO4J_URI", "bolt://neo4j-ro:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "admin-pass")
    monkeypatch.setenv("NEO4J_READONLY_USER", "chronograph_ro")
    monkeypatch.setenv("NEO4J_READONLY_PASSWORD", "ro-secret")

    client = TestClient(main_mod.app)
    response = client.get("/health")

    assert response.status_code == 200
    driver_factory.assert_called_once_with(
        "bolt://neo4j-ro:7687",
        auth=("chronograph_ro", "ro-secret"),
    )
    assert fake_driver.closed


def test_cors_allows_localhost_3000_and_blocks_other_origins(api_module) -> None:
    main_mod, _ = api_module
    driver = FakeReadDriver()
    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    client = TestClient(main_mod.app)

    allowed = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"

    vite_allowed = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert vite_allowed.status_code == 200
    assert (
        vite_allowed.headers.get("access-control-allow-origin")
        == "http://localhost:5173"
    )

    disallowed = client.get("/health", headers={"Origin": "http://evil.example"})
    assert disallowed.headers.get("access-control-allow-origin") is None


def test_health_returns_200_when_connected_and_503_when_unreachable(api_module) -> None:
    main_mod, _ = api_module

    healthy_driver = FakeReadDriver()
    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: healthy_driver
    client = TestClient(main_mod.app)

    ok_resp = client.get("/health")
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {"status": "ok", "neo4j": "connected", "detail": None}
    assert healthy_driver.read_tx_count == 1

    down_driver = FakeReadDriver(connectivity_error=ConnectionError("Bolt port closed"))
    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: down_driver
    err_resp = client.get("/health")

    assert err_resp.status_code == 503
    body = err_resp.json()
    assert body["status"] == "error"
    assert body["neo4j"] == "unreachable"
    assert "Bolt port closed" in body["detail"]


def test_source_endpoint_returns_document_record_and_404_when_missing(api_module) -> None:
    main_mod, _ = api_module
    driver = FakeReadDriver(
        documents={
            "slack-2023-03-14-0042": {
                "source_id": "slack-2023-03-14-0042",
                "author": "Priya Nair",
                "timestamp": FakeNeo4jDateTime(
                    datetime(2023, 3, 14, 10, 42, tzinfo=timezone.utc)
                ),
                "text": "I am worried GCP egress pricing will hurt us.",
                "url": "https://example.slack.com/archives/C01INFRA/p1678790520",
            }
        }
    )
    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    client = TestClient(main_mod.app)

    found = client.get("/source/slack-2023-03-14-0042")
    assert found.status_code == 200
    assert found.json() == {
        "source_id": "slack-2023-03-14-0042",
        "author": "Priya Nair",
        "timestamp": "2023-03-14T10:42:00+00:00",
        "text": "I am worried GCP egress pricing will hurt us.",
        "url": "https://example.slack.com/archives/C01INFRA/p1678790520",
    }

    missing = client.get("/source/slack-does-not-exist")
    assert missing.status_code == 404


def test_subgraph_filters_normalises_and_sorts_chronologically(api_module) -> None:
    main_mod, _ = api_module
    driver = FakeReadDriver(
        edges=[
            # Out of chronological order intentionally to verify sorting
            {
                "source": "Priya Nair",
                "source_type": "Person",
                "relation": "ADVOCATED_FOR",
                "target": "GCP",
                "target_type": "Technology",
                "timestamp": FakeNeo4jDateTime(
                    datetime(2023, 5, 5, 14, 50, tzinfo=timezone.utc)
                ),
                "source_id": "slack-2023-05-05-0052",
            },
            {
                "source": "Priya Nair",
                "source_type": "Person",
                "relation": "ARGUED_AGAINST",
                "target": "GCP",
                "target_type": "Technology",
                "timestamp": FakeNeo4jDateTime(
                    datetime(2023, 3, 14, 10, 42, tzinfo=timezone.utc)
                ),
                "source_id": "slack-2023-03-14-0042",
            },
            # Outside date range (2022)
            {
                "source": "Arjun Mehta",
                "source_type": "Person",
                "relation": "ADVOCATED_FOR",
                "target": "GCP",
                "target_type": "Technology",
                "timestamp": FakeNeo4jDateTime(
                    datetime(2022, 1, 14, 11, 30, tzinfo=timezone.utc)
                ),
                "source_id": "slack-2022-01-14-0002",
            },
            # Unrelated entity
            {
                "source": "Marcus Chen",
                "source_type": "Person",
                "relation": "ARGUED_AGAINST",
                "target": "Redshift",
                "target_type": "Technology",
                "timestamp": FakeNeo4jDateTime(
                    datetime(2023, 4, 1, 9, 0, tzinfo=timezone.utc)
                ),
                "source_id": "slack-2023-04-01-0045",
            },
        ]
    )
    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    client = TestClient(main_mod.app)

    # Pass alias "Google Cloud" and repeated entities param
    resp = client.get(
        "/subgraph",
        params=[
            ("entities", "Google Cloud"),
            ("entities", "AWS"),
            ("start", "2023-01-01"),
            ("end", "2023-12-31"),
        ],
    )

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["edges"]) == 2
    # Must be ordered oldest first
    assert data["edges"][0]["source_id"] == "slack-2023-03-14-0042"
    assert data["edges"][0]["relation"] == "ARGUED_AGAINST"
    assert data["edges"][1]["source_id"] == "slack-2023-05-05-0052"
    assert data["edges"][1]["relation"] == "ADVOCATED_FOR"

    node_ids = {node["id"] for node in data["nodes"]}
    assert node_ids == {"Priya Nair", "GCP"}
    # Alias was normalised before querying Neo4j
    _, last_params = driver.queries_seen[-1]
    assert last_params["entities"] == ["GCP", "AWS"]


def test_subgraph_supports_comma_separated_entities_and_validates_dates(api_module) -> None:
    main_mod, _ = api_module
    driver = FakeReadDriver(edges=[])
    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    client = TestClient(main_mod.app)

    ok_resp = client.get("/subgraph?entities=Amazon Web Services,gcloud")
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {"nodes": [], "edges": []}
    assert driver.queries_seen[-1][1]["entities"] == ["AWS", "GCP"]

    bad_date = client.get("/subgraph?entities=GCP&start=not-a-date")
    assert bad_date.status_code == 422

    inverted_range = client.get(
        "/subgraph?entities=GCP&start=2023-12-31&end=2023-01-01"
    )
    assert inverted_range.status_code == 422

    empty_entities = client.get("/subgraph?entities=   ")
    assert empty_entities.status_code == 422


def test_health_and_read_endpoints_return_503_on_driver_or_connection_errors(
    api_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_mod, _ = api_module
    client = TestClient(main_mod.app)

    # Bad NEO4J_URI inside get_readonly_driver() must return 503, not 500
    monkeypatch.setenv("NEO4J_URI", "   ")
    health_resp = client.get("/health")
    assert health_resp.status_code == 503
    assert health_resp.json()["neo4j"] == "unreachable"

    class BrokenSessionDriver:
        def session(self):
            raise OSError("Neo4j socket closed")

    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: BrokenSessionDriver()
    assert client.get("/source/slack-1").status_code == 503
    assert client.get("/subgraph?entities=GCP").status_code == 503


def test_subgraph_excludes_document_edges_by_default_and_supports_include_documents_flag(
    api_module,
) -> None:
    main_mod, _ = api_module

    class _UnfilteredEdgesDriver(FakeReadDriver):
        """Returns Document edges regardless of Cypher WHERE to verify both Cypher param and Python guard."""

        def session(self):
            driver = self

            class _Tx(FakeReadTransaction):
                def run(self, query: str, **params: Any) -> FakeResult:
                    if "MATCH (a)-[r]->(b)" in query:
                        self._queries_seen.append((query, params))
                        return FakeResult(list(driver.edges))
                    return super().run(query, **params)

            class _Sess(FakeReadSession):
                def execute_read(self, fn, *args: Any, **kwargs: Any) -> Any:
                    driver.read_tx_count += 1
                    tx = _Tx(
                        documents=driver.documents,
                        edges=driver.edges,
                        queries_seen=driver.queries_seen,
                    )
                    return fn(tx, *args, **kwargs)

            return _Sess(self)

    driver = _UnfilteredEdgesDriver(
        edges=[
            {
                "source": "Priya Nair",
                "source_type": "Person",
                "relation": "ADVOCATED_FOR",
                "target": "GCP",
                "target_type": "Technology",
                "timestamp": FakeNeo4jDateTime(
                    datetime(2023, 5, 5, 14, 50, tzinfo=timezone.utc)
                ),
                "source_id": "slack-2023-05-05-0052",
            },
            {
                "source": "slack-2023-05-05-0052",
                "source_type": "Document",
                "relation": "MENTIONED",
                "target": "GCP",
                "target_type": "Technology",
                "timestamp": FakeNeo4jDateTime(
                    datetime(2023, 5, 5, 14, 50, tzinfo=timezone.utc)
                ),
                "source_id": "slack-2023-05-05-0052",
            },
        ]
    )
    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    client = TestClient(main_mod.app)

    default_resp = client.get("/subgraph?entities=GCP")
    assert default_resp.status_code == 200
    default_data = default_resp.json()
    assert len(default_data["edges"]) == 1
    assert default_data["edges"][0]["relation"] == "ADVOCATED_FOR"
    assert all(n["type"] != "Document" for n in default_data["nodes"])
    assert driver.queries_seen[-1][1]["include_documents"] is False
    assert "NOT a:Document AND NOT b:Document" in driver.queries_seen[-1][0]

    with_docs_resp = client.get("/subgraph?entities=GCP&include_documents=true")
    assert with_docs_resp.status_code == 200
    with_docs_data = with_docs_resp.json()
    assert len(with_docs_data["edges"]) == 2
    assert any(n["type"] == "Document" for n in with_docs_data["nodes"])
    assert driver.queries_seen[-1][1]["include_documents"] is True


def test_stats_returns_graph_counts_monthly_activity_and_recent_events(
    api_module,
) -> None:
    main_mod, _ = api_module

    class _StatsDriver(FakeReadDriver):
        def session(self):
            driver = self

            class _Tx(FakeReadTransaction):
                def run(self, query: str, **params: Any) -> FakeResult:
                    self._queries_seen.append((query, params))
                    if "RETURN count(d) AS documents" in query:
                        return FakeResult(
                            [
                                {
                                    "documents": 3,
                                    "sources": ["slack", "git", "slack"],
                                    "min_ts": FakeNeo4jDateTime(
                                        datetime(2023, 3, 14, 10, 42, tzinfo=timezone.utc)
                                    ),
                                    "max_ts": FakeNeo4jDateTime(
                                        datetime(2023, 6, 8, 14, 30, tzinfo=timezone.utc)
                                    ),
                                }
                            ]
                        )
                    if "RETURN label" in query:
                        return FakeResult(
                            [
                                {"label": "AWS"},
                                {"label": "GCP"},
                                {"label": "Priya Nair"},
                            ]
                        )
                    if "WHERE NOT a:Document AND NOT b:Document" in query:
                        return FakeResult(list(driver.edges))
                    return super().run(query, **params)

            class _Sess(FakeReadSession):
                def execute_read(self, fn, *args: Any, **kwargs: Any) -> Any:
                    driver.read_tx_count += 1
                    tx = _Tx(
                        documents=driver.documents,
                        edges=driver.edges,
                        queries_seen=driver.queries_seen,
                    )
                    return fn(tx, *args, **kwargs)

            return _Sess(self)

    driver = _StatsDriver(
        edges=[
            {
                "source": "Priya Nair",
                "target": "GCP",
                "relation": "ARGUED_AGAINST",
                "timestamp": FakeNeo4jDateTime(
                    datetime(2023, 3, 14, 10, 42, tzinfo=timezone.utc)
                ),
                "source_id": "slack-2023-03-14-0042",
            },
            {
                "source": "Arjun Mehta",
                "target": "GCP",
                "relation": "COMMITTED_CODE",
                "timestamp": FakeNeo4jDateTime(
                    datetime(2023, 6, 8, 14, 30, tzinfo=timezone.utc)
                ),
                "source_id": "git-2023-06-08-0011",
            },
        ]
    )
    main_mod.app.dependency_overrides[main_mod.get_db_driver] = lambda: driver
    client = TestClient(main_mod.app)

    resp = client.get("/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert body["documents"] == 3
    assert body["entities"] == 3
    assert body["edges"] == 2
    assert body["sources"] == {"git": 1, "slack": 2}
    assert body["entity_names"] == ["AWS", "GCP", "Priya Nair"]
    assert body["monthly_activity"] == [
        {"month": "2023-03", "count": 1},
        {"month": "2023-06", "count": 1},
    ]
    assert [ev["source_id"] for ev in body["recent_events"]] == [
        "git-2023-06-08-0011",
        "slack-2023-03-14-0042",
    ]
