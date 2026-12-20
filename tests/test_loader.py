"""Tests for Neo4j schema setup and idempotent triple loading."""

from __future__ import annotations

from datetime import datetime
import importlib
import importlib.util
import re
import sys
import types
from typing import Any

import pytest

NODE_MERGE_RE = re.compile(
    r"MERGE\s+\((\w+):(\w+)\s+\{(\w+):\s+\$(\w+)\}\)"
)
REL_MERGE_RE = re.compile(
    r"MERGE\s+\((\w+)\)-\[\w+:(\w+)\s+\{source_id:\s+\$source_id\}\]->\((\w+)\)"
)


class InMemoryNeo4jStore:
    """In-memory graph double enforcing Neo4j MERGE keys and schema statements."""

    def __init__(self) -> None:
        self.constraints: set[str] = set()
        self.indexes: set[str] = set()
        self.nodes: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.edges: dict[
            tuple[tuple[str, str, str], str, str, tuple[str, str, str]],
            dict[str, Any],
        ] = {}
        self.executed_queries: list[str] = []

    def execute(self, query: str, params: dict[str, Any]) -> None:
        self.executed_queries.append(query)
        stripped = query.strip()

        if stripped.startswith("CREATE CONSTRAINT "):
            name = stripped.split()[2]
            self.constraints.add(name)
            return

        if stripped.startswith("CREATE INDEX "):
            name = stripped.split()[2]
            self.indexes.add(name)
            return

        assert "datetime($timestamp)" in query
        parsed_dt = datetime.fromisoformat(params["timestamp"])

        bound_nodes: dict[str, tuple[str, str, str]] = {}
        for var_name, label, key_prop, param_name in NODE_MERGE_RE.findall(query):
            key_val = params[param_name]
            node_key = (label, key_prop, key_val)
            node_props = self.nodes.setdefault(node_key, {key_prop: key_val})
            if label == "Document":
                node_props["timestamp"] = parsed_dt
            bound_nodes[var_name] = node_key

        main_section = query.split("FOREACH", maxsplit=1)[0]
        for start_var, rel_type, end_var in REL_MERGE_RE.findall(main_section):
            edge_key = (
                bound_nodes[start_var],
                rel_type,
                params["source_id"],
                bound_nodes[end_var],
            )
            self.edges[edge_key] = {
                "source_id": params["source_id"],
                "timestamp": parsed_dt,
            }

        foreach_blocks = re.findall(
            r"FOREACH\s+\(_\s+IN\s+CASE\s+WHEN\s+(.+?)\s+THEN\s+\[1\]\s+ELSE\s+\[\]\s+END\s+\|\s*(.+?)\)",
            query,
            flags=re.DOTALL,
        )
        for condition, body in foreach_blocks:
            if self._eval_foreach_condition(condition, params):
                for start_var, rel_type, end_var in REL_MERGE_RE.findall(body):
                    edge_key = (
                        bound_nodes[start_var],
                        rel_type,
                        params["source_id"],
                        bound_nodes[end_var],
                    )
                    self.edges[edge_key] = {
                        "source_id": params["source_id"],
                        "timestamp": parsed_dt,
                    }

    @staticmethod
    def _eval_foreach_condition(condition: str, params: dict[str, Any]) -> bool:
        if "$subject_type" in condition:
            return (
                params["subject_type"] != "Document"
                or params["subject"] != params["source_id"]
            )
        if "$object_type" in condition:
            return (
                params["object_type"] != "Document"
                or params["object"] != params["source_id"]
            )
        raise AssertionError(f"Unexpected FOREACH condition: {condition}")


class FakeTransaction:
    def __init__(self, store: InMemoryNeo4jStore) -> None:
        self._store = store

    def run(self, query: str, **params: Any) -> None:
        self._store.execute(query, params)


class FakeSession:
    def __init__(self, store: InMemoryNeo4jStore) -> None:
        self._store = store

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def run(self, query: str, **params: Any) -> None:
        self._store.execute(query, params)

    def execute_write(self, fn, *args: Any, **kwargs: Any) -> Any:
        return fn(FakeTransaction(self._store), *args, **kwargs)


class FakeDriver:
    def __init__(self, store: InMemoryNeo4jStore) -> None:
        self.store = store
        self.closed = False

    def __enter__(self) -> FakeDriver:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def session(self, database: str | None = None) -> FakeSession:
        return FakeSession(self.store)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def load_modules(monkeypatch: pytest.MonkeyPatch):
    """Import schema and loader modules, stubbing neo4j only if not installed."""
    stubbed = False
    if importlib.util.find_spec("neo4j") is None:
        stubbed = True
        fake_neo4j = types.ModuleType("neo4j")
        fake_neo4j.Driver = object
        fake_neo4j.GraphDatabase = types.SimpleNamespace(driver=lambda *a, **kw: None)
        monkeypatch.setitem(sys.modules, "neo4j", fake_neo4j)
        for mod_name in ("db", "pipeline.load.schema", "pipeline.load.loader"):
            sys.modules.pop(mod_name, None)

    schema_mod = importlib.import_module("pipeline.load.schema")
    loader_mod = importlib.import_module("pipeline.load.loader")
    try:
        yield schema_mod, loader_mod
    finally:
        if stubbed:
            for mod_name in ("pipeline.load.loader", "pipeline.load.schema", "db"):
                sys.modules.pop(mod_name, None)


def _sample_triples() -> list[dict[str, str]]:
    return [
        {
            "subject": "Priya Nair",
            "subject_type": "Person",
            "relation": "ARGUED_AGAINST",
            "object": "GCP",
            "object_type": "Technology",
            "timestamp": "2023-03-14T10:42:00Z",
            "source_id": "slack-2023-03-14-0042",
        },
        {
            "subject": "Priya Nair",
            "subject_type": "Person",
            "relation": "ADVOCATED_FOR",
            "object": "GCP",
            "object_type": "Technology",
            "timestamp": "2023-05-05T14:50:00Z",
            "source_id": "slack-2023-05-05-0052",
        },
        {
            "subject": "Elena Rostova",
            "subject_type": "Person",
            "relation": "COMMITTED_CODE",
            "object": "Cloud SQL",
            "object_type": "Technology",
            "timestamp": "2023-10-14T07:15:00Z",
            "source_id": "git-2023-10-14-0036",
        },
        {
            "subject": "Arjun Mehta",
            "subject_type": "Person",
            "relation": "PROPOSED",
            "object": "ADR-2023-06",
            "object_type": "Decision",
            "timestamp": "2023-06-05T10:00:00Z",
            "source_id": "slack-2023-06-05-0057",
        },
        {
            "subject": "Sofia Alvarez",
            "subject_type": "Person",
            "relation": "APPROVED",
            "object": "ADR-2023-06",
            "object_type": "Decision",
            "timestamp": "2023-06-08T14:30:00Z",
            "source_id": "slack-2023-06-08-0058",
        },
        {
            "subject": "Platform",
            "subject_type": "Team",
            "relation": "MENTIONED",
            "object": "BigQuery",
            "object_type": "Technology",
            "timestamp": "2023-09-08T16:40:00Z",
            "source_id": "jira-2023-09-08-0031",
        },
    ]


def test_schema_creates_required_constraints_and_indexes(load_modules) -> None:
    schema_mod, _ = load_modules
    store = InMemoryNeo4jStore()
    driver = FakeDriver(store)

    statements = schema_mod.ensure_schema(driver=driver)
    schema_mod.ensure_schema(driver=driver)

    assert not driver.closed
    assert len(statements) == len(schema_mod.CONSTRAINT_STATEMENTS) + len(
        schema_mod.INDEX_STATEMENTS
    )
    assert {"person_name", "tech_name", "team_name", "doc_id"}.issubset(
        store.constraints
    )
    for relation in schema_mod.ALLOWED_RELATIONS:
        assert f"{relation.lower()}_timestamp" in store.indexes


def test_relation_templates_cover_all_allowed_relations(load_modules) -> None:
    schema_mod, loader_mod = load_modules
    assert set(loader_mod.RELATION_TEMPLATES) == set(schema_mod.ALLOWED_RELATIONS)
    for relation, template in loader_mod.RELATION_TEMPLATES.items():
        assert f":{relation} " in template
        assert "source_id: $source_id" in template
        assert "datetime($timestamp)" in template
        assert "MERGE (doc:Document" in template


def test_load_triples_twice_leaves_node_and_edge_counts_unchanged(load_modules) -> None:
    _, loader_mod = load_modules
    store = InMemoryNeo4jStore()
    driver = FakeDriver(store)
    triples = _sample_triples()

    first_result = loader_mod.load_triples(triples, driver=driver)
    first_node_count = len(store.nodes)
    first_edge_count = len(store.edges)

    second_result = loader_mod.load_triples(triples, driver=driver)

    assert first_result == loader_mod.LoadResult(triples_loaded=6, documents_seen=6)
    assert second_result == loader_mod.LoadResult(triples_loaded=6, documents_seen=6)
    assert len(store.nodes) == first_node_count
    assert len(store.edges) == first_edge_count
    assert not driver.closed

    for triple in triples:
        assert ("Document", "id", triple["source_id"]) in store.nodes
        doc_node = store.nodes[("Document", "id", triple["source_id"])]
        assert isinstance(doc_node["timestamp"], datetime)

    for edge_props in store.edges.values():
        assert isinstance(edge_props["timestamp"], datetime)
        assert edge_props["source_id"]


def test_load_triples_distinct_source_ids_create_distinct_edges(load_modules) -> None:
    _, loader_mod = load_modules
    store = InMemoryNeo4jStore()
    driver = FakeDriver(store)
    triples = [
        {
            "subject": "Arjun Mehta",
            "subject_type": "Person",
            "relation": "ADVOCATED_FOR",
            "object": "GCP",
            "object_type": "Technology",
            "timestamp": "2022-01-14T11:30:00Z",
            "source_id": "slack-2022-01-14-0002",
        },
        {
            "subject": "Arjun Mehta",
            "subject_type": "Person",
            "relation": "ADVOCATED_FOR",
            "object": "GCP",
            "object_type": "Technology",
            "timestamp": "2023-01-09T09:50:00Z",
            "source_id": "slack-2023-01-09-0030",
        },
    ]

    loader_mod.load_triples(triples, driver=driver)
    advocated_edges = [key for key in store.edges if key[1] == "ADVOCATED_FOR"]
    assert len(advocated_edges) == 2

    node_count = len(store.nodes)
    edge_count = len(store.edges)
    loader_mod.load_triples(triples, driver=driver)
    assert len(store.nodes) == node_count
    assert len(store.edges) == edge_count


def test_mentioned_document_triple_avoids_self_loop(load_modules) -> None:
    _, loader_mod = load_modules
    store = InMemoryNeo4jStore()
    driver = FakeDriver(store)
    doc_triple = [
        {
            "subject": "slack-2023-03-14-0042",
            "subject_type": "Document",
            "relation": "MENTIONED",
            "object": "GCP",
            "object_type": "Technology",
            "timestamp": "2023-03-14T10:42:00Z",
            "source_id": "slack-2023-03-14-0042",
        }
    ]

    loader_mod.load_triples(doc_triple, driver=driver)
    assert len(store.nodes) == 2
    assert len(store.edges) == 1

    doc_key = ("Document", "id", "slack-2023-03-14-0042")
    assert all(edge_key[0] != edge_key[3] for edge_key in store.edges)
    assert (
        doc_key,
        "MENTIONED",
        "slack-2023-03-14-0042",
        ("Technology", "name", "GCP"),
    ) in store.edges

    loader_mod.load_triples(doc_triple, driver=driver)
    assert len(store.nodes) == 2
    assert len(store.edges) == 1


def test_load_triples_uses_and_closes_default_driver(
    load_modules,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, loader_mod = load_modules
    store = InMemoryNeo4jStore()
    managed = FakeDriver(store)
    monkeypatch.setattr(loader_mod, "get_driver", lambda: managed)

    result = loader_mod.load_triples(_sample_triples()[:1])

    assert result == loader_mod.LoadResult(triples_loaded=1, documents_seen=1)
    assert managed.closed


def test_load_triples_empty_iterable_skips_driver(
    load_modules,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, loader_mod = load_modules

    def _fail() -> None:
        raise AssertionError("get_driver should not be called for empty triples")

    monkeypatch.setattr(loader_mod, "get_driver", _fail)
    assert loader_mod.load_triples([]) == loader_mod.LoadResult(
        triples_loaded=0,
        documents_seen=0,
    )


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"relation": "LIKES"}, "Unsupported relation"),
        ({"subject_type": "Organization"}, "Unsupported subject_type"),
        ({"object_type": "Database"}, "Unsupported object_type"),
        ({"source_id": ""}, "source_id"),
        ({"timestamp": "not-a-timestamp"}, "Invalid ISO 8601 timestamp"),
    ],
)
def test_prepare_triple_query_rejects_invalid_inputs(
    load_modules,
    patch: dict[str, str],
    message: str,
) -> None:
    _, loader_mod = load_modules
    triple = _sample_triples()[0] | patch
    with pytest.raises(ValueError, match=message):
        loader_mod.prepare_triple_query(triple)
