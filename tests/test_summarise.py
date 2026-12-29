"""Tests for pipeline/summarise/summarise.py."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib
import importlib.util
import sys
import types
from typing import Any

import pytest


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


class InMemorySummaryDriver:
    """In-memory Neo4j double tracking Community nodes and COVERS edges."""

    def __init__(self, edges: list[dict[str, Any]]) -> None:
        self.edges = edges
        self.communities: dict[str, dict[str, Any]] = {}
        self.documents: set[str] = set()
        self.covers_links: set[tuple[str, str]] = set()
        self.write_tx_calls = 0

    def __enter__(self) -> InMemorySummaryDriver:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def session(self, database: str | None = None):
        driver = self

        class _Tx:
            def run(self, query: str, **params: Any) -> FakeResult:
                if "RETURN r.timestamp AS timestamp" in query:
                    return FakeResult(driver.edges)
                if "MERGE (c:Community {id: $community_id})" in query:
                    cid = params["community_id"]
                    driver.communities[cid] = {
                        "id": cid,
                        "topic": params["technology"],
                        "technology": params["technology"],
                        "entities": params["entities"],
                        "month": params["month"],
                        "timestamp": params["start_timestamp"],
                        "start_timestamp": params["start_timestamp"],
                        "end_timestamp": params["end_timestamp"],
                        "summary": params["summary"],
                        "source_ids": list(params["source_ids"]),
                    }
                    for sid in params["source_ids"]:
                        driver.documents.add(sid)
                        driver.covers_links.add((cid, sid))
                    return FakeResult([])
                raise AssertionError(f"Unexpected Cypher: {query}")

        class _Session:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return None

            def execute_read(self, fn, *args, **kwargs):
                return fn(_Tx(), *args, **kwargs)

            def execute_write(self, fn, *args, **kwargs):
                driver.write_tx_calls += 1
                return fn(_Tx(), *args, **kwargs)

        return _Session()

    def close(self) -> None:
        return None


@pytest.fixture
def summarise_module(monkeypatch: pytest.MonkeyPatch):
    """Import pipeline.summarise.summarise, stubbing llama_index and neo4j if absent."""
    stubbed = False
    if importlib.util.find_spec("neo4j") is None:
        stubbed = True
        fake_neo4j = types.ModuleType("neo4j")
        fake_neo4j.Driver = object
        fake_neo4j.GraphDatabase = types.SimpleNamespace(driver=lambda *a, **kw: None)
        monkeypatch.setitem(sys.modules, "neo4j", fake_neo4j)

    has_ollama = (
        importlib.util.find_spec("llama_index") is not None
        and importlib.util.find_spec("llama_index.llms") is not None
        and importlib.util.find_spec("llama_index.llms.ollama") is not None
    )
    if not has_ollama:
        stubbed = True
        llama_index_pkg = types.ModuleType("llama_index")
        llms_pkg = types.ModuleType("llama_index.llms")
        ollama_mod = types.ModuleType("llama_index.llms.ollama")

        class FakeOllama:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

            def complete(self, prompt: str):
                return types.SimpleNamespace(text="Summary paragraph.")

        ollama_mod.Ollama = FakeOllama
        llms_pkg.ollama = ollama_mod
        llama_index_pkg.llms = llms_pkg
        monkeypatch.setitem(sys.modules, "llama_index", llama_index_pkg)
        monkeypatch.setitem(sys.modules, "llama_index.llms", llms_pkg)
        monkeypatch.setitem(sys.modules, "llama_index.llms.ollama", ollama_mod)

    reset_mods = ("pipeline.summarise.summarise", "db")
    if stubbed:
        for name in reset_mods:
            sys.modules.pop(name, None)

    mod = importlib.import_module("pipeline.summarise.summarise")
    try:
        yield mod
    finally:
        if stubbed:
            for name in reset_mods:
                sys.modules.pop(name, None)


class ScriptedOllamaLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> types.SimpleNamespace:
        self.prompts.append(prompt)
        return types.SimpleNamespace(
            text="In this period, Priya Nair and Arjun Mehta debated options chronologically."
        )


def _sample_graph_edges() -> list[dict[str, Any]]:
    return [
        # Out of order intentionally
        {
            "timestamp": FakeNeo4jDateTime(
                datetime(2023, 3, 28, 11, 5, tzinfo=timezone.utc)
            ),
            "person": "Sofia Alvarez",
            "relation": "MENTIONED",
            "technology": "GCP",
            "source_id": "slack-2023-03-28-0045",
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
                datetime(2023, 5, 5, 14, 50, tzinfo=timezone.utc)
            ),
            "person": "Priya Nair",
            "relation": "ADVOCATED_FOR",
            "technology": "GCP",
            "source_id": "slack-2023-05-05-0052",
        },
        {
            "timestamp": FakeNeo4jDateTime(
                datetime(2023, 3, 10, 9, 0, tzinfo=timezone.utc)
            ),
            "person": "Marcus Chen",
            "relation": "ARGUED_AGAINST",
            "technology": "Redshift",
            "source_id": "slack-2023-03-10-0039",
        },
    ]


def test_group_edges_by_technology_and_month_sorts_chronologically(summarise_module) -> None:
    grouped = summarise_module.group_edges_by_technology_and_month(
        _sample_graph_edges()
    )

    assert list(grouped.keys()) == [
        ("GCP", "2023-03"),
        ("Redshift", "2023-03"),
        ("GCP", "2023-05"),
    ]
    assert [e["source_id"] for e in grouped[("GCP", "2023-03")]] == [
        "slack-2023-03-14-0042",
        "slack-2023-03-28-0045",
    ]


def test_build_summary_prompt_contains_exact_instruction(summarise_module) -> None:
    grouped = summarise_module.group_edges_by_technology_and_month(
        _sample_graph_edges()
    )
    prompt = summarise_module.build_summary_prompt(
        "GCP", "2023-03", grouped[("GCP", "2023-03")]
    )

    assert (
        "Summarise these events in one paragraph, keeping the main people and the order of events"
        in prompt
    )
    assert prompt.index("Priya Nair") < prompt.index("Sofia Alvarez")


def test_summarise_graph_stores_community_nodes_and_covers_links_idempotently(
    summarise_module,
) -> None:
    driver = InMemorySummaryDriver(_sample_graph_edges())
    llm = ScriptedOllamaLLM()

    first = summarise_module.summarise_graph(driver=driver, llm=llm)
    assert len(first) == 3
    assert len(llm.prompts) == 3
    assert len(driver.communities) == 3

    mar_gcp = driver.communities["community-gcp-2023-03"]
    assert mar_gcp["technology"] == "GCP"
    assert mar_gcp["month"] == "2023-03"
    assert mar_gcp["entities"] == ["GCP", "Priya Nair", "Sofia Alvarez"]
    assert mar_gcp["start_timestamp"] == "2023-03-14T10:42:00+00:00"
    assert mar_gcp["end_timestamp"] == "2023-03-28T11:05:00+00:00"
    assert mar_gcp["source_ids"] == [
        "slack-2023-03-14-0042",
        "slack-2023-03-28-0045",
    ]
    assert ("community-gcp-2023-03", "slack-2023-03-14-0042") in driver.covers_links
    assert ("community-gcp-2023-03", "slack-2023-03-28-0045") in driver.covers_links

    # Rerun leaves node and link counts unchanged
    summarise_module.summarise_graph(driver=driver, llm=llm)
    assert len(driver.communities) == 3
    assert len(driver.covers_links) == 4


def test_summarise_graph_falls_back_when_llm_returns_empty_summary(
    summarise_module,
) -> None:
    class BlankLLM:
        def complete(self, prompt: str):
            return types.SimpleNamespace(text="   ")

    driver = InMemorySummaryDriver(_sample_graph_edges()[:2])
    created = summarise_module.summarise_graph(driver=driver, llm=BlankLLM())

    assert len(created) == 1
    assert "Priya Nair" in created[0]["summary"]
    assert "slack-2023-03-14-0042" in created[0]["summary"]


def test_summarise_graph_dry_run_skips_writes(summarise_module) -> None:
    driver = InMemorySummaryDriver(_sample_graph_edges())
    llm = ScriptedOllamaLLM()

    created = summarise_module.summarise_graph(driver=driver, llm=llm, dry_run=True)

    assert len(created) == 3
    assert driver.write_tx_calls == 0
    assert driver.communities == {}
