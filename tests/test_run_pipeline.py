"""End-to-end tests for run_pipeline.py (extract -> validate -> load)."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
import sys
import types
from typing import Any

import pytest

from tests.test_loader import FakeDriver, InMemoryNeo4jStore


@pytest.fixture
def pipeline_module(monkeypatch: pytest.MonkeyPatch):
    """Import run_pipeline while stubbing neo4j and llama-index only if absent."""
    stubbed_neo4j = False
    stubbed_ollama = False

    if importlib.util.find_spec("neo4j") is None:
        stubbed_neo4j = True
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
        stubbed_ollama = True
        llama_index_pkg = types.ModuleType("llama_index")
        llms_pkg = types.ModuleType("llama_index.llms")
        ollama_mod = types.ModuleType("llama_index.llms.ollama")

        class FakeOllama:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

            def complete(self, prompt: str):
                return types.SimpleNamespace(text='{"triples": []}')

        ollama_mod.Ollama = FakeOllama
        llms_pkg.ollama = ollama_mod
        llama_index_pkg.llms = llms_pkg
        monkeypatch.setitem(sys.modules, "llama_index", llama_index_pkg)
        monkeypatch.setitem(sys.modules, "llama_index.llms", llms_pkg)
        monkeypatch.setitem(sys.modules, "llama_index.llms.ollama", ollama_mod)

    for mod_name in (
        "run_pipeline",
        "pipeline.extract.run_extraction",
        "pipeline.extract.extract",
        "pipeline.load.loader",
        "pipeline.load.schema",
        "db",
    ):
        sys.modules.pop(mod_name, None)

    mod = importlib.import_module("run_pipeline")
    try:
        yield mod
    finally:
        if stubbed_neo4j or stubbed_ollama:
            for mod_name in (
                "run_pipeline",
                "pipeline.extract.run_extraction",
                "pipeline.extract.extract",
                "pipeline.load.loader",
                "pipeline.load.schema",
                "db",
            ):
                sys.modules.pop(mod_name, None)


class MockPipelineLLM:
    """Returns a mix of valid alias-containing, duplicate, and invalid triples."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def complete(self, prompt: str) -> types.SimpleNamespace:
        text = self._responses.pop(0) if self._responses else '{"triples": []}'
        return types.SimpleNamespace(text=text)


def test_run_pipeline_extract_validate_load_and_prints_counts(
    pipeline_module,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mock_dir = tmp_path / "mock"
    mock_dir.mkdir()
    records = [
        {
            "id": "slack-2023-03-14-0042",
            "source": "slack",
            "author": "Priya Nair",
            "timestamp": "2023-03-14T10:42:00Z",
            "url": "https://example.slack.com/archives/C01/p1",
            "text": "I am worried Google Cloud egress pricing will hurt us.",
        },
        {
            "id": "slack-2023-05-05-0052",
            "source": "slack",
            "author": "Priya Nair",
            "timestamp": "2023-05-05T14:50:00Z",
            "url": "https://example.slack.com/archives/C01/p2",
            "text": "I am now advocating for gcloud after reviewing CDN pricing.",
        },
    ]
    (mock_dir / "slack.json").write_text(json.dumps(records), encoding="utf-8")

    # Record 1 emits 1 valid (Google Cloud -> GCP), 1 duplicate (gcloud -> GCP), 1 bad relation.
    # Record 2 emits 1 valid (Priya -> Priya Nair, gcloud -> GCP).
    llm = MockPipelineLLM(
        [
            json.dumps(
                {
                    "triples": [
                        {
                            "subject": "Priya Nair",
                            "subject_type": "Person",
                            "relation": "ARGUED_AGAINST",
                            "object": "Google Cloud",
                            "object_type": "Technology",
                        },
                        {
                            "subject": "Priya",
                            "subject_type": "Person",
                            "relation": "ARGUED_AGAINST",
                            "object": "gcloud",
                            "object_type": "Technology",
                        },
                        {
                            "subject": "Priya Nair",
                            "subject_type": "Person",
                            "relation": "INVALID_REL",
                            "object": "AWS",
                            "object_type": "Technology",
                        },
                    ]
                }
            ),
            json.dumps(
                {
                    "triples": [
                        {
                            "subject": "Priya",
                            "subject_type": "Person",
                            "relation": "ADVOCATED_FOR",
                            "object": "gcloud",
                            "object_type": "Technology",
                        }
                    ]
                }
            ),
        ]
    )

    store = InMemoryNeo4jStore()
    driver = FakeDriver(store)
    raw_out = tmp_path / "triples_raw.json"
    clean_out = tmp_path / "triples_clean.json"

    summary = pipeline_module.run_pipeline(
        mock_dir=mock_dir,
        raw_output_path=raw_out,
        clean_output_path=clean_out,
        llm=llm,
        driver=driver,
    )

    assert summary.records_processed == 2
    assert summary.triples_extracted == 4
    assert summary.triples_rejected == 1
    assert summary.triples_valid == 2
    assert summary.triples_loaded == 2

    stdout = capsys.readouterr().out
    assert "records=2" in stdout
    assert "extracted=4" in stdout
    assert "rejected=1" in stdout
    assert "loaded=2" in stdout

    # Schema was ensured and canonical GCP node was created (not Google Cloud / gcloud).
    assert "person_name" in store.constraints
    assert ("Technology", "name", "GCP") in store.nodes
    assert ("Technology", "name", "Google Cloud") not in store.nodes
    assert ("Technology", "name", "gcloud") not in store.nodes
    assert ("Document", "id", "slack-2023-03-14-0042") in store.nodes
    assert ("Document", "id", "slack-2023-05-05-0052") in store.nodes
    doc_node = store.nodes[("Document", "id", "slack-2023-03-14-0042")]
    assert doc_node["author"] == "Priya Nair"
    assert doc_node["text"] == "I am worried Google Cloud egress pricing will hurt us."
    assert doc_node["url"] == "https://example.slack.com/archives/C01/p1"
    assert doc_node["source"] == "slack"

    clean_saved = json.loads(clean_out.read_text(encoding="utf-8"))
    assert len(clean_saved) == 2


def test_run_pipeline_cli_invokes_run_pipeline(
    pipeline_module,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mock_dir = tmp_path / "mock"
    mock_dir.mkdir()
    (mock_dir / "slack.json").write_text(
        json.dumps(
            [
                {
                    "id": "slack-2023-01-01-0001",
                    "source": "slack",
                    "author": "Arjun Mehta",
                    "timestamp": "2023-01-01T10:00:00Z",
                    "url": "https://example.slack.com/archives/C01/p1",
                    "text": "Evaluating GCP GKE.",
                }
            ]
        ),
        encoding="utf-8",
    )

    store = InMemoryNeo4jStore()
    fake_driver = FakeDriver(store)
    fake_llm = MockPipelineLLM(
        [
            json.dumps(
                {
                    "triples": [
                        {
                            "subject": "Arjun",
                            "subject_type": "Person",
                            "relation": "ADVOCATED_FOR",
                            "object": "Google Cloud",
                            "object_type": "Technology",
                        }
                    ]
                }
            )
        ]
    )

    monkeypatch.setattr("pipeline.extract.run_extraction.get_llm", lambda **kw: fake_llm)
    monkeypatch.setattr("pipeline.load.schema.get_driver", lambda: fake_driver)
    monkeypatch.setattr("pipeline.load.loader.get_driver", lambda: fake_driver)

    exit_code = pipeline_module.main(
        [
            "--mock-dir",
            str(mock_dir),
            "--raw-output",
            str(tmp_path / "raw.json"),
            "--clean-output",
            str(tmp_path / "clean.json"),
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "records=1 extracted=1 rejected=0 loaded=1" in out
