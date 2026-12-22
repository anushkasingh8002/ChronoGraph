"""Tests for pipeline/dags/chronograph_pipeline.py."""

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
def dag_module(monkeypatch: pytest.MonkeyPatch):
    """Import chronograph_pipeline, stubbing airflow/neo4j/llama-index if absent."""
    created_stubs: list[str] = []

    if importlib.util.find_spec("airflow") is None:
        airflow_pkg = types.ModuleType("airflow")
        operators_pkg = types.ModuleType("airflow.operators")
        python_op_mod = types.ModuleType("airflow.operators.python")

        class FakeDAG:
            def __init__(
                self,
                dag_id: str,
                *,
                start_date=None,
                schedule=None,
                catchup: bool = True,
                description: str = "",
                tags: list[str] | None = None,
            ) -> None:
                self.dag_id = dag_id
                self.start_date = start_date
                self.schedule = schedule
                self.catchup = catchup
                self.description = description
                self.tags = tags or []
                self.tasks: list[FakePythonOperator] = []

            def __enter__(self) -> FakeDAG:
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                return None

            @property
            def task_dict(self) -> dict[str, FakePythonOperator]:
                return {task.task_id: task for task in self.tasks}

        class FakePythonOperator:
            def __init__(self, *, task_id: str, python_callable, dag: FakeDAG | None = None) -> None:
                self.task_id = task_id
                self.python_callable = python_callable
                self.downstream_task_ids: set[str] = set()
                self.upstream_task_ids: set[str] = set()
                if dag is not None:
                    dag.tasks.append(self)

            def __rshift__(self, other: FakePythonOperator) -> FakePythonOperator:
                self.downstream_task_ids.add(other.task_id)
                other.upstream_task_ids.add(self.task_id)
                return other

        # Track active DAG context so PythonOperator registers itself cleanly.
        active_dags: list[FakeDAG] = []
        orig_enter = FakeDAG.__enter__
        orig_exit = FakeDAG.__exit__

        def _enter(self):
            active_dags.append(self)
            return orig_enter(self)

        def _exit(self, exc_type, exc, tb):
            active_dags.pop()
            return orig_exit(self, exc_type, exc, tb)

        FakeDAG.__enter__ = _enter  # type: ignore[method-assign]
        FakeDAG.__exit__ = _exit  # type: ignore[method-assign]

        orig_op_init = FakePythonOperator.__init__

        def _op_init(self, *, task_id: str, python_callable, dag=None):
            resolved_dag = dag if dag is not None else (active_dags[-1] if active_dags else None)
            orig_op_init(self, task_id=task_id, python_callable=python_callable, dag=resolved_dag)

        FakePythonOperator.__init__ = _op_init  # type: ignore[method-assign]

        airflow_pkg.DAG = FakeDAG
        python_op_mod.PythonOperator = FakePythonOperator
        operators_pkg.python = python_op_mod
        airflow_pkg.operators = operators_pkg

        monkeypatch.setitem(sys.modules, "airflow", airflow_pkg)
        monkeypatch.setitem(sys.modules, "airflow.operators", operators_pkg)
        monkeypatch.setitem(sys.modules, "airflow.operators.python", python_op_mod)
        created_stubs.append("airflow")

    if importlib.util.find_spec("neo4j") is None:
        fake_neo4j = types.ModuleType("neo4j")
        fake_neo4j.Driver = object
        fake_neo4j.GraphDatabase = types.SimpleNamespace(driver=lambda *a, **kw: None)
        monkeypatch.setitem(sys.modules, "neo4j", fake_neo4j)
        created_stubs.append("neo4j")

    has_ollama = (
        importlib.util.find_spec("llama_index") is not None
        and importlib.util.find_spec("llama_index.llms") is not None
        and importlib.util.find_spec("llama_index.llms.ollama") is not None
    )
    if not has_ollama:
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
        created_stubs.append("llama_index")

    modules_to_reset = (
        "pipeline.dags.chronograph_pipeline",
        "pipeline.extract.run_extraction",
        "pipeline.extract.extract",
        "pipeline.load.loader",
        "pipeline.load.schema",
        "db",
    )
    for mod_name in modules_to_reset:
        sys.modules.pop(mod_name, None)

    mod = importlib.import_module("pipeline.dags.chronograph_pipeline")
    try:
        yield mod
    finally:
        if created_stubs:
            for mod_name in modules_to_reset:
                sys.modules.pop(mod_name, None)


def test_dag_definition_schedule_and_task_order(dag_module) -> None:
    dag = dag_module.dag

    assert dag.dag_id == "chronograph_pipeline"
    assert getattr(dag, "schedule", getattr(dag, "schedule_interval", None)) == "@daily"
    assert dag.catchup is False

    tasks = dag.task_dict
    assert set(tasks) == {"ingest", "extract", "load"}
    assert tasks["ingest"].python_callable is dag_module.ingest
    assert tasks["extract"].python_callable is dag_module.extract
    assert tasks["load"].python_callable is dag_module.load
    assert tasks["extract"].task_id in tasks["ingest"].downstream_task_ids
    assert tasks["load"].task_id in tasks["extract"].downstream_task_ids


def test_dag_tasks_execute_sequentially_ingest_extract_load(
    dag_module,
    tmp_path: Path,
) -> None:
    mock_dir = tmp_path / "mock"
    mock_dir.mkdir()

    slack_records = [
        {
            "id": "slack-2023-03-14-0042",
            "source": "slack",
            "author": "Priya Nair",
            "timestamp": "2023-03-14T10:42:00Z",
            "url": "https://example.slack.com/archives/C01/p1",
            "text": "I am worried Google Cloud egress pricing will hurt us.",
        }
    ]
    git_records = [
        {
            "id": "git-2023-10-14-0036",
            "source": "git",
            "author": "Elena Rostova",
            "timestamp": "2023-10-14T07:15:00Z",
            "url": "https://github.com/chronograph-org/platform/pull/436",
            "text": "Cut over Cloud SQL primary.",
        }
    ]
    jira_records = [
        {
            "id": "jira-2023-06-08-0022",
            "source": "jira",
            "author": "Sofia Alvarez",
            "timestamp": "2023-06-08T15:00:00Z",
            "url": "https://example.atlassian.net/browse/INFRA-200",
            "text": "Execute approved ADR-2023-06 migration.",
        }
    ]
    (mock_dir / "slack.json").write_text(json.dumps(slack_records), encoding="utf-8")
    (mock_dir / "git.json").write_text(json.dumps(git_records), encoding="utf-8")
    (mock_dir / "jira.json").write_text(json.dumps(jira_records), encoding="utf-8")

    staged_dir = tmp_path / "staged"
    staged_file = staged_dir / "records.json"
    raw_file = tmp_path / "triples_raw.json"
    clean_file = tmp_path / "triples_clean.json"

    ingested_count = dag_module.ingest(mock_dir=mock_dir, staged_records_path=staged_file)
    assert ingested_count == 3
    staged_records = json.loads(staged_file.read_text(encoding="utf-8"))
    assert [r["id"] for r in staged_records] == [
        "slack-2023-03-14-0042",
        "jira-2023-06-08-0022",
        "git-2023-10-14-0036",
    ]

    responses = [
        json.dumps(
            {
                "triples": [
                    {
                        "subject": "Priya",
                        "subject_type": "Person",
                        "relation": "ARGUED_AGAINST",
                        "object": "Google Cloud",
                        "object_type": "Technology",
                    }
                ]
            }
        ),
        json.dumps(
            {
                "triples": [
                    {
                        "subject": "Sofia Alvarez",
                        "subject_type": "Person",
                        "relation": "APPROVED",
                        "object": "ADR-2023-06",
                        "object_type": "Decision",
                    }
                ]
            }
        ),
        json.dumps(
            {
                "triples": [
                    {
                        "subject": "Elena Rostova",
                        "subject_type": "Person",
                        "relation": "COMMITTED_CODE",
                        "object": "Google Cloud SQL",
                        "object_type": "Technology",
                    }
                ]
            }
        ),
    ]

    class FakeLLM:
        def complete(self, prompt: str):
            return types.SimpleNamespace(text=responses.pop(0))

    extracted_count = dag_module.extract(
        staged_dir=staged_dir,
        raw_output_path=raw_file,
        llm=FakeLLM(),
    )
    assert extracted_count == 3

    store = InMemoryNeo4jStore()
    driver = FakeDriver(store)
    loaded_count = dag_module.load(
        raw_triples_path=raw_file,
        clean_triples_path=clean_file,
        staged_records_path=staged_file,
        driver=driver,
    )
    assert loaded_count == 3
    assert ("Person", "name", "Priya Nair") in store.nodes
    assert ("Technology", "name", "GCP") in store.nodes
    assert ("Technology", "name", "Cloud SQL") in store.nodes
    assert ("Decision", "id", "ADR-2023-06") in store.nodes
    jira_doc = store.nodes[("Document", "id", "jira-2023-06-08-0022")]
    assert jira_doc["author"] == "Sofia Alvarez"
    assert jira_doc["text"] == "Execute approved ADR-2023-06 migration."
    assert jira_doc["url"] == "https://example.atlassian.net/browse/INFRA-200"
    assert jira_doc["source"] == "jira"


def test_ingest_rejects_invalid_mock_dataset(dag_module, tmp_path: Path) -> None:
    bad_dir = tmp_path / "bad_mock"
    bad_dir.mkdir()
    (bad_dir / "slack.json").write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="Mock dataset validation failed"):
        dag_module.ingest(
            mock_dir=bad_dir,
            staged_records_path=tmp_path / "staged" / "records.json",
        )
