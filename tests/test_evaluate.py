"""Tests for tests/evaluate.py and evaluation datasets in data/."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import types
from typing import Any

from fastapi.testclient import TestClient
import pytest

from backend.app.memory import SessionMemory
from pipeline.validate.validate import ALLOWED_ENTITY_TYPES, ALLOWED_RELATIONS
from tests.evaluate import (
    DEFAULT_LABELLED_PATH,
    DEFAULT_QUESTIONS_PATH,
    canonical_triple_key,
    check_citations_valid,
    check_key_facts,
    check_time_order,
    evaluate_chat_questions,
    evaluate_extraction,
    format_summary_table,
    run_evaluation,
)


class _FakeNeo4jDateTime:
    def __init__(self, dt: datetime) -> None:
        self._dt = dt

    def isoformat(self) -> str:
        return self._dt.isoformat()

    def to_native(self) -> datetime:
        return self._dt


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def __iter__(self):
        return iter(self._rows)


class _FakeTx:
    def __init__(self, driver: _FakeChatDriver) -> None:
        self._driver = driver

    def run(self, query: str, **params: Any) -> _FakeResult:
        if "MATCH (c:Community)" in query:
            return _FakeResult([])

        entities = set(params.get("entities") or [])
        start = datetime.fromisoformat(params["start_date"]) if params.get("start_date") else None
        end = datetime.fromisoformat(params["end_date"]) if params.get("end_date") else None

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
        return _FakeResult(matched)


class _FakeSession:
    def __init__(self, driver: _FakeChatDriver) -> None:
        self._driver = driver

    def __enter__(self) -> _FakeSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def execute_read(self, fn, *args: Any, **kwargs: Any) -> Any:
        return fn(_FakeTx(self._driver), *args, **kwargs)


class _FakeChatDriver:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events

    def session(self, database: str | None = None) -> _FakeSession:
        return _FakeSession(self)


class _ScriptedLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def invoke(self, prompt: str) -> types.SimpleNamespace:
        content = self._responses.pop(0) if self._responses else ""
        return types.SimpleNamespace(content=content)


class _FakeOllamaLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def complete(self, prompt: str) -> types.SimpleNamespace:
        text = self._responses.pop(0) if self._responses else '{"triples": []}'
        return types.SimpleNamespace(text=text)


@pytest.fixture
def chat_app(monkeypatch: pytest.MonkeyPatch):
    """Load backend.app.main with lightweight stubs if optional packages are absent."""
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

        class _FakeChatOpenAI:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

            def invoke(self, prompt: str) -> types.SimpleNamespace:
                return types.SimpleNamespace(content="{}")

        fake_lc_openai.ChatOpenAI = _FakeChatOpenAI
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
        yield main_mod
    finally:
        main_mod.app.dependency_overrides.clear()
        if stubbed:
            for mod_name in reset_mods:
                sys.modules.pop(mod_name, None)


def test_data_files_match_schema_and_mock_records() -> None:
    questions = json.loads(DEFAULT_QUESTIONS_PATH.read_text(encoding="utf-8"))
    assert isinstance(questions, list)
    assert len(questions) >= 15

    seen_qids: set[str] = set()
    for item in questions:
        assert isinstance(item["id"], str) and item["id"]
        assert item["id"] not in seen_qids
        seen_qids.add(item["id"])
        assert isinstance(item["question"], str) and item["question"]
        assert isinstance(item["expected_key_facts"], list) and item["expected_key_facts"]
        assert isinstance(item["expected_order"], list)
        assert isinstance(item["session_id"], str) and item["session_id"]

    mock_by_id: dict[str, dict[str, Any]] = {}
    for source_name in ("slack.json", "git.json", "jira.json"):
        records = json.loads(
            (DEFAULT_LABELLED_PATH.parent / "mock" / source_name).read_text(encoding="utf-8")
        )
        for rec in records:
            mock_by_id[rec["id"]] = rec

    labelled = json.loads(DEFAULT_LABELLED_PATH.read_text(encoding="utf-8"))
    assert isinstance(labelled, list)
    assert len(labelled) == 30

    noise_count = 0
    seen_relations: set[str] = set()
    seen_types: set[str] = set()
    for item in labelled:
        rec = mock_by_id[item["id"]]
        for field in ("source", "author", "timestamp", "url", "text"):
            assert item[field] == rec[field]
        expected_triples = item["expected_triples"]
        assert isinstance(expected_triples, list)
        if not expected_triples:
            noise_count += 1
        for triple in expected_triples:
            assert triple["relation"] in ALLOWED_RELATIONS
            assert triple["subject_type"] in ALLOWED_ENTITY_TYPES
            assert triple["object_type"] in ALLOWED_ENTITY_TYPES
            seen_relations.add(triple["relation"])
            seen_types.add(triple["subject_type"])
            seen_types.add(triple["object_type"])

    assert noise_count == 6
    assert seen_relations == set(ALLOWED_RELATIONS)
    assert {"Person", "Technology", "Decision"} <= seen_types


def test_check_time_order_and_helper_checks() -> None:
    events = [
        {
            "timestamp": "2022-03-14T10:00:00+00:00",
            "person": "Marcus Chen",
            "relation": "PROPOSED",
            "technology": "GCP",
            "source_id": "slack-009",
        },
        {
            "timestamp": "2022-06-27T11:00:00+00:00",
            "person": "Priya Nair",
            "relation": "ARGUED_AGAINST",
            "technology": "GCP",
            "source_id": "slack-025",
        },
    ]

    assert check_time_order(events, ["Marcus Chen", "Priya Nair"]) is True
    assert check_time_order(events, ["Google Cloud", "slack-025"]) is True
    assert check_time_order(events, ["Priya Nair", "Marcus Chen"]) is False
    assert check_time_order(list(reversed(events)), []) is False
    assert check_time_order([], ["Marcus Chen"]) is False
    assert check_time_order([], []) is True

    matched, total, missing = check_key_facts(
        "Marcus Chen proposed migrating to GCP due to costs.",
        ["Marcus", "GCP", "Terraform"],
    )
    assert (matched, total) == (2, 3)
    assert missing == ["Terraform"]

    assert check_citations_valid(
        {"events": events, "citations": ["slack-009"], "invalid_citations": []}
    ) is True
    assert check_citations_valid(
        {"events": events, "citations": ["slack-009"], "invalid_citations": ["slack-999"]}
    ) is False
    assert check_citations_valid(
        {"events": events, "citations": [], "invalid_citations": []}
    ) is False
    assert check_citations_valid(
        {"events": [], "citations": [], "invalid_citations": []}
    ) is True


def test_evaluate_chat_questions_with_testclient_and_followups(
    chat_app, tmp_path: Path
) -> None:
    events = [
        {
            "timestamp": _FakeNeo4jDateTime(datetime(2022, 3, 14, 10, 0, tzinfo=timezone.utc)),
            "person": "Marcus Chen",
            "relation": "PROPOSED",
            "technology": "GCP",
            "source_id": "slack-009",
        },
        {
            "timestamp": _FakeNeo4jDateTime(datetime(2022, 6, 27, 11, 0, tzinfo=timezone.utc)),
            "person": "Priya Nair",
            "relation": "ARGUED_AGAINST",
            "technology": "GCP",
            "source_id": "slack-025",
        },
    ]
    driver = _FakeChatDriver(events)
    intent_llm = _ScriptedLLM(
        [
            '{"intent": "why", "entities": ["Google Cloud"], "start_date": "2022-01-01", "end_date": "2022-12-31"}',
            '{"intent": "who", "entities": [], "start_date": null, "end_date": null}',
            '{"intent": "timeline", "entities": ["GCP"], "start_date": "2022-01-01", "end_date": "2022-12-31"}',
        ]
    )
    narrative_llm = _ScriptedLLM(
        [
            "Marcus Chen proposed GCP in March 2022 [slack-009]. Priya Nair argued against GCP [slack-025].",
            "Priya Nair disagreed with the GCP proposal [slack-025].",
            "Marcus Chen proposed GCP [slack-009] and someone invented [slack-999].",
        ]
    )

    chat_app.app.dependency_overrides[chat_app.get_db_driver] = lambda: driver
    chat_app.app.dependency_overrides[chat_app.get_intent_llm] = lambda: intent_llm
    chat_app.app.dependency_overrides[chat_app.get_narrative_llm] = lambda: narrative_llm

    questions_file = tmp_path / "questions.json"
    questions_file.write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "question": "Why did the team consider Google Cloud in 2022?",
                    "expected_key_facts": ["Marcus", "GCP", "Priya"],
                    "expected_order": ["slack-009", "slack-025"],
                    "session_id": "sess-follow",
                },
                {
                    "id": "q2",
                    "question": "Who disagreed?",
                    "expected_key_facts": ["Priya"],
                    "expected_order": ["Priya Nair"],
                    "session_id": "sess-follow",
                },
                {
                    "id": "q3",
                    "question": "Give the 2022 GCP timeline.",
                    "expected_key_facts": ["Marcus"],
                    "expected_order": ["slack-009"],
                    "session_id": "sess-bad-cite",
                },
            ]
        ),
        encoding="utf-8",
    )

    with TestClient(chat_app.app) as client:
        report = evaluate_chat_questions(questions_file, client=client)

    assert report["summary"]["total_questions"] == 3
    assert report["summary"]["time_order_pass_count"] == 3
    assert report["summary"]["key_facts_pass_count"] == 3
    assert report["summary"]["citations_valid_pass_count"] == 2

    q1, q2, q3 = report["questions"]
    assert q1["events_in_time_order_label"] == "yes"
    assert q1["key_facts_present"] == "3/3"
    assert q1["all_citations_valid_label"] == "yes"
    assert q2["event_count"] == 2  # Inherited entities and dates from sess-follow
    assert q3["all_citations_valid"] is False
    assert q3["invalid_citations"] == ["slack-999"]


def test_evaluate_extraction_precision_recall_and_hallucination_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_file = tmp_path / "labelled.json"
    sample_rows = [
        {
            "id": "slack-001",
            "source": "slack",
            "author": "Marcus Chen",
            "timestamp": "2022-03-14T10:00:00+00:00",
            "url": "https://slack.example.com/1",
            "text": "Should we evaluate Google Cloud for cost savings?",
            "expected_triples": [
                {
                    "subject": "Marcus Chen",
                    "subject_type": "Person",
                    "relation": "PROPOSED",
                    "object": "GCP",
                    "object_type": "Technology",
                },
                {
                    "subject": "Marcus Chen",
                    "subject_type": "Person",
                    "relation": "MENTIONED",
                    "object": "AWS",
                    "object_type": "Technology",
                },
            ],
        },
        {
            "id": "slack-noise",
            "source": "slack",
            "author": "Elena Novak",
            "timestamp": "2022-03-15T09:00:00+00:00",
            "url": "https://slack.example.com/2",
            "text": "Coffee machine is fixed.",
            "expected_triples": [],
        },
    ]
    sample_file.write_text(json.dumps(sample_rows), encoding="utf-8")

    # Test alias normalisation ("Google Cloud" -> "GCP") + 1 missed edge (FN=1) + 1 noise hallucination (FP=1)
    assert canonical_triple_key(
        {
            "subject": "Marcus Chen",
            "subject_type": "Person",
            "relation": "PROPOSED",
            "object": "Google Cloud",
            "object_type": "Technology",
        }
    ) == canonical_triple_key(sample_rows[0]["expected_triples"][0])

    has_ollama_pkg = importlib.util.find_spec("llama_index") is not None and (
        importlib.util.find_spec("llama_index.llms.ollama") is not None
    )
    if not has_ollama_pkg:
        fake_root = types.ModuleType("llama_index")
        fake_llms = types.ModuleType("llama_index.llms")
        fake_ollama = types.ModuleType("llama_index.llms.ollama")
        fake_ollama.Ollama = object
        monkeypatch.setitem(sys.modules, "llama_index", fake_root)
        monkeypatch.setitem(sys.modules, "llama_index.llms", fake_llms)
        monkeypatch.setitem(sys.modules, "llama_index.llms.ollama", fake_ollama)
        monkeypatch.delitem(sys.modules, "pipeline.extract.extract", raising=False)
        existing_extract = None
    else:
        existing_extract = sys.modules.get("pipeline.extract.extract")

    fake_llm = _FakeOllamaLLM(
        [
            json.dumps(
                {
                    "triples": [
                        {
                            "subject": "Marcus Chen",
                            "subject_type": "Person",
                            "relation": "PROPOSED",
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
                            "subject": "Elena Novak",
                            "subject_type": "Person",
                            "relation": "MENTIONED",
                            "object": "Kubernetes",
                            "object_type": "Technology",
                        }
                    ]
                }
            ),
        ]
    )

    try:
        metrics = evaluate_extraction(sample_file, llm=fake_llm)
    finally:
        if not has_ollama_pkg and existing_extract is None:
            sys.modules.pop("pipeline.extract.extract", None)
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 1, 1)
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["hallucinated_edge_rate"] == 0.5
    assert metrics["noise_record_count"] == 1
    assert metrics["hallucinations_on_noise"] == 1

    # Also test --predictions flat list mode (matches data/triples_raw.json format)
    preds_file = tmp_path / "preds.json"
    preds_file.write_text(
        json.dumps(
            [
                {
                    "source_id": "slack-001",
                    "subject": "Marcus Chen",
                    "subject_type": "Person",
                    "relation": "PROPOSED",
                    "object": "Google Cloud",
                    "object_type": "Technology",
                },
                {
                    "source_id": "slack-noise",
                    "subject": "Elena Novak",
                    "subject_type": "Person",
                    "relation": "MENTIONED",
                    "object": "Kubernetes",
                    "object_type": "Technology",
                },
            ]
        ),
        encoding="utf-8",
    )
    preds_metrics = evaluate_extraction(sample_file, predictions_path=preds_file)
    assert preds_metrics["precision"] == 0.5
    assert preds_metrics["recall"] == 0.5
    assert preds_metrics["hallucinated_edge_rate"] == 0.5


def test_run_evaluation_prints_table_and_writes_results_json(
    chat_app, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    events = [
        {
            "timestamp": _FakeNeo4jDateTime(datetime(2022, 3, 14, 10, 0, tzinfo=timezone.utc)),
            "person": "Marcus Chen",
            "relation": "PROPOSED",
            "technology": "GCP",
            "source_id": "slack-009",
        }
    ]
    driver = _FakeChatDriver(events)
    intent_llm = _ScriptedLLM(
        ['{"intent": "why", "entities": ["GCP"], "start_date": "2022-01-01", "end_date": "2022-12-31"}']
    )
    narrative_llm = _ScriptedLLM(["Marcus Chen proposed GCP [slack-009]."])
    chat_app.app.dependency_overrides[chat_app.get_db_driver] = lambda: driver
    chat_app.app.dependency_overrides[chat_app.get_intent_llm] = lambda: intent_llm
    chat_app.app.dependency_overrides[chat_app.get_narrative_llm] = lambda: narrative_llm

    questions_file = tmp_path / "q.json"
    questions_file.write_text(
        json.dumps(
            [
                {
                    "id": "q01",
                    "question": "Who proposed GCP?",
                    "expected_key_facts": ["Marcus Chen", "GCP"],
                    "expected_order": ["slack-009"],
                }
            ]
        ),
        encoding="utf-8",
    )

    sample_file = tmp_path / "sample.json"
    sample_file.write_text(
        json.dumps(
            [
                {
                    "id": "slack-009",
                    "source": "slack",
                    "author": "Marcus Chen",
                    "timestamp": "2022-03-14T10:00:00+00:00",
                    "url": "https://slack.example.com/9",
                    "text": "I propose GCP.",
                    "expected_triples": [
                        {
                            "subject": "Marcus Chen",
                            "subject_type": "Person",
                            "relation": "PROPOSED",
                            "object": "GCP",
                            "object_type": "Technology",
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    out_path = tmp_path / "results.json"
    with TestClient(chat_app.app) as client:
        report = run_evaluation(
            questions_path=questions_file,
            labelled_path=sample_file,
            output_path=out_path,
            client=client,
            extractor=lambda rec: rec["expected_triples"],
        )

    stdout = capsys.readouterr().out
    assert "ChronoGraph /chat Evaluation" in stdout
    assert "ChronoGraph Extraction Evaluation" in stdout
    assert "100.00%" in stdout
    assert format_summary_table(report).strip() in stdout

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert "generated_at" in saved
    assert saved["chat"]["summary"]["total_questions"] == 1
    assert saved["extraction"]["precision"] == 1.0
    assert saved["extraction"]["recall"] == 1.0
    assert saved["extraction"]["hallucinated_edge_rate"] == 0.0
