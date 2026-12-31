"""Tests for pipeline/extract/extract.py and pipeline/extract/run_extraction.py."""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
from pathlib import Path
import sys
import types
from typing import Any

import pytest

MOCK_DIR = Path(__file__).resolve().parent.parent / "data" / "mock"


@pytest.fixture
def extract_modules(monkeypatch: pytest.MonkeyPatch):
    """Import extract and run_extraction, stubbing llama-index-llms-ollama if absent."""
    stubbed = False
    has_ollama = (
        importlib.util.find_spec("llama_index") is not None
        and importlib.util.find_spec("llama_index.llms") is not None
        and importlib.util.find_spec("llama_index.llms.ollama") is not None
    )
    ollama_calls: list[dict[str, Any]] = []

    if not has_ollama:
        stubbed = True

        class FakeOllama:
            def __init__(self, **kwargs: Any) -> None:
                ollama_calls.append(kwargs)
                self.kwargs = kwargs

            def complete(self, prompt: str):  # pragma: no cover - overridden in tests
                return types.SimpleNamespace(text='{"triples": []}')

        llama_index_pkg = types.ModuleType("llama_index")
        llms_pkg = types.ModuleType("llama_index.llms")
        ollama_mod = types.ModuleType("llama_index.llms.ollama")
        ollama_mod.Ollama = FakeOllama
        llms_pkg.ollama = ollama_mod
        llama_index_pkg.llms = llms_pkg

        monkeypatch.setitem(sys.modules, "llama_index", llama_index_pkg)
        monkeypatch.setitem(sys.modules, "llama_index.llms", llms_pkg)
        monkeypatch.setitem(sys.modules, "llama_index.llms.ollama", ollama_mod)
        for mod_name in ("pipeline.extract.run_extraction", "pipeline.extract.extract"):
            sys.modules.pop(mod_name, None)

    extract_mod = importlib.import_module("pipeline.extract.extract")
    run_mod = importlib.import_module("pipeline.extract.run_extraction")
    try:
        yield extract_mod, run_mod, ollama_calls
    finally:
        if stubbed:
            for mod_name in ("pipeline.extract.run_extraction", "pipeline.extract.extract"):
                sys.modules.pop(mod_name, None)


class ScriptedLLM:
    """Fake LLM returning scripted responses while recording prompts."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = list(responses or [])
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> types.SimpleNamespace:
        self.prompts.append(prompt)
        text = self._responses.pop(0) if self._responses else '{"triples": []}'
        return types.SimpleNamespace(text=text)


def _sample_record() -> dict[str, str]:
    return {
        "id": "slack-2023-03-14-0042",
        "source": "slack",
        "author": "Priya Nair",
        "timestamp": "2023-03-14T10:42:00Z",
        "url": "https://example.slack.com/archives/C01INFRA/p1678790520",
        "text": "I am worried GCP egress pricing will hurt us. AWS is cheaper for our traffic.",
    }


def test_get_llm_uses_llama3_json_mode_and_env_url(
    extract_modules,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extract_mod, _, ollama_calls = extract_modules
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama-host:11434")

    if ollama_calls or hasattr(extract_mod.Ollama, "__mro__"):
        captured: list[dict[str, Any]] = []
        if not ollama_calls:
            # Real llama-index installed: capture kwargs cleanly.
            class SpyOllama:
                def __init__(self, **kwargs: Any) -> None:
                    captured.append(kwargs)

            monkeypatch.setattr(extract_mod, "Ollama", SpyOllama)
        extract_mod.get_llm()
        kwargs = ollama_calls[-1] if ollama_calls else captured[-1]
        assert kwargs["model"] == "llama3"
        assert kwargs["base_url"] == "http://ollama-host:11434"
        assert kwargs["json_mode"] is True


def test_build_prompt_includes_constraints_and_handles_braces(extract_modules) -> None:
    extract_mod, _, _ = extract_modules
    record = _sample_record() | {"text": "Config snippet {key: value} mentions GCP."}

    prompt = extract_mod.build_prompt(record)
    strict_prompt = extract_mod.build_prompt(record, strict=True)

    for rel in (
        "ADVOCATED_FOR",
        "ARGUED_AGAINST",
        "COMMITTED_CODE",
        "PROPOSED",
        "APPROVED",
        "MENTIONED",
    ):
        assert rel in prompt
    for entity_type in ("Person", "Technology", "Team", "Decision"):
        assert entity_type in prompt
    assert '{"triples": []}' in prompt
    assert "Priya Nair" in prompt
    assert "{key: value}" in prompt
    assert "STRICT JSON MODE RETRY" in strict_prompt
    assert len(strict_prompt) > len(prompt)


def test_extract_triples_overwrites_metadata_from_record(extract_modules) -> None:
    extract_mod, _, _ = extract_modules
    llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "triples": [
                        {
                            "subject": "Priya Nair",
                            "subject_type": "Person",
                            "relation": "ARGUED_AGAINST",
                            "object": "GCP",
                            "object_type": "Technology",
                            "timestamp": "1999-01-01T00:00:00Z",
                            "source_id": "hallucinated-id",
                        }
                    ]
                }
            )
        ]
    )

    triples = extract_mod.extract_triples(_sample_record(), llm=llm)

    assert len(llm.prompts) == 1
    assert triples == [
        {
            "subject": "Priya Nair",
            "subject_type": "Person",
            "relation": "ARGUED_AGAINST",
            "object": "GCP",
            "object_type": "Technology",
            "timestamp": "2023-03-14T10:42:00Z",
            "source_id": "slack-2023-03-14-0042",
        }
    ]


def test_extract_triples_retries_once_with_stricter_prompt_on_invalid_json(
    extract_modules,
    caplog: pytest.LogCaptureFixture,
) -> None:
    extract_mod, _, _ = extract_modules
    llm = ScriptedLLM(
        [
            "Sure! Here is the JSON: ```json\n{\"triples\": []}\n```",
            json.dumps(
                {
                    "triples": [
                        {
                            "subject": "Priya Nair",
                            "subject_type": "Person",
                            "relation": "ADVOCATED_FOR",
                            "object": "AWS",
                            "object_type": "Technology",
                        }
                    ]
                }
            ),
        ]
    )

    with caplog.at_level(logging.WARNING):
        triples = extract_mod.extract_triples(_sample_record(), llm=llm)

    assert len(llm.prompts) == 2
    assert "STRICT JSON MODE RETRY" not in llm.prompts[0]
    assert "STRICT JSON MODE RETRY" in llm.prompts[1]
    assert len(triples) == 1
    assert triples[0]["object"] == "AWS"
    assert triples[0]["source_id"] == "slack-2023-03-14-0042"
    assert "retrying with strict prompt" in caplog.text


def test_extract_triples_skips_and_logs_when_retry_also_invalid_json(
    extract_modules,
    caplog: pytest.LogCaptureFixture,
) -> None:
    extract_mod, _, _ = extract_modules
    llm = ScriptedLLM(
        [
            "not json at all",
            '{"wrong_key": []}',
        ]
    )

    with caplog.at_level(logging.ERROR):
        triples = extract_mod.extract_triples(_sample_record(), llm=llm)

    assert triples == []
    assert len(llm.prompts) == 2
    assert "Skipping record slack-2023-03-14-0042" in caplog.text


def test_run_extraction_processes_all_mock_records_and_writes_output(
    extract_modules,
    tmp_path: Path,
) -> None:
    _, run_mod, _ = extract_modules

    class RecordingLLM:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, prompt: str) -> types.SimpleNamespace:
            self.calls += 1
            if self.calls % 5 == 0:
                return types.SimpleNamespace(text='{"triples": []}')
            return types.SimpleNamespace(
                text=json.dumps(
                    {
                        "triples": [
                            {
                                "subject": "Arjun Mehta",
                                "subject_type": "Person",
                                "relation": "MENTIONED",
                                "object": "GCP",
                                "object_type": "Technology",
                            }
                        ]
                    }
                )
            )

    llm = RecordingLLM()
    output_file = tmp_path / "data" / "triples_raw.json"

    summary = run_mod.run_extraction(
        mock_dir=MOCK_DIR,
        output_path=output_file,
        llm=llm,
    )

    assert summary.records_processed == 200
    assert summary.triples_extracted == 160
    assert llm.calls == 200
    assert output_file.is_file()

    saved = json.loads(output_file.read_text(encoding="utf-8"))
    assert len(saved) == 160
    timestamps = [item["timestamp"] for item in saved]
    assert timestamps == sorted(timestamps)
    assert all(item["source_id"] for item in saved)


def test_run_extraction_cli_respects_limit(
    extract_modules,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, run_mod, _ = extract_modules
    fake_llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "triples": [
                        {
                            "subject": "Sofia Alvarez",
                            "subject_type": "Person",
                            "relation": "MENTIONED",
                            "object": "AWS",
                            "object_type": "Technology",
                        }
                    ]
                }
            )
            for _ in range(5)
        ]
    )
    monkeypatch.setattr(run_mod, "get_llm", lambda **kwargs: fake_llm)

    output_file = tmp_path / "triples_raw.json"
    exit_code = run_mod.main(
        [
            "--mock-dir",
            str(MOCK_DIR),
            "--output",
            str(output_file),
            "--limit",
            "5",
        ]
    )

    assert exit_code == 0
    assert len(fake_llm.prompts) == 5
    saved = json.loads(output_file.read_text(encoding="utf-8"))
    assert len(saved) == 5
