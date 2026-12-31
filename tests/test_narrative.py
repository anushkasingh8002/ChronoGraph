"""Tests for backend/app/narrative.py and citation checking."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import subprocess
import sys
import types
from typing import Any
import warnings

import pytest


@pytest.fixture
def narrative_module(monkeypatch: pytest.MonkeyPatch):
    """Import backend.app.narrative, stubbing langchain_openai only if absent."""
    stubbed = False
    captured_kwargs: list[dict[str, Any]] = []

    if importlib.util.find_spec("langchain_openai") is None:
        stubbed = True
        fake_lc_openai = types.ModuleType("langchain_openai")

        class FakeChatOpenAI:
            def __init__(self, **kwargs: Any) -> None:
                captured_kwargs.append(kwargs)
                self.kwargs = kwargs

            def invoke(self, prompt: str):
                return types.SimpleNamespace(content="")

        fake_lc_openai.ChatOpenAI = FakeChatOpenAI
        monkeypatch.setitem(sys.modules, "langchain_openai", fake_lc_openai)
        for mod_name in ("backend.app.narrative", "backend.app.llm"):
            sys.modules.pop(mod_name, None)

    mod = importlib.import_module("backend.app.narrative")
    if not stubbed:
        llm_mod = importlib.import_module("backend.app.llm")

        class SpyChatOpenAI:
            def __init__(self, **kwargs: Any) -> None:
                captured_kwargs.append(kwargs)
                self.kwargs = kwargs

        monkeypatch.setattr(llm_mod, "ChatOpenAI", SpyChatOpenAI)

    try:
        yield mod, captured_kwargs
    finally:
        if stubbed:
            for mod_name in ("backend.app.narrative", "backend.app.llm"):
                sys.modules.pop(mod_name, None)


class ScriptedNarrativeLLM:
    def __init__(self, response: str) -> None:
        self._response = response
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> types.SimpleNamespace:
        self.prompts.append(prompt)
        return types.SimpleNamespace(content=self._response)


def _sample_events() -> list[dict[str, str]]:
    # Intentionally unsorted input to verify chronological sorting in prompt
    return [
        {
            "timestamp": "2023-06-08T14:30:00Z",
            "person": "Sofia Alvarez",
            "relation": "APPROVED",
            "technology": "ADR-2023-06",
            "source_id": "slack-2023-06-08-0058",
        },
        {
            "timestamp": "2023-03-14T10:42:00Z",
            "person": "Priya Nair",
            "relation": "ARGUED_AGAINST",
            "technology": "GCP",
            "source_id": "slack-2023-03-14-0042",
        },
        {
            "timestamp": "2023-05-05T14:50:00Z",
            "person": "Priya Nair",
            "relation": "ADVOCATED_FOR",
            "technology": "GCP",
            "source_id": "slack-2023-05-05-0052",
        },
    ]


def test_get_llm_uses_gpt4o_prose_mode(
    narrative_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod, captured_kwargs = narrative_module
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    monkeypatch.delenv("CHAT_LLM_PROVIDER", raising=False)

    mod.get_llm()

    assert captured_kwargs[-1]["model"] == "gpt-4o"
    assert captured_kwargs[-1]["api_key"] == "sk-test-123"
    assert "model_kwargs" not in captured_kwargs[-1]


def test_get_llm_uses_gemini_when_configured(
    narrative_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod, captured_kwargs = narrative_module
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-key")
    monkeypatch.delenv("CHAT_LLM_PROVIDER", raising=False)

    mod.get_llm()

    assert captured_kwargs[-1]["model"] == "gemini-flash-latest"
    assert captured_kwargs[-1]["api_key"] == "AIza-test-key"
    assert (
        captured_kwargs[-1]["base_url"]
        == "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    assert "model_kwargs" not in captured_kwargs[-1]


def test_build_narrative_prompt_sorts_oldest_first_and_enforces_rules(
    narrative_module,
) -> None:
    mod, _ = narrative_module
    prompt = mod.build_narrative_prompt(
        "Why did we switch from AWS to GCP in 2023?",
        _sample_events(),
    )

    assert "Using ONLY the events below" in prompt
    assert "chronological narrative" in prompt
    assert "square brackets" in prompt
    assert "If the events are not enough, say so" in prompt

    pos_mar = prompt.index("slack-2023-03-14-0042")
    pos_may = prompt.index("slack-2023-05-05-0052")
    pos_jun = prompt.index("slack-2023-06-08-0058")
    assert pos_mar < pos_may < pos_jun


def test_generate_narrative_calls_llm_and_handles_empty_events(
    narrative_module,
) -> None:
    mod, _ = narrative_module
    expected = (
        "In March 2023, Priya Nair raised concerns about GCP [slack-2023-03-14-0042]. "
        "After CDN pricing updates in May, she advocated for GCP [slack-2023-05-05-0052]. "
        "Sofia Alvarez approved ADR-2023-06 in June [slack-2023-06-08-0058]."
    )
    llm = ScriptedNarrativeLLM(expected)

    answer = mod.generate_narrative(
        "Why did we switch from AWS to GCP in 2023?",
        _sample_events(),
        llm=llm,
    )
    assert answer == expected
    assert len(llm.prompts) == 1

    # Empty events returns insufficient-events message without invoking the LLM
    empty_answer = mod.generate_narrative("Why did we switch?", [], llm=llm)
    assert "not enough" in empty_answer.lower()
    assert len(llm.prompts) == 1


def test_extract_citations_finds_tags_and_ignores_prose_and_links(
    narrative_module,
) -> None:
    mod, _ = narrative_module
    answer = (
        "Early concerns surfaced in March [slack-2023-03-14-0042]. "
        "See [full thread](https://example.slack.com/p1) and [internal note] for context. "
        "Stance changed in May [slack-2023-05-05-0052], and migration started [git-2023-10-14-0036, jira-2023-06-08-0022]. "
        "Repeated reference [slack-2023-03-14-0042]."
    )

    citations = mod.extract_citations(answer)

    assert citations == [
        "slack-2023-03-14-0042",
        "slack-2023-05-05-0052",
        "git-2023-10-14-0036",
        "jira-2023-06-08-0022",
    ]


def test_check_citations_validates_against_events_and_returns_invalid_ids(
    narrative_module,
) -> None:
    mod, _ = narrative_module
    events = _sample_events()

    valid_answer = (
        "Priya initially argued against GCP [slack-2023-03-14-0042]. "
        "She later advocated for GCP [slack-2023-05-05-0052]. "
        "Sofia approved the ADR [slack-2023-06-08-0058]."
    )
    assert mod.check_citations(valid_answer, events) == []

    hallucinated_answer = (
        "Priya argued against GCP [slack-2023-03-14-0042]. "
        "Arjun pushed code in April [git-9999-04-01-9999]. "
        "An unverified decision was made [jira-fake-0001] and cited twice [git-9999-04-01-9999]."
    )
    assert mod.check_citations(hallucinated_answer, events) == [
        "git-9999-04-01-9999",
        "jira-fake-0001",
    ]


def test_check_citations_validates_community_summary_source_ids(
    narrative_module,
) -> None:
    mod, _ = narrative_module
    community_events = [
        {
            "timestamp": "2023-03-14T10:42:00Z",
            "person": "GCP",
            "relation": "SUMMARISED",
            "technology": "GCP",
            "source_id": "slack-2023-03-14-0042",
            "source_ids": ["slack-2023-03-14-0042", "slack-2023-03-28-0045"],
            "summary": "Priya raised egress pricing and Sofia obtained CDN discounts.",
        }
    ]

    prompt = mod.build_narrative_prompt("Summarise March 2023", community_events)
    assert "slack-2023-03-28-0045" in prompt

    answer = (
        "Priya raised egress concerns [slack-2023-03-14-0042]. "
        "Sofia secured a Cloud CDN discount [slack-2023-03-28-0045]. "
        "Unverified claim [slack-fake-1]."
    )
    assert mod.check_citations(answer, community_events) == ["slack-fake-1"]


def test_importing_backend_llm_emits_no_pydantic_v1_warning(narrative_module) -> None:
    if importlib.util.find_spec("langchain_openai") is not None:
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-c", "import backend.app.llm"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            importlib.reload(importlib.import_module("backend.app.llm"))
        assert caught == []
