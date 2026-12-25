"""Chronological narrative generation and citation verification for ChronoGraph."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
import re
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.llm import DEFAULT_LLM_MODEL, get_chat_llm, invoke_llm_text
from backend.app.timestamps import serialise_timestamp, timestamp_sort_key

BRACKET_GROUP_RE = re.compile(r"\[([^\[\]\n]+)\](?!\()")
SOURCE_ID_TOKEN_RE = re.compile(r"^[A-Za-z0-9]+(?:[-_.:][A-Za-z0-9]+)*$")

INSUFFICIENT_EVENTS_MESSAGE = (
    "There are not enough recorded events to answer this question."
)

NARRATIVE_PROMPT_TEMPLATE = (
    "You are a historian of an engineering organisation.\n"
    "Using ONLY the events below, write a chronological narrative that answers the question.\n"
    "After every factual sentence put the source id in square brackets, like [slack-2023-03-14-0042].\n"
    "Do not state anything that is not supported by an event. "
    "If the events are not enough, say so.\n"
    "\n"
    "Question: {question}\n"
    "Events (oldest first):\n"
    "{events}"
)


def get_llm(
    model: str = DEFAULT_LLM_MODEL,
    *,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> Any:
    """Create a LangChain ChatOpenAI instance for narrative prose generation."""
    return get_chat_llm(
        model=model,
        json_mode=False,
        api_key=api_key,
        temperature=temperature,
    )


def _format_event_line(event: Mapping[str, Any]) -> str:
    timestamp = serialise_timestamp(event.get("timestamp")) or "unknown-time"
    person = str(event.get("person") or "Unknown")
    relation = str(event.get("relation") or "RELATED_TO")
    technology = str(event.get("technology") or "Unknown")
    source_ids = [
        str(item).strip()
        for item in (event.get("source_ids") or [])
        if item is not None and str(item).strip()
    ]
    source_id = str(
        event.get("source_id") or (source_ids[0] if source_ids else "unknown-source")
    )
    tag = ", ".join(source_ids) if source_ids else source_id
    base = f"- [{tag}] {timestamp} | {person} {relation} {technology}"
    detail = event.get("summary") or event.get("text")
    if detail:
        return f"{base} ({detail})"
    return base


def build_narrative_prompt(
    question: str,
    events: Sequence[Mapping[str, Any]],
) -> str:
    """Sort events chronologically and format the narrative generation prompt."""
    ordered = sorted(events, key=lambda item: timestamp_sort_key(item.get("timestamp")))
    events_block = "\n".join(_format_event_line(item) for item in ordered)
    return NARRATIVE_PROMPT_TEMPLATE.format(
        question=question.strip(),
        events=events_block,
    )


def generate_narrative(
    question: str,
    events: Sequence[Mapping[str, Any]],
    *,
    llm: Any | None = None,
) -> str:
    """Generate a cited, chronological narrative grounded strictly in events."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")

    event_list = list(events)
    if not event_list:
        return INSUFFICIENT_EVENTS_MESSAGE

    prompt = build_narrative_prompt(question, event_list)
    active_llm = get_llm() if llm is None else llm
    return invoke_llm_text(active_llm, prompt).strip()


def extract_citations(answer: str) -> list[str]:
    """Extract ordered, deduplicated [source_id] citations from a narrative answer."""
    if not isinstance(answer, str):
        raise TypeError(f"answer must be a str, got {type(answer).__name__}")

    citations: list[str] = []
    seen: set[str] = set()

    for match in BRACKET_GROUP_RE.finditer(answer):
        raw_group = match.group(1)
        tokens = [piece.strip() for piece in raw_group.split(",") if piece.strip()]
        if not tokens or not all(SOURCE_ID_TOKEN_RE.match(tok) for tok in tokens):
            continue
        for token in tokens:
            if token not in seen:
                seen.add(token)
                citations.append(token)

    return citations


def check_citations(
    answer: str,
    events: Iterable[Mapping[str, Any]],
) -> list[str]:
    """Return any cited [source_id] tags in answer that do not exist in events."""
    valid_ids: set[str] = set()
    for event in events:
        sid = event.get("source_id")
        if sid is not None and str(sid).strip():
            valid_ids.add(str(sid).strip())
        for covered_id in event.get("source_ids") or ():
            if covered_id is not None and str(covered_id).strip():
                valid_ids.add(str(covered_id).strip())
    cited = extract_citations(answer)
    return [source_id for source_id in cited if source_id not in valid_ids]
