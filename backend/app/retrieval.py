"""Temporal retrieval engine for ChronoGraph."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from datetime import date, datetime, time, timezone
import json
import logging
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING, Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.llm import DEFAULT_LLM_MODEL, get_chat_llm, invoke_llm_text
from backend.app.timestamps import serialise_timestamp, timestamp_sort_key
from db import get_readonly_driver
from pipeline.validate.aliases import normalise

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)

DEFAULT_RESULT_LIMIT = 100

ALLOWED_INTENTS: tuple[str, ...] = ("why", "who", "timeline", "summary")

FORBIDDEN_CYPHER_KEYWORDS: tuple[str, ...] = (
    "CREATE",
    "MERGE",
    "DELETE",
    "SET",
    "REMOVE",
    "DROP",
    "CALL",
)

FORBIDDEN_CYPHER_RE = re.compile(
    r"\b(" + "|".join(FORBIDDEN_CYPHER_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

INTENT_PROMPT_TEMPLATE = (
    "You classify engineering history questions for a temporal knowledge graph.\n"
    "Return ONLY valid JSON with these exact keys:\n"
    '{{"intent": "why|who|timeline|summary", "entities": ["..."], '
    '"start_date": "YYYY-MM-DD or null", "end_date": "YYYY-MM-DD or null"}}\n'
    "Rules:\n"
    '- "why": rationale, debate, arguments for/against, or why a decision happened.\n'
    '- "who": people or teams involved in decisions, stances, or code changes.\n'
    '- "timeline": chronological sequence of events across a period.\n'
    '- "summary": broad overview of a topic or period.\n'
    '- Extract key technology, person, team, or decision names into "entities".\n'
    "- Extract date bounds when a year, month, or date range is stated (e.g. 2023 -> "
    'start_date="2023-01-01", end_date="2023-12-31"); otherwise null.\n'
    "\n"
    "Question: {question}"
)

TEXT_TO_CYPHER_PROMPT_TEMPLATE = (
    "You write read-only Cypher for Neo4j.\n"
    "Schema: nodes Person(name), Technology(name), Team(name), "
    "Decision(id,title,date), Document(id,url,timestamp).\n"
    "Relationships: ADVOCATED_FOR, ARGUED_AGAINST, COMMITTED_CODE, "
    "PROPOSED, APPROVED, MENTIONED.\n"
    "Every relationship has timestamp and source_id.\n"
    "Return columns: r.timestamp AS timestamp, coalesce(p.name, p.id) AS person, "
    "type(r) AS relation, coalesce(t.name, t.id) AS technology, r.source_id AS source_id.\n"
    "Always filter by the given date range ($start_date, $end_date) and end with ORDER BY r.timestamp.\n"
    "Never use CREATE, MERGE, DELETE, SET, REMOVE, DROP, or CALL.\n"
    "Return ONLY the Cypher query.\n"
    "\n"
    "Question: {question}\n"
    "Entities: {entities}\n"
    "Start date: {start_date}\n"
    "End date: {end_date}"
)


class UnsafeCypherError(ValueError):
    """Raised when a Cypher query contains forbidden write or procedure clauses."""


def _build_intent_query(
    match_clause: str,
    entity_filter: str = "coalesce(t.name, t.id) IN $entities OR coalesce(p.name, p.id) IN $entities",
    extra_where: str = "",
) -> str:
    extra = f"  AND {extra_where}\n" if extra_where else ""
    return (
        f"{match_clause}\n"
        f"WHERE (size($entities) = 0 OR {entity_filter})\n"
        f"{extra}"
        "  AND ($start_date IS NULL OR r.timestamp >= datetime($start_date))\n"
        "  AND ($end_date IS NULL OR r.timestamp <= datetime($end_date))\n"
        "RETURN r.timestamp AS timestamp,\n"
        "       coalesce(p.name, p.id) AS person,\n"
        "       type(r) AS relation,\n"
        "       coalesce(t.name, t.id) AS technology,\n"
        "       r.source_id AS source_id\n"
        "ORDER BY r.timestamp"
    )


INTENT_QUERIES: dict[str, str] = {
    "why": _build_intent_query(
        "MATCH (p)-[r:ADVOCATED_FOR|ARGUED_AGAINST|PROPOSED|APPROVED]->(t)"
    ),
    "who": _build_intent_query(
        "MATCH (p:Person)-[r:ADVOCATED_FOR|ARGUED_AGAINST|COMMITTED_CODE|PROPOSED|APPROVED]->(t)",
        entity_filter="coalesce(t.name, t.id) IN $entities OR p.name IN $entities",
    ),
    "timeline": _build_intent_query(
        "MATCH (p)-[r:ADVOCATED_FOR|ARGUED_AGAINST|COMMITTED_CODE|PROPOSED|APPROVED|MENTIONED]->(t)",
        extra_where="NOT p:Document",
    ),
    "summary": _build_intent_query(
        "MATCH (p)-[r]->(t)",
        extra_where="NOT p:Document",
    ),
}


def get_llm(
    model: str = DEFAULT_LLM_MODEL,
    *,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> Any:
    """Create a ChatOpenAI instance configured for JSON intent detection."""
    return get_chat_llm(
        model=model,
        json_mode=True,
        api_key=api_key,
        temperature=temperature,
    )


def _call_llm_text(llm: Any, prompt: str) -> str:
    """Invoke a LangChain ChatModel or compatible fake LLM and extract text."""
    return invoke_llm_text(llm, prompt)


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def validate_cypher(cypher: str) -> str:
    """Reject any Cypher query containing write/procedure keywords or multiple statements."""
    if not isinstance(cypher, str) or not cypher.strip():
        raise UnsafeCypherError("Cypher query must be a non-empty string.")

    # Check raw text first so fenced write queries cannot slip past.
    match = FORBIDDEN_CYPHER_RE.search(cypher)
    if match:
        raise UnsafeCypherError(
            f"Unsafe Cypher keyword {match.group(1).upper()!r} is not allowed in read-only queries."
        )

    cleaned = _strip_code_fences(cypher)
    if not cleaned:
        raise UnsafeCypherError("Cypher query must not be empty.")

    # Allow at most one optional trailing semicolon; reject chained statements.
    body = cleaned[:-1].rstrip() if cleaned.endswith(";") else cleaned
    if ";" in body:
        raise UnsafeCypherError("Multiple Cypher statements are not allowed.")

    return body


def _normalise_date_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "null":
        return None
    return text


def _to_neo4j_datetime_param(value: str | None, *, is_end: bool) -> str | None:
    """Convert a date or ISO 8601 string into an ISO 8601 UTC datetime string."""
    if value is None:
        return None
    raw = value.strip()
    if DATE_ONLY_RE.match(raw):
        try:
            parsed_date = date.fromisoformat(raw)
        except ValueError:
            logger.warning("Ignoring invalid date bound %r", value)
            return None
        boundary = time.max if is_end else time.min
        return datetime.combine(parsed_date, boundary, tzinfo=timezone.utc).isoformat()

    candidate = f"{raw[:-1]}+00:00" if raw.endswith("Z") else raw
    try:
        parsed_dt = datetime.fromisoformat(candidate)
    except ValueError:
        logger.warning("Ignoring invalid datetime bound %r", value)
        return None
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
    return parsed_dt.isoformat()


def detect_intent(
    question: str,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Detect query intent, normalised entities, and date range using the LLM."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")

    active_llm = get_llm() if llm is None else llm
    prompt = INTENT_PROMPT_TEMPLATE.format(question=question.strip())
    raw_output = _call_llm_text(active_llm, prompt)
    cleaned = _strip_code_fences(raw_output)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Intent LLM returned invalid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Intent JSON must be an object.")

    raw_intent = str(parsed.get("intent", "timeline")).strip().lower()
    intent = raw_intent if raw_intent in ALLOWED_INTENTS else "timeline"
    if raw_intent not in ALLOWED_INTENTS:
        logger.warning("Unknown intent %r from LLM; defaulting to 'timeline'", raw_intent)

    raw_entities = parsed.get("entities") or []
    if not isinstance(raw_entities, list):
        raw_entities = [raw_entities]

    entities: list[str] = []
    seen: set[str] = set()
    for item in raw_entities:
        canonical = normalise(str(item))
        if canonical and canonical not in seen:
            seen.add(canonical)
            entities.append(canonical)

    return {
        "intent": intent,
        "entities": entities,
        "start_date": _normalise_date_str(parsed.get("start_date")),
        "end_date": _normalise_date_str(parsed.get("end_date")),
    }


def generate_cypher(
    question: str,
    *,
    intent_info: Mapping[str, Any] | None = None,
    llm: Any | None = None,
) -> str:
    """Generate a read-only Cypher query via LLM and enforce the safety check."""
    info = intent_info if intent_info is not None else detect_intent(question, llm=llm)
    active_llm = get_llm() if llm is None else llm
    prompt = TEXT_TO_CYPHER_PROMPT_TEMPLATE.format(
        question=question.strip(),
        entities=info.get("entities", []),
        start_date=info.get("start_date"),
        end_date=info.get("end_date"),
    )
    generated = _call_llm_text(active_llm, prompt)
    return validate_cypher(generated)


def _run_read_cypher(
    tx,
    query: str,
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    result = tx.run(query, **params)
    return [dict(row) for row in result]


def retrieve(
    question: str,
    *,
    llm: Any | None = None,
    driver: Driver | None = None,
    use_text_to_cypher: bool = False,
    limit: int = DEFAULT_RESULT_LIMIT,
    database: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve chronologically ordered events matching the user's question."""
    if limit <= 0:
        raise ValueError("limit must be positive.")

    intent_info = detect_intent(question, llm=llm)

    if use_text_to_cypher:
        cypher = generate_cypher(question, intent_info=intent_info, llm=llm)
    else:
        cypher = validate_cypher(INTENT_QUERIES[intent_info["intent"]])

    params = {
        "entities": intent_info["entities"],
        "start_date": _to_neo4j_datetime_param(intent_info["start_date"], is_end=False),
        "end_date": _to_neo4j_datetime_param(intent_info["end_date"], is_end=True),
    }

    driver_ctx = nullcontext(driver) if driver is not None else get_readonly_driver()
    with driver_ctx as active_driver:
        with active_driver.session(database=database) as session:
            rows = session.execute_read(_run_read_cypher, cypher, params)

    rows.sort(key=lambda r: timestamp_sort_key(r.get("timestamp")))

    events: list[dict[str, Any]] = []
    for row in rows[:limit]:
        events.append(
            {
                "timestamp": serialise_timestamp(row.get("timestamp")) or "",
                "person": str(row.get("person") or ""),
                "relation": str(row.get("relation") or ""),
                "technology": str(row.get("technology") or ""),
                "source_id": str(row.get("source_id") or ""),
            }
        )
    return events
