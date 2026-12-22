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
DEFAULT_SUMMARY_THRESHOLD = 25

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
    r"\b(?:" + "|".join(FORBIDDEN_CYPHER_KEYWORDS) + r"|LOAD\s+CSV)\b",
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
    "coalesce(labels(p)[0], 'Entity') AS person_type, "
    "type(r) AS relation, coalesce(t.name, t.id) AS technology, "
    "coalesce(labels(t)[0], 'Entity') AS technology_type, r.source_id AS source_id.\n"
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
        "       coalesce(labels(p)[0], 'Entity') AS person_type,\n"
        "       type(r) AS relation,\n"
        "       coalesce(t.name, t.id) AS technology,\n"
        "       coalesce(labels(t)[0], 'Entity') AS technology_type,\n"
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
        keyword = " ".join(match.group(0).split()).upper()
        raise UnsafeCypherError(
            f"Unsafe Cypher keyword {keyword!r} is not allowed in read-only queries."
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


COMMUNITY_SUMMARY_QUERY = """
MATCH (c:Community)
WHERE (size($entities) = 0 OR any(e IN $entities WHERE e IN coalesce(c.entities, []) OR coalesce(c.topic, '') = e OR coalesce(c.technology, '') = e))
  AND ($start_date IS NULL OR coalesce(c.end_timestamp, c.timestamp) IS NULL OR coalesce(c.end_timestamp, c.timestamp) >= datetime($start_date))
  AND ($end_date IS NULL OR coalesce(c.start_timestamp, c.timestamp) IS NULL OR coalesce(c.start_timestamp, c.timestamp) <= datetime($end_date))
OPTIONAL MATCH (c)-[:COVERS]->(d:Document)
WITH c, collect(DISTINCT d.id) AS covered_ids
RETURN c.timestamp AS timestamp,
       coalesce(c.topic, 'Summary') AS topic,
       coalesce(c.technology, c.topic, 'Summary') AS technology,
       c.summary AS summary,
       CASE
         WHEN size(coalesce(c.source_ids, [])) > 0 THEN c.source_ids
         ELSE covered_ids
       END AS source_ids
ORDER BY c.timestamp
""".strip()


def _run_read_cypher(
    tx,
    query: str,
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    result = tx.run(query, **params)
    return [dict(row) for row in result]


def fetch_community_summaries(
    entities: list[str],
    start_date: str | None = None,
    end_date: str | None = None,
    *,
    driver: Driver | None = None,
    database: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch stored Community node summaries from Neo4j if available."""
    cypher = validate_cypher(COMMUNITY_SUMMARY_QUERY)
    params = {
        "entities": list(entities),
        "start_date": _to_neo4j_datetime_param(start_date, is_end=False),
        "end_date": _to_neo4j_datetime_param(end_date, is_end=True),
    }
    driver_ctx = nullcontext(driver) if driver is not None else get_readonly_driver()
    with driver_ctx as active_driver:
        with active_driver.session(database=database) as session:
            rows = session.execute_read(_run_read_cypher, cypher, params)

    rows.sort(key=lambda r: timestamp_sort_key(r.get("timestamp")))
    summaries: list[dict[str, Any]] = []
    for row in rows:
        summary_text = str(row.get("summary") or "").strip()
        if not summary_text:
            continue
        source_ids = [str(s) for s in (row.get("source_ids") or []) if str(s).strip()]
        tech = str(
            row.get("technology")
            or row.get("topic")
            or (", ".join(entities) if entities else "Summary")
        )
        summaries.append(
            {
                "timestamp": serialise_timestamp(row.get("timestamp")) or "",
                "person": str(row.get("topic") or "Community"),
                "person_type": "Community",
                "relation": "SUMMARISED",
                "technology": tech,
                "technology_type": "Technology",
                "source_id": source_ids[0] if source_ids else "",
                "source_ids": source_ids,
                "summary": summary_text,
            }
        )
    return summaries


def retrieve(
    question: str,
    *,
    llm: Any | None = None,
    driver: Driver | None = None,
    intent_info: Mapping[str, Any] | None = None,
    use_text_to_cypher: bool = False,
    use_community_summaries: bool = True,
    summary_threshold: int = DEFAULT_SUMMARY_THRESHOLD,
    limit: int = DEFAULT_RESULT_LIMIT,
    database: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve chronologically ordered events (or community summaries when > N match)."""
    if limit <= 0:
        raise ValueError("limit must be positive.")
    if summary_threshold <= 0:
        raise ValueError("summary_threshold must be positive.")

    resolved_intent = (
        dict(intent_info)
        if intent_info is not None
        else detect_intent(question, llm=llm)
    )

    if use_text_to_cypher:
        cypher = generate_cypher(question, intent_info=resolved_intent, llm=llm)
    else:
        intent_key = str(resolved_intent.get("intent", "timeline"))
        if intent_key not in INTENT_QUERIES:
            intent_key = "timeline"
        cypher = validate_cypher(INTENT_QUERIES[intent_key])

    entities: list[str] = []
    seen_entities: set[str] = set()
    for raw_entity in resolved_intent.get("entities") or []:
        canonical = normalise(str(raw_entity))
        if canonical and canonical not in seen_entities:
            seen_entities.add(canonical)
            entities.append(canonical)
    start_date = resolved_intent.get("start_date")
    end_date = resolved_intent.get("end_date")
    params = {
        "entities": entities,
        "start_date": _to_neo4j_datetime_param(start_date, is_end=False),
        "end_date": _to_neo4j_datetime_param(end_date, is_end=True),
    }

    driver_ctx = nullcontext(driver) if driver is not None else get_readonly_driver()
    with driver_ctx as active_driver:
        with active_driver.session(database=database) as session:
            rows = session.execute_read(_run_read_cypher, cypher, params)

        rows.sort(key=lambda r: timestamp_sort_key(r.get("timestamp")))

        if use_community_summaries and len(rows) > summary_threshold:
            summaries = fetch_community_summaries(
                entities,
                start_date,
                end_date,
                driver=active_driver,
                database=database,
            )
            if summaries:
                return summaries[:limit]

    events: list[dict[str, Any]] = []
    for row in rows[:limit]:
        events.append(
            {
                "timestamp": serialise_timestamp(row.get("timestamp")) or "",
                "person": str(row.get("person") or ""),
                "person_type": str(row.get("person_type") or ""),
                "relation": str(row.get("relation") or ""),
                "technology": str(row.get("technology") or ""),
                "technology_type": str(row.get("technology_type") or ""),
                "source_id": str(row.get("source_id") or ""),
            }
        )
    return events
