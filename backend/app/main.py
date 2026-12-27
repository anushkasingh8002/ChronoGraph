"""FastAPI backend for ChronoGraph temporal knowledge-graph queries."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import date, datetime, time, timezone
import logging
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING, Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.memory import SessionContext, SessionMemory, session_memory
from backend.app.narrative import (
    check_citations,
    extract_citations,
    generate_narrative,
)
from backend.app.retrieval import (
    detect_intent,
    fetch_community_summaries,
    retrieve,
)
from backend.app.timestamps import serialise_timestamp, timestamp_sort_key
from db import get_readonly_driver
from pipeline.validate.aliases import ALIASES, normalise

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)

DEFAULT_CHAT_EVENT_LIMIT = 25
EMPTY_RESULTS_ANSWER = (
    "No matching events were found for your question. "
    "Try widening the date range or specifying another entity."
)
LLM_FAILURE_ANSWER = (
    "Unable to generate a narrative because the LLM service failed; "
    "returning the retrieved timeline events directly."
)

DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ISO_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?$"
)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_TOPIC_RESET_RE = re.compile(
    r"\b(?:new\s+topic|switch\s+topics?|change\s+topics?|different\s+(?:topic|question)|"
    r"start\s+over|clear\s+(?:context|history|session)|forget\s+(?:that|previous|earlier|everything)|"
    r"moving\s+on\s+(?:from|to)|on\s+a\s+separate\s+note|separately)\b",
    re.IGNORECASE,
)
_KNOWN_ENTITY_TERMS = sorted(
    set(ALIASES.keys()) | set(ALIASES.values()),
    key=len,
    reverse=True,
)
_ENTITY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE), normalise(term))
    for term in _KNOWN_ENTITY_TERMS
)

SOURCE_QUERY = """
MATCH (d:Document {id: $source_id})
RETURN d.id AS source_id,
       d.author AS author,
       d.timestamp AS timestamp,
       d.text AS text,
       d.url AS url
LIMIT 1
""".strip()

SUBGRAPH_QUERY = """
MATCH (a)-[r]->(b)
WHERE (coalesce(a.name, a.id) IN $entities OR coalesce(b.name, b.id) IN $entities)
  AND ($include_documents OR (NOT a:Document AND NOT b:Document))
  AND ($start IS NULL OR r.timestamp >= datetime($start))
  AND ($end IS NULL OR r.timestamp <= datetime($end))
RETURN coalesce(a.name, a.id) AS source,
       coalesce(labels(a)[0], 'Entity') AS source_type,
       type(r) AS relation,
       coalesce(b.name, b.id) AS target,
       coalesce(labels(b)[0], 'Entity') AS target_type,
       r.timestamp AS timestamp,
       r.source_id AS source_id
ORDER BY r.timestamp ASC
""".strip()

STATS_DOCS_QUERY = """
MATCH (d:Document)
WITH d, coalesce(d.source, split(d.id, '-')[0], 'unknown') AS src
RETURN count(d) AS documents,
       collect(src) AS sources,
       min(d.timestamp) AS min_ts,
       max(d.timestamp) AS max_ts
""".strip()

STATS_ENTITIES_QUERY = """
MATCH (n)
WHERE NOT n:Document AND NOT n:Community
WITH coalesce(n.name, n.id) AS label
WHERE label IS NOT NULL
RETURN label
ORDER BY label ASC
""".strip()

STATS_EDGES_QUERY = """
MATCH (a)-[r]->(b)
WHERE NOT a:Document AND NOT b:Document
  AND NOT a:Community AND NOT b:Community
RETURN coalesce(a.name, a.id) AS source,
       coalesce(b.name, b.id) AS target,
       type(r) AS relation,
       r.timestamp AS timestamp,
       r.source_id AS source_id
ORDER BY r.timestamp ASC
""".strip()


class HealthResponse(BaseModel):
    """Health check payload reporting API and Neo4j status."""

    status: str
    neo4j: str
    detail: str | None = None


class SourceResponse(BaseModel):
    """Original workplace record metadata stored on a Neo4j Document node."""

    source_id: str
    author: str | None = None
    timestamp: str | None = None
    text: str | None = None
    url: str | None = None


class SubgraphNode(BaseModel):
    """Node entry returned in a subgraph response."""

    id: str
    label: str
    type: str


class SubgraphEdge(BaseModel):
    """Timestamped relationship entry returned in a subgraph response."""

    source: str
    target: str
    relation: str
    timestamp: str
    source_id: str | None = None


class SubgraphResponse(BaseModel):
    """Subgraph payload containing nodes and chronologically ordered edges."""

    nodes: list[SubgraphNode]
    edges: list[SubgraphEdge]


class MonthlyActivityPoint(BaseModel):
    """Monthly aggregated event count for temporal overview charts."""

    month: str
    count: int


class StatsResponse(BaseModel):
    """Read-only knowledge graph overview metrics."""

    documents: int
    entities: int
    edges: int
    sources: dict[str, int]
    entity_names: list[str]
    start_date: str | None = None
    end_date: str | None = None
    monthly_activity: list[MonthlyActivityPoint]
    recent_events: list[SubgraphEdge]


class ChatRequest(BaseModel):
    """Request body for POST /chat."""

    question: str = Field(..., min_length=1)
    session_id: str = Field(default="default", min_length=1)


class ChatEvent(BaseModel):
    """Single chronological event returned in a /chat response."""

    timestamp: str
    person: str
    person_type: str | None = None
    relation: str
    technology: str
    technology_type: str | None = None
    source_id: str


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""

    answer: str
    events: list[ChatEvent]
    graph: SubgraphResponse
    citations: list[str]
    invalid_citations: list[str]


def get_db_driver() -> Iterator[Driver]:
    """Yield a read-only Neo4j driver for the duration of a request."""
    with get_readonly_driver() as driver:
        yield driver


def get_session_memory() -> SessionMemory:
    """Provide the in-memory session store dependency."""
    return session_memory


def get_intent_llm() -> Any | None:
    """Optional dependency hook for overriding the intent detection LLM."""
    return None


def get_narrative_llm() -> Any | None:
    """Optional dependency hook for overriding the narrative generation LLM."""
    return None


def get_chat_event_limit() -> int:
    """Max events returned in /chat before truncation/community compression."""
    return DEFAULT_CHAT_EVENT_LIMIT


def _parse_query_boundary(value: str | None, *, is_end: bool) -> datetime | None:
    """Parse an ISO 8601 date or datetime query parameter."""
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None

    if DATE_ONLY_RE.match(raw):
        try:
            parsed_date = date.fromisoformat(raw)
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=f"Invalid date parameter: {value!r}"
            ) from exc
        boundary_time = time.max if is_end else time.min
        return datetime.combine(parsed_date, boundary_time, tzinfo=timezone.utc)

    if not ISO_DATETIME_RE.match(raw):
        raise HTTPException(
            status_code=422,
            detail=f"Invalid ISO 8601 date/datetime parameter: {value!r}",
        )

    candidate = f"{raw[:-1]}+00:00" if raw.endswith("Z") else raw
    try:
        parsed_dt = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=f"Invalid datetime parameter: {value!r}"
        ) from exc

    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
    return parsed_dt


def _normalise_entities(raw_entities: list[str]) -> list[str]:
    """Expand comma-separated query entities and map aliases canonically."""
    normalised: list[str] = []
    seen: set[str] = set()
    for entry in raw_entities:
        for piece in entry.split(","):
            canonical = normalise(piece)
            if canonical and canonical not in seen:
                seen.add(canonical)
                normalised.append(canonical)
    if not normalised:
        raise HTTPException(
            status_code=422,
            detail="At least one non-empty entity must be provided.",
        )
    return normalised


def _check_health_tx(tx) -> bool:
    record = tx.run("RETURN 1 AS ok").single()
    return bool(record and record["ok"] == 1)


def _fetch_source_tx(tx, source_id: str) -> dict[str, Any] | None:
    record = tx.run(SOURCE_QUERY, source_id=source_id).single()
    return dict(record) if record is not None else None


def _fetch_subgraph_tx(
    tx,
    entities: list[str],
    start_iso: str | None,
    end_iso: str | None,
    include_documents: bool = False,
) -> list[dict[str, Any]]:
    result = tx.run(
        SUBGRAPH_QUERY,
        entities=entities,
        start=start_iso,
        end=end_iso,
        include_documents=include_documents,
    )
    return [dict(row) for row in result]


def _fetch_stats_tx(tx) -> dict[str, Any]:
    doc_row = tx.run(STATS_DOCS_QUERY).single()
    entity_rows = list(tx.run(STATS_ENTITIES_QUERY))
    edge_rows = [dict(row) for row in tx.run(STATS_EDGES_QUERY)]
    return {
        "doc_summary": dict(doc_row) if doc_row is not None else {},
        "entity_names": [
            str(row["label"]) for row in entity_rows if row.get("label")
        ],
        "edges": edge_rows,
    }


app = FastAPI(
    title="ChronoGraph API",
    description="Temporal GraphRAG API for enterprise forensics",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@contextmanager
def _iter_override_cm(gen: Iterator[Any]) -> Iterator[Any]:
    try:
        yield next(gen)
    finally:
        try:
            next(gen)
        except StopIteration:
            pass


def _neo4j_error_types() -> tuple[type[BaseException], ...]:
    types: list[type[BaseException]] = [OSError, TimeoutError]
    neo4j_mod = sys.modules.get("neo4j")
    exceptions_mod = getattr(neo4j_mod, "exceptions", None)
    neo4j_error = getattr(exceptions_mod, "Neo4jError", None)
    if isinstance(neo4j_error, type) and issubclass(neo4j_error, BaseException):
        types.append(neo4j_error)
    return tuple(types)


def _execute_read_or_503(driver: Driver, fn, *args: Any) -> Any:
    try:
        with driver.session() as session:
            return session.execute_read(fn, *args)
    except _neo4j_error_types() as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Neo4j unavailable: {exc}",
        ) from exc


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse | JSONResponse:
    """Verify Neo4j read-only connectivity and return service status."""
    override = app.dependency_overrides.get(get_db_driver)
    try:
        if override is not None:
            result = override()
            driver_cm = (
                _iter_override_cm(result)
                if hasattr(result, "__next__")
                else nullcontext(result)
            )
        else:
            driver_cm = get_readonly_driver()

        with driver_cm as driver:
            driver.verify_connectivity()
            with driver.session() as session:
                ok = session.execute_read(_check_health_tx)
        if not ok:
            raise RuntimeError("Neo4j health query returned unexpected result.")
    except AssertionError:
        raise
    except Exception as exc:
        payload = HealthResponse(
            status="error",
            neo4j="unreachable",
            detail=str(exc),
        )
        return JSONResponse(status_code=503, content=payload.model_dump())

    return HealthResponse(status="ok", neo4j="connected")


@app.get("/stats", response_model=StatsResponse)
def get_stats(
    driver: Driver = Depends(get_db_driver),
) -> StatsResponse:
    """Return read-only graph counts, monthly activity, and recent domain events."""
    raw = _execute_read_or_503(driver, _fetch_stats_tx)
    doc_summary = raw.get("doc_summary") or {}
    source_counts = Counter(
        str(src).strip().lower()
        for src in (doc_summary.get("sources") or [])
        if str(src).strip()
    )

    edges = list(raw.get("edges") or [])
    edges.sort(key=lambda row: timestamp_sort_key(row.get("timestamp")))

    monthly_counts: Counter[str] = Counter()
    recent_events: list[SubgraphEdge] = []
    for row in edges:
        ts_iso = serialise_timestamp(row.get("timestamp")) or ""
        if len(ts_iso) >= 7 and ts_iso[4] == "-":
            monthly_counts[ts_iso[:7]] += 1

    for row in reversed(edges[-10:]):
        recent_events.append(
            SubgraphEdge(
                source=str(row["source"]),
                target=str(row["target"]),
                relation=str(row["relation"]),
                timestamp=serialise_timestamp(row.get("timestamp")) or "",
                source_id=row.get("source_id"),
            )
        )

    start_date = serialise_timestamp(doc_summary.get("min_ts"))
    end_date = serialise_timestamp(doc_summary.get("max_ts"))
    if start_date is None and edges:
        start_date = serialise_timestamp(edges[0].get("timestamp"))
    if end_date is None and edges:
        end_date = serialise_timestamp(edges[-1].get("timestamp"))

    entity_names = list(raw.get("entity_names") or [])
    return StatsResponse(
        documents=int(doc_summary.get("documents") or 0),
        entities=len(entity_names),
        edges=len(edges),
        sources=dict(sorted(source_counts.items())),
        entity_names=entity_names[:25],
        start_date=start_date,
        end_date=end_date,
        monthly_activity=[
            MonthlyActivityPoint(month=month, count=count)
            for month, count in sorted(monthly_counts.items())
        ],
        recent_events=recent_events,
    )


@app.get("/source/{source_id}", response_model=SourceResponse)
def get_source(
    source_id: str,
    driver: Driver = Depends(get_db_driver),
) -> SourceResponse:
    """Return the original record metadata stored on a Neo4j Document node."""
    row = _execute_read_or_503(driver, _fetch_source_tx, source_id)

    if row is None:
        raise HTTPException(status_code=404, detail=f"Source {source_id!r} not found.")

    return SourceResponse(
        source_id=str(row["source_id"]),
        author=row.get("author"),
        timestamp=serialise_timestamp(row.get("timestamp")),
        text=row.get("text"),
        url=row.get("url"),
    )


@app.get("/subgraph", response_model=SubgraphResponse)
def get_subgraph(
    entities: list[str] = Query(..., description="Entity names to filter by"),
    start: str | None = Query(default=None, description="Start date/datetime (ISO 8601)"),
    end: str | None = Query(default=None, description="End date/datetime (ISO 8601)"),
    include_documents: bool = Query(
        default=False,
        description="Include Document provenance nodes and MENTIONED edges",
    ),
    driver: Driver = Depends(get_db_driver),
) -> SubgraphResponse:
    """Return {nodes, edges} for the requested entities and date range, sorted by timestamp."""
    normalised_entities = _normalise_entities(entities)
    start_dt = _parse_query_boundary(start, is_end=False)
    end_dt = _parse_query_boundary(end, is_end=True)

    if start_dt is not None and end_dt is not None and start_dt > end_dt:
        raise HTTPException(
            status_code=422,
            detail="'start' must not be later than 'end'.",
        )

    start_iso = start_dt.isoformat() if start_dt is not None else None
    end_iso = end_dt.isoformat() if end_dt is not None else None

    rows = _execute_read_or_503(
        driver,
        _fetch_subgraph_tx,
        normalised_entities,
        start_iso,
        end_iso,
        include_documents,
    )

    rows.sort(key=lambda r: timestamp_sort_key(r.get("timestamp")))

    nodes_by_id: dict[str, SubgraphNode] = {}
    edges: list[SubgraphEdge] = []

    for row in rows:
        src = str(row["source"])
        tgt = str(row["target"])
        src_type = str(row.get("source_type") or "Entity")
        tgt_type = str(row.get("target_type") or "Entity")
        if not include_documents and (src_type == "Document" or tgt_type == "Document"):
            continue

        if src not in nodes_by_id:
            nodes_by_id[src] = SubgraphNode(id=src, label=src, type=src_type)
        if tgt not in nodes_by_id:
            nodes_by_id[tgt] = SubgraphNode(id=tgt, label=tgt, type=tgt_type)

        edges.append(
            SubgraphEdge(
                source=src,
                target=tgt,
                relation=str(row["relation"]),
                timestamp=serialise_timestamp(row.get("timestamp")) or "",
                source_id=row.get("source_id"),
            )
        )

    return SubgraphResponse(nodes=list(nodes_by_id.values()), edges=edges)


def _fallback_intent(
    question: str,
    prev_context: SessionContext | None,
) -> dict[str, Any]:
    """Derive a best-effort intent without an LLM when intent detection fails."""
    lowered = question.lower()
    if "who" in lowered:
        intent = "who"
    elif "why" in lowered:
        intent = "why"
    elif "summar" in lowered:
        intent = "summary"
    else:
        intent = "timeline"

    entities: list[str] = []
    seen: set[str] = set()
    for pattern, canonical in _ENTITY_PATTERNS:
        if pattern.search(question) and canonical and canonical not in seen:
            seen.add(canonical)
            entities.append(canonical)

    if not entities and prev_context is not None:
        entities = list(prev_context.entities)

    years = sorted(_YEAR_RE.findall(question))
    if years:
        start_date: str | None = f"{years[0]}-01-01"
        end_date: str | None = f"{years[-1]}-12-31"
    elif prev_context is not None:
        start_date = prev_context.start_date
        end_date = prev_context.end_date
    else:
        start_date = None
        end_date = None

    return {
        "intent": intent,
        "entities": entities,
        "start_date": start_date,
        "end_date": end_date,
    }


def _is_explicit_topic_reset(question: str) -> bool:
    """Return True when the question explicitly opens a new topic or clears prior context."""
    return bool(_TOPIC_RESET_RE.search(question))


def _resolve_chat_intent(
    question: str,
    prev_context: SessionContext | None,
    *,
    intent_llm: Any | None,
) -> tuple[dict[str, Any], bool]:
    """Detect intent and apply stored session context unless the topic changed."""
    active_prev = None if _is_explicit_topic_reset(question) else prev_context

    try:
        intent_info = detect_intent(question, llm=intent_llm)
    except Exception as exc:
        logger.warning("Intent LLM failed (%s); falling back to heuristic/session context", exc)
        return _fallback_intent(question, active_prev), True

    detected_entities = list(intent_info.get("entities") or [])
    if active_prev is None:
        return intent_info, False

    if not detected_entities and active_prev.entities:
        intent_info["entities"] = list(active_prev.entities)
        if intent_info.get("start_date") is None and intent_info.get("end_date") is None:
            intent_info["start_date"] = active_prev.start_date
            intent_info["end_date"] = active_prev.end_date
        return intent_info, False

    # Inherit prior date bounds only when the question continues overlapping entities.
    same_topic = bool(
        active_prev.entities and not set(detected_entities).isdisjoint(active_prev.entities)
    )
    if (
        same_topic
        and intent_info.get("start_date") is None
        and intent_info.get("end_date") is None
    ):
        intent_info["start_date"] = active_prev.start_date
        intent_info["end_date"] = active_prev.end_date

    return intent_info, False


def _resolve_node_type(
    explicit_type: Any,
    fallback: str,
) -> str:
    label = str(explicit_type or "").strip()
    return label if label else fallback


def _build_graph_from_events(events: list[dict[str, Any]]) -> SubgraphResponse:
    """Build a deduplicated {nodes, edges} SubgraphResponse from ordered events."""
    nodes_by_id: dict[str, SubgraphNode] = {}
    edges: list[SubgraphEdge] = []

    for event in events:
        person = str(event.get("person") or "").strip()
        target = str(event.get("technology") or "").strip()
        if not person or not target:
            continue
        relation = str(event["relation"])
        fallback_target_type = (
            "Decision"
            if relation in ("PROPOSED", "APPROVED") or target.startswith("ADR-")
            else "Technology"
        )
        fallback_person_type = "Team" if person == "Platform" else "Person"
        target_type = _resolve_node_type(event.get("technology_type"), fallback_target_type)
        person_type = _resolve_node_type(event.get("person_type"), fallback_person_type)

        if person not in nodes_by_id:
            nodes_by_id[person] = SubgraphNode(id=person, label=person, type=person_type)
        if target not in nodes_by_id:
            nodes_by_id[target] = SubgraphNode(id=target, label=target, type=target_type)

        edges.append(
            SubgraphEdge(
                source=person,
                target=target,
                relation=relation,
                timestamp=str(event["timestamp"]),
                source_id=event.get("source_id"),
            )
        )

    return SubgraphResponse(nodes=list(nodes_by_id.values()), edges=edges)


@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    driver: Driver = Depends(get_db_driver),
    memory: SessionMemory = Depends(get_session_memory),
    intent_llm: Any | None = Depends(get_intent_llm),
    narrative_llm: Any | None = Depends(get_narrative_llm),
    event_limit: int = Depends(get_chat_event_limit),
) -> ChatResponse:
    """Answer a timeline/forensic question with citations, subgraph, and session memory."""
    question = request.question.strip()
    session_id = request.session_id.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be empty.")
    if not session_id:
        raise HTTPException(status_code=422, detail="session_id must not be empty.")

    if _is_explicit_topic_reset(question):
        memory.clear(session_id)
        prev_context = None
    else:
        prev_context = memory.get(session_id)
    intent_info, intent_llm_failed = _resolve_chat_intent(
        question,
        prev_context,
        intent_llm=intent_llm,
    )

    try:
        all_events = retrieve(
            question,
            driver=driver,
            intent_info=intent_info,
            use_community_summaries=False,
            limit=event_limit + 1,
        )
    except _neo4j_error_types() as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Neo4j unavailable: {exc}",
        ) from exc

    is_large = len(all_events) > event_limit
    limited_events = all_events[:event_limit]

    memory.save(
        session_id,
        entities=intent_info["entities"],
        start_date=intent_info["start_date"],
        end_date=intent_info["end_date"],
        events=limited_events,
    )

    if not limited_events:
        return ChatResponse(
            answer=EMPTY_RESULTS_ANSWER,
            events=[],
            graph=SubgraphResponse(nodes=[], edges=[]),
            citations=[],
            invalid_citations=[],
        )

    graph = _build_graph_from_events(limited_events)

    if intent_llm_failed:
        return ChatResponse(
            answer=LLM_FAILURE_ANSWER,
            events=[ChatEvent(**event) for event in limited_events],
            graph=graph,
            citations=[],
            invalid_citations=[],
        )

    narrative_input = limited_events
    citation_reference_events: list[dict[str, Any]] = list(limited_events)
    if is_large:
        try:
            summaries = fetch_community_summaries(
                intent_info["entities"],
                intent_info["start_date"],
                intent_info["end_date"],
                driver=driver,
            )
        except Exception as exc:
            logger.warning("Failed to fetch community summaries: %s", exc)
            summaries = []
        if summaries:
            narrative_input = summaries
            citation_reference_events.extend(summaries)

    try:
        answer = generate_narrative(question, narrative_input, llm=narrative_llm)
    except Exception as exc:
        logger.warning("Narrative LLM failed (%s); returning retrieved events only", exc)
        return ChatResponse(
            answer=LLM_FAILURE_ANSWER,
            events=[ChatEvent(**event) for event in limited_events],
            graph=graph,
            citations=[],
            invalid_citations=[],
        )

    citations = extract_citations(answer)
    invalid_citations = check_citations(answer, citation_reference_events)

    return ChatResponse(
        answer=answer,
        events=[ChatEvent(**event) for event in limited_events],
        graph=graph,
        citations=citations,
        invalid_citations=invalid_citations,
    )
