"""FastAPI backend for ChronoGraph temporal knowledge-graph queries."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, datetime, time, timezone
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING, Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from db import get_readonly_driver
from pipeline.validate.aliases import normalise

if TYPE_CHECKING:
    from neo4j import Driver

DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ISO_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?$"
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


def get_db_driver() -> Iterator[Driver]:
    """Yield a read-only Neo4j driver for the duration of a request."""
    with get_readonly_driver() as driver:
        yield driver


def _serialise_timestamp(value: Any) -> str | None:
    """Convert a Neo4j DateTime, Python datetime, or string into ISO 8601 text."""
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _timestamp_sort_key(value: Any) -> datetime:
    """Convert timestamp values (including Neo4j DateTime) to UTC datetime for sorting."""
    if hasattr(value, "to_native"):
        value = value.to_native()
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        candidate = f"{raw[:-1]}+00:00" if raw.endswith("Z") else raw
        try:
            parsed = datetime.fromisoformat(candidate)
            return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.min.replace(tzinfo=timezone.utc)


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
) -> list[dict[str, Any]]:
    result = tx.run(
        SUBGRAPH_QUERY,
        entities=entities,
        start=start_iso,
        end=end_iso,
    )
    return [dict(row) for row in result]


app = FastAPI(
    title="ChronoGraph API",
    description="Temporal GraphRAG API for enterprise forensics",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health(driver: Driver = Depends(get_db_driver)) -> HealthResponse | JSONResponse:
    """Verify Neo4j read-only connectivity and return service status."""
    try:
        driver.verify_connectivity()
        with driver.session() as session:
            ok = session.execute_read(_check_health_tx)
        if not ok:
            raise RuntimeError("Neo4j health query returned unexpected result.")
    except Exception as exc:
        payload = HealthResponse(
            status="error",
            neo4j="unreachable",
            detail=str(exc),
        )
        return JSONResponse(status_code=503, content=payload.model_dump())

    return HealthResponse(status="ok", neo4j="connected")


@app.get("/source/{source_id}", response_model=SourceResponse)
def get_source(
    source_id: str,
    driver: Driver = Depends(get_db_driver),
) -> SourceResponse:
    """Return the original record metadata stored on a Neo4j Document node."""
    with driver.session() as session:
        row = session.execute_read(_fetch_source_tx, source_id)

    if row is None:
        raise HTTPException(status_code=404, detail=f"Source {source_id!r} not found.")

    return SourceResponse(
        source_id=str(row["source_id"]),
        author=row.get("author"),
        timestamp=_serialise_timestamp(row.get("timestamp")),
        text=row.get("text"),
        url=row.get("url"),
    )


@app.get("/subgraph", response_model=SubgraphResponse)
def get_subgraph(
    entities: list[str] = Query(..., description="Entity names to filter by"),
    start: str | None = Query(default=None, description="Start date/datetime (ISO 8601)"),
    end: str | None = Query(default=None, description="End date/datetime (ISO 8601)"),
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

    with driver.session() as session:
        rows = session.execute_read(
            _fetch_subgraph_tx,
            normalised_entities,
            start_iso,
            end_iso,
        )

    rows.sort(key=lambda r: _timestamp_sort_key(r.get("timestamp")))

    nodes_by_id: dict[str, SubgraphNode] = {}
    edges: list[SubgraphEdge] = []

    for row in rows:
        src = str(row["source"])
        tgt = str(row["target"])
        src_type = str(row.get("source_type") or "Entity")
        tgt_type = str(row.get("target_type") or "Entity")

        if src not in nodes_by_id:
            nodes_by_id[src] = SubgraphNode(id=src, label=src, type=src_type)
        if tgt not in nodes_by_id:
            nodes_by_id[tgt] = SubgraphNode(id=tgt, label=tgt, type=tgt_type)

        edges.append(
            SubgraphEdge(
                source=src,
                target=tgt,
                relation=str(row["relation"]),
                timestamp=_serialise_timestamp(row.get("timestamp")) or "",
                source_id=row.get("source_id"),
            )
        )

    return SubgraphResponse(nodes=list(nodes_by_id.values()), edges=edges)
