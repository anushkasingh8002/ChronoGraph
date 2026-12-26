"""Community summarisation over (technology, month) edge clusters in Neo4j."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING, Any

import httpx
from llama_index.llms.ollama import Ollama

try:
    from ollama import ResponseError as OllamaResponseError
except ImportError:  # pragma: no cover
    OllamaResponseError = None  # type: ignore[misc, assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import load_settings
from db import get_driver

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "llama3"
DEFAULT_REQUEST_TIMEOUT = 300.0

SUMMARY_INSTRUCTION = (
    "Summarise these events in one paragraph, keeping the main people "
    "and the order of events"
)

FETCH_EDGES_QUERY = """
MATCH (p)-[r]->(t)
WHERE NOT p:Document AND NOT p:Community
  AND NOT t:Document AND NOT t:Community
  AND r.timestamp IS NOT NULL
  AND r.source_id IS NOT NULL
RETURN r.timestamp AS timestamp,
       coalesce(p.name, p.id) AS person,
       type(r) AS relation,
       coalesce(t.name, t.id) AS technology,
       r.source_id AS source_id
ORDER BY r.timestamp ASC
""".strip()

UPSERT_COMMUNITY_QUERY = """
MERGE (c:Community {id: $community_id})
SET c.topic = $technology,
    c.technology = $technology,
    c.entities = $entities,
    c.month = $month,
    c.timestamp = datetime($start_timestamp),
    c.start_timestamp = datetime($start_timestamp),
    c.end_timestamp = datetime($end_timestamp),
    c.summary = $summary,
    c.source_ids = $source_ids
WITH c
UNWIND $source_ids AS sid
MERGE (d:Document {id: sid})
MERGE (c)-[cov:COVERS {source_id: sid}]->(d)
SET cov.timestamp = datetime($start_timestamp)
""".strip()

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def get_llm(
    model: str = DEFAULT_MODEL,
    *,
    base_url: str | None = None,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    context_window: int = 4096,
    num_predict: int = 512,
) -> Ollama:
    """Create a LlamaIndex Ollama LLM client for community paragraph summaries."""
    settings = load_settings()
    resolved_base_url = settings.ollama_base_url if base_url is None else base_url
    return Ollama(
        model=model,
        base_url=resolved_base_url,
        request_timeout=request_timeout,
        context_window=context_window,
        additional_kwargs={"num_predict": num_predict, "repeat_penalty": 1.15},
    )


def _call_summary_llm(llm: Any, prompt: str) -> str:
    if hasattr(llm, "complete"):
        response = llm.complete(prompt)
        return str(getattr(response, "text", response)).strip()
    if hasattr(llm, "invoke"):
        response = llm.invoke(prompt)
        return str(getattr(response, "content", response)).strip()
    raise TypeError("LLM object must implement complete() or invoke().")


def _parse_timestamp(value: Any) -> datetime:
    if hasattr(value, "to_native"):
        value = value.to_native()
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        candidate = f"{raw[:-1]}+00:00" if raw.endswith("Z") else raw
        parsed = datetime.fromisoformat(candidate)
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    raise ValueError(f"Invalid event timestamp: {value!r}")


def _serialise_timestamp(value: Any) -> str:
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _make_community_id(technology: str, month: str) -> str:
    slug = _SLUG_RE.sub("-", technology.strip().lower()).strip("-") or "topic"
    return f"community-{slug}-{month}"


def group_edges_by_technology_and_month(
    events: Iterable[Mapping[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Group edge events by (technology, YYYY-MM) and sort chronologically."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for event in events:
        technology = str(event.get("technology") or "").strip()
        source_id = str(event.get("source_id") or "").strip()
        raw_ts = event.get("timestamp")
        if not technology or not source_id or raw_ts is None:
            continue
        dt = _parse_timestamp(raw_ts)
        month = dt.astimezone(timezone.utc).strftime("%Y-%m")
        buckets[(technology, month)].append(
            {
                "timestamp": dt.isoformat(),
                "person": str(event.get("person") or ""),
                "relation": str(event.get("relation") or ""),
                "technology": technology,
                "source_id": source_id,
            }
        )

    ordered: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for key in sorted(buckets.keys(), key=lambda pair: (pair[1], pair[0])):
        group_events = sorted(
            buckets[key],
            key=lambda item: _parse_timestamp(item["timestamp"]),
        )
        ordered[key] = group_events
    return ordered


def build_summary_prompt(
    technology: str,
    month: str,
    events: Sequence[Mapping[str, Any]],
) -> str:
    """Build the LLM prompt for summarising a (technology, month) cluster."""
    lines = [
        f"- [{event['source_id']}] {event['timestamp']} | "
        f"{event['person']} {event['relation']} {event['technology']}"
        for event in events
    ]
    events_block = "\n".join(lines)
    return (
        f"{SUMMARY_INSTRUCTION}.\n"
        f"Technology: {technology}\n"
        f"Month: {month}\n"
        f"Events (oldest first):\n"
        f"{events_block}"
    )


def _fetch_edges_tx(tx) -> list[dict[str, Any]]:
    result = tx.run(FETCH_EDGES_QUERY)
    return [dict(row) for row in result]


def _write_communities_tx(tx, communities: Sequence[Mapping[str, Any]]) -> None:
    for item in communities:
        tx.run(
            UPSERT_COMMUNITY_QUERY,
            community_id=item["community_id"],
            technology=item["technology"],
            entities=item["entities"],
            month=item["month"],
            start_timestamp=item["start_timestamp"],
            end_timestamp=item["end_timestamp"],
            summary=item["summary"],
            source_ids=item["source_ids"],
        )


def _fallback_cluster_summary(
    technology: str,
    month: str,
    events: Sequence[Mapping[str, Any]],
) -> str:
    parts = [
        f"{e['person']} ({e['relation']} {technology}) [{e['source_id']}]"
        for e in events
    ]
    return f"In {month} for {technology}: " + "; ".join(parts) + "."


def summarise_graph(
    *,
    driver: Driver | None = None,
    llm: Any | None = None,
    model: str = DEFAULT_MODEL,
    base_url: str | None = None,
    database: str | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Group Neo4j edges by technology and month, summarise each, and store Community nodes."""
    driver_ctx = nullcontext(driver) if driver is not None else get_driver()
    with driver_ctx as active_driver:
        with active_driver.session(database=database) as session:
            raw_edges = session.execute_read(_fetch_edges_tx)

        grouped = group_edges_by_technology_and_month(raw_edges)
        if not grouped:
            return []

        active_llm = get_llm(model=model, base_url=base_url) if llm is None else llm
        communities: list[dict[str, Any]] = []

        for (technology, month), group_events in grouped.items():
            prompt = build_summary_prompt(technology, month, group_events)
            try:
                summary_text = _call_summary_llm(active_llm, prompt)
            except (TimeoutError, httpx.TimeoutException) as exc:
                logger.warning(
                    "Summary LLM timed out for (%s, %s); using deterministic fallback (%s).",
                    technology,
                    month,
                    exc,
                )
                summary_text = ""
            except Exception as exc:
                if (
                    OllamaResponseError is not None
                    and isinstance(exc, OllamaResponseError)
                    and getattr(exc, "status_code", 0) >= 500
                ):
                    logger.warning(
                        "Ollama error for (%s, %s); using deterministic fallback (%s).",
                        technology,
                        month,
                        exc,
                    )
                    summary_text = ""
                else:
                    raise
            if not summary_text:
                logger.warning(
                    "Empty summary returned for (%s, %s); using deterministic fallback.",
                    technology,
                    month,
                )
                summary_text = _fallback_cluster_summary(technology, month, group_events)

            seen_ids: set[str] = set()
            source_ids: list[str] = []
            seen_entities: set[str] = {technology}
            entities: list[str] = [technology]
            for ev in group_events:
                sid = ev["source_id"]
                if sid not in seen_ids:
                    seen_ids.add(sid)
                    source_ids.append(sid)
                person = str(ev.get("person") or "").strip()
                if person and person not in seen_entities:
                    seen_entities.add(person)
                    entities.append(person)

            start_ts = _serialise_timestamp(group_events[0]["timestamp"])
            end_ts = _serialise_timestamp(group_events[-1]["timestamp"])
            communities.append(
                {
                    "community_id": _make_community_id(technology, month),
                    "technology": technology,
                    "entities": entities,
                    "month": month,
                    "timestamp": start_ts,
                    "start_timestamp": start_ts,
                    "end_timestamp": end_ts,
                    "summary": summary_text,
                    "source_ids": source_ids,
                }
            )

        if not dry_run and communities:
            with active_driver.session(database=database) as session:
                session.execute_write(_write_communities_tx, communities)

    return communities


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building Neo4j Community summaries."""
    parser = argparse.ArgumentParser(
        description="Summarise Neo4j edges by technology and month into Community nodes."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--database", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    created = summarise_graph(
        model=args.model,
        base_url=args.base_url,
        database=args.database,
        dry_run=args.dry_run,
    )
    print(f"Generated {len(created)} community summary node(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
