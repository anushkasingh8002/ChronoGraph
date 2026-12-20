"""Idempotent Neo4j triple loader for ChronoGraph."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from db import get_driver
from pipeline.load.schema import ALLOWED_RELATIONS

if TYPE_CHECKING:
    from neo4j import Driver

REQUIRED_TRIPLE_FIELDS: tuple[str, ...] = (
    "subject",
    "subject_type",
    "relation",
    "object",
    "object_type",
    "timestamp",
    "source_id",
)

NODE_KEY_PROPERTY: dict[str, str] = {
    "Person": "name",
    "Technology": "name",
    "Team": "name",
    "Decision": "id",
    "Document": "id",
}


_BASE_RELATION_TEMPLATE = (
    "MERGE (s:{subject_label} {{{subject_key}: $subject}})\n"
    "MERGE (o:{object_label} {{{object_key}: $object}})\n"
    "MERGE (s)-[r:__RELATION__ {{source_id: $source_id}}]->(o)\n"
    "SET r.timestamp = datetime($timestamp)\n"
    "MERGE (doc:Document {{id: $source_id}})\n"
    "SET doc.timestamp = datetime($timestamp)\n"
    "FOREACH (_ IN CASE WHEN $subject_type <> 'Document' OR $subject <> $source_id "
    "THEN [1] ELSE [] END |\n"
    "    MERGE (doc)-[ms:MENTIONED {{source_id: $source_id}}]->(s)\n"
    "    SET ms.timestamp = datetime($timestamp)\n"
    ")\n"
    "FOREACH (_ IN CASE WHEN $object_type <> 'Document' OR $object <> $source_id "
    "THEN [1] ELSE [] END |\n"
    "    MERGE (doc)-[mo:MENTIONED {{source_id: $source_id}}]->(o)\n"
    "    SET mo.timestamp = datetime($timestamp)\n"
    ")"
)


RELATION_TEMPLATES: dict[str, str] = {
    relation: _BASE_RELATION_TEMPLATE.replace("__RELATION__", relation)
    for relation in ALLOWED_RELATIONS
}


@dataclass(frozen=True)
class LoadResult:
    """Summary returned by load_triples."""

    triples_loaded: int
    documents_seen: int


def _normalise_timestamp(value: Any) -> str:
    """Validate and normalise a triple timestamp into an ISO 8601 string."""
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.isoformat()

    if not isinstance(value, str) or not value.strip():
        raise ValueError("Triple field 'timestamp' must be a non-empty ISO 8601 string or datetime.")

    raw = value.strip()
    candidate = f"{raw[:-1]}+00:00" if raw.endswith("Z") else raw
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO 8601 timestamp: {value!r}") from exc

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.isoformat()


def _require_non_empty_str(triple: Mapping[str, Any], field_name: str) -> str:
    value = triple.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Triple field {field_name!r} must be a non-empty string.")
    return value.strip()


def prepare_triple_query(triple: Mapping[str, Any]) -> tuple[str, dict[str, str]]:
    """Validate a triple and select the Cypher query template for its relation."""
    missing = [field for field in REQUIRED_TRIPLE_FIELDS if field not in triple]
    if missing:
        raise ValueError(f"Triple missing required fields: {missing}")

    subject = _require_non_empty_str(triple, "subject")
    subject_type = _require_non_empty_str(triple, "subject_type")
    relation = _require_non_empty_str(triple, "relation")
    obj = _require_non_empty_str(triple, "object")
    object_type = _require_non_empty_str(triple, "object_type")
    source_id = _require_non_empty_str(triple, "source_id")
    timestamp_iso = _normalise_timestamp(triple["timestamp"])

    if relation not in RELATION_TEMPLATES:
        raise ValueError(
            f"Unsupported relation {relation!r}; allowed: {ALLOWED_RELATIONS}"
        )
    if subject_type not in NODE_KEY_PROPERTY:
        raise ValueError(
            f"Unsupported subject_type {subject_type!r}; allowed: {tuple(NODE_KEY_PROPERTY)}"
        )
    if object_type not in NODE_KEY_PROPERTY:
        raise ValueError(
            f"Unsupported object_type {object_type!r}; allowed: {tuple(NODE_KEY_PROPERTY)}"
        )

    query = RELATION_TEMPLATES[relation].format(
        subject_label=subject_type,
        subject_key=NODE_KEY_PROPERTY[subject_type],
        object_label=object_type,
        object_key=NODE_KEY_PROPERTY[object_type],
    )
    params = {
        "subject": subject,
        "subject_type": subject_type,
        "object": obj,
        "object_type": object_type,
        "source_id": source_id,
        "timestamp": timestamp_iso,
    }
    return query, params


def _write_batch(tx, prepared: list[tuple[str, dict[str, str]]]) -> None:
    for query, params in prepared:
        tx.run(query, **params)


def load_triples(
    triples: Iterable[Mapping[str, Any]],
    driver: Driver | None = None,
    *,
    database: str | None = None,
) -> LoadResult:
    """Validate and idempotently MERGE extracted triples into Neo4j."""
    prepared = [prepare_triple_query(triple) for triple in triples]
    if not prepared:
        return LoadResult(triples_loaded=0, documents_seen=0)

    unique_sources = {params["source_id"] for _, params in prepared}
    driver_ctx = nullcontext(driver) if driver is not None else get_driver()

    with driver_ctx as active_driver:
        with active_driver.session(database=database) as session:
            session.execute_write(_write_batch, prepared)

    return LoadResult(
        triples_loaded=len(prepared),
        documents_seen=len(unique_sources),
    )
