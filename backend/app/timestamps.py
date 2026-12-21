"""Shared timestamp serialisation and sorting helpers for backend/app."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def serialise_timestamp(value: Any) -> str | None:
    """Convert a Neo4j DateTime, Python datetime, or string into ISO 8601 text."""
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def timestamp_sort_key(value: Any) -> datetime:
    """Convert timestamp values (including Neo4j DateTime) to UTC datetime."""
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
