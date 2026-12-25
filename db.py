"""Neo4j database driver helper for ChronoGraph."""

from __future__ import annotations

from typing import Any

try:
    from neo4j import Driver, GraphDatabase
except ImportError:  # pragma: no cover - deferred until driver creation when absent
    Driver = Any  # type: ignore[misc, assignment]
    GraphDatabase = None  # type: ignore[assignment]

from config import load_settings


def _build_driver(
    uri: str | None,
    user: str | None,
    password: str | None,
    *,
    readonly: bool,
) -> Driver:
    current = load_settings()
    raw_uri = current.neo4j_uri if uri is None else uri
    resolved_uri = raw_uri.strip() if isinstance(raw_uri, str) else ""
    default_user = (
        current.neo4j_readonly_user if readonly else current.neo4j_user
    )
    default_password = (
        current.neo4j_readonly_password if readonly else current.neo4j_password
    )
    raw_user = default_user if user is None else user
    resolved_user = raw_user.strip() if isinstance(raw_user, str) else ""
    resolved_password = default_password if password is None else password

    if not resolved_uri:
        raise ValueError("NEO4J_URI must be a non-empty string.")
    if not resolved_user:
        raise ValueError("NEO4J_USER must be a non-empty string.")
    if GraphDatabase is None:
        raise ImportError(
            "The 'neo4j' package is required to connect to Neo4j. "
            "Run 'pip install -r requirements.txt'."
        )

    return GraphDatabase.driver(
        resolved_uri,
        auth=(resolved_user, resolved_password),
    )


def get_driver(
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
) -> Driver:
    """Return an official Neo4j Driver using settings from config or overrides."""
    return _build_driver(uri, user, password, readonly=False)


def get_readonly_driver(
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
) -> Driver:
    """Return an official Neo4j Driver using read-only credentials from config."""
    return _build_driver(uri, user, password, readonly=True)
