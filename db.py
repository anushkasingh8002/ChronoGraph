"""Neo4j database driver helper for ChronoGraph."""

from __future__ import annotations

from neo4j import Driver, GraphDatabase

from config import load_settings


def get_driver(
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
) -> Driver:
    """Return an official Neo4j Driver using settings from config or overrides."""
    current = load_settings()
    resolved_uri = current.neo4j_uri if uri is None else uri
    resolved_user = current.neo4j_user if user is None else user
    resolved_password = current.neo4j_password if password is None else password

    if not resolved_uri:
        raise ValueError("NEO4J_URI must be a non-empty string.")

    return GraphDatabase.driver(
        resolved_uri,
        auth=(resolved_user, resolved_password),
    )
