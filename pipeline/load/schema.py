"""Neo4j schema constraints and indexes for ChronoGraph."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

from db import get_driver

if TYPE_CHECKING:
    from neo4j import Driver

ALLOWED_RELATIONS: tuple[str, ...] = (
    "ADVOCATED_FOR",
    "ARGUED_AGAINST",
    "COMMITTED_CODE",
    "PROPOSED",
    "APPROVED",
    "MENTIONED",
)

CONSTRAINT_STATEMENTS: tuple[str, ...] = (
    "CREATE CONSTRAINT person_name IF NOT EXISTS FOR (p:Person) REQUIRE p.name IS UNIQUE",
    "CREATE CONSTRAINT tech_name IF NOT EXISTS FOR (t:Technology) REQUIRE t.name IS UNIQUE",
    "CREATE CONSTRAINT team_name IF NOT EXISTS FOR (tm:Team) REQUIRE tm.name IS UNIQUE",
    "CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
    "CREATE CONSTRAINT decision_id IF NOT EXISTS FOR (dec:Decision) REQUIRE dec.id IS UNIQUE",
)

INDEX_STATEMENTS: tuple[str, ...] = tuple(
    f"CREATE INDEX {relation.lower()}_timestamp IF NOT EXISTS "
    f"FOR ()-[r:{relation}]-() ON (r.timestamp)"
    for relation in ALLOWED_RELATIONS
)

SCHEMA_STATEMENTS: tuple[str, ...] = CONSTRAINT_STATEMENTS + INDEX_STATEMENTS


def _apply_statements(session, statements: tuple[str, ...]) -> None:
    for statement in statements:
        session.run(statement)


def ensure_schema(
    driver: Driver | None = None,
    *,
    database: str | None = None,
) -> list[str]:
    """Create Neo4j uniqueness constraints and timestamp indexes if missing."""
    statements = SCHEMA_STATEMENTS
    driver_ctx = nullcontext(driver) if driver is not None else get_driver()

    with driver_ctx as active_driver:
        with active_driver.session(database=database) as session:
            _apply_statements(session, statements)
    return list(statements)


if __name__ == "__main__":
    executed = ensure_schema()
    print(f"Applied {len(executed)} Neo4j schema statement(s).")
