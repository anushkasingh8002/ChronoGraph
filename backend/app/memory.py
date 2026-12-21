"""In-memory conversational session store for ChronoGraph."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import threading
from typing import Any


@dataclass
class SessionContext:
    """Stored context for the most recent turn of a chat session."""

    entities: list[str] = field(default_factory=list)
    start_date: str | None = None
    end_date: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    def copy(self) -> SessionContext:
        return SessionContext(
            entities=list(self.entities),
            start_date=self.start_date,
            end_date=self.end_date,
            events=[dict(event) for event in self.events],
        )


class SessionMemory:
    """Thread-safe in-memory session store keyed by session_id."""

    def __init__(self) -> None:
        self._store: dict[str, SessionContext] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str) -> SessionContext | None:
        """Return a defensive copy of the session context, or None if absent."""
        with self._lock:
            ctx = self._store.get(session_id)
            return ctx.copy() if ctx is not None else None

    def save(
        self,
        session_id: str,
        *,
        entities: Sequence[str] = (),
        start_date: str | None = None,
        end_date: str | None = None,
        events: Sequence[Mapping[str, Any]] = (),
    ) -> SessionContext:
        """Store entities, date range, and retrieved events for session_id."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        context = SessionContext(
            entities=[str(entity) for entity in entities],
            start_date=start_date,
            end_date=end_date,
            events=[dict(event) for event in events],
        )
        with self._lock:
            self._store[session_id] = context
            return context.copy()

    def clear(self, session_id: str) -> None:
        """Remove stored state for a single session_id."""
        with self._lock:
            self._store.pop(session_id, None)

    def clear_all(self) -> None:
        """Clear all stored sessions."""
        with self._lock:
            self._store.clear()


session_memory = SessionMemory()
