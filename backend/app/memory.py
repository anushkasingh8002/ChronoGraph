"""In-memory conversational session store for ChronoGraph."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import threading
import time
from typing import Any

DEFAULT_SESSION_TTL_SECONDS = 1800.0


@dataclass
class SessionContext:
    """Stored context for the most recent turn of a chat session."""

    entities: list[str] = field(default_factory=list)
    start_date: str | None = None
    end_date: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.monotonic)

    def copy(self) -> SessionContext:
        return SessionContext(
            entities=list(self.entities),
            start_date=self.start_date,
            end_date=self.end_date,
            events=[dict(event) for event in self.events],
            updated_at=self.updated_at,
        )


class SessionMemory:
    """Thread-safe in-memory session store keyed by session_id with optional TTL."""

    def __init__(
        self,
        *,
        ttl_seconds: float | None = DEFAULT_SESSION_TTL_SECONDS,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive when specified.")
        self._ttl_seconds = ttl_seconds
        self._time_fn = time_fn
        self._store: dict[str, SessionContext] = {}
        self._lock = threading.Lock()

    def _is_expired(self, ctx: SessionContext, now: float) -> bool:
        return (
            self._ttl_seconds is not None
            and (now - ctx.updated_at) >= self._ttl_seconds
        )

    def _purge_expired_locked(self, now: float) -> None:
        if self._ttl_seconds is None:
            return
        expired_ids = [
            sid
            for sid, ctx in self._store.items()
            if (now - ctx.updated_at) >= self._ttl_seconds
        ]
        for sid in expired_ids:
            self._store.pop(sid, None)

    def get(self, session_id: str) -> SessionContext | None:
        """Return a defensive copy of the session context, or None if absent/expired."""
        with self._lock:
            now = self._time_fn()
            ctx = self._store.get(session_id)
            if ctx is None:
                return None
            if self._is_expired(ctx, now):
                self._store.pop(session_id, None)
                return None
            return ctx.copy()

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

        now = self._time_fn()
        context = SessionContext(
            entities=[str(entity) for entity in entities],
            start_date=start_date,
            end_date=end_date,
            events=[dict(event) for event in events],
            updated_at=now,
        )
        with self._lock:
            self._purge_expired_locked(now)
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
