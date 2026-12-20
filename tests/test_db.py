"""Tests for Neo4j driver creation in db.py."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from unittest.mock import MagicMock

import pytest


def _load_db_module(monkeypatch: pytest.MonkeyPatch) -> tuple[types.ModuleType, MagicMock]:
    """Import db module, stubbing neo4j only when the package is absent."""
    driver_mock = MagicMock(name="driver_factory")

    if importlib.util.find_spec("neo4j") is None:
        fake_neo4j = types.ModuleType("neo4j")

        class FakeDriver:
            pass

        class FakeGraphDatabase:
            driver = staticmethod(driver_mock)

        fake_neo4j.Driver = FakeDriver
        fake_neo4j.GraphDatabase = FakeGraphDatabase
        monkeypatch.setitem(sys.modules, "neo4j", fake_neo4j)
        sys.modules.pop("db", None)
        db_mod = importlib.import_module("db")
    else:
        db_mod = importlib.import_module("db")
        monkeypatch.setattr(db_mod.GraphDatabase, "driver", driver_mock)

    return db_mod, driver_mock


def test_get_driver_uses_env_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_URI", "bolt://db-host:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j_admin")
    monkeypatch.setenv("NEO4J_PASSWORD", "neo4j_pass")

    db_mod, driver_mock = _load_db_module(monkeypatch)
    sentinel_driver = object()
    driver_mock.return_value = sentinel_driver

    result = db_mod.get_driver()

    assert result is sentinel_driver
    driver_mock.assert_called_once_with(
        "bolt://db-host:7687",
        auth=("neo4j_admin", "neo4j_pass"),
    )


def test_get_driver_allows_explicit_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_URI", "bolt://db-host:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j_admin")
    monkeypatch.setenv("NEO4J_PASSWORD", "neo4j_pass")

    db_mod, driver_mock = _load_db_module(monkeypatch)

    db_mod.get_driver(
        uri="bolt://readonly:7687",
        user="reader",
        password="reader_password",
    )

    driver_mock.assert_called_once_with(
        "bolt://readonly:7687",
        auth=("reader", "reader_password"),
    )


def test_get_driver_rejects_empty_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    db_mod, _ = _load_db_module(monkeypatch)

    with pytest.raises(ValueError, match="NEO4J_URI"):
        db_mod.get_driver(uri="")
