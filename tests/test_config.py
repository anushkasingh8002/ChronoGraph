"""Tests for configuration loading in config.py."""

from __future__ import annotations

from pathlib import Path

import pytest

import config

ENV_KEYS = (
    "NEO4J_URI",
    "NEO4J_USER",
    "NEO4J_PASSWORD",
    "OLLAMA_BASE_URL",
    "OPENAI_API_KEY",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_load_settings_defaults(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _clear_env(monkeypatch)
    missing_env = tmp_path / ".env"

    loaded = config.load_settings(env_file=missing_env)

    assert loaded.neo4j_uri == "bolt://localhost:7687"
    assert loaded.neo4j_user == "neo4j"
    assert loaded.neo4j_password == ""
    assert loaded.ollama_base_url == "http://localhost:11434"
    assert loaded.openai_api_key == ""


def test_load_settings_from_dotenv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "NEO4J_URI=bolt://neo4j:7687",
                "NEO4J_USER=chronograph",
                "NEO4J_PASSWORD=secret-pass",
                "OLLAMA_BASE_URL=http://ollama:11434",
                "OPENAI_API_KEY=sk-test-key",
            ]
        ),
        encoding="utf-8",
    )

    loaded = config.load_settings(env_file=env_file, override=True)

    assert loaded.neo4j_uri == "bolt://neo4j:7687"
    assert loaded.neo4j_user == "chronograph"
    assert loaded.neo4j_password == "secret-pass"
    assert loaded.ollama_base_url == "http://ollama:11434"
    assert loaded.openai_api_key == "sk-test-key"


def test_settings_repr_hides_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("NEO4J_PASSWORD", "top-secret-password")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-top-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-top-secret")

    loaded = config.load_settings(env_file=tmp_path / ".env")
    rendered = repr(loaded)

    assert "top-secret-password" not in rendered
    assert "sk-top-secret" not in rendered
    assert "AIza-top-secret" not in rendered
