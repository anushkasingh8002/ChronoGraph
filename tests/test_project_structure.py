"""Tests verifying repository layout and configuration files."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_required_directories_exist() -> None:
    expected_dirs = [
        ROOT / "pipeline" / "dags",
        ROOT / "pipeline" / "extract",
        ROOT / "pipeline" / "validate",
        ROOT / "pipeline" / "load",
        ROOT / "pipeline" / "summarise",
        ROOT / "backend" / "app",
        ROOT / "data" / "mock",
        ROOT / "tests",
    ]
    for path in expected_dirs:
        assert path.is_dir(), f"Missing directory: {path}"


def test_requirements_contains_expected_packages() -> None:
    lines = [
        line.strip().lower()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    expected = [
        "neo4j",
        "llama-index",
        "llama-index-llms-ollama",
        "langchain",
        "langchain-openai",
        "langchain-community",
        "fastapi",
        "uvicorn",
        "python-dotenv",
        "pytest",
    ]
    for pkg in expected:
        assert pkg in lines, f"Missing requirement: {pkg}"


def test_env_example_has_required_keys() -> None:
    content = (ROOT / ".env.example").read_text(encoding="utf-8")
    keys = {
        line.split("=", 1)[0].strip()
        for line in content.splitlines()
        if line.strip() and not line.strip().startswith("#") and "=" in line
    }
    assert keys == {
        "NEO4J_URI",
        "NEO4J_USER",
        "NEO4J_PASSWORD",
        "OLLAMA_BASE_URL",
        "OPENAI_API_KEY",
    }


def test_docker_compose_configures_neo4j_5_and_ports() -> None:
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "image: neo4j:5" in compose
    assert "7474:7474" in compose
    assert "7687:7687" in compose
    assert "NEO4J_PASSWORD" in compose
