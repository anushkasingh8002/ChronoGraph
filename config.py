"""Environment configuration loader for ChronoGraph."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ENV_FILE = BASE_DIR / ".env"

DEFAULT_NEO4J_URI = "bolt://localhost:7687"
DEFAULT_NEO4J_USER = "neo4j"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str = field(repr=False)
    ollama_base_url: str
    openai_api_key: str = field(repr=False)


def load_settings(
    env_file: str | Path | None = None,
    *,
    override: bool = False,
) -> Settings:
    """Load environment variables via python-dotenv and return Settings."""
    dotenv_path = Path(env_file) if env_file is not None else DEFAULT_ENV_FILE
    load_dotenv(dotenv_path=dotenv_path, override=override)

    return Settings(
        neo4j_uri=os.getenv("NEO4J_URI") or DEFAULT_NEO4J_URI,
        neo4j_user=os.getenv("NEO4J_USER") or DEFAULT_NEO4J_USER,
        neo4j_password=os.getenv("NEO4J_PASSWORD", ""),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL,
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
    )


settings = load_settings()

NEO4J_URI: str = settings.neo4j_uri
NEO4J_USER: str = settings.neo4j_user
NEO4J_PASSWORD: str = settings.neo4j_password
OLLAMA_BASE_URL: str = settings.ollama_base_url
OPENAI_API_KEY: str = settings.openai_api_key
