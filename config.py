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
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str = field(repr=False)
    ollama_base_url: str
    openai_api_key: str = field(repr=False)
    neo4j_readonly_user: str = ""
    neo4j_readonly_password: str = field(default="", repr=False)
    gemini_api_key: str = field(default="", repr=False)
    gemini_base_url: str = DEFAULT_GEMINI_BASE_URL
    gemini_model: str = DEFAULT_GEMINI_MODEL
    chat_llm_provider: str = ""


def load_settings(
    env_file: str | Path | None = None,
    *,
    override: bool = False,
) -> Settings:
    """Load environment variables via python-dotenv and return Settings."""
    dotenv_path = Path(env_file) if env_file is not None else DEFAULT_ENV_FILE
    load_dotenv(dotenv_path=dotenv_path, override=override)

    neo4j_user = os.getenv("NEO4J_USER") or DEFAULT_NEO4J_USER
    neo4j_password = os.getenv("NEO4J_PASSWORD", "")
    readonly_user_env = os.getenv("NEO4J_READONLY_USER", "").strip()
    if readonly_user_env:
        readonly_user = readonly_user_env
        readonly_password = os.getenv("NEO4J_READONLY_PASSWORD", "")
    else:
        readonly_user = neo4j_user
        readonly_password = neo4j_password

    return Settings(
        neo4j_uri=os.getenv("NEO4J_URI") or DEFAULT_NEO4J_URI,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL,
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        neo4j_readonly_user=readonly_user,
        neo4j_readonly_password=readonly_password,
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_base_url=os.getenv("GEMINI_BASE_URL") or DEFAULT_GEMINI_BASE_URL,
        gemini_model=os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
        chat_llm_provider=os.getenv("CHAT_LLM_PROVIDER", ""),
    )


settings = load_settings()

NEO4J_URI: str = settings.neo4j_uri
NEO4J_USER: str = settings.neo4j_user
NEO4J_PASSWORD: str = settings.neo4j_password
NEO4J_READONLY_USER: str = settings.neo4j_readonly_user
NEO4J_READONLY_PASSWORD: str = settings.neo4j_readonly_password
OLLAMA_BASE_URL: str = settings.ollama_base_url
OPENAI_API_KEY: str = settings.openai_api_key
GEMINI_API_KEY: str = settings.gemini_api_key
GEMINI_BASE_URL: str = settings.gemini_base_url
GEMINI_MODEL: str = settings.gemini_model
