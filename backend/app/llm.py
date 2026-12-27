"""Shared LangChain GPT-4o client and invocation helpers for backend/app."""

from __future__ import annotations

from typing import Any
import warnings

from config import load_settings

with warnings.catch_warnings():
    # langchain_core unconditionally imports pydantic.v1 for v1/v2 compatibility helpers,
    # emitting a benign Python 3.14 UserWarning even though this project uses Pydantic v2.
    warnings.filterwarnings(
        "ignore",
        message=r"Core Pydantic V1 functionality isn't compatible with Python 3\.14 or greater\.",
        category=UserWarning,
        module=r"^(?:langchain_core\.utils\.pydantic|pydantic\.v1)$",
    )
    from langchain_openai import ChatOpenAI

DEFAULT_LLM_MODEL = "gpt-4o"


def _should_use_gemini(
    settings,
    *,
    api_key: str | None,
    model: str,
) -> bool:
    """Return True when Gemini's OpenAI-compatible endpoint should back ChatOpenAI."""
    if api_key is not None or model != DEFAULT_LLM_MODEL:
        return False
    provider = settings.chat_llm_provider.strip().lower()
    if provider == "gemini":
        return bool(settings.gemini_api_key.strip())
    if provider == "openai":
        return False
    return bool(settings.gemini_api_key.strip()) and not bool(
        settings.openai_api_key.strip()
    )


def get_chat_llm(
    model: str = DEFAULT_LLM_MODEL,
    *,
    json_mode: bool = False,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> ChatOpenAI:
    """Create a LangChain ChatOpenAI client configured for OpenAI or Gemini API."""
    settings = load_settings()
    if _should_use_gemini(settings, api_key=api_key, model=model):
        resolved_model = settings.gemini_model
        resolved_key = settings.gemini_api_key.strip()
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "temperature": temperature,
            "api_key": resolved_key,
            "base_url": settings.gemini_base_url,
        }
    else:
        resolved_key = settings.openai_api_key if api_key is None else api_key
        kwargs = {
            "model": model,
            "temperature": temperature,
            "api_key": resolved_key,
        }
    if json_mode:
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
    return ChatOpenAI(**kwargs)


def invoke_llm_text(llm: Any, prompt: str) -> str:
    """Invoke a LangChain ChatModel or compatible mock LLM and return text."""
    if hasattr(llm, "invoke"):
        response = llm.invoke(prompt)
    elif hasattr(llm, "complete"):
        response = llm.complete(prompt)
    else:
        raise TypeError("LLM object must implement invoke() or complete().")

    content = getattr(response, "content", getattr(response, "text", response))
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "".join(parts)
    return str(content)
