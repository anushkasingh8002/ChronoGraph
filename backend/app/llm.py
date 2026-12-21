"""Shared LangChain GPT-4o client and invocation helpers for backend/app."""

from __future__ import annotations

from typing import Any

from langchain_openai import ChatOpenAI

from config import load_settings

DEFAULT_LLM_MODEL = "gpt-4o"


def get_chat_llm(
    model: str = DEFAULT_LLM_MODEL,
    *,
    json_mode: bool = False,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> ChatOpenAI:
    """Create a LangChain ChatOpenAI instance configured from environment settings."""
    settings = load_settings()
    resolved_key = settings.openai_api_key if api_key is None else api_key
    kwargs: dict[str, Any] = {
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
