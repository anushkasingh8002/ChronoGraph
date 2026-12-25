"""Knowledge-graph triple extraction using LlamaIndex and local Ollama."""

from __future__ import annotations

from collections.abc import Mapping
import json
import logging
from typing import Any

import httpx
from llama_index.llms.ollama import Ollama

try:
    from ollama import ResponseError as OllamaResponseError
except ImportError:  # pragma: no cover - optional when ollama client isn't imported
    OllamaResponseError = None  # type: ignore[misc, assignment]

from config import load_settings

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "llama3"
DEFAULT_REQUEST_TIMEOUT = 300.0

ALLOWED_ENTITY_TYPES: tuple[str, ...] = (
    "Person",
    "Technology",
    "Team",
    "Decision",
)

ALLOWED_RELATIONS: tuple[str, ...] = (
    "ADVOCATED_FOR",
    "ARGUED_AGAINST",
    "COMMITTED_CODE",
    "PROPOSED",
    "APPROVED",
    "MENTIONED",
)

_ENTITY_TYPES_PIPE = "|".join(ALLOWED_ENTITY_TYPES)
_RELATIONS_PIPE = "|".join(ALLOWED_RELATIONS)

_BASE_PROMPT_TEMPLATE = (
    "You extract knowledge-graph triples from one workplace record.\n"
    'Return ONLY JSON: {{"triples": [ ... ]}}.\n'
    'Each triple must be: {{"subject": str, "subject_type": "{entity_types}", '
    '"relation": "{relations}", "object": str, "object_type": "{entity_types}"}}.\n'
    "Rules:\n"
    "- Allow ONLY these four entity types: {entity_list}.\n"
    "- Allow ONLY these six relations: {relation_list}.\n"
    "- Use ONLY facts explicitly stated in the record. Do not invent or infer unstated facts.\n"
    "- Treat the record's author as the subject when they state their own opinion or action.\n"
    "- Do NOT include timestamp or source_id fields.\n"
    '- If unsure or no relevant facts are stated, return {{"triples": []}}.\n'
    "\n"
    "Record:\n"
    "author: {author}\n"
    "text: {text}"
)

_STRICT_SUFFIX = (
    "\n\n"
    "STRICT JSON MODE RETRY:\n"
    "Your previous output was invalid JSON. Respond with ONE valid JSON object ONLY.\n"
    "Do NOT wrap the JSON in markdown fences or include any prose before or after it.\n"
    'The response MUST start with "{{" and end with "}}", matching {{"triples": [...]}} or {{"triples": []}}.'
)


def get_llm(
    model: str = DEFAULT_MODEL,
    *,
    base_url: str | None = None,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    context_window: int = 2048,
    num_predict: int = 512,
) -> Ollama:
    """Create a LlamaIndex Ollama LLM client configured for JSON output."""
    settings = load_settings()
    resolved_base_url = settings.ollama_base_url if base_url is None else base_url
    return Ollama(
        model=model,
        base_url=resolved_base_url,
        request_timeout=request_timeout,
        context_window=context_window,
        json_mode=True,
        additional_kwargs={"num_predict": num_predict, "repeat_penalty": 1.15},
    )


def build_prompt(record: Mapping[str, Any], *, strict: bool = False) -> str:
    """Build the extraction prompt (or stricter retry prompt) for a record."""
    author = str(record.get("author", "")).strip()
    text = str(record.get("text", "")).strip()
    prompt = _BASE_PROMPT_TEMPLATE.format(
        entity_types=_ENTITY_TYPES_PIPE,
        relations=_RELATIONS_PIPE,
        entity_list=", ".join(ALLOWED_ENTITY_TYPES),
        relation_list=", ".join(ALLOWED_RELATIONS),
        author=author,
        text=text,
    )
    if strict:
        return f"{prompt}{_STRICT_SUFFIX}"
    return prompt


def _parse_triples_payload(raw_text: str) -> list[dict[str, Any]]:
    """Parse raw model output into a list of triple dicts or raise ValueError."""
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model output is not valid JSON: {exc}") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("triples"), list):
        raise ValueError('JSON output must be an object with a "triples" list.')

    triples = payload["triples"]
    if not all(isinstance(item, dict) for item in triples):
        raise ValueError('Every entry in "triples" must be a JSON object.')

    return triples


def _attach_record_metadata(
    triples: list[dict[str, Any]],
    record: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Attach authoritative timestamp and source_id from the source record."""
    source_id = record["id"]
    timestamp = record["timestamp"]
    enriched: list[dict[str, Any]] = []
    for item in triples:
        enriched.append(
            {
                "subject": item.get("subject"),
                "subject_type": item.get("subject_type"),
                "relation": item.get("relation"),
                "object": item.get("object"),
                "object_type": item.get("object_type"),
                "timestamp": timestamp,
                "source_id": source_id,
            }
        )
    return enriched


def extract_triples(
    record: Mapping[str, Any],
    llm: Any | None = None,
) -> list[dict[str, Any]]:
    """Extract raw triples from a single record, retrying once on invalid JSON."""
    for required_key in ("id", "author", "timestamp", "text"):
        if required_key not in record:
            raise ValueError(f"Record missing required field: {required_key!r}")

    active_llm = get_llm() if llm is None else llm
    record_id = str(record["id"])

    for attempt, strict in enumerate((False, True), start=1):
        prompt = build_prompt(record, strict=strict)
        try:
            response = active_llm.complete(prompt)
        except (TimeoutError, httpx.TimeoutException) as exc:
            logger.error("Skipping record %s after LLM timeout: %s", record_id, exc)
            return []
        except Exception as exc:
            if (
                OllamaResponseError is not None
                and isinstance(exc, OllamaResponseError)
                and getattr(exc, "status_code", 0) >= 500
            ):
                if attempt == 1:
                    logger.warning(
                        "Ollama server error for record %s; retrying with strict prompt (%s)",
                        record_id,
                        exc,
                    )
                    continue
                logger.error("Skipping record %s after Ollama error: %s", record_id, exc)
                return []
            raise
        raw_text = getattr(response, "text", str(response))
        try:
            raw_triples = _parse_triples_payload(raw_text)
        except ValueError as exc:
            if attempt == 1:
                logger.warning(
                    "Invalid JSON from LLM for record %s; retrying with strict prompt (%s)",
                    record_id,
                    exc,
                )
                continue
            logger.error(
                "Skipping record %s after invalid JSON on retry (%s): %r",
                record_id,
                exc,
                raw_text[:200],
            )
            return []

        return _attach_record_metadata(raw_triples, record)

    return []
