"""Schema validation, alias normalisation, and deduplication for raw triples."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

from pipeline.validate.aliases import normalise

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "triples_raw.json"
DEFAULT_CLEAN_PATH = PROJECT_ROOT / "data" / "triples_clean.json"

ALLOWED_RELATIONS: tuple[str, ...] = (
    "ADVOCATED_FOR",
    "ARGUED_AGAINST",
    "COMMITTED_CODE",
    "PROPOSED",
    "APPROVED",
    "MENTIONED",
)

ALLOWED_ENTITY_TYPES: tuple[str, ...] = (
    "Person",
    "Technology",
    "Team",
    "Decision",
    "Document",
)

ISO_8601_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?$"
)


def _validate_timestamp(value: Any) -> tuple[str | None, str | None]:
    """Validate and normalise timestamp to ISO 8601 string, or return an error."""
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.isoformat(), None

    if not isinstance(value, str) or not value.strip():
        return None, "missing or empty 'timestamp'"

    raw = value.strip()
    if not ISO_8601_DATETIME_RE.match(raw):
        return None, f"invalid ISO 8601 timestamp {value!r}"

    candidate = f"{raw[:-1]}+00:00" if raw.endswith("Z") else raw
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        return None, f"invalid ISO 8601 timestamp {value!r}"

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.isoformat(), None


def _require_text(triple: Mapping[str, Any], field_name: str) -> tuple[str | None, str | None]:
    value = triple.get(field_name)
    if not isinstance(value, str) or not value.strip():
        return None, f"missing or empty {field_name!r}"
    return value.strip(), None


def validate_triples(
    raw_triples: Iterable[Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate raw extracted triples, normalise names, and remove duplicates.

    Returns (valid_triples, rejected_triples_with_reasons).
    """
    valid_triples: list[dict[str, Any]] = []
    rejected_triples: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str, str, str, str]] = set()

    for raw_triple in raw_triples:
        if not isinstance(raw_triple, Mapping):
            rejected_triples.append(
                {
                    "triple": raw_triple,
                    "reason": f"expected triple object, got {type(raw_triple).__name__}",
                }
            )
            continue

        reasons: list[str] = []

        subject_raw, err = _require_text(raw_triple, "subject")
        if err:
            reasons.append(err)

        subject_type, err = _require_text(raw_triple, "subject_type")
        if err:
            reasons.append(err)
        elif subject_type not in ALLOWED_ENTITY_TYPES:
            reasons.append(f"unknown subject_type {subject_type!r}")

        relation, err = _require_text(raw_triple, "relation")
        if err:
            reasons.append(err)
        elif relation not in ALLOWED_RELATIONS:
            reasons.append(f"unknown relation {relation!r}")

        object_raw, err = _require_text(raw_triple, "object")
        if err:
            reasons.append(err)

        object_type, err = _require_text(raw_triple, "object_type")
        if err:
            reasons.append(err)
        elif object_type not in ALLOWED_ENTITY_TYPES:
            reasons.append(f"unknown object_type {object_type!r}")

        source_id, err = _require_text(raw_triple, "source_id")
        if err:
            reasons.append(err)

        timestamp_iso, ts_err = _validate_timestamp(raw_triple.get("timestamp"))
        if ts_err:
            reasons.append(ts_err)

        if reasons:
            rejected_triples.append(
                {
                    "triple": dict(raw_triple),
                    "reason": "; ".join(reasons),
                }
            )
            continue

        subject = normalise(subject_raw)  # type: ignore[arg-type]
        obj = normalise(object_raw)  # type: ignore[arg-type]
        if not subject or not obj:
            rejected_triples.append(
                {
                    "triple": dict(raw_triple),
                    "reason": "subject or object is empty after normalisation",
                }
            )
            continue

        assert subject_type is not None
        assert relation is not None
        assert object_type is not None
        assert timestamp_iso is not None
        assert source_id is not None

        dedup_key = (
            subject,
            subject_type,
            relation,
            obj,
            object_type,
            source_id,
        )
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        valid_triples.append(
            {
                "subject": subject,
                "subject_type": subject_type,
                "relation": relation,
                "object": obj,
                "object_type": object_type,
                "timestamp": timestamp_iso,
                "source_id": source_id,
            }
        )

    return valid_triples, rejected_triples


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for validating raw triples JSON."""
    parser = argparse.ArgumentParser(
        description="Validate raw ChronoGraph triples and normalise entity aliases."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Path to raw triples JSON (default: data/triples_raw.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CLEAN_PATH,
        help="Path to write validated triples JSON (default: data/triples_clean.json)",
    )
    args = parser.parse_args(argv)

    raw_payload = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(raw_payload, list):
        print(f"Expected JSON list in {args.input}", file=sys.stderr)
        return 1

    valid, rejected = validate_triples(raw_payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(valid, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Validated {len(raw_payload)} raw triples: "
        f"valid={len(valid)}, rejected={len(rejected)} -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
