"""Validate mock JSON datasets against the ChronoGraph common record schema."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import urlparse

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "mock"

EXPECTED_FILES: dict[str, str] = {
    "slack.json": "slack",
    "git.json": "git",
    "jira.json": "jira",
}

REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "source",
    "author",
    "timestamp",
    "url",
    "text",
)

ISO_8601_TZ_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)


@dataclass(frozen=True)
class ValidationReport:
    """Summary and errors produced by validating a mock data directory."""

    counts_by_source: dict[str, int]
    authors: set[str]
    min_timestamp: datetime | None
    max_timestamp: datetime | None
    errors: list[str] = field(default_factory=list)

    @property
    def total_records(self) -> int:
        return sum(self.counts_by_source.values())

    @property
    def is_valid(self) -> bool:
        return not self.errors


def parse_iso_timestamp(value: str) -> datetime:
    """Parse an ISO 8601 timestamp string that includes a timezone offset or Z."""
    if not ISO_8601_TZ_RE.match(value):
        raise ValueError(
            f"Timestamp {value!r} must match ISO 8601 with timezone (e.g. 2023-03-14T10:42:00Z)"
        )
    normalised = f"{value[:-1]}+00:00" if value.endswith("Z") else value
    return datetime.fromisoformat(normalised)


def is_valid_url(value: str) -> bool:
    """Return True if value is an http or https URL with a host."""
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _validate_record(
    record: Any,
    *,
    filename: str,
    index: int,
    expected_source: str,
    seen_ids: set[str],
) -> tuple[datetime | None, list[str]]:
    """Validate a single mock record and return its parsed timestamp and errors."""
    prefix = f"{filename}[{index}]"
    errors: list[str] = []

    if not isinstance(record, dict):
        return None, [f"{prefix}: expected JSON object, got {type(record).__name__}"]

    missing = [field for field in REQUIRED_FIELDS if field not in record]
    extra = [field for field in record if field not in REQUIRED_FIELDS]
    if missing:
        errors.append(f"{prefix}: missing required fields {missing}")
    if extra:
        errors.append(f"{prefix}: unexpected fields {extra}")

    for field_name in REQUIRED_FIELDS:
        if field_name in record:
            value = record[field_name]
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{prefix}: field {field_name!r} must be a non-empty string")

    record_id = record.get("id")
    if isinstance(record_id, str) and record_id.strip():
        if any(ch.isspace() for ch in record_id):
            errors.append(f"{prefix}: id {record_id!r} must not contain whitespace")
        if record_id in seen_ids:
            errors.append(f"{prefix}: duplicate id {record_id!r}")
        else:
            seen_ids.add(record_id)

    source = record.get("source")
    if isinstance(source, str) and source != expected_source:
        errors.append(
            f"{prefix}: source {source!r} does not match expected {expected_source!r}"
        )

    url = record.get("url")
    if isinstance(url, str) and url.strip() and not is_valid_url(url):
        errors.append(f"{prefix}: invalid URL {url!r}")

    parsed_ts: datetime | None = None
    timestamp = record.get("timestamp")
    if isinstance(timestamp, str) and timestamp.strip():
        try:
            parsed_ts = parse_iso_timestamp(timestamp)
        except ValueError as exc:
            errors.append(f"{prefix}: {exc}")

    return parsed_ts, errors


def validate_mock_dir(data_dir: Path | str = DEFAULT_DATA_DIR) -> ValidationReport:
    """Validate slack.json, git.json, and jira.json inside data_dir."""
    directory = Path(data_dir)
    counts_by_source: dict[str, int] = {}
    authors: set[str] = set()
    errors: list[str] = []
    seen_ids: set[str] = set()
    min_ts: datetime | None = None
    max_ts: datetime | None = None

    for filename, expected_source in EXPECTED_FILES.items():
        file_path = directory / filename
        if not file_path.is_file():
            errors.append(f"Missing required mock file: {file_path}")
            counts_by_source[expected_source] = 0
            continue

        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{filename}: failed to parse JSON ({exc})")
            counts_by_source[expected_source] = 0
            continue

        if not isinstance(payload, list):
            errors.append(f"{filename}: top-level JSON value must be a list")
            counts_by_source[expected_source] = 0
            continue

        if not payload:
            errors.append(f"{filename}: record list must not be empty")
            counts_by_source[expected_source] = 0
            continue

        counts_by_source[expected_source] = len(payload)
        prev_ts: datetime | None = None

        for idx, item in enumerate(payload):
            parsed_ts, item_errors = _validate_record(
                item,
                filename=filename,
                index=idx,
                expected_source=expected_source,
                seen_ids=seen_ids,
            )
            errors.extend(item_errors)

            if isinstance(item, dict):
                author = item.get("author")
                if isinstance(author, str) and author.strip():
                    authors.add(author.strip())

            if parsed_ts is not None:
                if prev_ts is not None and parsed_ts < prev_ts:
                    errors.append(
                        f"{filename}[{idx}]: timestamp {parsed_ts.isoformat()} "
                        f"is earlier than previous {prev_ts.isoformat()}"
                    )
                prev_ts = parsed_ts
                if min_ts is None or parsed_ts < min_ts:
                    min_ts = parsed_ts
                if max_ts is None or parsed_ts > max_ts:
                    max_ts = parsed_ts

    return ValidationReport(
        counts_by_source=counts_by_source,
        authors=authors,
        min_timestamp=min_ts,
        max_timestamp=max_ts,
        errors=errors,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for validating ChronoGraph mock JSON files."""
    parser = argparse.ArgumentParser(
        description="Validate ChronoGraph mock JSON files against the common record format."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to directory containing slack.json, git.json, and jira.json",
    )
    args = parser.parse_args(argv)

    report = validate_mock_dir(args.data_dir)
    print(
        f"Checked {args.data_dir}: "
        f"total={report.total_records} "
        f"counts={report.counts_by_source} "
        f"authors={len(report.authors)}"
    )
    if report.min_timestamp and report.max_timestamp:
        print(
            f"Date range: {report.min_timestamp.isoformat()} "
            f"to {report.max_timestamp.isoformat()}"
        )

    if not report.is_valid:
        print(f"Validation FAILED with {len(report.errors)} error(s):", file=sys.stderr)
        for err in report.errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("Validation PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
