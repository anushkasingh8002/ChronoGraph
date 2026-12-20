"""Tests for mock dataset contents and pipeline/validate/validate_mock.py."""

from __future__ import annotations

import json
from pathlib import Path
import re

from pipeline.validate.validate_mock import (
    DEFAULT_DATA_DIR,
    main as validate_main,
    validate_mock_dir,
)

EXPECTED_AUTHORS = {
    "Priya Nair",
    "Arjun Mehta",
    "Elena Rostova",
    "Marcus Chen",
    "Sofia Alvarez",
}

CLOUD_MIGRATION_TERMS_RE = re.compile(
    r"\b("
    r"aws|amazon web services|gcp|google cloud|gcloud|"
    r"eks|gke|rds|cloud sql|redshift|bigquery|emr|dataflow|"
    r"s3|gcs|cloud storage|cloud cdn|cloudfront|route53|cloud dns|"
    r"cognito|identity platform|pub/sub|sqs|nat gateway|"
    r"terraform|migration|migrate|cutover|canary|egress|adr-2023-06|"
    r"infra-\d+|data-\d+"
    r")\b",
    re.IGNORECASE,
)


def _load_all_mock_records() -> list[dict]:
    records: list[dict] = []
    for name in ("slack.json", "git.json", "jira.json"):
        records.extend(
            json.loads((DEFAULT_DATA_DIR / name).read_text(encoding="utf-8"))
        )
    return records


def test_real_mock_dataset_passes_validator() -> None:
    report = validate_mock_dir(DEFAULT_DATA_DIR)

    assert report.is_valid, f"Unexpected errors: {report.errors}"
    assert report.total_records == 200
    assert report.counts_by_source == {"slack": 110, "git": 45, "jira": 45}
    assert report.authors == EXPECTED_AUTHORS
    assert report.min_timestamp is not None
    assert report.max_timestamp is not None
    assert report.min_timestamp.year == 2022
    assert report.max_timestamp.year == 2023


def test_mock_dataset_story_elements_and_noise_ratio() -> None:
    records = _load_all_mock_records()
    combined_text = "\n".join(r["text"] for r in records)

    assert "egress" in combined_text.lower()
    assert "adr-2023-06" in combined_text.lower()
    assert "changing my stance" in combined_text.lower()
    assert "officially approved" in combined_text.lower()
    assert "pglogical" in combined_text.lower()

    noise_records = [
        r for r in records if not CLOUD_MIGRATION_TERMS_RE.search(r["text"])
    ]
    noise_ratio = len(noise_records) / len(records)
    assert 0.15 <= noise_ratio <= 0.25, f"Unexpected noise ratio: {noise_ratio:.2%}"


def test_mock_dataset_strictly_chronological_per_file() -> None:
    for name in ("slack.json", "git.json", "jira.json"):
        items = json.loads((DEFAULT_DATA_DIR / name).read_text(encoding="utf-8"))
        timestamps = [item["timestamp"] for item in items]
        assert timestamps == sorted(timestamps)
        assert len(set(timestamps)) == len(timestamps), f"Duplicate timestamps in {name}"


def test_validator_rejects_invalid_records(tmp_path: Path) -> None:
    valid_record = {
        "id": "slack-2022-01-10-0001",
        "source": "slack",
        "author": "Priya Nair",
        "timestamp": "2022-01-10T09:15:00Z",
        "url": "https://example.slack.com/archives/C01/p1",
        "text": "Early AWS cost review.",
    }
    bad_git = [
        {
            "id": "slack-2022-01-10-0001",  # duplicate ID across files
            "source": "slack",  # mismatched source for git.json
            "author": "Arjun Mehta",
            "timestamp": "2022-01-11",  # missing time & timezone
            "url": "not-a-url",
            "text": "",
        },
        {
            "id": "git-2022-01-09-0002",
            "source": "git",
            "author": "Arjun Mehta",
            "timestamp": "2022-01-09T08:00:00Z",
            "url": "https://github.com/chronograph-org/platform/commit/abc1234",
            "text": "Valid second item.",
        },
    ]
    bad_jira = [
        {
            "id": "jira-2022-01-12-0001",
            "source": "jira",
            "author": "Sofia Alvarez",
            "timestamp": "2022-01-12T10:00:00Z",
            "url": "https://example.atlassian.net/browse/INFRA-1",
            "text": "Ticket 1",
        },
        {
            "id": "jira-2022-01-11-0002",
            "source": "jira",
            "author": "Sofia Alvarez",
            "timestamp": "2022-01-11T10:00:00Z",  # out of chronological order
            "url": "https://example.atlassian.net/browse/INFRA-2",
            "text": "Ticket 2",
        },
    ]

    (tmp_path / "slack.json").write_text(json.dumps([valid_record]), encoding="utf-8")
    (tmp_path / "git.json").write_text(json.dumps(bad_git), encoding="utf-8")
    (tmp_path / "jira.json").write_text(json.dumps(bad_jira), encoding="utf-8")

    report = validate_mock_dir(tmp_path)
    assert not report.is_valid
    joined = "\n".join(report.errors)
    assert "duplicate id" in joined
    assert "does not match expected 'git'" in joined
    assert "ISO 8601" in joined
    assert "invalid URL" in joined
    assert "non-empty string" in joined
    assert "earlier than previous" in joined
    assert validate_main(["--data-dir", str(tmp_path)]) == 1


def test_validator_cli_passes_on_default_data_dir() -> None:
    assert validate_main(["--data-dir", str(DEFAULT_DATA_DIR)]) == 0
