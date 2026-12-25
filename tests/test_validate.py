"""Tests for pipeline/validate/aliases.py and pipeline/validate/validate.py."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from pipeline.validate.aliases import ALIASES, normalise
from pipeline.validate.validate import main as validate_main, validate_triples


def test_aliases_map_expected_variants() -> None:
    assert ALIASES["Google Cloud"] == "GCP"
    assert ALIASES["gcloud"] == "GCP"
    assert ALIASES["Amazon Web Services"] == "AWS"


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("Google Cloud", "GCP"),
        ("  google   cloud  ", "GCP"),
        ("GCLOUD", "GCP"),
        ("Amazon Web Services", "AWS"),
        ("amazon web services", "AWS"),
        ("Priya", "Priya Nair"),
        ("  Kubernetes  ", "Kubernetes"),
        ("   ", ""),
    ],
)
def test_normalise_handles_aliases_whitespace_and_unknown_names(
    raw_name: str,
    expected: str,
) -> None:
    assert normalise(raw_name) == expected


def test_normalise_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        normalise(123)  # type: ignore[arg-type]


def test_validate_triples_accepts_good_triples_normalises_and_deduplicates() -> None:
    raw_triples = [
        {
            "subject": "Priya",
            "subject_type": "Person",
            "relation": "ARGUED_AGAINST",
            "object": "Google Cloud",
            "object_type": "Technology",
            "timestamp": "2023-03-14T10:42:00Z",
            "source_id": "slack-2023-03-14-0042",
        },
        # Duplicate after alias normalisation (gcloud -> GCP, Priya -> Priya Nair, same source_id)
        {
            "subject": "Priya Nair",
            "subject_type": "Person",
            "relation": "ARGUED_AGAINST",
            "object": "gcloud",
            "object_type": "Technology",
            "timestamp": "2023-03-14T10:42:00Z",
            "source_id": "slack-2023-03-14-0042",
        },
        # Distinct source_id with same relation & normalised object must be preserved
        {
            "subject": "Priya Nair",
            "subject_type": "Person",
            "relation": "ARGUED_AGAINST",
            "object": "GCP",
            "object_type": "Technology",
            "timestamp": "2023-02-21T16:10:00Z",
            "source_id": "slack-2023-02-21-0036",
        },
        {
            "subject": "Arjun Mehta",
            "subject_type": "Person",
            "relation": "ADVOCATED_FOR",
            "object": "Amazon Web Services",
            "object_type": "Technology",
            "timestamp": datetime(2023, 1, 9, 9, 50, tzinfo=timezone.utc),
            "source_id": "slack-2023-01-09-0030",
        },
        {
            "subject": "Elena Rostova",
            "subject_type": "Person",
            "relation": "COMMITTED_CODE",
            "object": "Google Cloud SQL",
            "object_type": "Technology",
            "timestamp": "2023-10-14T07:15:00Z",
            "source_id": "git-2023-10-14-0036",
        },
        {
            "subject": "Arjun Mehta",
            "subject_type": "Person",
            "relation": "PROPOSED",
            "object": "ADR-2023-06",
            "object_type": "Decision",
            "timestamp": "2023-06-05T10:00:00Z",
            "source_id": "slack-2023-06-05-0057",
        },
        {
            "subject": "Sofia Alvarez",
            "subject_type": "Person",
            "relation": "APPROVED",
            "object": "ADR-2023-06",
            "object_type": "Decision",
            "timestamp": "2023-06-08T14:30:00Z",
            "source_id": "slack-2023-06-08-0058",
        },
        {
            "subject": "Platform",
            "subject_type": "Team",
            "relation": "MENTIONED",
            "object": "Google BigQuery",
            "object_type": "Technology",
            "timestamp": "2023-09-08T16:40:00Z",
            "source_id": "jira-2023-09-08-0031",
        },
    ]
    snapshot = json.loads(json.dumps(raw_triples[:2]))

    valid, rejected = validate_triples(raw_triples)

    assert rejected == []
    assert len(valid) == 7
    assert valid[0]["subject"] == "Priya Nair"
    assert valid[0]["object"] == "GCP"
    assert valid[2]["object"] == "AWS"
    assert valid[3]["object"] == "Cloud SQL"
    assert valid[6]["object"] == "BigQuery"
    # Input objects must not be mutated in place
    assert raw_triples[:2] == snapshot


def test_validate_triples_rejects_bad_examples_with_reasons() -> None:
    bad_triples = [
        # 0: unknown relation
        {
            "subject": "Priya Nair",
            "subject_type": "Person",
            "relation": "DISLIKES",
            "object": "GCP",
            "object_type": "Technology",
            "timestamp": "2023-03-14T10:42:00Z",
            "source_id": "slack-1",
        },
        # 1: unknown subject_type and object_type
        {
            "subject": "Infra Corp",
            "subject_type": "Company",
            "relation": "ADVOCATED_FOR",
            "object": "Postgres",
            "object_type": "Database",
            "timestamp": "2023-03-14T10:42:00Z",
            "source_id": "slack-2",
        },
        # 2: invalid timestamp (date-only / non-ISO datetime)
        {
            "subject": "Arjun Mehta",
            "subject_type": "Person",
            "relation": "ADVOCATED_FOR",
            "object": "GCP",
            "object_type": "Technology",
            "timestamp": "2023-03-14",
            "source_id": "slack-3",
        },
        # 3: missing timestamp
        {
            "subject": "Arjun Mehta",
            "subject_type": "Person",
            "relation": "ADVOCATED_FOR",
            "object": "GCP",
            "object_type": "Technology",
            "source_id": "slack-4",
        },
        # 4: missing/empty source_id
        {
            "subject": "Marcus Chen",
            "subject_type": "Person",
            "relation": "ADVOCATED_FOR",
            "object": "BigQuery",
            "object_type": "Technology",
            "timestamp": "2023-03-14T10:42:00Z",
            "source_id": "   ",
        },
        # 5: impossible calendar timestamp
        {
            "subject": "Marcus Chen",
            "subject_type": "Person",
            "relation": "MENTIONED",
            "object": "AWS",
            "object_type": "Technology",
            "timestamp": "2023-02-30T10:00:00Z",
            "source_id": "slack-5",
        },
        # 6: non-dict entry
        "not-a-triple-dict",
        # 7: missing subject
        {
            "subject": "",
            "subject_type": "Person",
            "relation": "MENTIONED",
            "object": "AWS",
            "object_type": "Technology",
            "timestamp": "2023-03-14T10:42:00Z",
            "source_id": "slack-6",
        },
    ]

    valid, rejected = validate_triples(bad_triples)

    assert valid == []
    assert len(rejected) == len(bad_triples)
    assert "unknown relation" in rejected[0]["reason"]
    assert "unknown subject_type" in rejected[1]["reason"]
    assert "unknown object_type" in rejected[1]["reason"]
    assert "timestamp" in rejected[2]["reason"]
    assert "timestamp" in rejected[3]["reason"]
    assert "source_id" in rejected[4]["reason"]
    assert "timestamp" in rejected[5]["reason"]
    assert "expected triple object" in rejected[6]["reason"]
    assert "subject" in rejected[7]["reason"]


def test_validate_cli_reads_raw_and_writes_clean_json(tmp_path: Path) -> None:
    raw_file = tmp_path / "triples_raw.json"
    clean_file = tmp_path / "triples_clean.json"
    raw_file.write_text(
        json.dumps(
            [
                {
                    "subject": "Priya",
                    "subject_type": "Person",
                    "relation": "ARGUED_AGAINST",
                    "object": "gcloud",
                    "object_type": "Technology",
                    "timestamp": "2023-03-14T10:42:00Z",
                    "source_id": "slack-2023-03-14-0042",
                },
                {
                    "subject": "Bad",
                    "subject_type": "Person",
                    "relation": "INVALID_REL",
                    "object": "AWS",
                    "object_type": "Technology",
                    "timestamp": "2023-03-14T10:42:00Z",
                    "source_id": "slack-bad",
                },
            ]
        ),
        encoding="utf-8",
    )

    exit_code = validate_main(["--input", str(raw_file), "--output", str(clean_file)])

    assert exit_code == 0
    cleaned = json.loads(clean_file.read_text(encoding="utf-8"))
    assert len(cleaned) == 1
    assert cleaned[0]["subject"] == "Priya Nair"
    assert cleaned[0]["object"] == "GCP"
