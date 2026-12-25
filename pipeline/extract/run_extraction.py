"""Run triple extraction over all mock records and save data/triples_raw.json."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

from pipeline.extract.extract import DEFAULT_MODEL, extract_triples, get_llm

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOCK_DIR = PROJECT_ROOT / "data" / "mock"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "triples_raw.json"


@dataclass(frozen=True)
class ExtractionSummary:
    """Summary returned after running batch extraction."""

    records_processed: int
    triples_extracted: int
    output_path: Path


def load_mock_records(mock_dir: Path | str = DEFAULT_MOCK_DIR) -> list[dict[str, Any]]:
    """Load and chronologically sort all JSON records from mock_dir."""
    directory = Path(mock_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Mock data directory does not exist: {directory}")

    json_files = sorted(directory.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in mock directory: {directory}")

    records: list[dict[str, Any]] = []
    for json_file in json_files:
        payload = json.loads(json_file.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"{json_file} must contain a top-level JSON list.")
        records.extend(payload)

    records.sort(key=lambda item: str(item.get("timestamp", "")))
    return records


def run_extraction(
    mock_dir: Path | str = DEFAULT_MOCK_DIR,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    *,
    llm: Any | None = None,
    model: str = DEFAULT_MODEL,
    base_url: str | None = None,
    limit: int | None = None,
) -> ExtractionSummary:
    """Extract raw triples from mock records and write them to output_path."""
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")

    records = load_mock_records(mock_dir)
    if limit is not None:
        records = records[:limit]

    active_llm = (
        get_llm(model=model, base_url=base_url)
        if llm is None
        else llm
    )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    raw_triples: list[dict[str, Any]] = []
    total = len(records)
    for index, record in enumerate(records, start=1):
        triples = extract_triples(record, llm=active_llm)
        raw_triples.extend(triples)
        if index % 25 == 0 or index == total:
            destination.write_text(
                json.dumps(raw_triples, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            logger.info(
                "Processed %d/%d records (%d triples so far)",
                index,
                total,
                len(raw_triples),
            )

    if total == 0:
        destination.write_text("[]\n", encoding="utf-8")

    return ExtractionSummary(
        records_processed=total,
        triples_extracted=len(raw_triples),
        output_path=destination,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for batch triple extraction."""
    parser = argparse.ArgumentParser(
        description="Extract raw knowledge-graph triples from ChronoGraph mock data."
    )
    parser.add_argument(
        "--mock-dir",
        type=Path,
        default=DEFAULT_MOCK_DIR,
        help="Directory containing mock JSON files (default: data/mock)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output path for raw triples JSON (default: data/triples_raw.json)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Ollama model name (default: llama3)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Ollama server base URL (defaults to OLLAMA_BASE_URL from config)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of records to process",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    summary = run_extraction(
        mock_dir=args.mock_dir,
        output_path=args.output,
        model=args.model,
        base_url=args.base_url,
        limit=args.limit,
    )
    print(
        f"Extracted {summary.triples_extracted} triples from "
        f"{summary.records_processed} records -> {summary.output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
