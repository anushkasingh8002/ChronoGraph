"""End-to-end ChronoGraph ingestion pipeline: extract -> validate -> load."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pipeline.extract.extract import DEFAULT_MODEL
from pipeline.extract.run_extraction import (
    DEFAULT_MOCK_DIR,
    DEFAULT_OUTPUT_PATH as DEFAULT_RAW_OUTPUT_PATH,
    run_extraction,
)
from pipeline.load.loader import load_triples, sync_documents
from pipeline.load.schema import ensure_schema
from pipeline.validate.validate import (
    DEFAULT_CLEAN_PATH as DEFAULT_CLEAN_OUTPUT_PATH,
    validate_triples,
)

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineSummary:
    """Counts produced across extract -> validate -> load."""

    records_processed: int
    triples_extracted: int
    triples_valid: int
    triples_rejected: int
    triples_loaded: int


def run_pipeline(
    mock_dir: Path | str = DEFAULT_MOCK_DIR,
    *,
    raw_output_path: Path | str = DEFAULT_RAW_OUTPUT_PATH,
    clean_output_path: Path | str | None = DEFAULT_CLEAN_OUTPUT_PATH,
    llm: Any | None = None,
    driver: Driver | None = None,
    model: str = DEFAULT_MODEL,
    base_url: str | None = None,
    database: str | None = None,
    limit: int | None = None,
    ensure_neo4j_schema: bool = True,
) -> PipelineSummary:
    """Run extract -> validate -> load and print summary counts."""
    extraction = run_extraction(
        mock_dir=mock_dir,
        output_path=raw_output_path,
        llm=llm,
        model=model,
        base_url=base_url,
        limit=limit,
    )
    raw_triples = json.loads(
        Path(extraction.output_path).read_text(encoding="utf-8")
    )

    valid_triples, rejected_triples = validate_triples(raw_triples)
    for item in rejected_triples:
        logger.warning("Rejected triple (%s): %s", item["reason"], item["triple"])

    if clean_output_path is not None:
        clean_path = Path(clean_output_path)
        clean_path.parent.mkdir(parents=True, exist_ok=True)
        clean_path.write_text(
            json.dumps(valid_triples, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    if ensure_neo4j_schema and (valid_triples or driver is not None):
        ensure_schema(driver=driver, database=database)

    load_result = load_triples(valid_triples, driver=driver, database=database)
    sync_documents(mock_dir, driver=driver, database=database)

    summary = PipelineSummary(
        records_processed=extraction.records_processed,
        triples_extracted=extraction.triples_extracted,
        triples_valid=len(valid_triples),
        triples_rejected=len(rejected_triples),
        triples_loaded=load_result.triples_loaded,
    )
    print(
        f"records={summary.records_processed} "
        f"extracted={summary.triples_extracted} "
        f"rejected={summary.triples_rejected} "
        f"loaded={summary.triples_loaded}"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running extract -> validate -> load."""
    parser = argparse.ArgumentParser(
        description="Run ChronoGraph extract -> validate -> load pipeline."
    )
    parser.add_argument("--mock-dir", type=Path, default=DEFAULT_MOCK_DIR)
    parser.add_argument("--raw-output", type=Path, default=DEFAULT_RAW_OUTPUT_PATH)
    parser.add_argument("--clean-output", type=Path, default=DEFAULT_CLEAN_OUTPUT_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--database", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--skip-schema",
        action="store_true",
        help="Skip Neo4j constraint and index creation before loading",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_pipeline(
        mock_dir=args.mock_dir,
        raw_output_path=args.raw_output,
        clean_output_path=args.clean_output,
        model=args.model,
        base_url=args.base_url,
        database=args.database,
        limit=args.limit,
        ensure_neo4j_schema=not args.skip_schema,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
