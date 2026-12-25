"""Airflow DAG orchestrating ChronoGraph ingest -> extract -> load."""

from __future__ import annotations

from datetime import datetime
import json
import logging
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from airflow import DAG
from airflow.operators.python import PythonOperator

from pipeline.extract.run_extraction import (
    DEFAULT_MOCK_DIR,
    DEFAULT_OUTPUT_PATH as DEFAULT_RAW_TRIPLES_PATH,
    load_mock_records,
    run_extraction,
)
from pipeline.load.loader import load_triples, sync_documents
from pipeline.load.schema import ensure_schema
from pipeline.validate.validate import (
    DEFAULT_CLEAN_PATH as DEFAULT_CLEAN_TRIPLES_PATH,
    validate_triples,
)
from pipeline.validate.validate_mock import validate_mock_dir

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)

DEFAULT_STAGED_DIR = PROJECT_ROOT / "data" / "staged"
DEFAULT_STAGED_RECORDS_PATH = DEFAULT_STAGED_DIR / "records.json"


def ingest(
    mock_dir: Path | str = DEFAULT_MOCK_DIR,
    staged_records_path: Path | str = DEFAULT_STAGED_RECORDS_PATH,
) -> int:
    """Validate mock JSON datasets and stage chronologically sorted records."""
    report = validate_mock_dir(mock_dir)
    if not report.is_valid:
        raise ValueError(
            f"Mock dataset validation failed with {len(report.errors)} error(s): "
            + "; ".join(report.errors[:5])
        )

    records = load_mock_records(mock_dir)
    destination = Path(staged_records_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("Staged %d validated records to %s", len(records), destination)
    return len(records)


def extract(
    staged_dir: Path | str = DEFAULT_STAGED_DIR,
    raw_output_path: Path | str = DEFAULT_RAW_TRIPLES_PATH,
    *,
    llm: Any | None = None,
) -> int:
    """Extract raw knowledge-graph triples from staged records using Ollama."""
    source_dir = Path(staged_dir)
    if source_dir == DEFAULT_STAGED_DIR and not DEFAULT_STAGED_RECORDS_PATH.is_file():
        source_dir = DEFAULT_MOCK_DIR

    summary = run_extraction(
        mock_dir=source_dir,
        output_path=raw_output_path,
        llm=llm,
    )
    logger.info(
        "Extracted %d raw triples from %d records -> %s",
        summary.triples_extracted,
        summary.records_processed,
        summary.output_path,
    )
    return summary.triples_extracted


def load(
    raw_triples_path: Path | str = DEFAULT_RAW_TRIPLES_PATH,
    clean_triples_path: Path | str = DEFAULT_CLEAN_TRIPLES_PATH,
    *,
    staged_records_path: Path | str = DEFAULT_STAGED_RECORDS_PATH,
    mock_dir: Path | str = DEFAULT_MOCK_DIR,
    driver: Driver | None = None,
    database: str | None = None,
) -> int:
    """Validate raw triples, ensure Neo4j schema, and load triples idempotently."""
    raw_payload = json.loads(Path(raw_triples_path).read_text(encoding="utf-8"))
    if not isinstance(raw_payload, list):
        raise ValueError(f"Expected JSON list in {raw_triples_path}")

    valid_triples, rejected_triples = validate_triples(raw_payload)
    for item in rejected_triples:
        logger.warning("Rejected triple (%s): %s", item["reason"], item["triple"])

    clean_path = Path(clean_triples_path)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_path.write_text(
        json.dumps(valid_triples, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if valid_triples or driver is not None:
        ensure_schema(driver=driver, database=database)

    result = load_triples(valid_triples, driver=driver, database=database)
    staged_path = Path(staged_records_path)
    docs_source: Path | str = staged_path if staged_path.is_file() else mock_dir
    synced_docs = sync_documents(docs_source, driver=driver, database=database)
    logger.info(
        "Loaded %d triples (%d rejected) and synced %d Document nodes into Neo4j",
        result.triples_loaded,
        len(rejected_triples),
        synced_docs,
    )
    return result.triples_loaded


with DAG(
    dag_id="chronograph_pipeline",
    description="Daily ingest, extraction, validation, and Neo4j loading pipeline for ChronoGraph",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["chronograph", "graphrag"],
) as dag:
    ingest_task = PythonOperator(
        task_id="ingest",
        python_callable=ingest,
    )
    extract_task = PythonOperator(
        task_id="extract",
        python_callable=extract,
    )
    load_task = PythonOperator(
        task_id="load",
        python_callable=load,
    )

    ingest_task >> extract_task >> load_task
