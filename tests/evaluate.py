"""End-to-end evaluation script for ChronoGraph retrieval, narrative, and extraction."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.timestamps import timestamp_sort_key  # noqa: E402
from pipeline.validate.aliases import normalise  # noqa: E402

DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "data" / "test_questions.json"
DEFAULT_LABELLED_PATH = PROJECT_ROOT / "data" / "labelled_sample.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results.json"
DEFAULT_BASE_URL = "http://localhost:8000"


def _load_json(path: Path) -> Any:
    """Read and parse a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def _event_matches_token(event: Mapping[str, Any], token: str) -> bool:
    """Return True when an expected order token matches any core event field."""
    needle = token.strip().casefold()
    if not needle:
        return True

    norm_needle = normalise(token).strip().casefold()
    candidates = [
        str(event.get("source_id") or ""),
        str(event.get("timestamp") or ""),
        str(event.get("person") or ""),
        normalise(str(event.get("person") or "")),
        str(event.get("relation") or ""),
        str(event.get("technology") or ""),
        normalise(str(event.get("technology") or "")),
    ]
    return any(
        needle in field.casefold() or norm_needle in field.casefold()
        for field in candidates
        if field
    )


def check_time_order(
    events: Sequence[Mapping[str, Any]],
    expected_order: Sequence[str] | None = None,
) -> bool:
    """Check ascending timestamp order and expected sequence alignment."""
    expected = list(expected_order or [])
    if not events:
        return len(expected) == 0

    parsed_times: list[datetime] = []
    for event in events:
        raw_ts = event.get("timestamp")
        if raw_ts is None or not str(raw_ts).strip():
            return False
        parsed = timestamp_sort_key(raw_ts)
        if parsed == datetime.min.replace(tzinfo=timezone.utc):
            return False
        parsed_times.append(parsed)

    for idx in range(len(parsed_times) - 1):
        if parsed_times[idx] > parsed_times[idx + 1]:
            return False

    if not expected:
        return True

    cursor = 0
    for token in expected:
        match_index = next(
            (idx for idx in range(cursor, len(events)) if _event_matches_token(events[idx], token)),
            None,
        )
        if match_index is None:
            return False
        cursor = match_index
    return True


def check_key_facts(
    answer: str,
    expected_key_facts: Sequence[str],
) -> tuple[int, int, list[str]]:
    """Return (matched_count, total_count, missing_facts) using case-insensitive match."""
    answer_lower = (answer or "").casefold()
    facts = [str(fact) for fact in expected_key_facts]
    missing = [fact for fact in facts if fact.strip().casefold() not in answer_lower]
    matched = len(facts) - len(missing)
    return matched, len(facts), missing


def check_citations_valid(response_payload: Mapping[str, Any]) -> bool:
    """Verify no invalid citations exist and cited answers cover non-empty events."""
    events = response_payload.get("events") or []
    citations = response_payload.get("citations") or []
    invalid_citations = response_payload.get("invalid_citations") or []
    if len(invalid_citations) > 0:
        return False
    return len(events) == 0 or len(citations) > 0


def _post_chat_question(
    client: Any,
    question: str,
    session_id: str,
) -> tuple[int, dict[str, Any], float]:
    """Post a question to /chat and return (status_code, payload, elapsed_ms)."""
    start = time.perf_counter()
    response = client.post(
        "/chat",
        json={"question": question, "session_id": session_id},
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    payload = response.json() if response.status_code == 200 else {}
    return response.status_code, payload, elapsed_ms


def evaluate_chat_questions(
    questions_path: Path | str = DEFAULT_QUESTIONS_PATH,
    *,
    client: Any | None = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Run all questions in test_questions.json through POST /chat and score outputs."""
    path = Path(questions_path)
    questions = _load_json(path)
    if not isinstance(questions, list):
        raise ValueError(f"{path} must contain a JSON array of test questions.")

    results: list[dict[str, Any]] = []
    owns_client = client is None
    active_client = (
        httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        if owns_client
        else client
    )

    try:
        for index, item in enumerate(questions, start=1):
            qid = str(item.get("id") or f"q{index:02d}")
            question_text = str(item["question"])
            expected_facts = list(item.get("expected_key_facts") or [])
            expected_order = list(item.get("expected_order") or [])
            session_id = str(item.get("session_id") or f"eval-{qid}")

            status_code = 0
            payload: dict[str, Any] = {}
            elapsed_ms = 0.0
            error_msg: str | None = None

            start = time.perf_counter()
            try:
                status_code, payload, elapsed_ms = _post_chat_question(
                    active_client, question_text, session_id
                )
                if status_code != 200:
                    error_msg = f"HTTP {status_code}"
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                error_msg = str(exc)

            events = list(payload.get("events") or [])
            answer = str(payload.get("answer") or "")
            citations = list(payload.get("citations") or [])
            invalid_citations = list(payload.get("invalid_citations") or [])

            in_order = False if error_msg else check_time_order(events, expected_order)
            matched, total_facts, missing_facts = check_key_facts(answer, expected_facts)
            citations_valid = False if error_msg else check_citations_valid(payload)

            results.append(
                {
                    "id": qid,
                    "question": question_text,
                    "session_id": session_id,
                    "status_code": status_code,
                    "error": error_msg,
                    "event_count": len(events),
                    "events_in_time_order": in_order,
                    "events_in_time_order_label": "yes" if in_order else "no",
                    "key_facts_matched": matched,
                    "key_facts_total": total_facts,
                    "key_facts_present": f"{matched}/{total_facts}",
                    "all_key_facts_present": matched == total_facts,
                    "missing_key_facts": missing_facts,
                    "all_citations_valid": citations_valid,
                    "all_citations_valid_label": "yes" if citations_valid else "no",
                    "citations": citations,
                    "invalid_citations": invalid_citations,
                    "response_time_ms": round(elapsed_ms, 2),
                    "response_time_s": round(elapsed_ms / 1000.0, 4),
                }
            )
    finally:
        if owns_client:
            active_client.close()

    total_q = len(results)
    time_order_passes = sum(1 for row in results if row["events_in_time_order"])
    key_facts_passes = sum(1 for row in results if row["all_key_facts_present"])
    citations_passes = sum(1 for row in results if row["all_citations_valid"])
    total_facts_expected = sum(row["key_facts_total"] for row in results)
    total_facts_matched = sum(row["key_facts_matched"] for row in results)
    avg_time_ms = (
        round(sum(row["response_time_ms"] for row in results) / total_q, 2)
        if total_q > 0
        else 0.0
    )

    return {
        "questions_path": str(path),
        "summary": {
            "total_questions": total_q,
            "time_order_pass_count": time_order_passes,
            "key_facts_pass_count": key_facts_passes,
            "citations_valid_pass_count": citations_passes,
            "key_fact_recall": (
                round(total_facts_matched / total_facts_expected, 4)
                if total_facts_expected > 0
                else 1.0
            ),
            "avg_response_time_ms": avg_time_ms,
        },
        "questions": results,
    }


def canonical_triple_key(triple: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    """Build a normalised comparison tuple for a triple."""
    subject = normalise(str(triple.get("subject") or "").strip()).strip().casefold()
    subject_type = str(triple.get("subject_type") or "").strip().casefold()
    relation = str(triple.get("relation") or "").strip().upper()
    obj = normalise(str(triple.get("object") or "").strip()).strip().casefold()
    object_type = str(triple.get("object_type") or "").strip().casefold()
    return (subject, subject_type, relation, obj, object_type)


def _load_predictions_by_source(predictions_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load pre-extracted triples from a mapping or list JSON file indexed by source_id."""
    raw = _load_json(predictions_path)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    if isinstance(raw, Mapping):
        for source_id, triples in raw.items():
            if isinstance(triples, list):
                grouped[str(source_id)] = [dict(t) for t in triples]
        return dict(grouped)

    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            source_id = str(item.get("source_id") or item.get("id") or "")
            if source_id:
                grouped[source_id].append(dict(item))
        return dict(grouped)

    raise ValueError(f"Unsupported predictions structure in {predictions_path}.")


def evaluate_extraction(
    sample_path: Path | str = DEFAULT_LABELLED_PATH,
    *,
    extractor: Callable[[Mapping[str, Any]], Sequence[Mapping[str, Any]]] | None = None,
    llm: Any | None = None,
    predictions_path: Path | str | None = None,
) -> dict[str, Any]:
    """Compute extraction precision, recall, and hallucinated-edge rate on labelled records."""
    path = Path(sample_path)
    records = _load_json(path)
    if not isinstance(records, list):
        raise ValueError(f"{path} must contain a JSON array of labelled records.")

    predictions_by_source: dict[str, list[dict[str, Any]]] | None = None
    active_extractor = extractor
    if predictions_path is not None:
        predictions_by_source = _load_predictions_by_source(Path(predictions_path))
    elif active_extractor is None:
        from pipeline.extract.extract import extract_triples, get_llm

        active_llm = llm if llm is not None else get_llm()

        def _default_extractor(rec: Mapping[str, Any]) -> list[dict[str, Any]]:
            return extract_triples(rec, llm=active_llm)

        active_extractor = _default_extractor

    total_tp = 0
    total_fp = 0
    total_fn = 0
    noise_records = 0
    hallucinations_on_noise = 0
    per_record: list[dict[str, Any]] = []

    for record in records:
        source_id = str(record["id"])
        expected_list = list(record.get("expected_triples") or [])
        expected_set = {canonical_triple_key(triple) for triple in expected_list}

        if predictions_by_source is not None:
            predicted_list = list(predictions_by_source.get(source_id, []))
        else:
            assert active_extractor is not None
            predicted_list = [dict(t) for t in active_extractor(record)]

        predicted_set = {canonical_triple_key(triple) for triple in predicted_list}

        tp = len(predicted_set & expected_set)
        fp = len(predicted_set - expected_set)
        fn = len(expected_set - predicted_set)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        if not expected_set:
            noise_records += 1
            hallucinations_on_noise += fp

        per_record.append(
            {
                "id": source_id,
                "source": record.get("source"),
                "expected_count": len(expected_set),
                "predicted_count": len(predicted_set),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    predicted_total = total_tp + total_fp
    expected_total = total_tp + total_fn

    if predicted_total == 0:
        precision = 1.0 if total_fn == 0 else 0.0
        hallucinated_edge_rate = 0.0
    else:
        precision = total_tp / predicted_total
        hallucinated_edge_rate = total_fp / predicted_total

    recall = 1.0 if expected_total == 0 else total_tp / expected_total
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "labelled_sample_path": str(path),
        "record_count": len(records),
        "noise_record_count": noise_records,
        "hallucinations_on_noise": hallucinations_on_noise,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "hallucinated_edge_rate": round(hallucinated_edge_rate, 4),
        "records": per_record,
    }


def _truncate(text: str, max_len: int = 44) -> str:
    """Truncate long labels safely for terminal tables."""
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3] + "..."


def format_summary_table(report: Mapping[str, Any]) -> str:
    """Render an ASCII summary report for chat and extraction evaluations."""
    lines: list[str] = []

    chat = report.get("chat")
    if isinstance(chat, Mapping):
        questions = list(chat.get("questions") or [])
        summary = dict(chat.get("summary") or {})
        lines.append("=== ChronoGraph /chat Evaluation ===")
        header = (
            f"{'ID':<5} | {'Order':<5} | {'Facts':<7} | "
            f"{'Citations':<9} | {'Time(ms)':>9} | {'Question'}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for row in questions:
            lines.append(
                f"{str(row['id']):<5} | "
                f"{str(row['events_in_time_order_label']):<5} | "
                f"{str(row['key_facts_present']):<7} | "
                f"{str(row['all_citations_valid_label']):<9} | "
                f"{float(row['response_time_ms']):>9.2f} | "
                f"{_truncate(str(row['question']))}"
            )
        lines.append("-" * len(header))
        lines.append(
            f"Summary: questions={summary.get('total_questions', 0)}, "
            f"time_order={summary.get('time_order_pass_count', 0)}/{summary.get('total_questions', 0)}, "
            f"key_facts_full={summary.get('key_facts_pass_count', 0)}/{summary.get('total_questions', 0)}, "
            f"key_fact_recall={summary.get('key_fact_recall', 0.0):.2%}, "
            f"citations_valid={summary.get('citations_valid_pass_count', 0)}/{summary.get('total_questions', 0)}, "
            f"avg_time_ms={summary.get('avg_response_time_ms', 0.0):.2f}"
        )

    extraction = report.get("extraction")
    if isinstance(extraction, Mapping):
        if lines:
            lines.append("")
        lines.append("=== ChronoGraph Extraction Evaluation ===")
        lines.append(
            f"{'Records':<8} | {'TP':>4} | {'FP':>4} | {'FN':>4} | "
            f"{'Precision':>9} | {'Recall':>8} | {'Halluc. Rate':>12}"
        )
        lines.append("-" * 68)
        lines.append(
            f"{int(extraction['record_count']):<8} | "
            f"{int(extraction['tp']):>4} | "
            f"{int(extraction['fp']):>4} | "
            f"{int(extraction['fn']):>4} | "
            f"{float(extraction['precision']):>8.2%} | "
            f"{float(extraction['recall']):>7.2%} | "
            f"{float(extraction['hallucinated_edge_rate']):>11.2%}"
        )

    return "\n".join(lines)


def run_evaluation(
    *,
    questions_path: Path | str = DEFAULT_QUESTIONS_PATH,
    labelled_path: Path | str = DEFAULT_LABELLED_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    client: Any | None = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 60.0,
    extractor: Callable[[Mapping[str, Any]], Sequence[Mapping[str, Any]]] | None = None,
    llm: Any | None = None,
    predictions_path: Path | str | None = None,
    skip_chat: bool = False,
    skip_extraction: bool = False,
    print_summary: bool = True,
) -> dict[str, Any]:
    """Run requested evaluations, print the summary table, and write results.json."""
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    if not skip_chat:
        report["chat"] = evaluate_chat_questions(
            questions_path,
            client=client,
            base_url=base_url,
            timeout=timeout,
        )

    if not skip_extraction:
        report["extraction"] = evaluate_extraction(
            labelled_path,
            extractor=extractor,
            llm=llm,
            predictions_path=predictions_path,
        )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if print_summary:
        print(format_summary_table(report))

    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ChronoGraph /chat answers and triple extraction quality."
    )
    parser.add_argument(
        "--questions",
        default=str(DEFAULT_QUESTIONS_PATH),
        help="Path to test_questions.json (default: data/test_questions.json).",
    )
    parser.add_argument(
        "--labelled",
        default=str(DEFAULT_LABELLED_PATH),
        help="Path to labelled_sample.json (default: data/labelled_sample.json).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output JSON path (default: results.json).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="ChronoGraph FastAPI server base URL (default: http://localhost:8000).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP request timeout in seconds for /chat calls (default: 60).",
    )
    parser.add_argument(
        "--predictions",
        default=None,
        help="Optional pre-extracted triples JSON path (skips live Ollama extraction).",
    )
    parser.add_argument(
        "--skip-chat",
        action="store_true",
        help="Skip running questions against /chat.",
    )
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Skip evaluating extraction against labelled_sample.json.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ChronoGraph evaluation."""
    args = _parse_args(argv)
    run_evaluation(
        questions_path=Path(args.questions),
        labelled_path=Path(args.labelled),
        output_path=Path(args.output),
        base_url=args.base_url,
        timeout=args.timeout,
        predictions_path=Path(args.predictions) if args.predictions else None,
        skip_chat=args.skip_chat,
        skip_extraction=args.skip_extraction,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
