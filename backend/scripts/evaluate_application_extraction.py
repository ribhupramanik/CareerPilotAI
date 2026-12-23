import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from app.gmail.application_extraction import (
    APPLICATION_EXTRACTION_PROMPT_VERSION,
    APPLICATION_EXTRACTION_SYSTEM_PROMPT,
    ApplicationExtractionError,
    ApplicationExtractor,
)
from app.gmail.content import GmailEmailContent
from app.gmail.ollama_model import (
    OLLAMA_APPLICATION_EXTRACTION_MODEL,
    OllamaApplicationExtractionModel,
)

FIELDS = (
    "company_name",
    "job_title",
    "application_reference",
)

DEFAULT_DATASET = Path("evaluation/application_extraction_cases.json")

RESULTS_DIRECTORY = Path("evaluation/results")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def evaluate(dataset):
    cases = json.loads(dataset.read_text(encoding="utf-8"))

    if not cases:
        raise ValueError("Evaluation dataset is empty")

    extractor = ApplicationExtractor(model=OllamaApplicationExtractionModel())

    results = []

    metrics = {
        field: {
            "correct": 0,
            "true_positive": 0,
            "predicted_present": 0,
            "expected_present": 0,
        }
        for field in FIELDS
    }

    print("CareerPilotAI application extraction evaluation")
    print("Model:", OLLAMA_APPLICATION_EXTRACTION_MODEL)
    print("Prompt version:", APPLICATION_EXTRACTION_PROMPT_VERSION)
    print("Evaluation cases:", len(cases))

    for case in cases:
        content = GmailEmailContent(
            message_id=case["id"],
            thread_id=case["id"],
            received_at=datetime.now(UTC),
            label_ids=("INBOX",),
            subject=case["subject"],
            sender=None,
            body_text=case["body_text"],
            snippet="",
            body_truncated=case.get("body_truncated", False),
        )

        expected = case["expected"]
        actual = None
        error = None

        started = perf_counter()

        try:
            extraction = extractor.extract(content)

            actual = {
                field: (
                    getattr(extraction, field).value
                    if getattr(extraction, field) is not None
                    else None
                )
                for field in FIELDS
            }

        except ApplicationExtractionError as exception:
            error = str(exception)

        latency = perf_counter() - started
        correct = actual == expected

        for field in FIELDS:
            expected_value = expected[field]
            actual_value = actual[field] if actual is not None else None

            field_correct = actual is not None and actual_value == expected_value

            metrics[field]["correct"] += int(field_correct)

            metrics[field]["expected_present"] += int(expected_value is not None)

            metrics[field]["predicted_present"] += int(actual_value is not None)

            metrics[field]["true_positive"] += int(field_correct and expected_value is not None)

        result = {
            "id": case["id"],
            "expected": expected,
            "actual": actual,
            "correct": correct,
            "error": error,
            "latency_seconds": latency,
        }

        results.append(result)

        status = "ERROR" if error else "PASS" if correct else "FAIL"

        print(f"{case['id']} | {status} | {latency:.2f}s")

        if not correct:
            print("  Expected:", expected)
            print("  Actual:", actual)

        if error:
            print("  Error:", error)

    case_count = len(results)
    correct_cases = sum(result["correct"] for result in results)

    failed_extractions = sum(result["error"] is not None for result in results)

    correct_fields = sum(metric["correct"] for metric in metrics.values())

    total_fields = case_count * len(FIELDS)

    latencies = [result["latency_seconds"] for result in results]

    field_metrics = {}

    for field, metric in metrics.items():
        precision = ratio(
            metric["true_positive"],
            metric["predicted_present"],
        )

        recall = ratio(
            metric["true_positive"],
            metric["expected_present"],
        )

        field_metrics[field] = {
            **metric,
            "accuracy": ratio(metric["correct"], case_count),
            "precision": precision,
            "recall": recall,
            "f1": ratio(
                2 * precision * recall,
                precision + recall,
            ),
        }

    summary = {
        "cases": case_count,
        "correct_cases": correct_cases,
        "correct_fields": correct_fields,
        "total_fields": total_fields,
        "failed_extractions": failed_extractions,
        "exact_case_accuracy": ratio(correct_cases, case_count),
        "field_accuracy": ratio(correct_fields, total_fields),
        "mean_latency_seconds": mean(latencies),
        "median_latency_seconds": median(latencies),
    }

    print()
    print("Evaluation summary")
    print("Correct cases:", correct_cases, "/", case_count)
    print("Correct fields:", correct_fields, "/", total_fields)
    print("Failed extractions:", failed_extractions)
    print(
        "Exact case accuracy:",
        f"{summary['exact_case_accuracy']:.2%}",
    )
    print(
        "Field accuracy:",
        f"{summary['field_accuracy']:.2%}",
    )
    print("Mean latency:", f"{mean(latencies):.2f}s")
    print("Median latency:", f"{median(latencies):.2f}s")

    print()
    print("Per-field metrics")

    for field, metric in field_metrics.items():
        print(
            f"{field:24} "
            f"Accuracy: {metric['accuracy']:.1%} | "
            f"Precision: {metric['precision']:.1%} | "
            f"Recall: {metric['recall']:.1%} | "
            f"F1: {metric['f1']:.3f}"
        )

    report = {
        "model": OLLAMA_APPLICATION_EXTRACTION_MODEL,
        "prompt_version": APPLICATION_EXTRACTION_PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(
            APPLICATION_EXTRACTION_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "dataset": str(dataset),
        "summary": summary,
        "field_metrics": field_metrics,
        "results": results,
    }

    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

    report_path = RESULTS_DIRECTORY / f"{dataset.stem}_{timestamp}.json"

    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("Evaluation report:", report_path.resolve())


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    arguments = parser.parse_args()

    evaluate(arguments.dataset)


if __name__ == "__main__":
    main()
