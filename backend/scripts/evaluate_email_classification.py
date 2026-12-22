import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from app.gmail.classification import (
    CLASSIFICATION_PROMPT_VERSION,
    CLASSIFICATION_SYSTEM_PROMPT,
    EmailCategory,
    EmailClassificationError,
    EmailClassifier,
)
from app.gmail.content import GmailEmailContent
from app.gmail.ollama_model import (
    OLLAMA_CLASSIFICATION_MODEL,
    OllamaEmailClassificationModel,
)

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "evaluation" / "email_classification_cases.json"

RESULTS_DIRECTORY = ROOT / "evaluation" / "results"


def load_cases(dataset_path):
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))

    assert cases
    assert len(cases) % len(EmailCategory) == 0

    counts = Counter(case["expected"] for case in cases)

    expected_count = len(cases) // len(EmailCategory)

    assert counts == {category.value: expected_count for category in EmailCategory}

    assert len({case["id"] for case in cases}) == len(cases)

    return cases


def build_email(case):
    return GmailEmailContent(
        message_id=case["id"],
        thread_id=f"thread-{case['id']}",
        received_at=datetime.now(UTC),
        label_ids=("INBOX",),
        subject=case["subject"],
        sender=case["sender"],
        body_text=case["body"],
        snippet=case["body"][:200],
        body_truncated=case.get(
            "body_truncated",
            False,
        ),
    )


def calculate_category_metrics(results):
    metrics = {}

    for category in EmailCategory:
        name = category.value

        true_positives = sum(
            result["expected"] == name and result["predicted"] == name for result in results
        )

        predicted_count = sum(result["predicted"] == name for result in results)

        expected_count = sum(result["expected"] == name for result in results)

        precision = true_positives / predicted_count if predicted_count else 0.0

        recall = true_positives / expected_count if expected_count else 0.0

        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        metrics[name] = {
            "support": expected_count,
            "correct": true_positives,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return metrics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
    )

    arguments = parser.parse_args()

    dataset_path = arguments.dataset.resolve()

    cases = load_cases(dataset_path)

    classifier = EmailClassifier(model=OllamaEmailClassificationModel())

    started_at = datetime.now(UTC)

    results = []

    print("CareerPilotAI email classification evaluation")
    print("Model:", OLLAMA_CLASSIFICATION_MODEL)
    print("Evaluation cases:", len(cases))
    print()

    for case in cases:
        content = build_email(case)

        started = perf_counter()

        try:
            classification = classifier.classify(content)

            predicted = classification.category.value

        except EmailClassificationError as error:
            predicted = "model_error"

            print(
                case["id"],
                "Model error:",
                str(error),
            )

        elapsed = perf_counter() - started

        correct = predicted == case["expected"]

        result = {
            "id": case["id"],
            "expected": case["expected"],
            "predicted": predicted,
            "correct": correct,
            "latency_seconds": round(elapsed, 4),
        }

        results.append(result)

        print(
            f"{case['id']} | "
            f"expected={case['expected']} | "
            f"predicted={predicted} | "
            f"{'PASS' if correct else 'FAIL'} | "
            f"{elapsed:.2f}s"
        )

    correct_count = sum(result["correct"] for result in results)

    error_count = sum(result["predicted"] == "model_error" for result in results)

    accuracy = correct_count / len(results)

    category_metrics = calculate_category_metrics(results)

    macro_f1 = mean(metrics["f1"] for metrics in category_metrics.values())

    latencies = [result["latency_seconds"] for result in results]

    confusion_counts = Counter(
        (
            result["expected"],
            result["predicted"],
        )
        for result in results
        if not result["correct"]
    )

    confusions = [
        {
            "expected": expected,
            "predicted": predicted,
            "count": count,
        }
        for (expected, predicted), count in confusion_counts.most_common()
    ]

    report = {
        "model": OLLAMA_CLASSIFICATION_MODEL,
        "dataset": dataset_path.name,
        "dataset_sha256": sha256(dataset_path.read_bytes()).hexdigest(),
        "prompt_version": CLASSIFICATION_PROMPT_VERSION,
        "prompt_sha256": sha256(CLASSIFICATION_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "started_at": started_at.isoformat(),
        "total_cases": len(results),
        "correct": correct_count,
        "incorrect": len(results) - correct_count,
        "model_errors": error_count,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "mean_latency_seconds": mean(latencies),
        "median_latency_seconds": median(latencies),
        "category_metrics": category_metrics,
        "confusions": confusions,
        "results": results,
    }

    print()
    print("Evaluation summary")
    print("Correct:", correct_count, "/", len(results))
    print("Model errors:", error_count)
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Mean latency: {mean(latencies):.2f}s")
    print(f"Median latency: {median(latencies):.2f}s")

    print()
    print("Per-category metrics")

    for category, metrics in category_metrics.items():
        print(
            f"{category:30} "
            f"Precision: {metrics['precision']:.1%} | "
            f"Recall: {metrics['recall']:.1%} | "
            f"F1: {metrics['f1']:.3f}"
        )

    print()
    print("Classification errors")

    if confusions:
        for confusion in confusions:
            print(f"{confusion['expected']} -> {confusion['predicted']}: {confusion['count']}")
    else:
        print("No classification errors")

    RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = f"{dataset_path.stem}_{started_at.strftime('%Y%m%dT%H%M%S%fZ')}.json"

    report_path = RESULTS_DIRECTORY / filename

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print()
    print("Evaluation report:", report_path)


if __name__ == "__main__":
    main()
