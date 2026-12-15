
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from app.evaluation.corpus import (
    collect_corpus,
    build_manifest,
    make_chunk_id,
)
from app.evaluation.dataset import load_dataset
from app.evaluation.retrieval_metrics import (
    calculate_retrieval_metrics,
    aggregate_retrieval_metrics,
)
from app.vector_store.chroma import create_vectorstore


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    PROJECT_ROOT / "evaluation" / "results"
)

K_VALUES = (1, 3, 5)


def evaluate_question(vectorstore, question):

    start_time = perf_counter()

    documents = vectorstore.similarity_search(
        question.question,
        k=max(K_VALUES),
    )

    latency_ms = (
        perf_counter() - start_time
    ) * 1000

    retrieved_ids = [
        make_chunk_id(document.metadata)
        for document in documents
    ]

    metrics = calculate_retrieval_metrics(
        retrieved_ids=retrieved_ids,
        relevant_ids=question.relevant_chunk_ids,
        k_values=K_VALUES,
    )

    return {
        "id": question.id,
        "question": question.question,
        "category": question.category,
        "domain": question.domain,
        "difficulty": question.difficulty,
        "evidence_type": question.evidence_type,
        "relevant_ids": question.relevant_chunk_ids,
        "retrieved_ids": retrieved_ids,
        "matched_ids": [
            chunk_id
            for chunk_id in retrieved_ids
            if chunk_id in question.relevant_chunk_ids
        ],
        "latency_ms": latency_ms,
        "metrics": metrics,
    }


def summarize_by_field(results, field):

    groups = defaultdict(list)

    for result in results:
        groups[result[field]].append(
            result["metrics"]
        )

    return {
        name: {
            "question_count": len(metrics),
            "metrics": aggregate_retrieval_metrics(
                metrics
            ),
        }
        for name, metrics in sorted(groups.items())
    }


def build_report(
    dataset,
    results,
    skipped,
    errors,
):

    return {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset_name": dataset.name,
        "dataset_version": dataset.version,
        "corpus_fingerprint": (
            dataset.corpus_fingerprint
        ),

        "k_values": list(K_VALUES),

        "total_questions": len(dataset.questions),

        "evaluated_questions": len(results),

        "skipped_questions": len(skipped),

        "failed_questions": len(errors),

        "overall_metrics": (
            aggregate_retrieval_metrics([
                result["metrics"]
                for result in results
            ])
        ),

        "by_category": summarize_by_field(
            results, "category"
        ),

        "by_domain": summarize_by_field(
            results, "domain"
        ),

        "by_difficulty": summarize_by_field(
            results, "difficulty"
        ),

        "by_evidence_type": summarize_by_field(
            results, "evidence_type"
        ),

        "results": results,
        "skipped": skipped,
        "errors": errors,
    }


def print_summary(report):

    print("\n" + "=" * 70)
    print("RETRIEVAL BENCHMARK SUMMARY")
    print("=" * 70)

    print(
        "Total questions:",
        report["total_questions"],
    )

    print(
        "Evaluated:",
        report["evaluated_questions"],
    )

    print(
        "Skipped:",
        report["skipped_questions"],
    )

    print(
        "Failed:",
        report["failed_questions"],
    )

    print("\nOverall retrieval metrics:")

    for name, value in (
        report["overall_metrics"].items()
    ):
        print(f"  {name:20s}: {value:.4f}")

    print("\nResults by category:")

    for category, summary in (
        report["by_category"].items()
    ):

        print(
            f"\n{category} "
            f"({summary['question_count']} questions)"
        )

        for name, value in (
            summary["metrics"].items()
        ):
            print(f"  {name:20s}: {value:.4f}")


def main():

    print("=" * 70)
    print("RAG RETRIEVAL BENCHMARK")
    print("=" * 70)

    dataset = load_dataset()

    vectorstore = create_vectorstore()

    current_corpus = collect_corpus(
        vectorstore
    )

    current_manifest = build_manifest(
        current_corpus
    )

    if (
        current_manifest["corpus_hash"]
        != dataset.corpus_fingerprint
    ):
        raise RuntimeError(
            "Live vector store differs from "
            "the benchmark corpus."
        )

    print("\nCorpus fingerprint verified.")

    results = []
    skipped = []
    errors = []

    total = len(dataset.questions)

    for index, question in enumerate(
        dataset.questions,
        start=1,
    ):

        print(
            f"\n[{index}/{total}] "
            f"{question.id}: {question.question}"
        )

        if not question.expected_answerable:

            skipped.append({
                "id": question.id,
                "reason": "Unanswerable question",
            })

            print("  Skipped: unanswerable")
            continue

        try:

            result = evaluate_question(
                vectorstore,
                question,
            )

            results.append(result)

            metrics = result["metrics"]

            print(
                f"  Hit@3: {metrics['hit@3']:.2f}"
                f" | Recall@3: "
                f"{metrics['recall@3']:.2f}"
                f" | nDCG@3: "
                f"{metrics['ndcg@3']:.4f}"
            )

            print(
                f"  Latency: "
                f"{result['latency_ms']:.2f} ms"
            )

        except Exception as exc:

            errors.append({
                "id": question.id,
                "error": str(exc),
            })

            print(f"  ERROR: {exc}")

    report = build_report(
        dataset,
        results,
        skipped,
        errors,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_path = (
        RESULTS_DIR
        / f"retrieval_benchmark_{timestamp}.json"
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print_summary(report)

    print(f"\nReport saved to:\n{output_path}")

    if errors or not results:
        raise SystemExit(1)

    print("\nRETRIEVAL BENCHMARK COMPLETED")


if __name__ == "__main__":
    main()
    