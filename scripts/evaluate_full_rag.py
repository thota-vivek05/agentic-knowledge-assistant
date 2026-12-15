
import argparse
import csv
import json

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from langsmith import traceable

from app.evaluation.dataset import load_dataset

from app.evaluation.corpus import (
    collect_corpus,
    build_manifest,
    make_chunk_id,
)

from app.evaluation.judge import judge_answer

from app.evaluation.answer_metrics import (
    summarize_answers,
)

from app.rag.chain import (
    answer_question,
    get_vectorstore,
)

from app.graph.service import (
    answer_question_corrective,
)

from app.rag.prompt import NOT_FOUND_MESSAGE


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    PROJECT_ROOT / "evaluation" / "results"
)

PIPELINES = ("baseline", "corrective")


@traceable(
    name="evaluate_rag_question",
    run_type="chain",
)
def evaluate_question(question, pipeline, use_judge):

    start = perf_counter()

    if pipeline == "baseline":

        result = answer_question(
            question.question,
            k=3,
        )

        documents = result["documents"]

        rewrite_count = 0

    elif pipeline == "corrective":

        result = answer_question_corrective(
            question.question
        )

        documents = result["relevant_documents"]

        rewrite_count = result["rewrite_count"]

    else:
        raise ValueError("Unknown pipeline.")

    latency_ms = (
        perf_counter() - start
    ) * 1000

    answer = result["answer"]

    answered = (
        result["answered"]
        and NOT_FOUND_MESSAGE not in answer
    )

    if not answered:
        documents = []

    source_ids = list(dict.fromkeys(
        make_chunk_id(document.metadata)
        for document in documents
    ))

    relevant_ids = set(
        question.relevant_chunk_ids
    )

    matched = set(source_ids) & relevant_ids

    source_recall = (
        len(matched) / len(relevant_ids)
        if relevant_ids else None
    )

    source_precision = (
        len(matched) / len(source_ids)
        if source_ids and relevant_ids
        else None
    )

    quality = None

    if (
        use_judge
        and answered
        and question.expected_answerable
    ):

        quality = judge_answer(
            question,
            answer,
            documents,
        )

    return {
        "id": question.id,
        "question": question.question,
        "category": question.category,
        "domain": question.domain,
        "difficulty": question.difficulty,
        "evidence_type": question.evidence_type,
        "pipeline": pipeline,
        "expected_answerable": (
            question.expected_answerable
        ),
        "answered": answered,
        "answer": answer,
        "reference_answer": question.reference_answer,
        "rewrite_count": rewrite_count,
        "latency_ms": latency_ms,
        "source_ids": source_ids,
        "expected_source_ids": list(
            question.relevant_chunk_ids
        ),
        "source_recall": source_recall,
        "source_precision": source_precision,
        "quality": quality,
        "error": None,
    }


def compare_pipelines(results):

    baseline = {
        row["id"]: row
        for row in results
        if row["pipeline"] == "baseline"
        and not row.get("error")
    }

    corrective = {
        row["id"]: row
        for row in results
        if row["pipeline"] == "corrective"
        and not row.get("error")
    }

    recovered = []
    prevented_unsupported_answers = []
    lost_supported_answers = []

    for qid in baseline.keys() & corrective.keys():

        base = baseline[qid]
        corr = corrective[qid]

        if base["expected_answerable"]:

            if not base["answered"] and corr["answered"]:
                recovered.append(qid)

            if base["answered"] and not corr["answered"]:
                lost_supported_answers.append(qid)

        elif base["answered"] and not corr["answered"]:

            prevented_unsupported_answers.append(qid)

    return {
        "paired_questions": len(
            baseline.keys() & corrective.keys()
        ),
        "recovered_supported_answers": sorted(
            recovered
        ),
        "prevented_unsupported_answers": sorted(
            prevented_unsupported_answers
        ),
        "lost_supported_answers": sorted(
            lost_supported_answers
        ),
    }


def save_reports(report, output_prefix):

    json_path = output_prefix.with_suffix(".json")

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    csv_path = output_prefix.with_suffix(".csv")

    fields = [
        "id",
        "question",
        "category",
        "domain",
        "difficulty",
        "pipeline",
        "expected_answerable",
        "answered",
        "rewrite_count",
        "latency_ms",
        "source_recall",
        "source_precision",
        "correctness",
        "faithfulness",
        "relevance",
        "completeness",
        "error",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()

        for result in report["results"]:

            row = dict(result)

            row.update(
                result.get("quality") or {}
            )

            writer.writerow(row)

    print(f"\nJSON report: {json_path}")
    print(f"CSV report: {csv_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--skip-judge",
        action="store_true",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")

    dataset = load_dataset()

    vectorstore = get_vectorstore()

    manifest = build_manifest(
        collect_corpus(vectorstore)
    )

    if (
        manifest["corpus_hash"]
        != dataset.corpus_fingerprint
    ):
        raise RuntimeError(
            "Evaluation corpus has changed."
        )

    questions = dataset.questions

    if args.limit is not None:

        questions = questions[:args.limit]

    results = []

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_prefix = (
        RESULTS_DIR
        / f"full_rag_evaluation_{timestamp}"
    )

    checkpoint_path = (
        output_prefix.with_suffix(".jsonl")
    )

    print("=" * 70)
    print("FULL RAG EVALUATION")
    print("=" * 70)

    print("Questions:", len(questions))
    print("Judge enabled:", not args.skip_judge)

    for index, question in enumerate(
        questions, start=1
    ):

        print(
            f"\n[{index}/{len(questions)}] "
            f"{question.id}: {question.question}"
        )

        # Alternate execution order to reduce
        # systematic ordering effects.

        order = (
            PIPELINES
            if index % 2
            else tuple(reversed(PIPELINES))
        )

        for pipeline in order:

            try:

                row = evaluate_question(
                    question,
                    pipeline,
                    use_judge=not args.skip_judge,
                )

                print(
                    f"  {pipeline}: "
                    f"answered={row['answered']}, "
                    f"rewrites={row['rewrite_count']}, "
                    f"latency={row['latency_ms']:.2f}ms"
                )

            except Exception as exc:

                row = {
                    "id": question.id,
                    "question": question.question,
                    "pipeline": pipeline,
                    "expected_answerable": (
                        question.expected_answerable
                    ),
                    "error": str(exc),
                }

                print(f"  {pipeline} ERROR: {exc}")

            results.append(row)

            # Preserve completed evaluations even
            # if the full benchmark is interrupted.

            with checkpoint_path.open(
                "a",
                encoding="utf-8",
            ) as file:

                file.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                    ) + "\n"
                )

    summaries = {}

    for pipeline in PIPELINES:

        summaries[pipeline] = summarize_answers([
            row for row in results
            if row["pipeline"] == pipeline
        ])

    if args.skip_judge:

        for summary in summaries.values():

            for key in list(summary):

                if key.startswith("end_to_end_"):
                    summary[key] = None

    report = {
        "timestamp": timestamp,
        "dataset_version": dataset.version,
        "corpus_fingerprint": (
            dataset.corpus_fingerprint
        ),
        "question_count": len(questions),
        "judge_enabled": not args.skip_judge,
        "summaries": summaries,
        "comparison": compare_pipelines(results),
        "results": results,
    }

    save_reports(report, output_prefix)

    print("\n" + "=" * 70)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 70)

    print(json.dumps(
        summaries,
        indent=2,
    ))

    print("\nPipeline comparison:")

    print(json.dumps(
        report["comparison"],
        indent=2,
    ))

    if any(row.get("error") for row in results):
        raise SystemExit(1)

    print("\nFULL RAG EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
