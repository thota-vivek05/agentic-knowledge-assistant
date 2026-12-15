
from math import ceil
from statistics import mean, median


QUALITY_METRICS = (
    "correctness",
    "faithfulness",
    "relevance",
    "completeness",
)


def safe_mean(values):

    return mean(values) if values else None


def percentile(values, p):

    if not values:
        return None

    if not 0 < p <= 100:
        raise ValueError("Invalid percentile.")

    ordered = sorted(values)

    index = ceil(
        len(ordered) * p / 100
    ) - 1

    return ordered[index]


def summarize_answers(results):

    successful = [
        row for row in results
        if not row.get("error")
    ]

    supported = [
        row for row in successful
        if row["expected_answerable"]
    ]

    unsupported = [
        row for row in successful
        if not row["expected_answerable"]
    ]

    answered_supported = [
        row for row in supported
        if row["answered"]
    ]

    rewritten = [
        row for row in successful
        if row["rewrite_count"] > 0
    ]

    latencies = [
        row["latency_ms"]
        for row in successful
    ]

    summary = {
        "total": len(results),

        "successful": len(successful),

        "failed": (
            len(results) - len(successful)
        ),

        "answerability_accuracy": safe_mean([
            int(
                row["answered"]
                == row["expected_answerable"]
            )
            for row in successful
        ]),

        "supported_answer_rate": safe_mean([
            int(row["answered"])
            for row in supported
        ]),

        "unsupported_refusal_rate": safe_mean([
            int(not row["answered"])
            for row in unsupported
        ]),

        "mean_latency_ms": safe_mean(latencies),

        "median_latency_ms": (
            median(latencies)
            if latencies else None
        ),

        "p95_latency_ms": percentile(
            latencies, 95
        ),

        "mean_rewrites": safe_mean([
            row["rewrite_count"]
            for row in successful
        ]),

        "rewritten_questions": len(rewritten),

        "answered_after_rewrite": sum(
            row["answered"]
            and row["expected_answerable"]
            for row in rewritten
        ),

        "mean_source_recall": safe_mean([
            row["source_recall"]
            for row in supported
        ]),
    }

    for metric in QUALITY_METRICS:

        # Conditional quality: supported questions
        # for which an answer was generated.

        summary[f"mean_{metric}"] = safe_mean([
            row["quality"][metric]
            for row in answered_supported
            if row.get("quality") is not None
        ])

        # End-to-end quality: missed supported
        # answers receive zero.

        summary[f"end_to_end_{metric}"] = safe_mean([
            (
                row["quality"][metric]
                if row.get("quality") is not None
                else 0.0
            )
            for row in supported
        ])

    return summary
