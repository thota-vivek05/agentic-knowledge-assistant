
import pytest

from app.evaluation.answer_metrics import (
    safe_mean,
    percentile,
    summarize_answers,
)


def make_result(
    expected=True,
    answered=True,
    rewrites=0,
    latency=100,
):

    return {
        "expected_answerable": expected,
        "answered": answered,
        "rewrite_count": rewrites,
        "latency_ms": latency,
        "source_recall": (
            float(answered) if expected else None
        ),
        "quality": {
            "correctness": 1.0,
            "faithfulness": 1.0,
            "relevance": 1.0,
            "completeness": 1.0,
        } if expected and answered else None,
        "error": None,
    }


def test_safe_mean():

    assert safe_mean([1, 2, 3]) == 2


def test_empty_mean():

    assert safe_mean([]) is None


def test_percentile():

    assert percentile(
        list(range(1, 101)), 95
    ) == 95


def test_empty_percentile():

    assert percentile([], 95) is None


def test_invalid_percentile():

    with pytest.raises(ValueError):
        percentile([1, 2], 101)


def test_perfect_answerability():

    summary = summarize_answers([
        make_result(True, True),
        make_result(False, False),
    ])

    assert summary["answerability_accuracy"] == 1


def test_incorrect_answerability():

    summary = summarize_answers([
        make_result(True, False),
        make_result(False, True),
    ])

    assert summary["answerability_accuracy"] == 0


def test_refusal_rate():

    summary = summarize_answers([
        make_result(False, False),
        make_result(False, True),
    ])

    assert summary["unsupported_refusal_rate"] == 0.5


def test_supported_answer_rate():

    summary = summarize_answers([
        make_result(True, True),
        make_result(True, False),
    ])

    assert summary["supported_answer_rate"] == 0.5


def test_quality_metrics():

    summary = summarize_answers([
        make_result(True, True),
    ])

    assert summary["mean_correctness"] == 1
    assert summary["mean_faithfulness"] == 1


def test_end_to_end_quality():

    summary = summarize_answers([
        make_result(True, True),
        make_result(True, False),
    ])

    assert summary["mean_correctness"] == 1

    assert summary[
        "end_to_end_correctness"
    ] == 0.5


def test_latency():

    summary = summarize_answers([
        make_result(latency=100),
        make_result(latency=200),
        make_result(latency=300),
    ])

    assert summary["mean_latency_ms"] == 200

    assert summary["median_latency_ms"] == 200

    assert summary["p95_latency_ms"] == 300


def test_rewrites():

    summary = summarize_answers([
        make_result(rewrites=0),
        make_result(rewrites=1),
        make_result(
            expected=False,
            answered=False,
            rewrites=2,
        ),
    ])

    assert summary["mean_rewrites"] == 1

    assert summary["rewritten_questions"] == 2

    assert summary["answered_after_rewrite"] == 1


def test_failed_evaluation():

    summary = summarize_answers([
        make_result(),
        {"error": "API failure"},
    ])

    assert summary["successful"] == 1

    assert summary["failed"] == 1


def test_empty_results():

    summary = summarize_answers([])

    assert summary["total"] == 0

    assert summary["mean_latency_ms"] is None
