
import pytest

from frontend.components.sources import (
    format_page_range,
)

from frontend.components.metrics import (
    build_comparison_rows,
)


@pytest.mark.parametrize(
    "start_page,end_page,expected",
    [
        (None, None, "Page information unavailable"),
        (None, 5, "Ending page: 5"),
        (3, None, "Starting page: 3"),
        (4, 4, "Page 4"),
        (3, 8, "Pages 3–8"),
    ],
)
def test_format_page_range(
    start_page,
    end_page,
    expected,
):

    assert format_page_range(
        start_page,
        end_page,
    ) == expected


def make_result(
    pipeline="baseline",
    answered=True,
    execution_time_ms=1500,
    rewrite_count=0,
):

    return {
        "question": "Test question",
        "answer": "Test answer",
        "pipeline": pipeline,
        "answered": answered,
        "execution_time_ms": execution_time_ms,
        "rewrite_count": rewrite_count,
        "sources": [
            {
                "source": "test.pdf",
                "start_page": 1,
                "end_page": 3,
                "chunk_index": 0,
            }
        ] if answered else [],
    }


def test_comparison_success():

    results = {
        "baseline": {
            "success": True,
            "result": make_result(
                pipeline="baseline",
                execution_time_ms=1500,
            ),
        },
        "corrective": {
            "success": True,
            "result": make_result(
                pipeline="corrective",
                execution_time_ms=3200,
                rewrite_count=1,
            ),
        },
    }

    rows = build_comparison_rows(results)

    assert len(rows) == 2

    assert rows[0]["Pipeline"] == "Baseline RAG"

    assert rows[0]["Status"] == "Answered"

    assert rows[0]["Time (s)"] == 1.5

    assert rows[0]["Rewrites"] == 0

    assert rows[0]["Sources"] == 1

    assert rows[1]["Pipeline"] == "Corrective RAG"

    assert rows[1]["Time (s)"] == 3.2

    assert rows[1]["Rewrites"] == 1


def test_comparison_insufficient_evidence():

    results = {
        "corrective": {
            "success": True,
            "result": make_result(
                pipeline="corrective",
                answered=False,
                rewrite_count=2,
            ),
        },
    }

    rows = build_comparison_rows(results)

    assert len(rows) == 1

    assert rows[0]["Status"] == (
        "Insufficient evidence"
    )

    assert rows[0]["Rewrites"] == 2

    assert rows[0]["Sources"] == 0


def test_comparison_partial_failure():

    results = {
        "baseline": {
            "success": False,
            "error": "Request timed out.",
        },
        "corrective": {
            "success": True,
            "result": make_result(
                pipeline="corrective",
            ),
        },
    }

    rows = build_comparison_rows(results)

    assert len(rows) == 2

    assert rows[0]["Status"] == "Error"

    assert rows[0]["Time (s)"] is None

    assert rows[0]["Rewrites"] is None

    assert rows[0]["Sources"] is None

    assert rows[1]["Status"] == "Answered"


def test_comparison_both_failed():

    results = {
        "baseline": {
            "success": False,
            "error": "Timeout",
        },
        "corrective": {
            "success": False,
            "error": "Backend unavailable",
        },
    }

    rows = build_comparison_rows(results)

    assert len(rows) == 2

    assert all(
        row["Status"] == "Error"
        for row in rows
    )


def test_comparison_empty_results():

    assert build_comparison_rows({}) == []


def test_comparison_order():

    results = {
        "corrective": {
            "success": True,
            "result": make_result(
                pipeline="corrective",
            ),
        },
        "baseline": {
            "success": True,
            "result": make_result(
                pipeline="baseline",
            ),
        },
    }

    rows = build_comparison_rows(results)

    assert rows[0]["Pipeline"] == "Baseline RAG"

    assert rows[1]["Pipeline"] == "Corrective RAG"


def test_comparison_time_rounding():

    results = {
        "baseline": {
            "success": True,
            "result": make_result(
                execution_time_ms=1234.567,
            ),
        },
    }

    rows = build_comparison_rows(results)

    assert rows[0]["Time (s)"] == 1.235
