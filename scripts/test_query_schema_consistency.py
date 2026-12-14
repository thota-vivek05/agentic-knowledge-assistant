
from app.api.schemas.query import (
    SourceReference,
    QueryResponse,
)

from app.graph.edges import MAX_REWRITES

from scripts.test_query_schemas import (
    expect_validation_error,
    make_response_data,
)


def test_page_range():
    print("\nTEST 1: PAGE RANGE VALIDATION")
    print("-" * 70)

    expect_validation_error(
        SourceReference,
        source="notes.pdf",
        start_page=20,
        end_page=10,
        chunk_index=0,
    )

    print("PASS: Reversed page range rejected.")

    source = SourceReference(
        source="notes.pdf",
        start_page=5,
        end_page=5,
        chunk_index=0,
    )

    assert source.start_page == source.end_page

    print("PASS: Single-page chunk accepted.")

    source = SourceReference(
        source="notes.pdf",
        chunk_index=0,
    )

    assert source.start_page is None
    assert source.end_page is None

    print("PASS: Unknown page boundaries accepted.")


def test_rewrite_consistency():
    print("\nTEST 2: REWRITE CONSISTENCY")
    print("-" * 70)

    data = make_response_data()
    data["pipeline"] = "baseline"
    data["rewrite_count"] = 1

    expect_validation_error(QueryResponse, **data)

    print("PASS: Baseline rewrites rejected.")

    data = make_response_data()
    data["pipeline"] = "corrective"
    data["rewrite_count"] = MAX_REWRITES

    response = QueryResponse(**data)

    assert response.rewrite_count == MAX_REWRITES

    print("PASS: Maximum allowed rewrites accepted.")

    data["rewrite_count"] = MAX_REWRITES + 1

    expect_validation_error(QueryResponse, **data)

    print("PASS: Excessive rewrites rejected.")


def test_source_consistency():
    print("\nTEST 3: ANSWER AND SOURCE CONSISTENCY")
    print("-" * 70)

    data = make_response_data()
    data["answered"] = False

    expect_validation_error(QueryResponse, **data)

    print("PASS: Unanswered response with sources rejected.")

    data = make_response_data()
    data["answered"] = True
    data["sources"] = []

    expect_validation_error(QueryResponse, **data)

    print("PASS: Answered response without sources rejected.")

    data = make_response_data()

    response = QueryResponse(**data)

    assert response.answered is True
    assert len(response.sources) > 0

    print("PASS: Answered response with sources accepted.")

    data["answered"] = False
    data["sources"] = []
    data["answer"] = (
        "I don't have enough information in the "
        "provided documents to answer that question."
    )

    response = QueryResponse(**data)

    assert response.answered is False
    assert response.sources == []

    print("PASS: Unanswered response without sources accepted.")


def test_execution_time():
    print("\nTEST 4: EXECUTION TIME VALIDATION")
    print("-" * 70)

    for invalid_time in [
        float("inf"),
        float("-inf"),
        float("nan"),
    ]:
        data = make_response_data()
        data["execution_time_ms"] = invalid_time

        expect_validation_error(QueryResponse, **data)

        print(f"PASS: Invalid execution time rejected: {invalid_time}")


def main():
    print("=" * 70)
    print("QUERY SCHEMA CONSISTENCY TEST")
    print("=" * 70)

    test_page_range()
    test_rewrite_consistency()
    test_source_consistency()
    test_execution_time()

    print("\n" + "=" * 70)
    print("ALL QUERY SCHEMA CONSISTENCY TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
