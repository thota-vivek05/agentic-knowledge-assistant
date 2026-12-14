
from pydantic import ValidationError

from app.api.schemas.query import (
    QueryRequest,
    QueryResponse,
    SourceReference,
)


def expect_validation_error(model, **kwargs) -> None:
    """
    Verify that invalid input raises a Pydantic ValidationError.
    """
    try:
        model(**kwargs)

    except ValidationError:
        return

    raise AssertionError(
        f"{model.__name__} accepted invalid input: {kwargs!r}"
    )


def test_query_request() -> None:
    print("\nTEST 1: QUERY REQUEST")
    print("-" * 70)

    # Valid question
    request = QueryRequest(
        question="How does TCP slow start work?"
    )

    assert request.question == "How does TCP slow start work?"

    print("PASS: Valid question accepted.")

    # Whitespace normalization
    request = QueryRequest(
        question="   What is TCP Reno?   "
    )

    assert request.question == "What is TCP Reno?"

    print("PASS: Leading and trailing whitespace removed.")

    # Invalid questions
    invalid_questions = [
        "",
        "   ",
        "\n\t",
        123,
        None,
        True,
        [],
        "a" * 2001,
    ]

    for question in invalid_questions:
        expect_validation_error(
            QueryRequest,
            question=question,
        )

        preview = repr(question)[:60]

        print(f"PASS: Invalid question rejected: {preview}")

    # Maximum allowed length
    request = QueryRequest(question="a" * 2000)

    assert len(request.question) == 2000

    print("PASS: Maximum allowed length accepted.")

    # Missing required field
    expect_validation_error(QueryRequest)

    print("PASS: Missing question rejected.")


def test_source_reference() -> None:
    print("\nTEST 2: SOURCE REFERENCE")
    print("-" * 70)

    source = SourceReference(
        source="congestion_control.pdf",
        start_page=17,
        end_page=24,
        chunk_index=3,
    )

    assert source.source == "congestion_control.pdf"
    assert source.start_page == 17
    assert source.end_page == 24
    assert source.chunk_index == 3

    print("PASS: Valid source metadata accepted.")

    # Unknown page boundaries
    source = SourceReference(
        source="notes.png",
        chunk_index=0,
    )

    assert source.start_page is None
    assert source.end_page is None

    print("PASS: Unknown page boundaries accepted.")

    # Invalid starting page
    expect_validation_error(
        SourceReference,
        source="notes.pdf",
        start_page=0,
        end_page=5,
        chunk_index=0,
    )

    print("PASS: Invalid starting page rejected.")

    # Invalid ending page
    expect_validation_error(
        SourceReference,
        source="notes.pdf",
        start_page=1,
        end_page=-1,
        chunk_index=0,
    )

    print("PASS: Invalid ending page rejected.")

    # Invalid chunk index
    expect_validation_error(
        SourceReference,
        source="notes.pdf",
        chunk_index=-1,
    )

    print("PASS: Negative chunk index rejected.")


def make_response_data() -> dict:
    """
    Return reusable valid response data.
    """
    return {
        "question": "How does TCP slow start work?",
        "answer": "TCP slow start increases cwnd exponentially.",
        "answered": True,
        "pipeline": "baseline",
        "rewrite_count": 0,
        "sources": [
            {
                "source": "congestion_control.pdf",
                "start_page": 17,
                "end_page": 24,
                "chunk_index": 3,
            }
        ],
        "execution_time_ms": 1500.0,
    }


def test_query_response() -> None:
    print("\nTEST 3: QUERY RESPONSE")
    print("-" * 70)

    # Baseline response
    data = make_response_data()

    response = QueryResponse(**data)

    assert response.pipeline == "baseline"
    assert response.answered is True
    assert response.rewrite_count == 0
    assert len(response.sources) == 1

    print("PASS: Valid baseline response accepted.")

    # Nested model conversion
    assert isinstance(
        response.sources[0],
        SourceReference,
    )

    print("PASS: Nested source converted to SourceReference.")

    # Corrective response
    data = make_response_data()

    data["pipeline"] = "corrective"
    data["rewrite_count"] = 1

    response = QueryResponse(**data)

    assert response.pipeline == "corrective"
    assert response.rewrite_count == 1

    print("PASS: Valid corrective response accepted.")

    # Unsupported question response
    response = QueryResponse(
        question="How does TCP CUBIC work?",
        answer=(
            "I don't have enough information in the "
            "provided documents to answer that question."
        ),
        answered=False,
        pipeline="corrective",
        rewrite_count=2,
        sources=[],
        execution_time_ms=6930.0,
    )

    assert response.answered is False
    assert response.sources == []
    assert response.rewrite_count == 2

    print("PASS: Unsupported-question response accepted.")

    # Invalid pipeline
    data = make_response_data()
    data["pipeline"] = "unknown"

    expect_validation_error(QueryResponse, **data)

    print("PASS: Invalid pipeline rejected.")

    # Negative rewrite count
    data = make_response_data()
    data["rewrite_count"] = -1

    expect_validation_error(QueryResponse, **data)

    print("PASS: Negative rewrite count rejected.")

    # Negative execution time
    data = make_response_data()
    data["execution_time_ms"] = -100

    expect_validation_error(QueryResponse, **data)

    print("PASS: Negative execution time rejected.")


def test_default_values() -> None:
    print("\nTEST 4: DEFAULT VALUES AND ISOLATION")
    print("-" * 70)

    data = {
        "question": "What is TCP?",
        "answer": "Example answer.",
        "answered": False,
        "pipeline": "baseline",
        "execution_time_ms": 100.0,
    }

    response1 = QueryResponse(**data)
    response2 = QueryResponse(**data)

    assert response1.rewrite_count == 0
    assert response1.sources == []
    assert response2.sources == []

    print("PASS: Default values initialized correctly.")

    assert response1.sources is not response2.sources

    response1.sources.append(
        SourceReference(
            source="notes.pdf",
            start_page=1,
            end_page=2,
            chunk_index=0,
        )
    )

    assert len(response1.sources) == 1
    assert response2.sources == []

    print("PASS: Default source lists are independent.")


def test_serialization() -> None:
    print("\nTEST 5: SERIALIZATION")
    print("-" * 70)

    response = QueryResponse(
        **make_response_data()
    )

    # Convert Pydantic model to dictionary
    response_dict = response.model_dump()

    assert isinstance(response_dict, dict)
    assert isinstance(response_dict["sources"], list)
    assert isinstance(response_dict["sources"][0], dict)

    print("PASS: Dictionary serialization successful.")

    # Convert Pydantic model to JSON
    response_json = response.model_dump_json(indent=4)

    print("\nSerialized JSON:")
    print(response_json)

    # Convert JSON back into Pydantic model
    restored = QueryResponse.model_validate_json(
        response_json
    )

    assert restored == response

    print("\nPASS: JSON round-trip validation successful.")


def main() -> None:
    print("=" * 70)
    print("QUERY SCHEMA VALIDATION TEST")
    print("=" * 70)

    test_query_request()
    test_source_reference()
    test_query_response()
    test_default_values()
    test_serialization()

    print("\n" + "=" * 70)
    print("ALL QUERY SCHEMA TESTS PASSED")
    print("=" * 70)

    print("\nValidated:")
    print("  1. Request validation")
    print("  2. Source metadata validation")
    print("  3. Response validation")
    print("  4. Default values and state isolation")
    print("  5. Dictionary and JSON serialization")


if __name__ == "__main__":
    main()
