
import json

from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from langchain_core.documents import Document

from app.api.routes.query import (
    router,
    build_source_references,
)

from app.graph.edges import MAX_REWRITES

from app.rag.prompt import NOT_FOUND_MESSAGE


SUPPORTED_QUESTION = (
    "How does TCP slow start work?"
)

UNSUPPORTED_QUESTION = (
    "Explain quantum teleportation "
    "in quantum computing."
)


def make_documents():

    return [
        Document(
            page_content=(
                "TCP slow start increases the "
                "congestion window exponentially."
            ),

            metadata={
                "source": "congestion_control.pdf",
                "start_page": 17,
                "end_page": 24,
                "chunk_index": 3,
                "type": "pdf",
            },
        ),

        Document(
            page_content=(
                "TCP uses a congestion window "
                "to control transmission."
            ),

            metadata={
                "source": "networking.pdf",
                "start_page": 5,
                "end_page": 8,
                "chunk_index": 3,
                "type": "pdf",
            },
        ),
    ]


def test_baseline_supported(client):

    print("\nTEST 1: BASELINE SUPPORTED QUESTION")
    print("-" * 70)

    mock_result = {
        "answer": (
            "TCP slow start increases the "
            "congestion window exponentially."
        ),
        "answered": True,
        "documents": make_documents(),
    }

    with patch(
        "app.api.routes.query.answer_question",
        return_value=mock_result,
    ) as mock_pipeline:

        response = client.post(
            "/query/baseline",
            json={
                "question": SUPPORTED_QUESTION,
            },
        )

        mock_pipeline.assert_called_once_with(
            question=SUPPORTED_QUESTION,
            k=3,
        )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["question"] == SUPPORTED_QUESTION

    assert data["answered"] is True

    assert data["pipeline"] == "baseline"

    assert data["rewrite_count"] == 0

    assert len(data["sources"]) == 2

    assert data["execution_time_ms"] >= 0

    print("PASS: Baseline pipeline invoked.")
    print("PASS: Answer returned successfully.")
    print("PASS: Source metadata preserved.")

    print("\nBaseline response:")
    print(json.dumps(data, indent=4))


def test_baseline_unsupported(client):

    print("\nTEST 2: BASELINE UNSUPPORTED QUESTION")
    print("-" * 70)

    mock_result = {
        "answer": NOT_FOUND_MESSAGE,
        "answered": False,
        "documents": [],
    }

    with patch(
        "app.api.routes.query.answer_question",
        return_value=mock_result,
    ):

        response = client.post(
            "/query/baseline",
            json={
                "question": UNSUPPORTED_QUESTION,
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["answered"] is False

    assert data["answer"] == NOT_FOUND_MESSAGE

    assert data["sources"] == []

    assert data["rewrite_count"] == 0

    print("PASS: Unsupported question handled.")
    print("PASS: No misleading sources returned.")


def test_corrective_supported(client):

    print("\nTEST 3: CORRECTIVE SUPPORTED QUESTION")
    print("-" * 70)

    mock_result = {
        "answer": (
            "TCP slow start increases "
            "the congestion window exponentially."
        ),
        "answered": True,
        "rewrite_count": 0,
        "relevant_documents": make_documents(),
    }

    with patch(
        "app.api.routes.query.answer_question_corrective",
        return_value=mock_result,
    ) as mock_pipeline:

        response = client.post(
            "/query/corrective",
            json={
                "question": SUPPORTED_QUESTION,
            },
        )

        mock_pipeline.assert_called_once_with(
            question=SUPPORTED_QUESTION,
        )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["answered"] is True

    assert data["pipeline"] == "corrective"

    assert data["rewrite_count"] == 0

    assert len(data["sources"]) == 2

    print("PASS: Corrective pipeline invoked.")
    print("PASS: Answer returned successfully.")

    print("\nCorrective response:")
    print(json.dumps(data, indent=4))


def test_corrective_recovery(client):

    print("\nTEST 4: CORRECTIVE QUERY RECOVERY")
    print("-" * 70)

    mock_result = {
        "answer": "Recovered answer after rewriting.",
        "answered": True,
        "rewrite_count": 1,
        "relevant_documents": make_documents(),
    }

    with patch(
        "app.api.routes.query.answer_question_corrective",
        return_value=mock_result,
    ):

        response = client.post(
            "/query/corrective",
            json={
                "question": SUPPORTED_QUESTION,
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["answered"] is True

    assert data["rewrite_count"] == 1

    assert len(data["sources"]) == 2

    print("PASS: Recovered response accepted.")
    print("PASS: Rewrite count preserved.")


def test_corrective_fallback(client):

    print("\nTEST 5: CORRECTIVE FALLBACK")
    print("-" * 70)

    mock_result = {
        "answer": NOT_FOUND_MESSAGE,
        "answered": False,
        "rewrite_count": MAX_REWRITES,
        "relevant_documents": [],
    }

    with patch(
        "app.api.routes.query.answer_question_corrective",
        return_value=mock_result,
    ):

        response = client.post(
            "/query/corrective",
            json={
                "question": UNSUPPORTED_QUESTION,
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["answered"] is False

    assert data["answer"] == NOT_FOUND_MESSAGE

    assert data["rewrite_count"] == MAX_REWRITES

    assert data["sources"] == []

    print("PASS: Fallback response returned.")
    print("PASS: Maximum rewrite count preserved.")
    print("PASS: No misleading sources returned.")


def test_invalid_requests(client):

    print("\nTEST 6: INVALID QUERY REQUESTS")
    print("-" * 70)

    invalid_requests = [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": None},
        {"question": 123},
        {"question": True},
        {"question": []},
        {"question": "a" * 2001},
    ]

    for endpoint in [
        "/query/baseline",
        "/query/corrective",
    ]:

        for payload in invalid_requests:

            response = client.post(
                endpoint,
                json=payload,
            )

            assert (
                response.status_code == 422
            ), response.text

        print(
            f"PASS: Invalid requests rejected "
            f"by {endpoint}."
        )


def test_question_normalization(client):

    print("\nTEST 7: QUESTION NORMALIZATION")
    print("-" * 70)

    mock_result = {
        "answer": "Example answer.",
        "answered": True,
        "documents": make_documents(),
    }

    with patch(
        "app.api.routes.query.answer_question",
        return_value=mock_result,
    ) as mock_pipeline:

        response = client.post(
            "/query/baseline",
            json={
                "question": (
                    f"   {SUPPORTED_QUESTION}   "
                ),
            },
        )

        mock_pipeline.assert_called_once_with(
            question=SUPPORTED_QUESTION,
            k=3,
        )

    assert response.status_code == 200

    assert (
        response.json()["question"]
        == SUPPORTED_QUESTION
    )

    print("PASS: Question whitespace removed.")


def test_source_deduplication():

    print("\nTEST 8: SOURCE DEDUPLICATION")
    print("-" * 70)

    documents = make_documents()

    documents.append(documents[0])

    sources = build_source_references(
        documents
    )

    assert len(sources) == 2

    assert sources[0].source != sources[1].source

    assert (
        sources[0].chunk_index
        == sources[1].chunk_index
    )

    print("PASS: Duplicate source chunk removed.")

    print(
        "PASS: Same chunk index from different "
        "documents preserved."
    )


def test_pipeline_failure(client):

    print("\nTEST 9: PIPELINE FAILURE HANDLING")
    print("-" * 70)

    pipelines = [
        (
            "/query/baseline",
            "app.api.routes.query.answer_question",
        ),
        (
            "/query/corrective",
            "app.api.routes.query.answer_question_corrective",
        ),
    ]

    for endpoint, target in pipelines:

        with patch(
            target,
            side_effect=RuntimeError(
                "Simulated internal failure."
            ),
        ):

            response = client.post(
                endpoint,
                json={
                    "question": SUPPORTED_QUESTION,
                },
            )

        assert response.status_code == 500

        assert "Simulated internal failure" not in (
            response.text
        )

        print(
            f"PASS: Internal error handled "
            f"by {endpoint}."
        )


def test_application_not_ready(
    client,
    app,
):

    print("\nTEST 10: APPLICATION NOT READY")
    print("-" * 70)

    original_ready = app.state.ready

    try:

        app.state.ready = False

        for endpoint in [
            "/query/baseline",
            "/query/corrective",
        ]:

            response = client.post(
                endpoint,
                json={
                    "question": SUPPORTED_QUESTION,
                },
            )

            assert response.status_code == 503

            print(
                f"PASS: {endpoint} rejected "
                "request while unavailable."
            )

    finally:

        app.state.ready = original_ready


def test_missing_component(
    client,
    app,
):

    print("\nTEST 11: MISSING COMPONENT")
    print("-" * 70)

    original_component = (
        app.state.vectorstore
    )

    try:

        app.state.vectorstore = None

        for endpoint in [
            "/query/baseline",
            "/query/corrective",
        ]:

            response = client.post(
                endpoint,
                json={
                    "question": SUPPORTED_QUESTION,
                },
            )

            assert response.status_code == 503

            print(
                f"PASS: {endpoint} detected "
                "missing vector store."
            )

    finally:

        app.state.vectorstore = (
            original_component
        )


def test_empty_retrieval():

    print("\nTEST 12: EMPTY RETRIEVAL")
    print("-" * 70)

    from app.rag.chain import answer_question

    with (
        patch(
            "app.rag.chain.retrieve_documents",
            return_value=[],
        ),
        patch(
            "app.rag.chain.generate_answer",
        ) as mock_generate,
    ):

        result = answer_question(
            SUPPORTED_QUESTION
        )

        mock_generate.assert_not_called()

    assert result["answered"] is False

    assert result["answer"] == NOT_FOUND_MESSAGE

    assert result["documents"] == []

    print("PASS: Empty retrieval handled.")
    print("PASS: Unnecessary LLM call avoided.")


def test_openapi(client):

    print("\nTEST 13: OPENAPI REGISTRATION")
    print("-" * 70)

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    for endpoint in [
        "/query/baseline",
        "/query/corrective",
    ]:

        assert endpoint in paths

        assert "post" in paths[endpoint]

        responses = paths[endpoint]["post"][
            "responses"
        ]

        assert "200" in responses
        assert "422" in responses
        assert "500" in responses
        assert "503" in responses

        print(
            f"PASS: POST {endpoint} registered."
        )


def main():

    print("=" * 70)
    print("QUERY ENDPOINT INTEGRATION TEST")
    print("=" * 70)

    test_app = FastAPI()

    test_app.include_router(router)

    # Mock initialized application resources.

    test_app.state.ready = True

    test_app.state.vectorstore = object()

    test_app.state.llm = object()

    test_app.state.rag_chain = object()

    test_app.state.corrective_graph = object()

    with TestClient(test_app) as client:

        test_baseline_supported(client)

        test_baseline_unsupported(client)

        test_corrective_supported(client)

        test_corrective_recovery(client)

        test_corrective_fallback(client)

        test_invalid_requests(client)

        test_question_normalization(client)

        test_source_deduplication()

        test_pipeline_failure(client)

        test_application_not_ready(
            client,
            test_app,
        )

        test_missing_component(
            client,
            test_app,
        )

        test_empty_retrieval()

        test_openapi(client)

    print("\n" + "=" * 70)
    print("ALL QUERY ENDPOINT TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
