
from unittest.mock import patch

import pytest

from langchain_core.documents import Document

from google.genai.errors import (
    ClientError,
    ServerError,
)

from app.graph.edges import MAX_REWRITES

from app.rag.prompt import NOT_FOUND_MESSAGE


QUESTION = "How does TCP slow start work?"


def make_documents():

    return [
        Document(
            page_content=(
                "TCP slow start increases "
                "the congestion window."
            ),
            metadata={
                "source": "networking.pdf",
                "start_page": 1,
                "end_page": 3,
                "chunk_index": 0,
                "type": "pdf",
            },
        )
    ]


def test_baseline_query(client):

    result = {
        "answer": "TCP increases its congestion window.",
        "answered": True,
        "documents": make_documents(),
    }

    with patch(
        "app.api.routes.query.answer_question",
        return_value=result,
    ):

        response = client.post(
            "/query/baseline",
            json={"question": QUESTION},
        )

    assert response.status_code == 200

    data = response.json()

    assert data["answered"] is True

    assert data["pipeline"] == "baseline"

    assert data["rewrite_count"] == 0

    assert len(data["sources"]) == 1


@pytest.mark.parametrize(
    "rewrite_count",
    [0, 1, 2],
)
def test_corrective_query(
    client,
    rewrite_count,
):

    result = {
        "answer": "TCP increases its congestion window.",
        "answered": True,
        "rewrite_count": rewrite_count,
        "relevant_documents": make_documents(),
    }

    with patch(
        "app.api.routes.query.answer_question_corrective",
        return_value=result,
    ):

        response = client.post(
            "/query/corrective",
            json={"question": QUESTION},
        )

    assert response.status_code == 200

    data = response.json()

    assert data["answered"] is True

    assert data["pipeline"] == "corrective"

    assert data["rewrite_count"] == rewrite_count

    assert len(data["sources"]) == 1


def test_baseline_fallback(client):

    result = {
        "answer": NOT_FOUND_MESSAGE,
        "answered": False,
        "documents": [],
    }

    with patch(
        "app.api.routes.query.answer_question",
        return_value=result,
    ):

        response = client.post(
            "/query/baseline",
            json={"question": QUESTION},
        )

    assert response.status_code == 200

    assert response.json()["answered"] is False

    assert response.json()["sources"] == []


def test_corrective_fallback(client):

    result = {
        "answer": NOT_FOUND_MESSAGE,
        "answered": False,
        "rewrite_count": MAX_REWRITES,
        "relevant_documents": [],
    }

    with patch(
        "app.api.routes.query.answer_question_corrective",
        return_value=result,
    ):

        response = client.post(
            "/query/corrective",
            json={"question": QUESTION},
        )

    assert response.status_code == 200

    data = response.json()

    assert data["answered"] is False

    assert data["rewrite_count"] == MAX_REWRITES

    assert data["sources"] == []


@pytest.mark.parametrize(
    "endpoint",
    [
        "/query/baseline",
        "/query/corrective",
    ],
)
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": None},
        {"question": 123},
        {"question": True},
        {"question": []},
        {"question": "a" * 2001},
    ],
)
def test_invalid_questions(
    client,
    endpoint,
    payload,
):

    response = client.post(
        endpoint,
        json=payload,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "endpoint,target",
    [
        (
            "/query/baseline",
            "app.api.routes.query.answer_question",
        ),
        (
            "/query/corrective",
            "app.api.routes.query.answer_question_corrective",
        ),
    ],
)
def test_pipeline_failure(
    client,
    endpoint,
    target,
):

    with patch(
        target,
        side_effect=RuntimeError(
            "Private internal information."
        ),
    ):

        response = client.post(
            endpoint,
            json={"question": QUESTION},
        )

    assert response.status_code == 500

    assert "Private internal information" not in (
        response.text
    )


@pytest.mark.parametrize(
    "endpoint,target",
    [
        (
            "/query/baseline",
            "app.api.routes.query.answer_question",
        ),
        (
            "/query/corrective",
            "app.api.routes.query.answer_question_corrective",
        ),
    ],
)
@pytest.mark.parametrize(
    "provider_code,expected_status",
    [
        (429, 429),
        (500, 503),
        (503, 503),
        (504, 504),
        (403, 502),
    ],
)
def test_provider_errors(
    client,
    endpoint,
    target,
    provider_code,
    expected_status,
):

    error_class = (
        ClientError
        if provider_code < 500
        else ServerError
    )

    provider_error = error_class(
        provider_code,
        {
            "error": {
                "code": provider_code,
                "message": "Simulated provider error",
                "status": "TEST_ERROR",
            }
        },
    )

    with patch(
        target,
        side_effect=provider_error,
    ):

        response = client.post(
            endpoint,
            json={"question": QUESTION},
        )

    assert (
        response.status_code == expected_status
    ), response.text

    assert "Simulated provider error" not in (
        response.text
    )


@pytest.mark.parametrize(
    "endpoint",
    [
        "/query/baseline",
        "/query/corrective",
    ],
)
def test_query_not_ready(
    client,
    app,
    endpoint,
):

    app.state.ready = False

    response = client.post(
        endpoint,
        json={"question": QUESTION},
    )

    assert response.status_code == 503
