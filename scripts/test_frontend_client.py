
from unittest.mock import Mock, patch

import requests

from frontend.api_client import (
    APIClient,
    APIClientError,
)

from frontend.config import (
    MAX_UPLOAD_SIZE_BYTES,
)


def make_response(
    data,
    status_code=200,
):

    response = Mock()

    response.status_code = status_code

    response.ok = status_code < 400

    response.headers = {
        "X-Request-ID": "test-request-id"
    }

    response.json.return_value = data

    return response


def expect_api_error(
    function,
    expected_status=None,
):

    try:

        function()

    except APIClientError as exc:

        if expected_status is not None:

            assert (
                exc.status_code == expected_status
            )

        return exc

    raise AssertionError(
        "Expected APIClientError."
    )


def test_health(client):

    result = {
        "status": "healthy",
        "ready": True,
    }

    with patch(
        "frontend.api_client.requests.request",
        return_value=make_response(result),
    ) as mock_request:

        response = client.get_health()

        assert response == result

        assert mock_request.call_args.kwargs[
            "method"
        ] == "GET"

        assert mock_request.call_args.kwargs[
            "url"
        ].endswith("/health")

    print("PASS: Health endpoint.")


def test_list_documents(client):

    result = {
        "total_documents": 1,
        "total_chunks": 3,
        "documents": [
            {
                "source": "notes.pdf",
                "document_type": "pdf",
                "chunk_count": 3,
            }
        ],
    }

    with patch(
        "frontend.api_client.requests.request",
        return_value=make_response(result),
    ):

        response = client.list_documents()

        assert response == result

    print("PASS: Document listing.")


def test_upload(client):

    result = {
        "source": "notes.pdf",
        "status": "indexed",
    }

    with patch(
        "frontend.api_client.requests.request",
        return_value=make_response(result),
    ) as mock_request:

        response = client.upload_document(
            filename="notes.pdf",
            content=b"test content",
            content_type="application/pdf",
        )

        assert response == result

        kwargs = mock_request.call_args.kwargs

        assert kwargs["method"] == "POST"

        assert kwargs["url"].endswith(
            "/documents/upload"
        )

        assert kwargs["files"]["file"] == (
            "notes.pdf",
            b"test content",
            "application/pdf",
        )

    print("PASS: Document upload.")


def test_delete(client):

    result = {
        "source": "Computer Networks.pdf",
        "status": "deleted",
        "chunks_deleted": 3,
    }

    with patch(
        "frontend.api_client.requests.request",
        return_value=make_response(result),
    ) as mock_request:

        response = client.delete_document(
            "Computer Networks.pdf"
        )

        assert response == result

        assert mock_request.call_args.kwargs[
            "url"
        ].endswith(
            "/documents/Computer%20Networks.pdf"
        )

        assert mock_request.call_args.kwargs[
            "method"
        ] == "DELETE"

    print("PASS: Document deletion and URL encoding.")


def test_queries(client):

    for pipeline in [
        "baseline",
        "corrective",
    ]:

        result = {
            "answer": "TCP is a transport protocol.",
            "answered": True,
            "pipeline": pipeline,
        }

        with patch(
            "frontend.api_client.requests.request",
            return_value=make_response(result),
        ) as mock_request:

            response = client.query(
                question="  What is TCP?  ",
                pipeline=pipeline,
            )

            assert response == result

            kwargs = mock_request.call_args.kwargs

            assert kwargs["url"].endswith(
                f"/query/{pipeline}"
            )

            assert kwargs["json"] == {
                "question": "What is TCP?"
            }

        print(f"PASS: {pipeline} query.")


def test_invalid_questions(client):

    invalid_questions = [
        "",
        "   ",
        "a" * 2001,
    ]

    with patch(
        "frontend.api_client.requests.request"
    ) as mock_request:

        for question in invalid_questions:

            expect_api_error(
                lambda: client.query(question)
            )

        expect_api_error(
            lambda: client.query(
                "What is TCP?",
                pipeline="invalid",
            )
        )

        mock_request.assert_not_called()

    print("PASS: Local query validation.")


def test_invalid_uploads(client):

    with patch(
        "frontend.api_client.requests.request"
    ) as mock_request:

        expect_api_error(
            lambda: client.upload_document(
                "empty.pdf",
                b"",
            )
        )

        expect_api_error(
            lambda: client.upload_document(
                "",
                b"content",
            )
        )

        expect_api_error(
            lambda: client.upload_document(
                "large.pdf",
                b"x" * (
                    MAX_UPLOAD_SIZE_BYTES + 1
                ),
            )
        )

        mock_request.assert_not_called()

    print("PASS: Local upload validation.")


def test_backend_errors(client):

    for status_code in [
        400,
        404,
        413,
        415,
        422,
        429,
        500,
        502,
        503,
        504,
    ]:

        result = {
            "status_code": status_code,
            "detail": "Simulated backend error.",
            "request_id": "test-request-id",
        }

        with patch(
            "frontend.api_client.requests.request",
            return_value=make_response(
                result,
                status_code,
            ),
        ):

            error = expect_api_error(
                client.get_health,
                expected_status=status_code,
            )

            assert error.request_id == (
                "test-request-id"
            )

            assert error.message == (
                "Simulated backend error."
            )

    print("PASS: Backend HTTP error handling.")


def test_validation_error_details(client):

    result = {
        "detail": "Request validation failed.",
        "validation_errors": [
            {
                "location": [
                    "body",
                    "question",
                ],
                "message": "Invalid question.",
                "type": "value_error",
            }
        ],
    }

    with patch(
        "frontend.api_client.requests.request",
        return_value=make_response(
            result,
            422,
        ),
    ):

        error = expect_api_error(
            client.get_health,
            expected_status=422,
        )

        assert "Invalid question." in (
            error.message
        )

    print("PASS: Structured validation errors.")


def test_connection_failure(client):

    with patch(
        "frontend.api_client.requests.request",
        side_effect=requests.exceptions.ConnectionError,
    ):

        error = expect_api_error(
            client.get_health
        )

        assert "Cannot connect" in error.message

    print("PASS: Connection failure handling.")


def test_timeout(client):

    with patch(
        "frontend.api_client.requests.request",
        side_effect=requests.exceptions.Timeout,
    ):

        error = expect_api_error(
            client.get_health
        )

        assert "timed out" in error.message

    print("PASS: Timeout handling.")


def test_invalid_response(client):

    response = make_response({})

    response.json.side_effect = ValueError(
        "Invalid JSON"
    )

    with patch(
        "frontend.api_client.requests.request",
        return_value=response,
    ):

        error = expect_api_error(
            client.get_health
        )

        assert "invalid response" in (
            error.message
        )

    with patch(
        "frontend.api_client.requests.request",
        return_value=make_response([]),
    ):

        error = expect_api_error(
            client.get_health
        )

        assert "Unexpected" in error.message

    print("PASS: Invalid response handling.")


def test_health_variants(client):

    for method, endpoint in [
        (client.get_root, "/"),
        (client.get_liveness, "/health/live"),
        (client.get_readiness, "/health/ready"),
    ]:

        with patch(
            "frontend.api_client.requests.request",
            return_value=make_response(
                {"status": "ok"}
            ),
        ) as mock_request:

            method()

            assert mock_request.call_args.kwargs[
                "url"
            ] == f"{client.base_url}{endpoint}"

    print("PASS: Root, liveness and readiness.")


def main():

    print("=" * 70)
    print("FRONTEND API CLIENT TEST")
    print("=" * 70)

    client = APIClient(
        base_url="http://localhost:8000"
    )

    tests = [
        test_health,
        test_list_documents,
        test_upload,
        test_delete,
        test_queries,
        test_invalid_questions,
        test_invalid_uploads,
        test_backend_errors,
        test_validation_error_details,
        test_connection_failure,
        test_timeout,
        test_invalid_response,
        test_health_variants,
    ]

    for test in tests:

        test(client)

    print()
    print("=" * 70)
    print("ALL FRONTEND API CLIENT TESTS PASSED")
    print(f"Total test groups: {len(tests)}")
    print("=" * 70)


if __name__ == "__main__":

    main()
