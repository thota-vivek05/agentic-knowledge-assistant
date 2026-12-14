
from uuid import UUID

import pytest


def test_request_id_header(client):

    response = client.get(
        "/health"
    )

    assert response.status_code == 200

    request_id = response.headers[
        "X-Request-ID"
    ]

    UUID(request_id)


def test_unique_request_ids(client):

    first = client.get("/health")

    second = client.get("/health")

    assert (
        first.headers["X-Request-ID"]
        != second.headers["X-Request-ID"]
    )


def test_processing_time_header(client):

    response = client.get(
        "/health"
    )

    execution_time = float(
        response.headers["X-Process-Time-Ms"]
    )

    assert execution_time >= 0


def test_validation_error_response(client):

    response = client.post(
        "/query/baseline",
        json={"question": ""},
    )

    assert response.status_code == 422

    data = response.json()

    assert data["status_code"] == 422

    assert data["detail"] == (
        "Request validation failed."
    )

    assert len(
        data["validation_errors"]
    ) > 0

    assert data["request_id"] == (
        response.headers["X-Request-ID"]
    )


def test_unknown_route(client):

    response = client.get(
        "/unknown-route"
    )

    assert response.status_code == 404

    data = response.json()

    assert data["status_code"] == 404

    assert data["error"] == "Not Found"

    assert data["request_id"] == (
        response.headers["X-Request-ID"]
    )


def test_method_not_allowed(client):

    response = client.post(
        "/health"
    )

    assert response.status_code == 405

    assert "Allow" in response.headers


def test_unhandled_exception(client):

    response = client.get(
        "/test/internal-error"
    )

    assert response.status_code == 500

    data = response.json()

    assert data["status_code"] == 500

    assert data["detail"] == (
        "An internal server error occurred."
    )

    assert "Sensitive internal error information" not in (
        response.text
    )

    assert data["request_id"] == (
        response.headers["X-Request-ID"]
    )


@pytest.mark.parametrize(
    "endpoint",
    [
        "/health",
        "/health/live",
        "/health/ready",
        "/unknown-route",
    ],
)
def test_response_headers(
    client,
    endpoint,
):

    response = client.get(
        endpoint
    )

    assert "X-Request-ID" in response.headers

    assert "X-Process-Time-Ms" in response.headers


def test_invalid_json(client):

    response = client.post(
        "/query/baseline",
        content="{invalid json",
        headers={
            "Content-Type": "application/json"
        },
    )

    assert response.status_code == 422

    assert response.json()["status_code"] == 422


def test_openapi(client):

    response = client.get(
        "/openapi.json"
    )

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/health" in paths

    assert "/documents" in paths

    assert "/documents/upload" in paths

    assert "/documents/{source}" in paths

    assert "/query/baseline" in paths

    assert "/query/corrective" in paths


@pytest.mark.parametrize(
    "path,method,status_code",
    [
        ("/query/baseline", "post", "422"),
        ("/query/baseline", "post", "429"),
        ("/query/corrective", "post", "503"),
        ("/query/corrective", "post", "504"),
        ("/documents/upload", "post", "400"),
        ("/documents/upload", "post", "413"),
        ("/documents/upload", "post", "415"),
        ("/documents/upload", "post", "422"),
        ("/documents", "get", "500"),
        ("/documents/{source}", "delete", "404"),
    ],
)
def test_openapi_error_schema(
    client,
    path,
    method,
    status_code,
):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    error_schema = (
        schema["paths"][path][method]
        ["responses"][status_code]
        ["content"]["application/json"]
        ["schema"]
    )

    assert error_schema["$ref"] == (
        "#/components/schemas/ErrorResponse"
    )
