
from unittest.mock import patch

import pytest


def test_document_upload(client):

    result = {
        "source": "notes.pdf",
        "document_type": "pdf",
        "status": "indexed",
        "pages_processed": 5,
        "chunks_created": 3,
        "chunks_indexed": 3,
        "execution_time_ms": 100.0,
    }

    with patch(
        "app.api.routes.documents.ingest_document",
        return_value=result,
    ):

        response = client.post(
            "/documents/upload",
            files={
                "file": (
                    "notes.pdf",
                    b"test content",
                    "application/pdf",
                )
            },
        )

    assert response.status_code == 200

    assert response.json() == result


def test_missing_upload(client):

    response = client.post(
        "/documents/upload"
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "filename,content,expected_status",
    [
        ("notes.txt", b"hello", 415),
        ("empty.pdf", b"", 422),
        ("invalid.pdf", b"not a pdf", 400),
        ("../unsafe.pdf", b"test", 400),
        ("invalid.png", b"not an image", 400),
    ],
)
def test_invalid_upload(
    client,
    filename,
    content,
    expected_status,
):

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                filename,
                content,
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == expected_status


def test_list_documents(client):

    documents = [
        {
            "source": "notes.pdf",
            "document_type": "pdf",
            "chunk_count": 3,
        }
    ]

    with patch(
        "app.api.routes.documents.list_documents",
        return_value=documents,
    ):

        response = client.get(
            "/documents"
        )

    assert response.status_code == 200

    data = response.json()

    assert data["total_documents"] == 1

    assert data["total_chunks"] == 3


def test_empty_knowledge_base(client):

    with patch(
        "app.api.routes.documents.list_documents",
        return_value=[],
    ):

        response = client.get(
            "/documents"
        )

    assert response.status_code == 200

    assert response.json() == {
        "total_documents": 0,
        "total_chunks": 0,
        "documents": [],
    }


def test_delete_document(client):

    with patch(
        "app.api.routes.documents.delete_document",
        return_value=3,
    ):

        response = client.delete(
            "/documents/notes.pdf"
        )

    assert response.status_code == 200

    assert response.json() == {
        "source": "notes.pdf",
        "status": "deleted",
        "chunks_deleted": 3,
    }


def test_delete_missing_document(client):

    with patch(
        "app.api.routes.documents.delete_document",
        return_value=0,
    ):

        response = client.delete(
            "/documents/missing.pdf"
        )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Document not found."
    )


def test_invalid_delete_source(client):

    response = client.delete(
        "/documents/notes.txt"
    )

    assert response.status_code == 400


def test_document_listing_failure(client):

    with patch(
        "app.api.routes.documents.list_documents",
        side_effect=RuntimeError(
            "Private database information"
        ),
    ):

        response = client.get(
            "/documents"
        )

    assert response.status_code == 500

    assert "Private database information" not in (
        response.text
    )


def test_documents_not_ready(
    client,
    app,
):

    app.state.ready = False

    response = client.get(
        "/documents"
    )

    assert response.status_code == 503
