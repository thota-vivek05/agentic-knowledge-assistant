
import pytest

from pydantic import ValidationError

from app.api.schemas.query import (
    SourceReference,
    QueryResponse,
)

from app.api.schemas.documents import (
    DocumentUploadResponse,
    DocumentListResponse,
)


def make_source():

    return {
        "source": "notes.pdf",
        "start_page": 1,
        "end_page": 3,
        "chunk_index": 0,
    }


def make_query_response():

    return {
        "question": "What is TCP?",
        "answer": "TCP is a transport protocol.",
        "answered": True,
        "pipeline": "baseline",
        "rewrite_count": 0,
        "sources": [make_source()],
        "execution_time_ms": 100.0,
    }


def make_document():

    return {
        "source": "notes.pdf",
        "document_type": "pdf",
        "chunk_count": 3,
    }


def test_invalid_page_range():

    source = make_source()

    source["start_page"] = 5
    source["end_page"] = 2

    with pytest.raises(ValidationError):

        SourceReference(**source)


def test_baseline_with_rewrites():

    response = make_query_response()

    response["rewrite_count"] = 1

    with pytest.raises(ValidationError):

        QueryResponse(**response)


def test_unanswered_with_sources():

    response = make_query_response()

    response["answered"] = False

    with pytest.raises(ValidationError):

        QueryResponse(**response)


def test_answered_without_sources():

    response = make_query_response()

    response["sources"] = []

    with pytest.raises(ValidationError):

        QueryResponse(**response)


def test_incomplete_indexing():

    with pytest.raises(ValidationError):

        DocumentUploadResponse(
            source="notes.pdf",
            document_type="pdf",
            pages_processed=5,
            chunks_created=3,
            chunks_indexed=2,
            execution_time_ms=100.0,
        )


def test_incorrect_document_total():

    with pytest.raises(ValidationError):

        DocumentListResponse(
            total_documents=2,
            total_chunks=3,
            documents=[make_document()],
        )


def test_incorrect_chunk_total():

    with pytest.raises(ValidationError):

        DocumentListResponse(
            total_documents=1,
            total_chunks=5,
            documents=[make_document()],
        )


def test_duplicate_document_sources():

    with pytest.raises(ValidationError):

        DocumentListResponse(
            total_documents=2,
            total_chunks=6,
            documents=[
                make_document(),
                make_document(),
            ],
        )
