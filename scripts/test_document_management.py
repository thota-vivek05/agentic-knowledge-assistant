
import json

from uuid import uuid4
from urllib.parse import quote
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from langchain_chroma import Chroma

from app.api.routes.documents import router

from app.embeddings.embedder import (
    create_embedding_model,
)

from app.vector_store.chroma import (
    add_chunks,
    get_document_chunk_ids,
)

from scripts.test_document_upload import (
    create_test_pdf,
    upload_pdf,
)


PDF_SOURCE = "Computer Networks.pdf"

IMAGE_SOURCE = "network_diagram.png"

SECOND_PDF_SOURCE = "Operating Systems.pdf"


def make_chunks(
    source: str,
    document_type: str,
    count: int,
) -> list[dict]:

    return [
        {
            "text": (
                f"Sample academic content from "
                f"{source}, chunk {index}. "
                "Computer science study material."
            ),

            "metadata": {
                "source": source,
                "type": document_type,
                "start_page": index + 1,
                "end_page": index + 1,
                "chunk_index": index,
            },
        }

        for index in range(count)
    ]


def delete_source(
    client,
    source: str,
):

    encoded_source = quote(
        source,
        safe="",
    )

    return client.delete(
        f"/documents/{encoded_source}"
    )


def test_empty_knowledge_base(client):

    print("\nTEST 1: EMPTY KNOWLEDGE BASE")
    print("-" * 70)

    response = client.get("/documents")

    assert response.status_code == 200

    assert response.json() == {
        "total_documents": 0,
        "total_chunks": 0,
        "documents": [],
    }

    print("PASS: Empty knowledge base handled.")


def seed_documents(vectorstore):

    chunks = (
        make_chunks(
            PDF_SOURCE,
            "pdf",
            4,
        )
        + make_chunks(
            IMAGE_SOURCE,
            "image",
            2,
        )
        + make_chunks(
            SECOND_PDF_SOURCE,
            "pdf",
            3,
        )
    )

    indexed_ids = add_chunks(
        vectorstore,
        chunks,
    )

    assert len(indexed_ids) == 9

    print("\nSeeded 3 documents and 9 chunks.")


def test_list_documents(client):

    print("\nTEST 2: LIST DOCUMENTS")
    print("-" * 70)

    response = client.get("/documents")

    assert response.status_code == 200

    data = response.json()

    assert data["total_documents"] == 3

    assert data["total_chunks"] == 9

    documents = {
        document["source"]: document
        for document in data["documents"]
    }

    assert documents[PDF_SOURCE] == {
        "source": PDF_SOURCE,
        "document_type": "pdf",
        "chunk_count": 4,
    }

    assert documents[IMAGE_SOURCE] == {
        "source": IMAGE_SOURCE,
        "document_type": "image",
        "chunk_count": 2,
    }

    assert documents[SECOND_PDF_SOURCE] == {
        "source": SECOND_PDF_SOURCE,
        "document_type": "pdf",
        "chunk_count": 3,
    }

    print("PASS: All documents listed.")
    print("PASS: Document types preserved.")
    print("PASS: Chunk counts correct.")

    print("\nKnowledge base response:")

    print(json.dumps(data, indent=4))


def test_document_ordering(client):

    print("\nTEST 3: DOCUMENT ORDERING")
    print("-" * 70)

    response = client.get("/documents")

    assert response.status_code == 200

    sources = [
        document["source"]
        for document in response.json()["documents"]
    ]

    assert sources == sorted(sources)

    print("PASS: Documents sorted by filename.")


def test_delete_document(
    client,
    vectorstore,
):

    print("\nTEST 4: DELETE EXISTING DOCUMENT")
    print("-" * 70)

    response = delete_source(
        client,
        PDF_SOURCE,
    )

    assert response.status_code == 200, response.text

    assert response.json() == {
        "source": PDF_SOURCE,
        "status": "deleted",
        "chunks_deleted": 4,
    }

    remaining_ids = get_document_chunk_ids(
        vectorstore,
        PDF_SOURCE,
    )

    assert remaining_ids == []

    print("PASS: Document deleted.")
    print("PASS: All 4 chunks removed.")
    print("PASS: Filename containing spaces handled.")

    print("\nDelete response:")

    print(json.dumps(response.json(), indent=4))


def test_remaining_documents(
    client,
    vectorstore,
):

    print("\nTEST 5: REMAINING DOCUMENT PRESERVATION")
    print("-" * 70)

    response = client.get("/documents")

    assert response.status_code == 200

    data = response.json()

    assert data["total_documents"] == 2

    assert data["total_chunks"] == 5

    assert len(
        get_document_chunk_ids(
            vectorstore,
            IMAGE_SOURCE,
        )
    ) == 2

    assert len(
        get_document_chunk_ids(
            vectorstore,
            SECOND_PDF_SOURCE,
        )
    ) == 3

    print("PASS: Remaining documents preserved.")
    print("PASS: Knowledge base totals updated.")


def test_retrieval_after_delete(vectorstore):

    print("\nTEST 6: RETRIEVAL AFTER DELETION")
    print("-" * 70)

    documents = vectorstore.similarity_search(
        "Computer science study material",
        k=5,
    )

    assert len(documents) == 5

    assert all(
        document.metadata["source"] != PDF_SOURCE
        for document in documents
    )

    print("PASS: Deleted document is not retrievable.")
    print("PASS: Remaining chunks are retrievable.")


def test_missing_document(client):

    print("\nTEST 7: DELETE MISSING DOCUMENT")
    print("-" * 70)

    response = delete_source(
        client,
        "missing.pdf",
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Document not found."
    )

    print("PASS: Missing document returned HTTP 404.")


def test_repeated_deletion(client):

    print("\nTEST 8: REPEATED DELETION")
    print("-" * 70)

    response = delete_source(
        client,
        PDF_SOURCE,
    )

    assert response.status_code == 404

    print("PASS: Previously deleted document not found.")


def test_invalid_source(client):

    print("\nTEST 9: INVALID SOURCE FILENAME")
    print("-" * 70)

    invalid_sources = [
        "notes.txt",
        "CON.pdf",
        "invalid:name.pdf",
        "invalid*.pdf",
    ]

    for source in invalid_sources:

        response = delete_source(
            client,
            source,
        )

        assert (
            response.status_code == 400
        ), response.text

        print(
            f"PASS: Invalid source rejected: {source}"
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

        response = client.get(
            "/documents"
        )

        assert response.status_code == 503

        response = delete_source(
            client,
            IMAGE_SOURCE,
        )

        assert response.status_code == 503

        print("PASS: Listing unavailable.")
        print("PASS: Deletion unavailable.")

    finally:

        app.state.ready = original_ready


def test_missing_vectorstore(
    client,
    app,
):

    print("\nTEST 11: MISSING VECTOR STORE")
    print("-" * 70)

    original_vectorstore = (
        app.state.vectorstore
    )

    try:

        app.state.vectorstore = None

        response = client.get(
            "/documents"
        )

        assert response.status_code == 503

        response = delete_source(
            client,
            IMAGE_SOURCE,
        )

        assert response.status_code == 503

        print("PASS: Missing vector store detected.")

    finally:

        app.state.vectorstore = (
            original_vectorstore
        )


def test_internal_failures(client):

    print("\nTEST 12: INTERNAL FAILURE HANDLING")
    print("-" * 70)

    with patch(
        "app.api.routes.documents.list_documents",
        side_effect=RuntimeError(
            "Simulated listing failure."
        ),
    ):

        response = client.get(
            "/documents"
        )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Document listing failed."
    )

    print("PASS: Listing failure handled.")

    with patch(
        "app.api.routes.documents.delete_document",
        side_effect=RuntimeError(
            "Simulated deletion failure."
        ),
    ):

        response = delete_source(
            client,
            IMAGE_SOURCE,
        )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Document deletion failed."
    )

    print("PASS: Deletion failure handled.")


def test_upload_and_list(client):

    print("\nTEST 13: UPLOAD AND LIST INTEGRATION")
    print("-" * 70)

    response = upload_pdf(
        client,
        PDF_SOURCE,
        create_test_pdf(pages=1),
    )

    assert response.status_code == 200, response.text

    uploaded_chunks = response.json()[
        "chunks_indexed"
    ]

    response = client.get(
        "/documents"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_documents"] == 3

    assert data["total_chunks"] == (
        5 + uploaded_chunks
    )

    uploaded_document = next(
        document
        for document in data["documents"]
        if document["source"] == PDF_SOURCE
    )

    assert (
        uploaded_document["chunk_count"]
        == uploaded_chunks
    )

    print("PASS: Deleted document uploaded again.")
    print("PASS: Uploaded document appears in listing.")
    print("PASS: Chunk counts updated.")


def test_delete_all_documents(client):

    print("\nTEST 14: DELETE ALL TEST DOCUMENTS")
    print("-" * 70)

    for source in [
        PDF_SOURCE,
        IMAGE_SOURCE,
        SECOND_PDF_SOURCE,
    ]:

        response = delete_source(
            client,
            source,
        )

        assert response.status_code == 200

        print(f"PASS: Deleted {source}")

    response = client.get(
        "/documents"
    )

    assert response.status_code == 200

    assert response.json() == {
        "total_documents": 0,
        "total_chunks": 0,
        "documents": [],
    }

    print("PASS: Knowledge base is empty.")


def test_openapi(client):

    print("\nTEST 15: OPENAPI REGISTRATION")
    print("-" * 70)

    response = client.get(
        "/openapi.json"
    )

    assert response.status_code == 200

    paths = response.json()["paths"]

    expected_routes = [
        ("/documents/upload", "post"),
        ("/documents", "get"),
        ("/documents/{source}", "delete"),
    ]

    for path, method in expected_routes:

        assert path in paths

        assert method in paths[path]

        print(
            f"PASS: {method.upper()} {path} registered."
        )

    delete_responses = paths[
        "/documents/{source}"
    ]["delete"]["responses"]

    assert "400" in delete_responses
    assert "404" in delete_responses
    assert "500" in delete_responses
    assert "503" in delete_responses


def main():

    print("=" * 70)
    print("DOCUMENT MANAGEMENT INTEGRATION TEST")
    print("=" * 70)

    print("\nInitializing isolated test vector store...")

    embedding_model = create_embedding_model()

    vectorstore = Chroma(
        collection_name=(
            f"test_management_{uuid4().hex}"
        ),
        embedding_function=embedding_model,
    )

    test_app = FastAPI()

    test_app.include_router(router)

    test_app.state.vectorstore = vectorstore

    test_app.state.ready = True

    try:

        with TestClient(test_app) as client:

            test_empty_knowledge_base(client)

            seed_documents(vectorstore)

            test_list_documents(client)

            test_document_ordering(client)

            test_delete_document(
                client,
                vectorstore,
            )

            test_remaining_documents(
                client,
                vectorstore,
            )

            test_retrieval_after_delete(
                vectorstore
            )

            test_missing_document(client)

            test_repeated_deletion(client)

            test_invalid_source(client)

            test_application_not_ready(
                client,
                test_app,
            )

            test_missing_vectorstore(
                client,
                test_app,
            )

            test_internal_failures(client)

            test_upload_and_list(client)

            test_delete_all_documents(client)

            test_openapi(client)

    finally:

        vectorstore.delete_collection()

        print("\nTest collection deleted.")

    print("\n" + "=" * 70)
    print("ALL DOCUMENT MANAGEMENT TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
