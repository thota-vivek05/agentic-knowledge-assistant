
import json

from io import BytesIO
from uuid import uuid4
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from langchain_chroma import Chroma

from reportlab.pdfgen import canvas

from app.api.routes.documents import router

from app.embeddings.embedder import (
    create_embedding_model,
)

from app.ingestion.service import (
    MAX_UPLOAD_SIZE,
)


SOURCE = "test_networking.pdf"


def create_test_pdf(
    pages: int = 1,
) -> bytes:

    buffer = BytesIO()

    pdf = canvas.Canvas(buffer)

    for page_number in range(pages):

        text = pdf.beginText(50, 780)

        text.textLine(
            f"Computer Networks - Page {page_number + 1}"
        )

        for line_number in range(25):

            text.textLine(
                f"{page_number + 1}.{line_number + 1}: "
                "TCP uses congestion control "
                "to manage network traffic."
            )

        pdf.drawText(text)

        pdf.showPage()

    pdf.save()

    return buffer.getvalue()


def upload_pdf(
    client,
    filename: str,
    content: bytes,
):

    return client.post(
        "/documents/upload",
        files={
            "file": (
                filename,
                content,
                "application/pdf",
            )
        },
    )


def test_valid_upload(
    client,
    vectorstore,
):

    print("\nTEST 1: VALID PDF UPLOAD")
    print("-" * 70)

    pdf_content = create_test_pdf(
        pages=4
    )

    response = upload_pdf(
        client,
        SOURCE,
        pdf_content,
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["source"] == SOURCE

    assert data["document_type"] == "pdf"

    assert data["status"] == "indexed"

    assert data["pages_processed"] == 4

    assert data["chunks_created"] > 0

    assert (
        data["chunks_created"]
        == data["chunks_indexed"]
    )

    assert data["execution_time_ms"] >= 0

    stored = vectorstore.get(
        where={"source": SOURCE},
        include=["metadatas"],
    )

    assert (
        len(stored["ids"])
        == data["chunks_indexed"]
    )

    assert all(
        metadata["source"] == SOURCE
        for metadata in stored["metadatas"]
    )

    print("PASS: PDF uploaded successfully.")
    print("PASS: Document text extracted.")
    print("PASS: Chunks created and indexed.")
    print("PASS: Source metadata preserved.")

    print("\nUpload response:")
    print(json.dumps(data, indent=4))

    return data["chunks_indexed"]


def test_duplicate_upload(
    client,
    vectorstore,
    original_count,
):

    print("\nTEST 2: DUPLICATE DOCUMENT UPLOAD")
    print("-" * 70)

    response = upload_pdf(
        client,
        SOURCE,
        create_test_pdf(pages=4),
    )

    assert response.status_code == 200, response.text

    data = response.json()

    stored = vectorstore.get(
        where={"source": SOURCE},
        include=[],
    )

    assert data["chunks_indexed"] == original_count

    assert len(stored["ids"]) == original_count

    print("PASS: Existing document reindexed.")
    print("PASS: No duplicate chunks created.")


def test_document_replacement(
    client,
    vectorstore,
    original_count,
):

    print("\nTEST 3: DOCUMENT REPLACEMENT")
    print("-" * 70)

    response = upload_pdf(
        client,
        SOURCE,
        create_test_pdf(pages=1),
    )

    assert response.status_code == 200, response.text

    data = response.json()

    new_count = data["chunks_indexed"]

    assert new_count < original_count

    stored = vectorstore.get(
        where={"source": SOURCE},
        include=[],
    )

    assert len(stored["ids"]) == new_count

    expected_ids = {
        f"{SOURCE}::chunk_{index}"
        for index in range(new_count)
    }

    assert set(stored["ids"]) == expected_ids

    print("PASS: Shorter document indexed.")
    print("PASS: Stale chunks removed.")

    print(f"Original chunks: {original_count}")
    print(f"Updated chunks:  {new_count}")


def test_unsupported_file(client):

    print("\nTEST 4: UNSUPPORTED FILE TYPE")
    print("-" * 70)

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "notes.txt",
                b"Some text content.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 415, response.text

    print("PASS: Unsupported file rejected.")
    print(response.json())


def test_empty_file(client):

    print("\nTEST 5: EMPTY FILE")
    print("-" * 70)

    response = upload_pdf(
        client,
        "empty.pdf",
        b"",
    )

    assert response.status_code == 422, response.text

    print("PASS: Empty file rejected.")
    print(response.json())


def test_invalid_pdf(client):

    print("\nTEST 6: INVALID PDF CONTENT")
    print("-" * 70)

    response = upload_pdf(
        client,
        "invalid.pdf",
        b"This is not a PDF document.",
    )

    assert response.status_code == 400, response.text

    print("PASS: Invalid PDF rejected.")
    print(response.json())


def test_invalid_image(client):

    print("\nTEST 7: INVALID IMAGE CONTENT")
    print("-" * 70)

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "invalid.png",
                b"This is not an image.",
                "image/png",
            )
        },
    )

    assert response.status_code == 400, response.text

    print("PASS: Invalid image rejected.")
    print(response.json())


def test_upload_size_limit(client):

    print("\nTEST 8: UPLOAD SIZE LIMIT")
    print("-" * 70)

    # Temporarily reduce limit to 1 KiB.
    # Avoid allocating a 50 MiB test file.

    with patch(
        "app.ingestion.service.MAX_UPLOAD_SIZE",
        1024,
    ):

        response = upload_pdf(
            client,
            "large.pdf",
            b"x" * 1025,
        )

    assert response.status_code == 413, response.text

    print("PASS: Oversized upload rejected.")

    print(
        "Configured production limit: "
        f"{MAX_UPLOAD_SIZE / (1024 * 1024):.0f} MiB"
    )


def test_invalid_filename(client):

    print("\nTEST 9: INVALID FILENAME")
    print("-" * 70)

    response = upload_pdf(
        client,
        "../unsafe.pdf",
        create_test_pdf(),
    )

    assert response.status_code == 400, response.text

    print("PASS: Unsafe filename rejected.")


def test_missing_file(client):

    print("\nTEST 10: MISSING FILE")
    print("-" * 70)

    response = client.post(
        "/documents/upload"
    )

    assert response.status_code == 422

    print("PASS: Missing upload rejected.")


def test_application_not_ready(
    client,
    app,
):

    print("\nTEST 11: APPLICATION NOT READY")
    print("-" * 70)

    original_ready = app.state.ready

    try:

        app.state.ready = False

        response = upload_pdf(
            client,
            "unavailable.pdf",
            create_test_pdf(),
        )

        assert response.status_code == 503

        print("PASS: Unavailable application detected.")

    finally:

        app.state.ready = original_ready


def test_failed_upload_preserves_data(
    client,
    vectorstore,
):

    print("\nTEST 12: EXISTING DOCUMENT PRESERVATION")
    print("-" * 70)

    before = vectorstore.get(
        where={"source": SOURCE},
        include=["documents", "metadatas"],
    )

    response = upload_pdf(
        client,
        SOURCE,
        b"Invalid replacement document.",
    )

    assert response.status_code == 400

    after = vectorstore.get(
        where={"source": SOURCE},
        include=["documents", "metadatas"],
    )

    assert before["ids"] == after["ids"]

    assert before["documents"] == after["documents"]

    assert before["metadatas"] == after["metadatas"]

    print("PASS: Invalid replacement rejected.")
    print("PASS: Existing document preserved.")


def test_retrieval(vectorstore):

    print("\nTEST 13: RETRIEVAL AFTER UPLOAD")
    print("-" * 70)

    documents = vectorstore.similarity_search(
        "How does TCP manage network congestion?",
        k=1,
    )

    assert len(documents) == 1

    assert (
        documents[0].metadata["source"]
        == SOURCE
    )

    assert (
        "congestion control"
        in documents[0].page_content.lower()
    )

    print("PASS: Uploaded document is retrievable.")

    print("\nRetrieved metadata:")
    print(documents[0].metadata)

    print("\nRetrieved text preview:")
    print(documents[0].page_content[:300])


def main():

    print("=" * 70)
    print("DOCUMENT UPLOAD INTEGRATION TEST")
    print("=" * 70)

    print("\nInitializing isolated test vector store...")

    embedding_model = create_embedding_model()

    vectorstore = Chroma(
        collection_name=(
            f"test_upload_{uuid4().hex}"
        ),
        embedding_function=embedding_model,
    )

    test_app = FastAPI()

    test_app.include_router(router)

    test_app.state.vectorstore = vectorstore

    test_app.state.ready = True

    try:

        with TestClient(test_app) as client:

            original_count = test_valid_upload(
                client,
                vectorstore,
            )

            test_duplicate_upload(
                client,
                vectorstore,
                original_count,
            )

            test_document_replacement(
                client,
                vectorstore,
                original_count,
            )

            test_unsupported_file(client)

            test_empty_file(client)

            test_invalid_pdf(client)

            test_invalid_image(client)

            test_upload_size_limit(client)

            test_invalid_filename(client)

            test_missing_file(client)

            test_application_not_ready(
                client,
                test_app,
            )

            test_failed_upload_preserves_data(
                client,
                vectorstore,
            )

            test_retrieval(vectorstore)

    finally:

        vectorstore.delete_collection()

        print("\nTest collection deleted.")

    print("\n" + "=" * 70)
    print("ALL DOCUMENT UPLOAD TESTS PASSED")
    print("=" * 70)

    print("\nValidated:")
    print("  1. PDF upload and extraction")
    print("  2. Chunk creation and indexing")
    print("  3. Duplicate upload handling")
    print("  4. Stale chunk removal")
    print("  5. File type validation")
    print("  6. File content validation")
    print("  7. Upload size limit")
    print("  8. Filename validation")
    print("  9. Missing file handling")
    print(" 10. Application readiness")
    print(" 11. Existing document preservation")
    print(" 12. Retrieval after upload")


if __name__ == "__main__":
    main()
