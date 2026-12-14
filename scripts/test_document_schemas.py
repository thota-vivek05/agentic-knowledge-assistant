
from app.api.schemas.documents import (
    DocumentUploadResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentDeleteResponse,
)

from scripts.test_query_schemas import (
    expect_validation_error,
)


def make_upload_data() -> dict:
    return {
        "source": "congestion_control.pdf",
        "document_type": "pdf",
        "pages_processed": 45,
        "chunks_created": 11,
        "chunks_indexed": 11,
        "execution_time_ms": 1500.0,
    }


def make_document_data() -> dict:
    return {
        "source": "congestion_control.pdf",
        "document_type": "pdf",
        "chunk_count": 11,
    }


def make_document_list_data() -> dict:
    return {
        "total_documents": 2,
        "total_chunks": 30,
        "documents": [
            {
                "source": "congestion_control.pdf",
                "document_type": "pdf",
                "chunk_count": 11,
            },
            {
                "source": "Operating System!.pdf",
                "document_type": "pdf",
                "chunk_count": 19,
            },
        ],
    }


def test_upload_response() -> None:
    print("\nTEST 1: DOCUMENT UPLOAD RESPONSE")
    print("-" * 70)

    # Valid PDF upload
    response = DocumentUploadResponse(
        **make_upload_data()
    )

    assert response.source == "congestion_control.pdf"
    assert response.document_type == "pdf"
    assert response.status == "indexed"
    assert response.pages_processed == 45
    assert response.chunks_created == 11
    assert response.chunks_indexed == 11

    print("PASS: Valid PDF upload response accepted.")

    # Valid image upload
    response = DocumentUploadResponse(
        source="notes.png",
        document_type="image",
        pages_processed=1,
        chunks_created=1,
        chunks_indexed=1,
        execution_time_ms=500.0,
    )

    assert response.document_type == "image"
    assert response.pages_processed == 1

    print("PASS: Valid image upload response accepted.")

    # Invalid individual fields
    invalid_fields = [
        ("source", ""),
        ("document_type", "docx"),
        ("status", "failed"),
        ("pages_processed", 0),
        ("pages_processed", -1),
        ("chunks_created", 0),
        ("chunks_created", -1),
        ("chunks_indexed", 0),
        ("chunks_indexed", -1),
        ("execution_time_ms", -100),
        ("execution_time_ms", float("inf")),
        ("execution_time_ms", float("-inf")),
        ("execution_time_ms", float("nan")),
    ]

    for field, value in invalid_fields:
        data = make_upload_data()
        data[field] = value

        expect_validation_error(
            DocumentUploadResponse,
            **data,
        )

        print(
            f"PASS: Invalid {field} rejected: {value!r}"
        )

    # Partial indexing
    data = make_upload_data()
    data["chunks_indexed"] = 8

    expect_validation_error(
        DocumentUploadResponse,
        **data,
    )

    print("PASS: Partial indexing rejected.")

    # More indexed chunks than created chunks
    data = make_upload_data()
    data["chunks_indexed"] = 15

    expect_validation_error(
        DocumentUploadResponse,
        **data,
    )

    print("PASS: Excess indexed chunks rejected.")

    # Missing required field
    data = make_upload_data()
    del data["source"]

    expect_validation_error(
        DocumentUploadResponse,
        **data,
    )

    print("PASS: Missing required field rejected.")


def test_document_info() -> None:
    print("\nTEST 2: DOCUMENT INFORMATION")
    print("-" * 70)

    document = DocumentInfo(
        **make_document_data()
    )

    assert document.source == "congestion_control.pdf"
    assert document.document_type == "pdf"
    assert document.chunk_count == 11

    print("PASS: Valid document information accepted.")

    document = DocumentInfo(
        source="notes.jpg",
        document_type="image",
        chunk_count=1,
    )

    assert document.document_type == "image"

    print("PASS: Image document information accepted.")

    invalid_fields = [
        ("source", ""),
        ("document_type", "unknown"),
        ("chunk_count", 0),
        ("chunk_count", -1),
    ]

    for field, value in invalid_fields:
        data = make_document_data()
        data[field] = value

        expect_validation_error(
            DocumentInfo,
            **data,
        )

        print(
            f"PASS: Invalid {field} rejected: {value!r}"
        )


def test_document_list() -> None:
    print("\nTEST 3: DOCUMENT LIST RESPONSE")
    print("-" * 70)

    # Valid populated knowledge base
    response = DocumentListResponse(
        **make_document_list_data()
    )

    assert response.total_documents == 2
    assert response.total_chunks == 30
    assert len(response.documents) == 2

    print("PASS: Valid document list accepted.")

    # Nested model conversion
    assert isinstance(
        response.documents[0],
        DocumentInfo,
    )

    print("PASS: Nested document models created correctly.")

    # Empty knowledge base
    response = DocumentListResponse(
        total_documents=0,
        total_chunks=0,
    )

    assert response.total_documents == 0
    assert response.total_chunks == 0
    assert response.documents == []

    print("PASS: Empty knowledge base accepted.")

    # Incorrect document count
    data = make_document_list_data()
    data["total_documents"] = 3

    expect_validation_error(
        DocumentListResponse,
        **data,
    )

    print("PASS: Incorrect document count rejected.")

    # Incorrect total chunk count
    data = make_document_list_data()
    data["total_chunks"] = 100

    expect_validation_error(
        DocumentListResponse,
        **data,
    )

    print("PASS: Incorrect total chunk count rejected.")

    # Duplicate sources
    data = make_document_list_data()

    data["documents"][1]["source"] = (
        data["documents"][0]["source"]
    )

    expect_validation_error(
        DocumentListResponse,
        **data,
    )

    print("PASS: Duplicate document sources rejected.")

    # Negative document count
    data = make_document_list_data()
    data["total_documents"] = -1

    expect_validation_error(
        DocumentListResponse,
        **data,
    )

    print("PASS: Negative document count rejected.")

    # Negative chunk count
    data = make_document_list_data()
    data["total_chunks"] = -1

    expect_validation_error(
        DocumentListResponse,
        **data,
    )

    print("PASS: Negative total chunk count rejected.")

    # Empty list with nonzero totals
    expect_validation_error(
        DocumentListResponse,
        total_documents=1,
        total_chunks=10,
        documents=[],
    )

    print("PASS: Inconsistent empty document list rejected.")

    # Independent default lists
    response1 = DocumentListResponse(
        total_documents=0,
        total_chunks=0,
    )

    response2 = DocumentListResponse(
        total_documents=0,
        total_chunks=0,
    )

    assert response1.documents is not response2.documents

    print("PASS: Default document lists are independent.")


def test_delete_response() -> None:
    print("\nTEST 4: DOCUMENT DELETE RESPONSE")
    print("-" * 70)

    response = DocumentDeleteResponse(
        source="congestion_control.pdf",
        chunks_deleted=11,
    )

    assert response.source == "congestion_control.pdf"
    assert response.status == "deleted"
    assert response.chunks_deleted == 11

    print("PASS: Valid deletion response accepted.")

    invalid_fields = [
        ("source", ""),
        ("status", "failed"),
        ("chunks_deleted", 0),
        ("chunks_deleted", -1),
    ]

    for field, value in invalid_fields:
        data = {
            "source": "congestion_control.pdf",
            "chunks_deleted": 11,
        }

        data[field] = value

        expect_validation_error(
            DocumentDeleteResponse,
            **data,
        )

        print(
            f"PASS: Invalid {field} rejected: {value!r}"
        )


def test_serialization() -> None:
    print("\nTEST 5: SERIALIZATION")
    print("-" * 70)

    models = [
        DocumentUploadResponse(
            **make_upload_data()
        ),
        DocumentInfo(
            **make_document_data()
        ),
        DocumentListResponse(
            **make_document_list_data()
        ),
        DocumentDeleteResponse(
            source="congestion_control.pdf",
            chunks_deleted=11,
        ),
    ]

    for model in models:
        model_class = type(model)

        # Dictionary serialization
        model_dict = model.model_dump()

        assert isinstance(model_dict, dict)

        restored_dict = model_class.model_validate(
            model_dict
        )

        assert restored_dict == model

        # JSON serialization
        model_json = model.model_dump_json(indent=4)

        restored_json = model_class.model_validate_json(
            model_json
        )

        assert restored_json == model

        print(
            f"PASS: {model_class.__name__} "
            "dictionary and JSON round-trip."
        )

    print("\nExample document list response:")

    response = DocumentListResponse(
        **make_document_list_data()
    )

    print(response.model_dump_json(indent=4))


def main() -> None:
    print("=" * 70)
    print("DOCUMENT SCHEMA VALIDATION TEST")
    print("=" * 70)

    test_upload_response()
    test_document_info()
    test_document_list()
    test_delete_response()
    test_serialization()

    print("\n" + "=" * 70)
    print("ALL DOCUMENT SCHEMA TESTS PASSED")
    print("=" * 70)

    print("\nValidated:")
    print("  1. Document upload response")
    print("  2. Document information")
    print("  3. Document list and count consistency")
    print("  4. Duplicate source detection")
    print("  5. Document deletion response")
    print("  6. Default list isolation")
    print("  7. Dictionary and JSON serialization")


if __name__ == "__main__":
    main()
