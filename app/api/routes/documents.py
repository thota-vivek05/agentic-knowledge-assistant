from app.api.schemas.errors import ErrorResponse
import logging

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)

from langchain_chroma import Chroma

from app.api.schemas.documents import (
    DocumentUploadResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentDeleteResponse,
)

from app.ingestion.service import (
    ingest_document,
    validate_filename,
    InvalidDocumentError,
    UnsupportedDocumentError,
    UploadTooLargeError,
    EmptyDocumentError,
    INDEX_LOCK,
)

from app.vector_store.chroma import (
    list_documents,
    delete_document,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


def get_ready_vectorstore(
    request: Request,
) -> Chroma:

    vectorstore = getattr(
        request.app.state,
        "vectorstore",
        None,
    )

    ready = getattr(
        request.app.state,
        "ready",
        False,
    )

    if not ready or vectorstore is None:

        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail="Application is not ready.",
        )

    return vectorstore


# =========================================================
# DOCUMENT UPLOAD
# =========================================================


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Invalid document.",
        },
        413: {
            "model": ErrorResponse,
            "description": "File exceeds upload limit.",
        },
        415: {
            "model": ErrorResponse,
            "description": "Unsupported document type.",
        },
        422: {
            "model": ErrorResponse,
            "description": "Invalid request or empty document.",
        },
        500: {
            "model": ErrorResponse,
            "description": "Document ingestion failed.",
        },
        503: {
            "model": ErrorResponse,
            "description": "Application is not ready.",
        },
    },
)
def upload_document(
    request: Request,
    file: UploadFile = File(...),
) -> DocumentUploadResponse:

    try:

        vectorstore = get_ready_vectorstore(
            request
        )

        result = ingest_document(
            file=file.file,
            filename=file.filename or "",
            vectorstore=vectorstore,
        )

        return DocumentUploadResponse(
            **result
        )

    except UnsupportedDocumentError as exc:

        raise HTTPException(
            status_code=415,
            detail=str(exc),
        ) from exc

    except UploadTooLargeError as exc:

        raise HTTPException(
            status_code=413,
            detail=str(exc),
        ) from exc

    except InvalidDocumentError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except EmptyDocumentError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:

        logger.exception(
            "Document ingestion failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed.",
        ) from exc

    finally:

        file.file.close()


# =========================================================
# LIST INDEXED DOCUMENTS
# =========================================================


@router.get(
    "",
    response_model=DocumentListResponse,
    responses={
        500: {
            "model": ErrorResponse,
            "description": "Document listing failed.",
        },
        503: {
            "model": ErrorResponse,
            "description": "Application is not ready.",
        },
    },
)
def get_documents(
    request: Request,
) -> DocumentListResponse:

    vectorstore = get_ready_vectorstore(
        request
    )

    try:

        with INDEX_LOCK:

            stored_documents = list_documents(
                vectorstore
            )

        documents = [
            DocumentInfo(**document)
            for document in stored_documents
        ]

        total_chunks = sum(
            document.chunk_count
            for document in documents
        )

        logger.info(
            "Knowledge base contains %d documents "
            "and %d chunks.",
            len(documents),
            total_chunks,
        )

        return DocumentListResponse(
            total_documents=len(documents),
            total_chunks=total_chunks,
            documents=documents,
        )

    except Exception as exc:

        logger.exception(
            "Document listing failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Document listing failed.",
        ) from exc


# =========================================================
# DELETE INDEXED DOCUMENT
# =========================================================


@router.delete(
    "/{source}",
    response_model=DocumentDeleteResponse,
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Invalid source filename.",
        },
        404: {
            "model": ErrorResponse,
            "description": "Document not found.",
        },
        422: {
            "model": ErrorResponse,
            "description": "Request validation failed.",
        },
        500: {
            "model": ErrorResponse,
            "description": "Document deletion failed.",
        },
        503: {
            "model": ErrorResponse,
            "description": "Application is not ready.",
        },
    },
)
def remove_document(
    source: str,
    request: Request,
) -> DocumentDeleteResponse:

    vectorstore = get_ready_vectorstore(
        request
    )

    try:

        source = validate_filename(
            source
        )

    except (
        InvalidDocumentError,
        UnsupportedDocumentError,
    ) as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    try:

        with INDEX_LOCK:

            chunks_deleted = delete_document(
                vectorstore,
                source,
            )

        if chunks_deleted == 0:

            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

        logger.info(
            "Deleted document %s (%d chunks).",
            source,
            chunks_deleted,
        )

        return DocumentDeleteResponse(
            source=source,
            status="deleted",
            chunks_deleted=chunks_deleted,
        )

    except HTTPException:
        raise

    except Exception as exc:

        logger.exception(
            "Document deletion failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Document deletion failed.",
        ) from exc
