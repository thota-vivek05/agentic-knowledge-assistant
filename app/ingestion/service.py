
import logging

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import BinaryIO

from langchain_chroma import Chroma
from pypdf.errors import PdfReadError
from PIL import Image, UnidentifiedImageError

from app.ingestion.processor import (
    process_document,
    SUPPORTED_EXTENSIONS,
)

from app.chunking.splitter import chunk_pages
from app.vector_store.chroma import add_chunks


logger = logging.getLogger(__name__)


MAX_UPLOAD_SIZE = 50 * 1024 * 1024

READ_BLOCK_SIZE = 1024 * 1024

INDEX_LOCK = Lock()


class InvalidDocumentError(ValueError):
    pass


class UnsupportedDocumentError(ValueError):
    pass


class UploadTooLargeError(ValueError):
    pass


class EmptyDocumentError(ValueError):
    pass


def validate_filename(filename: str) -> str:

    if not filename or not filename.strip():
        raise InvalidDocumentError(
            "Filename must not be empty."
        )

    filename = filename.strip()

    invalid_characters = '<>:"/\\|?*'

    if (
        filename in {".", ".."}
        or any(
            char in invalid_characters
            or ord(char) < 32
            for char in filename
        )
        or filename.endswith((".", " "))
        or len(filename) > 240
    ):
        raise InvalidDocumentError(
            "Invalid document filename."
        )

    path = Path(filename)

    reserved_names = {
        "CON", "PRN", "AUX", "NUL",
        *{f"COM{i}" for i in range(1, 10)},
        *{f"LPT{i}" for i in range(1, 10)},
    }

    if filename.split(".")[0].upper() in reserved_names:
        raise InvalidDocumentError(
            "Reserved filename is not allowed."
        )

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"Unsupported file type: {extension}"
        )

    return filename


def save_uploaded_file(
    file: BinaryIO,
    destination: Path,
) -> int:

    total_bytes = 0

    file.seek(0)

    with destination.open("wb") as output:

        while True:

            block = file.read(READ_BLOCK_SIZE)

            if not block:
                break

            total_bytes += len(block)

            if total_bytes > MAX_UPLOAD_SIZE:
                raise UploadTooLargeError(
                    "File exceeds the maximum upload "
                    "size of 50 MiB."
                )

            output.write(block)

    if total_bytes == 0:
        raise EmptyDocumentError(
            "Uploaded file is empty."
        )

    return total_bytes


def validate_file_content(
    file_path: Path,
) -> None:

    extension = file_path.suffix.lower()

    if extension == ".pdf":

        with file_path.open("rb") as file:
            header = file.read(1024)

        if b"%PDF-" not in header:
            raise InvalidDocumentError(
                "Uploaded file is not a valid PDF."
            )

        return

    expected_formats = {
        ".png": "PNG",
        ".jpg": "JPEG",
        ".jpeg": "JPEG",
    }

    try:

        with Image.open(file_path) as image:

            if image.format != expected_formats[extension]:
                raise InvalidDocumentError(
                    "Image content does not match "
                    "the file extension."
                )

            image.verify()

    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
    ) as exc:

        raise InvalidDocumentError(
            "Uploaded image is invalid or corrupted."
        ) from exc


def ingest_document(
    file: BinaryIO,
    filename: str,
    vectorstore: Chroma,
) -> dict:

    start = perf_counter()

    source = validate_filename(filename)

    extension = Path(source).suffix.lower()

    document_type = (
        "pdf" if extension == ".pdf" else "image"
    )

    logger.info(
        "Starting document ingestion: %s",
        source,
    )

    # -----------------------------------------------------
    # 1. Save uploaded document temporarily
    # -----------------------------------------------------

    with TemporaryDirectory(
        prefix="rag_upload_"
    ) as temporary_directory:

        file_path = (
            Path(temporary_directory) / source
        )

        file_size = save_uploaded_file(
            file,
            file_path,
        )

        logger.info(
            "Temporary document saved: %s (%d bytes)",
            source,
            file_size,
        )

        # -------------------------------------------------
        # 2. Validate actual file content
        # -------------------------------------------------

        validate_file_content(file_path)

        # -------------------------------------------------
        # 3. Extract document text
        # -------------------------------------------------

        try:

            pages = process_document(
                str(file_path)
            )

        except PdfReadError as exc:

            raise InvalidDocumentError(
                "PDF is corrupted, encrypted, "
                "or cannot be read."
            ) from exc

        if not pages:
            raise EmptyDocumentError(
                "No pages could be extracted "
                "from the document."
            )

        # Preserve consistent source metadata
        for page in pages:

            page["metadata"]["source"] = source

            page["metadata"]["type"] = document_type

        pages_processed = len(pages)

        if not any(
            page["text"].strip()
            for page in pages
        ):
            raise EmptyDocumentError(
                "No extractable text was found "
                "in the document."
            )

        logger.info(
            "Extracted %d page(s) from %s",
            pages_processed,
            source,
        )

        # -------------------------------------------------
        # 4. Create chunks
        # -------------------------------------------------

        chunks = chunk_pages(pages)

        if not chunks:
            raise EmptyDocumentError(
                "No indexable chunks could be created."
            )

        logger.info(
            "Created %d chunks from %s",
            len(chunks),
            source,
        )

        # -------------------------------------------------
        # 5. Index chunks in ChromaDB
        # -------------------------------------------------

        with INDEX_LOCK:

            indexed_ids = add_chunks(
                vectorstore,
                chunks,
            )

        if len(indexed_ids) != len(chunks):
            raise RuntimeError(
                "Not all document chunks were indexed."
            )

        logger.info(
            "Indexed %d chunks from %s",
            len(indexed_ids),
            source,
        )

    # Temporary directory automatically removed

    execution_time_ms = (
        perf_counter() - start
    ) * 1000

    logger.info(
        "Document ingestion completed: %s (%.2f ms)",
        source,
        execution_time_ms,
    )

    return {
        "source": source,
        "document_type": document_type,
        "status": "indexed",
        "pages_processed": pages_processed,
        "chunks_created": len(chunks),
        "chunks_indexed": len(indexed_ids),
        "execution_time_ms": execution_time_ms,
    }
