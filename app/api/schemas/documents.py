
from typing import Literal, Self

from pydantic import (
    BaseModel,
    Field,
    model_validator,
)


DocumentType = Literal["pdf", "image"]


class DocumentUploadResponse(BaseModel):
    """
    Response returned after successfully processing
    and indexing an uploaded document.
    """

    source: str = Field(
        ...,
        min_length=1,
        description="Original document filename.",
    )

    document_type: DocumentType

    status: Literal["indexed"] = "indexed"

    pages_processed: int = Field(
        ...,
        ge=1,
        description="Number of pages or images processed.",
    )

    chunks_created: int = Field(
        ...,
        ge=1,
        description="Number of chunks created during ingestion.",
    )

    chunks_indexed: int = Field(
        ...,
        ge=1,
        description="Number of chunks successfully indexed.",
    )

    execution_time_ms: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        description="Total ingestion time in milliseconds.",
    )

    @model_validator(mode="after")
    def validate_indexing(self) -> Self:
        if self.chunks_indexed != self.chunks_created:
            raise ValueError(
                "All created chunks must be indexed "
                "for successful ingestion."
            )

        return self


class DocumentInfo(BaseModel):
    """
    Metadata describing an indexed document.
    """

    source: str = Field(
        ...,
        min_length=1,
    )

    document_type: DocumentType

    chunk_count: int = Field(
        ...,
        ge=1,
    )


class DocumentListResponse(BaseModel):
    """
    Response containing all indexed documents.
    """

    total_documents: int = Field(
        ...,
        ge=0,
    )

    total_chunks: int = Field(
        ...,
        ge=0,
    )

    documents: list[DocumentInfo] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_totals(self) -> Self:
        if self.total_documents != len(self.documents):
            raise ValueError(
                "Total documents must match the "
                "number of documents in the list."
            )

        expected_chunks = sum(
            document.chunk_count
            for document in self.documents
        )

        if self.total_chunks != expected_chunks:
            raise ValueError(
                "Total chunks must match the sum "
                "of individual document chunk counts."
            )

        sources = [
            document.source
            for document in self.documents
        ]

        if len(sources) != len(set(sources)):
            raise ValueError(
                "Duplicate document sources are not allowed."
            )

        return self


class DocumentDeleteResponse(BaseModel):
    """
    Response returned after deleting an indexed document.
    """

    source: str = Field(
        ...,
        min_length=1,
    )

    status: Literal["deleted"] = "deleted"

    chunks_deleted: int = Field(
        ...,
        ge=1,
    )
