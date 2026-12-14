
from typing import Literal, Self

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from app.graph.edges import MAX_REWRITES


class QueryRequest(BaseModel):
    """
    Request schema for question-answering endpoints.
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question to answer using indexed documents.",
        examples=["How does TCP slow start work?"],
    )

    @field_validator("question", mode="before")
    @classmethod
    def validate_question(cls, value):
        if not isinstance(value, str):
            raise ValueError("Question must be a string.")

        value = value.strip()

        if not value:
            raise ValueError("Question must not be empty.")

        return value


class SourceReference(BaseModel):
    """
    Metadata identifying a retrieved document chunk.
    """

    source: str = Field(
        ...,
        description="Original document filename.",
    )

    start_page: int | None = Field(
        default=None,
        ge=1,
        description="Starting page of the retrieved chunk.",
    )

    end_page: int | None = Field(
        default=None,
        ge=1,
        description="Ending page of the retrieved chunk.",
    )

    chunk_index: int = Field(
        ...,
        ge=0,
        description="Index of the chunk within the document.",
    )

    @model_validator(mode="after")
    def validate_page_range(self) -> Self:
        if (
            self.start_page is not None
            and self.end_page is not None
            and self.end_page < self.start_page
        ):
            raise ValueError(
                "End page cannot be before start page."
            )

        return self


class QueryResponse(BaseModel):
    """
    Common response schema for baseline and corrective RAG.
    """

    question: str

    answer: str

    answered: bool

    pipeline: Literal["baseline", "corrective"]

    rewrite_count: int = Field(
        default=0,
        ge=0,
        le=MAX_REWRITES,
    )

    sources: list[SourceReference] = Field(
        default_factory=list,
    )

    execution_time_ms: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        description="Pipeline execution time in milliseconds.",
    )

    @model_validator(mode="after")
    def validate_response_consistency(self) -> Self:

        if (
            self.pipeline == "baseline"
            and self.rewrite_count != 0
        ):
            raise ValueError(
                "Baseline RAG cannot perform query rewrites."
            )

        if not self.answered and self.sources:
            raise ValueError(
                "Unanswered questions must not contain sources."
            )

        if self.answered and not self.sources:
            raise ValueError(
                "Answered questions must contain sources."
            )

        return self
