
from pydantic import BaseModel, Field


class ValidationIssue(BaseModel):

    location: list[str | int]

    message: str

    type: str


class ErrorResponse(BaseModel):

    status_code: int = Field(
        ...,
        ge=400,
        le=599,
    )

    error: str

    detail: str

    request_id: str

    validation_errors: list[ValidationIssue] = Field(
        default_factory=list
    )
