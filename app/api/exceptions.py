
import logging

from http import HTTPStatus
from uuid import uuid4

from fastapi import FastAPI, Request

from fastapi.exceptions import (
    RequestValidationError,
)

from fastapi.responses import JSONResponse

from starlette.exceptions import (
    HTTPException as StarletteHTTPException,
)

from app.api.schemas.errors import (
    ErrorResponse,
    ValidationIssue,
)


logger = logging.getLogger(__name__)


def get_request_id(
    request: Request,
) -> str:

    return getattr(
        request.state,
        "request_id",
        None,
    ) or uuid4().hex


def build_error_response(
    request: Request,
    status_code: int,
    detail: str,
    validation_errors: list[ValidationIssue] | None = None,
    headers: dict | None = None,
) -> JSONResponse:

    request_id = get_request_id(request)

    try:

        error = HTTPStatus(
            status_code
        ).phrase

    except ValueError:

        error = "HTTP Error"

    response = ErrorResponse(
        status_code=status_code,
        error=error,
        detail=detail,
        request_id=request_id,
        validation_errors=validation_errors or [],
    )

    response_headers = dict(
        headers or {}
    )

    response_headers["X-Request-ID"] = (
        request_id
    )

    return JSONResponse(
        status_code=status_code,
        content=response.model_dump(
            mode="json"
        ),
        headers=response_headers,
    )


async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:

    logger.warning(
        "HTTP error | request_id=%s | "
        "method=%s | path=%s | status=%d",
        get_request_id(request),
        request.method,
        request.url.path,
        exc.status_code,
    )

    detail = (
        exc.detail
        if isinstance(exc.detail, str)
        else "Request failed."
    )

    return build_error_response(
        request=request,
        status_code=exc.status_code,
        detail=detail,
        headers=exc.headers,
    )


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:

    validation_errors = [
        ValidationIssue(
            location=list(error["loc"]),
            message=error["msg"],
            type=error["type"],
        )
        for error in exc.errors()
    ]

    logger.warning(
        "Validation failed | request_id=%s | "
        "method=%s | path=%s | errors=%d",
        get_request_id(request),
        request.method,
        request.url.path,
        len(validation_errors),
    )

    return build_error_response(
        request=request,
        status_code=422,
        detail="Request validation failed.",
        validation_errors=validation_errors,
    )


async def unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:

    logger.error(
        "Unhandled exception | request_id=%s | "
        "method=%s | path=%s",
        get_request_id(request),
        request.method,
        request.url.path,
        exc_info=(
            type(exc),
            exc,
            exc.__traceback__,
        ),
    )

    return build_error_response(
        request=request,
        status_code=500,
        detail="An internal server error occurred.",
    )


def register_exception_handlers(
    app: FastAPI,
) -> None:

    app.add_exception_handler(
        StarletteHTTPException,
        http_exception_handler,
    )

    app.add_exception_handler(
        RequestValidationError,
        validation_exception_handler,
    )

    app.add_exception_handler(
        Exception,
        unhandled_exception_handler,
    )
