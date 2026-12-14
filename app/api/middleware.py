
import logging

from time import perf_counter
from uuid import uuid4

from fastapi import Request

from starlette.middleware.base import (
    BaseHTTPMiddleware,
)

from app.api.exceptions import (
    unhandled_exception_handler,
)


logger = logging.getLogger(__name__)


class RequestLoggingMiddleware(
    BaseHTTPMiddleware
):

    async def dispatch(
        self,
        request: Request,
        call_next,
    ):

        request_id = uuid4().hex

        request.state.request_id = (
            request_id
        )

        start = perf_counter()

        logger.info(
            "Request started | request_id=%s | "
            "method=%s | path=%s",
            request_id,
            request.method,
            request.url.path,
        )

        try:

            response = await call_next(
                request
            )

        except Exception as exc:

            response = await unhandled_exception_handler(
                request,
                exc,
            )

        execution_time_ms = (
            perf_counter() - start
        ) * 1000

        response.headers["X-Request-ID"] = (
            request_id
        )

        response.headers["X-Process-Time-Ms"] = (
            f"{execution_time_ms:.2f}"
        )

        logger.info(
            "Request completed | request_id=%s | "
            "method=%s | path=%s | "
            "status=%d | duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            execution_time_ms,
        )

        return response
