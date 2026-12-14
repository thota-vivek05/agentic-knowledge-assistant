
import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.exceptions import (
    register_exception_handlers,
)

from app.api.middleware import (
    RequestLoggingMiddleware,
)

from app.api.routes.health import (
    router as health_router,
)

from app.api.routes.documents import (
    router as documents_router,
)

from app.api.routes.query import (
    router as query_router,
)


@pytest.fixture
def app():

    test_app = FastAPI(
        title="Agentic Knowledge Assistant",
        version="0.1.0",
    )

    test_app.add_middleware(
        RequestLoggingMiddleware
    )

    register_exception_handlers(
        test_app
    )

    test_app.include_router(
        health_router
    )

    test_app.include_router(
        documents_router
    )

    test_app.include_router(
        query_router
    )

    test_app.state.ready = True

    test_app.state.startup_time_ms = 100.0

    test_app.state.vectorstore = object()

    test_app.state.llm = object()

    test_app.state.rag_chain = object()

    test_app.state.corrective_graph = object()

    @test_app.get("/test/internal-error")
    def internal_error():

        raise RuntimeError(
            "Sensitive internal error information."
        )

    return test_app


@pytest.fixture
def client(app):

    with TestClient(
        app,
        raise_server_exceptions=False,
    ) as test_client:

        yield test_client
