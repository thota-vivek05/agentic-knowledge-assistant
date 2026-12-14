
import logging

from fastapi import FastAPI

from app.api.lifespan import lifespan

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


logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(name)s | "
        "%(message)s"
    ),
)

logging.getLogger("httpx").setLevel(
    logging.WARNING
)


app = FastAPI(
    title="Agentic Knowledge Assistant",

    description=(
        "An agentic RAG system for answering questions "
        "from academic documents using retrieval, "
        "document grading, query rewriting, and "
        "grounded answer generation."
    ),

    version="0.1.0",

    lifespan=lifespan,
)


# Register middleware

app.add_middleware(
    RequestLoggingMiddleware
)


# Register centralized exception handlers

register_exception_handlers(app)


# Register API routers

app.include_router(health_router)

app.include_router(documents_router)

app.include_router(query_router)


@app.get("/", tags=["General"])
def root() -> dict:

    return {
        "name": "Agentic Knowledge Assistant",
        "version": "0.1.0",
        "status": "running",
    }
