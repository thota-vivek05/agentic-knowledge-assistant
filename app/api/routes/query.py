from app.api.schemas.errors import ErrorResponse
from google.genai.errors import APIError
import logging

from time import perf_counter

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
)

from langchain_core.documents import Document

from app.api.dependencies import require_ready

from app.api.schemas.query import (
    QueryRequest,
    QueryResponse,
    SourceReference,
)

from app.rag.chain import answer_question

from app.graph.service import (
    answer_question_corrective,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/query",
    tags=["Query"],
    dependencies=[
        Depends(require_ready)
    ],
)


def handle_provider_error(
    exc: APIError,
) -> HTTPException:

    code = getattr(
        exc,
        "code",
        None,
    )

    logger.warning(
        "LLM provider request failed. "
        "Provider status=%s",
        code,
    )

    if code == 429:

        return HTTPException(
            status_code=429,
            detail=(
                "LLM provider rate limit exceeded. "
                "Please try again later."
            ),
        )

    if code in {500, 502, 503}:

        return HTTPException(
            status_code=503,
            detail=(
                "LLM provider is temporarily unavailable. "
                "Please try again later."
            ),
        )

    if code in {408, 504}:

        return HTTPException(
            status_code=504,
            detail="LLM provider request timed out.",
        )

    return HTTPException(
        status_code=502,
        detail="LLM provider request failed.",
    )



def build_source_references(
    documents: list[Document],
) -> list[SourceReference]:

    sources = []

    seen = set()

    for document in documents:

        metadata = document.metadata

        source = SourceReference(
            source=metadata["source"],

            start_page=metadata.get(
                "start_page"
            ),

            end_page=metadata.get(
                "end_page"
            ),

            chunk_index=metadata[
                "chunk_index"
            ],
        )

        source_key = (
            source.source,
            source.chunk_index,
        )

        if source_key in seen:
            continue

        seen.add(source_key)

        sources.append(source)

    return sources


@router.post(
    "/baseline",
    response_model=QueryResponse,
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Request validation failed.",
        },
        429: {
            "model": ErrorResponse,
            "description": "LLM provider rate limit exceeded.",
        },
        500: {
            "model": ErrorResponse,
            "description": "Query execution failed.",
        },
        502: {
            "model": ErrorResponse,
            "description": "LLM provider request failed.",
        },
        503: {
            "model": ErrorResponse,
            "description": "Application or provider unavailable.",
        },
        504: {
            "model": ErrorResponse,
            "description": "LLM provider request timed out.",
        },
    },
)
def query_baseline(
    request: QueryRequest,
) -> QueryResponse:

    start = perf_counter()

    logger.info(
        "Starting baseline RAG query."
    )

    try:

        result = answer_question(
            question=request.question,
            k=3,
        )

        answered = result["answered"]

        sources = (
            build_source_references(
                result["documents"]
            )
            if answered
            else []
        )

        execution_time_ms = (
            perf_counter() - start
        ) * 1000

        response = QueryResponse(
            question=request.question,

            answer=result["answer"],

            answered=answered,

            pipeline="baseline",

            rewrite_count=0,

            sources=sources,

            execution_time_ms=execution_time_ms,
        )

        logger.info(
            "Baseline query completed. "
            "Answered=%s, sources=%d, time=%.2f ms",
            answered,
            len(sources),
            execution_time_ms,
        )

        return response

    except APIError as exc:

        raise handle_provider_error(
            exc
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:

        logger.exception(
            "Baseline RAG query failed."
        )

        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail="Baseline RAG query failed.",
        ) from exc


@router.post(
    "/corrective",
    response_model=QueryResponse,
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Request validation failed.",
        },
        429: {
            "model": ErrorResponse,
            "description": "LLM provider rate limit exceeded.",
        },
        500: {
            "model": ErrorResponse,
            "description": "Query execution failed.",
        },
        502: {
            "model": ErrorResponse,
            "description": "LLM provider request failed.",
        },
        503: {
            "model": ErrorResponse,
            "description": "Application or provider unavailable.",
        },
        504: {
            "model": ErrorResponse,
            "description": "LLM provider request timed out.",
        },
    },
)
def query_corrective(
    request: QueryRequest,
) -> QueryResponse:

    start = perf_counter()

    logger.info(
        "Starting corrective RAG query."
    )

    try:

        result = answer_question_corrective(
            question=request.question,
        )

        answered = result["answered"]

        sources = (
            build_source_references(
                result["relevant_documents"]
            )
            if answered
            else []
        )

        execution_time_ms = (
            perf_counter() - start
        ) * 1000

        response = QueryResponse(
            question=request.question,

            answer=result["answer"],

            answered=answered,

            pipeline="corrective",

            rewrite_count=result[
                "rewrite_count"
            ],

            sources=sources,

            execution_time_ms=execution_time_ms,
        )

        logger.info(
            "Corrective query completed. "
            "Answered=%s, rewrites=%d, "
            "sources=%d, time=%.2f ms",
            answered,
            result["rewrite_count"],
            len(sources),
            execution_time_ms,
        )

        return response

    except APIError as exc:

        raise handle_provider_error(
            exc
        ) from exc

    except HTTPException:
        raise
    
    except Exception as exc:

        logger.exception(
            "Corrective RAG query failed."
        )

        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail="Corrective RAG query failed.",
        ) from exc
