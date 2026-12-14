
import logging

from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI

from app.llm.model import create_llm

from app.rag.chain import (
    get_vectorstore,
    get_rag_chain,
)

from app.graph.service import get_corrective_graph


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    startup_start = perf_counter()

    app.state.ready = False
    app.state.startup_time_ms = None

    logger.info("Starting Agentic Knowledge Assistant...")

    try:
        # -------------------------------------------------
        # 1. Initialize vector store and embedding model
        # -------------------------------------------------

        start = perf_counter()

        app.state.vectorstore = get_vectorstore()

        logger.info(
            "Vector store initialized in %.2f ms",
            (perf_counter() - start) * 1000,
        )

        # -------------------------------------------------
        # 2. Initialize LLM
        # -------------------------------------------------

        start = perf_counter()

        app.state.llm = create_llm()

        logger.info(
            "LLM initialized in %.2f ms",
            (perf_counter() - start) * 1000,
        )

        # -------------------------------------------------
        # 3. Initialize baseline RAG chain
        # -------------------------------------------------

        start = perf_counter()

        app.state.rag_chain = get_rag_chain()

        logger.info(
            "Baseline RAG chain initialized in %.2f ms",
            (perf_counter() - start) * 1000,
        )

        # -------------------------------------------------
        # 4. Compile corrective RAG graph
        # -------------------------------------------------

        start = perf_counter()

        app.state.corrective_graph = get_corrective_graph()

        logger.info(
            "Corrective RAG graph initialized in %.2f ms",
            (perf_counter() - start) * 1000,
        )

        # -------------------------------------------------
        # 5. Mark application as ready
        # -------------------------------------------------

        app.state.startup_time_ms = (
            perf_counter() - startup_start
        ) * 1000

        app.state.ready = True

        logger.info(
            "Application ready. Total startup time: %.2f ms",
            app.state.startup_time_ms,
        )

        # Application serves requests after this point
        yield

    except Exception:
        logger.exception(
            "Application lifespan failed."
        )

        raise

    finally:
        # -------------------------------------------------
        # 6. Application shutdown
        # -------------------------------------------------

        app.state.ready = False

        logger.info(
            "Shutting down Agentic Knowledge Assistant..."
        )

        logger.info("Application shutdown completed.")
