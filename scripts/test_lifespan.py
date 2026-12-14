
from fastapi.testclient import TestClient

from app.main import app

from app.llm.model import create_llm

from app.rag.chain import (
    get_vectorstore,
    get_rag_chain,
)

from app.graph.service import get_corrective_graph


def main() -> None:

    print("=" * 70)
    print("APPLICATION LIFESPAN TEST")
    print("=" * 70)

    # -----------------------------------------------------
    # TEST 1: Application startup
    # -----------------------------------------------------

    print("\nTEST 1: APPLICATION STARTUP")
    print("-" * 70)

    with TestClient(app) as client:

        assert app.state.ready is True

        print("PASS: Application is ready.")

        assert app.state.startup_time_ms is not None
        assert app.state.startup_time_ms >= 0

        print(
            "Startup time: "
            f"{app.state.startup_time_ms:.2f} ms"
        )

        print("PASS: Startup time recorded.")

        # -------------------------------------------------
        # TEST 2: Component initialization
        # -------------------------------------------------

        print("\nTEST 2: COMPONENT INITIALIZATION")
        print("-" * 70)

        assert app.state.vectorstore is not None

        print("PASS: Vector store initialized.")

        assert app.state.llm is not None

        print("PASS: LLM initialized.")

        assert app.state.rag_chain is not None

        print("PASS: Baseline RAG chain initialized.")

        assert app.state.corrective_graph is not None

        print("PASS: Corrective RAG graph initialized.")

        # -------------------------------------------------
        # TEST 3: Cached component reuse
        # -------------------------------------------------

        print("\nTEST 3: CACHED COMPONENT REUSE")
        print("-" * 70)

        assert (
            app.state.vectorstore
            is get_vectorstore()
        )

        print("PASS: Cached vector store reused.")

        assert app.state.llm is create_llm()

        print("PASS: Cached LLM reused.")

        assert app.state.rag_chain is get_rag_chain()

        print("PASS: Cached baseline chain reused.")

        assert (
            app.state.corrective_graph
            is get_corrective_graph()
        )

        print("PASS: Cached corrective graph reused.")

        # -------------------------------------------------
        # TEST 4: Root endpoint
        # -------------------------------------------------

        print("\nTEST 4: ROOT ENDPOINT")
        print("-" * 70)

        response = client.get("/")

        assert response.status_code == 200

        print("PASS: Root endpoint returned HTTP 200.")

        data = response.json()

        assert data["name"] == (
            "Agentic Knowledge Assistant"
        )

        assert data["version"] == "0.1.0"
        assert data["status"] == "running"

        print("PASS: Root response is correct.")

        print("\nRoot response:")
        print(data)

        # -------------------------------------------------
        # TEST 5: OpenAPI documentation
        # -------------------------------------------------

        print("\nTEST 5: OPENAPI DOCUMENTATION")
        print("-" * 70)

        response = client.get("/openapi.json")

        assert response.status_code == 200

        schema = response.json()

        assert schema["info"]["title"] == (
            "Agentic Knowledge Assistant"
        )

        print("PASS: OpenAPI schema available.")

        response = client.get("/docs")

        assert response.status_code == 200

        print("PASS: Swagger UI available.")

    # -----------------------------------------------------
    # TEST 6: Application shutdown
    # -----------------------------------------------------

    print("\nTEST 6: APPLICATION SHUTDOWN")
    print("-" * 70)

    assert app.state.ready is False

    print("PASS: Application marked as not ready.")

    print("\n" + "=" * 70)
    print("ALL APPLICATION LIFESPAN TESTS PASSED")
    print("=" * 70)

    print("\nValidated:")
    print("  1. Application startup")
    print("  2. Component initialization")
    print("  3. Cached component reuse")
    print("  4. Root endpoint")
    print("  5. OpenAPI documentation")
    print("  6. Application shutdown")


if __name__ == "__main__":
    main()
