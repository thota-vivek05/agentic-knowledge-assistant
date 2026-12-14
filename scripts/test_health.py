
import json

from fastapi.testclient import TestClient

from app.main import app


def test_healthy_application(client):

    print("\nTEST 1: HEALTHY APPLICATION")
    print("-" * 70)

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["name"] == (
        "Agentic Knowledge Assistant"
    )

    assert data["version"] == "0.1.0"
    assert data["status"] == "healthy"
    assert data["ready"] is True

    assert data["startup_time_ms"] is not None
    assert data["startup_time_ms"] >= 0

    assert data["components"] == {
        "vectorstore": True,
        "llm": True,
        "rag_chain": True,
        "corrective_graph": True,
    }

    print("PASS: Health endpoint returned HTTP 200.")
    print("PASS: All components initialized.")
    print("PASS: Startup duration available.")

    print("\nHealth response:")
    print(json.dumps(data, indent=4))


def test_liveness(client):

    print("\nTEST 2: LIVENESS ENDPOINT")
    print("-" * 70)

    response = client.get("/health/live")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "alive"
    assert data["version"] == "0.1.0"

    print("PASS: Application is alive.")
    print("PASS: Liveness returned HTTP 200.")


def test_readiness(client):

    print("\nTEST 3: READINESS ENDPOINT")
    print("-" * 70)

    response = client.get("/health/ready")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ready"
    assert data["ready"] is True

    print("PASS: Application is ready.")
    print("PASS: Readiness returned HTTP 200.")


def test_not_ready(client):

    print("\nTEST 4: APPLICATION NOT READY")
    print("-" * 70)

    original_ready = app.state.ready

    try:
        # Simulate application unavailability
        app.state.ready = False

        response = client.get("/health")

        assert response.status_code == 503

        data = response.json()

        assert data["status"] == "unhealthy"
        assert data["ready"] is False

        print("PASS: Health returned HTTP 503.")

        response = client.get("/health/ready")

        assert response.status_code == 503

        data = response.json()

        assert data["status"] == "not_ready"
        assert data["ready"] is False

        print("PASS: Readiness returned HTTP 503.")

        response = client.get("/health/live")

        assert response.status_code == 200
        assert response.json()["status"] == "alive"

        print("PASS: Liveness remains HTTP 200.")

    finally:
        app.state.ready = original_ready

    assert app.state.ready is True

    print("PASS: Original readiness restored.")


def test_missing_components(client):

    print("\nTEST 5: MISSING COMPONENTS")
    print("-" * 70)

    component_names = [
        "vectorstore",
        "llm",
        "rag_chain",
        "corrective_graph",
    ]

    for component_name in component_names:

        original_component = getattr(
            app.state,
            component_name,
        )

        try:
            # Simulate an unavailable component
            setattr(
                app.state,
                component_name,
                None,
            )

            response = client.get("/health")

            assert response.status_code == 503

            data = response.json()

            assert data["ready"] is False

            assert (
                data["components"][component_name]
                is False
            )

            response = client.get("/health/ready")

            assert response.status_code == 503
            assert response.json()["ready"] is False

            response = client.get("/health/live")

            assert response.status_code == 200

            print(
                f"PASS: Missing {component_name} detected."
            )

        finally:
            setattr(
                app.state,
                component_name,
                original_component,
            )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["ready"] is True

    print("PASS: All components restored.")


def test_openapi(client):

    print("\nTEST 6: OPENAPI REGISTRATION")
    print("-" * 70)

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    expected_paths = [
        "/health",
        "/health/live",
        "/health/ready",
    ]

    for path in expected_paths:

        assert path in paths
        assert "get" in paths[path]

        print(f"PASS: GET {path} registered.")

    assert "503" in (
        paths["/health"]["get"]["responses"]
    )

    assert "503" in (
        paths["/health/ready"]["get"]["responses"]
    )

    print("PASS: HTTP 503 responses documented.")


def test_shutdown():

    print("\nTEST 7: APPLICATION SHUTDOWN")
    print("-" * 70)

    assert app.state.ready is False

    print("PASS: Application marked as not ready.")


def main():

    print("=" * 70)
    print("HEALTH ENDPOINT TEST")
    print("=" * 70)

    with TestClient(app) as client:

        test_healthy_application(client)

        test_liveness(client)

        test_readiness(client)

        test_not_ready(client)

        test_missing_components(client)

        test_openapi(client)

    test_shutdown()

    print("\n" + "=" * 70)
    print("ALL HEALTH ENDPOINT TESTS PASSED")
    print("=" * 70)

    print("\nValidated:")
    print("  1. Application health")
    print("  2. Liveness")
    print("  3. Readiness")
    print("  4. Unavailable application handling")
    print("  5. Missing component detection")
    print("  6. OpenAPI registration")
    print("  7. Application shutdown")


if __name__ == "__main__":
    main()
