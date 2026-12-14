
import pytest


def test_health(client):

    response = client.get(
        "/health"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data["ready"] is True

    assert all(
        data["components"].values()
    )


def test_liveness(client):

    response = client.get(
        "/health/live"
    )

    assert response.status_code == 200

    assert response.json()["status"] == "alive"


def test_readiness(client):

    response = client.get(
        "/health/ready"
    )

    assert response.status_code == 200

    assert response.json()["ready"] is True


@pytest.mark.parametrize(
    "endpoint",
    [
        "/health",
        "/health/ready",
    ],
)
def test_application_not_ready(
    client,
    app,
    endpoint,
):

    app.state.ready = False

    response = client.get(endpoint)

    assert response.status_code == 503

    assert response.json()["ready"] is False


@pytest.mark.parametrize(
    "component",
    [
        "vectorstore",
        "llm",
        "rag_chain",
        "corrective_graph",
    ],
)
def test_missing_component(
    client,
    app,
    component,
):

    setattr(
        app.state,
        component,
        None,
    )

    response = client.get(
        "/health"
    )

    assert response.status_code == 503

    assert (
        response.json()["components"][component]
        is False
    )


def test_liveness_when_not_ready(
    client,
    app,
):

    app.state.ready = False

    response = client.get(
        "/health/live"
    )

    assert response.status_code == 200
