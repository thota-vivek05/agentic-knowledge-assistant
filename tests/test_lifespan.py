
from unittest.mock import patch

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.lifespan import lifespan


@pytest.fixture
def resources():

    return {
        "vectorstore": object(),
        "llm": object(),
        "rag_chain": object(),
        "corrective_graph": object(),
    }


def test_successful_lifespan(resources):

    app = FastAPI(lifespan=lifespan)

    with (
        patch(
            "app.api.lifespan.get_vectorstore",
            return_value=resources["vectorstore"],
        ) as mock_vectorstore,

        patch(
            "app.api.lifespan.create_llm",
            return_value=resources["llm"],
        ) as mock_llm,

        patch(
            "app.api.lifespan.get_rag_chain",
            return_value=resources["rag_chain"],
        ) as mock_chain,

        patch(
            "app.api.lifespan.get_corrective_graph",
            return_value=resources["corrective_graph"],
        ) as mock_graph,
    ):

        with TestClient(app):

            assert app.state.ready is True

            assert app.state.startup_time_ms >= 0

            for name, resource in resources.items():

                assert getattr(
                    app.state,
                    name,
                ) is resource

        assert app.state.ready is False

        mock_vectorstore.assert_called_once()
        mock_llm.assert_called_once()
        mock_chain.assert_called_once()
        mock_graph.assert_called_once()


@pytest.mark.parametrize(
    "failing_component",
    [
        "get_vectorstore",
        "create_llm",
        "get_rag_chain",
        "get_corrective_graph",
    ],
)
def test_startup_failure(failing_component):

    app = FastAPI(lifespan=lifespan)

    with (
        patch(
            "app.api.lifespan.get_vectorstore",
            return_value=object(),
        ) as mock_vectorstore,

        patch(
            "app.api.lifespan.create_llm",
            return_value=object(),
        ) as mock_llm,

        patch(
            "app.api.lifespan.get_rag_chain",
            return_value=object(),
        ) as mock_chain,

        patch(
            "app.api.lifespan.get_corrective_graph",
            return_value=object(),
        ) as mock_graph,
    ):

        mocks = {
            "get_vectorstore": mock_vectorstore,
            "create_llm": mock_llm,
            "get_rag_chain": mock_chain,
            "get_corrective_graph": mock_graph,
        }

        mocks[failing_component].side_effect = (
            RuntimeError(
                "Simulated startup failure."
            )
        )

        with pytest.raises(
            RuntimeError,
            match="Simulated startup failure",
        ):

            with TestClient(app):
                pass

        assert app.state.ready is False
 