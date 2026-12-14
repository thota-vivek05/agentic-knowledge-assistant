
from pathlib import Path
from unittest.mock import patch

import pytest

from streamlit.testing.v1 import AppTest

from frontend.api_client import APIClient


APP_PATH = (
    Path(__file__).resolve().parents[1]
    / "frontend"
    / "main.py"
)


MOCK_HEALTH = {
    "name": "Agentic Knowledge Assistant",
    "version": "0.1.0",
    "status": "healthy",
    "ready": True,
    "startup_time_ms": 5000,
    "components": {
        "vectorstore": True,
        "llm": True,
        "rag_chain": True,
        "corrective_graph": True,
    },
}


MOCK_KNOWLEDGE_BASE = {
    "total_documents": 1,
    "total_chunks": 3,
    "documents": [
        {
            "source": "congestion_control.pdf",
            "document_type": "pdf",
            "chunk_count": 3,
        },
    ],
}


QUESTION = "How does TCP slow start work?"

FALLBACK_MESSAGE = (
    "I don't have enough information in the "
    "provided documents to answer that question."
)


def mock_query(
    question,
    pipeline="corrective",
):

    answered = "ice cream" not in question.lower()

    return {
        "question": question,
        "answer": (
            "TCP slow start increases cwnd exponentially."
            if answered
            else FALLBACK_MESSAGE
        ),
        "answered": answered,
        "pipeline": pipeline,
        "rewrite_count": (
            2
            if not answered and pipeline == "corrective"
            else 0
        ),
        "sources": [
            {
                "source": "congestion_control.pdf",
                "start_page": 17,
                "end_page": 24,
                "chunk_index": 3,
            }
        ] if answered else [],
        "execution_time_ms": 1500,
    }


@pytest.fixture
def mocked_api():

    with (
        patch.object(
            APIClient,
            "get_health",
            return_value=MOCK_HEALTH,
        ) as health,
        patch.object(
            APIClient,
            "list_documents",
            return_value=MOCK_KNOWLEDGE_BASE,
        ) as documents,
        patch.object(
            APIClient,
            "query",
            side_effect=mock_query,
        ) as query,
    ):

        yield {
            "health": health,
            "documents": documents,
            "query": query,
        }


@pytest.fixture
def app(mocked_api):

    application = AppTest.from_file(
        str(APP_PATH),
        default_timeout=20,
    )

    application.run()

    assert len(application.exception) == 0

    return application


def find_button(app, label):

    return next(
        button
        for button in app.button
        if button.label == label
    )


def test_application_loads(app):

    assert len(app.exception) == 0

    assert any(
        "Agentic Knowledge Assistant" in title.value
        for title in app.title
    )


def test_backend_connected(app):

    assert app.session_state.backend_connected is True

    assert any(
        "Backend connected" in item.value
        for item in app.success
    )


def test_knowledge_base_metrics(app):

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Indexed documents"] == "1"

    assert metrics["Indexed chunks"] == "3"

    assert metrics["Backend"] == "Ready"


def test_default_pipeline(app):

    assert app.radio(
        key="selected_pipeline"
    ).value == "Corrective RAG"


def test_baseline_query(app, mocked_api):

    app.radio(
        key="selected_pipeline"
    ).set_value(
        "Baseline RAG"
    ).run()

    app.chat_input[0].set_value(
        QUESTION
    ).run()

    assert len(app.exception) == 0

    mocked_api["query"].assert_called_once_with(
        question=QUESTION,
        pipeline="baseline",
    )

    messages = app.session_state.messages

    assert len(messages) == 2

    assert messages[0]["role"] == "user"

    assert messages[1]["result"]["pipeline"] == (
        "baseline"
    )


def test_corrective_query(app, mocked_api):

    app.chat_input[0].set_value(
        QUESTION
    ).run()

    assert len(app.exception) == 0

    mocked_api["query"].assert_called_once_with(
        question=QUESTION,
        pipeline="corrective",
    )

    result = app.session_state.last_query_result

    assert result["answered"] is True

    assert result["rewrite_count"] == 0

    assert len(result["sources"]) == 1


def test_unsupported_question(app):

    app.chat_input[0].set_value(
        "How do I make chocolate ice cream?"
    ).run()

    assert len(app.exception) == 0

    result = app.session_state.last_query_result

    assert result["answered"] is False

    assert result["rewrite_count"] == 2

    assert result["sources"] == []

    assert result["answer"] == FALLBACK_MESSAGE


def test_pipeline_comparison(app, mocked_api):

    app.radio(
        key="selected_pipeline"
    ).set_value(
        "Compare both pipelines"
    ).run()

    app.chat_input[0].set_value(
        QUESTION
    ).run()

    assert len(app.exception) == 0

    assert mocked_api["query"].call_count == 2

    results = app.session_state.comparison_results

    assert results["baseline"]["success"] is True

    assert results["corrective"]["success"] is True

    assert (
        app.session_state.messages[-1]["kind"]
        == "comparison"
    )

    assert len(app.dataframe) >= 1


def test_clear_chat(app):

    app.chat_input[0].set_value(
        QUESTION
    ).run()

    assert len(app.session_state.messages) == 2

    find_button(
        app,
        "Clear chat",
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state.messages == []

    assert app.session_state.last_query_result is None


def test_history_preserved_on_pipeline_change(app):

    app.chat_input[0].set_value(
        QUESTION
    ).run()

    app.radio(
        key="selected_pipeline"
    ).set_value(
        "Baseline RAG"
    ).run()

    assert len(app.exception) == 0

    assert len(app.session_state.messages) == 2


def test_empty_knowledge_base(mocked_api):

    mocked_api["documents"].return_value = {
        "total_documents": 0,
        "total_chunks": 0,
        "documents": [],
    }

    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=20,
    ).run()

    assert len(app.exception) == 0

    assert app.chat_input[0].disabled is True


def test_backend_not_ready(mocked_api):

    mocked_api["health"].return_value = {
        **MOCK_HEALTH,
        "ready": False,
        "status": "unhealthy",
    }

    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=20,
    ).run()

    assert len(app.exception) == 0

    assert app.session_state.backend_connected is False

    assert any(
        "backend is unavailable" in item.value.lower()
        for item in app.warning
    )

    assert len(app.chat_input) == 0


def test_backend_reconnection(mocked_api):

    mocked_api["health"].return_value = {
        **MOCK_HEALTH,
        "ready": False,
    }

    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=20,
    ).run()

    assert app.session_state.backend_connected is False

    mocked_api["health"].return_value = MOCK_HEALTH

    app.run()

    assert len(app.exception) == 0

    assert app.session_state.backend_connected is True

    assert len(app.chat_input) == 1
