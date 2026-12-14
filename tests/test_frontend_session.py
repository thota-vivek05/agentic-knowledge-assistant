
from unittest.mock import patch

import pytest

from frontend.session import (
    initialize_session_state,
    clear_chat_history,
    add_user_message,
    add_assistant_message,
    add_error_message,
    add_comparison_message,
)



class MockSessionState(dict):

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


@pytest.fixture
def session():

    with patch(
        "frontend.session.st.session_state",
        new=MockSessionState(),
    ) as state:

        initialize_session_state()

        yield state



def test_session_initialization(session):

    assert session["messages"] == []

    assert session["selected_pipeline"] == (
        "Corrective RAG"
    )

    assert session["backend_connected"] is False

    assert session["knowledge_base"] is None

    assert session["pending_delete"] is None


def test_session_initialization_preserves_history(
    session,
):

    add_user_message("Test question")

    initialize_session_state()

    assert len(session["messages"]) == 1


def test_add_user_message(session):

    add_user_message(
        "How does TCP slow start work?"
    )

    assert len(session["messages"]) == 1

    assert session["messages"][0] == {
        "role": "user",
        "content": "How does TCP slow start work?",
    }


def test_add_assistant_message(session):

    result = {
        "answer": "TCP uses a congestion window.",
        "answered": True,
        "pipeline": "baseline",
        "rewrite_count": 0,
        "sources": [],
        "execution_time_ms": 1000,
    }

    add_assistant_message(result)

    message = session["messages"][0]

    assert message["role"] == "assistant"

    assert message["kind"] == "answer"

    assert message["content"] == result["answer"]

    assert message["result"] == result

    assert session["last_query_result"] == result


def test_add_error_message(session):

    add_error_message(
        message="Backend unavailable.",
        request_id="test-request-123",
    )

    message = session["messages"][0]

    assert message["role"] == "assistant"

    assert message["kind"] == "error"

    assert message["content"] == (
        "Backend unavailable."
    )

    assert message["request_id"] == (
        "test-request-123"
    )


def test_add_comparison_message(session):

    results = {
        "baseline": {
            "success": True,
            "result": {"answer": "Baseline answer"},
        },
        "corrective": {
            "success": True,
            "result": {"answer": "Corrective answer"},
        },
    }

    add_comparison_message(results)

    message = session["messages"][0]

    assert message["kind"] == "comparison"

    assert message["results"] == results

    assert session["comparison_results"] == results


def test_clear_chat_history(session):

    add_user_message("Test question")

    session["last_query_result"] = {"answer": "Test"}

    session["comparison_results"] = {"test": True}

    clear_chat_history()

    assert session["messages"] == []

    assert session["last_query_result"] is None

    assert session["comparison_results"] is None


def test_clear_chat_preserves_knowledge_base(session):

    knowledge_base = {
        "total_documents": 1,
        "total_chunks": 5,
        "documents": [],
    }

    session["knowledge_base"] = knowledge_base

    session["backend_connected"] = True

    clear_chat_history()

    assert session["knowledge_base"] == knowledge_base

    assert session["backend_connected"] is True


def test_message_order(session):

    add_user_message("First question")

    add_error_message("First response")

    add_user_message("Second question")

    assert len(session["messages"]) == 3

    assert [
        message["role"]
        for message in session["messages"]
    ] == [
        "user",
        "assistant",
        "user",
    ]
