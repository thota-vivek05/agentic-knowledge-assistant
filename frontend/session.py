
import streamlit as st

from frontend.config import DEFAULT_PIPELINE


def initialize_session_state() -> None:

    defaults = {
        "messages": [],
        "selected_pipeline": DEFAULT_PIPELINE,
        "backend_connected": False,
        "backend_health": None,
        "backend_error": None,
        "knowledge_base": None,
        "knowledge_base_error": None,
        "last_query_result": None,
        "comparison_results": None,
        "upload_results": [],
        "upload_widget_version": 0,
        "pending_delete": None,
        "document_notice": None,
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


def clear_chat_history() -> None:

    st.session_state.messages = []

    st.session_state.last_query_result = None

    st.session_state.comparison_results = None


def add_user_message(
    question: str,
) -> None:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )


def add_assistant_message(
    result: dict,
) -> None:

    st.session_state.messages.append(
        {
            "role": "assistant",
            "kind": "answer",
            "content": result["answer"],
            "result": result,
        }
    )

    st.session_state.last_query_result = result


def add_error_message(
    message: str,
    request_id: str | None = None,
) -> None:

    st.session_state.messages.append(
        {
            "role": "assistant",
            "kind": "error",
            "content": message,
            "request_id": request_id,
        }
    )


def add_comparison_message(
    results: dict,
) -> None:

    st.session_state.messages.append(
        {
            "role": "assistant",
            "kind": "comparison",
            "content": "Pipeline comparison",
            "results": results,
        }
    )

    st.session_state.comparison_results = results
