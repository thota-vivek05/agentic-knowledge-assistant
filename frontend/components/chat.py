
import streamlit as st

from frontend.api_client import (
    APIClient,
    APIClientError,
)

from frontend.config import (
    PIPELINES,
    MAX_QUESTION_LENGTH,
)

from frontend.session import (
    add_user_message,
    add_assistant_message,
    add_error_message,
    add_comparison_message,
    clear_chat_history,
)

from frontend.components.sources import (
    render_sources,
)

from frontend.components.metrics import (
    render_query_metrics,
    render_comparison_metrics,
)


def render_answer(
    result: dict,
) -> None:

    if result["answered"]:

        st.markdown(
            result["answer"]
        )

    else:

        st.warning(
            result["answer"]
        )

    render_sources(
        result.get("sources", [])
    )

    render_query_metrics(result)


def render_error(
    message: dict,
) -> None:

    st.error(
        message["content"]
    )

    if message.get("request_id"):

        st.caption(
            f"Request ID: {message['request_id']}"
        )


def render_comparison(
    results: dict,
) -> None:

    st.markdown(
        "### Baseline vs Corrective RAG"
    )

    baseline_col, corrective_col = st.columns(2)

    for pipeline, column, title in [
        (
            "baseline",
            baseline_col,
            "Baseline RAG",
        ),
        (
            "corrective",
            corrective_col,
            "Corrective RAG",
        ),
    ]:

        with column:

            st.markdown(f"**{title}**")

            entry = results[pipeline]

            if entry["success"]:

                render_answer(
                    entry["result"]
                )

            else:

                st.error(
                    entry["error"]
                )

                if entry.get("request_id"):

                    st.caption(
                        f"Request ID: {entry['request_id']}"
                    )

    st.divider()

    render_comparison_metrics(results)


def render_chat_history() -> None:

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            if message["role"] == "user":

                st.markdown(
                    message["content"]
                )

                continue

            kind = message.get(
                "kind",
                "answer",
            )

            if kind == "comparison":

                render_comparison(
                    message["results"]
                )

            elif kind == "error":

                render_error(message)

            else:

                render_answer(
                    message["result"]
                )


def execute_single_query(
    api: APIClient,
    question: str,
    pipeline: str,
) -> None:

    try:

        with st.spinner(
            f"Running {pipeline} RAG...",
            show_time=True,
        ):

            result = api.query(
                question=question,
                pipeline=pipeline,
            )

        add_assistant_message(result)

    except APIClientError as exc:

        add_error_message(
            message=exc.message,
            request_id=exc.request_id,
        )


def execute_comparison(
    api: APIClient,
    question: str,
) -> None:

    results = {}

    progress = st.progress(
        0.0,
        text="Running baseline RAG...",
    )

    for index, pipeline in enumerate(
        ["baseline", "corrective"],
        start=1,
    ):

        progress.progress(
            (index - 1) / 2,
            text=f"Running {pipeline} RAG...",
        )

        try:

            result = api.query(
                question=question,
                pipeline=pipeline,
            )

            results[pipeline] = {
                "success": True,
                "result": result,
            }

        except APIClientError as exc:

            results[pipeline] = {
                "success": False,
                "error": exc.message,
                "request_id": exc.request_id,
            }

        progress.progress(
            index / 2,
            text=f"Completed {index}/2 pipelines",
        )

    progress.empty()

    add_comparison_message(results)


def render_chat(
    api: APIClient,
) -> None:

    pipeline_col, clear_col = st.columns(
        [4, 1]
    )

    with pipeline_col:

        selected_pipeline = st.radio(
            "Select RAG pipeline",
            options=list(PIPELINES.keys()),
            horizontal=True,
            key="selected_pipeline",
        )

    with clear_col:

        st.write("")

        st.button(
            "Clear chat",
            width="stretch",
            on_click=clear_chat_history,
            disabled=(
                not st.session_state.messages
            ),
        )

    pipeline = PIPELINES[selected_pipeline]

    descriptions = {
        "baseline": (
            "Retrieves relevant chunks and "
            "generates an answer directly."
        ),
        "corrective": (
            "Grades retrieved evidence and rewrites "
            "the query when necessary."
        ),
        "compare": (
            "Runs both pipelines on the same question "
            "and compares their responses."
        ),
    }

    st.caption(
        descriptions[pipeline]
    )

    st.divider()

    if not st.session_state.messages:

        st.info(
            "Ask a question about your indexed "
            "academic documents."
        )

    render_chat_history()

    knowledge_base = (
        st.session_state.knowledge_base or {}
    )

    has_documents = (
        knowledge_base.get(
            "total_documents",
            0,
        ) > 0
    )

    if not has_documents:

        st.warning(
            "Upload at least one document "
            "before asking questions."
        )

    question = st.chat_input(
        "Ask a question about your documents...",
        max_chars=MAX_QUESTION_LENGTH,
        disabled=(
            not st.session_state.backend_connected
            or not has_documents
        ),
    )

    if question is None:

        return

    question = question.strip()

    if not question:

        st.warning(
            "Question must not be empty."
        )

        return

    add_user_message(question)

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        if pipeline == "compare":

            execute_comparison(
                api=api,
                question=question,
            )

        else:

            execute_single_query(
                api=api,
                question=question,
                pipeline=pipeline,
            )

    st.rerun()
