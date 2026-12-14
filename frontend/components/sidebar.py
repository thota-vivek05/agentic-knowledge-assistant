
import streamlit as st

from frontend.api_client import (
    APIClient,
    APIClientError,
)

from frontend.config import API_BASE_URL

from frontend.components.documents import (
    refresh_knowledge_base,
    render_document_upload,
    render_knowledge_base,
)


def refresh_backend_status(
    api: APIClient,
) -> None:

    try:

        health = api.get_health()

        st.session_state.backend_health = health

        st.session_state.backend_connected = (
            health.get("ready", False)
        )

        st.session_state.backend_error = None

    except APIClientError as exc:

        st.session_state.backend_connected = False

        st.session_state.backend_health = None

        st.session_state.backend_error = exc.message

        st.session_state.knowledge_base = None


def render_backend_status(
    api: APIClient,
) -> None:

    st.subheader("Backend status")

    if st.button(
        "Refresh connection",
        width="stretch",
    ):

        refresh_backend_status(api)

        if st.session_state.backend_connected:

            refresh_knowledge_base(api)

    if st.session_state.backend_connected:

        st.success("Backend connected")

    else:

        st.error("Backend unavailable")

        if st.session_state.backend_error:

            st.caption(
                st.session_state.backend_error
            )

    st.caption(f"API: {API_BASE_URL}")

    health = st.session_state.backend_health

    if not health:

        return

    st.caption(
        f"Backend version: {health['version']}"
    )

    startup_time = health.get(
        "startup_time_ms"
    )

    if startup_time is not None:

        st.caption(
            f"Startup: {startup_time / 1000:.2f}s"
        )

    with st.expander("Backend components"):

        components = health.get(
            "components",
            {},
        )

        for name, available in components.items():

            icon = "🟢" if available else "🔴"

            label = name.replace("_", " ").title()

            st.write(f"{icon} {label}")


def render_sidebar(
    api: APIClient,
) -> None:

    with st.sidebar:

        st.title("📚 Knowledge Assistant")

        st.caption(
            "Academic document question answering"
        )

        st.divider()

        render_backend_status(api)

        st.divider()

        if st.session_state.backend_connected:

            render_document_upload(api)

            st.divider()

            render_knowledge_base(api)

        else:

            st.info(
                "Connect to the backend to "
                "manage documents."
            )

        st.divider()

        st.caption(
            "LangChain · LangGraph · ChromaDB"
        )

        st.caption(
            "FastAPI · Gemini · LangSmith"
        )
