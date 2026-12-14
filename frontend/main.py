
import streamlit as st

from frontend.api_client import APIClient

from frontend.config import (
    APP_TITLE,
    APP_ICON,
)

from frontend.session import (
    initialize_session_state,
)

from frontend.components.sidebar import (
    refresh_backend_status,
    render_sidebar,
)

from frontend.components.documents import (
    refresh_knowledge_base,
)

from frontend.components.chat import (
    render_chat,
    render_chat_history,
)


st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:

    initialize_session_state()

    api = APIClient()

    refresh_backend_status(api)

    if st.session_state.backend_connected:

        refresh_knowledge_base(api)

    render_sidebar(api)

    st.title(
        f"{APP_ICON} {APP_TITLE}"
    )

    st.caption(
        "Ask questions from academic notes, "
        "scanned PDFs and images using "
        "retrieval-augmented generation."
    )

    if not st.session_state.backend_connected:

        st.warning(
            "The FastAPI backend is unavailable."
        )

        st.code(
            "python -m uvicorn app.main:app --reload",
            language="bash",
        )

        render_chat_history()

        return

    knowledge_base = (
        st.session_state.knowledge_base
    )

    if knowledge_base is not None:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Indexed documents",
            knowledge_base["total_documents"],
        )

        col2.metric(
            "Indexed chunks",
            knowledge_base["total_chunks"],
        )

        col3.metric(
            "Backend",
            "Ready",
        )

    else:

        st.warning(
            "Knowledge base information "
            "could not be retrieved."
        )

    st.divider()

    render_chat(api)


if __name__ == "__main__":

    main()
