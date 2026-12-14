
import streamlit as st


def format_page_range(
    start_page: int | None,
    end_page: int | None,
) -> str:

    if start_page is None and end_page is None:

        return "Page information unavailable"

    if start_page is None:

        return f"Ending page: {end_page}"

    if end_page is None:

        return f"Starting page: {start_page}"

    if start_page == end_page:

        return f"Page {start_page}"

    return f"Pages {start_page}–{end_page}"


def render_sources(
    sources: list[dict],
) -> None:

    if not sources:

        return

    with st.expander(
        f"📚 Source references ({len(sources)})",
        expanded=False,
    ):

        st.caption(
            "Document chunks used as context "
            "for this response."
        )

        for index, source in enumerate(
            sources,
            start=1,
        ):

            with st.container(border=True):

                st.text(
                    f"{index}. {source['source']}"
                )

                page_range = format_page_range(
                    source.get("start_page"),
                    source.get("end_page"),
                )

                st.caption(
                    f"{page_range} · "
                    f"Chunk {source['chunk_index']}"
                )
