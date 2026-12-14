
import streamlit as st

from frontend.api_client import (
    APIClient,
    APIClientError,
)

from frontend.config import (
    SUPPORTED_FILE_TYPES,
    MAX_UPLOAD_SIZE_MB,
)


def refresh_knowledge_base(
    api: APIClient,
) -> None:

    try:

        st.session_state.knowledge_base = (
            api.list_documents()
        )

        st.session_state.knowledge_base_error = None

    except APIClientError as exc:

        st.session_state.knowledge_base = None

        st.session_state.knowledge_base_error = (
            exc.message
        )


def render_upload_results() -> None:

    results = st.session_state.upload_results

    if not results:

        return

    successful = sum(
        result["success"]
        for result in results
    )

    failed = len(results) - successful

    st.caption(
        f"Upload results: "
        f"{successful} successful, "
        f"{failed} failed."
    )

    for result in results:

        if result["success"]:

            st.success(
                f"{result['source']}: "
                f"{result['chunks_indexed']} chunks indexed."
            )

            st.caption(
                f"Processed {result['pages_processed']} "
                f"page(s) in "
                f"{result['execution_time_ms'] / 1000:.2f}s"
            )

        else:

            st.error(
                f"{result['source']}: "
                f"{result['error']}"
            )

            if result.get("request_id"):

                st.caption(
                    f"Request ID: {result['request_id']}"
                )

    if st.button(
        "Dismiss upload results",
        key="dismiss_upload_results",
    ):

        st.session_state.upload_results = []

        st.rerun()


def render_document_upload(
    api: APIClient,
) -> None:

    st.subheader("Upload documents")

    uploaded_files = st.file_uploader(
        "Select PDF files or images",
        type=SUPPORTED_FILE_TYPES,
        accept_multiple_files=True,
        key=(
            f"document_upload_"
            f"{st.session_state.upload_widget_version}"
        ),
        help=(
            "Upload academic notes, scanned PDFs "
            "or images containing text."
        ),
    )

    st.caption(
        f"Maximum file size: {MAX_UPLOAD_SIZE_MB} MiB"
    )

    existing_documents = (
        st.session_state.knowledge_base or {}
    ).get("documents", [])

    existing_sources = {
        document["source"]
        for document in existing_documents
    }

    duplicate_sources = sorted({
        file.name.strip()
        for file in uploaded_files
        if file.name.strip() in existing_sources
    })

    allow_replacement = True

    if duplicate_sources:

        st.warning(
            "Existing documents with the same "
            "filename will be replaced."
        )

        for source in duplicate_sources:

            st.text(source)

        allow_replacement = st.checkbox(
            "Allow replacement of existing documents",
            key="allow_document_replacement",
        )

    upload_clicked = st.button(
        "Upload and index",
        type="primary",
        width="stretch",
        disabled=(
            not uploaded_files
            or not allow_replacement
        ),
    )

    if upload_clicked:

        results = []

        progress = st.progress(
            0.0,
            text="Preparing documents...",
        )

        total_files = len(uploaded_files)

        for index, file in enumerate(
            uploaded_files,
            start=1,
        ):

            progress.progress(
                (index - 1) / total_files,
                text=(
                    f"Processing {index}/{total_files}: "
                    f"{file.name}"
                ),
            )

            try:

                result = api.upload_document(
                    filename=file.name,
                    content=file.getvalue(),
                    content_type=(
                        file.type
                        or "application/octet-stream"
                    ),
                )

                results.append(
                    {
                        **result,
                        "success": True,
                    }
                )

            except APIClientError as exc:

                results.append(
                    {
                        "source": file.name,
                        "success": False,
                        "error": exc.message,
                        "request_id": exc.request_id,
                    }
                )

            progress.progress(
                index / total_files,
                text=(
                    f"Processed {index}/{total_files} files"
                ),
            )

        st.session_state.upload_results = results

        st.session_state.upload_widget_version += 1

        refresh_knowledge_base(api)

        st.rerun()

    render_upload_results()


def render_delete_confirmation(
    api: APIClient,
) -> None:

    source = st.session_state.pending_delete

    if source is None:

        return

    st.warning(
        "Delete this document and all its indexed chunks?"
    )

    st.text(source)

    confirm_col, cancel_col = st.columns(2)

    confirm = confirm_col.button(
        "Confirm",
        type="primary",
        key="confirm_document_delete",
        width="stretch",
    )

    cancel = cancel_col.button(
        "Cancel",
        key="cancel_document_delete",
        width="stretch",
    )

    if cancel:

        st.session_state.pending_delete = None

        st.rerun()

    if confirm:

        try:

            result = api.delete_document(source)

            st.session_state.document_notice = {
                "success": True,
                "message": (
                    f"Deleted {source}. "
                    f"{result['chunks_deleted']} chunks removed."
                ),
            }

        except APIClientError as exc:

            st.session_state.document_notice = {
                "success": False,
                "message": exc.message,
                "request_id": exc.request_id,
            }

        st.session_state.pending_delete = None

        refresh_knowledge_base(api)

        st.rerun()


def render_knowledge_base(
    api: APIClient,
) -> None:

    st.subheader("Knowledge base")

    if st.button(
        "Refresh knowledge base",
        width="stretch",
        key="refresh_knowledge_base",
    ):

        refresh_knowledge_base(api)

    notice = st.session_state.document_notice

    if notice:

        if notice["success"]:

            st.success(notice["message"])

        else:

            st.error(notice["message"])

            if notice.get("request_id"):

                st.caption(
                    f"Request ID: {notice['request_id']}"
                )

        st.session_state.document_notice = None

    if st.session_state.knowledge_base_error:

        st.error(
            st.session_state.knowledge_base_error
        )

        return

    knowledge_base = st.session_state.knowledge_base

    if knowledge_base is None:

        st.info(
            "Knowledge base information is unavailable."
        )

        return

    col1, col2 = st.columns(2)

    col1.metric(
        "Documents",
        knowledge_base["total_documents"],
    )

    col2.metric(
        "Chunks",
        knowledge_base["total_chunks"],
    )

    documents = knowledge_base["documents"]

    if not documents:

        st.info(
            "Upload documents to start asking questions."
        )

        return

    for document in documents:

        source = document["source"]

        icon = (
            "📄"
            if document["document_type"] == "pdf"
            else "🖼️"
        )

        with st.container(border=True):

            name_col, delete_col = st.columns(
                [5, 1]
            )

            with name_col:

                st.text(f"{icon} {source}")

                st.caption(
                    f"{document['chunk_count']} chunks"
                )

            with delete_col:

                if st.button(
                    "🗑️",
                    key=f"delete_{source}",
                    help=f"Delete {source}",
                    disabled=(
                        st.session_state.pending_delete
                        is not None
                    ),
                ):

                    st.session_state.pending_delete = (
                        source
                    )

                    st.rerun()

    render_delete_confirmation(api)
