
from collections import defaultdict

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)


CHUNK_SIZE = 2400
CHUNK_OVERLAP = 360


def create_splitter() -> RecursiveCharacterTextSplitter:

    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )


def chunk_pages(pages: list[dict]) -> list[dict]:

    splitter = create_splitter()

    documents = defaultdict(list)

    for page in pages:

        source = page["metadata"]["source"]

        documents[source].append(page)

    chunks = []

    for source, document_pages in documents.items():

        document_pages.sort(
            key=lambda page: page["metadata"]["page"]
        )

        document_text = ""

        page_boundaries = []

        for page in document_pages:

            page_number = page["metadata"]["page"]

            text = page["text"].strip()

            if not text:

                continue

            if document_text:

                document_text += "\n\n"

            start_position = len(document_text)

            document_text += text

            end_position = len(document_text)

            page_boundaries.append(
                {
                    "page": page_number,
                    "start": start_position,
                    "end": end_position,
                }
            )

        if not document_text:

            continue

        split_documents = splitter.create_documents(
            [document_text]
        )

        previous_start = -1

        for chunk_index, document in enumerate(
            split_documents
        ):

            chunk_text = document.page_content

            chunk_start = document.metadata.get(
                "start_index",
                -1,
            )

            chunk_end = chunk_start + len(chunk_text)

            if (
                chunk_start < 0
                or chunk_start <= previous_start
                or document_text[
                    chunk_start:chunk_end
                ] != chunk_text
            ):

                raise RuntimeError(
                    f"Invalid chunk offset for "
                    f"{source}, chunk {chunk_index}."
                )

            previous_start = chunk_start

            overlapping_pages = [
                boundary["page"]
                for boundary in page_boundaries
                if (
                    chunk_start < boundary["end"]
                    and chunk_end > boundary["start"]
                )
            ]

            if not overlapping_pages:

                raise RuntimeError(
                    f"No page mapping found for "
                    f"{source}, chunk {chunk_index}."
                )

            first_page_metadata = (
                document_pages[0]["metadata"]
            )

            metadata = {
                "source": source,
                "start_page": min(overlapping_pages),
                "end_page": max(overlapping_pages),
                "chunk_index": chunk_index,
                "type": first_page_metadata["type"],
                "start_index": chunk_start,
                "end_index": chunk_end,
            }

            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": metadata,
                }
            )

    return chunks
