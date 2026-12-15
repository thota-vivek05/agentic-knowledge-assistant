
import pytest

from app.chunking.splitter import (
    chunk_pages,
    create_splitter,
    CHUNK_SIZE,
)


def make_page(
    text,
    page,
    source="test.pdf",
    document_type="pdf",
):

    return {
        "text": text,
        "metadata": {
            "source": source,
            "page": page,
            "type": document_type,
        },
    }


def test_empty_input():

    assert chunk_pages([]) == []


def test_empty_pages():

    pages = [
        make_page("", 1),
        make_page("   ", 2),
    ]

    assert chunk_pages(pages) == []


def test_single_page():

    pages = [
        make_page("TCP congestion control.", 1)
    ]

    chunks = chunk_pages(pages)

    assert len(chunks) == 1

    metadata = chunks[0]["metadata"]

    assert metadata["start_page"] == 1

    assert metadata["end_page"] == 1

    assert metadata["start_index"] == 0

    assert metadata["end_index"] == len(
        chunks[0]["text"]
    )


def test_multiple_pages_in_one_chunk():

    pages = [
        make_page("TCP slow start.", 1),
        make_page("TCP congestion avoidance.", 2),
        make_page("TCP fast recovery.", 3),
    ]

    chunks = chunk_pages(pages)

    assert len(chunks) == 1

    assert chunks[0]["metadata"]["start_page"] == 1

    assert chunks[0]["metadata"]["end_page"] == 3



def test_repeated_page_content():

    repeated_text = "A" * 1800

    pages = [
        make_page(repeated_text, 1),
        make_page(repeated_text, 2),
        make_page(repeated_text, 3),
    ]

    chunks = chunk_pages(pages)

    assert len(chunks) == 3

    for index, chunk in enumerate(chunks):

        metadata = chunk["metadata"]

        expected_start = index * (
            len(repeated_text) + 2
        )

        expected_end = (
            expected_start + len(repeated_text)
        )

        assert chunk["text"] == repeated_text

        assert metadata["start_page"] == index + 1

        assert metadata["end_page"] == index + 1

        assert metadata["start_index"] == expected_start

        assert metadata["end_index"] == expected_end


def test_repeated_content_at_chunk_size_limit():

    repeated_text = "A" * CHUNK_SIZE

    pages = [
        make_page(repeated_text, 1),
        make_page(repeated_text, 2),
        make_page(repeated_text, 3),
    ]

    original_text = "\n\n".join(
        page["text"]
        for page in pages
    )

    chunks = chunk_pages(pages)

    assert len(chunks) >= 3

    previous_start = -1

    covered_pages = set()

    for chunk in chunks:

        metadata = chunk["metadata"]

        start = metadata["start_index"]

        end = metadata["end_index"]

        assert start > previous_start

        assert 0 <= start < end <= len(original_text)

        assert original_text[start:end] == chunk["text"]

        assert len(chunk["text"]) <= CHUNK_SIZE

        overlapping_pages = []

        for index in range(len(pages)):

            page_start = index * (CHUNK_SIZE + 2)

            page_end = page_start + CHUNK_SIZE

            if start < page_end and end > page_start:

                overlapping_pages.append(index + 1)

        assert overlapping_pages

        assert metadata["start_page"] == min(
            overlapping_pages
        )

        assert metadata["end_page"] == max(
            overlapping_pages
        )

        covered_pages.update(overlapping_pages)

        previous_start = start

    assert covered_pages == {1, 2, 3}

    assert chunks[0]["metadata"]["start_index"] == 0

    assert chunks[-1]["metadata"]["end_index"] == len(
        original_text
    )



def test_multiple_sources():

    pages = [
        make_page(
            "Computer networks.",
            1,
            source="networks.pdf",
        ),
        make_page(
            "Operating systems.",
            1,
            source="os.pdf",
        ),
    ]

    chunks = chunk_pages(pages)

    assert len(chunks) == 2

    assert {
        chunk["metadata"]["source"]
        for chunk in chunks
    } == {
        "networks.pdf",
        "os.pdf",
    }

    assert all(
        chunk["metadata"]["chunk_index"] == 0
        for chunk in chunks
    )


def test_page_ordering():

    pages = [
        make_page("Third page.", 3),
        make_page("First page.", 1),
        make_page("Second page.", 2),
    ]

    chunks = chunk_pages(pages)

    assert chunks[0]["text"] == (
        "First page.\n\n"
        "Second page.\n\n"
        "Third page."
    )


def test_blank_page_skipped():

    pages = [
        make_page("First page.", 1),
        make_page("", 2),
        make_page("Third page.", 3),
    ]

    chunks = chunk_pages(pages)

    assert len(chunks) == 1

    assert chunks[0]["metadata"]["start_page"] == 1

    assert chunks[0]["metadata"]["end_page"] == 3

    assert chunks[0]["text"] == (
        "First page.\n\nThird page."
    )


def test_chunk_size_limit():

    pages = [
        make_page(
            "TCP congestion control. " * 500,
            1,
        )
    ]

    chunks = chunk_pages(pages)

    assert len(chunks) > 1

    assert all(
        len(chunk["text"]) <= CHUNK_SIZE
        for chunk in chunks
    )


def test_chunk_offsets_match_original_text():

    pages = [
        make_page(
            "TCP slow start. " * 200,
            1,
        ),
        make_page(
            "Congestion avoidance. " * 200,
            2,
        ),
    ]

    original_text = "\n\n".join(
        page["text"].strip()
        for page in pages
    )

    chunks = chunk_pages(pages)

    for chunk in chunks:

        metadata = chunk["metadata"]

        start = metadata["start_index"]

        end = metadata["end_index"]

        assert original_text[start:end] == (
            chunk["text"]
        )


def test_chunk_offsets_increase():

    pages = [
        make_page(
            "Repeated academic content. " * 500,
            1,
        )
    ]

    chunks = chunk_pages(pages)

    offsets = [
        chunk["metadata"]["start_index"]
        for chunk in chunks
    ]

    assert offsets == sorted(offsets)

    assert len(offsets) == len(set(offsets))


def test_image_metadata():

    pages = [
        make_page(
            "Text extracted using OCR.",
            1,
            source="diagram.png",
            document_type="image",
        )
    ]

    chunks = chunk_pages(pages)

    assert chunks[0]["metadata"]["type"] == "image"

    assert chunks[0]["metadata"]["source"] == (
        "diagram.png"
    )


def test_splitter_returns_start_index():

    splitter = create_splitter()

    documents = splitter.create_documents(
        ["TCP slow start."]
    )

    assert documents[0].metadata["start_index"] == 0
