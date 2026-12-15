
from unittest.mock import Mock

import pytest

from app.evaluation.corpus import (
    make_chunk_id,
    calculate_hash,
    collect_corpus,
    build_manifest,
    verify_corpus,
)


def make_vectorstore():

    vectorstore = Mock()

    vectorstore.get.return_value = {
        "ids": [
            "test.pdf::chunk_0"
        ],
        "documents": [
            "TCP slow start."
        ],
        "metadatas": [
            {
                "source": "test.pdf",
                "chunk_index": 0,
                "start_page": 1,
                "end_page": 2,
                "start_index": 0,
                "end_index": len("TCP slow start."),
                "type": "pdf",
            }
        ],
    }

    return vectorstore


def test_make_chunk_id():

    metadata = {
        "source": "test.pdf",
        "chunk_index": 2,
    }

    assert make_chunk_id(metadata) == (
        "test.pdf::chunk_2"
    )


def test_hash_is_deterministic():

    assert calculate_hash("hello") == (
        calculate_hash("hello")
    )


def test_hash_changes_with_text():

    assert calculate_hash("hello") != (
        calculate_hash("world")
    )


def test_collect_corpus():

    chunks = collect_corpus(
        make_vectorstore()
    )

    assert len(chunks) == 1

    assert chunks[0]["id"] == (
        "test.pdf::chunk_0"
    )

    assert chunks[0]["text"] == (
        "TCP slow start."
    )


def test_empty_corpus():

    vectorstore = make_vectorstore()

    vectorstore.get.return_value = {
        "ids": [],
        "documents": [],
        "metadatas": [],
    }

    with pytest.raises(ValueError):

        collect_corpus(vectorstore)


def test_inconsistent_records():

    vectorstore = make_vectorstore()

    vectorstore.get.return_value[
        "documents"
    ] = []

    with pytest.raises(ValueError):

        collect_corpus(vectorstore)


def test_missing_metadata():

    vectorstore = make_vectorstore()

    del vectorstore.get.return_value[
        "metadatas"
    ][0]["start_index"]

    with pytest.raises(ValueError):

        collect_corpus(vectorstore)


def test_invalid_chunk_id():

    vectorstore = make_vectorstore()

    vectorstore.get.return_value[
        "ids"
    ][0] = "incorrect_id"

    with pytest.raises(ValueError):

        collect_corpus(vectorstore)


def test_invalid_offsets():

    vectorstore = make_vectorstore()

    vectorstore.get.return_value[
        "metadatas"
    ][0]["end_index"] = 100

    with pytest.raises(ValueError):

        collect_corpus(vectorstore)


def test_invalid_page_range():

    vectorstore = make_vectorstore()

    vectorstore.get.return_value[
        "metadatas"
    ][0]["end_page"] = 0

    with pytest.raises(ValueError):

        collect_corpus(vectorstore)


def test_build_manifest():

    chunks = collect_corpus(
        make_vectorstore()
    )

    manifest = build_manifest(chunks)

    assert manifest["total_documents"] == 1

    assert manifest["total_chunks"] == 1

    assert len(manifest["corpus_hash"]) == 64

    assert "text" not in manifest["chunks"][0]


def test_empty_manifest():

    with pytest.raises(ValueError):

        build_manifest([])


def test_manifest_is_deterministic():

    chunks = collect_corpus(
        make_vectorstore()
    )

    assert build_manifest(chunks) == (
        build_manifest(chunks)
    )


def test_verify_unchanged_corpus():

    chunks = collect_corpus(
        make_vectorstore()
    )

    manifest = build_manifest(chunks)

    verify_corpus(manifest, manifest)


def test_detect_changed_corpus():

    chunks = collect_corpus(
        make_vectorstore()
    )

    original = build_manifest(chunks)

    changed = dict(original)

    changed["corpus_hash"] = (
        calculate_hash("changed corpus")
    )

    with pytest.raises(ValueError):

        verify_corpus(
            original,
            changed,
        )
