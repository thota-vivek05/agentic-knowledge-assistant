
import hashlib
import json

from collections import Counter


REQUIRED_METADATA = {
    "source",
    "chunk_index",
    "start_page",
    "end_page",
    "start_index",
    "end_index",
    "type",
}


def make_chunk_id(metadata: dict) -> str:

    return (
        f"{metadata['source']}::"
        f"chunk_{metadata['chunk_index']}"
    )


def calculate_hash(text: str) -> str:

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def collect_corpus(vectorstore) -> list[dict]:

    records = vectorstore.get(
        include=["documents", "metadatas"]
    )

    ids = records["ids"]

    documents = records["documents"] or []

    metadatas = records["metadatas"] or []

    if not (
        len(ids)
        == len(documents)
        == len(metadatas)
    ):

        raise ValueError(
            "Inconsistent vector store records."
        )

    if not ids:

        raise ValueError(
            "Evaluation corpus is empty."
        )

    chunks = []

    seen_ids = set()

    for stored_id, text, metadata in zip(
        ids,
        documents,
        metadatas,
    ):

        if metadata is None:

            raise ValueError(
                f"Missing metadata: {stored_id}"
            )

        missing = REQUIRED_METADATA - set(metadata)

        if missing:

            raise ValueError(
                f"Missing metadata for {stored_id}: "
                f"{sorted(missing)}"
            )

        if not isinstance(text, str) or not text.strip():

            raise ValueError(
                f"Empty chunk: {stored_id}"
            )

        chunk_id = make_chunk_id(metadata)

        if stored_id != chunk_id:

            raise ValueError(
                f"Chunk ID mismatch: {stored_id}"
            )

        if chunk_id in seen_ids:

            raise ValueError(
                f"Duplicate chunk ID: {chunk_id}"
            )

        if metadata["start_page"] < 1:

            raise ValueError(
                f"Invalid starting page: {chunk_id}"
            )

        if (
            metadata["end_page"]
            < metadata["start_page"]
        ):

            raise ValueError(
                f"Invalid page range: {chunk_id}"
            )

        start = metadata["start_index"]

        end = metadata["end_index"]

        if start < 0 or end <= start:

            raise ValueError(
                f"Invalid offsets: {chunk_id}"
            )

        if end - start != len(text):

            raise ValueError(
                f"Offset length mismatch: {chunk_id}"
            )

        seen_ids.add(chunk_id)

        chunks.append(
            {
                "id": chunk_id,
                "source": metadata["source"],
                "chunk_index": metadata["chunk_index"],
                "start_page": metadata["start_page"],
                "end_page": metadata["end_page"],
                "start_index": start,
                "end_index": end,
                "document_type": metadata["type"],
                "text": text,
                "text_hash": calculate_hash(text),
            }
        )

    return sorted(
        chunks,
        key=lambda chunk: (
            chunk["source"],
            chunk["chunk_index"],
        ),
    )


def build_manifest(chunks: list[dict]) -> dict:

    if not chunks:

        raise ValueError(
            "Cannot build an empty corpus manifest."
        )

    source_counts = Counter(
        chunk["source"]
        for chunk in chunks
    )

    document_types = {}

    for chunk in chunks:

        document_types[chunk["source"]] = (
            chunk["document_type"]
        )

    chunk_records = [
        {
            key: value
            for key, value in chunk.items()
            if key != "text"
        }
        for chunk in chunks
    ]

    chunk_records.sort(
        key=lambda chunk: chunk["id"]
    )

    fingerprint_input = json.dumps(
        chunk_records,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return {
        "corpus_version": "1.0",
        "corpus_hash": calculate_hash(
            fingerprint_input
        ),
        "total_documents": len(source_counts),
        "total_chunks": len(chunks),
        "documents": [
            {
                "source": source,
                "document_type": document_types[source],
                "chunk_count": count,
            }
            for source, count in sorted(
                source_counts.items()
            )
        ],
        "chunks": chunk_records,
    }


def verify_corpus(
    expected_manifest: dict,
    current_manifest: dict,
) -> None:

    if (
        expected_manifest["corpus_hash"]
        != current_manifest["corpus_hash"]
    ):

        raise ValueError(
            "Evaluation corpus has changed. "
            "Review the dataset and relevance labels "
            "before running the benchmark."
        )
