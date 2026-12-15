
import json

from pathlib import Path

from app.evaluation.corpus import (
    collect_corpus,
    build_manifest,
)

from app.vector_store.chroma import (
    create_vectorstore,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT / "evaluation" / "datasets"
)

EXPORT_DIR = (
    PROJECT_ROOT / "evaluation" / "results"
)


def main():

    DATASET_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    EXPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("EVALUATION CORPUS EXPORT")
    print("=" * 70)

    vectorstore = create_vectorstore()

    chunks = collect_corpus(vectorstore)

    manifest = build_manifest(chunks)

    manifest_path = (
        DATASET_DIR / "corpus_manifest.json"
    )

    json_path = (
        EXPORT_DIR / "corpus_export.json"
    )

    text_path = (
        EXPORT_DIR / "corpus_export.txt"
    )

    if manifest_path.exists():

        existing_manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        if (
            existing_manifest["corpus_hash"]
            != manifest["corpus_hash"]
        ):

            raise RuntimeError(
                "Corpus differs from the existing manifest. "
                "Review the changes before replacing "
                "the benchmark corpus."
            )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    json_path.write_text(
        json.dumps(
            chunks,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with text_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for chunk in chunks:

            file.write("=" * 80 + "\n")

            file.write(
                f"CHUNK ID: {chunk['id']}\n"
            )

            file.write(
                f"SOURCE: {chunk['source']}\n"
            )

            file.write(
                f"PAGES: {chunk['start_page']}-"
                f"{chunk['end_page']}\n"
            )

            file.write(
                f"TYPE: {chunk['document_type']}\n"
            )

            file.write("=" * 80 + "\n\n")

            file.write(chunk["text"])

            file.write("\n\n")

    print("\nCorpus summary:")

    for document in manifest["documents"]:

        print(
            f"  {document['source']}: "
            f"{document['chunk_count']} chunks"
        )

    print(
        "\nTotal documents:",
        manifest["total_documents"],
    )

    print(
        "Total chunks:",
        manifest["total_chunks"],
    )

    print(
        "Corpus hash:",
        manifest["corpus_hash"],
    )

    print("\nGenerated files:")

    print(manifest_path)

    print(json_path)

    print(text_path)

    print("\nCORPUS EXPORT SUCCESSFUL")


if __name__ == "__main__":

    main()
