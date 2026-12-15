from app.evaluation.corpus import (
    build_manifest,
    calculate_hash,
)
import json
from collections import Counter
from pathlib import Path

from app.evaluation.schemas import EvaluationDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVALUATION_DIR = PROJECT_ROOT / "evaluation"

CORPUS_PATH = (
    EVALUATION_DIR / "results" / "corpus_export.json"
)

DATASET_PATH = (
    EVALUATION_DIR / "datasets" / "benchmark_v1.json"
)


def load_corpus(
    path: Path = CORPUS_PATH,
) -> list[dict]:

    with path.open("r", encoding="utf-8-sig") as file:
        corpus = json.load(file)

    if not isinstance(corpus, list) or not corpus:
        raise ValueError(
            "Corpus must be a non-empty list."
        )

    ids = set()

    for chunk in corpus:
        required_fields = {
            "id",
            "source",
            "chunk_index",
            "text",
            "text_hash",
        }

        if not required_fields.issubset(chunk):
            raise ValueError(
                "Corpus chunk is missing required fields."
            )

        chunk_id = chunk["id"]

        if chunk_id in ids:
            raise ValueError(
                f"Duplicate corpus chunk ID: {chunk_id}"
            )

        ids.add(chunk_id)

        expected_id = (
            f"{chunk['source']}::"
            f"chunk_{chunk['chunk_index']}"
        )

        if chunk_id != expected_id:
            raise ValueError(
                f"Invalid chunk ID: {chunk_id}"
            )

        actual_hash = calculate_hash(chunk["text"])

        if actual_hash != chunk["text_hash"]:
            raise ValueError(
                f"Text hash mismatch: {chunk_id}"
            )

    return corpus


def calculate_corpus_fingerprint(
    corpus: list[dict],
) -> str:

    manifest = build_manifest(corpus)

    return manifest["corpus_hash"]

def validate_dataset_against_corpus(
    dataset: EvaluationDataset,
    corpus: list[dict],
) -> None:

    fingerprint = calculate_corpus_fingerprint(
        corpus
    )

    if dataset.corpus_fingerprint != fingerprint:
        raise ValueError(
            "Corpus fingerprint mismatch. "
            "Evaluation labels must be reviewed."
        )

    if dataset.corpus_chunk_count != len(corpus):
        raise ValueError(
            "Corpus chunk count mismatch."
        )

    corpus_ids = {
        chunk["id"]
        for chunk in corpus
    }

    for question in dataset.questions:
        unknown_ids = (
            set(question.relevant_chunk_ids)
            - corpus_ids
        )

        if unknown_ids:
            raise ValueError(
                f"{question.id}: Unknown chunk IDs: "
                f"{sorted(unknown_ids)}"
            )


def load_dataset(
    path: Path = DATASET_PATH,
    corpus_path: Path = CORPUS_PATH,
) -> EvaluationDataset:

    with path.open("r", encoding="utf-8-sig") as file:
        raw_data = json.load(file)

    dataset = EvaluationDataset.model_validate(
        raw_data
    )

    corpus = load_corpus(corpus_path)

    validate_dataset_against_corpus(
        dataset,
        corpus,
    )

    return dataset


def save_dataset(
    dataset: EvaluationDataset,
    path: Path = DATASET_PATH,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        dataset.model_dump_json(indent=2),
        encoding="utf-8",
    )


def summarize_dataset(
    dataset: EvaluationDataset,
) -> dict:

    questions = dataset.questions

    return {
        "total_questions": len(questions),

        "answerable": sum(
            question.expected_answerable
            for question in questions
        ),

        "unanswerable": sum(
            not question.expected_answerable
            for question in questions
        ),

        "categories": dict(Counter(
            question.category
            for question in questions
        )),

        "domains": dict(Counter(
            question.domain
            for question in questions
        )),

        "difficulty": dict(Counter(
            question.difficulty
            for question in questions
        )),

        "evidence_types": dict(Counter(
            question.evidence_type
            for question in questions
        )),
    }
