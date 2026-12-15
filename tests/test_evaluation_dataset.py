
import pytest

from app.evaluation.schemas import (
    EvaluationQuestion,
    EvaluationDataset,
)


def valid_question():
    return {
        "id": "Q001",
        "question": "What is TCP slow start?",
        "category": "conceptual",
        "domain": "computer_networks",
        "difficulty": "easy",
        "evidence_type": "direct",
        "expected_answerable": True,
        "reference_answer": "Exponential window growth.",
        "required_facts": ["Exponential growth"],
        "relevant_chunk_ids": ["network.pdf::chunk_0"],
        "notes": "",
    }


def valid_dataset():
    return {
        "name": "Test benchmark",
        "version": "1.0",
        "corpus_fingerprint": "a" * 64,
        "corpus_chunk_count": 1,
        "questions": [valid_question()],
    }


def test_valid_question():
    question = EvaluationQuestion.model_validate(
        valid_question()
    )

    assert question.expected_answerable is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("question", "   "),
        ("reference_answer", None),
        ("required_facts", []),
        ("relevant_chunk_ids", []),
        ("evidence_type", "insufficient"),
        ("evidence_type", "distributed"),
        ("category", "unsupported"),
        ("difficulty", "unknown"),
        (
            "relevant_chunk_ids",
            [
                "network.pdf::chunk_0",
                "network.pdf::chunk_0",
            ],
        ),
    ],
)
def test_invalid_question(field, value):
    data = valid_question()
    data[field] = value

    with pytest.raises(ValueError):
        EvaluationQuestion.model_validate(data)


def test_valid_unsupported_question():
    data = valid_question()

    data.update({
        "category": "unsupported",
        "expected_answerable": False,
        "reference_answer": None,
        "required_facts": [],
        "relevant_chunk_ids": [],
        "evidence_type": "insufficient",
    })

    question = EvaluationQuestion.model_validate(data)

    assert question.expected_answerable is False


def test_valid_distributed_evidence():
    data = valid_question()

    data["evidence_type"] = "distributed"

    data["relevant_chunk_ids"] = [
        "network.pdf::chunk_0",
        "network.pdf::chunk_1",
    ]

    question = EvaluationQuestion.model_validate(data)

    assert len(question.relevant_chunk_ids) == 2


def test_valid_dataset():
    dataset = EvaluationDataset.model_validate(
        valid_dataset()
    )

    assert len(dataset.questions) == 1


def test_duplicate_question_ids():
    data = valid_dataset()

    second = valid_question()
    second["question"] = "Explain slow start."

    data["questions"].append(second)

    with pytest.raises(ValueError):
        EvaluationDataset.model_validate(data)


def test_duplicate_questions():
    data = valid_dataset()

    second = valid_question()
    second["id"] = "Q002"

    data["questions"].append(second)

    with pytest.raises(ValueError):
        EvaluationDataset.model_validate(data)


def test_invalid_fingerprint():
    data = valid_dataset()
    data["corpus_fingerprint"] = "invalid"

    with pytest.raises(ValueError):
        EvaluationDataset.model_validate(data)


def test_empty_dataset():
    data = valid_dataset()
    data["questions"] = []

    with pytest.raises(ValueError):
        EvaluationDataset.model_validate(data)


def test_invalid_corpus_count():
    data = valid_dataset()
    data["corpus_chunk_count"] = 0

    with pytest.raises(ValueError):
        EvaluationDataset.model_validate(data)
