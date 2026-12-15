
from typing import Literal

from pydantic import BaseModel, Field, model_validator


QuestionCategory = Literal[
    "factual",
    "conceptual",
    "comparison",
    "multi_chunk",
    "image_ocr",
    "unsupported",
]

Difficulty = Literal["easy", "medium", "hard"]

EvidenceType = Literal[
    "direct",
    "distributed",
    "contradictory",
    "insufficient",
]


class EvaluationQuestion(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)

    category: QuestionCategory
    domain: str = Field(min_length=1)
    difficulty: Difficulty
    evidence_type: EvidenceType

    expected_answerable: bool

    reference_answer: str | None = None

    required_facts: list[str] = Field(
        default_factory=list
    )

    relevant_chunk_ids: list[str] = Field(
        default_factory=list
    )

    notes: str = ""

    @model_validator(mode="after")
    def validate_question(self):
        if not self.question.strip():
            raise ValueError("Question cannot be blank.")

        if len(set(self.relevant_chunk_ids)) != len(
            self.relevant_chunk_ids
        ):
            raise ValueError("Duplicate relevant chunk IDs.")

        if self.expected_answerable:
            if not self.reference_answer:
                raise ValueError(
                    "Answerable questions require a reference answer."
                )

            if not self.required_facts:
                raise ValueError(
                    "Answerable questions require reference facts."
                )

            if not self.relevant_chunk_ids:
                raise ValueError(
                    "Answerable questions require relevant chunks."
                )

            if self.evidence_type == "insufficient":
                raise ValueError(
                    "Answerable questions cannot have insufficient evidence."
                )

        else:
            if self.reference_answer is not None:
                raise ValueError(
                    "Unanswerable questions cannot have a reference answer."
                )

            if self.required_facts:
                raise ValueError(
                    "Unanswerable questions cannot have required facts."
                )

            if self.evidence_type != "insufficient":
                raise ValueError(
                    "Unanswerable questions require insufficient evidence."
                )

        if self.category == "unsupported":
            if self.expected_answerable:
                raise ValueError(
                    "Unsupported questions cannot be answerable."
                )

        if self.evidence_type == "distributed":
            if len(self.relevant_chunk_ids) < 2:
                raise ValueError(
                    "Distributed evidence requires multiple chunks."
                )

        return self


class EvaluationDataset(BaseModel):
    name: str
    version: str

    corpus_fingerprint: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    corpus_chunk_count: int = Field(gt=0)

    questions: list[EvaluationQuestion] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_dataset(self):
        ids = [
            question.id
            for question in self.questions
        ]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Duplicate evaluation question IDs."
            )

        questions = [
            question.question.strip().casefold()
            for question in self.questions
        ]

        if len(questions) != len(set(questions)):
            raise ValueError(
                "Duplicate evaluation questions."
            )

        return self
