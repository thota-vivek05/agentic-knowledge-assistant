
from unittest.mock import patch

import pytest

from langchain_core.documents import Document

from app.graph.grader import (
    ChunkGrade,
    RetrievalGrade,
    format_documents,
    grade_documents,
    validate_grades,
)


def make_document(
    source,
    chunk_index=0,
    text="Test document content.",
):

    return Document(
        page_content=text,
        metadata={
            "source": source,
            "chunk_index": chunk_index,
            "start_page": 1,
            "end_page": 2,
            "type": "pdf",
        },
    )


def make_state(documents):

    return {
        "question": "How does TCP slow start work?",
        "search_query": "TCP slow start",
        "documents": documents,
        "relevant_documents": [],
        "sufficient": False,
        "grade_reason": "",
        "rewrite_count": 0,
        "answer": "",
        "answered": False,
    }


def make_grade(
    retrieval_id,
    relevant=True,
):

    return ChunkGrade(
        retrieval_id=retrieval_id,
        relevant=relevant,
        reason="Test relevance assessment.",
    )


def make_result(
    grades,
    sufficient=True,
):

    return RetrievalGrade(
        grades=grades,
        sufficient=sufficient,
        reason="Test evidence assessment.",
    )


def run_grader(documents, result):

    with patch(
        "app.graph.grader.create_llm"
    ) as mock_llm:

        mock_llm.return_value \
            .with_structured_output.return_value \
            .invoke.return_value = result

        return grade_documents(
            make_state(documents)
        )


def test_unique_retrieval_ids():

    documents = [
        make_document("networks.pdf", 0),
        make_document("os.pdf", 0),
    ]

    formatted = format_documents(documents)

    assert "[Retrieval ID: 0]" in formatted

    assert "[Retrieval ID: 1]" in formatted

    assert formatted.count("Chunk index: 0") == 2


def test_multi_document_chunk_collision():

    documents = [
        make_document(
            "networks.pdf",
            chunk_index=0,
            text="TCP slow start increases cwnd.",
        ),
        make_document(
            "os.pdf",
            chunk_index=0,
            text="Process scheduling algorithms.",
        ),
    ]

    result = make_result(
        [
            make_grade(0, True),
            make_grade(1, False),
        ]
    )

    output = run_grader(documents, result)

    assert output["sufficient"] is True

    assert len(output["relevant_documents"]) == 1

    assert (
        output["relevant_documents"][0]
        .metadata["source"]
    ) == "networks.pdf"


def test_second_document_selected():

    documents = [
        make_document("os.pdf", 0),
        make_document("networks.pdf", 0),
    ]

    result = make_result(
        [
            make_grade(0, False),
            make_grade(1, True),
        ]
    )

    output = run_grader(documents, result)

    assert output["relevant_documents"] == [
        documents[1]
    ]


def test_all_documents_relevant():

    documents = [
        make_document("first.pdf", 0),
        make_document("second.pdf", 0),
    ]

    result = make_result(
        [
            make_grade(0),
            make_grade(1),
        ]
    )

    output = run_grader(documents, result)

    assert output["relevant_documents"] == documents

    assert output["sufficient"] is True


def test_relevant_but_insufficient():

    documents = [
        make_document("networks.pdf")
    ]

    result = make_result(
        [make_grade(0, True)],
        sufficient=False,
    )

    output = run_grader(documents, result)

    assert len(output["relevant_documents"]) == 1

    assert output["sufficient"] is False


def test_no_relevant_documents():

    documents = [
        make_document("unrelated.pdf")
    ]

    result = make_result(
        [make_grade(0, False)],
        sufficient=True,
    )

    output = run_grader(documents, result)

    assert output["relevant_documents"] == []

    assert output["sufficient"] is False


def test_empty_retrieval_skips_llm():

    with patch(
        "app.graph.grader.create_llm"
    ) as mock_llm:

        output = grade_documents(
            make_state([])
        )

        mock_llm.assert_not_called()

    assert output["relevant_documents"] == []

    assert output["sufficient"] is False


def test_valid_grades():

    result = make_result(
        [
            make_grade(0),
            make_grade(1),
        ]
    )

    validate_grades(
        result,
        document_count=2,
    )


def test_missing_grade():

    result = make_result(
        [make_grade(0)]
    )

    with pytest.raises(ValueError):

        validate_grades(
            result,
            document_count=2,
        )


def test_duplicate_grade():

    result = make_result(
        [
            make_grade(0),
            make_grade(0),
        ]
    )

    with pytest.raises(ValueError):

        validate_grades(
            result,
            document_count=2,
        )


def test_unknown_retrieval_id():

    result = make_result(
        [
            make_grade(0),
            make_grade(99),
        ]
    )

    with pytest.raises(ValueError):

        validate_grades(
            result,
            document_count=2,
        )


@pytest.mark.parametrize(
    "ids",
    [
        [0],
        [0, 0],
        [0, 99],
        [0, 1, 2],
    ],
)
def test_invalid_grading_result(ids):

    documents = [
        make_document("first.pdf"),
        make_document("second.pdf"),
    ]

    result = make_result(
        [
            make_grade(retrieval_id)
            for retrieval_id in ids
        ]
    )

    output = run_grader(documents, result)

    assert output["sufficient"] is False

    assert output["relevant_documents"] == []

    assert "Invalid grading result" in (
        output["grade_reason"]
    )


def test_grades_returned_out_of_order():

    documents = [
        make_document("first.pdf"),
        make_document("second.pdf"),
    ]

    result = make_result(
        [
            make_grade(1, False),
            make_grade(0, True),
        ]
    )

    output = run_grader(documents, result)

    assert output["relevant_documents"] == [
        documents[0]
    ]


def test_retrieval_order_preserved():

    documents = [
        make_document("first.pdf"),
        make_document("second.pdf"),
        make_document("third.pdf"),
    ]

    result = make_result(
        [
            make_grade(2, True),
            make_grade(1, False),
            make_grade(0, True),
        ]
    )

    output = run_grader(documents, result)

    assert output["relevant_documents"] == [
        documents[0],
        documents[2],
    ]
