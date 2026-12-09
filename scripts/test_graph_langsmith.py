
from app.graph.state import GraphState
from app.graph.workflow import build_retry_graph


def make_initial_state(question: str) -> GraphState:
    return {
        "question": question,
        "search_query": question,
        "documents": [],
        "relevant_documents": [],
        "sufficient": False,
        "grade_reason": "",
        "rewrite_count": 0,
        "answer": "",
        "answered": False,
    }


def main() -> None:
    print("=" * 70)
    print("CORRECTIVE RAG LANGSMITH TRACE TEST")
    print("=" * 70)

    question = "How does TCP slow start work?"

    print(f"\nQuestion: {question}")

    graph = build_retry_graph()

    initial_state = make_initial_state(question)

    result = graph.invoke(
        initial_state,
        config={
            "run_name": "corrective_rag",
            "tags": [
                "corrective-rag",
                "langgraph",
                "supported-question",
            ],
            "metadata": {
                "pipeline": "corrective_rag",
                "test_case": "supported_question",
                "phase": "6.6",
            },
        },
    )

    print("\nFINAL STATE")
    print("-" * 70)

    print(f"Original question: {result['question']}")
    print(f"Final search query: {result['search_query']}")
    print(f"Sufficient: {result['sufficient']}")
    print(f"Grade reason: {result['grade_reason']}")
    print(f"Rewrite count: {result['rewrite_count']}")
    print(f"Answered: {result['answered']}")

    print("\nRetrieved documents:")

    for document in result["documents"]:
        metadata = document.metadata

        print(
            f"  source={metadata.get('source')} "
            f"pages={metadata.get('start_page')}-"
            f"{metadata.get('end_page')} "
            f"chunk={metadata.get('chunk_index')}"
        )

    print("\nRelevant documents:")

    for document in result["relevant_documents"]:
        metadata = document.metadata

        print(
            f"  source={metadata.get('source')} "
            f"pages={metadata.get('start_page')}-"
            f"{metadata.get('end_page')} "
            f"chunk={metadata.get('chunk_index')}"
        )

    print("\nAnswer:")
    print(result["answer"])

    # Validate successful execution
    assert result["question"] == question
    assert result["sufficient"] is True
    assert result["answered"] is True
    assert result["answer"]
    assert len(result["relevant_documents"]) > 0

    print("\n" + "=" * 70)
    print("CORRECTIVE RAG TRACE TEST PASSED")
    print("=" * 70)

    print("\nCheck LangSmith for the corrective_rag trace.")


if __name__ == "__main__":
    main()
