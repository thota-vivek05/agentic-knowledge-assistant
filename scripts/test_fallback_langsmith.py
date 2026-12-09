
from app.graph.edges import MAX_REWRITES
from app.graph.state import GraphState
from app.graph.workflow import build_retry_graph
from app.rag.prompt import NOT_FOUND_MESSAGE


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
    print("CORRECTIVE RAG FALLBACK LANGSMITH TEST")
    print("=" * 70)

    question = "How does TCP CUBIC work?"

    print(f"\nQuestion: {question}")

    graph = build_retry_graph()

    initial_state = make_initial_state(question)

    result = graph.invoke(
        initial_state,
        config={
            "run_name": "corrective_rag_fallback",
            "tags": [
                "corrective-rag",
                "langgraph",
                "unsupported-question",
                "fallback",
            ],
            "metadata": {
                "pipeline": "corrective_rag",
                "test_case": "unsupported_question",
                "phase": "6.6B",
                "max_rewrites": MAX_REWRITES,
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
    print(f"Maximum rewrites: {MAX_REWRITES}")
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

    print(
        f"\nRelevant documents: "
        f"{len(result['relevant_documents'])}"
    )

    print("\nFinal answer:")
    print(result["answer"])

    # Validate bounded retry and fallback behavior
    assert result["question"] == question, (
        "Original question was modified."
    )

    assert result["sufficient"] is False, (
        "Unsupported question was marked sufficient."
    )

    assert result["rewrite_count"] == MAX_REWRITES, (
        "Retry limit was not reached correctly."
    )

    assert result["answered"] is False, (
        "Unsupported question was answered."
    )

    assert result["answer"] == NOT_FOUND_MESSAGE, (
        "Incorrect fallback message."
    )

    print("\n" + "=" * 70)
    print("FALLBACK LANGSMITH TRACE TEST PASSED")
    print("=" * 70)

    print("\nValidated:")
    print("  Original question preserved")
    print("  Insufficient evidence detected")
    print("  Bounded query rewriting")
    print("  Retry limit respected")
    print("  Deterministic fallback")

    print(
        "\nCheck LangSmith for the "
        "corrective_rag_fallback trace."
    )


if __name__ == "__main__":
    main()
