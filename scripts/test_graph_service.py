
from time import perf_counter

from app.graph.edges import MAX_REWRITES
from app.graph.service import (
    get_corrective_graph,
    create_initial_state,
    answer_question_corrective,
)
from app.rag.prompt import NOT_FOUND_MESSAGE


def test_graph_caching() -> None:
    print("\nTEST 1: GRAPH CACHING")
    print("-" * 70)

    graph1 = get_corrective_graph()
    graph2 = get_corrective_graph()

    assert graph1 is graph2, (
        "Compiled graph is not being reused."
    )

    print(f"Graph 1 ID: {id(graph1)}")
    print(f"Graph 2 ID: {id(graph2)}")
    print("Cache information:", get_corrective_graph.cache_info())

    print("PASS: Compiled graph is reused.")


def test_state_isolation() -> None:
    print("\nTEST 2: STATE ISOLATION")
    print("-" * 70)

    state1 = create_initial_state("What is TCP Reno?")
    state2 = create_initial_state("What is TCP Tahoe?")

    assert state1 is not state2
    assert state1["documents"] is not state2["documents"]
    assert (
        state1["relevant_documents"]
        is not state2["relevant_documents"]
    )

    # Simulate modifications during the first request
    state1["rewrite_count"] = 2
    state1["search_query"] = "Modified search query"
    state1["answered"] = True

    # Verify the second request remains unchanged
    assert state2["rewrite_count"] == 0
    assert state2["answered"] is False
    assert state2["search_query"] == "What is TCP Tahoe?"
    assert state2["documents"] == []
    assert state2["relevant_documents"] == []

    print(f"State 1 rewrite count: {state1['rewrite_count']}")
    print(f"State 2 rewrite count: {state2['rewrite_count']}")

    print("PASS: Request states are independent.")


def test_input_validation() -> None:
    print("\nTEST 3: INPUT VALIDATION")
    print("-" * 70)

    invalid_questions = [
        "",
        "   ",
        "\n\t",
    ]

    for question in invalid_questions:
        try:
            answer_question_corrective(question)

        except ValueError as exc:
            print(f"Rejected {question!r}: {exc}")

        else:
            raise AssertionError(
                f"Invalid question was accepted: {question!r}"
            )

    print("PASS: Empty questions are rejected.")


def test_supported_question() -> None:
    print("\nTEST 4: SUPPORTED QUESTION")
    print("-" * 70)

    question = "How does TCP slow start work?"

    print(f"Question: {question}")

    start = perf_counter()

    result = answer_question_corrective(question)

    elapsed = perf_counter() - start

    print(f"\nAnswered: {result['answered']}")
    print(f"Sufficient: {result['sufficient']}")
    print(f"Rewrite count: {result['rewrite_count']}")
    print(f"Retrieved documents: {len(result['documents'])}")
    print(
        f"Relevant documents: "
        f"{len(result['relevant_documents'])}"
    )
    print(f"Execution time: {elapsed:.2f}s")

    print("\nAnswer:")
    print(result["answer"])

    assert result["question"] == question
    assert result["answered"] is True
    assert result["sufficient"] is True
    assert result["answer"].strip()
    assert len(result["relevant_documents"]) > 0
    assert 0 <= result["rewrite_count"] <= MAX_REWRITES
    assert NOT_FOUND_MESSAGE not in result["answer"]

    print("\nPASS: Supported question answered successfully.")


def test_unsupported_question() -> None:
    print("\nTEST 5: UNSUPPORTED QUESTION")
    print("-" * 70)

    question = "How does TCP CUBIC work?"

    print(f"Question: {question}")

    start = perf_counter()

    result = answer_question_corrective(question)

    elapsed = perf_counter() - start

    print(f"\nAnswered: {result['answered']}")
    print(f"Sufficient: {result['sufficient']}")
    print(f"Rewrite count: {result['rewrite_count']}")
    print(f"Maximum rewrites: {MAX_REWRITES}")
    print(f"Final search query: {result['search_query']}")
    print(f"Grade reason: {result['grade_reason']}")
    print(f"Execution time: {elapsed:.2f}s")

    print("\nAnswer:")
    print(result["answer"])

    assert result["question"] == question
    assert result["answered"] is False
    assert result["sufficient"] is False
    assert result["rewrite_count"] == MAX_REWRITES
    assert result["answer"] == NOT_FOUND_MESSAGE

    print("\nPASS: Unsupported question correctly refused.")


def main() -> None:
    print("=" * 70)
    print("CORRECTIVE RAG SERVICE TEST")
    print("=" * 70)

    test_graph_caching()
    test_state_isolation()
    test_input_validation()
    test_supported_question()
    test_unsupported_question()

    print("\n" + "=" * 70)
    print("ALL CORRECTIVE RAG SERVICE TESTS PASSED")
    print("=" * 70)

    print("\nValidated:")
    print("  1. Compiled graph caching")
    print("  2. Independent request states")
    print("  3. Input validation")
    print("  4. Supported-question generation")
    print("  5. Bounded retries and fallback")

    print("\nCheck LangSmith for the corrective_rag traces.")


if __name__ == "__main__":
    main()
