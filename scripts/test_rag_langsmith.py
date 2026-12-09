from app.rag.chain import answer_question


def main() -> None:
    print("=" * 70)
    print("BASELINE RAG LANGSMITH TRACE TEST")
    print("=" * 70)

    question = "How does TCP slow start work?"

    print(f"\nQuestion: {question}")

    result = answer_question(question, k=3)

    print("\nAnswer:")
    print(result["answer"])

    print("\nAnswered:")
    print(result["answered"])

    print("\nRetrieved documents:")

    for document in result["documents"]:
        metadata = document.metadata

        print(
            f"  source={metadata.get('source')} "
            f"pages={metadata.get('start_page')}-"
            f"{metadata.get('end_page')} "
            f"chunk={metadata.get('chunk_index')}"
        )

    assert result["answered"] is True
    assert result["answer"]

    print("\n✓ Baseline RAG completed successfully.")
    print("✓ LangSmith trace should now be available.")


if __name__ == "__main__":
    main()