from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.llm.model import create_llm


def main() -> None:
    print("=" * 70)
    print("LANGSMITH TRACE TEST")
    print("=" * 70)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. Answer briefly.",
            ),
            (
                "human",
                "{question}",
            ),
        ]
    )

    llm = create_llm()

    chain = prompt | llm | StrOutputParser()

    question = "What is TCP slow start?"

    print(f"\nQuestion: {question}")

    answer = chain.invoke(
        {"question": question},
        config={
            "run_name": "langsmith_trace_test",
            "tags": ["test", "langsmith"],
            "metadata": {
                "purpose": "Phase 6.2 LangSmith tracing verification"
            },
        },
    )

    print("\nAnswer:")
    print(answer)

    assert answer
    assert isinstance(answer, str)

    print("\n✓ LLM call completed successfully.")
    print("✓ Trace should now be available in LangSmith.")


if __name__ == "__main__":
    main()