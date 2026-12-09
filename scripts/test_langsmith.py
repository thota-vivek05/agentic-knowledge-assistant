import os

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()

    tracing = os.getenv("LANGSMITH_TRACING")
    api_key = os.getenv("LANGSMITH_API_KEY")
    project = os.getenv("LANGSMITH_PROJECT")

    print("=" * 70)
    print("LANGSMITH CONFIGURATION TEST")
    print("=" * 70)

    print(f"\nLANGSMITH_TRACING: {tracing}")
    print(f"LANGSMITH_API_KEY: {'configured' if api_key else 'missing'}")
    print(f"LANGSMITH_PROJECT: {project}")

    assert tracing == "true", (
        "LANGSMITH_TRACING is missing or not set to 'true'."
    )

    assert api_key, (
        "LANGSMITH_API_KEY is missing."
    )

    assert project, (
        "LANGSMITH_PROJECT is missing."
    )

    print("\n✓ LangSmith environment configuration is valid.")


if __name__ == "__main__":
    main()