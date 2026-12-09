
from functools import lru_cache

from app.graph.edges import MAX_REWRITES
from app.graph.state import GraphState
from app.graph.workflow import build_retry_graph


@lru_cache(maxsize=1)
def get_corrective_graph():
    """
    Compile the corrective RAG graph once and reuse it
    for subsequent requests.
    """
    return build_retry_graph()


def create_initial_state(question: str) -> GraphState:
    """
    Create a fresh graph state for each user question.
    """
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


def answer_question_corrective(question: str) -> GraphState:
    """
    Execute the corrective RAG pipeline.

    Workflow:
        retrieve -> grade -> generate

    If evidence is insufficient:
        rewrite -> retrieve -> grade

    If the retry limit is reached:
        fallback

    Returns the final graph state.
    """

    question = question.strip()

    if not question:
        raise ValueError("Question must not be empty.")

    graph = get_corrective_graph()

    initial_state = create_initial_state(question)

    result = graph.invoke(
        initial_state,
        config={
            "run_name": "corrective_rag",
            "tags": [
                "corrective-rag",
                "langgraph",
            ],
            "metadata": {
                "pipeline": "corrective_rag",
                "max_rewrites": MAX_REWRITES,
                "retrieval_k": 3,
            },
        },
    )

    return result
