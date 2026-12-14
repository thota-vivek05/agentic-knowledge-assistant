
from fastapi import (
    HTTPException,
    Request,
    status,
)


def require_ready(request: Request) -> None:

    state = request.app.state

    ready = getattr(
        state,
        "ready",
        False,
    )

    required_components = [
        "vectorstore",
        "llm",
        "rag_chain",
        "corrective_graph",
    ]

    components_available = all(
        getattr(state, component, None) is not None
        for component in required_components
    )

    if not ready or not components_available:

        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail="Application is not ready.",
        )
