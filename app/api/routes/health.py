
from fastapi import (
    APIRouter,
    Request,
    Response,
    status,
)

from app.api.schemas.health import (
    ComponentStatus,
    HealthResponse,
    LivenessResponse,
    ReadinessResponse,
)


router = APIRouter(
    prefix="/health",
    tags=["Health"],
)


def get_component_status(
    request: Request,
) -> ComponentStatus:

    state = request.app.state

    return ComponentStatus(
        vectorstore=(
            getattr(state, "vectorstore", None)
            is not None
        ),

        llm=(
            getattr(state, "llm", None)
            is not None
        ),

        rag_chain=(
            getattr(state, "rag_chain", None)
            is not None
        ),

        corrective_graph=(
            getattr(state, "corrective_graph", None)
            is not None
        ),
    )


def is_application_ready(
    request: Request,
    components: ComponentStatus,
) -> bool:

    initialized = getattr(
        request.app.state,
        "ready",
        False,
    )

    return initialized and all(
        components.model_dump().values()
    )


@router.get(
    "",
    response_model=HealthResponse,
    responses={
        503: {
            "model": HealthResponse,
            "description": "Application is not ready.",
        }
    },
)
def health_check(
    request: Request,
    response: Response,
) -> HealthResponse:

    components = get_component_status(request)

    ready = is_application_ready(
        request,
        components,
    )

    if not ready:
        response.status_code = (
            status.HTTP_503_SERVICE_UNAVAILABLE
        )

    return HealthResponse(
        name=request.app.title,

        version=request.app.version,

        status="healthy" if ready else "unhealthy",

        ready=ready,

        startup_time_ms=getattr(
            request.app.state,
            "startup_time_ms",
            None,
        ),

        components=components,
    )


@router.get(
    "/live",
    response_model=LivenessResponse,
)
def liveness_check(
    request: Request,
) -> LivenessResponse:

    return LivenessResponse(
        version=request.app.version,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={
        503: {
            "model": ReadinessResponse,
            "description": "Application is not ready.",
        }
    },
)
def readiness_check(
    request: Request,
    response: Response,
) -> ReadinessResponse:

    components = get_component_status(request)

    ready = is_application_ready(
        request,
        components,
    )

    if not ready:
        response.status_code = (
            status.HTTP_503_SERVICE_UNAVAILABLE
        )

    return ReadinessResponse(
        status="ready" if ready else "not_ready",
        ready=ready,
    )
