
from typing import Literal

from pydantic import BaseModel, Field


class ComponentStatus(BaseModel):

    vectorstore: bool

    llm: bool

    rag_chain: bool

    corrective_graph: bool


class LivenessResponse(BaseModel):

    status: Literal["alive"] = "alive"

    version: str


class ReadinessResponse(BaseModel):

    status: Literal["ready", "not_ready"]

    ready: bool


class HealthResponse(BaseModel):

    name: str

    version: str

    status: Literal["healthy", "unhealthy"]

    ready: bool

    startup_time_ms: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )

    components: ComponentStatus
