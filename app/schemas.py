from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4
from pydantic import BaseModel, Field


class TxSpecModel(BaseModel):
    name: str
    position: tuple[float, float, float]
    orientation: tuple[float, float, float] = (0.0, 0.0, 0.0)


class SessionRecord(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    title: str | None = None
    scene_name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RunRecord(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    session_id: UUID
    run_type: str
    status: str
    threshold_db: float = -95.0
    max_depth: int | None = None
    transmitters_json: list[TxSpecModel] | list[dict[str, Any]]
    rx_pos_json: tuple[float, float, float] | None = None
    metrics_json: dict[str, Any] = Field(default_factory=dict)
    artifact_uri: str | None = None
    error_message: str | None = None
    duration_ms: int | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None


class ToolCallRecord(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    run_id: UUID
    tool_name: str
    call_index: int
    status: str
    input_json: dict[str, Any] = Field(default_factory=dict)
    output_json: dict[str, Any] | None = None
    error_message: str | None = None
    duration_ms: int
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))