import uuid
from datetime import datetime
from sqlalchemy import String, Integer, DateTime, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column
from base import Base


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    thread_id: Mapped[str] = mapped_column(String, index=True)   
    scene_name: Mapped[str] = mapped_column(String)
    run_type: Mapped[str] = mapped_column(String)               
    inputs: Mapped[dict] = mapped_column(JSONB)                 
    metrics: Mapped[dict] = mapped_column(JSONB, default=dict)  
    artifact_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String)                 
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())