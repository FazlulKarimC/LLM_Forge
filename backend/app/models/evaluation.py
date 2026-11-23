"""Persisted SDK evaluation runs and per-case results (no credentials)."""

from uuid import uuid4
from sqlalchemy import (
    Column,
    String,
    Text,
    Integer,
    Index,
    ForeignKey,
    DateTime,
    JSON,
    UniqueConstraint,
    CheckConstraint,
)
from sqlalchemy.dialects.postgresql import UUID
from app.core.database import Base
from app.models.prompt import now


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued','running','completed','failed','cancelled')",
            name="ck_evaluation_status",
        ),
        Index("ix_evaluation_history", "project_id", "created_at", "id"),
    )
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    project_id = Column(
        UUID(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    prompt_version_id = Column(
        UUID(as_uuid=True), ForeignKey("prompt_versions.id"), nullable=False
    )
    # Snapshot names/settings so history remains useful after renaming/archiving.
    config = Column(JSON, nullable=False)
    status = Column(String(16), nullable=False, default="queued")
    total = Column(Integer, nullable=False)
    completed = Column(Integer, nullable=False, default=0)
    passed = Column(Integer, nullable=False, default=0)
    errors = Column(Integer, nullable=False, default=0)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=now)
    updated_at = Column(
        DateTime(timezone=True), nullable=False, default=now, onupdate=now
    )


class EvaluationResult(Base):
    __tablename__ = "evaluation_case_results"
    __table_args__ = (
        UniqueConstraint("run_id", "case_index", name="uq_evaluation_case"),
    )
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    project_id = Column(
        UUID(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    run_id = Column(
        UUID(as_uuid=True),
        ForeignKey("evaluation_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    case_index = Column(Integer, nullable=False)
    data = Column(JSON, nullable=False)
