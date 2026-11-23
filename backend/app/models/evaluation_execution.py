"""Idempotency tracking and global capacity mutex."""

from uuid import uuid4
from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID
from app.core.database import Base
from app.models.prompt import now


class EvaluationIdempotency(Base):
    __tablename__ = "evaluation_idempotency"
    __table_args__ = (
        UniqueConstraint(
            "project_id", "actor", "operation", "key", name="uq_evaluation_idempotency"
        ),
    )
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    project_id = Column(
        UUID(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    actor = Column(String(80), nullable=False)
    operation = Column(String(100), nullable=False)
    key = Column(String(128), nullable=False)
    fingerprint = Column(String(64), nullable=False)
    run_id = Column(
        UUID(as_uuid=True),
        ForeignKey("evaluation_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    expires_at = Column(DateTime(timezone=True), nullable=False)


class EvaluationCapacity(Base):
    """A single row serializes global claim admission without long-held locks."""

    __tablename__ = "evaluation_capacity"
    id = Column(Integer, primary_key=True)
