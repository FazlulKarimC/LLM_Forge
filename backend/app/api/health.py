"""Health and readiness endpoints."""

import asyncio
import logging

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/")
async def root():
    """Root endpoint — satisfies container health probes."""
    return {"status": "healthy", "service": "llmforge-backend"}


@router.get("/health")
async def health_check():
    """Basic process liveness check without dependency probes."""
    return {"status": "healthy"}


@router.get("/ready")
async def readiness_check(db: AsyncSession = Depends(get_db)):
    """Check core database connectivity and schema readiness."""
    try:
        database = await asyncio.wait_for(_check_database(db), timeout=12)
    except Exception:
        database = "unhealthy: dependency check failed"
    checks = {
        "database": database,
        "models": await _check_models(),
        "rag": "enabled" if settings.RAG_ENABLED else "local_only",
        "task_dispatch": "inline_only",
    }
    ready = database == "healthy"
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ready" if ready else "not_ready",
            "mode": "healthy" if ready else "down",
            "checks": checks,
        },
    )


async def _check_database(db: AsyncSession) -> str:
    """Check database connectivity and required benchmark tables."""
    try:
        from sqlalchemy import text

        await db.execute(text("SELECT 1"))
        capacity = await db.scalar(text("SELECT id FROM evaluation_capacity WHERE id = 1"))
        if capacity != 1:
            return "unhealthy: evaluation capacity missing"
        await db.execute(text("SELECT experiment_id, number, storage_bytes FROM experiment_attempts LIMIT 0"))
        await db.execute(text("SELECT experiment_id, attempt FROM results LIMIT 0"))
        await db.commit()
        return "healthy"
    except Exception:
        await db.rollback()
        return "unhealthy: dependency check failed"


async def _check_models() -> str:
    """Report server provider configuration without making an API call."""
    return "configured" if any(
        (settings.HF_TOKEN, settings.OPENROUTER_API_KEY, settings.GROQ_API_KEY)
    ) else "not_configured"
