"""Clerk-authenticated evaluation read routes."""

from uuid import UUID
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.services import evaluation_recovery, evaluation_runs
from app.schemas.contracts import (
    CasePageResponse,
    CaseResponse,
    EvaluationDetailResponse,
    EvaluationPage,
    EvaluationSummaryResponse,
)

router = APIRouter(tags=["Evaluations"])


@router.get("", response_model=EvaluationPage)
async def list_evaluations(
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    reference_run_id: UUID | None = None,
    search: str = Query("", max_length=255),
    status: str | None = Query(
        None, pattern="^(queued|running|completed|failed|cancelled)$"
    ),
    db: AsyncSession = Depends(get_db),
):
    return await evaluation_runs.list_runs(
        db, offset, limit, search, status, reference_run_id
    )


@router.get("/{run_id}", response_model=EvaluationDetailResponse)
async def get_evaluation(run_id: UUID, db: AsyncSession = Depends(get_db)):
    return await evaluation_runs.get_run(run_id, db)


@router.get("/{run_id}/summary", response_model=EvaluationSummaryResponse)
async def run_summary(run_id: UUID, db: AsyncSession = Depends(get_db)):
    return await evaluation_recovery.summary(db, run_id)


@router.get("/{run_id}/cases", response_model=CasePageResponse)
async def run_cases(
    run_id: UUID,
    offset: int = Query(0, ge=0),
    limit: int = Query(25, ge=1, le=100),
    filter: str = Query(
        "all",
        pattern="^(all|passed|failed|errors|improved|regressed|unchanged|comparison_errors)$",
    ),
    reference_id: UUID | None = None,
    db: AsyncSession = Depends(get_db),
):
    return await evaluation_recovery.cases(
        db, run_id, offset, limit, filter, reference_id
    )


@router.get("/{run_id}/cases/{case_index}", response_model=CaseResponse)
async def read_case(run_id: UUID, case_index: int, db: AsyncSession = Depends(get_db)):
    return await evaluation_recovery.case_detail(db, run_id, case_index)
