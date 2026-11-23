"""SDK evaluations require an explicitly scoped project key."""

from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.project_keys import (
    get_evaluation_project,
    get_evaluation_read_project,
    get_sdk_key,
)
from app.core.request_limits import LocalReportRoute
from app.models.prompt import ProjectAPIKey
from app.schemas.contracts import (
    CasePageResponse,
    CaseResponse,
    EvaluationDetailResponse,
    EvaluationRunResponse,
    EvaluationSummaryResponse,
)
from app.schemas.evaluation import EvaluationSubmission, LocalEvaluationSubmission
from app.services import evaluation_recovery, evaluation_runs

router = APIRouter(tags=["SDK evaluations"])
local_reports_router = APIRouter(route_class=LocalReportRoute)


@router.post("/submissions", status_code=201, response_model=EvaluationRunResponse)
async def submit_results(
    data: EvaluationSubmission,
    request: Request,
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    project_id: UUID = Depends(get_evaluation_project),
    db: AsyncSession = Depends(get_db),
    key: ProjectAPIKey = Depends(get_sdk_key),
):
    return await evaluation_runs.submit_results(
        data,
        db,
        (str(key.id), "submit", idempotency_key)
        if idempotency_key is not None
        else None,
    )


@router.get("/runs/{run_id}", response_model=EvaluationDetailResponse)
async def read_run(
    run_id: UUID,
    project_id: UUID = Depends(get_evaluation_read_project),
    db: AsyncSession = Depends(get_db),
):
    return await evaluation_runs.get_run(run_id, db)


@router.get("/runs/{run_id}/summary", response_model=EvaluationSummaryResponse)
async def run_summary(
    run_id: UUID,
    project_id: UUID = Depends(get_evaluation_read_project),
    db: AsyncSession = Depends(get_db),
):
    return await evaluation_recovery.summary(db, run_id)


@router.get("/runs/{run_id}/cases", response_model=CasePageResponse)
async def run_cases(
    run_id: UUID,
    offset: int = Query(0, ge=0),
    limit: int = Query(25, ge=1, le=100),
    filter: str = Query(
        "all",
        pattern="^(all|passed|failed|errors|improved|regressed|unchanged|comparison_errors)$",
    ),
    reference_id: UUID | None = None,
    project_id: UUID = Depends(get_evaluation_read_project),
    db: AsyncSession = Depends(get_db),
):
    return await evaluation_recovery.cases(
        db, run_id, offset, limit, filter, reference_id
    )


@router.get("/runs/{run_id}/cases/{case_index}", response_model=CaseResponse)
async def read_case(
    run_id: UUID,
    case_index: int,
    project_id: UUID = Depends(get_evaluation_read_project),
    db: AsyncSession = Depends(get_db),
):
    return await evaluation_recovery.case_detail(db, run_id, case_index)


@local_reports_router.post(
    "/local-reports",
    status_code=201,
    response_model=EvaluationRunResponse,
    responses={413: {"description": "Original request body exceeds 64,000 bytes"}},
)
async def submit_local_report(
    data: LocalEvaluationSubmission,
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    project_id: UUID = Depends(get_evaluation_project),
    db: AsyncSession = Depends(get_db),
    key: ProjectAPIKey = Depends(get_sdk_key),
):
    from app.services.local_evaluations import submit_local

    return await submit_local(
        data,
        db,
        (str(key.id), "local-report", idempotency_key)
        if idempotency_key is not None
        else None,
    )


router.include_router(local_reports_router)
