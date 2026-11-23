"""Aggregate results API router."""

from fastapi import APIRouter

from app.api import (
    results_compare,
    results_jobs,
    results_read,
    results_regression,
)
from app.api.results_common import result_to_metrics_response as _result_to_metrics_response

router = APIRouter()

# Static routes are included before parameterized ``/{experiment_id}`` routes.
router.include_router(results_compare.router)
router.include_router(results_jobs.router)
router.include_router(results_read.router)
router.include_router(results_regression.router)
