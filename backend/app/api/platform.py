"""Public, provider-free discovery with no database access or credential state."""

from functools import lru_cache
from typing import get_args

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.auth import Identity, get_current_user
from app.core.build_info import build_identity
from app.core.config import settings
from app.core.database import engine
from app.core.observability import get_db_pool_stats, runtime_metrics, span_recorder
from app.schemas.experiment import InferenceProvider
from app.schemas.prompt import PlaygroundProvider

router = APIRouter()


class HostedBenchmarkProfile(BaseModel):
    max_samples: int
    max_provider_calls: int
    max_seconds: int
    call_timeout_seconds: int
    react_max_samples: int
    react_max_iterations: int
    global_concurrency: int = 1
    provider_concurrency: int = 1
    case_page_size: int = 25
    max_input_bytes: int = 8192
    max_output_bytes: int = 8192
    max_trace_bytes: int = 16384
    max_case_bytes: int = 65536
    max_attempt_bytes: int = 2097152
    max_project_bytes: int = 104857600
    max_project_attempts: int = 100
    rag_enabled: bool = False
    enrichment_enabled: bool = False
    dataset_counts: dict[str, int]


@lru_cache(maxsize=1)
def benchmark_dataset_counts():
    from app.services.dataset_service import DATASET_REGISTRY, DatasetService
    return {name: len(DatasetService.load(name)) for name in [*DATASET_REGISTRY, "sample"]}


class EvaluationCapabilities(BaseModel):
    benchmark_providers: list[InferenceProvider]
    playground_providers: list[PlaygroundProvider]
    external_submissions: bool
    benchmarks: HostedBenchmarkProfile


class VersionMetadata(BaseModel):
    service: str
    api_version: str
    commit: str | None
    build_id: str | None


class RouteLatencySummary(BaseModel):
    method: str
    route: str
    requests: int
    errors_4xx: int
    errors_5xx: int
    p50_ms: float
    p95_ms: float
    avg_ms: float
    max_ms: float


class DatabasePoolStats(BaseModel):
    pool_class: str
    pool_size: int | None
    checked_in: int | None
    checked_out: int | None
    overflow: int | None
    max_overflow: int | None


class TracingStatus(BaseModel):
    enabled: bool
    exporter: str
    buffered_spans: int


class RuntimeMetricsResponse(BaseModel):
    service: str
    environment: str
    uptime_seconds: float
    total_requests: int
    total_errors_4xx: int
    total_errors_5xx: int
    routes: list[RouteLatencySummary]
    db_pool: DatabasePoolStats
    tracing: TracingStatus


@router.get("/capabilities", response_model=EvaluationCapabilities)
async def capabilities():
    return EvaluationCapabilities(
        benchmark_providers=list(InferenceProvider),
        playground_providers=list(get_args(PlaygroundProvider)),
        external_submissions=True,
        benchmarks=HostedBenchmarkProfile(
            max_samples=settings.BENCHMARK_MAX_SAMPLES,
            max_provider_calls=settings.BENCHMARK_MAX_CALLS,
            max_seconds=settings.BENCHMARK_MAX_SECONDS,
            call_timeout_seconds=settings.BENCHMARK_CALL_TIMEOUT_SECONDS,
            react_max_samples=settings.BENCHMARK_REACT_MAX_SAMPLES,
            react_max_iterations=settings.BENCHMARK_REACT_MAX_ITERATIONS,
            rag_enabled=settings.RAG_ENABLED,
            dataset_counts=benchmark_dataset_counts(),
        ),
    )


@router.get("/version", response_model=VersionMetadata)
async def version():
    return VersionMetadata(service="llmforge-backend", api_version=settings.VERSION, **build_identity())


@router.get("/observability/metrics", response_model=RuntimeMetricsResponse)
async def observability_metrics(_identity: Identity = Depends(get_current_user)):
    """Return bounded in-process per-route latencies, error counts, and DB pool telemetry."""
    snapshot = runtime_metrics.snapshot()
    return RuntimeMetricsResponse(
        service="llmforge-backend",
        environment=settings.ENVIRONMENT,
        **snapshot,
        db_pool=DatabasePoolStats(**get_db_pool_stats(engine)),
        tracing=TracingStatus(
            enabled=settings.OTEL_ENABLED,
            exporter=settings.OTEL_EXPORTER,
            buffered_spans=len(span_recorder.recent()),
        ),
    )
