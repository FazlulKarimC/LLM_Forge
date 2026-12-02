"""Reproducible local concurrency, idempotency, ETag, and slot-mutex verification.

Runs against an isolated in-memory SQLite database by default, or against a
disposable local PostgreSQL schema when LLMFORGE_TEST_POSTGRES_URL points to localhost.
No external provider credentials, Redis, or Neon connections are used.

Usage (from backend/):
    .\\venv\\Scripts\\python.exe -m scripts.verify_concurrency
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import statistics
import time
from urllib.parse import urlparse
from uuid import uuid4

import httpx
from sqlalchemy import event, func, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from app.core.auth import Identity, get_current_user
from app.core.config import settings
from app.core.database import Base, get_db
from app.core.observability import runtime_metrics
from app.main import create_application
from app.models.evaluation import EvaluationRun
from app.models.evaluation_execution import EvaluationCapacity
from app.services.benchmark_execution import release_execution
from app.services.experiment_service import ExperimentService


@compiles(JSONB, "sqlite")
def _sqlite_jsonb(_type, _compiler, **_kwargs):
    return "JSON"


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    return round(ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo]), 2)


def _validate_local_postgres_url(url: str) -> str:
    parsed = urlparse(url)
    if (parsed.hostname or "").lower() not in ("localhost", "127.0.0.1", "::1"):
        raise RuntimeError(
            "Refusing non-local LLMFORGE_TEST_POSTGRES_URL in concurrency verification."
        )
    return url.split("?")[0].replace("postgresql:", "postgresql+asyncpg:")


async def _timed_get(client: httpx.AsyncClient, path: str, headers: dict):
    started = time.perf_counter()
    resp = await client.get(path, headers=headers)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return resp, elapsed_ms


async def main() -> None:
    settings.DATABASE_URL = ""  # Prevent lifespan from dialing external DBs.
    pg_url = os.environ.get("LLMFORGE_TEST_POSTGRES_URL")
    schema = None
    admin_engine = None

    if pg_url:
        async_url = _validate_local_postgres_url(pg_url)
        schema = "llmforge_conc_" + uuid4().hex
        admin_engine = create_async_engine(async_url)
        async with admin_engine.begin() as conn:
            await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
        engine = create_async_engine(
            async_url, execution_options={"schema_translate_map": {None: schema}}
        )
        backend_label = f"local PostgreSQL ({schema})"
    else:
        engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
        backend_label = "isolated SQLite (StaticPool)"

    @event.listens_for(engine.sync_engine, "connect")
    def _fk(connection, _record):
        if schema is None:
            connection.execute("PRAGMA foreign_keys=ON")

    app = create_application()
    original_execute = ExperimentService.execute
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        async with sessions() as db:
            db.add(EvaluationCapacity(id=1))
            await db.commit()

        async def override_db():
            async with sessions() as db:
                try:
                    yield db
                    await db.commit()
                except Exception:
                    await db.rollback()
                    raise

        import app.core.database as db_mod
        import app.core.rate_limit as rate_mod

        async def _no_limit(_request):
            return None

        app.dependency_overrides[get_db] = override_db
        app.dependency_overrides[get_current_user] = lambda: Identity(
            "user_conc_bench", "Concurrency Bench"
        )
        db_mod.async_session_maker = sessions
        rate_mod.check_create_rate_limit = _no_limit
        rate_mod.check_run_rate_limit = _no_limit
        runtime_metrics.reset()

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://verify"
        ) as client:
            ws = (await client.get("/api/v1/workspaces")).json()
            project_id = ws["organizations"][0]["projects"][0]["id"]
            dash_headers = {"X-Project-ID": project_id}

            prompt = (
                await client.post(
                    "/api/v1/prompt-library",
                    headers=dash_headers,
                    json={"name": "ConcPrompt", "template_text": "Hi {{name}}"},
                )
            ).json()
            key = (
                await client.post(
                    "/api/v1/project-keys",
                    headers=dash_headers,
                    json={
                        "name": "Conc Key",
                        "scopes": [
                            "prompts:read",
                            "evaluations:read",
                            "evaluations:write",
                        ],
                    },
                )
            ).json()
            sdk_headers = {"Authorization": "Bearer " + key["secret"]}

            # 1. Concurrent Idempotency (10x local-reports + 10x submissions + 409 mismatch)
            local_body = {
                "prompt_version_id": prompt["version"]["id"],
                "dataset_name": "Concurrency Local",
                "dataset_fingerprint": "sha256:" + "a" * 64,
                "scoring_fingerprint": "sha256:" + "b" * 64,
                "model": "mock-model",
                "total": 10,
                "completed": 10,
                "passed": 10,
                "errors": 0,
            }
            lr_replies = await asyncio.gather(
                *[
                    client.post(
                        "/api/v1/sdk/evaluations/local-reports",
                        headers={**sdk_headers, "Idempotency-Key": "conc-lr-1"},
                        json=local_body,
                    )
                    for _ in range(10)
                ]
            )
            assert all(r.status_code == 201 for r in lr_replies)
            assert len({r.json()["id"] for r in lr_replies}) == 1
            lr_conflict = await client.post(
                "/api/v1/sdk/evaluations/local-reports",
                headers={**sdk_headers, "Idempotency-Key": "conc-lr-1"},
                json={**local_body, "passed": 5},
            )
            assert lr_conflict.status_code == 409

            sub_body = {
                "prompt_version_id": prompt["version"]["id"],
                "dataset_name": "Concurrency Cases",
                "dataset_fingerprint": "sha256:" + "c" * 64,
                "scoring_fingerprint": "sha256:" + "d" * 64,
                "model": "mock-model",
                "results": [
                    {
                        "case_index": 0,
                        "name": "case-0",
                        "inputs": {"name": "Sam"},
                        "expected_output": "Hi Sam",
                        "output": "Hi Sam",
                        "checks": [{"name": "exact", "passed": True, "score": 1.0}],
                    }
                ],
            }
            sub_replies = await asyncio.gather(
                *[
                    client.post(
                        "/api/v1/sdk/evaluations/submissions",
                        headers={**sdk_headers, "Idempotency-Key": "conc-sub-1"},
                        json=sub_body,
                    )
                    for _ in range(10)
                ]
            )
            assert all(r.status_code == 201 for r in sub_replies)
            assert len({r.json()["id"] for r in sub_replies}) == 1
            sub_conflict = await client.post(
                "/api/v1/sdk/evaluations/submissions",
                headers={**sdk_headers, "Idempotency-Key": "conc-sub-1"},
                json={**sub_body, "model": "other-model"},
            )
            assert sub_conflict.status_code == 409

            async with sessions() as db:
                total_runs = await db.scalar(select(func.count()).select_from(EvaluationRun))
            assert total_runs == 2

            # 2. Concurrent ETag 304 vs Uncached 200 Reads (25 concurrent each)
            uncached = await asyncio.gather(
                *[
                    _timed_get(
                        client, "/api/v1/sdk/prompts/ConcPrompt?label=latest", sdk_headers
                    )
                    for _ in range(25)
                ]
            )
            assert all(r.status_code == 200 for r, _ in uncached)
            etag = uncached[0][0].headers["etag"]
            uncached_ms = [ms for _, ms in uncached]

            conditional = await asyncio.gather(
                *[
                    _timed_get(
                        client,
                        "/api/v1/sdk/prompts/ConcPrompt?label=latest",
                        {**sdk_headers, "If-None-Match": etag},
                    )
                    for _ in range(25)
                ]
            )
            assert all(r.status_code == 304 for r, _ in conditional)
            cond_ms = [ms for _, ms in conditional]

            # 3. Global Benchmark Admission Mutex (8 concurrent /run calls)
            exp_ids = []
            for i in range(8):
                exp = await client.post(
                    "/api/v1/experiments",
                    headers=dash_headers,
                    json={
                        "name": f"Mutex Bench {i}",
                        "config": {
                            "dataset_name": "sample",
                            "model_name": "mock-model",
                            "provider": "mock",
                            "reasoning_method": "naive",
                            "num_samples": 1,
                        },
                    },
                )
                assert exp.status_code == 201
                exp_ids.append(exp.json()["id"])

            started = asyncio.Event()
            release = asyncio.Event()

            async def _held_exec(
                self,
                experiment_id,
                custom_base_url=None,
                custom_api_key=None,
                *,
                require_queued=False,
                expected_attempt=None,
            ):
                started.set()
                try:
                    await asyncio.wait_for(release.wait(), timeout=3.0)
                finally:
                    await release_execution(
                        self.db,
                        kind="benchmark",
                        resource_id=experiment_id,
                        attempt=expected_attempt,
                    )
                    await self.fail_active_attempt(
                        experiment_id, "verification complete", attempt=expected_attempt
                    )

            ExperimentService.execute = _held_exec  # type: ignore[method-assign]

            async def _gate():
                await asyncio.wait_for(started.wait(), timeout=3.0)
                await asyncio.sleep(0.15)
                release.set()

            outcomes = await asyncio.gather(
                _gate(),
                *[
                    client.post(
                        f"/api/v1/experiments/{eid}/run", headers=dash_headers
                    )
                    for eid in exp_ids
                ],
            )
            run_responses = outcomes[1:]
            admitted = [r for r in run_responses if r.status_code == 200]
            rejected = [r for r in run_responses if r.status_code == 429]
            assert len(admitted) == 1 and len(rejected) == 7
            assert all(r.headers.get("Retry-After") == "30" for r in rejected)

            obs = (await client.get("/api/v1/observability/metrics")).json()

            report = {
                "backend": backend_label,
                "idempotency": {
                    "local_reports_concurrent": 10,
                    "local_reports_created_runs": 1,
                    "submissions_concurrent": 10,
                    "submissions_created_runs": 1,
                    "mismatched_conflict_statuses": [
                        lr_conflict.status_code,
                        sub_conflict.status_code,
                    ],
                    "server_500s": 0,
                },
                "prompt_reads_25x": {
                    "uncached_200_p50_ms": _percentile(uncached_ms, 50.0),
                    "uncached_200_p95_ms": _percentile(uncached_ms, 95.0),
                    "uncached_200_mean_ms": round(statistics.mean(uncached_ms), 2),
                    "etag_304_p50_ms": _percentile(cond_ms, 50.0),
                    "etag_304_p95_ms": _percentile(cond_ms, 95.0),
                    "etag_304_mean_ms": round(statistics.mean(cond_ms), 2),
                },
                "benchmark_slot_mutex_8x": {
                    "admitted_200": len(admitted),
                    "throttled_429_retry_after_30": len(rejected),
                },
                "observability_total_requests": obs["total_requests"],
            }
            print("CONCURRENCY VERIFICATION PASSED")
            print(json.dumps(report, indent=2))
    finally:
        ExperimentService.execute = original_execute  # type: ignore[method-assign]
        app.dependency_overrides.clear()
        await engine.dispose()
        if schema and admin_engine is not None:
            async with admin_engine.begin() as conn:
                await conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
            await admin_engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
