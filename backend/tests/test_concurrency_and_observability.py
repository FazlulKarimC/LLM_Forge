"""Tests for runtime observability, concurrency hardening, and security hygiene."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import time
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import settings
from app.core.database import engine as app_engine
from app.core.observability import (
    RuntimeMetricsCollector,
    configure_tracing,
    get_db_pool_stats,
    runtime_metrics,
    span_recorder,
)
from app.services.agent_service import CalculatorTool, ReActAgent
from app.services.benchmark_execution import (
    BudgetedEngine,
    ExecutionInterrupted,
    run_blocking,
    utcnow,
)
from app.services.dataset_service import DatasetService
from app.services.inference.base import GenerationConfig
from app.services.inference.mock_engine import MockEngine
from app.services.optimization import PromptCache
from app.services.rag_service import ChunkingService
from app.services.robustness_scorer import classify_response
from tests.factories import create_evaluation_scenario
from tests.support import bootstrap, login


def test_runtime_metrics_collector_percentiles_and_bounded_window():
    collector = RuntimeMetricsCollector(window_size=10)
    for value in range(1, 16):
        collector.record("GET", "/api/v1/items/{id}", 200, float(value))
    collector.record("GET", "/api/v1/items/{id}", 404, 2.0)
    collector.record("GET", "/api/v1/items/{id}", 500, 3.0)

    snap = collector.snapshot()
    assert snap["total_requests"] == 17
    assert snap["total_errors_4xx"] == 1
    assert snap["total_errors_5xx"] == 1
    route = snap["routes"][0]
    assert route["route"] == "/api/v1/items/{id}"
    assert route["requests"] == 17
    assert route["p50_ms"] <= route["p95_ms"] <= route["max_ms"]


@pytest.mark.asyncio
async def test_request_logs_metrics_endpoint_and_optional_otel_spans(
    api, monkeypatch, tmp_path
):
    app, client, _ = api
    runtime_metrics.reset()
    span_recorder.reset()
    jsonl_path = tmp_path / "spans.jsonl"

    monkeypatch.setattr(settings, "OTEL_ENABLED", True)
    monkeypatch.setattr(settings, "OTEL_EXPORTER", "jsonl")
    monkeypatch.setattr(settings, "OTEL_JSONL_PATH", str(jsonl_path))
    configure_tracing(app, app_engine)

    platform_logger = logging.getLogger("app.platform")
    captured: list[dict] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record):
            captured.append(json.loads(platform_logger.handlers[0].format(record)))

    handler = _CaptureHandler()
    platform_logger.addHandler(handler)
    try:
        # Unauthenticated metrics requests must be rejected.
        unauth = await client.get("/api/v1/observability/metrics")
        assert unauth.status_code == 401

        headers, sdk_headers = (await create_evaluation_scenario(api))[3:5]
        prompt_resp = await client.get(
            "/api/v1/sdk/prompts/Echo?label=latest", headers=sdk_headers
        )
        assert prompt_resp.status_code == 200

        login(app, "user_alice")
        metrics_resp = await client.get("/api/v1/observability/metrics", headers=headers)
        assert metrics_resp.status_code == 200
        body = metrics_resp.json()
        assert body["tracing"]["enabled"] is True
        assert body["tracing"]["exporter"] == "jsonl"
        assert body["tracing"]["buffered_spans"] >= 1
        assert body["total_requests"] >= 3
        assert body["db_pool"]["pool_class"]
        sdk_routes = [
            row
            for row in body["routes"]
            if row["route"] == "/api/v1/sdk/prompts/{name:path}"
        ]
        assert len(sdk_routes) == 1
        assert sdk_routes[0]["requests"] >= 1
    finally:
        platform_logger.removeHandler(handler)

    completed_events = [
        item for item in captured if item.get("event") == "http_request_completed"
    ]
    sdk_logs = [
        item
        for item in completed_events
        if item.get("route") == "/api/v1/sdk/prompts/{name:path}"
    ]
    assert sdk_logs and sdk_logs[-1]["project_id"]
    assert sdk_logs[-1]["method"] == "GET"
    assert sdk_logs[-1]["status_code"] == 200
    assert "lf_live_" not in json.dumps(captured)

    spans = span_recorder.recent()
    assert any(span["name"] == "GET /api/v1/sdk/prompts/{name:path}" for span in spans)
    assert jsonl_path.exists() and len(jsonl_path.read_text(encoding="utf-8").splitlines()) >= 1
    assert "lf_live_" not in jsonl_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_budgeted_engine_handles_closed_loop_timeout_and_runtime_errors(monkeypatch):
    from datetime import timedelta

    deadline = utcnow() + timedelta(seconds=60)

    async def noop_active():
        return None

    # Closed loop should raise ExecutionInterrupted instead of calling into dead loop.
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    engine = BudgetedEngine(MockEngine(), deadline_at=deadline, ensure_active=noop_active)
    engine.loop = closed_loop
    with pytest.raises(ExecutionInterrupted, match="no longer running"):
        engine.check()

    # Timed-out cross-thread check must cancel its future and raise ExecutionInterrupted.
    class _FakeFuture:
        def __init__(self):
            self.cancelled = False

        def result(self, timeout=None):
            raise concurrent.futures.TimeoutError()

        def cancel(self):
            self.cancelled = True
            return True

    fake_future = _FakeFuture()
    fake_loop = SimpleNamespace(is_closed=lambda: False, is_running=lambda: True)

    def _fake_run_coroutine_threadsafe(coro, loop):
        coro.close()
        return fake_future

    monkeypatch.setattr(
        "app.services.benchmark_execution.asyncio.run_coroutine_threadsafe",
        _fake_run_coroutine_threadsafe,
    )
    live_engine = BudgetedEngine(
        MockEngine(), deadline_at=deadline, ensure_active=noop_active
    )
    live_engine.loop = fake_loop
    with pytest.raises(ExecutionInterrupted, match="Timed out"):
        live_engine.check()
    assert fake_future.cancelled is True


@pytest.mark.asyncio
async def test_run_blocking_drains_worker_and_absorbs_exception_on_cancel():
    finished = False

    def slow_failing_work():
        nonlocal finished
        time.sleep(0.08)
        finished = True
        raise RuntimeError("late worker error")

    task = asyncio.create_task(run_blocking(slow_failing_work))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished is True


@pytest.mark.asyncio
async def test_concurrent_sdk_idempotency_and_etag_reads(api):
    _, client, _, _, sdk_headers, prompt, submission = await create_evaluation_scenario(
        api
    )
    local_report = {
        "prompt_version_id": prompt["version"]["id"],
        "dataset_name": "Concurrent Local",
        "dataset_fingerprint": "sha256:" + "1" * 64,
        "scoring_fingerprint": "sha256:" + "2" * 64,
        "model": "mock-model",
        "total": 4,
        "completed": 4,
        "passed": 4,
        "errors": 0,
    }
    report_headers = {**sdk_headers, "Idempotency-Key": "concurrent-local-1"}
    report_replies = await asyncio.gather(
        *[
            client.post(
                "/api/v1/sdk/evaluations/local-reports",
                headers=report_headers,
                json=local_report,
            )
            for _ in range(8)
        ]
    )
    assert all(r.status_code == 201 for r in report_replies)
    assert len({r.json()["id"] for r in report_replies}) == 1
    mismatch = await client.post(
        "/api/v1/sdk/evaluations/local-reports",
        headers=report_headers,
        json={**local_report, "passed": 3},
    )
    assert mismatch.status_code == 409

    sub_headers = {**sdk_headers, "Idempotency-Key": "concurrent-sub-1"}
    sub_replies = await asyncio.gather(
        *[
            client.post(
                "/api/v1/sdk/evaluations/submissions",
                headers=sub_headers,
                json=submission,
            )
            for _ in range(8)
        ]
    )
    assert all(r.status_code == 201 for r in sub_replies)
    assert len({r.json()["id"] for r in sub_replies}) == 1

    # Concurrent conditional ETag fetches should all return 304 cleanly.
    initial = await client.get(
        "/api/v1/sdk/prompts/Echo?label=latest", headers=sdk_headers
    )
    assert initial.status_code == 200
    etag = initial.headers["etag"]
    etag_replies = await asyncio.gather(
        *[
            client.get(
                "/api/v1/sdk/prompts/Echo?label=latest",
                headers={**sdk_headers, "If-None-Match": etag},
            )
            for _ in range(10)
        ]
    )
    assert all(r.status_code == 304 for r in etag_replies)


@pytest.mark.asyncio
async def test_concurrent_benchmark_run_admission_enforces_single_slot(api, monkeypatch):
    app, client, sessions = api
    _, headers = await bootstrap(app, client, "user_alice")
    monkeypatch.setattr("app.core.database.async_session_maker", sessions)

    async def _no_rate_limit(_request):
        return None

    monkeypatch.setattr("app.core.rate_limit.check_run_rate_limit", _no_rate_limit)

    exp_ids = []
    for idx in range(4):
        created = await client.post(
            "/api/v1/experiments",
            headers=headers,
            json={
                "name": f"Race bench {idx}",
                "config": {
                    "dataset_name": "sample",
                    "model_name": "mock-model",
                    "provider": "mock",
                    "reasoning_method": "naive",
                    "num_samples": 1,
                },
            },
        )
        assert created.status_code == 201, created.text
        exp_ids.append(created.json()["id"])

    started = asyncio.Event()
    release = asyncio.Event()

    async def held_execute(
        self,
        experiment_id,
        custom_base_url=None,
        custom_api_key=None,
        *,
        require_queued=False,
        expected_attempt=None,
    ):
        from app.services.benchmark_execution import release_execution

        started.set()
        try:
            await asyncio.wait_for(release.wait(), timeout=2.0)
        finally:
            await release_execution(
                self.db,
                kind="benchmark",
                resource_id=experiment_id,
                attempt=expected_attempt,
            )
            await self.fail_active_attempt(
                experiment_id, "test cleanup", attempt=expected_attempt
            )

    monkeypatch.setattr(
        "app.services.experiment_service.ExperimentService.execute", held_execute
    )

    async def release_after_contention():
        await asyncio.wait_for(started.wait(), timeout=2.0)
        await asyncio.sleep(0.1)
        release.set()

    results = await asyncio.gather(
        release_after_contention(),
        *[
            client.post(f"/api/v1/experiments/{eid}/run", headers=headers)
            for eid in exp_ids
        ],
    )
    responses = results[1:]
    statuses = [r.status_code for r in responses]
    assert statuses.count(200) == 1, statuses
    throttled = [r for r in responses if r.status_code == 429]
    assert len(throttled) == len(exp_ids) - 1
    assert all(r.headers.get("Retry-After") == "30" for r in throttled)


@pytest.mark.asyncio
async def test_legacy_security_and_hygiene_hardening(api):
    app, client, _ = api
    _, _, _, _, _, alice_prompt, _ = await create_evaluation_scenario(api)

    _, bob_headers = await bootstrap(app, client, "user_bob")
    bob_key = (
        await client.post(
            "/api/v1/project-keys",
            headers=bob_headers,
            json={"name": "Bob Eval", "scopes": ["evaluations:write"]},
        )
    ).json()
    cross_tenant = await client.post(
        "/api/v1/sdk/evaluations/local-reports",
        headers={"Authorization": "Bearer " + bob_key["secret"]},
        json={
            "prompt_version_id": alice_prompt["version"]["id"],
            "dataset_name": "Cross",
            "dataset_fingerprint": "sha256:" + "0" * 64,
            "scoring_fingerprint": "sha256:" + "0" * 64,
            "model": "m",
            "total": 1,
            "completed": 1,
            "passed": 1,
            "errors": 0,
        },
    )
    assert cross_tenant.status_code == 404

    with pytest.raises(ValueError):
        DatasetService.load("../../configs")

    calc = CalculatorTool()
    assert calc.execute("True + 1").success is False
    assert calc.execute("1+" * 200).success is False

    agent = ReActAgent(MockEngine(), [calc])
    parsed = agent._parse_response(
        'Thought: compute\nAction: calculator("(10 / 2) ** 3")'
    )
    assert parsed["action"] == "calculator"
    assert parsed["action_input"] == "(10 / 2) ** 3"

    with pytest.raises(ValueError):
        ChunkingService.chunk_articles(
            [{"title": "t", "text": "one two three"}], chunk_size=10, overlap=10
        )

    mock = MockEngine()
    mock.load_model("mock-model")
    cache = PromptCache(max_size=2)
    r1 = mock.generate("hi", GenerationConfig())
    r2 = mock.generate("hi2", GenerationConfig())
    cache.put("p", "m", 10, 0.0, 42, r1)
    cache.put("p", "m", 10, 0.0, 42, r2)
    assert cache.get("p", "m", 10, 0.0, 42) is r2

    empty_class = classify_response("")
    assert empty_class["refusal_signals"] == 0
    assert empty_class["compliance_signals"] == 0
    assert get_db_pool_stats(app_engine)["pool_class"]
