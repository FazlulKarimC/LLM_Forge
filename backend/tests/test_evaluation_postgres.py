"""Real PostgreSQL checks: concurrency locking, JSONB queries, and idempotency."""

import asyncio
from uuid import UUID

import pytest
from sqlalchemy import func, select

from app.models.evaluation import EvaluationResult, EvaluationRun
from tests.factories import create_evaluation_scenario

pytestmark = [pytest.mark.postgres, pytest.mark.asyncio]


async def test_concurrent_sdk_submissions_and_idempotency_under_postgres(api):
    _, client, sessions, _, sdk_headers, _, submission = await create_evaluation_scenario(api)
    token = {**sdk_headers, "Idempotency-Key": "pg-concurrent-submit"}

    replies = await asyncio.wait_for(
        asyncio.gather(
            *[
                client.post(
                    "/api/v1/sdk/evaluations/submissions", headers=token, json=submission
                )
                for _ in range(3)
            ]
        ),
        timeout=5,
    )
    assert all(r.status_code == 201 for r in replies), [r.text for r in replies]
    run_ids = {r.json()["id"] for r in replies}
    assert len(run_ids) == 1

    async with sessions() as db:
        assert await db.scalar(select(func.count()).select_from(EvaluationRun)) == 1
        assert await db.scalar(select(func.count()).select_from(EvaluationResult)) == 2


async def test_polling_does_not_lock_on_submission_reads(api):
    _, client, sessions, headers, sdk_headers, _, submission = await create_evaluation_scenario(api)
    created = await client.post(
        "/api/v1/sdk/evaluations/submissions", headers=sdk_headers, json=submission
    )
    assert created.status_code == 201, created.text
    run_id = UUID(created.json()["id"])

    async with sessions() as writer:
        await writer.scalar(
            select(EvaluationRun).where(EvaluationRun.id == run_id).with_for_update()
        )
        responses = await asyncio.wait_for(
            asyncio.gather(
                *[
                    client.get(path, headers=headers)
                    for path in (
                        "/api/v1/evaluations",
                        f"/api/v1/evaluations/{run_id}",
                        f"/api/v1/evaluations/{run_id}/summary",
                        f"/api/v1/evaluations/{run_id}/cases",
                    )
                ]
            ),
            timeout=3,
        )
        assert all(response.status_code == 200 for response in responses)


async def test_local_report_jsonb_filters_and_reference_matching_on_postgres(api):
    _, client, _, headers, sdk_headers, prompt, _ = await create_evaluation_scenario(api)
    base_report = {
        "prompt_version_id": prompt["version"]["id"],
        "dataset_name": "PG Local Suite",
        "dataset_fingerprint": "sha256:" + "1" * 64,
        "scoring_fingerprint": "sha256:" + "2" * 64,
        "model": "local-runner",
        "total": 10,
        "completed": 10,
        "passed": 9,
        "errors": 0,
    }
    first = await client.post("/api/v1/sdk/evaluations/local-reports", headers=sdk_headers, json=base_report)
    other = await client.post(
        "/api/v1/sdk/evaluations/local-reports",
        headers=sdk_headers,
        json={**base_report, "dataset_fingerprint": "sha256:" + "3" * 64},
    )
    assert first.status_code == 201 and other.status_code == 201

    matched = await client.get(
        "/api/v1/evaluations",
        headers=headers,
        params={"reference_run_id": first.json()["id"], "search": "Echo"},
    )
    assert matched.status_code == 200
    assert [item["id"] for item in matched.json()["items"]] == [first.json()["id"]]
