"""Clerk-authenticated evaluation read, filter, summary, and comparison tests."""

import pytest

from tests.factories import CASES, create_evaluation_scenario
from tests.support import bootstrap


@pytest.mark.asyncio
async def test_evaluation_list_search_summary_and_case_filters(api):
    _, client, _, headers, sdk_headers, _, submission = await create_evaluation_scenario(api)
    payload = {
        **submission,
        "results": [
            {
                **CASES[0],
                "latency_ms": 12.5,
                "tokens_input": 10,
                "tokens_output": 4,
            },
            {
                **CASES[1],
                "error": "Provider timeout",
                "output": None,
                "checks": [],
                "tokens_input": 8,
                "tokens_output": 0,
            },
        ],
    }
    created = await client.post("/api/v1/sdk/evaluations/submissions", headers=sdk_headers, json=payload)
    assert created.status_code == 201, created.text
    run_id = created.json()["id"]

    listed = (await client.get("/api/v1/evaluations", headers=headers, params={"search": "Echo", "status": "completed"})).json()
    assert listed["total"] == 1
    assert listed["items"][0]["id"] == run_id

    missing_search = (await client.get("/api/v1/evaluations", headers=headers, params={"search": "NoSuchPrompt"})).json()
    assert missing_search["total"] == 0

    summary = (await client.get(f"/api/v1/evaluations/{run_id}/summary", headers=headers)).json()
    assert summary["run"]["passed"] == 1
    assert summary["run"]["errors"] == 1
    assert summary["usage"]["generation"]["tokens_input"] == 18
    assert summary["usage"]["generation"]["tokens_output"] == 4
    assert len(summary["score_summary"]) == 1
    assert summary["score_summary"][0]["passed"] == 1

    passed_cases = (await client.get(f"/api/v1/evaluations/{run_id}/cases", headers=headers, params={"filter": "passed"})).json()
    assert passed_cases["total"] == 1 and passed_cases["items"][0]["case_index"] == 0

    error_cases = (await client.get(f"/api/v1/evaluations/{run_id}/cases", headers=headers, params={"filter": "errors"})).json()
    assert error_cases["total"] == 1 and error_cases["items"][0]["case_index"] == 1

    case0 = (await client.get(f"/api/v1/evaluations/{run_id}/cases/0", headers=headers)).json()
    assert case0["inputs"] == {"query": "Hello"} and case0["output"] == "Hello"
    assert (await client.get(f"/api/v1/evaluations/{run_id}/cases/99", headers=headers)).status_code == 404


@pytest.mark.asyncio
async def test_evaluation_comparison_improved_regressed_and_compatibility(api):
    _, client, _, headers, sdk_headers, _, submission = await create_evaluation_scenario(api)
    baseline_resp = await client.post("/api/v1/sdk/evaluations/submissions", headers=sdk_headers, json=submission)
    assert baseline_resp.status_code == 201
    baseline_id = baseline_resp.json()["id"]

    candidate_payload = {
        **submission,
        "model": "candidate-model",
        "results": [
            {**CASES[0], "output": "Wrong", "checks": [{"name": "exact_match", "passed": False, "score": 0.0}]},
            {**CASES[1], "output": "different", "checks": [{"name": "exact_match", "passed": True, "score": 1.0}]},
        ],
    }
    candidate_resp = await client.post("/api/v1/sdk/evaluations/submissions", headers=sdk_headers, json=candidate_payload)
    assert candidate_resp.status_code == 201
    candidate_id = candidate_resp.json()["id"]

    other_suite = await client.post(
        "/api/v1/sdk/evaluations/submissions",
        headers=sdk_headers,
        json={**submission, "dataset_name": "Different Suite", "dataset_fingerprint": "sha256:" + "c" * 64},
    )
    assert other_suite.status_code == 201
    other_id = other_suite.json()["id"]

    compatible_runs = (
        await client.get("/api/v1/evaluations", headers=headers, params={"reference_run_id": baseline_id})
    ).json()
    returned_ids = {item["id"] for item in compatible_runs["items"]}
    assert returned_ids == {baseline_id, candidate_id}

    improved = (
        await client.get(
            f"/api/v1/evaluations/{candidate_id}/cases",
            headers=headers,
            params={"reference_id": baseline_id, "filter": "improved"},
        )
    ).json()
    assert improved["total"] == 1 and improved["items"][0]["case_index"] == 1
    assert improved["comparison_totals"] == {
        "improved": 1,
        "regressed": 1,
        "unchanged": 0,
        "comparison_errors": 0,
    }

    regressed = (
        await client.get(
            f"/api/v1/evaluations/{candidate_id}/cases",
            headers=headers,
            params={"reference_id": baseline_id, "filter": "regressed"},
        )
    ).json()
    assert regressed["total"] == 1 and regressed["items"][0]["case_index"] == 0

    assert (
        await client.get(
            f"/api/v1/evaluations/{candidate_id}/cases",
            headers=headers,
            params={"filter": "improved"},
        )
    ).status_code == 422
    assert (
        await client.get(
            f"/api/v1/evaluations/{candidate_id}/cases",
            headers=headers,
            params={"reference_id": other_id},
        )
    ).status_code == 422


@pytest.mark.asyncio
async def test_evaluation_dashboard_tenant_isolation(api):
    app, client, _, _, sdk_headers, _, submission = await create_evaluation_scenario(api)
    created = await client.post("/api/v1/sdk/evaluations/submissions", headers=sdk_headers, json=submission)
    run_id = created.json()["id"]

    _, other_headers = await bootstrap(app, client, "user_bob")
    assert (await client.get("/api/v1/evaluations", headers=other_headers)).json()["total"] == 0
    for suffix in ("", "/summary", "/cases", "/cases/0"):
        assert (await client.get(f"/api/v1/evaluations/{run_id}" + suffix, headers=other_headers)).status_code == 404
