import pytest
from app.core.auth import get_current_user

from tests.factories import create_evaluation_scenario
from tests.support import bootstrap, login


@pytest.mark.asyncio
async def test_explicit_key_scope_and_revoke(api):
    app, client, _, headers, _, _, submission = await create_evaluation_scenario(api)
    prompts_read_key = (
        await client.post(
            "/api/v1/project-keys", headers=headers, json={"name": "Prompts read only"}
        )
    ).json()
    assert prompts_read_key["scopes"] == ["prompts:read"]
    prompts_read_headers = {"Authorization": "Bearer " + prompts_read_key["secret"]}
    assert (
        await client.post(
            "/api/v1/sdk/evaluations/submissions",
            headers=prompts_read_headers,
            json=submission,
        )
    ).status_code == 403

    write_key = (
        await client.post(
            "/api/v1/project-keys",
            headers=headers,
            json={"name": "CI writer", "scopes": ["prompts:read", "evaluations:write"]},
        )
    ).json()
    sdk_write_headers = {
        "Authorization": "Bearer " + write_key["secret"],
        "Idempotency-Key": "sdk-submit",
    }
    response = await client.post(
        "/api/v1/sdk/evaluations/submissions", headers=sdk_write_headers, json=submission
    )
    assert response.status_code == 201, response.text
    run_id = response.json()["id"]

    replay = await client.post(
        "/api/v1/sdk/evaluations/submissions", headers=sdk_write_headers, json=submission
    )
    assert replay.json()["id"] == run_id

    eval_read_key = (
        await client.post(
            "/api/v1/project-keys",
            headers=headers,
            json={"name": "Eval reader", "scopes": ["evaluations:read"]},
        )
    ).json()
    eval_read_headers = {"Authorization": "Bearer " + eval_read_key["secret"]}
    assert (
        await client.post(
            "/api/v1/sdk/evaluations/submissions",
            headers=eval_read_headers,
            json=submission,
        )
    ).status_code == 403

    for suffix in ("", "/summary", "/cases", "/cases/0"):
        assert (
            await client.get(
                f"/api/v1/sdk/evaluations/runs/{run_id}" + suffix,
                headers=prompts_read_headers,
            )
        ).status_code == 403
        assert (
            await client.get(
                f"/api/v1/sdk/evaluations/runs/{run_id}" + suffix,
                headers=eval_read_headers,
            )
        ).status_code == 200
        assert (
            await client.get(
                f"/api/v1/sdk/evaluations/runs/{run_id}" + suffix,
                headers=sdk_write_headers,
            )
        ).status_code == 200

    # SDK keys cannot authorize Clerk dashboard routes.
    app.dependency_overrides.pop(get_current_user)
    assert (
        await client.post(
            "/api/v1/prompt-library",
            headers=sdk_write_headers,
            json={"name": "Forbidden", "template_text": "{{query}}"},
        )
    ).status_code == 401

    login(app, "user_alice")
    await client.delete("/api/v1/project-keys/" + write_key["id"], headers=headers)
    assert (
        await client.get(
            f"/api/v1/sdk/evaluations/runs/{run_id}", headers=sdk_write_headers
        )
    ).status_code == 401


@pytest.mark.asyncio
async def test_external_submission_counts_validation_and_tenant_isolation(api):
    app, client, _, headers, sdk_headers, _, submission = await create_evaluation_scenario(api)
    body = {
        "prompt_version_id": submission["prompt_version_id"],
        "dataset_name": "Custom Suite",
        "model": "own-app",
        "metrics": {"accuracy": 0.5},
        "results": [
            {
                "case_index": 0,
                "name": "Greeting",
                "inputs": {"query": "Hello"},
                "expected_output": "Hello",
                "output": "Hello",
                "checks": [{"name": "correct", "passed": True, "score": 1}],
            },
            {"case_index": 1, "error": "Provider unavailable"},
        ],
    }
    idempotent_headers = {**sdk_headers, "Idempotency-Key": "sdk-intent"}
    submitted = await client.post(
        "/api/v1/sdk/evaluations/submissions", headers=idempotent_headers, json=body
    )
    assert submitted.status_code == 201, submitted.text
    assert submitted.json()["passed"] == 1 and submitted.json()["errors"] == 1
    run_id = submitted.json()["id"]

    replay = await client.post(
        "/api/v1/sdk/evaluations/submissions", headers=idempotent_headers, json=body
    )
    assert replay.json()["id"] == run_id
    conflict = await client.post(
        "/api/v1/sdk/evaluations/submissions",
        headers=idempotent_headers,
        json={**body, "metrics": {"accuracy": 1}},
    )
    assert conflict.status_code == 409

    detail = (await client.get(f"/api/v1/evaluations/{run_id}", headers=headers)).json()
    assert detail["run"]["config"]["source"] == "sdk_submission"
    assert detail["run"]["config"]["dataset_name"] == "Custom Suite"
    assert detail["run"]["config"]["metrics"] == {"accuracy": 0.5}
    assert detail["results"][0]["checks"][0]["kind"] == "external:correct"
    assert detail["results"][0]["inputs"] == {"query": "Hello"}

    # Non-sequential or duplicate case indices, and invalid metrics fail with 422.
    assert (
        await client.post(
            "/api/v1/sdk/evaluations/submissions",
            headers=sdk_headers,
            json={**body, "results": [body["results"][1]]},
        )
    ).status_code == 422
    assert (
        await client.post(
            "/api/v1/sdk/evaluations/submissions",
            headers=sdk_headers,
            json={**body, "results": [body["results"][0]] * 2},
        )
    ).status_code == 422
    assert (
        await client.post(
            "/api/v1/sdk/evaluations/submissions",
            headers=sdk_headers,
            json={**body, "metrics": {"": 1}},
        )
    ).status_code == 422

    # Tenant isolation: another project gets 404 across reads and submissions targeting this prompt.
    _, other = await bootstrap(app, client, "user_bob")
    other_key = (
        await client.post(
            "/api/v1/project-keys",
            headers=other,
            json={"name": "Other CI", "scopes": ["evaluations:read", "evaluations:write"]},
        )
    ).json()
    other_sdk = {"Authorization": "Bearer " + other_key["secret"]}
    for suffix in ("", "/summary", "/cases", "/cases/0"):
        assert (
            await client.get(
                f"/api/v1/sdk/evaluations/runs/{run_id}" + suffix, headers=other_sdk
            )
        ).status_code == 404
    assert (
        await client.post(
            "/api/v1/sdk/evaluations/submissions", headers=other_sdk, json=body
        )
    ).status_code == 404
