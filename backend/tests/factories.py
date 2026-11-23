"""Reusable, checked API resource factories for integration tests."""

from tests.support import bootstrap

CASES = [
    {
        "case_index": 0,
        "name": "Greeting",
        "inputs": {"query": "Hello"},
        "expected_output": "Hello",
        "output": "Hello",
        "checks": [{"name": "exact_match", "passed": True, "score": 1.0}],
    },
    {
        "case_index": 1,
        "name": "Farewell",
        "inputs": {"query": "Goodbye"},
        "expected_output": "different",
        "output": "Goodbye",
        "checks": [{"name": "exact_match", "passed": False, "score": 0.0}],
    },
]


async def create_evaluation_scenario(api, scopes=None):
    app, client, sessions = api
    _, headers = await bootstrap(app, client, "user_alice")
    prompt = (
        await client.post(
            "/api/v1/prompt-library",
            headers=headers,
            json={"name": "Echo", "template_text": "{{query}}"},
        )
    ).json()
    key = (
        await client.post(
            "/api/v1/project-keys",
            headers=headers,
            json={
                "name": "Eval SDK Key",
                "scopes": scopes or ["prompts:read", "evaluations:read", "evaluations:write"],
            },
        )
    ).json()
    sdk_headers = {"Authorization": "Bearer " + key["secret"]}
    submission = {
        "prompt_version_id": prompt["version"]["id"],
        "dataset_name": "Greetings",
        "dataset_fingerprint": "sha256:" + "a" * 64,
        "scoring_fingerprint": "sha256:" + "b" * 64,
        "model": "mock-model",
        "metrics": {"pass_rate": 0.5},
        "results": CASES,
    }
    return app, client, sessions, headers, sdk_headers, prompt, submission
