"""The ergonomic SDK consumes responses conforming to backend-owned OpenAPI."""
import json
from pathlib import Path
import httpx
from jsonschema import Draft202012Validator


def test_summary_cases_and_idempotency(sdk_client):
    calls = []
    schema = json.loads(
        (Path(__file__).resolve().parents[3] / "contracts/openapi.json").read_text()
    )
    run = {
        "id": "00000000-0000-0000-0000-000000000001",
        "prompt_version_id": "00000000-0000-0000-0000-000000000002",
        "config": {"source": "sdk_submission"},
        "status": "completed",
        "total": 1,
        "completed": 1,
        "passed": 1,
        "errors": 0,
        "error": None,
        "created_at": "2026-10-05T00:00:00Z",
        "updated_at": "2026-10-05T00:00:00Z",
    }
    summary = {
        "run": run,
        "results": [],
        "score_summary": [],
        "usage": {
            "generation": {"tokens_input": 10, "tokens_output": 5},
            "judging": {"tokens_input": 0, "tokens_output": 0},
        },
    }
    Draft202012Validator(
        {
            "components": schema["components"],
            "$ref": "#/components/schemas/EvaluationSummaryResponse",
        }
    ).validate(summary)
    page = {
        "items": [],
        "total": 0,
        "offset": 0,
        "limit": 25,
        "comparison_totals": None,
    }
    Draft202012Validator(
        {
            "components": schema["components"],
            "$ref": "#/components/schemas/CasePageResponse",
        }
    ).validate(page)

    def handler(request):
        calls.append(request)
        if request.method == "POST":
            return httpx.Response(201, json=run)
        return httpx.Response(
            200, json=page if request.url.path.endswith("cases") else summary
        )

    with sdk_client(handler) as client:
        assert client.get_evaluation_summary(run["id"])["usage"]["generation"]["tokens_input"] == 10
        assert client.list_evaluation_cases(run["id"])["items"] == []
        client.submit_evaluation(
            run["prompt_version_id"],
            dataset_name="Local QA",
            model="local",
            results=[{"case_index": 0, "output": "ok", "checks": [{"name": "exact", "passed": True}]}],
            idempotency_key="submit-once",
        )
        assert calls[-1].headers["Idempotency-Key"] == "submit-once"
