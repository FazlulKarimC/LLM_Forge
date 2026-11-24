import json

import httpx
import pytest
from llmforge import LLMForgeError


def test_fetch_conditional_cache_and_revocation(snapshot, sdk_client):
    requests = []

    def handler(request):
        requests.append(request)
        assert request.headers["authorization"] == "Bearer lf_live_SECRET"
        if len(requests) == 1:
            return httpx.Response(200, json=snapshot, headers={"etag": '"one"'})
        if len(requests) == 2:
            assert request.headers["if-none-match"] == '"one"'
            return httpx.Response(304)
        return httpx.Response(401, json={"message": "Revoked"})

    with sdk_client(handler) as forge:
        snapshot = forge.get_prompt("Echo demo")
        assert forge.get_prompt("Echo demo") is snapshot
        assert snapshot.compile(query="{{literal}}") == "{{literal}}"
        assert requests[0].url.params["label"] == "production"
        with pytest.raises(LLMForgeError) as caught:
            forge.get_prompt("Echo demo")
        assert caught.value.status_code == 401 and (not forge._cache)


def test_promotion_refreshes_snapshot(snapshot, sdk_client):
    responses = iter(
        [snapshot, {**snapshot, "version": 2, "template_text": "Hi {{query}}"}]
    )
    with sdk_client(
        lambda request: httpx.Response(
            200, json=next(responses), headers={"etag": '"two"'}
        )
    ) as forge:
        assert forge.get_prompt("Echo demo").version == 1
        assert forge.get_prompt("Echo demo").compile(query="Sam") == "Hi Sam"


def test_network_errors_never_use_cached_prompt(snapshot, sdk_client):
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(200, json=snapshot, headers={"etag": "one"})
        raise httpx.ConnectError("lf_live_SECRET", request=request)

    with sdk_client(handler) as forge:
        forge.get_prompt("Echo demo")
        with pytest.raises(LLMForgeError) as caught:
            forge.get_prompt("Echo demo")
        assert "SECRET" not in str(caught.value) and len(calls) == 2


def test_submission_and_read_request_shape(completed_run, sdk_client):
    requests = []

    def handler(request):
        requests.append(request)
        if request.method == "POST":
            return httpx.Response(201, json={"id": "run-id"})
        return httpx.Response(200, json={"run": completed_run, "results": []})

    with sdk_client(handler) as forge:
        submitted = forge.submit_evaluation(
            "version-id",
            dataset_name="Local QA",
            model="own-model",
            results=[
                {
                    "case_index": 0,
                    "name": "Greeting",
                    "inputs": {"query": "hi"},
                    "expected_output": "a",
                    "output": "a",
                    "checks": [{"name": "contract", "passed": True}],
                }
            ],
            metrics={"latency": 10},
            idempotency_key="sub-1",
        )
        assert submitted == {"id": "run-id"}
        assert requests[0].url.path.endswith("/submissions")
        assert requests[0].headers["Idempotency-Key"] == "sub-1"
        payload = json.loads(requests[0].content)
        assert payload["dataset_name"] == "Local QA"
        assert payload["metrics"] == {"latency": 10}
        result = forge.get_evaluation(submitted["id"])
        assert result.meets_threshold() and result.pass_rate == 1


def test_secrets_are_redacted_from_error(sdk_client):
    with sdk_client(
        lambda request: httpx.Response(
            422, json={"detail": "lf_live_SECRET"}
        )
    ) as forge:
        with pytest.raises(LLMForgeError) as caught:
            forge.submit_local_evaluation(
                "v",
                dataset_name="Local",
                dataset_fingerprint="sha256:" + "0" * 64,
                scoring_fingerprint="sha256:" + "1" * 64,
                model="m",
                total=1,
                completed=1,
                passed=1,
                errors=0,
            )
        assert "SECRET" not in str(caught.value)


def test_sdk_selector_validation(sdk_client):
    with sdk_client(
        lambda request: pytest.fail("Invalid selections must not call server")
    ) as forge:
        with pytest.raises(ValueError):
            forge.get_prompt("Echo", label="production", version=1)
        with pytest.raises(ValueError):
            forge.get_prompt("Echo", version=0)
        for reserved in (".", ".."):
            with pytest.raises(ValueError):
                forge.get_prompt(reserved)
