# LlmForge Python SDK (`llmforge-sdk`)

Synchronous Python `3.10+` client and CLI for fetching versioned prompts, evaluating models/agents locally, enforcing CI pass-rate gates, and uploading summary or per-case results to LlmForge. Install from the repository:

```powershell
python -m pip install -e ./sdk/python
```

Configure environment variables (or pass `base_url=` and `api_key=` to `LLMForge(...)`):

```powershell
$env:LLMFORGE_URL = "http://localhost:8000/api/v1"
$env:LLMFORGE_API_KEY = "<project key from Settings>"
```

Default project keys have `prompts:read`. Create keys with `evaluations:write` (and `evaluations:read` / `prompts:write` as needed) in **Settings -> Project API Keys**.

---

## Prompt Management & Compilation

```python
from llmforge import LLMForge

with LLMForge() as forge:
    # Fetches "production" label by default; caches up to 128 snapshots using ETags.
    prompt = forge.get_prompt("support/answer")
    compiled = prompt.compile(query="I was charged twice")
    print(prompt.version, compiled)

    # Fetch explicit label or version (mutually exclusive):
    staging = forge.get_prompt("support/answer", label="staging")
    pinned = forge.get_prompt("support/answer", version=2)
```

With a `prompts:write` key:

```python
with LLMForge() as forge:
    created = forge.create_prompt(
        "support/answer",
        "Reply in {{language}}: {{query}}",
        config={"temperature": 0},
        tags=["support"],
        commit_message="Add language variable",
        base_version=1,
    )
    forge.set_prompt_label("support/answer", created.version, "staging")
    catalog = forge.list_prompts(tag="support", label="staging", limit=50)
```

`prompt.compile(...)` runs 100% locally and enforces the same variable/Mustache/restricted-fstring rules as the backend. Chat prompts compile into role-ordered `[{"role": ..., "content": ...}]` lists.

---

## Option A: Summary-Only Local Evaluation (`evaluate_local`)

Runs all model calls and evaluator checks in your local Python process, saves the full case-by-case artifact locally (e.g., `artifacts/evaluation.json`), and uploads only a **content-free summary** (`<= 64,000` bytes) to `/api/v1/sdk/evaluations/local-reports`.

```python
from llmforge import LLMForge

cases = [
    {"id": "greeting", "inputs": {"query": "Hello"}, "expected_output": "Hello"},
]

with LLMForge() as forge:
    prompt = forge.get_prompt("Echo", version=1)
    report = forge.evaluate_local(
        prompt,
        cases,
        task=lambda compiled: compiled,  # Replace with your local/hosted LLM or agent call
        evaluators={
            "exact_match": lambda output, case: output == case["expected_output"],
        },
        scoring_version="exact-match-v1",
        dataset_name="Local greetings",
        model="local-echo-demo",
        upload=True,  # Set False to skip server upload
        report_path="artifacts/evaluation.json",
    )
    assert report.meets_threshold(1.0)
```

- **Privacy & Scale:** Supports `1–1,000,000` cases sequentially in memory; neither inputs nor outputs ever leave your machine.
- **Fingerprints:** Automatically computes canonical SHA-256 `dataset_fingerprint` (cases sorted by ID) and `scoring_fingerprint` (sorted evaluator names + `scoring_version`) so compatible runs can be compared in the dashboard.
- **Existing runners:** Call `forge.submit_local_evaluation(prompt_version_id, dataset_name=..., dataset_fingerprint=..., scoring_fingerprint=..., model=..., total=..., completed=..., passed=..., errors=..., metrics={...}, idempotency_key=...)` directly.

---

## Option B: Per-Case Evaluation Upload (`submit_evaluation`)

When you run heavy compute locally (up to `100` cases / `1 MB` payload) and want per-case inputs, expected outputs, model responses, latency, tokens, and check breakdowns inspectable & diffable (`improved` / `regressed`) in the web UI:

```python
from llmforge import LLMForge

with LLMForge() as forge:
    prompt = forge.get_prompt("Echo", version=1)
    run = forge.submit_evaluation(
        prompt.id,
        dataset_name="Custom Support Suite",
        model="gpt-4o-mini",
        dataset_fingerprint="sha256:" + "a" * 64,   # Optional, aids reference matching
        scoring_fingerprint="sha256:" + "b" * 64,   # Optional
        metrics={"avg_latency_ms": 142.0},
        results=[
            {
                "case_index": 0,
                "name": "Refund question",
                "inputs": {"query": "Refund please"},
                "expected_output": "Refund issued",
                "output": "Refund issued",
                "latency_ms": 142.0,
                "tokens_input": 18,
                "tokens_output": 6,
                "checks": [{"name": "exact_match", "passed": True, "score": 1.0}],
            },
        ],
    )
    run_id = run["id"]
    detail = forge.get_evaluation(run_id)
    summary = forge.get_evaluation_summary(run_id)
    cases_page = forge.list_evaluation_cases(run_id, filter="all")
    case_0 = forge.get_evaluation_case(run_id, 0)
```

Reading evaluations requires `evaluations:read` (or `evaluations:write`). Comparing two uploaded runs passes `reference_id=<baseline_run_id>` to `list_evaluation_cases`.

---

## CLI Usage & Exit Codes

The CLI provides a quick provider-free echo gate and offline artifact checker:

```powershell
python -m llmforge evaluate-local --prompt Echo --version 1 --dataset ./cases.json --upload --min-pass-rate 1 --output artifacts/evaluation.json
python -m llmforge check artifacts/evaluation.json --min-pass-rate 1
```

Exit codes:
- `0` — Pass rate met `--min-pass-rate` with zero case errors.
- `1` — Failed quality threshold or one or more case errors.
- `2` — Configuration, network, HTTP, or malformed-report error.

Examples live in [`examples/fetch_prompt.py`](examples/fetch_prompt.py), [`examples/submit_results.py`](examples/submit_results.py), and [`../../docs/examples/evaluation-gate.yml`](../../docs/examples/evaluation-gate.yml).

---

## SDK Development

```powershell
Set-Location sdk\python
..\..\backend\venv\Scripts\python.exe -m pytest -q
```
