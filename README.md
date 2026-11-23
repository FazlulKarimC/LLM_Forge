# LlmForge

**LlmForge** is a full-stack prompt engineering, local SDK evaluation, and LLM benchmarking platform built around a lightweight hosted control plane and local heavy compute.

It gives you a clean workspace to version prompts with immutable snapshots and release labels, run heavy evaluations on your own hardware through the Python SDK, push summary or per-case results to a central PostgreSQL dashboard, and run bounded multi-provider reasoning benchmarks (Naive, Chain-of-Thought, and ReAct).

---

## What Problems LlmForge Solves

1. **Prompt drift across codebases:** Hardcoded prompt strings lose history and risk silent regressions. LlmForge stores immutable SHA-256 prompt versions (`text` and role-preserving `chat` templates), decouples stable code references via mutable release labels (`production`, `staging`, custom, plus `latest`), and serves snapshots to the SDK with ETag caching.
2. **Evaluating private or large suites without expensive cloud infra:** Instead of executing bulky model pipelines on limited free-tier cloud workers, the Python SDK evaluates your model or agent locally and uploads either **content-free CI gate summaries** or **per-case evaluation records** to LlmForge for dashboard comparison.
3. **Comparing reasoning & model strategies systematically:** Built-in experiment benchmarking compares Naive, Chain-of-Thought (CoT), and ReAct runs across 5 selectable provider adapters with reproducible manifests, deterministic graders, statistical comparisons (Wilson CIs, McNemar's test, Cohen's *h*), and frozen regression baselines.

---

## Core Capabilities

- **Prompt Library (`/prompts`)**
  - Immutable versioned text and multi-role chat prompts with Mustache (`{{var}}`) and restricted Python `{var}` variable validation.
  - Mutable release labels (`production`, `staging`, custom), automatic `latest` pointer, tags/folders, version diffs/rollbacks, and a built-in Playground.
  - Project-scoped SDK reads with ETag (`If-None-Match`) in-memory LRU caching (`128` entries).
- **Local SDK Evaluations & Dashboard Inspection (`/evaluations`)**
  - **Summary-only gate (`evaluate_local` / `submit_local_evaluation` / CLI `llmforge evaluate-local` & `check`):** Executes callbacks locally, writes the full detailed report to disk, and uploads only prompt version ID, SHA-256 dataset/scoring fingerprints, counts, and up to 20 finite metrics (`<= 64,000` bytes) via idempotency-protected `POST /api/v1/sdk/evaluations/local-reports`.
  - **Per-case results (`submit_evaluation`):** Uploads locally evaluated outputs, checks, optional inputs/expected outputs, latency, and token usage (up to 100 cases / 1 MB) via `POST /api/v1/sdk/evaluations/submissions` without requiring hosted dataset storage—enabling per-case inspection and side-by-side improved/regressed diffing in the dashboard.
- **Structured Reasoning Benchmarks (`/experiments`)**
  - Reasoning strategies: **Naive**, **Chain-of-Thought (CoT)** with few-shot examples, and **ReAct** multi-step tool agents (`wikipedia_search`, `calculator`, plus optional `retrieval` when `RAG_ENABLED=true`).
  - User-selectable **Provider Adapters**: Hugging Face Inference API, OpenRouter, Groq, Custom OpenAI-compatible endpoints (development-only, SSRF-validated), and deterministic `MockEngine`. Setting `provider="auto"` selects the first configured server adapter (`HF -> OpenRouter -> Groq`).
  - Bundled diagnostic benchmarks (`sample`, `trivia_qa`, `commonsense_qa`, `multi_hop`, `math_reasoning`, `knowledge_base`, `react_bench`, `prompt_injection`, `jailbreak`, `edge_cases`).
  - Attempt-level provenance (`ExperimentAttempt`, `Result`), deterministic graders (`GraderEngine`), statistical regression gates against pinned baselines, JSON/JSONL streaming export, and optional sampled LLM-as-a-judge scoring.
- **Local-Only Hybrid RAG (`RAG_ENABLED=true`)**
  - Disabled by default (`RAG_ENABLED=false`) on free hosting and advertised live via `GET /api/v1/capabilities`. When enabled locally alongside Qdrant, supports chunking, dense Qdrant search, BM25 lexical search, Reciprocal Rank Fusion (RRF), cross-encoder reranking, and NLI-proxy faithfulness scoring.
- **Multi-Tenant Workspace & Scoped Keys (`/settings`)**
  - Clerk RS256 session authentication mapped to PostgreSQL `users`, `organizations`, `organization_memberships`, and `projects` (`X-Project-ID` isolation).
  - SHA-256 hashed project API keys with explicit granular scopes (`prompts:read`, `prompts:write`, `evaluations:read`, `evaluations:write`).

---

## Architecture & Stack

LlmForge is designed to run cleanly within free-tier hosting constraints plus local developer compute:

```text
+-----------------------------------+        +------------------------------------------+
|     Next.js Frontend (Vercel)     |        |      Local Python SDK / CLI              |
|  Next.js 16 · React 19 · Clerk    |        |  llmforge-sdk (httpx + Pydantic)         |
|  Tailwind v4 · TanStack Query     |        |  Runs model/RAG/eval heavy compute       |
+-----------------+-----------------+        +--------------------+---------------------+
                  |  Clerk JWT + X-Project-ID                     |  Bearer lf_live_* + Idempotency-Key
                  v                                               v
         +--------+-----------------------------------------------+---------+
         |                   FastAPI Backend (HF Spaces)                    |
         |  Workspaces · Prompts · SDK Evaluations · Benchmarks (Inline)    |
         |  Provider Adapters (HF / OpenRouter / Groq / OpenAI / Mock)      |
         +--------+-----------------------------------------------+---------+
                  |                                               |
                  | Async SQLAlchemy (2 pool + 1 overflow)        | Optional (Local RAG_ENABLED=true)
                  v                                               v
         +--------+------------------------+             +--------+---------+
         |    Neon PostgreSQL (Single DB)  |             |   Local Qdrant   |
         |    18 tables · Alembic          |             |   + Embeddings   |
         +---------------------------------+             +------------------+
```

| Layer | Technology | Role |
| --- | --- | --- |
| **Frontend** | Next.js 16, React 19, TypeScript, Tailwind CSS v4, TanStack Query, Clerk | Workspace management, Prompt Workbench, Evaluation diff viewer, Benchmark Studio |
| **Backend** | FastAPI, Python 3.12, Async SQLAlchemy 2, Pydantic v2, Alembic, SciPy/statsmodels | Control plane, auth/scoping, benchmark orchestrator, grading & statistical math |
| **Database** | PostgreSQL (NeonDB in production, SQLite in unit tests) | Single persistent state store (no Redis, no external broker) |
| **SDK / CLI** | `llmforge-sdk` (Python 3.10+, synchronous `httpx`, Pydantic) | Prompt fetching/caching, local evaluation execution, CI gate CLI, result upload |
| **RAG (Optional)** | Qdrant + `qdrant-client`, `rank-bm25`, `sentence-transformers` | Local-only dense + sparse hybrid retrieval (`RAG_ENABLED=true`) |

---

## Quick Start (Local on Windows PowerShell)

### 1. Backend

```powershell
Set-Location backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints.txt
Copy-Item .env.example .env
```

Edit `backend\.env` with your PostgreSQL `DATABASE_URL` and Clerk issuer settings (`CLERK_ISSUER_URL`, `CLERK_AUTHORIZED_PARTIES=http://localhost:3000`). Run migrations and start the server:

```powershell
.\venv\Scripts\python.exe -m alembic upgrade head
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

### 2. Frontend

```powershell
Set-Location frontend
Copy-Item .env.example .env.local
# Add your Clerk NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY and CLERK_SECRET_KEY in .env.local
npm ci
npm run dev
```

Open [http://localhost:3000](http://localhost:3000), sign in with Clerk, and create/select a project.

### 3. Python SDK

```powershell
.\backend\venv\Scripts\python.exe -m pip install -e ./sdk/python
$env:LLMFORGE_URL = "http://localhost:8000/api/v1"
$env:LLMFORGE_API_KEY = "<project key from Settings>"
```

Run a local evaluation gate (`prompts:read` + `evaluations:write` key):

```python
from llmforge import LLMForge

cases = [{"id": "hello", "inputs": {"query": "Hello"}, "expected_output": "Hello"}]
with LLMForge() as forge:
    prompt = forge.get_prompt("Echo", version=1)
    # Option A: upload content-free summary only
    report = forge.evaluate_local(
        prompt,
        cases,
        task=lambda text: text,
        evaluators={"exact_match": lambda out, c: out == c["expected_output"]},
        scoring_version="exact-v1",
        dataset_name="Local greetings",
        model="local-app",
    )
    print("Summary run:", report.id, report.pass_rate)
```

For full architecture contracts, database schema details, testing commands, and known limitations, see:
- [Architecture Guide](docs/ARCHITECTURE.md)
- [Development & Testing Guide](docs/DEVELOPMENT.md)
- [Python SDK Reference](sdk/python/README.md)
- [Backend Package Notes](backend/README.md) & [Frontend Package Notes](frontend/README.md)

---

## Current Limitations

- **Observability is trace-free:** LlmForge records per-case inputs/outputs and **ReAct step traces** (`Thought` / `Action` / `Observation`), plus structured request-ID server logs. It does **not** implement OpenTelemetry/distributed span waterfalls or live production traffic tracing (Sentry tracing is disabled).
- **Bounded single-process benchmark execution:** Benchmarks run inline via FastAPI `BackgroundTasks` inside the API process (`1` global reservation slot, `20` cases / `20` calls max by default, `5` ReAct cases / `3` iterations). A server restart can strand an active attempt (committed per-case rows remain preserved).
- **Local-only RAG & local heavy evaluations:** Hosted deployments keep `RAG_ENABLED=false` and have no hosted dataset storage or server-side evaluation generator/runner—heavy evaluation runs live in the Python SDK.
