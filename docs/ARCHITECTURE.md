# LlmForge Architecture

This document describes the verified architecture, database model, API contracts, execution flows, key design decisions, and explicit limitations of **LlmForge**.

---

## 1. System Topology

LlmForge separates a **lightweight hosted control plane** from **local heavy execution**:

```text
[Next.js Frontend (Vercel)] --- Clerk RS256 JWT + X-Project-ID ---+
                                                                    |
[Python SDK / CLI (Local / CI)] --- Project API Key (lf_live_*) ----+---> [FastAPI Backend (HF Spaces Docker)]
                                                                                |                   |
                                                            Async SQLAlchemy    |                   | HTTP Adapters
                                                            (2 pool + 1 ovflw)  |                   v
                                                                                v          HF / OpenRouter / Groq / Custom
                                                                     [Neon PostgreSQL]
                                                                       (18 tables)
```

Optional local RAG (`RAG_ENABLED=true`):
```text
[FastAPI Backend (Local)] ---> Qdrant (http://localhost:6333) + BM25 + Cross-Encoder Reranker
```

No Redis queue, external message broker, separate worker dyno, or hosted object store is used.

---

## 2. Authentication & Multi-Tenancy Model

Workspace membership is owned by LlmForge in PostgreSQL rather than Clerk Organizations:

1. **Dashboard API routes** (`/api/v1/workspaces`, `/prompt-library`, `/project-keys`, `/evaluations`, `/experiments`, `/results`):
   - Authenticated via **Clerk RS256 JWT** (`CLERK_ISSUER_URL`, `CLERK_AUTHORIZED_PARTIES` exact origin match, optional `CLERK_JWT_PUBLIC_KEY` and `CLERK_AUDIENCE`).
   - User bootstrap lazily provisions a `users` row, personal `organizations` row, `organization_memberships` (`owner`), and default `projects` row on first visit.
   - `get_project_context` (`backend/app/core/tenancy.py`) validates `X-Project-ID`, verifies user membership, stores `db.info["project_id"]`, and enables SQLAlchemy ORM session-level scoping across project-owned models.
   - SDK project API keys are rejected (`401`) on Clerk dashboard routes.

2. **SDK API routes** (`/api/v1/sdk/prompts/*`, `/api/v1/sdk/evaluations/*`):
   - Authenticated via SHA-256 hashed bearer secrets (`lf_live_...` stored in `project_api_keys`).
   - `project_id` comes strictly from the database key record; caller-supplied `X-Project-ID` headers are ignored.
   - Four explicit granular scopes are supported:
     - `prompts:read` — fetch/compile prompt releases (`GET /sdk/prompts/*`). Assigned by default.
     - `prompts:write` — create versions and assign/rollback labels (`POST /sdk/prompts`, `PUT /sdk/prompts/{name}/labels/{label}`).
     - `evaluations:read` — inspect submitted evaluation runs/cases (`GET /sdk/evaluations/runs/{id}*`).
     - `evaluations:write` — submit local summaries or per-case results (`POST /sdk/evaluations/local-reports`, `POST /sdk/evaluations/submissions`); also grants read access to `/sdk/evaluations/runs/*`.

---

## 3. Database Schema (PostgreSQL + Alembic)

Head revision: **`s2t3u4v5w6x7`** (destructive cleanup migration following `r1s2t3u4v5w6`, removing retired `evaluation_datasets`, `dataset_revisions`, `evaluators`, `evaluator_versions`, `evaluation_scores`, `evaluation_executions`, `evaluation_checkpoints`, and `worker_heartbeats` tables).

Active **18 tables**:

| Domain | Tables | Purpose |
| --- | --- | --- |
| **Workspaces & Auth** | `users`, `organizations`, `organization_memberships`, `projects`, `project_api_keys` | Tenant hierarchy, role enforcement, SHA-256 SDK credentials |
| **Prompts** | `prompts`, `prompt_versions`, `prompt_labels` | Prompt identities/tags/archive flags, immutable SHA-256 versions (`text`/`chat`), label pointers (`latest` + mutable releases) |
| **SDK Evaluations** | `evaluation_runs`, `evaluation_case_results`, `evaluation_idempotency`, `evaluation_capacity` | Decoupled SDK evaluation runs (`sdk_local` or `sdk_submission`), per-case JSONB payloads, 24-hour idempotency replay/conflict guard, singleton DB health/capacity row (`id=1`) |
| **Benchmarks** | `experiments`, `experiment_attempts`, `runs`, `results`, `benchmark_reservations`, `background_jobs` | Benchmark config/lineage/baseline pins, per-attempt provenance manifests, per-case outputs/traces/graders, aggregated CI/cost metrics, global concurrency slot mutex, sampled LLM judge job status |

Database connection URLs enforce TLS (`sslmode=verify-full` recommended) in production (`ENVIRONMENT != "development"`). Migration commands should target the direct Neon connection string; application runtime defaults to a small pool (`DB_POOL_SIZE=2`, `DB_MAX_OVERFLOW=1`, `DB_POOL_TIMEOUT=10`).

---

## 4. Core Component Flows

### 4.1 Prompt Lifecycle

1. **Authoring & Versioning:** Creating or editing a prompt validates Mustache (`{{variable}}`) or restricted Python (`{variable}`) syntax via `backend/app/services/prompt_templates.py` (disallowing loops, attribute traversal, expressions, or excessive compiled output `> 100,000` chars). `PromptVersion` hashes `(prompt_type, template_text, messages, config, template_format)` with SHA-256; duplicate versions or stale `base_version` writes return `409`.
2. **Release Labels:** `latest` automatically tracks the newest version (read-only). Custom labels such as `production` or `staging` move explicitly (`PUT .../labels/{label}`). Archiving a prompt hides it from SDK lookups while keeping version history accessible.
3. **SDK Consumption:** `LLMForge.get_prompt()` sends `If-None-Match` ETags backed by an in-memory `OrderedDict` LRU cache (`128` entries). Template compilation (`prompt.compile(...)`) executes locally without server round-trips.

### 4.2 Decoupled SDK Evaluations (`evaluate_local` & Option B `submit_evaluation`)

All dataset loading, model invocation, and scoring run inside the user's Python SDK or CI script:

1. **Mode A — Summary-Only Local Reports (`POST /api/v1/sdk/evaluations/local-reports`)**
   - `LLMForge.evaluate_local(...)` compiles prompts locally, invokes user `task` callbacks, runs up to 10 boolean evaluators per case (1–1,000,000 cases in memory), computes deterministic SHA-256 `dataset_fingerprint` (cases sorted by ID) and `scoring_fingerprint` (`scoring_version` + sorted evaluator names), and writes a complete JSON artifact locally before uploading.
   - Server ingestion uses `LocalReportRoute` (`backend/app/core/request_limits.py`) to stream raw UTF-8 body bytes and reject `> 64,000` bytes with `413` prior to JSON parsing.
   - Persists an `EvaluationRun` (`config.source = "sdk_local"`, `reporting = "summary"`) with zero `EvaluationResult` rows.
2. **Mode B — Per-Case Evaluation Submissions (`POST /api/v1/sdk/evaluations/submissions`)**
   - `LLMForge.submit_evaluation(...)` uploads up to **100 cases** (`<= 1 MB`) linking `prompt_version_id` and a logical `dataset_name` (plus optional `dataset_fingerprint` and `scoring_fingerprint`). Each case stores optional `inputs`, `expected_output`, `output`, `error`, external `checks`, `latency_ms`, and token counts in `evaluation_case_results` (`config.source = "sdk_submission"`, `reporting = "cases"`).
   - No hosted `datasets` or `dataset_revisions` table is needed.
3. **Dashboard Comparison & Idempotency**
   - Both ingestion endpoints accept `Idempotency-Key` (`1–128` visible ASCII chars), lock the project (`FOR NO KEY UPDATE`), and atomically commit `EvaluationRun` + `EvaluationIdempotency` (24-hour TTL: matching request fingerprint replays the saved run; mismatched body returns `409`).
   - Compatibility checks (`backend/app/services/local_evaluations.py`): `sdk_local` runs match on identical `(dataset_fingerprint, scoring_fingerprint)`; `sdk_submission` runs match on identical `dataset_name`, `total`, and `dataset_fingerprint` (when present). Case-level comparison (`GET /api/v1/evaluations/{id}/cases?reference_id=...`) classifies cases into `improved`, `regressed`, `unchanged`, and `comparison_errors`.

### 4.3 Benchmark Experiments Execution Flow

```text
POST /experiments/{id}/run
   |-- 1. SSRF / custom URL check (dev only) & rate limit check
   |-- 2. Pre-flight (`validate_benchmark`): checks dataset, num_samples <= 20, RAG_ENABLED, ReAct bounds (<= 5 cases, <= 3 iter), calls <= 20
   |-- 3. `queue_for_execution`: acquires global `benchmark_reservations` slot (1 concurrent benchmark/judge globally) & project retention cap (max 100 retained attempts), increments `current_attempt`
   |-- 4. `db.commit()` (CRITICAL: closes request transaction BEFORE background task starts so pool connections aren't held during provider I/O)
   v
BackgroundTasks -> `_execute_inline(experiment_id, ..., expected_attempt)`
   |-- Opens fresh AsyncSession; loads ExperimentRuntimeBuilder & provider adapter
   |-- Freezes attempt row (`ExperimentAttempt`) & effective execution manifest (`effective_manifest_hash`)
   |-- Loops sequentially over cases:
   |      |-- Checks attempt fence + deadline (300s default) + Stop flag BEFORE provider call
   |      |-- Runs provider inference / ReAct agent / (optional local RAG) OUTSIDE any DB transaction
   |      |-- Scores output (`deterministic-v2` exact/decimal match, safety scorer, optional `PromptCache`)
   |      |-- Writes bounded `Run` row (`<= 65,536` bytes total, fields truncated safely via `benchmark_retention`)
   |-- Evaluates deterministic graders (`GraderEngine`) & statistical `Result` aggregates (Wilson CI, cost estimates)
   |-- Auto-checks pinned baseline (`RegressionService`: McNemar's test + Cohen's h effect size + thresholds)
   |-- Finally: releases global `benchmark_reservations` slot (after draining any issued worker thread)
```

---

## 5. Key Engineering Decisions & Tradeoffs

1. **Single Neon PostgreSQL Database (No Redis/RQ or Vector Cloud Required in Production):**
   - *Why:* Eliminates multi-service cold starts, queue-worker operational failure modes, and broker costs for a single-user deployment on HF Spaces + NeonDB. Global benchmark admission uses a single row lock in `benchmark_reservations`.
   - *Tradeoff:* Benchmarks run sequentially in the FastAPI process via `BackgroundTasks` rather than horizontally scaling across workers.
2. **Provider Adapters Without Runtime Fallback Router (`ProviderRouter` Removed):**
   - *Why:* Silent fallback from one LLM provider to another corrupts scientific benchmark comparisons (`A vs B` model evaluation must test the exact selected provider). Each provider (`hf_api`, `openrouter`, `groq`, `custom`, `mock`) implements `InferenceEngine` directly (`engine_factory.py`); `"auto"` deterministically picks the first configured server adapter at start of run.
3. **Decoupled Per-Case SDK Submissions Alongside Content-Free Summaries:**
   - *Why:* Keeping heavy eval execution local avoids HF Space CPU/RAM limits, while supporting both summary-only uploads (for private data / large suites) and Option B per-case submissions (for rich case-by-case failure inspection without maintaining hosted datasets).
4. **Separate Request Transaction vs Background Session:**
   - *Why:* FastAPI keeps dependency-injected sessions alive until `BackgroundTasks` finish. Explicitly committing the `/run` response transaction before launching `_execute_inline` prevents holding scarce `DB_POOL_SIZE=2` pool connections during 30s LLM HTTP calls.
5. **Dual Check-and-Commit Fencing Without Long Transactions:**
   - Provider HTTP I/O never executes inside a database transaction. Each completed case commits individually behind `(experiment_id, expected_attempt, status == RUNNING)` so **Stop run** cannot lose previously committed cases.

---

## 6. Supported Capability Limits & Explicit Non-Goals

Default application bounds (advertised live by `GET /api/v1/capabilities`):

| Subsystem | Default Bound / Rule |
| --- | --- |
| Hosted benchmarks | Max `20` cases, max `20` provider calls, `300s` run deadline, `30s` HTTP timeout, `1` concurrent slot globally |
| ReAct hosted benchmark | Max `5` cases, max `3` agent iterations, tools limited to `wikipedia_search` & `calculator` unless `RAG_ENABLED=true` |
| Case retention caps | Max `64 KB` per stored case record (`8 KB` prompt/output, `16 KB` agent trace), max `2 MB` per attempt, max `100 MB` & `100` retained attempts per project |
| Local summary reports | Max `64,000` original request bytes (enforced pre-JSON), `1–1,000,000` logical count, up to `20` finite metrics |
| Per-case SDK submissions | Max `100` case results per run, `<= 1 MB` payload, no server-side execution |
| RAG execution | `RAG_ENABLED=false` by default (hosted); requires `RAG_ENABLED=true` and Qdrant locally |

**Explicitly Unsupported:**
- Generic OpenTelemetry / distributed tracing across external microservices (Sentry performance tracing is disabled; observability consists of ReAct traces, per-case I/O inspection, and request-ID JSON logging).
- Multi-worker background scheduling, cron-triggered evaluations, or automatic paid retry/resume after container restart.
- Server-hosted dataset management, browser-based arbitrary Python evaluator code execution, or human review queues.
- Cross-tenant RBAC admin panels (Clerk workspace bootstrap creates single-owner personal workspaces; additional org/project creation is manual via `/settings`).
