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
[FastAPI Backend (Local)] ---> Qdrant (http://localhost:6333) + BM25 + HF Inference API (Embeddings / Rerank / NLI)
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

Head revision: **`t3u4v5w6x7y8`** (dropping `runs.routing_reason` after `s2t3u4v5w6x7`, which removed retired `evaluation_datasets`, `dataset_revisions`, `evaluators`, `evaluator_versions`, `evaluation_scores`, `evaluation_executions`, `evaluation_checkpoints`, and `worker_heartbeats` tables).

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

### 4.4 Lightweight Runtime Observability & Concurrency Hardening

1. **Allowlisted Request Logs & Project Context (`middleware.py`, `diagnostics.py`):**
   - `RequestContextMiddleware` assigns a per-request UUID (`request_id`) and resolves the matched FastAPI route template (`route.path` rather than raw path arguments) after handler completion.
   - `bind_context(project_id=...)` updates a mutable per-request diagnostic dictionary created in `middleware.py` so `project_id` propagates cleanly across Starlette `BaseHTTPMiddleware` task boundaries into both inner service logs and `http_request_completed` / `http_request_failed` JSON records while stripping secrets (`lf_live_*`, prompts, outputs).
2. **In-Process Metrics & DB Pool Telemetry (`observability.py`, `GET /api/v1/observability/metrics`):**
   - `RuntimeMetricsCollector` maintains a bounded `deque(maxlen=256)` per `(method, route)` protected by a lock, computing rolling `p50_ms`, `p95_ms`, `avg_ms`, `max_ms`, and `4xx`/`5xx` counts.
   - `get_db_pool_stats(engine)` inspects SQLAlchemy's underlying `QueuePool` (`pool_size`, `checked_in`, `checked_out`, `overflow`, `max_overflow`) without opening extra database connections.
3. **Optional Local Tracing (`OTEL_ENABLED=true`):**
   - Disabled (`OTEL_ENABLED=false`) by default for zero overhead. When enabled, `configure_tracing(app, engine)` records HTTP route spans and SQL-verb (`SELECT`/`INSERT`/`UPDATE`/`DELETE`) client spans—excluding query values and bound parameters—to an in-memory ring buffer (`200` spans), an optional JSONL file (`OTEL_EXPORTER=jsonl`), or an OTLP exporter if OpenTelemetry SDK packages are present.
4. **Concurrency & Race Hardening:**
   - **Idempotency serialization:** `idempotency_guard` serializes identical `(project_id, actor, operation, key)` requests in-process while `lock_project` + `IntegrityError` recovery prevent duplicate `Idempotency-Key` races from returning `500` on either SQLite or PostgreSQL.
   - **Benchmark slot serialization:** `admission_lock()` serializes `queue_for_execution` through `db.commit()` alongside `EvaluationCapacity(id=1)` `FOR UPDATE`, ensuring `1` admitted run and fast `429` (`Retry-After: 30`) responses under concurrent contention.
   - **Event-loop safety (`BudgetedEngine.check`):** Verifies the target loop is open/running before calling `run_coroutine_threadsafe(..., timeout=10)`, runs outside `self.lock`, and cancels stalled futures before raising `ExecutionInterrupted`.
5. **Verified Concurrency & Race Outcomes (`.\venv\Scripts\python.exe -m scripts.verify_concurrency`, plus `tests/test_evaluation_postgres.py`):**
   - `POST /api/v1/sdk/evaluations/local-reports` (`10` concurrent identical `Idempotency-Key`, plus mismatch check): `10/10` returned `201`, `1` `EvaluationRun` created, `0` `500`s; mismatched body returned `409`.
   - `POST /api/v1/sdk/evaluations/submissions` (`10` concurrent identical `Idempotency-Key`, plus mismatch check): `10/10` returned `201`, `1` `EvaluationRun` created, `0` `500`s; mismatched body returned `409`.
   - `GET /api/v1/sdk/prompts/ConcPrompt?label=latest` (`25` concurrent uncached `200` vs `25` concurrent conditional `If-None-Match` `304`): `25/25` `200` (`p50=142.93ms`, `p95=144.07ms`), `25/25` `304` (`p50=192.2ms`, `p95=194.48ms`; under single-connection SQLite `StaticPool`, concurrent coroutine queueing dominates client wall time while `304` eliminates JSON response payload transfer).
   - `POST /api/v1/experiments/{id}/run` (`8` concurrent runs against `1`-slot global mutex): `1` admitted (`200`) and `7` rejected (`429` with `Retry-After: 30`).

---

## 5. Key Engineering Decisions & Tradeoffs

| Decision | Choice | Rationale | Tradeoff |
| --- | --- | --- | --- |
| **State & queue backend** | Single Neon PostgreSQL DB (`benchmark_reservations` mutex) + FastAPI `BackgroundTasks` | Eliminates Redis/RQ cold starts, broker maintenance, and worker fleet costs | Benchmarks execute sequentially in the API process rather than horizontally across workers; `reconcile_stranded_benchmarks()` marks orphaned active runs `FAILED` on startup |
| **Provider selection** | Direct `InferenceEngine` adapters (`auto`, `hf_api`, `openrouter`, `groq`, `custom`, `mock`) without runtime fallback | Silent mid-run provider fallback invalidates `A vs B` benchmark comparisons; `"mock"` is explicit (auto-detected only when `provider="auto"` and `"mock"` is in `model_name`) | No automatic retry onto another vendor during transient rate limits |
| **SDK compute split** | Local SDK execution uploading either `<= 64 KB` summaries or `<= 100`-case Option B submissions | Offloads model calls, RAG, and large private suites from free hosting while keeping per-case UI diffing available | No server-side dataset library or hosted evaluation runner |
| **DB pool & transaction lifetime** | Separate `/run` request commit before `_execute_inline` (`DB_POOL_SIZE=2`, `DB_MAX_OVERFLOW=1`) | FastAPI retains request dependencies until background tasks finish; committing early frees connections before 30s LLM HTTP I/O | Requires explicit session management inside background tasks |
| **Per-case fencing** | Dual check-and-commit behind `(experiment_id, current_attempt, status == RUNNING)` | Preserves completed cases on **Stop run** without holding DB locks across provider calls | One write transaction per completed case |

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
| RAG execution | `RAG_ENABLED=false` by default (hosted); requires `RAG_ENABLED=true`, `HF_TOKEN`, and Qdrant locally |

**Explicitly Unsupported:**
- Always-on external paid APM infrastructure or production application traffic tracing (Sentry tracing is disabled; telemetry uses allowlisted request logs, `/api/v1/observability/metrics`, ReAct traces, and optional `OTEL_ENABLED` HTTP/SQL-verb spans).
- Multi-worker background scheduling, cron-triggered evaluations, or automatic paid retry/resume after container restart.
- Server-hosted dataset management, browser-based arbitrary Python evaluator code execution, or human review queues.
- Cross-tenant RBAC admin panels (Clerk workspace bootstrap creates single-owner personal workspaces; additional org/project creation is manual via `/settings`).
