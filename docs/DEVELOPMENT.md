# Development & Operations Guide

This guide explains how to configure, run, test, migrate, and deploy **LlmForge**. See [Architecture](ARCHITECTURE.md) for system contracts and limits, [README](../README.md) for the product overview, and the [Python SDK reference](../sdk/python/README.md) for SDK/CLI usage.

---

## Local Setup (Windows PowerShell)

**Prerequisites:**
- **Python 3.12** (backend & CI runtime) and **Python 3.10+** (for `sdk/python`)
- **Node.js 20.9+** (frontend Next.js 16)
- **PostgreSQL** (local Postgres or dedicated dev Neon branch — never point tests at production Neon)
- **Clerk application** (publishable + secret keys for frontend, Issuer URL for backend)
- *Optional (local only):* Qdrant (`RAG_ENABLED=true`), HF/OpenRouter/Groq API keys for live provider calls (`mock-model` works with zero external API keys)

From the repository root:

```powershell
# Backend virtualenv
Set-Location backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints.txt
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m pip install -e ../sdk/python[test]
Copy-Item .env.example .env

# Frontend config
Set-Location ..\frontend
Copy-Item .env.example .env.local
npm ci
```

### Environment Variables

**`backend/.env` (minimum local setup):**

```dotenv
ENVIRONMENT=development
DATABASE_URL=postgresql://user:password@localhost:5432/llmforge
CLERK_ISSUER_URL=https://YOUR_APPLICATION.clerk.accounts.dev
CLERK_AUTHORIZED_PARTIES=http://localhost:3000
CORS_ORIGINS=http://localhost:3000
RAG_ENABLED=false
```

- Optional provider adapters: `HF_TOKEN`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`.
- Optional local RAG (`RAG_ENABLED=true`): `HF_TOKEN` (for remote Hugging Face embeddings, reranking, and faithfulness scoring), `QDRANT_URL=http://localhost:6333`, `QDRANT_API_KEY`, `QDRANT_COLLECTION_NAME=documents`. Index bundled articles with `.\venv\Scripts\python.exe scripts/build_index.py`.
- Optional local tracing (`OTEL_ENABLED=true`): `OTEL_EXPORTER=memory|jsonl|otlp` and `OTEL_JSONL_PATH` (default `OTEL_ENABLED=false` for zero overhead; rolling route latencies and DB pool stats are always available at `GET /api/v1/observability/metrics`).
- Custom OpenAI-compatible endpoints work only in `ENVIRONMENT=development`.

**`frontend/.env.local`:**

```dotenv
NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1
NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY=pk_test_REPLACE_ME
CLERK_SECRET_KEY=sk_test_REPLACE_ME
NEXT_PUBLIC_CLERK_SIGN_IN_URL=/sign-in
NEXT_PUBLIC_CLERK_SIGN_UP_URL=/sign-up
```

### Migrate and Run Locally

> **Important:** Migration `s2t3u4v5w6x7` drops retired dataset, evaluator, execution/checkpoint, and worker heartbeat tables and removes non-SDK rows in `evaluation_runs`. Always back up an existing database before upgrading.

```powershell
# Terminal 1 — Backend
Set-Location backend
.\venv\Scripts\python.exe -m alembic upgrade head
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000

# Terminal 2 — Frontend
Set-Location frontend
npm run dev
```

Visit [http://localhost:3000](http://localhost:3000), sign in via Clerk, and select your default project.

---

## Testing & Verification

### 1. Backend Unit & Integration Suite

Uses isolated in-memory SQLite by default (Postgres-specific lock tests skip unless `LLMFORGE_TEST_POSTGRES_URL` is set):

```powershell
Set-Location backend
.\venv\Scripts\python.exe -m pytest -q
.\venv\Scripts\python.exe -m scripts.verify_concurrency
```

### 2. PostgreSQL Locking & Migration Chain Checks

Point both variables at a **disposable local PostgreSQL** database (refuses non-localhost or hosted Neon URLs):

```powershell
Set-Location backend
$env:ENVIRONMENT = "development"
$env:DATABASE_URL = "postgresql+asyncpg://llmforge:llmforge_password@127.0.0.1:5432/llmforge_test"
$env:LLMFORGE_TEST_POSTGRES_URL = $env:DATABASE_URL
.\venv\Scripts\python.exe -m scripts.check_migrations
.\venv\Scripts\python.exe -m scripts.check_postgres
```

`check_migrations` requires `LLMFORGE_TEST_POSTGRES_URL` on localhost, refuses hosted targets and never falls back to `DATABASE_URL`; it replays the migration chain from base up to head `t3u4v5w6x7y8`, verifies all dropped legacy tables and columns are removed and core tables exist, and cleanly tears down the temporary schema.

### 3. Python SDK Suite & CLI Smoke

```powershell
Set-Location sdk\python
..\..\backend\venv\Scripts\python.exe -m pytest -q
```

With the backend running on `http://localhost:8000` and SDK installed:

```powershell
Set-Location backend
.\venv\Scripts\python.exe -m scripts.smoke_sdk
```

`smoke_sdk.py` exercises prompt fetch/compile/ETag cache, `prompts:read` vs `evaluations:write` scopes, both `evaluate_local` (summary-only) and Option B `submit_evaluation` (`list_evaluation_cases`), CLI exit codes, and key revocation, then deletes its disposable workspace.

### 4. Frontend Checks & Build

Stop `npm run dev` before building because both write to `frontend/.next`:

```powershell
Set-Location frontend
npm run lint
npx tsc --noEmit
npm test
npm run build
```

---

## OpenAPI & TypeScript Contracts

Regenerate contracts after any FastAPI route or Pydantic schema edit:

```powershell
Set-Location backend
.\venv\Scripts\python.exe -m scripts.export_openapi

Set-Location ..\frontend
npm run contracts:generate
```

Commit `contracts/openapi.json` and `frontend/src/lib/generated/api-schema.ts` together. CI (`git diff --exit-code`) fails if either file drifts.

---

## Deployment Notes (Vercel + HF Spaces + Neon)

- **CI (`.github/workflows/ci.yml`):**
  1. `python-sdk`: tests and builds/installs wheel on Python `3.10` & `3.12`.
  2. `backend-test`: applies Alembic migrations on PostgreSQL 15, verifies OpenAPI diff, runs `check_migrations`, `check_postgres`, full pytest, and live `smoke_sdk`.
  3. `frontend-build`: verifies generated TS contract diff, ESLint, `tsc --noEmit`, Vitest, and `next build`.
  4. `sync-to-hub`: pushes `backend/` + `backend/Dockerfile.hf` + `_build_info.json` to Hugging Face Spaces on `main` pushes.
- **Production settings:**
  - Set `ENVIRONMENT=production` on the backend. `DATABASE_URL` must require TLS (prefer `sslmode=verify-full`; avoid `channel_binding=require`).
  - Keep `RAG_ENABLED=false` on free hosting (`GET /ready` checks PostgreSQL connectivity, `evaluation_capacity`, `experiment_attempts`, and `results` schema without probing Qdrant or providers).
  - Run `alembic upgrade head` against the **direct** Neon endpoint before deployment, then run the app using the Neon pooler endpoint (`DB_POOL_SIZE=2`, `DB_MAX_OVERFLOW=1`–`3`).
  - Match `CLERK_ISSUER_URL` and exact `CLERK_AUTHORIZED_PARTIES` / `CORS_ORIGINS` (e.g., `https://llmforge.vercel.app`) to the Vercel deployment, which builds with `NEXT_PUBLIC_API_URL=https://faz-ai-llm-forge.hf.space/api/v1`.
