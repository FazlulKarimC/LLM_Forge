# LlmForge Backend

FastAPI + Async SQLAlchemy backend serving workspace tenancy, Prompt Library management, decoupled Python SDK evaluation storage, and bounded inline LLM reasoning benchmarks backed by a single PostgreSQL database.

See [Architecture](../docs/ARCHITECTURE.md) and [Development Guide](../docs/DEVELOPMENT.md) for full details.

---

## Technology Stack

- **API Framework:** FastAPI (Python 3.12), Pydantic v2 (`extra="forbid"` / strict contracts)
- **Database:** PostgreSQL via Async SQLAlchemy 2 + Alembic (`head = t3u4v5w6x7y8`)
- **Auth & Scoping:** Clerk RS256 JWT validation + SHA-256 project API keys (`prompts:read`, `prompts:write`, `evaluations:read`, `evaluations:write`)
- **Inference Adapters:** Hugging Face Inference API, OpenRouter, Groq, Custom OpenAI-compatible (dev only), MockEngine
- **Local-Only RAG (Optional):** Qdrant (`qdrant-client`), BM25 (`rank-bm25`), and remote Hugging Face Inference API via `HF_TOKEN` (`sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `facebook/bart-large-mnli`) when `RAG_ENABLED=true`
- **Observability:** Allowlisted JSON request logs, rolling per-route `p50`/`p95` latencies + SQLAlchemy pool telemetry (`GET /api/v1/observability/metrics`), and optional `OTEL_ENABLED` span recording (`memory`, `jsonl`, or `otlp`)
- **Metrics & Statistics:** NumPy, statsmodels (with SciPy chi-squared via statsmodels for Wilson score CIs, McNemar's test, Cohen's *h*)

---

## Directory Layout

```text
backend/
├── alembic/                 # Database migrations (head: t3u4v5w6x7y8)
├── app/
│   ├── api/                 # Workspaces, prompt library, SDK routes, evaluations, experiments, results, health, capabilities
│   ├── core/                # Config, Clerk/project-key tenancy, request limits, exception handlers, diagnostics, observability
│   ├── models/              # 18 PostgreSQL SQLAlchemy tables
│   ├── repositories/        # Paged evaluation read queries
│   ├── schemas/             # Pydantic request/response schemas & contracts
│   └── services/
│       ├── inference/       # Provider adapters (HF, OpenRouter, Groq, OpenAI custom, Mock) + prompting templates
│       ├── experiment_*     # Benchmark preflight, runtime builder, sequential runner, postprocessing, provenance
│       ├── grader_service.py # Deterministic graders (max_turns, expected_tools, latency, token, F1)
│       ├── metrics_service.py # Deterministic scoring + Wilson CI + cost normalization
│       ├── rag_service.py   # Local-only chunking, Qdrant search, BM25 dense+normalized merge, HF reranking/faithfulness
│       ├── regression_service.py # Baseline pinning, McNemar's test, Cohen's h verdicts
│       └── ...
├── configs/                 # Few-shot CoT examples & sample diagnostic dataset
├── data/                    # Bundled diagnostic benchmark datasets & knowledge base articles
├── scripts/                 # OpenAPI export, migration/Postgres checks, concurrency verify, SDK smoke, Qdrant indexer
└── tests/                   # Automated tests (SQLite unit/integration + Postgres concurrency suite)
```

---

## Local Setup & Commands

```powershell
Set-Location backend
.\venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints.txt
Copy-Item .env.example .env   # Configure DATABASE_URL and Clerk settings

.\venv\Scripts\python.exe -m alembic upgrade head
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Run tests and contract export:

```powershell
Set-Location backend
.\venv\Scripts\python.exe -m pytest -q
.\venv\Scripts\python.exe -m scripts.verify_concurrency
.\venv\Scripts\python.exe -m scripts.export_openapi
```
