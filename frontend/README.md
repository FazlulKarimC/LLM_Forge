# LlmForge Frontend

Next.js 16 (App Router) + React 19 interface for prompt versioning, decoupled SDK evaluation comparison, and reasoning benchmark experiments. Clerk handles user sign-in; selected workspace `X-Project-ID` scopes all API requests.

---

## Application Routes

- `/dashboard` — Project overview, backend `/ready` health badge, and Recent Benchmarks card.
- `/prompts` & `/prompts/[id]` — Prompt Library: create immutable text/chat versions, run Playground tests, assign release labels (`production`, `staging`, custom), and inspect diffs.
- `/evaluations` — SDK Evaluation Hub: quick-start integration guide, uploaded evaluation run history (both `sdk_local` summary reports and `sdk_submission` per-case runs), summary metrics, per-case input/output inspection, and side-by-side reference comparisons.
- `/experiments`, `/experiments/new`, `/experiments/[id]`, `/experiments/compare` — Reasoning Benchmark Studio: configure provider adapters (`auto`, Hugging Face, OpenRouter, Groq, Custom dev endpoint, Mock), reasoning method (Naive / CoT / ReAct), optional graders & local-only RAG (`rag_enabled` via `/api/v1/capabilities`), monitor live attempts, inspect traces, export JSON/JSONL, and run McNemar + Cohen's *h* statistical comparisons.
- `/settings` — Manage Clerk-backed organizations, projects, and scoped Project API Keys (`prompts:read`, `prompts:write`, `evaluations:read`, `evaluations:write`).
- `/docs` — Public quick-start and workflow guide (`#sdk` and `#demo` anchors).

---

## Local Development & Verification

```powershell
Set-Location frontend
Copy-Item .env.example .env.local   # Add NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY & CLERK_SECRET_KEY
npm ci
npm run dev
```

Verification commands (stop `npm run dev` before building since both use `.next`):

```powershell
Set-Location frontend
npm run lint
npx tsc --noEmit
npm test
npm run build
```

When backend schemas change, regenerate the TypeScript schema types from `contracts/openapi.json`:

```powershell
Set-Location frontend
npm run contracts:generate
```
