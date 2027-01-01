# EvalForge

**LLM Evaluation, Benchmarking, and Regression Testing Workbench**

EvalForge is a full-stack AI engineering platform for systematically evaluating prompts, models, RAG pipelines, and structured JSON outputs—locally, in a web dashboard, or as an automated CI/CD regression gate.

It ships with **multi-provider LLM adapters** (OpenAI, Anthropic, Google Gemini, Ollama) plus a **deterministic zero-API-key simulator** and realistic enterprise seed benchmarks so you can launch and explore the entire workbench in under 30 seconds.

---

## Key Capabilities

- **Versioned Prompt Registry & Playground** — Auto-incrementing prompt template versions (`v1`, `v2`, …) with safe `{{ variable }}` extraction that never collides with JSON braces, plus live variable interpolation preview.
- **Benchmark Datasets & JSONL I/O** — Manage golden test cases with RAG source contexts, expected answers, and JSON Schema contracts; bulk-import and export standard JSONL suites.
- **11 Built-In Automated Graders** — Combine deterministic checks, JSON Schema validation, semantic similarity, RAG context grounding, PII/secret leakage guardrails, latency/cost SLA budgets, and rubric-driven **LLM-as-a-Judge**.
- **Async Concurrent Eval Engine** — Semaphore-bounded parallel execution with exponential-backoff retries, weighted scoring, p50/p95 latency percentiles, and per-model token cost accounting.
- **Side-by-Side Regression Diff & CI Gate** — Compare baseline vs. candidate runs case by case, surfacing regressions, improvements, latency deltas, and spend deltas. Enforce quality thresholds directly in GitHub Actions via `evalforge run-config --fail-on-regression`.

---

## Architecture

```mermaid
flowchart LR
    UI["React + TypeScript Dashboard"] -->|REST /api| API["FastAPI Server"]
    CLI["Typer + Rich CLI / CI Gate"] --> Engine
    API --> Engine["Async EvalRunner & Comparator"]
    Engine --> DB[("SQLAlchemy 2.0\nSQLite / PostgreSQL")]
    Engine --> Providers["Provider Adapter Layer\nOpenAI · Anthropic · Gemini · Ollama · Mock"]
    Engine --> Graders["Pluggable Grader Suite\nSchema · Grounding · F1 · PII · SLA · LLM Judge"]
```

---

## Built-In Graders

| Category | Grader Type | What It Evaluates |
| :--- | :--- | :--- |
| **Deterministic** | `exact_match` | Normalized string equality against expected label/output |
| **Deterministic** | `contains` | Required keyword/substring coverage |
| **Deterministic** | `regex` | Custom regular-expression matching |
| **Structured** | `json_schema` | Strict JSON parsing + JSON Schema validation (`jsonschema`) |
| **Semantic** | `token_f1` | SQuAD-style normalized token precision/recall F1 |
| **Semantic** | `cosine_similarity` | Word + character trigram TF cosine similarity |
| **RAG** | `context_grounding` | Verifies answer content terms are grounded in retrieved context |
| **Safety** | `pii_guardrail` | Flags leaked emails, SSNs, phone numbers, credit cards, or API keys |
| **SLA** | `latency_budget` | Enforces per-request `max_ms` latency SLA ceiling |
| **SLA** | `cost_budget` | Enforces per-request `max_usd` token spend ceiling |
| **Model-Graded** | `llm_judge` | Rubric-based LLM-as-a-Judge returning calibrated `[0, 1]` score + rationale |

---

## Quickstart

### Option 1: Docker Compose (Recommended)

```bash
docker compose up --build
```

- **Web Dashboard:** `http://localhost:3000`
- **API Docs (Swagger):** `http://localhost:8000/docs`

On first boot, EvalForge automatically seeds 3 benchmark datasets (`rag-policy-qa`, `invoice-json-extraction`, `support-ticket-triage`), versioned prompt templates, and 6 baseline vs. candidate runs so the dashboard and Regression Diff views are immediately populated.

### Option 2: Local Development

```bash
# 1. Install backend + frontend dependencies
make install

# 2. Start the FastAPI backend (port 8000)
make dev-backend

# 3. In a second terminal, start the React Vite dashboard (port 5173)
make dev-frontend
```

To enable live external models, copy `.env.example` to `.env` and set any combination of `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `OLLAMA_BASE_URL`.

---

## CLI & CI Regression Gating

EvalForge installs an `evalforge` CLI designed for both local iteration and CI pipelines:

```bash
# Seed demo datasets and prompt templates
evalforge seed

# Run a benchmark and fail CI if pass rate drops below 85%
evalforge run \
  --dataset rag-policy-qa \
  --prompt rag-policy-assistant \
  --provider mock \
  --model evalforge-frontier-v2 \
  --min-pass-rate 0.85

# Compare two runs and fail CI if any test case regresses
evalforge diff 1 3 --fail-on-regression

# Execute a declarative multi-suite YAML config (used in .github/workflows/ci.yml)
evalforge run-config examples/evalforge.yaml --fail-on-regression
```

---

Comparison reports list case IDs missing from the candidate and newly added IDs.
The regression gate fails if either run is incomplete (including deleted result
records) or a baseline case is absent from the candidate. Added cases are not
by themselves regressions; normal aggregate pass-rate and shared-case score
checks still apply. After intentionally changing the test suite, rerun the
baseline against it before treating the candidate comparison as a release gate.

To keep a machine-readable regression artifact in CI, pass a new file path:

```bash
evalforge diff 1 3 --fail-on-regression --json-report regression.json
evalforge run --dataset rag-policy-qa --prompt rag-policy-assistant \
  --baseline-id 1 --fail-on-regression --json-report release-check.json
```

The UTF-8 JSON mirrors the comparison API (run summaries, case coverage,
per-case outputs and scores, and `has_regression`). The ordinary terminal
report remains available. A failed quality gate still exits 1 *after* saving
the report; invalid comparisons or report-write errors exit 2. Report files
must not already exist. Treat these artifacts as sensitive if evaluation
cases, model outputs or grader settings contain private information.

## Running Tests & Linting

```bash
# Backend unit, integration, and CLI tests
make test

# Static analysis with Ruff
make lint

# Frontend TypeScript check + production build
cd frontend && npm run build
```

---

## Project Structure

```text
evalforge/
├── backend/
│   ├── evalforge/
│   │   ├── api/          # FastAPI app & REST routers (prompts, datasets, runs, meta)
│   │   ├── cli/          # Typer + Rich CLI and YAML CI gate
│   │   ├── db/           # SQLAlchemy 2.0 ORM models and session lifecycle
│   │   ├── engine/       # Template renderer, async EvalRunner, regression comparator, seeding
│   │   ├── graders/      # Deterministic, JSON Schema, semantic, RAG, PII, SLA, and LLM-judge graders
│   │   ├── providers/    # OpenAI, Anthropic, Gemini, Ollama, and deterministic mock adapters
│   │   └── schemas/      # Pydantic v2 API contracts
│   └── tests/            # Pytest unit, API integration, and CLI tests
├── frontend/             # React 19 + TypeScript + Vite dashboard
├── examples/             # Sample YAML suite config and JSONL dataset
├── .github/workflows/    # Automated CI workflow (Ruff, pytest, eval regression gate, Vite build)
├── docker-compose.yml
└── pyproject.toml
```

---

## License

MIT — see [LICENSE](LICENSE).
