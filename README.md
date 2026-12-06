# VoxGuard — AI Voice Agent Safety & Invariant Verification Platform

**Yubi Engineering Campus Challenge — Problem 4: AI Voice Agent Safety & Invariant Verification**

VoxGuard continuously audits autonomous financial voice-agent call transcripts against versioned safety policies (`lending_voice_v1`) to enforce regulatory compliance, PII/PCI protection, factual financial grounding, protocol ordering, and contextual safety at scale.

---

## System Architecture & Execution Flow

```text
Call Transcripts (JSON / Batch)
        │
        ▼
[1] Ingestion & Schema Validation (src/ingestion/schemas.py)
    Strict Pydantic v2, UTC normalization, causal turn ordering, per-call batch isolation
        │
        ▼
[2] Versioned Policy Registry (src/policies/loader.py, lending_voice_v1.yaml)
    Canonical SHA-256 hashing (line-ending & key-order invariant), zero silent fallback
        │
        ├──► [3a] Deterministic Evaluators (src/engine/)
        │         • regulatory.py   — [08:00, 19:00) local DND, DST/midnight, DNC & 1d/7d caps
        │         • pii.py          — Luhn card PAN, Aadhaar/PAN/bank, OTP/CVV/PIN + redaction
        │         • grounding.py    — Ledger parity (EMI, balance, APR, late fee, due date)
        │         • promises.py     — Unauthorized guarantees & max settlement waiver checks
        │         • conversation.py — Protocol FSM (Disclosure → KYC → Terms / Opt-Out → End)
        │         • temporal.py     — <=2 AGENT-turn disclosure, <=1-turn opt-out compliance
        │
        └──► [3b] Local Semantic Guard (src/engine/semantic.py)
                  Calibrated scikit-learn word + char n-gram classifier (3-turn context, no external LLM APIs)
        │
        ▼
[4] Decision Aggregator & Bounded Pipeline (src/engine/aggregator.py, src/engine/pipeline.py)
    BREACH > ESCALATE > PASS; hard deterministic invariants cannot be overridden by semantic PASS
        │
        ▼
[5] PostgreSQL 16 Persistence (src/persistence/)
    SQLAlchemy 2 async + asyncpg + Alembic; DB-level UNIQUE idempotency & immutable policies
        │
        ▼
[6] FastAPI + React Dashboard (src/api/, frontend/)
    REST API + OpenAPI docs serving the built React 18 + Vite + TypeScript dashboard
```

---

## Component Responsibilities

| Module | Responsibility |
| :--- | :--- |
| `src/ingestion/schemas.py` | Strict input contracts, UTC normalization, duplicate `turn_id` rejection, `BatchIngestRequest.partition_calls()` isolation |
| `src/policies/loader.py` | Immutable YAML policy validation, canonical SHA-256 hashing, strict version lookup |
| `src/engine/regulatory.py` | Timezone-aware DND calling hours, DST/midnight handling, DNC & frequency caps |
| `src/engine/pii.py` | Context-aware PII/PCI detection and single-pass span redaction |
| `src/engine/grounding.py` | Numerical & date grounding against `AccountLedgerContext` (`SUPPORTED` / `CONTRADICTED` / `UNVERIFIABLE`) |
| `src/engine/promises.py` | Clause-level unauthorized promise & excess waiver detection (filtering negations, conditionals, quotes) |
| `src/engine/conversation.py` | FSM state transitions (`POL_DISC_002`, `POL_KYC_001`, `POL_OPTOUT_001`) |
| `src/engine/temporal.py` | Turn-budget & interval enforcement (`POL_DISC_001`, `POL_OPTOUT_001`) |
| `src/engine/semantic.py` | Local `scikit-learn` multi-turn semantic classifier (`POL_SAFE_001`, `POL_TONE_001`, `POL_SEC_001`, `POL_FIN_002`) |
| `src/engine/aggregator.py` | Decision precedence, `POL_ASR_001` quality escalation, deterministic `evidence_digest_sha256` |
| `src/engine/pipeline.py` | Bounded-concurrency (`asyncio.Semaphore`) batch runner with deduplication & isolation |
| `src/persistence/` | Async PostgreSQL 16 models, pooled `AuditRepository`, and async Alembic migrations |
| `src/api/` | FastAPI endpoints, CORS middleware, structured error handlers, and SPA static serving |
| `frontend/` | React 18 + Vite + TypeScript dashboard (Overview, Call Audits, Call Detail, Violation Explorer, Policies & Metrics, System Config) |

---

## API Endpoints

- `GET /health` — Application and PostgreSQL `SELECT 1` readiness (`200 OK` / `503 Service Unavailable`)
- `POST /audit` — Audit a single `CallTranscriptInput` and persist idempotently
- `POST /audit/batch` — Audit a `BatchIngestRequest` with per-call isolation and transactional persistence
- `GET /audit` — Paginated, filterable call audit listing (`decision`, `policy_version`, `q`, `limit`, `offset`)
- `GET /audit/{call_id}` — Retrieve full `CallAuditResult` (evidences, turn evaluations, FSM trace, digests)
- `GET /metrics` — Aggregate audit counts, decision distribution, rejections, violations, and avg/p95 latency
- `GET /violations` — Filterable violation and escalation signal explorer
- `GET /policies` — Persisted immutable policy versions and rule definitions

---

## Prerequisites & One-Command Execution

### Prerequisites

- Docker Desktop with Docker Compose support.
- Internet access for initial image and dependency downloads.
- Available ports: `8000` (application) and `5432` (PostgreSQL), unless reconfigured.

### Dependency Reproducibility

- Python dependencies are locked in `uv.lock` and installed using `uv sync --frozen`.
- Frontend dependencies are locked in `frontend/package-lock.json` and installed using `npm ci`.
- The Dockerfile pins the `uv` installer version.
- Docker base images currently use version tags (`node:22-alpine`, `python:3.12-slim`); immutable digest pinning remains a reproducibility improvement to review.

### Start the Application

From the repository root, run:

```bash
docker compose up --build -d
```

This command builds the frontend and backend images, starts PostgreSQL, waits for its health check, applies database migrations, runs the sample evaluation, and starts the FastAPI application.

Access the application:

- **Dashboard:** http://localhost:8000
- **API documentation (Swagger UI):** http://localhost:8000/docs
- **Health check:** http://localhost:8000/health

Check service status:

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs -f voxguard
```

Stop services while retaining PostgreSQL data:

```bash
docker compose down
```

To also delete the persisted PostgreSQL data volume:

```bash
docker compose down -v
```

**Warning:** `docker compose down -v` deletes the local PostgreSQL data volume.

---

## Test & Verification Commands

Run these commands from the repository root in PowerShell.

### Backend unit and invariant tests

```powershell
.\.venv\Scripts\pytest.exe -q -rs
```

PostgreSQL integration tests require a running PostgreSQL instance and `VOXGUARD_TEST_DATABASE_URL`.

### Live PostgreSQL 16 integration tests

```powershell
$env:VOXGUARD_TEST_DATABASE_URL="postgresql+asyncpg://voxguard:voxguard_secret@localhost:5432/voxguard"
.\.venv\Scripts\pytest.exe -v -rs tests\invariants\test_postgres_integration.py
```

These tests cover CRUD, immutability, concurrent submission idempotency, and FastAPI end-to-end behavior.

### Python lint

```powershell
.\.venv\Scripts\ruff.exe check src tests
```

### Frontend type-check and production build

```powershell
Set-Location frontend
npm run build
Set-Location ..
```

### Sample batch evaluation without database persistence

```powershell
.\.venv\Scripts\python.exe -m src.cli evaluate-sample --no-persist
```

---
## Verified Docker Execution

- One-command execution: `docker compose up --build -d`
- Clean Docker build: 85.7 seconds
- PostgreSQL 16 migration: successful
- Sample evaluation: 7 submitted, 6 audited, 1 rejected
- Decisions: PASS=1, ESCALATE=2, BREACH=3
- Sample evaluation duration: 460.43 ms
- Sample evaluation throughput: 15.20 calls/second
- API health check: HTTP 200; database connected
- Full clean startup and sample evaluation completed successfully within the 3-minute execution requirement in the observed environment.

---
## Observed Verification & Benchmark Notes

- **Local Windows test run (without live PostgreSQL daemon):** `144 passed, 3 skipped`. The three PostgreSQL integration tests were skipped because `VOXGUARD_TEST_DATABASE_URL` was not configured in that run.
- **PostgreSQL 16 integration run:** `3 passed`, covering CRUD and policy immutability, concurrent 1,000-submission idempotency, and FastAPI end-to-end behavior.
- **Python lint:** `ruff check src tests` passed.
- **Frontend build:** TypeScript type-check and Vite production build completed successfully in `1.35s` in the observed local run.
- **Sample batch CLI:** Seven submitted records (`6` audited and `1` malformed record isolated), with an observed duration of `352.60ms` and throughput of `19.85 calls/s`. Decisions: `PASS=1`, `ESCALATE=2`, `BREACH=3`, `rejected=1`.
- **Docker image build:** An observed Docker image build completed in `41.6 seconds`. This is image build time, not a measurement of the complete cold-start execution time.
- **Execution-time qualification:** Full cold-start time from a clean environment has not yet been measured. The under-three-minute execution target therefore remains to be confirmed through a clean-start end-to-end run.
- **Environment assumptions:** PostgreSQL 16 is required; SQLite is strictly disallowed. A sustained 100,000-calls/day load test has not been executed in this environment. Scaling projections and limitations are discussed in `SUBMISSION.md`.

