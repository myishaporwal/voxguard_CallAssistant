**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** MYISHA PORWAL

**Institution & Roll Identifier:** Vellore Institute of Technology, Bhopal | 23BCE11519

**GitHub Repository Link:** https://github.com/myishaporwal/voxguard-_yubi-challenge-4

**Target Commit Hash:** Explicitly Provided

## 1. Problem Definition
Autonomous voice agents in financial services (collections, reminders, KYC) operate under strict regulatory and safety mandates. Auditing 100,000 daily calls (~1.5M turns/day) requires verifying temporal protocols, Do-Not-Call (DNC) windows, PII/PCI protection, factual ledger accuracy, and contextual coercion—without relying on slow external LLM APIs or brittle keyword matching that fails on unseen paraphrases.

## 2. Solution Approach & User Flow
Operations reviewers and automated pipelines submit call transcripts (`POST /audit`, `POST /audit/batch`) containing causal turns, telephony metadata, and canonical `AccountLedgerContext`. VoxGuard validates inputs, runs deterministic invariant evaluators alongside a local semantic guard, aggregates verdicts into `PASS`, `ESCALATE`, or `BREACH`, and persists immutable evidence to PostgreSQL 16. Reviewers inspect breaches, redacted excerpts, FSM traces, and latency telemetry in the React dashboard.

**Key Trade-Off:** Instead of external LLM-as-a-judge calls (high latency, non-deterministic, network-dependent), VoxGuard pairs sub-millisecond deterministic rules with a local `scikit-learn` classifier—trading zero-shot open-world reasoning for deterministic reproducibility, offline container execution, and bounded latency.

## 3. User Interface Design
Built with React 18, Vite, and TypeScript (`frontend/`), served by FastAPI in production:
* **Overview:** Live KPIs, `PASS`/`ESCALATE`/`BREACH` decision mix, `RecentLatencyChart` SVG plotted from PostgreSQL `processing_latency_ms`, and priority breach/escalation queue.
* **Call Audits & Call Detail:** Server-paginated/searchable audit log (`GET /audit`), turn-level FSM timeline, semantic risk scores, redacted evidence excerpts, and SHA-256 digests.
* **Violation Explorer, Policies & System Status:** Filterable violation/escalation explorer (`GET /violations`), immutable policy library (`GET /policies`), and live `/health` + `/metrics` telemetry.

## 4. System Architecture & Technical Approach
* **Policy Registry (`src/policies/loader.py`):** Compiles versioned YAML (`lending_voice_v1.yaml`, 13 rules) into `PolicySpec` and hashes canonicalized JSON (`orjson` with `OPT_SORT_KEYS`) so `policy_sha256` is invariant across OS line endings and key order.
* **Deterministic Layer (`src/engine/`):** Six independent evaluators (`regulatory.py`, `pii.py`, `grounding.py`, `promises.py`, `conversation.py`, `temporal.py`) using `Decimal` arithmetic, `ZoneInfo` IANA timezones, Luhn checksums, single-pass span redaction, and an explicit 6-state FSM.
* **Semantic Guard (`src/engine/semantic.py`):** Local `FeatureUnion` (word 1–3 n-grams + `char_wb` 3–5 n-grams) + multinomial `LogisticRegression` over a 3-turn context window, routing scores in `[0.35, 0.72)` to `ESCALATION_SIGNAL` and `>= 0.72` to `VIOLATION`.
* **Persistence (`src/persistence/`):** PostgreSQL 16 via SQLAlchemy 2 async, `asyncpg`, and async Alembic migrations (`0001_initial_voxguard_schema.py`) across 6 tables (`policy_versions`, `batch_runs`, `call_audits`, `violation_evidences`, `turn_evaluations`, `rejected_calls`).

## 5. Invariants, Concurrency & Edge Conditions
* **Hard-Policy Precedence:** Deterministic hard invariants (`is_hard_invariant=True`) cannot be overridden by semantic `PASS`.
* **DB-Level Idempotency:** `UNIQUE(call_id, policy_sha256)` and `UNIQUE(idempotency_key)` with `IntegrityError` recovery guarantee at most one `call_audits` row under concurrent duplicate submissions.
* **Failure Isolation & Immutability:** `BatchIngestRequest.partition_calls()` isolates malformed objects/scalars into `rejected_calls` without aborting valid calls. Re-registering a `policy_version` with a changed SHA-256 raises `PolicyImmutabilityError`.
* **Edge Cases Tested:** DST spring-forward/fall-back, local-midnight spans, `[08:00:00, 19:00:00)` bounds, `POL_DISC_001` agent-turn counting, negated/quoted promises, and multi-PII redaction.

## 6. Empirical Benchmarks & Performance Metrics
* **Unit & Invariant Suite:** `144 passed, 3 skipped` (`18.79s`) on the local Windows run without a PostgreSQL test URL. The three PostgreSQL integration tests were subsequently executed against PostgreSQL 16 and all `3 passed` (`46.23s`). `ruff check src tests` passed, and `tsc --noEmit && vite build` completed in `1.35s`.
* **1,000-Concurrent-Submission Invariant:** `AuditPipeline` deduplicated 1,000 concurrent submissions into `1` unique result (`deduplicated_count=999`).
* **Sample Batch CLI:** `7` calls (`6` audited, `1` rejected) completed in `352.60ms` (`19.85 calls/s`), `PASS=1`, `ESCALATE=2`, `BREACH=3`.
* Docker End-to-End Execution: Clean Docker Compose build completed in 85.7s. PostgreSQL 16 migration succeeded, and the sample batch completed in 460.43ms (15.20 calls/s): 7 submitted, 6 audited, 1 rejected; PASS=1, ESCALATE=2, BREACH=3. The API started successfully, and /health returned HTTP 200 with the database connected and policy lending_voice_v1 loaded. 

## 7. Trade-Off Analysis & Scalability Limits
* **Space vs. Speed:** Storing per-turn `turn_evaluations` and `violation_evidences` increases storage per call but guarantees turn-level auditability.
* **10× Scale Bottlenecks & Remediation:** At 1M calls/day (~11.6 calls/s avg, projected peak above 100 calls/s), single-process `asyncio.to_thread` TF-IDF scoring and per-call `flush()` transactions become CPU and DB round-trip bottlenecks. Remediation: partition workers by `hash(call_id) % N` across processes, batch `COPY` writes into PostgreSQL, and partition `call_audits` by `audited_at_utc` month.

## 8. AI Assistance Audit Log
* **Tools Used:** ChatGPT.
* **Debugging & Verification Fixes:**
  1. `pyproject.toml` omitted `sqlalchemy[asyncio]`, causing `ModuleNotFoundError: No module named 'greenlet'` on `create_async_engine`; fixed and locked `greenlet==3.5.6`.
  2. `pii.py` initially suppressed all credential solicitation checks whenever `"last 4 digits"` appeared in an utterance, masking CVV/OTP/PIN solicitations; scoped exemption strictly to `PAYMENT_CARD` spans.
  3. `semantic.py` initially used 3-fold `CalibratedClassifierCV` on small classes, flattening probabilities so benign turns landed in `ESCALATE`; replaced with multinomial `LogisticRegression` + expanded safe examples.
  4. `OverviewPage` lacked an SVG latency chart; added `RecentLatencyChart` backed by real `/audit` latencies.
