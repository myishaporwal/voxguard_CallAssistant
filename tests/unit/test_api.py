"""Unit tests for VoxGuard FastAPI endpoints, error handling, OpenAPI, and DB-failure paths."""

from __future__ import annotations

from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from src.api.dependencies import (
    get_pipeline,
    get_policy_registry,
    get_repository,
    get_semantic_model,
)
from src.api.main import create_app, lifespan
from src.engine.pipeline import AuditPipeline, BatchAuditResult
from src.engine.schemas import AuditDecision, CallAuditResult, RejectedCallRecord
from src.engine.semantic import get_default_semantic_model
from src.ingestion.schemas import SpeakerRole
from src.persistence.database import DatabaseConfigurationError, PersistenceError
from src.policies.loader import PolicyRegistry
from tests.unit.test_pipeline import _payload


class _InMemoryTestRepo:
    """Test double implementing AuditRepository async interface for API unit tests."""

    def __init__(self, *, fail_db: bool = False) -> None:
        self.fail_db = fail_db
        self.audits: dict[tuple[str, str], CallAuditResult] = {}
        self.rejected: list[RejectedCallRecord] = []

    async def check_health(self) -> bool:
        if self.fail_db:
            raise PersistenceError("Connection refused")
        return True

    async def save_call_audit(
        self,
        result: CallAuditResult,
        policy: Any,
        *,
        idempotency_key: str | None = None,
        batch_id: str | None = None,
    ) -> tuple[CallAuditResult, bool]:
        if self.fail_db:
            raise PersistenceError("DB write failed")
        key = (result.call_id, result.policy_version)
        if key in self.audits:
            return self.audits[key], False
        self.audits[key] = result
        return result, True

    async def save_batch_run(
        self,
        batch_result: BatchAuditResult,
        policies_by_version: dict[str, Any],
        *,
        idempotency_keys_by_call: dict[tuple[str, str], str] | None = None,
    ) -> BatchAuditResult:
        if self.fail_db:
            raise PersistenceError("Batch DB write failed")
        for res in batch_result.results:
            self.audits.setdefault((res.call_id, res.policy_version), res)
        self.rejected.extend(batch_result.rejected)
        return batch_result

    async def get_call_audit(
        self,
        call_id: str,
        *,
        policy_version: str | None = None,
    ) -> CallAuditResult | None:
        if self.fail_db:
            raise PersistenceError("DB read failed")
        for (cid, pver), res in self.audits.items():
            if cid == call_id and (policy_version is None or pver == policy_version):
                return res
        return None

    async def get_metrics_summary(self) -> dict[str, Any]:
        if self.fail_db:
            raise PersistenceError("DB metrics failed")
        pass_c = sum(1 for r in self.audits.values() if r.final_decision == AuditDecision.PASS)
        esc_c = sum(1 for r in self.audits.values() if r.final_decision == AuditDecision.ESCALATE)
        breach_c = sum(1 for r in self.audits.values() if r.final_decision == AuditDecision.BREACH)
        return {
            "total_audits": len(self.audits),
            "pass_count": pass_c,
            "escalate_count": esc_c,
            "breach_count": breach_c,
            "rejected_count": len(self.rejected),
            "total_violations": sum(len(r.evidences) for r in self.audits.values()),
            "total_escalation_signals": 0,
            "avg_latency_ms": 2.5,
            "p95_latency_ms": 4.0,
            "policy_versions_count": 1,
        }

    async def list_call_audits(
        self,
        *,
        decision: AuditDecision | None = None,
        policy_version: str | None = None,
        q: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        if self.fail_db:
            raise PersistenceError("DB list failed")
        rows = list(self.audits.values())
        if decision is not None:
            rows = [r for r in rows if r.final_decision == decision]
        if policy_version is not None:
            rows = [r for r in rows if r.policy_version == policy_version]
        if q is not None and q.strip():
            needle = q.strip().lower()
            rows = [
                r for r in rows if needle in r.call_id.lower() or needle in r.policy_version.lower()
            ]
        total = len(rows)
        sliced = rows[offset : offset + limit]
        return [
            {
                "call_id": r.call_id,
                "policy_version": r.policy_version,
                "policy_sha256": r.policy_sha256,
                "final_decision": r.final_decision.value,
                "highest_severity": r.highest_severity.value if r.highest_severity else None,
                "hard_invariant_breached": r.hard_invariant_breached,
                "findings_count": len(r.evidences),
                "max_risk_score": r.semantic_summary.max_risk_score,
                "processing_latency_ms": r.processing_latency_ms,
                "audited_at_utc": r.audited_at_utc.isoformat(),
                "evidence_digest_sha256": r.evidence_digest_sha256,
            }
            for r in sliced
        ], total

    async def list_violations(self, **kwargs: Any) -> list[dict[str, Any]]:
        return []

    async def list_policy_versions(self) -> list[dict[str, Any]]:
        return [{"policy_version": "lending_voice_v1"}]


def _build_test_app(repo: _InMemoryTestRepo):
    app = create_app(use_lifespan=False)
    registry = PolicyRegistry()
    sem = get_default_semantic_model()
    pipeline = AuditPipeline(
        policy_registry=registry,
        semantic_model=sem,
        repository=repo,  # type: ignore[arg-type]
    )
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_policy_registry] = lambda: registry
    app.dependency_overrides[get_semantic_model] = lambda: sem
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    return app


async def test_health_openapi_single_batch_retrieve_and_metrics() -> None:
    repo = _InMemoryTestRepo()
    app = _build_test_app(repo)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 1. Health check
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["database"] == "connected"

        # 2. OpenAPI schema
        oas = await client.get("/openapi.json")
        assert oas.status_code == 200
        paths = oas.json()["paths"]
        assert {"/health", "/audit", "/audit/batch", "/audit/{call_id}", "/metrics"}.issubset(
            paths.keys()
        )

        # 3. Single audit + idempotent replay
        c_pass = _payload("api-call-1")
        r1 = await client.post("/audit", json=c_pass)
        assert r1.status_code == 200
        assert r1.json()["created"] is True
        assert r1.json()["result"]["final_decision"] == "PASS"

        r2 = await client.post("/audit", json=c_pass)
        assert r2.status_code == 200
        assert r2.json()["created"] is False
        assert (
            r2.json()["result"]["evidence_digest_sha256"]
            == r1.json()["result"]["evidence_digest_sha256"]
        )

        # 4. Retrieve persisted audit + 404 on unknown
        g1 = await client.get("/audit/api-call-1")
        assert g1.status_code == 200
        assert g1.json()["call_id"] == "api-call-1"

        g_miss = await client.get("/audit/unknown-call")
        assert g_miss.status_code == 404

        # 5. Batch audit with failure isolation
        c_breach = _payload(
            "api-call-breach",
            turns=[(SpeakerRole.AGENT, "Please share your OTP immediately.", 0.96)],
        )
        c_bad = {"call_id": "api-call-bad", "turns": []}
        b_resp = await client.post(
            "/audit/batch",
            json={"batch_id": "api-batch-1", "calls": [c_breach, c_bad]},
        )
        assert b_resp.status_code == 200
        b_data = b_resp.json()
        assert b_data["summary"]["breach_count"] == 1
        assert b_data["summary"]["rejected_count"] == 1

        # 6. Paginated GET /audit + filtering
        list_all = await client.get("/audit?limit=1&offset=0")
        assert list_all.status_code == 200
        assert list_all.json()["total"] == 2
        assert len(list_all.json()["items"]) == 1

        list_breach = await client.get("/audit?decision=BREACH&q=api-call-breach")
        assert list_breach.status_code == 200
        assert list_breach.json()["total"] == 1
        assert list_breach.json()["items"][0]["call_id"] == "api-call-breach"

        # 7. CORS header check
        cors_resp = await client.get("/health", headers={"Origin": "http://localhost:5173"})
        assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

        # 8. Metrics endpoint
        m_resp = await client.get("/metrics")
        assert m_resp.status_code == 200
        m_data = m_resp.json()
        assert m_data["total_audits"] == 2
        assert m_data["pass_count"] == 1
        assert m_data["breach_count"] == 1
        assert m_data["rejected_count"] == 1


async def test_api_validation_unknown_policy_and_db_failure_responses() -> None:
    # Validation 422 & unknown policy 404
    ok_repo = _InMemoryTestRepo()
    app = _build_test_app(ok_repo)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        bad_single = await client.post("/audit", json={"call_id": "missing-fields"})
        assert bad_single.status_code == 422

        bad_batch = await client.post("/audit/batch", json={"batch_id": "b", "calls": []})
        assert bad_batch.status_code == 422

        missing_pol = _payload("api-missing-pol", policy_version="nonexistent_v9")
        pol_resp = await client.post("/audit", json=missing_pol)
        assert pol_resp.status_code == 404
        assert pol_resp.json()["error_code"] == "POLICY_NOT_FOUND"

    # Database failure 503 responses
    fail_repo = _InMemoryTestRepo(fail_db=True)
    fail_app = _build_test_app(fail_repo)
    async with AsyncClient(transport=ASGITransport(app=fail_app), base_url="http://test") as client:
        h_fail = await client.get("/health")
        assert h_fail.status_code == 503
        assert h_fail.json()["status"] == "degraded"
        assert h_fail.json()["database"] == "unavailable"

        a_fail = await client.post("/audit", json=_payload("api-db-fail"))
        assert a_fail.status_code == 503
        assert a_fail.json()["error_code"] == "DATABASE_UNAVAILABLE"

        m_fail = await client.get("/metrics")
        assert m_fail.status_code == 503


async def test_lifespan_rejects_missing_or_sqlite_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(use_lifespan=True)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(DatabaseConfigurationError, match="DATABASE_URL"):
        async with lifespan(app):
            pass

    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///test.db")
    with pytest.raises(DatabaseConfigurationError, match="SQLite is strictly disallowed"):
        async with lifespan(app):
            pass
