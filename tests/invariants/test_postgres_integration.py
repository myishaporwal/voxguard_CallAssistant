"""Real PostgreSQL 16 integration tests (Alembic migrations, CRUD, idempotency, immutability)."""

from __future__ import annotations

import asyncio
import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from sqlalchemy import func, select

from src.engine.aggregator import audit_call
from src.engine.pipeline import AuditPipeline
from src.ingestion.schemas import SpeakerRole
from src.persistence.database import DatabaseManager
from src.persistence.models import CallAuditORM
from src.persistence.repository import AuditRepository, PolicyImmutabilityError
from src.policies.loader import (
    DEFAULT_POLICIES_DIR,
    load_policy_by_version,
    load_policy_from_yaml_str,
)
from tests.unit.test_pipeline import _payload

TEST_DB_URL = os.environ.get("VOXGUARD_TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    not TEST_DB_URL,
    reason="Real PostgreSQL integration tests require VOXGUARD_TEST_DATABASE_URL or DATABASE_URL.",
)


async def _setup_migrated_db() -> tuple[DatabaseManager, AuditRepository]:
    assert TEST_DB_URL is not None
    alembic_exe = Path(sys.executable).with_name("alembic.exe")
    if not alembic_exe.exists():
        alembic_exe = Path(sys.executable).with_name("alembic")

    env = os.environ.copy()
    env["DATABASE_URL"] = TEST_DB_URL
    subprocess.run([str(alembic_exe), "upgrade", "head"], cwd=str(REPO_ROOT), env=env, check=True)

    db = DatabaseManager(TEST_DB_URL, pool_size=10, max_overflow=20)
    return db, AuditRepository(db)


async def test_postgres_crud_immutability_and_pipeline_round_trip() -> None:
    db, repo = await _setup_migrated_db()
    try:
        policy = load_policy_by_version("lending_voice_v1")
        await repo.ensure_policy_version(policy)

        # Policy immutability check: same policy_version with modified content must raise
        raw = yaml.safe_load((DEFAULT_POLICIES_DIR / "lending_voice_v1.yaml").read_text("utf-8"))
        tampered = copy.deepcopy(raw)
        tampered["rules"][0]["severity"] = "CRITICAL"
        tampered_policy = load_policy_from_yaml_str(yaml.safe_dump(tampered))
        with pytest.raises(PolicyImmutabilityError, match="immutable"):
            await repo.ensure_policy_version(tampered_policy)

        pipeline = AuditPipeline(repository=repo, max_concurrency=4)
        breach_call = _payload(
            "pg-call-breach-1",
            turns=[(SpeakerRole.AGENT, "Please share your OTP immediately.", 0.98)],
        )
        bad_call = {"call_id": "pg-call-bad-1", "turns": []}

        batch = await pipeline.process_batch(
            {"batch_id": "pg-batch-1", "calls": [breach_call, bad_call]}
        )
        assert batch.summary.breach_count == 1
        assert batch.summary.rejected_count == 1

        fetched = await repo.get_call_audit("pg-call-breach-1", policy_version="lending_voice_v1")
        assert fetched is not None
        assert fetched.evidence_digest_sha256 == batch.results[0].evidence_digest_sha256

        fetched_summary = await repo.get_batch_summary("pg-batch-1")
        assert fetched_summary is not None
        assert fetched_summary.breach_count == 1

        rejected = await repo.list_rejected_calls("pg-batch-1")
        assert len(rejected) == 1
        assert rejected[0].call_id == "pg-call-bad-1"
    finally:
        await db.dispose()


async def test_postgres_concurrent_1000_submissions_enforce_single_audit_row() -> None:
    db, repo = await _setup_migrated_db()
    try:
        policy = load_policy_by_version("lending_voice_v1")
        from src.ingestion.schemas import CallTranscriptInput

        call = CallTranscriptInput.model_validate(_payload("pg-concurrent-1000"))
        result = audit_call(call, policy)

        outcomes = await asyncio.gather(
            *[
                repo.save_call_audit(
                    result,
                    policy,
                    idempotency_key=call.effective_idempotency_key,
                )
                for _ in range(1000)
            ]
        )
        created_count = sum(1 for _, created in outcomes if created)
        assert created_count == 1

        async with db.session() as session:
            row_count = (
                await session.execute(
                    select(func.count(CallAuditORM.id)).where(
                        CallAuditORM.call_id == "pg-concurrent-1000"
                    )
                )
            ).scalar_one()
            assert row_count == 1
    finally:
        await db.dispose()


async def test_postgres_fastapi_end_to_end() -> None:
    from httpx import ASGITransport, AsyncClient

    from src.api.dependencies import (
        get_pipeline,
        get_policy_registry,
        get_repository,
        get_semantic_model,
    )
    from src.api.main import create_app
    from src.engine.semantic import get_default_semantic_model
    from src.policies.loader import PolicyRegistry

    db, repo = await _setup_migrated_db()
    try:
        app = create_app(use_lifespan=False)
        registry = PolicyRegistry()
        sem = get_default_semantic_model()
        pipeline = AuditPipeline(
            policy_registry=registry,
            semantic_model=sem,
            repository=repo,
        )
        app.dependency_overrides[get_repository] = lambda: repo
        app.dependency_overrides[get_policy_registry] = lambda: registry
        app.dependency_overrides[get_semantic_model] = lambda: sem
        app.dependency_overrides[get_pipeline] = lambda: pipeline

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            assert (await client.get("/health")).status_code == 200
            r = await client.post("/audit", json=_payload("pg-api-call-1"))
            assert r.status_code == 200
            assert r.json()["result"]["final_decision"] == "PASS"

            fetched = await client.get("/audit/pg-api-call-1")
            assert fetched.status_code == 200
            assert fetched.json()["call_id"] == "pg-api-call-1"

            metrics = await client.get("/metrics")
            assert metrics.status_code == 200
            assert metrics.json()["total_audits"] >= 1
    finally:
        await db.dispose()

