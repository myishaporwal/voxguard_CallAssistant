"""Unit tests for PostgreSQL configuration, ORM constraints, Alembic DDL, and pipeline wiring."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.engine.pipeline import AuditPipeline
from src.engine.schemas import CallAuditResult
from src.ingestion.schemas import SpeakerRole
from src.persistence.database import (
    DatabaseConfigurationError,
    DatabaseManager,
    PersistenceError,
    get_database_url_from_env,
    validate_postgres_async_url,
)
from src.persistence.models import (
    BatchRunORM,
    CallAuditORM,
    PolicyVersionORM,
    RejectedCallORM,
    TurnEvaluationORM,
    ViolationEvidenceORM,
)
from tests.unit.test_pipeline import _payload

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "sqlite:///voxguard.db",
        "sqlite+aiosqlite:///voxguard.db",
        "postgresql://user:pass@localhost:5432/voxguard",
        "postgresql+psycopg2://user:pass@localhost:5432/voxguard",
        "mysql+aiomysql://user:pass@localhost:3306/voxguard",
    ],
)
def test_non_postgres_asyncpg_urls_are_strictly_rejected(bad_url: str) -> None:
    with pytest.raises(DatabaseConfigurationError):
        validate_postgres_async_url(bad_url)


def test_valid_postgres_asyncpg_url_and_missing_env_error(monkeypatch: pytest.MonkeyPatch) -> None:
    valid = "postgresql+asyncpg://vox:guard@localhost:5432/voxguard"
    assert validate_postgres_async_url(valid) == valid

    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(DatabaseConfigurationError, match="DATABASE_URL"):
        get_database_url_from_env()

    db = DatabaseManager(valid, pool_size=2, max_overflow=4)
    assert db.engine.dialect.name == "postgresql"


def test_orm_models_declare_expected_tables_and_unique_constraints() -> None:
    assert PolicyVersionORM.__tablename__ == "policy_versions"
    assert BatchRunORM.__tablename__ == "batch_runs"
    assert CallAuditORM.__tablename__ == "call_audits"
    assert ViolationEvidenceORM.__tablename__ == "violation_evidences"
    assert TurnEvaluationORM.__tablename__ == "turn_evaluations"
    assert RejectedCallORM.__tablename__ == "rejected_calls"

    policy_uqs = {c.name for c in PolicyVersionORM.__table__.constraints}
    assert {"uq_policy_versions_version", "uq_policy_versions_sha256"}.issubset(policy_uqs)

    audit_uqs = {c.name for c in CallAuditORM.__table__.constraints}
    assert {"uq_call_audits_call_policy_sha", "uq_call_audits_idempotency_key"}.issubset(
        audit_uqs
    )

    turn_uqs = {c.name for c in TurnEvaluationORM.__table__.constraints}
    assert "uq_turn_eval_audit_turn" in turn_uqs


def test_alembic_offline_ddl_generates_all_postgres_tables() -> None:
    alembic_exe = Path(sys.executable).with_name("alembic.exe")
    if not alembic_exe.exists():
        alembic_exe = Path(sys.executable).with_name("alembic")

    env = os.environ.copy()
    env["DATABASE_URL"] = "postgresql+asyncpg://vox:guard@localhost:5432/voxguard"

    proc = subprocess.run(
        [str(alembic_exe), "upgrade", "head", "--sql"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    ddl = proc.stdout
    for table_name in (
        "policy_versions",
        "batch_runs",
        "call_audits",
        "violation_evidences",
        "turn_evaluations",
        "rejected_calls",
    ):
        assert f"CREATE TABLE {table_name}" in ddl
    assert "uq_call_audits_call_policy_sha" in ddl
    assert "uq_call_audits_idempotency_key" in ddl
    assert "JSONB" in ddl


async def test_pipeline_calls_repository_and_propagates_persistence_errors() -> None:
    saved_calls: list[tuple[str, int]] = []

    class _FakeRepo:
        async def save_batch_run(
            self,
            batch_result,
            policies_by_version,
            *,
            idempotency_keys_by_call=None,
        ):
            saved_calls.append((batch_result.summary.batch_id, len(batch_result.results)))
            assert "lending_voice_v1" in policies_by_version
            assert idempotency_keys_by_call is not None
            return batch_result

    pipeline = AuditPipeline(repository=_FakeRepo())  # type: ignore[arg-type]
    c1 = _payload("call-repo-1")
    out = await pipeline.process_batch({"batch_id": "b-repo-1", "calls": [c1]})
    assert saved_calls == [("b-repo-1", 1)]
    assert isinstance(out.results[0], CallAuditResult)

    class _FailingRepo:
        async def save_batch_run(self, *args, **kwargs):
            raise PersistenceError("Simulated Postgres outage")

    failing_pipeline = AuditPipeline(repository=_FailingRepo())  # type: ignore[arg-type]
    with pytest.raises(PersistenceError, match="Simulated Postgres outage"):
        await failing_pipeline.process_batch(
            {
                "batch_id": "b-fail",
                "calls": [_payload("call-fail", turns=[(SpeakerRole.AGENT, "Hello.", 0.9)])],
            }
        )
