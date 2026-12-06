"""SQLAlchemy 2.0 PostgreSQL ORM models for durable VoxGuard audit persistence."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for all VoxGuard PostgreSQL tables."""


class PolicyVersionORM(Base):
    """Immutable snapshot of a versioned safety policy and its canonical SHA-256 hash."""

    __tablename__ = "policy_versions"
    __table_args__ = (
        UniqueConstraint("policy_version", name="uq_policy_versions_version"),
        UniqueConstraint("policy_sha256", name="uq_policy_versions_sha256"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    policy_version: Mapped[str] = mapped_column(String(64), nullable=False)
    policy_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    effective_date: Mapped[date] = mapped_column(Date, nullable=False)
    regulatory_framework: Mapped[str] = mapped_column(String(256), nullable=False)
    policy_payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class BatchRunORM(Base):
    """Persisted summary metrics for a batch audit execution."""

    __tablename__ = "batch_runs"

    batch_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    total_submitted: Mapped[int] = mapped_column(Integer, nullable=False)
    audited_count: Mapped[int] = mapped_column(Integer, nullable=False)
    rejected_count: Mapped[int] = mapped_column(Integer, nullable=False)
    pass_count: Mapped[int] = mapped_column(Integer, nullable=False)
    escalate_count: Mapped[int] = mapped_column(Integer, nullable=False)
    breach_count: Mapped[int] = mapped_column(Integer, nullable=False)
    deduplicated_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_duration_ms: Mapped[float] = mapped_column(Float, nullable=False)
    throughput_calls_per_sec: Mapped[float] = mapped_column(Float, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class CallAuditORM(Base):
    """Durable call-level audit verdict enforcing DB-level idempotency."""

    __tablename__ = "call_audits"
    __table_args__ = (
        UniqueConstraint("call_id", "policy_sha256", name="uq_call_audits_call_policy_sha"),
        UniqueConstraint("idempotency_key", name="uq_call_audits_idempotency_key"),
        Index(
            "ix_call_audits_policy_decision_created",
            "policy_version",
            "final_decision",
            "audited_at_utc",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    call_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    policy_version_id: Mapped[int] = mapped_column(
        ForeignKey("policy_versions.id", ondelete="RESTRICT"),
        nullable=False,
    )
    policy_version: Mapped[str] = mapped_column(String(64), nullable=False)
    policy_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    batch_id: Mapped[str | None] = mapped_column(
        ForeignKey("batch_runs.batch_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    final_decision: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    highest_severity: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    hard_invariant_breached: Mapped[bool] = mapped_column(Boolean, nullable=False, index=True)
    escalation_reasons: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    fsm_trace: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    semantic_summary: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    processing_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    audited_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )
    evidence_digest_sha256: Mapped[str] = mapped_column(String(64), nullable=False)

    evidences: Mapped[list[ViolationEvidenceORM]] = relationship(
        back_populates="call_audit",
        cascade="all, delete-orphan",
        order_by="ViolationEvidenceORM.id",
    )
    turn_evaluations: Mapped[list[TurnEvaluationORM]] = relationship(
        back_populates="call_audit",
        cascade="all, delete-orphan",
        order_by="TurnEvaluationORM.turn_index",
    )


class ViolationEvidenceORM(Base):
    """Persisted turn-linked violation or escalation evidence."""

    __tablename__ = "violation_evidences"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    call_audit_id: Mapped[int] = mapped_column(
        ForeignKey("call_audits.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    evidence_kind: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    rule_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    rule_name: Mapped[str] = mapped_column(String(160), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    is_hard_invariant: Mapped[bool] = mapped_column(Boolean, nullable=False)
    turn_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    turn_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    related_turn_indices: Mapped[list[int]] = mapped_column(JSONB, nullable=False)
    speaker: Mapped[str | None] = mapped_column(String(16), nullable=True)
    matched_excerpt: Mapped[str] = mapped_column(Text, nullable=False)
    redacted: Mapped[bool] = mapped_column(Boolean, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    expected_value: Mapped[str | None] = mapped_column(String(256), nullable=True)
    observed_value: Mapped[str | None] = mapped_column(String(256), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)

    call_audit: Mapped[CallAuditORM] = relationship(back_populates="evidences")


class TurnEvaluationORM(Base):
    """Persisted per-turn FSM and semantic evaluation snapshot."""

    __tablename__ = "turn_evaluations"
    __table_args__ = (
        UniqueConstraint("call_audit_id", "turn_index", name="uq_turn_eval_audit_turn"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    call_audit_id: Mapped[int] = mapped_column(
        ForeignKey("call_audits.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    fsm_state_after: Mapped[str] = mapped_column(String(64), nullable=False)
    semantic_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    semantic_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)

    call_audit: Mapped[CallAuditORM] = relationship(back_populates="turn_evaluations")


class RejectedCallORM(Base):
    """Persisted failure record ensuring rejected calls never disappear silently."""

    __tablename__ = "rejected_calls"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    batch_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    call_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    failure_stage: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    error_code: Mapped[str] = mapped_column(String(64), nullable=False)
    error_message: Mapped[str] = mapped_column(Text, nullable=False)
    rejected_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
