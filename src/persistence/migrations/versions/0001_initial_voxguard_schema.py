"""Initial VoxGuard PostgreSQL 16 schema with idempotency and policy immutability.

Revision ID: 0001_initial_voxguard
Revises:
Create Date: 2026-12-05 18:08:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_voxguard"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "policy_versions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("policy_version", sa.String(length=64), nullable=False),
        sa.Column("policy_sha256", sa.String(length=64), nullable=False),
        sa.Column("effective_date", sa.Date(), nullable=False),
        sa.Column("regulatory_framework", sa.String(length=256), nullable=False),
        sa.Column("policy_payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at_utc",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("policy_sha256", name="uq_policy_versions_sha256"),
        sa.UniqueConstraint("policy_version", name="uq_policy_versions_version"),
    )

    op.create_table(
        "batch_runs",
        sa.Column("batch_id", sa.String(length=128), nullable=False),
        sa.Column("total_submitted", sa.Integer(), nullable=False),
        sa.Column("audited_count", sa.Integer(), nullable=False),
        sa.Column("rejected_count", sa.Integer(), nullable=False),
        sa.Column("pass_count", sa.Integer(), nullable=False),
        sa.Column("escalate_count", sa.Integer(), nullable=False),
        sa.Column("breach_count", sa.Integer(), nullable=False),
        sa.Column("deduplicated_count", sa.Integer(), nullable=False),
        sa.Column("total_duration_ms", sa.Float(), nullable=False),
        sa.Column("throughput_calls_per_sec", sa.Float(), nullable=False),
        sa.Column(
            "created_at_utc",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("batch_id"),
    )

    op.create_table(
        "call_audits",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("call_id", sa.String(length=128), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("policy_version_id", sa.Integer(), nullable=False),
        sa.Column("policy_version", sa.String(length=64), nullable=False),
        sa.Column("policy_sha256", sa.String(length=64), nullable=False),
        sa.Column("batch_id", sa.String(length=128), nullable=True),
        sa.Column("final_decision", sa.String(length=16), nullable=False),
        sa.Column("highest_severity", sa.String(length=16), nullable=True),
        sa.Column("hard_invariant_breached", sa.Boolean(), nullable=False),
        sa.Column(
            "escalation_reasons", postgresql.JSONB(astext_type=sa.Text()), nullable=False
        ),
        sa.Column("fsm_trace", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("semantic_summary", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("processing_latency_ms", sa.Float(), nullable=False),
        sa.Column("audited_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("evidence_digest_sha256", sa.String(length=64), nullable=False),
        sa.ForeignKeyConstraint(["batch_id"], ["batch_runs.batch_id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(
            ["policy_version_id"], ["policy_versions.id"], ondelete="RESTRICT"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("call_id", "policy_sha256", name="uq_call_audits_call_policy_sha"),
        sa.UniqueConstraint("idempotency_key", name="uq_call_audits_idempotency_key"),
    )
    op.create_index("ix_call_audits_audited_at_utc", "call_audits", ["audited_at_utc"])
    op.create_index("ix_call_audits_batch_id", "call_audits", ["batch_id"])
    op.create_index("ix_call_audits_call_id", "call_audits", ["call_id"])
    op.create_index("ix_call_audits_final_decision", "call_audits", ["final_decision"])
    op.create_index(
        "ix_call_audits_hard_invariant_breached", "call_audits", ["hard_invariant_breached"]
    )
    op.create_index("ix_call_audits_highest_severity", "call_audits", ["highest_severity"])
    op.create_index(
        "ix_call_audits_policy_decision_created",
        "call_audits",
        ["policy_version", "final_decision", "audited_at_utc"],
    )

    op.create_table(
        "violation_evidences",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("call_audit_id", sa.BigInteger(), nullable=False),
        sa.Column("evidence_kind", sa.String(length=32), nullable=False),
        sa.Column("rule_id", sa.String(length=64), nullable=False),
        sa.Column("rule_name", sa.String(length=160), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("is_hard_invariant", sa.Boolean(), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=True),
        sa.Column("turn_id", sa.String(length=128), nullable=True),
        sa.Column(
            "related_turn_indices", postgresql.JSONB(astext_type=sa.Text()), nullable=False
        ),
        sa.Column("speaker", sa.String(length=16), nullable=True),
        sa.Column("matched_excerpt", sa.Text(), nullable=False),
        sa.Column("redacted", sa.Boolean(), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=False),
        sa.Column("expected_value", sa.String(length=256), nullable=True),
        sa.Column("observed_value", sa.String(length=256), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["call_audit_id"], ["call_audits.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_violation_evidences_call_audit_id", "violation_evidences", ["call_audit_id"]
    )
    op.create_index("ix_violation_evidences_category", "violation_evidences", ["category"])
    op.create_index(
        "ix_violation_evidences_evidence_kind", "violation_evidences", ["evidence_kind"]
    )
    op.create_index("ix_violation_evidences_rule_id", "violation_evidences", ["rule_id"])
    op.create_index("ix_violation_evidences_severity", "violation_evidences", ["severity"])

    op.create_table(
        "turn_evaluations",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("call_audit_id", sa.BigInteger(), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("fsm_state_after", sa.String(length=64), nullable=False),
        sa.Column("semantic_risk_score", sa.Float(), nullable=True),
        sa.Column("semantic_label", sa.String(length=64), nullable=True),
        sa.Column("decision", sa.String(length=16), nullable=False),
        sa.ForeignKeyConstraint(["call_audit_id"], ["call_audits.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("call_audit_id", "turn_index", name="uq_turn_eval_audit_turn"),
    )
    op.create_index("ix_turn_evaluations_call_audit_id", "turn_evaluations", ["call_audit_id"])

    op.create_table(
        "rejected_calls",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("batch_id", sa.String(length=128), nullable=True),
        sa.Column("call_id", sa.String(length=128), nullable=True),
        sa.Column("failure_stage", sa.String(length=64), nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=False),
        sa.Column("rejected_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_rejected_calls_batch_id", "rejected_calls", ["batch_id"])
    op.create_index("ix_rejected_calls_call_id", "rejected_calls", ["call_id"])
    op.create_index("ix_rejected_calls_failure_stage", "rejected_calls", ["failure_stage"])


def downgrade() -> None:
    op.drop_table("rejected_calls")
    op.drop_table("turn_evaluations")
    op.drop_table("violation_evidences")
    op.drop_table("call_audits")
    op.drop_table("batch_runs")
    op.drop_table("policy_versions")
