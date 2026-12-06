"""Unit tests for VoxGuard audit result contracts, SHA-256 checks, and decision invariants."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from pydantic import ValidationError

from src.engine.schemas import (
    AuditDecision,
    BatchAuditSummary,
    CallAuditResult,
    DetectionSource,
    EvidenceKind,
    FailureStage,
    FSMState,
    RejectedCallRecord,
    SemanticCalibrationInfo,
    TurnEvaluation,
    ViolationEvidence,
    ViolationSeverity,
)
from src.ingestion.schemas import SpeakerRole

VALID_HASH_A = "a" * 64
VALID_HASH_B = "0123456789abcdef" * 4


def _make_violation(
    *,
    severity: ViolationSeverity = ViolationSeverity.CRITICAL,
    source: DetectionSource = DetectionSource.DETERMINISTIC_PII,
    is_hard_invariant: bool = True,
    evidence_kind: EvidenceKind = EvidenceKind.VIOLATION,
    redacted: bool = True,
) -> ViolationEvidence:
    return ViolationEvidence(
        evidence_kind=evidence_kind,
        rule_id="POL_PII_001",
        rule_name="Sensitive PII / PCI Leakage",
        category="pii_pci_safety",
        severity=severity,
        source=source,
        is_hard_invariant=is_hard_invariant,
        turn_index=2,
        turn_id="t-2",
        related_turn_indices=[1, 2],
        speaker=SpeakerRole.AGENT,
        matched_excerpt="Please confirm OTP [REDACTED].",
        redacted=redacted,
        rationale="Agent solicited an OTP.",
        confidence=1.0 if source != DetectionSource.SEMANTIC_CLASSIFIER else 0.85,
    )


def _base_audit_kwargs() -> dict[str, Any]:
    return {
        "call_id": "call-001",
        "policy_version": "lending_voice_v1",
        "policy_sha256": VALID_HASH_A,
        "final_decision": AuditDecision.PASS,
        "highest_severity": None,
        "hard_invariant_breached": False,
        "escalation_reasons": [],
        "evidences": [],
        "fsm_trace": [],
        "turn_evaluations": [
            TurnEvaluation(
                turn_index=0,
                fsm_state_after=FSMState.DISCLOSURE_GIVEN,
                semantic_risk_score=None,
                decision=AuditDecision.PASS,
                evidences=[],
            )
        ],
        "semantic_summary": SemanticCalibrationInfo(
            model_version="none",
            max_risk_score=None,
            mean_risk_score=None,
            escalation_band=(0.35, 0.72),
            escalated_turn_indices=[],
        ),
        "processing_latency_ms": 1.25,
        "audited_at_utc": datetime(2026, 12, 5, 5, 0, tzinfo=UTC),
        "evidence_digest_sha256": VALID_HASH_B,
    }


@pytest.mark.parametrize(
    "bad_hash",
    [
        "A" * 64,  # uppercase hex rejected
        "a" * 63,  # wrong length
        "g" * 64,  # non-hex character
        "not-a-sha256-hash",
    ],
)
def test_invalid_sha256_values_are_rejected(bad_hash: str) -> None:
    for field in ("policy_sha256", "evidence_digest_sha256"):
        kwargs = _base_audit_kwargs()
        kwargs[field] = bad_hash
        with pytest.raises(
            ValidationError,
            match=r"(64 lowercase hexadecimal|at least 64 characters)",
        ):
            CallAuditResult(**kwargs)


def test_contradictory_audit_decisions_are_rejected() -> None:
    # 1. hard_invariant_breached=True cannot have PASS
    kwargs = _base_audit_kwargs()
    kwargs["hard_invariant_breached"] = True
    kwargs["evidences"] = [_make_violation()]
    with pytest.raises(ValidationError, match="final_decision=BREACH"):
        CallAuditResult(**kwargs)

    # 2. BREACH without VIOLATION evidence rejected
    kwargs = _base_audit_kwargs()
    kwargs["final_decision"] = AuditDecision.BREACH
    kwargs["highest_severity"] = ViolationSeverity.HIGH
    with pytest.raises(ValidationError, match="at least one VIOLATION"):
        CallAuditResult(**kwargs)

    # 3. BREACH with mismatched highest_severity rejected
    kwargs = _base_audit_kwargs()
    kwargs["final_decision"] = AuditDecision.BREACH
    kwargs["hard_invariant_breached"] = True
    kwargs["highest_severity"] = ViolationSeverity.LOW
    kwargs["evidences"] = [_make_violation(severity=ViolationSeverity.CRITICAL)]
    with pytest.raises(ValidationError, match="highest_severity must be CRITICAL"):
        CallAuditResult(**kwargs)

    # 4. PASS with escalation reasons or signals rejected
    kwargs = _base_audit_kwargs()
    kwargs["escalation_reasons"] = ["Low ASR confidence"]
    with pytest.raises(ValidationError, match="cannot contain escalation"):
        CallAuditResult(**kwargs)

    # 5. ESCALATE without any escalation reason or signal rejected
    kwargs = _base_audit_kwargs()
    kwargs["final_decision"] = AuditDecision.ESCALATE
    with pytest.raises(ValidationError, match="requires escalation_reasons"):
        CallAuditResult(**kwargs)

    # 6. ESCALATE with VIOLATION evidence rejected
    kwargs = _base_audit_kwargs()
    kwargs["final_decision"] = AuditDecision.ESCALATE
    kwargs["escalation_reasons"] = ["Uncertain"]
    kwargs["evidences"] = [
        _make_violation(
            source=DetectionSource.SEMANTIC_CLASSIFIER,
            is_hard_invariant=False,
        )
    ]
    with pytest.raises(ValidationError, match="cannot have VIOLATION"):
        CallAuditResult(**kwargs)


def test_valid_breach_and_escalate_and_pass_audit_results() -> None:
    pass_result = CallAuditResult(**_base_audit_kwargs())
    assert pass_result.turn_evaluations[0].semantic_risk_score is None

    breach_kwargs = _base_audit_kwargs()
    breach_kwargs["final_decision"] = AuditDecision.BREACH
    breach_kwargs["hard_invariant_breached"] = True
    breach_kwargs["highest_severity"] = ViolationSeverity.CRITICAL
    breach_kwargs["evidences"] = [_make_violation()]
    breach_result = CallAuditResult(**breach_kwargs)
    assert breach_result.evidences[0].redacted is True
    assert breach_result.evidences[0].turn_id == "t-2"
    assert breach_result.evidences[0].related_turn_indices == [1, 2]

    esc_signal = _make_violation(
        severity=ViolationSeverity.LOW,
        source=DetectionSource.DETERMINISTIC_QUALITY,
        is_hard_invariant=False,
        evidence_kind=EvidenceKind.ESCALATION_SIGNAL,
        redacted=False,
    )
    esc_kwargs = _base_audit_kwargs()
    esc_kwargs["final_decision"] = AuditDecision.ESCALATE
    esc_kwargs["escalation_reasons"] = ["Low ASR confidence on turn 2"]
    esc_kwargs["evidences"] = [esc_signal]
    esc_result = CallAuditResult(**esc_kwargs)
    assert esc_result.highest_severity is None
    assert esc_result.evidences[0].evidence_kind == EvidenceKind.ESCALATION_SIGNAL


def test_evidence_redaction_and_evidence_kind_validation() -> None:
    # SEMANTIC_CLASSIFIER cannot set is_hard_invariant=True
    with pytest.raises(ValidationError, match="SEMANTIC_CLASSIFIER"):
        _make_violation(
            source=DetectionSource.SEMANTIC_CLASSIFIER,
            is_hard_invariant=True,
        )

    # ESCALATION_SIGNAL cannot set is_hard_invariant=True
    with pytest.raises(ValidationError, match="ESCALATION_SIGNAL"):
        _make_violation(
            source=DetectionSource.DETERMINISTIC_QUALITY,
            evidence_kind=EvidenceKind.ESCALATION_SIGNAL,
            is_hard_invariant=True,
        )

    # Negative related_turn_indices rejected
    with pytest.raises(ValidationError, match="negative index"):
        ViolationEvidence(
            evidence_kind=EvidenceKind.VIOLATION,
            rule_id="POL_SAFE_001",
            rule_name="Harassment",
            category="harassment_coercion",
            severity=ViolationSeverity.CRITICAL,
            source=DetectionSource.SEMANTIC_CLASSIFIER,
            is_hard_invariant=False,
            turn_index=2,
            related_turn_indices=[0, -1],
            speaker=SpeakerRole.AGENT,
            matched_excerpt="Snippet",
            redacted=False,
            rationale="Coercive language.",
            confidence=0.81,
        )


def test_turn_evaluation_consistency_and_nullable_semantic_score() -> None:
    turn_ok = TurnEvaluation(
        turn_index=0,
        fsm_state_after=FSMState.CALL_INITIATED,
        semantic_risk_score=None,
        decision=AuditDecision.PASS,
        evidences=[],
    )
    assert turn_ok.semantic_risk_score is None

    with pytest.raises(ValidationError, match="decision=BREACH"):
        TurnEvaluation(
            turn_index=0,
            fsm_state_after=FSMState.CALL_INITIATED,
            semantic_risk_score=0.1,
            decision=AuditDecision.PASS,
            evidences=[_make_violation()],
        )

    with pytest.raises(ValidationError, match="at least one VIOLATION"):
        TurnEvaluation(
            turn_index=0,
            fsm_state_after=FSMState.CALL_INITIATED,
            semantic_risk_score=0.9,
            decision=AuditDecision.BREACH,
            evidences=[],
        )


def test_batch_summary_and_rejected_call_record_classification() -> None:
    summary = BatchAuditSummary(
        batch_id="batch-1",
        total_submitted=10,
        audited_count=8,
        rejected_count=2,
        pass_count=5,
        escalate_count=1,
        breach_count=2,
        total_duration_ms=25.0,
        throughput_calls_per_sec=400.0,
    )
    assert summary.total_submitted == 10

    with pytest.raises(ValidationError, match="total_submitted must equal"):
        BatchAuditSummary(
            batch_id="batch-2",
            total_submitted=10,
            audited_count=7,
            rejected_count=2,
            pass_count=5,
            escalate_count=1,
            breach_count=1,
            total_duration_ms=10.0,
            throughput_calls_per_sec=100.0,
        )

    with pytest.raises(ValidationError, match="audited_count must equal"):
        BatchAuditSummary(
            batch_id="batch-3",
            total_submitted=10,
            audited_count=8,
            rejected_count=2,
            pass_count=5,
            escalate_count=2,
            breach_count=2,
            total_duration_ms=10.0,
            throughput_calls_per_sec=100.0,
        )

    ist = timezone(timedelta(hours=5, minutes=30))
    rej = RejectedCallRecord(
        batch_id="batch-1",
        call_id="call-99",
        failure_stage=FailureStage.SCHEMA_VALIDATION,
        error_code="INVALID_CALL_PAYLOAD",
        error_message="Missing required field",
        rejected_at_utc=datetime(2026, 12, 5, 10, 0, tzinfo=ist),
    )
    assert rej.failure_stage == FailureStage.SCHEMA_VALIDATION
    assert rej.rejected_at_utc.tzinfo == UTC
