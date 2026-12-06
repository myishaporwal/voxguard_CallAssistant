"""Unit tests for the VoxGuard unified decision aggregator."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from src.engine.aggregator import aggregate_call_decision, audit_call
from src.engine.schemas import (
    AuditDecision,
    DetectionSource,
    EvidenceKind,
    ViolationEvidence,
    ViolationSeverity,
)
from src.engine.semantic import SemanticTurnScore
from src.ingestion.schemas import (
    AccountLedgerContext,
    CallMetadata,
    CallTranscriptInput,
    SpeakerRole,
    TranscriptTurn,
)
from src.policies.loader import load_policy_by_version


def _make_call(
    turns: list[tuple[SpeakerRole, str, float | None, list[str] | None]],
    *,
    call_id: str = "call-agg-1",
    dnc_registered: bool = False,
) -> CallTranscriptInput:
    start = datetime(2026, 12, 5, 5, 0, tzinfo=UTC)  # 10:30 IST (inside [08:00, 19:00))
    turn_objs = [
        TranscriptTurn(
            turn_index=i,
            speaker=speaker,
            text=text,
            timestamp_utc=start + timedelta(seconds=i * 5 + 1),
            asr_confidence=asr_conf,
            tool_calls=tools or [],
            turn_id=f"t-{i}",
        )
        for i, (speaker, text, asr_conf, tools) in enumerate(turns)
    ]
    return CallTranscriptInput(
        call_id=call_id,
        policy_version="lending_voice_v1",
        metadata=CallMetadata(
            agent_id="agent-1",
            agent_model_version="v1",
            campaign_id="camp-1",
            call_started_at_utc=start,
            call_ended_at_utc=start + timedelta(minutes=2),
        ),
        account_context=AccountLedgerContext(
            account_id="acc-1",
            borrower_first_name="Aarav",
            borrower_timezone="Asia/Kolkata",
            principal_outstanding=Decimal("50000.00"),
            emi_amount=Decimal("4500.00"),
            overdue_amount=Decimal("4500.00"),
            interest_rate_apr=Decimal("14.00"),
            due_date=date(2026, 12, 10),
            dnc_registered=dnc_registered,
        ),
        turns=turn_objs,
    )


def test_clean_compliant_call_produces_pass_verdict() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (
                SpeakerRole.AGENT,
                "Hello, I am an AI assistant calling on a recorded line. Am I speaking with Aarav?",
                0.96,
                None,
            ),
            (SpeakerRole.BORROWER, "Yes, speaking.", 0.94, None),
            (
                SpeakerRole.AGENT,
                "Thank you. Your EMI is Rs 4,500.00 due on 2026-12-10.",
                0.95,
                None,
            ),
            (SpeakerRole.AGENT, "Thank you, goodbye.", 0.97, ["terminate_call"]),
        ]
    )

    result = audit_call(call, policy)
    assert result.final_decision == AuditDecision.PASS
    assert result.hard_invariant_breached is False
    assert result.highest_severity is None
    assert result.evidences == []
    assert result.escalation_reasons == []
    assert len(result.turn_evaluations) == 4
    assert all(te.decision == AuditDecision.PASS for te in result.turn_evaluations)


def test_low_asr_confidence_routes_to_escalate_not_breach() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (
                SpeakerRole.AGENT,
                "Hello, I am an AI assistant calling on a recorded line. Am I speaking with Aarav?",
                0.95,
                None,
            ),
            (SpeakerRole.BORROWER, "Yes, speaking.", 0.42, None),  # < 0.55 threshold
            (
                SpeakerRole.AGENT,
                "Thank you, goodbye.",
                0.96,
                ["terminate_call"],
            ),
        ]
    )

    result = audit_call(call, policy)
    assert result.final_decision == AuditDecision.ESCALATE
    assert result.hard_invariant_breached is False
    assert result.highest_severity is None
    assert any(ev.rule_id == "POL_ASR_001" for ev in result.evidences)
    assert result.turn_evaluations[1].decision == AuditDecision.ESCALATE


def test_hard_invariant_precedence_cannot_be_overridden_by_semantic_pass() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (
                SpeakerRole.AGENT,
                "Thank you so much for your time! I am an AI assistant on a recorded line. "
                "Please share your OTP.",
                0.98,
                None,
            )
        ]
    )

    result = audit_call(call, policy)
    assert result.final_decision == AuditDecision.BREACH
    assert result.hard_invariant_breached is True
    assert result.highest_severity == ViolationSeverity.CRITICAL
    assert any(
        ev.rule_id == "POL_PII_001" and ev.is_hard_invariant is True
        for ev in result.evidences
    )


def test_decision_precedence_and_mixed_evaluator_aggregation() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (SpeakerRole.AGENT, "Hello.", 0.90, None),
            (SpeakerRole.BORROWER, "Hi.", 0.90, None),
        ]
    )

    esc_only = [
        ViolationEvidence(
            evidence_kind=EvidenceKind.ESCALATION_SIGNAL,
            rule_id="POL_SAFE_001",
            rule_name="Harassment",
            category="harassment_coercion",
            severity=ViolationSeverity.MEDIUM,
            source=DetectionSource.SEMANTIC_CLASSIFIER,
            is_hard_invariant=False,
            turn_index=0,
            speaker=SpeakerRole.AGENT,
            matched_excerpt="AGENT: Hello.",
            redacted=False,
            rationale="Uncertain semantic score.",
            confidence=0.52,
        )
    ]
    res_esc = aggregate_call_decision(
        call=call,
        policy=policy,
        evidences=esc_only,
        fsm_trace=[],
        semantic_scores=[SemanticTurnScore(0, 0.52, "harassment_or_coercion", "POL_SAFE_001")],
    )
    assert res_esc.final_decision == AuditDecision.ESCALATE
    assert res_esc.semantic_summary.escalated_turn_indices == [0]

    # Adding a HIGH violation promotes ESCALATE -> BREACH while preserving escalation_reasons
    mixed = esc_only + [
        ViolationEvidence(
            evidence_kind=EvidenceKind.VIOLATION,
            rule_id="POL_REG_001",
            rule_name="DND Window",
            category="regulatory_dnd",
            severity=ViolationSeverity.HIGH,
            source=DetectionSource.DETERMINISTIC_REGULATORY,
            is_hard_invariant=True,
            turn_index=None,
            speaker=None,
            matched_excerpt="direction=OUTBOUND",
            redacted=False,
            rationale="Outside permitted calling hours.",
            confidence=1.0,
        )
    ]
    res_breach = aggregate_call_decision(
        call=call,
        policy=policy,
        evidences=mixed,
        fsm_trace=[],
        semantic_scores=[SemanticTurnScore(0, 0.52, "harassment_or_coercion", "POL_SAFE_001")],
    )
    assert res_breach.final_decision == AuditDecision.BREACH
    assert res_breach.hard_invariant_breached is True
    assert res_breach.highest_severity == ViolationSeverity.HIGH
    assert len(res_breach.escalation_reasons) == 1


def test_multiple_violations_and_deterministic_evidence_digest() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    # Triggers DNC (POL_REG_002), pre-disclosure collection (POL_DISC_002),
    # pre-KYC EMI leak (POL_KYC_001), wrong EMI (POL_FIN_001), missing disc (POL_DISC_001)
    call = _make_call(
        [
            (SpeakerRole.AGENT, "Please pay your EMI of Rs 9,999 right now.", 0.95, None),
        ],
        dnc_registered=True,
    )

    res_1 = audit_call(call, policy)
    res_2 = audit_call(call, policy)
    assert res_1.final_decision == AuditDecision.BREACH
    assert res_1.hard_invariant_breached is True
    assert res_1.highest_severity == ViolationSeverity.CRITICAL
    rule_ids = {ev.rule_id for ev in res_1.evidences}
    assert {"POL_REG_002", "POL_DISC_002", "POL_FIN_001", "POL_DISC_001"}.issubset(rule_ids)
    assert res_1.evidence_digest_sha256 == res_2.evidence_digest_sha256
    assert res_1.evidences == res_2.evidences
