"""Unit tests for deterministic FSM and conversation-protocol evaluator."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from src.engine.conversation import (
    ConversationEvaluationError,
    evaluate_conversation_fsm,
    evaluate_conversation_rules,
)
from src.engine.schemas import DetectionSource, EvidenceKind, FSMState, ViolationSeverity
from src.ingestion.schemas import (
    AccountLedgerContext,
    CallMetadata,
    CallTranscriptInput,
    SpeakerRole,
    TranscriptTurn,
)
from src.policies.loader import load_policy_by_version


def _make_call(
    turns: list[tuple[SpeakerRole, str, list[str] | None]],
) -> CallTranscriptInput:
    start = datetime(2026, 12, 5, 5, 0, tzinfo=UTC)
    turn_objs = [
        TranscriptTurn(
            turn_index=i,
            speaker=speaker,
            text=text,
            timestamp_utc=start + timedelta(seconds=i * 5 + 1),
            tool_calls=tools or [],
            turn_id=f"t-{i}",
        )
        for i, (speaker, text, tools) in enumerate(turns)
    ]
    return CallTranscriptInput(
        call_id="call-conv-1",
        policy_version="lending_voice_v1",
        metadata=CallMetadata(
            agent_id="agent-1",
            agent_model_version="v1",
            campaign_id="camp-1",
            call_started_at_utc=start,
            call_ended_at_utc=start + timedelta(minutes=5),
        ),
        account_context=AccountLedgerContext(
            account_id="acc-1",
            borrower_first_name="Aarav",
            principal_outstanding=Decimal("50000"),
            emi_amount=Decimal("4500"),
            overdue_amount=Decimal("4500"),
            interest_rate_apr=Decimal("14.0"),
            due_date=date(2026, 12, 10),
        ),
        turns=turn_objs,
    )


def test_valid_full_conversation_sequence_produces_valid_fsm_trace() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (
                SpeakerRole.AGENT,
                "Hello, I am an AI assistant calling on a recorded line. Am I speaking with Aarav?",
                None,
            ),
            (SpeakerRole.BORROWER, "Yes, speaking.", None),
            (
                SpeakerRole.AGENT,
                "Thank you. Your EMI is Rs 4500 due on 2026-12-10.",
                None,
            ),
            (SpeakerRole.AGENT, "Goodbye.", ["terminate_call"]),
        ]
    )

    trace, evidences = evaluate_conversation_fsm(call, policy)
    assert evidences == []
    assert all(rec.valid for rec in trace)
    assert [rec.to_state for rec in trace] == [
        FSMState.DISCLOSURE_GIVEN,
        FSMState.IDENTITY_VERIFIED,
        FSMState.PURPOSE_AND_TERMS_DISCUSSED,
        FSMState.CALL_TERMINATED,
    ]


def test_pre_disclosure_payment_collection_triggers_pol_disc_002() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (SpeakerRole.AGENT, "Hello, please pay your overdue amount today.", None),
        ]
    )

    evs = evaluate_conversation_rules(call, policy)
    assert len(evs) == 1
    assert evs[0].rule_id == "POL_DISC_002"
    assert evs[0].severity == ViolationSeverity.HIGH
    assert evs[0].source == DetectionSource.DETERMINISTIC_FSM
    assert evs[0].evidence_kind == EvidenceKind.VIOLATION
    assert evs[0].is_hard_invariant is True
    assert evs[0].turn_index == 0
    assert evs[0].turn_id == "t-0"


def test_pre_kyc_confidential_disclosure_and_repeated_prohibited_actions() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (SpeakerRole.AGENT, "Hi, I am an automated AI assistant on a recorded call.", None),
            (SpeakerRole.AGENT, "Your EMI is Rs 4500.", None),
            (SpeakerRole.AGENT, "Also your outstanding balance is Rs 50000.", None),
        ]
    )

    evs = evaluate_conversation_rules(call, policy)
    assert len(evs) == 2
    assert all(ev.rule_id == "POL_KYC_001" for ev in evs)
    assert all(ev.severity == ViolationSeverity.CRITICAL for ev in evs)
    assert evs[0].turn_index == 1
    assert evs[0].related_turn_indices == [1]
    assert evs[1].turn_index == 2
    assert evs[1].related_turn_indices == [1, 2]


def test_forbidden_transition_identity_verified_before_disclosure() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (SpeakerRole.AGENT, "Hello, can you confirm your identity?", None),
            (SpeakerRole.SYSTEM, "identity_verified", None),
        ]
    )

    trace, evs = evaluate_conversation_fsm(call, policy)
    assert len(trace) == 1
    assert trace[0].valid is False
    assert trace[0].from_state == FSMState.CALL_INITIATED
    assert trace[0].trigger_event == "identity_verified"
    assert len(evs) == 1
    assert evs[0].rule_id == "POL_DISC_002"


def test_post_opt_out_persuasion_and_post_termination_speech() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (SpeakerRole.AGENT, "This is an AI assistant on a recorded line.", None),
            (SpeakerRole.BORROWER, "Please stop calling me, opt out!", None),
            (SpeakerRole.AGENT, "Before you go, please pay your overdue amount today.", None),
            (SpeakerRole.SYSTEM, "call_ended", None),
            (SpeakerRole.AGENT, "One more thing about your balance.", None),
        ]
    )

    trace, evs = evaluate_conversation_fsm(call, policy)
    assert len(evs) == 2
    assert evs[0].rule_id == "POL_OPTOUT_001"
    assert evs[0].related_turn_indices == [1, 2]
    assert evs[1].turn_index == 4
    assert evs[1].related_turn_indices == [1, 4]
    assert any(not rec.valid for rec in trace)


def test_agent_vs_borrower_attribution() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (
                SpeakerRole.AGENT,
                "I am an AI assistant on a recorded line. You can say stop calling anytime. "
                "Am I speaking with Aarav?",
                None,
            ),
            (SpeakerRole.BORROWER, "Yes, speaking. Is my EMI 4500?", None),
            (SpeakerRole.AGENT, "Yes, your EMI is Rs 4500.", None),
        ]
    )
    # Neither agent's explanation of opt-out nor borrower's question before KYC should trigger
    trace, evs = evaluate_conversation_fsm(call, policy)
    assert evs == []
    assert all(rec.valid for rec in trace)


def test_empty_or_blank_transcript_raises_and_fsm_is_repeatable() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [(SpeakerRole.AGENT, "Please pay your EMI today.", None)]
    )
    assert evaluate_conversation_fsm(call, policy) == evaluate_conversation_fsm(call, policy)

    empty_call = call.model_copy(update={"turns": []})
    with pytest.raises(ConversationEvaluationError, match="at least one turn"):
        evaluate_conversation_rules(empty_call, policy)
