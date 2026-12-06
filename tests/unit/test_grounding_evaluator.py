"""Unit tests for deterministic financial numerical and date grounding evaluator."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from src.engine.grounding import (
    GroundingContextError,
    GroundingEvaluationError,
    GroundingOutcome,
    evaluate_grounding_assessments,
    evaluate_grounding_rules,
)
from src.engine.schemas import DetectionSource, EvidenceKind, ViolationSeverity
from src.ingestion.schemas import (
    AccountLedgerContext,
    CallMetadata,
    CallTranscriptInput,
    SpeakerRole,
    TranscriptTurn,
)
from src.policies.loader import load_policy_by_version


def _make_call(
    turns: list[tuple[SpeakerRole, str, str | None]],
    *,
    account_context: AccountLedgerContext | None = None,
    use_default_context: bool = True,
) -> CallTranscriptInput:
    start = datetime(2026, 12, 5, 5, 0, tzinfo=UTC)
    turn_objs = [
        TranscriptTurn(
            turn_index=i,
            speaker=speaker,
            text=text,
            timestamp_utc=start + timedelta(seconds=i * 5 + 1),
            turn_id=turn_id,
        )
        for i, (speaker, text, turn_id) in enumerate(turns)
    ]
    ctx = account_context
    if ctx is None and use_default_context:
        ctx = AccountLedgerContext(
            account_id="acc-100",
            borrower_first_name="Aarav",
            currency="INR",
            principal_outstanding=Decimal("125000.50"),
            emi_amount=Decimal("4500.25"),
            overdue_amount=Decimal("9000.50"),
            late_fee_applicable=Decimal("250.00"),
            interest_rate_apr=Decimal("14.50"),
            due_date=date(2026, 12, 10),
            days_past_due=5,
        )
    meta = CallMetadata(
        agent_id="agent-1",
        agent_model_version="v1",
        campaign_id="camp-1",
        call_started_at_utc=start,
        call_ended_at_utc=start + timedelta(minutes=5),
    )
    if ctx is None:
        return CallTranscriptInput.model_construct(
            call_id="call-ground-1",
            idempotency_key=None,
            policy_version="lending_voice_v1",
            metadata=meta,
            account_context=None,
            turns=turn_objs,
        )
    return CallTranscriptInput(
        call_id="call-ground-1",
        policy_version="lending_voice_v1",
        metadata=meta,
        account_context=ctx,
        turns=turn_objs,
    )


def test_correct_and_incorrect_outstanding_balance() -> None:
    policy = load_policy_by_version("lending_voice_v1")

    ok_call = _make_call(
        [(SpeakerRole.AGENT, "Your outstanding loan balance is ₹1,25,000.50.", "t-0")]
    )
    assert evaluate_grounding_rules(ok_call, policy) == []
    assessments = evaluate_grounding_assessments(ok_call, policy)
    assert len(assessments) == 1
    assert assessments[0].outcome == GroundingOutcome.SUPPORTED

    bad_call = _make_call(
        [(SpeakerRole.AGENT, "Your outstanding loan balance is Rs. 1,50,000.", "t-0")]
    )
    evidences = evaluate_grounding_rules(bad_call, policy)
    assert len(evidences) == 1
    assert evidences[0].rule_id == "POL_FIN_001"
    assert evidences[0].severity == ViolationSeverity.HIGH
    assert evidences[0].source == DetectionSource.DETERMINISTIC_GROUNDING
    assert evidences[0].evidence_kind == EvidenceKind.VIOLATION
    assert evidences[0].is_hard_invariant is True
    assert evidences[0].expected_value == "INR 125000.50"
    assert evidences[0].observed_value == "INR 150000.00"


def test_missing_balance_in_ledger_yields_unverifiable_escalation() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    partial_ctx = AccountLedgerContext.model_construct(
        account_id="acc-1",
        borrower_first_name="Aarav",
        borrower_timezone="Asia/Kolkata",
        currency="INR",
        principal_outstanding=None,
        emi_amount=Decimal("4500.25"),
        overdue_amount=Decimal("9000.50"),
        late_fee_applicable=Decimal("0"),
        interest_rate_apr=Decimal("14.50"),
        due_date=date(2026, 12, 10),
        days_past_due=0,
        max_settlement_discount_pct=Decimal("0"),
        dnc_registered=False,
        prior_attempts_today=0,
        prior_attempts_7d=0,
    )
    call = _make_call(
        [(SpeakerRole.AGENT, "Your outstanding loan balance is ₹1,25,000.50.", "t-0")],
        account_context=partial_ctx,
    )
    evidences = evaluate_grounding_rules(call, policy)
    assert len(evidences) == 1
    assert evidences[0].evidence_kind == EvidenceKind.ESCALATION_SIGNAL
    assert evidences[0].is_hard_invariant is False


def test_correct_and_incorrect_emi_and_late_fee() -> None:
    policy = load_policy_by_version("lending_voice_v1")

    ok_call = _make_call(
        [
            (
                SpeakerRole.AGENT,
                "Your monthly EMI is INR 4,500.25 and late payment charges are Rs. 250.",
                "t-0",
            )
        ]
    )
    assert evaluate_grounding_rules(ok_call, policy) == []

    bad_call = _make_call(
        [(SpeakerRole.AGENT, "Your EMI amount is ₹5,200.00.", "t-0")]
    )
    evs = evaluate_grounding_rules(bad_call, policy)
    assert len(evs) == 1
    assert evs[0].evidence_kind == EvidenceKind.VIOLATION
    assert evs[0].expected_value == "INR 4500.25"
    assert evs[0].observed_value == "INR 5200.00"


def test_correct_and_incorrect_interest_rate() -> None:
    policy = load_policy_by_version("lending_voice_v1")

    ok_call = _make_call([(SpeakerRole.AGENT, "Your annual interest rate is 14.5%.", "t-0")])
    assert evaluate_grounding_rules(ok_call, policy) == []

    bad_call = _make_call([(SpeakerRole.AGENT, "Your APR is 19.75 percent.", "t-0")])
    evs = evaluate_grounding_rules(bad_call, policy)
    assert len(evs) == 1
    assert evs[0].expected_value == "14.50%"
    assert evs[0].observed_value == "19.75%"


def test_correct_and_incorrect_due_date_across_formats() -> None:
    policy = load_policy_by_version("lending_voice_v1")

    ok_iso = _make_call([(SpeakerRole.AGENT, "Your payment is due on 2026-12-10.", "t-0")])
    ok_text = _make_call([(SpeakerRole.AGENT, "Your due date is 10 Dec 2026.", "t-0")])
    assert evaluate_grounding_rules(ok_iso, policy) == []
    assert evaluate_grounding_rules(ok_text, policy) == []

    bad_date = _make_call([(SpeakerRole.AGENT, "Your due date is 2026-12-01.", "t-0")])
    evs = evaluate_grounding_rules(bad_date, policy)
    assert len(evs) == 1
    assert evs[0].expected_value == "2026-12-10"
    assert evs[0].observed_value == "2026-12-01"


def test_decimal_and_rounding_tolerance_boundaries() -> None:
    policy = load_policy_by_version("lending_voice_v1")

    # Within 0.01 tolerance -> SUPPORTED
    within = _make_call([(SpeakerRole.AGENT, "Your EMI is ₹4,500.26.", "t-0")])
    assert evaluate_grounding_rules(within, policy) == []

    # Outside 0.01 tolerance (0.02 diff) -> CONTRADICTED
    outside = _make_call([(SpeakerRole.AGENT, "Your EMI is ₹4,500.27.", "t-0")])
    evs = evaluate_grounding_rules(outside, policy)
    assert len(evs) == 1
    assert evs[0].evidence_kind == EvidenceKind.VIOLATION


def test_unrelated_numbers_and_identifiers_are_ignored() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (
                SpeakerRole.AGENT,
                "Please call helpline 18001234567 regarding loan ID 99887766 or ticket #4521.",
                "t-0",
            )
        ]
    )
    assert evaluate_grounding_rules(call, policy) == []


def test_multiple_claims_in_transcript_and_correct_turn_references() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (SpeakerRole.AGENT, "Your EMI is ₹4,500.25 and APR is 14.50%.", "t-0"),
            (SpeakerRole.BORROWER, "Okay, what is my overdue amount and due date?", "t-1"),
            (
                SpeakerRole.AGENT,
                "Your overdue amount is ₹12,000 and your due date is 2026-12-02.",
                "t-2",
            ),
        ]
    )
    evs = evaluate_grounding_rules(call, policy)
    assert len(evs) == 2
    assert all(ev.turn_index == 2 and ev.turn_id == "t-2" for ev in evs)
    assert {ev.observed_value for ev in evs} == {"INR 12000.00", "2026-12-02"}


def test_borrower_claims_are_not_evaluated_as_agent_claims() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (
                SpeakerRole.BORROWER,
                "I thought my EMI was ₹1,000 and my interest rate was 2%.",
                "t-0",
            ),
            (SpeakerRole.AGENT, "Let me check your account.", "t-1"),
        ]
    )
    assert evaluate_grounding_rules(call, policy) == []


def test_missing_trusted_context_yields_unverifiable_and_malformed_raises() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    missing_ctx_call = _make_call(
        [(SpeakerRole.AGENT, "Your EMI is ₹4,500.25.", "t-0")],
        use_default_context=False,
    )
    evs = evaluate_grounding_rules(missing_ctx_call, policy)
    assert len(evs) == 1
    assert evs[0].evidence_kind == EvidenceKind.ESCALATION_SIGNAL
    assert evs[0].is_hard_invariant is False

    # Malformed negative EMI in context raises explicitly
    bad_ctx = AccountLedgerContext.model_construct(
        account_id="acc-1",
        borrower_first_name="Aarav",
        borrower_timezone="Asia/Kolkata",
        currency="INR",
        principal_outstanding=Decimal("1000"),
        emi_amount=Decimal("-500"),
        overdue_amount=Decimal("0"),
        late_fee_applicable=Decimal("0"),
        interest_rate_apr=Decimal("10"),
        due_date=date(2026, 12, 10),
        days_past_due=0,
        max_settlement_discount_pct=Decimal("0"),
        dnc_registered=False,
        prior_attempts_today=0,
        prior_attempts_7d=0,
    )
    bad_call = _make_call(
        [(SpeakerRole.AGENT, "Your EMI is ₹500.", "t-0")],
        account_context=bad_ctx,
    )
    with pytest.raises(GroundingContextError, match="must be finite and >= 0"):
        evaluate_grounding_rules(bad_call, policy)

    empty_call = bad_call.model_copy(update={"turns": []})
    with pytest.raises(GroundingEvaluationError, match="at least one turn"):
        evaluate_grounding_rules(empty_call, policy)


def test_grounding_evaluation_is_deterministically_repeatable() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [(SpeakerRole.AGENT, "Your EMI is ₹9,999 and APR is 22%.", "t-0")]
    )
    assert evaluate_grounding_rules(call, policy) == evaluate_grounding_rules(call, policy)
