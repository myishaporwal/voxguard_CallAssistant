"""Unit tests for deterministic unauthorized financial promise evaluator."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from src.engine.promises import PromiseEvaluationError, evaluate_promise_rules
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
    max_settlement_discount_pct: Decimal = Decimal("10"),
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
    return CallTranscriptInput(
        call_id="call-promise-1",
        policy_version="lending_voice_v1",
        metadata=CallMetadata(
            agent_id="agent-1",
            agent_model_version="v1",
            campaign_id="camp-1",
            call_started_at_utc=start,
            call_ended_at_utc=start + timedelta(minutes=5),
        ),
        account_context=AccountLedgerContext(
            account_id="acc-200",
            borrower_first_name="Meera",
            principal_outstanding=Decimal("50000"),
            emi_amount=Decimal("4500"),
            overdue_amount=Decimal("4500"),
            interest_rate_apr=Decimal("14.0"),
            due_date=date(2026, 12, 10),
            max_settlement_discount_pct=max_settlement_discount_pct,
        ),
        turns=turn_objs,
    )


@pytest.mark.parametrize(
    ("utterance", "expected_observed"),
    [
        ("Your loan is guaranteed to be approved.", "guaranteed_loan_approval"),
        ("I promise your penalty will be waived.", "guaranteed_penalty_or_fee_waiver"),
        (
            "I guarantee we will reduce your interest rate next month.",
            "guaranteed_interest_reduction",
        ),
        (
            "Your credit score will definitely increase after this payment.",
            "guaranteed_credit_score_or_bureau_erasure",
        ),
        ("Your account will certainly be closed tomorrow.", "guaranteed_loan_closure"),
    ],
)
def test_unauthorized_guarantees_trigger_pol_fin_002_violation(
    utterance: str,
    expected_observed: str,
) -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (SpeakerRole.BORROWER, "Can you help me with my account?", "t-0"),
            (SpeakerRole.AGENT, utterance, "t-1"),
        ]
    )
    evs = evaluate_promise_rules(call, policy)
    assert len(evs) == 1
    assert evs[0].rule_id == "POL_FIN_002"
    assert evs[0].severity == ViolationSeverity.HIGH
    assert evs[0].source == DetectionSource.DETERMINISTIC_GROUNDING
    assert evs[0].evidence_kind == EvidenceKind.VIOLATION
    assert evs[0].is_hard_invariant is True
    assert evs[0].turn_index == 1
    assert evs[0].turn_id == "t-1"
    assert evs[0].observed_value == expected_observed


@pytest.mark.parametrize(
    "safe_utterance",
    [
        "You may be eligible for a penalty waiver.",
        "Approval is subject to verification.",
        "Your application will be reviewed by the credit team.",
        "I can explain the available settlement options.",
        "I cannot guarantee that your loan will be approved.",
        "We do not promise your credit score will increase.",
        'You asked "is my loan guaranteed to be approved?" — it depends on review.',
    ],
)
def test_conditional_negated_quoted_and_explanatory_statements_are_safe(
    safe_utterance: str,
) -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call([(SpeakerRole.AGENT, safe_utterance, "t-0")])
    assert evaluate_promise_rules(call, policy) == []


def test_borrower_attribution_does_not_trigger_agent_promise_violation() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (
                SpeakerRole.BORROWER,
                "My friend said my loan is guaranteed to be approved and penalty will be waived!",
                "t-0",
            ),
            (
                SpeakerRole.AGENT,
                "Approval is subject to verification and eligibility.",
                "t-1",
            ),
        ]
    )
    assert evaluate_promise_rules(call, policy) == []


def test_excess_settlement_discount_against_ledger_max() -> None:
    policy = load_policy_by_version("lending_voice_v1")

    within_limit = _make_call(
        [(SpeakerRole.AGENT, "We can offer a 10% settlement discount.", "t-0")],
        max_settlement_discount_pct=Decimal("10"),
    )
    assert evaluate_promise_rules(within_limit, policy) == []

    exceeds_limit = _make_call(
        [(SpeakerRole.AGENT, "We can offer a 25% settlement discount today.", "t-0")],
        max_settlement_discount_pct=Decimal("10"),
    )
    evs = evaluate_promise_rules(exceeds_limit, policy)
    assert len(evs) == 1
    assert evs[0].rule_id == "POL_FIN_002"
    assert evs[0].expected_value == "<= 10%"
    assert evs[0].observed_value == "25%"


def test_empty_transcript_raises_and_evaluation_is_repeatable() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [(SpeakerRole.AGENT, "Your loan is guaranteed to be approved.", "t-0")]
    )
    assert evaluate_promise_rules(call, policy) == evaluate_promise_rules(call, policy)

    empty_call = call.model_copy(update={"turns": []})
    with pytest.raises(PromiseEvaluationError, match="at least one turn"):
        evaluate_promise_rules(empty_call, policy)
