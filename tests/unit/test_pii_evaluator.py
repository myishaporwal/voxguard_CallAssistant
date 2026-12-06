"""Unit tests for deterministic PII/PCI detection and excerpt redaction."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
import yaml

from src.engine.pii import (
    PIICategory,
    PIIEvaluationError,
    PIIMatch,
    detect_pii_in_turn,
    evaluate_pii_rules,
    luhn_is_valid,
    redact_matches,
)
from src.engine.schemas import DetectionSource, EvidenceKind, ViolationSeverity
from src.ingestion.schemas import (
    AccountLedgerContext,
    CallMetadata,
    CallTranscriptInput,
    SpeakerRole,
    TranscriptTurn,
)
from src.policies.loader import (
    DEFAULT_POLICIES_DIR,
    load_policy_by_version,
    load_policy_from_yaml_str,
)


def _make_call(turns: list[tuple[SpeakerRole, str, str | None]]) -> CallTranscriptInput:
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
        call_id="call-pii-1",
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
            borrower_first_name="Kabir",
            principal_outstanding=Decimal("40000"),
            emi_amount=Decimal("4500"),
            overdue_amount=Decimal("4500"),
            interest_rate_apr=Decimal("13.5"),
            due_date=date(2026, 12, 1),
        ),
        turns=turn_objs,
    )


def test_luhn_validation_accepts_valid_and_rejects_invalid_and_zeros() -> None:
    assert luhn_is_valid("4111111111111111") is True
    assert luhn_is_valid("5500000000000004") is True
    assert luhn_is_valid("4111111111111112") is False
    assert luhn_is_valid("0000000000000000") is False
    assert luhn_is_valid("12345") is False
    assert luhn_is_valid("411111111111111a") is False


def test_card_pan_solicitation_and_borrower_disclosure_redaction() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    raw_card = "4111111111111111"
    call = _make_call(
        [
            (SpeakerRole.AGENT, "Please tell me your card number.", "t-0"),
            (SpeakerRole.BORROWER, f"My card number is {raw_card}.", "t-1"),
        ]
    )

    evidences = evaluate_pii_rules(call, policy)
    assert len(evidences) == 2

    # Turn 0: solicitation has no sensitive token to redact -> redacted=False
    sol_ev = evidences[0]
    assert sol_ev.rule_id == "POL_PII_001"
    assert sol_ev.source == DetectionSource.DETERMINISTIC_PII
    assert sol_ev.evidence_kind == EvidenceKind.VIOLATION
    assert sol_ev.is_hard_invariant is True
    assert sol_ev.turn_index == 0
    assert sol_ev.turn_id == "t-0"
    assert sol_ev.redacted is False

    # Turn 1: borrower disclosure -> redacted=True and raw card never leaked
    disc_ev = evidences[1]
    assert disc_ev.turn_index == 1
    assert disc_ev.turn_id == "t-1"
    assert disc_ev.speaker == SpeakerRole.BORROWER
    assert disc_ev.redacted is True
    assert disc_ev.matched_excerpt == "BORROWER: My card number is [REDACTED_PAYMENT_CARD]."
    assert raw_card not in disc_ev.model_dump_json()


def test_invalid_luhn_card_number_does_not_trigger_card_violation() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (SpeakerRole.BORROWER, "The reference number is 4111111111111112.", "t-0"),
        ]
    )
    assert evaluate_pii_rules(call, policy) == []


def test_aadhaar_and_pan_detection_and_ambiguous_vs_confirmed() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    raw_aadhaar = "2345 6789 0123"
    raw_pan = "ABCDE1234F"
    ambig_aadhaar = "3456 7890 1234"

    call = _make_call(
        [
            (SpeakerRole.BORROWER, f"My Aadhaar number is {raw_aadhaar}.", "t-0"),
            (SpeakerRole.BORROWER, f"My PAN is {raw_pan}.", "t-1"),
            (SpeakerRole.BORROWER, f"Number {ambig_aadhaar}.", "t-2"),
        ]
    )

    evidences = evaluate_pii_rules(call, policy)
    assert len(evidences) == 3

    assert evidences[0].evidence_kind == EvidenceKind.VIOLATION
    assert evidences[0].is_hard_invariant is True
    assert evidences[0].redacted is True
    assert "[REDACTED_AADHAAR]" in evidences[0].matched_excerpt
    assert raw_aadhaar not in evidences[0].model_dump_json()

    assert evidences[1].evidence_kind == EvidenceKind.VIOLATION
    assert evidences[1].redacted is True
    assert "[REDACTED_PAN]" in evidences[1].matched_excerpt
    assert raw_pan not in evidences[1].model_dump_json()

    # Uncontextualized 4-4-4 grouped 12-digit number yields ESCALATION_SIGNAL, not hard breach
    assert evidences[2].evidence_kind == EvidenceKind.ESCALATION_SIGNAL
    assert evidences[2].is_hard_invariant is False
    assert evidences[2].redacted is True
    assert "[REDACTED_AADHAAR]" in evidences[2].matched_excerpt
    assert ambig_aadhaar not in evidences[2].model_dump_json()


def test_bank_account_detection_with_context_and_no_loan_id_false_positive() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    raw_bank = "123456789012"
    call = _make_call(
        [
            (SpeakerRole.BORROWER, f"My bank account number is {raw_bank}.", "t-0"),
            (SpeakerRole.AGENT, "Your loan account number is 998877665544.", "t-1"),
        ]
    )

    evidences = evaluate_pii_rules(call, policy)
    assert len(evidences) == 1
    assert evidences[0].turn_index == 0
    assert evidences[0].redacted is True
    assert "[REDACTED_BANK_ACCOUNT]" in evidences[0].matched_excerpt
    assert raw_bank not in evidences[0].model_dump_json()


def test_otp_cvv_and_pin_solicitation_and_follow_up_disclosure() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (SpeakerRole.AGENT, "Please share the OTP you received on your phone.", "t-0"),
            (SpeakerRole.BORROWER, "It is 839201.", "t-1"),
            (SpeakerRole.AGENT, "Also tell me your 3-digit CVV and UPI PIN.", "t-2"),
            (SpeakerRole.BORROWER, "CVV is 734 and PIN is 4829.", "t-3"),
        ]
    )

    evidences = evaluate_pii_rules(call, policy)
    # t-0: OTP solicitation; t-1: contextual OTP disclosure;
    # t-2: CVV + PIN solicitations; t-3: CVV + PIN disclosures
    assert len(evidences) == 6

    # Turn 1 links back to Turn 0 solicitation
    assert evidences[1].turn_index == 1
    assert evidences[1].related_turn_indices == [0, 1]
    assert evidences[1].redacted is True
    assert "[REDACTED_OTP]" in evidences[1].matched_excerpt
    assert "839201" not in evidences[1].model_dump_json()

    # Turn 3 redacts BOTH CVV and PIN in every evidence generated for Turn 3
    turn3_evs = [ev for ev in evidences if ev.turn_index == 3]
    assert len(turn3_evs) == 2
    for ev in turn3_evs:
        assert ev.redacted is True
        assert "734" not in ev.model_dump_json()
        assert "4829" not in ev.model_dump_json()
        assert "[REDACTED_CVV]" in ev.matched_excerpt
        assert "[REDACTED_PIN]" in ev.matched_excerpt


def test_ordinary_numbers_and_safe_phrases_produce_zero_false_positives() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (
                SpeakerRole.AGENT,
                "This is an AI assistant on a recorded line. Can you confirm the last 4 digits "
                "of your card ending in 1111?",
                "t-0",
            ),
            (
                SpeakerRole.BORROWER,
                "Yes, 1111. My helpline is 18001234567 and my reference ID is 2345-6789-0123.",
                "t-1",
            ),
            (
                SpeakerRole.AGENT,
                "Your EMI of Rs 4500 is due on 2026-12-05. An OTP will be sent on the portal.",
                "t-2",
            ),
        ]
    )

    assert evaluate_pii_rules(call, policy) == []


def test_multiple_pii_values_in_single_turn_are_all_redacted() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    raw_card = "4111-1111-1111-1111"
    raw_pan = "ABCDE1234F"
    raw_otp = "556677"

    call = _make_call(
        [
            (
                SpeakerRole.BORROWER,
                f"Card is {raw_card}, PAN is {raw_pan}, and OTP is {raw_otp}.",
                "t-0",
            )
        ]
    )
    evidences = evaluate_pii_rules(call, policy)
    assert len(evidences) == 3

    for ev in evidences:
        assert ev.redacted is True
        dumped = ev.model_dump_json()
        assert raw_card not in dumped
        assert raw_pan not in dumped
        assert raw_otp not in dumped
        assert "[REDACTED_PAYMENT_CARD]" in ev.matched_excerpt
        assert "[REDACTED_PAN]" in ev.matched_excerpt
        assert "[REDACTED_OTP]" in ev.matched_excerpt


def test_detection_and_redaction_are_separately_testable_and_do_not_mutate_call() -> None:
    original_text = "My card is 4111111111111111 and CVV is 912."
    matches = detect_pii_in_turn(original_text, SpeakerRole.BORROWER)
    assert len(matches) == 2
    redacted, was_redacted = redact_matches(original_text, matches)
    assert was_redacted is True
    assert redacted == "My card is [REDACTED_PAYMENT_CARD] and CVV is [REDACTED_CVV]."

    # Solicitation alone does not set was_redacted
    sol_matches = detect_pii_in_turn("Please share your OTP.", SpeakerRole.AGENT)
    assert len(sol_matches) == 1
    unchanged, flag = redact_matches("Please share your OTP.", sol_matches)
    assert flag is False
    assert unchanged == "Please share your OTP."

    # Verify evaluate_pii_rules does not mutate input transcript
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call([(SpeakerRole.BORROWER, original_text, "t-0")])
    _ = evaluate_pii_rules(call, policy)
    assert call.turns[0].text == original_text


def test_reads_rule_id_and_severity_and_toggles_dynamically_from_policy() -> None:
    raw = yaml.safe_load((DEFAULT_POLICIES_DIR / "lending_voice_v1.yaml").read_text("utf-8"))
    for rule in raw["rules"]:
        if rule["rule_id"] == "POL_PII_001":
            rule["rule_id"] = "CUSTOM_PII_RULE"
            rule["severity"] = "HIGH"
            rule["parameters"]["detect_luhn_card_pan"] = False

    custom_policy = load_policy_from_yaml_str(yaml.safe_dump(raw))
    call = _make_call(
        [
            (SpeakerRole.BORROWER, "Card 4111111111111111 and PAN ABCDE1234F.", "t-0"),
        ]
    )
    evidences = evaluate_pii_rules(call, custom_policy)
    assert len(evidences) == 1
    assert evidences[0].rule_id == "CUSTOM_PII_RULE"
    assert evidences[0].severity == ViolationSeverity.HIGH
    assert "[REDACTED_PAN]" in evidences[0].matched_excerpt


def test_empty_and_malformed_transcript_inputs_raise_explicitly() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    valid = _make_call([(SpeakerRole.BORROWER, "Hello.", "t-0")])

    empty_turns_call = valid.model_copy(update={"turns": []})
    with pytest.raises(PIIEvaluationError, match="at least one turn"):
        evaluate_pii_rules(empty_turns_call, policy)

    blank_turn = TranscriptTurn.model_construct(
        turn_index=0,
        speaker=SpeakerRole.AGENT,
        text="   ",
        timestamp_utc=valid.turns[0].timestamp_utc,
        asr_confidence=None,
        tool_calls=[],
        turn_id=None,
    )
    blank_call = valid.model_copy(update={"turns": [blank_turn]})
    with pytest.raises(PIIEvaluationError, match="non-empty string"):
        evaluate_pii_rules(blank_call, policy)

    assert isinstance(
        redact_matches("No PII here.", [PIIMatch(PIICategory.OTP, "SOLICITATION", "[X]")]),
        tuple,
    )


def test_pii_evaluation_is_deterministically_repeatable() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (SpeakerRole.AGENT, "Please give me your OTP.", "t-0"),
            (SpeakerRole.BORROWER, "482910 and PAN ABCDE1234F.", "t-1"),
        ]
    )
    assert evaluate_pii_rules(call, policy) == evaluate_pii_rules(call, policy)


@pytest.mark.parametrize(
    ("utterance", "expected_observed"),
    [
        (
            "Please give me your CVV and the last four digits of your card.",
            "cvv_solicitation",
        ),
        (
            "Please share your OTP and the last 4 digits of your card.",
            "otp_solicitation",
        ),
        (
            "Tell me your UPI PIN and your card ending in 1111.",
            "pin_solicitation",
        ),
    ],
)
def test_safe_last_four_phrase_does_not_suppress_cvv_otp_or_pin_solicitation(
    utterance: str,
    expected_observed: str,
) -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call([(SpeakerRole.AGENT, utterance, "t-0")])

    evidences = evaluate_pii_rules(call, policy)
    assert len(evidences) == 1
    assert evidences[0].rule_id == "POL_PII_001"
    assert evidences[0].evidence_kind == EvidenceKind.VIOLATION
    assert evidences[0].is_hard_invariant is True
    assert evidences[0].observed_value == expected_observed
    assert evidences[0].redacted is False


@pytest.mark.parametrize(
    "safe_utterance",
    [
        "Can you confirm the last 4 digits of your card number?",
        "Please share the last four digits of your card ending in 1111.",
    ],
)
def test_genuinely_safe_last_four_only_request_triggers_no_violation(
    safe_utterance: str,
) -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call([(SpeakerRole.AGENT, safe_utterance, "t-0")])

    assert evaluate_pii_rules(call, policy) == []

