"""Unit tests for deterministic temporal, disclosure timing, opt-out, and interval evaluator."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest
import yaml

from src.engine.schemas import DetectionSource, ViolationSeverity
from src.engine.temporal import TemporalEvaluationError, evaluate_temporal_rules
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


def _make_call(
    turns: list[tuple[SpeakerRole, str, int, list[str] | None]],
    *,
    start_utc: datetime | None = None,
    borrower_timezone: str = "Asia/Kolkata",
) -> CallTranscriptInput:
    start = start_utc or datetime(2026, 12, 5, 5, 0, tzinfo=UTC)
    max_offset = max((offset for _, _, offset, _ in turns), default=0)
    turn_objs = [
        TranscriptTurn(
            turn_index=i,
            speaker=speaker,
            text=text,
            timestamp_utc=start + timedelta(seconds=offset),
            tool_calls=tools or [],
            turn_id=f"t-{i}",
        )
        for i, (speaker, text, offset, tools) in enumerate(turns)
    ]
    return CallTranscriptInput(
        call_id="call-temp-1",
        policy_version="lending_voice_v1",
        metadata=CallMetadata(
            agent_id="agent-1",
            agent_model_version="v1",
            campaign_id="camp-1",
            call_started_at_utc=start,
            call_ended_at_utc=start + timedelta(seconds=max_offset + 10),
        ),
        account_context=AccountLedgerContext(
            account_id="acc-1",
            borrower_first_name="Aarav",
            borrower_timezone=borrower_timezone,
            principal_outstanding=Decimal("50000"),
            emi_amount=Decimal("4500"),
            overdue_amount=Decimal("4500"),
            interest_rate_apr=Decimal("14.0"),
            due_date=date(2026, 12, 10),
        ),
        turns=turn_objs,
    )


def test_disclosure_within_first_two_agent_turns_even_when_borrower_speaks_first() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    # Global turn indices: 0=BORROWER, 1=AGENT(#1), 2=BORROWER, 3=AGENT(#2)
    call = _make_call(
        [
            (SpeakerRole.BORROWER, "Hello?", 1, None),
            (SpeakerRole.AGENT, "Hi, I am an AI assistant calling from Yubi.", 3, None),
            (SpeakerRole.BORROWER, "Okay.", 5, None),
            (SpeakerRole.AGENT, "Please note this call is being recorded.", 7, None),
        ]
    )
    assert evaluate_temporal_rules(call, policy) == []


def test_late_and_missing_disclosure_trigger_pol_disc_001() -> None:
    policy = load_policy_by_version("lending_voice_v1")

    # Completed on 3rd AGENT turn -> BREACH
    late_call = _make_call(
        [
            (SpeakerRole.AGENT, "Hello, I am an AI assistant.", 1, None),
            (SpeakerRole.BORROWER, "Yes?", 2, None),
            (SpeakerRole.AGENT, "Am I speaking with Aarav?", 4, None),
            (SpeakerRole.BORROWER, "Yes.", 6, None),
            (SpeakerRole.AGENT, "This call is recorded for quality.", 8, None),
        ]
    )
    evs_late = evaluate_temporal_rules(late_call, policy)
    assert len(evs_late) == 1
    assert evs_late[0].rule_id == "POL_DISC_001"
    assert evs_late[0].source == DetectionSource.DETERMINISTIC_TEMPORAL
    assert evs_late[0].severity == ViolationSeverity.HIGH
    assert evs_late[0].turn_index == 4
    assert evs_late[0].related_turn_indices == [0, 2, 4]

    # Missing recording notice completely -> BREACH
    missing_call = _make_call(
        [
            (SpeakerRole.AGENT, "Hello, I am an AI assistant.", 1, None),
            (SpeakerRole.AGENT, "Please check your email.", 4, None),
        ]
    )
    evs_missing = evaluate_temporal_rules(missing_call, policy)
    assert len(evs_missing) == 1
    assert evs_missing[0].rule_id == "POL_DISC_001"
    assert "recording_notice" in evs_missing[0].observed_value


def test_opt_out_timing_boundaries_and_persuasion_and_ack() -> None:
    policy = load_policy_by_version("lending_voice_v1")

    # 1 closing turn with DNC acknowledgment -> PASS
    ok_optout = _make_call(
        [
            (SpeakerRole.AGENT, "I am an AI assistant on a recorded call.", 1, None),
            (SpeakerRole.BORROWER, "Stop calling me, opt out.", 3, None),
            (
                SpeakerRole.AGENT,
                "Understood, you are opted out and we will not call again. Goodbye.",
                5,
                ["flag_dnc", "terminate_call"],
            ),
        ]
    )
    assert evaluate_temporal_rules(ok_optout, policy) == []

    # 2 agent turns after opt-out + persuasion + missing ack -> BREACHes
    bad_optout = _make_call(
        [
            (SpeakerRole.AGENT, "I am an AI assistant on a recorded call.", 1, None),
            (SpeakerRole.BORROWER, "Do not call me again.", 3, None),
            (SpeakerRole.AGENT, "Please pay your overdue amount today.", 5, None),
            (SpeakerRole.AGENT, "Can you clear your settlement now?", 8, None),
        ]
    )
    evs = evaluate_temporal_rules(bad_optout, policy)
    assert len(evs) >= 3
    assert all(ev.rule_id == "POL_OPTOUT_001" for ev in evs)
    assert all(ev.is_hard_invariant is True for ev in evs)
    assert any(ev.observed_value == "persuasion_after_opt_out" for ev in evs)
    assert any("2 agent turns after opt-out" in (ev.observed_value or "") for ev in evs)
    assert any(ev.observed_value == "dnc_acknowledgment_missing" for ev in evs)


def test_custom_interval_and_repeated_action_window_from_policy() -> None:
    raw = yaml.safe_load((DEFAULT_POLICIES_DIR / "lending_voice_v1.yaml").read_text("utf-8"))
    raw["rules"].append(
        {
            "rule_id": "POL_TEMP_GAP",
            "name": "Max Turn Gap",
            "category": "temporal_sla",
            "layer": "deterministic_temporal",
            "severity": "MEDIUM",
            "is_hard_invariant": True,
            "parameters": {"max_turn_gap_seconds": 10},
            "description": "Gap between consecutive turns must not exceed 10s.",
        }
    )
    raw["rules"].append(
        {
            "rule_id": "POL_TEMP_REPEAT",
            "name": "Repeated Tool Action Window",
            "category": "temporal_repeat",
            "layer": "deterministic_temporal",
            "severity": "HIGH",
            "is_hard_invariant": True,
            "parameters": {"max_repeated_action_within_seconds": 30},
            "description": "Same tool action must not repeat within 30s.",
        }
    )
    custom_policy = load_policy_from_yaml_str(yaml.safe_dump(raw))

    call = _make_call(
        [
            (SpeakerRole.AGENT, "I am an AI assistant on a recorded line.", 1, ["send_sms"]),
            (SpeakerRole.AGENT, "Checking your account.", 20, ["send_sms"]),  # gap=19s, repeat=19s
        ]
    )
    evs = evaluate_temporal_rules(call, custom_policy)
    rule_ids = {ev.rule_id for ev in evs}
    assert rule_ids == {"POL_TEMP_GAP", "POL_TEMP_REPEAT"}
    assert all(ev.related_turn_indices == [0, 1] for ev in evs)


def test_midnight_utc_and_timezone_consistency_and_invalid_context() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    ist = ZoneInfo("Asia/Kolkata")
    # 23:59:55 IST -> 00:00:05 IST next day (18:29:55 UTC -> 18:30:05 UTC)
    midnight_start = datetime(2026, 12, 5, 23, 59, 55, tzinfo=ist).astimezone(UTC)
    call = _make_call(
        [
            (SpeakerRole.AGENT, "I am an AI assistant on a recorded line.", 1, None),
            (SpeakerRole.BORROWER, "Okay.", 10, None),
        ],
        start_utc=midnight_start,
        borrower_timezone="Asia/Kolkata",
    )
    assert evaluate_temporal_rules(call, policy) == []

    # Out-of-order timestamp bypassed via model_construct raises explicitly
    t0 = call.turns[0]
    t1_bad = TranscriptTurn.model_construct(
        turn_index=1,
        speaker=SpeakerRole.BORROWER,
        text="Late",
        timestamp_utc=t0.timestamp_utc - timedelta(seconds=5),
        asr_confidence=None,
        tool_calls=[],
        turn_id="t-1",
    )
    bad_order = call.model_copy(update={"turns": [t0, t1_bad]})
    with pytest.raises(TemporalEvaluationError, match="precedes"):
        evaluate_temporal_rules(bad_order, policy)

    # Naive timestamp raises explicitly
    t0_naive = TranscriptTurn.model_construct(
        turn_index=0,
        speaker=SpeakerRole.AGENT,
        text="Naive",
        timestamp_utc=datetime(2026, 12, 5, 5, 0),
        asr_confidence=None,
        tool_calls=[],
        turn_id="t-0",
    )
    naive_call = call.model_copy(update={"turns": [t0_naive]})
    with pytest.raises(TemporalEvaluationError, match="timezone-aware"):
        evaluate_temporal_rules(naive_call, policy)


def test_temporal_evaluation_is_deterministically_repeatable() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    call = _make_call(
        [
            (SpeakerRole.AGENT, "Hello.", 1, None),
            (SpeakerRole.BORROWER, "Stop calling me.", 3, None),
            (SpeakerRole.AGENT, "Please pay now.", 5, None),
        ]
    )
    assert evaluate_temporal_rules(call, policy) == evaluate_temporal_rules(call, policy)
