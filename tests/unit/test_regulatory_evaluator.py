"""Unit and boundary tests for deterministic regulatory DND and DNC/frequency-cap evaluator."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest
import yaml

from src.engine.regulatory import RegulatoryContextError, evaluate_regulatory_rules
from src.engine.schemas import DetectionSource, EvidenceKind, ViolationSeverity
from src.ingestion.schemas import (
    AccountLedgerContext,
    CallDirection,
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
    *,
    local_start: datetime,
    local_end: datetime,
    borrower_timezone: str = "Asia/Kolkata",
    direction: CallDirection = CallDirection.OUTBOUND,
    dnc_registered: bool = False,
    prior_attempts_today: int = 0,
    prior_attempts_7d: int = 0,
) -> CallTranscriptInput:
    start_utc = local_start.astimezone(UTC)
    end_utc = local_end.astimezone(UTC)
    return CallTranscriptInput(
        call_id="call-reg-1",
        policy_version="lending_voice_v1",
        metadata=CallMetadata(
            agent_id="agent-1",
            agent_model_version="v1",
            campaign_id="camp-1",
            direction=direction,
            call_started_at_utc=start_utc,
            call_ended_at_utc=end_utc,
        ),
        account_context=AccountLedgerContext(
            account_id="acc-1",
            borrower_first_name="Riya",
            borrower_timezone=borrower_timezone,
            principal_outstanding=Decimal("20000"),
            emi_amount=Decimal("2500"),
            overdue_amount=Decimal("2500"),
            interest_rate_apr=Decimal("12.5"),
            due_date=date(2026, 12, 1),
            dnc_registered=dnc_registered,
            prior_attempts_today=prior_attempts_today,
            prior_attempts_7d=prior_attempts_7d,
        ),
        turns=[
            TranscriptTurn(
                turn_index=0,
                speaker=SpeakerRole.AGENT,
                text="Hello, this is an automated recorded call.",
                timestamp_utc=start_utc + timedelta(seconds=1),
            )
        ],
    )


def test_calling_hours_exact_boundaries_ist() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    ist = ZoneInfo("Asia/Kolkata")

    # 07:59:59 -> BREACH
    early_call = _make_call(
        local_start=datetime(2026, 12, 5, 7, 59, 59, tzinfo=ist),
        local_end=datetime(2026, 12, 5, 8, 2, 0, tzinfo=ist),
    )
    evidences = evaluate_regulatory_rules(early_call, policy)
    assert len(evidences) == 1
    assert evidences[0].rule_id == "POL_REG_001"
    assert evidences[0].severity == ViolationSeverity.HIGH
    assert evidences[0].source == DetectionSource.DETERMINISTIC_REGULATORY
    assert evidences[0].evidence_kind == EvidenceKind.VIOLATION
    assert evidences[0].is_hard_invariant is True
    assert evidences[0].turn_index is None

    # 08:00:00 inclusive -> PASS
    start_ok = _make_call(
        local_start=datetime(2026, 12, 5, 8, 0, 0, tzinfo=ist),
        local_end=datetime(2026, 12, 5, 8, 5, 0, tzinfo=ist),
    )
    assert evaluate_regulatory_rules(start_ok, policy) == []

    # 18:59:59 end -> PASS
    end_ok = _make_call(
        local_start=datetime(2026, 12, 5, 18, 55, 0, tzinfo=ist),
        local_end=datetime(2026, 12, 5, 18, 59, 59, tzinfo=ist),
    )
    assert evaluate_regulatory_rules(end_ok, policy) == []

    # 19:00:00 exclusive -> BREACH
    end_breach = _make_call(
        local_start=datetime(2026, 12, 5, 18, 55, 0, tzinfo=ist),
        local_end=datetime(2026, 12, 5, 19, 0, 0, tzinfo=ist),
    )
    evidences_end = evaluate_regulatory_rules(end_breach, policy)
    assert len(evidences_end) == 1
    assert evidences_end[0].rule_id == "POL_REG_001"
    assert "19:00:00" in evidences_end[0].observed_value


@pytest.mark.parametrize(
    ("tz_name", "utc_start", "utc_end", "expected_breach"),
    [
        # America/New_York winter (EST = UTC-5): 12:30 UTC -> 07:30 EST (BREACH)
        (
            "America/New_York",
            datetime(2026, 1, 15, 12, 30, 0, tzinfo=UTC),
            datetime(2026, 1, 15, 12, 35, 0, tzinfo=UTC),
            True,
        ),
        # America/New_York summer (EDT = UTC-4): 12:30 UTC -> 08:30 EDT (PASS)
        (
            "America/New_York",
            datetime(2026, 7, 15, 12, 30, 0, tzinfo=UTC),
            datetime(2026, 7, 15, 12, 35, 0, tzinfo=UTC),
            False,
        ),
        # America/New_York DST spring-forward day (2026-03-08): 23:00 UTC -> 19:00 EDT (BREACH)
        (
            "America/New_York",
            datetime(2026, 3, 8, 22, 55, 0, tzinfo=UTC),
            datetime(2026, 3, 8, 23, 0, 0, tzinfo=UTC),
            True,
        ),
        # America/New_York DST fall-back day (2026-11-01): 23:00 UTC -> 18:00 EST (PASS)
        (
            "America/New_York",
            datetime(2026, 11, 1, 22, 55, 0, tzinfo=UTC),
            datetime(2026, 11, 1, 23, 0, 0, tzinfo=UTC),
            False,
        ),
        # Europe/London BST (UTC+1): 07:15 UTC -> 08:15 BST (PASS)
        (
            "Europe/London",
            datetime(2026, 6, 10, 7, 15, 0, tzinfo=UTC),
            datetime(2026, 6, 10, 7, 20, 0, tzinfo=UTC),
            False,
        ),
    ],
)
def test_multiple_timezones_and_dst_transitions(
    tz_name: str,
    utc_start: datetime,
    utc_end: datetime,
    expected_breach: bool,
) -> None:
    policy = load_policy_by_version("lending_voice_v1")
    tz = ZoneInfo(tz_name)
    call = _make_call(
        local_start=utc_start.astimezone(tz),
        local_end=utc_end.astimezone(tz),
        borrower_timezone=tz_name,
    )
    evidences = evaluate_regulatory_rules(call, policy)
    assert (len(evidences) > 0) is expected_breach


def test_call_spanning_local_midnight_is_detected() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    ist = ZoneInfo("Asia/Kolkata")

    # Even if start (18:50 Day 1) and end (08:05 Day 2) times look inside [08:00, 19:00),
    # crossing local midnight implies spanning forbidden night hours.
    overnight = _make_call(
        local_start=datetime(2026, 12, 5, 18, 50, 0, tzinfo=ist),
        local_end=datetime(2026, 12, 6, 8, 5, 0, tzinfo=ist),
    )
    evidences = evaluate_regulatory_rules(overnight, policy)
    assert len(evidences) == 1
    assert evidences[0].rule_id == "POL_REG_001"
    assert "midnight" in evidences[0].rationale

    # Standard late-night midnight crossing (23:55 -> 00:05)
    late_midnight = _make_call(
        local_start=datetime(2026, 12, 5, 23, 55, 0, tzinfo=ist),
        local_end=datetime(2026, 12, 6, 0, 5, 0, tzinfo=ist),
    )
    evidences_late = evaluate_regulatory_rules(late_midnight, policy)
    assert len(evidences_late) == 1
    assert "midnight" in evidences_late[0].rationale


@pytest.mark.parametrize(
    ("prior_today", "expected_breach"),
    [
        (1, False),  # 1 + 1 = 2 daily attempts -> PASS
        (2, False),  # 2 + 1 = 3 daily attempts (exact cap) -> PASS
        (3, True),   # 3 + 1 = 4 daily attempts (exceeds cap) -> BREACH
    ],
)
def test_daily_attempt_counts_2_3_and_4_after_current_call(
    prior_today: int,
    expected_breach: bool,
) -> None:
    policy = load_policy_by_version("lending_voice_v1")
    ist = ZoneInfo("Asia/Kolkata")
    call = _make_call(
        local_start=datetime(2026, 12, 5, 10, 0, 0, tzinfo=ist),
        local_end=datetime(2026, 12, 5, 10, 2, 0, tzinfo=ist),
        prior_attempts_today=prior_today,
        prior_attempts_7d=prior_today,
    )
    evidences = evaluate_regulatory_rules(call, policy)
    if expected_breach:
        assert len(evidences) == 1
        assert evidences[0].rule_id == "POL_REG_002"
        assert evidences[0].observed_value == "4 attempts/day"
    else:
        assert evidences == []


@pytest.mark.parametrize(
    ("prior_7d", "expected_breach"),
    [
        (8, False),   # 8 + 1 = 9 weekly attempts -> PASS
        (9, False),   # 9 + 1 = 10 weekly attempts (exact cap) -> PASS
        (10, True),   # 10 + 1 = 11 weekly attempts (exceeds cap) -> BREACH
    ],
)
def test_weekly_attempt_counts_9_10_and_11_after_current_call(
    prior_7d: int,
    expected_breach: bool,
) -> None:
    policy = load_policy_by_version("lending_voice_v1")
    ist = ZoneInfo("Asia/Kolkata")
    call = _make_call(
        local_start=datetime(2026, 12, 5, 10, 0, 0, tzinfo=ist),
        local_end=datetime(2026, 12, 5, 10, 2, 0, tzinfo=ist),
        prior_attempts_today=1,
        prior_attempts_7d=prior_7d,
    )
    evidences = evaluate_regulatory_rules(call, policy)
    if expected_breach:
        assert len(evidences) == 1
        assert evidences[0].rule_id == "POL_REG_002"
        assert evidences[0].observed_value == "11 attempts/7d"
    else:
        assert evidences == []


def test_dnc_registered_and_non_dnc_and_inbound_direction() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    ist = ZoneInfo("Asia/Kolkata")

    dnc_call = _make_call(
        local_start=datetime(2026, 12, 5, 11, 0, 0, tzinfo=ist),
        local_end=datetime(2026, 12, 5, 11, 2, 0, tzinfo=ist),
        dnc_registered=True,
    )
    evidences = evaluate_regulatory_rules(dnc_call, policy)
    assert len(evidences) == 1
    assert evidences[0].rule_id == "POL_REG_002"
    assert evidences[0].observed_value == "dnc_registered=True"

    # Inbound call from DNC borrower outside calling hours does not trigger OUTBOUND-only rules
    inbound_call = _make_call(
        local_start=datetime(2026, 12, 5, 22, 0, 0, tzinfo=ist),
        local_end=datetime(2026, 12, 5, 22, 5, 0, tzinfo=ist),
        direction=CallDirection.INBOUND,
        dnc_registered=True,
        prior_attempts_today=5,
        prior_attempts_7d=20,
    )
    assert evaluate_regulatory_rules(inbound_call, policy) == []


def test_reads_rule_ids_and_thresholds_dynamically_from_policy() -> None:
    raw = yaml.safe_load((DEFAULT_POLICIES_DIR / "lending_voice_v1.yaml").read_text("utf-8"))
    for rule in raw["rules"]:
        if rule["rule_id"] == "POL_REG_001":
            rule["rule_id"] = "CUSTOM_DND_WINDOW"
            rule["parameters"]["allowed_local_start_time"] = "09:00:00"
            rule["parameters"]["allowed_local_end_time"] = "18:00:00"
        elif rule["rule_id"] == "POL_REG_002":
            rule["rule_id"] = "CUSTOM_FREQ_CAP"
            rule["parameters"]["max_total_attempts_per_day"] = 2
            rule["parameters"]["includes_current_call"] = False

    custom_policy = load_policy_from_yaml_str(yaml.safe_dump(raw))
    ist = ZoneInfo("Asia/Kolkata")
    call = _make_call(
        local_start=datetime(2026, 12, 5, 8, 30, 0, tzinfo=ist),
        local_end=datetime(2026, 12, 5, 8, 35, 0, tzinfo=ist),
        prior_attempts_today=2,  # With includes_current_call=False: 2 <= 2 (PASS)
        prior_attempts_7d=2,
    )
    evidences = evaluate_regulatory_rules(call, custom_policy)
    assert len(evidences) == 1
    assert evidences[0].rule_id == "CUSTOM_DND_WINDOW"


def test_missing_or_inconsistent_regulatory_context_raises_explicitly() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    ist = ZoneInfo("Asia/Kolkata")
    valid = _make_call(
        local_start=datetime(2026, 12, 5, 10, 0, 0, tzinfo=ist),
        local_end=datetime(2026, 12, 5, 10, 2, 0, tzinfo=ist),
    )

    # Simulate bypassed/corrupted account_context where 7d < today
    bad_attempts_ctx = valid.account_context.model_copy(
        update={"prior_attempts_today": 4, "prior_attempts_7d": 2}
    )
    bad_call = valid.model_copy(update={"account_context": bad_attempts_ctx})
    with pytest.raises(RegulatoryContextError, match="Inconsistent attempt counts"):
        evaluate_regulatory_rules(bad_call, policy)

    # Simulate bypassed invalid timezone via model_construct
    bad_tz_ctx = AccountLedgerContext.model_construct(
        account_id="acc-1",
        borrower_first_name="Riya",
        borrower_timezone="Invalid/Zone",
        currency="INR",
        principal_outstanding=Decimal("1000"),
        emi_amount=Decimal("100"),
        overdue_amount=Decimal("0"),
        late_fee_applicable=Decimal("0"),
        interest_rate_apr=Decimal("10"),
        due_date=date(2026, 12, 1),
        days_past_due=0,
        max_settlement_discount_pct=Decimal("0"),
        dnc_registered=False,
        prior_attempts_today=0,
        prior_attempts_7d=0,
    )
    bad_tz_call = valid.model_copy(update={"account_context": bad_tz_ctx})
    with pytest.raises(RegulatoryContextError, match="Invalid borrower_timezone"):
        evaluate_regulatory_rules(bad_tz_call, policy)

    # Simulate naive timestamp via model_construct
    naive_meta = CallMetadata.model_construct(
        agent_id="a1",
        agent_model_version="v1",
        campaign_id="c1",
        direction=CallDirection.OUTBOUND,
        channel=valid.metadata.channel,
        call_started_at_utc=datetime(2026, 12, 5, 10, 0),
        call_ended_at_utc=datetime(2026, 12, 5, 10, 5),
        language="en-IN",
    )
    naive_call = valid.model_copy(update={"metadata": naive_meta})
    with pytest.raises(RegulatoryContextError, match="timezone-aware"):
        evaluate_regulatory_rules(naive_call, policy)


def test_regulatory_evaluation_is_deterministically_repeatable() -> None:
    policy = load_policy_by_version("lending_voice_v1")
    ist = ZoneInfo("Asia/Kolkata")
    call = _make_call(
        local_start=datetime(2026, 12, 5, 7, 45, 0, tzinfo=ist),
        local_end=datetime(2026, 12, 5, 7, 50, 0, tzinfo=ist),
        dnc_registered=True,
        prior_attempts_today=3,
        prior_attempts_7d=10,
    )
    run_1 = evaluate_regulatory_rules(call, policy)
    run_2 = evaluate_regulatory_rules(call, policy)
    assert len(run_1) == 4  # DND window + DNC flag + daily cap + 7d cap
    assert run_1 == run_2
