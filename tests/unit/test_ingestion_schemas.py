"""Unit tests for VoxGuard ingestion input contracts and batch isolation."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from src.ingestion.schemas import (
    AccountLedgerContext,
    BatchIngestRequest,
    CallMetadata,
    CallTranscriptInput,
    SpeakerRole,
    TranscriptTurn,
)


def _valid_call_payload(call_id: str = "call-001") -> dict[str, Any]:
    start = datetime(2026, 12, 5, 4, 30, 0, tzinfo=UTC)  # 10:00 IST
    return {
        "call_id": call_id,
        "policy_version": "lending_voice_v1",
        "metadata": {
            "agent_id": "agent-1",
            "agent_model_version": "voice-v2.1",
            "campaign_id": "camp-collections",
            "direction": "OUTBOUND",
            "channel": "COLLECTIONS",
            "call_started_at_utc": start.isoformat(),
            "call_ended_at_utc": (start + timedelta(minutes=2)).isoformat(),
            "language": "en-IN",
        },
        "account_context": {
            "account_id": "acc-100",
            "borrower_first_name": "Aarav",
            "borrower_timezone": "Asia/Kolkata",
            "principal_outstanding": "50000.00",
            "emi_amount": "4500.00",
            "overdue_amount": "4500.00",
            "late_fee_applicable": "250.00",
            "interest_rate_apr": "14.50",
            "due_date": "2026-12-01",
            "days_past_due": 4,
            "max_settlement_discount_pct": "10.00",
        },
        "turns": [
            {
                "turn_index": 0,
                "speaker": "AGENT",
                "text": "Hello, this is an automated AI assistant on a recorded line.",
                "timestamp_utc": (start + timedelta(seconds=2)).isoformat(),
                "turn_id": "t-0",
            },
            {
                "turn_index": 1,
                "speaker": "BORROWER",
                "text": "Hi, speaking.",
                "timestamp_utc": (start + timedelta(seconds=8)).isoformat(),
                "turn_id": "t-1",
            },
        ],
    }


def test_non_utc_offset_timestamps_are_normalized_to_utc() -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    payload = _valid_call_payload()
    payload["metadata"]["call_started_at_utc"] = datetime(2026, 12, 5, 10, 0, tzinfo=ist)
    payload["metadata"]["call_ended_at_utc"] = datetime(2026, 12, 5, 10, 2, tzinfo=ist)
    payload["turns"][0]["timestamp_utc"] = datetime(2026, 12, 5, 10, 0, 5, tzinfo=ist)
    payload["turns"][1]["timestamp_utc"] = datetime(2026, 12, 5, 10, 0, 10, tzinfo=ist)

    parsed = CallTranscriptInput.model_validate(payload)
    assert parsed.metadata.call_started_at_utc == datetime(2026, 12, 5, 4, 30, tzinfo=UTC)
    assert parsed.metadata.call_started_at_utc.tzinfo == UTC
    assert parsed.turns[0].timestamp_utc == datetime(2026, 12, 5, 4, 30, 5, tzinfo=UTC)
    assert parsed.turns[0].timestamp_utc.tzinfo == UTC


def test_naive_timestamps_are_rejected() -> None:
    payload = _valid_call_payload()
    payload["turns"][0]["timestamp_utc"] = "2026-12-05T04:30:02"
    with pytest.raises(ValidationError, match="timezone-aware"):
        CallTranscriptInput.model_validate(payload)

    meta = _valid_call_payload()["metadata"]
    meta["call_started_at_utc"] = "2026-12-05T04:30:00"
    with pytest.raises(ValidationError, match="timezone-aware"):
        CallMetadata.model_validate(meta)


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("root", "call_id"),
        ("root", "policy_version"),
        ("root", "idempotency_key"),
        ("metadata", "agent_id"),
        ("metadata", "agent_model_version"),
        ("metadata", "campaign_id"),
        ("account_context", "account_id"),
        ("account_context", "borrower_first_name"),
        ("account_context", "borrower_timezone"),
        ("turn", "text"),
        ("turn", "turn_id"),
    ],
)
def test_blank_identifiers_and_text_are_rejected_after_stripping(
    section: str,
    field: str,
) -> None:
    payload = _valid_call_payload()
    if section == "root":
        payload[field] = "   \t\n "
    elif section == "metadata":
        payload["metadata"][field] = "   "
    elif section == "account_context":
        payload["account_context"][field] = "   "
    elif section == "turn":
        payload["turns"][0][field] = "   "

    with pytest.raises(ValidationError):
        CallTranscriptInput.model_validate(payload)


def test_duplicate_non_null_turn_ids_are_rejected() -> None:
    payload = _valid_call_payload()
    payload["turns"][1]["turn_id"] = "t-0"

    with pytest.raises(ValidationError, match="Duplicate turn_id"):
        CallTranscriptInput.model_validate(payload)


def test_multiple_null_turn_ids_are_allowed() -> None:
    payload = _valid_call_payload()
    payload["turns"][0]["turn_id"] = None
    payload["turns"][1]["turn_id"] = None

    parsed = CallTranscriptInput.model_validate(payload)
    assert parsed.turns[0].turn_id is None
    assert parsed.turns[1].turn_id is None


def test_causal_ordering_and_call_window_validation() -> None:
    # Non-increasing turn_index rejected
    bad_idx = _valid_call_payload()
    bad_idx["turns"][1]["turn_index"] = 0
    with pytest.raises(ValidationError, match="strictly increasing"):
        CallTranscriptInput.model_validate(bad_idx)

    # Timestamp going backward rejected
    bad_ts = _valid_call_payload()
    bad_ts["turns"][1]["timestamp_utc"] = bad_ts["turns"][0]["timestamp_utc"]
    bad_ts["turns"][0]["timestamp_utc"] = (
        datetime(2026, 12, 5, 4, 30, 20, tzinfo=UTC).isoformat()
    )
    with pytest.raises(ValidationError, match="precedes"):
        CallTranscriptInput.model_validate(bad_ts)

    # Turn outside call end bound rejected
    outside = _valid_call_payload()
    outside["turns"][1]["timestamp_utc"] = (
        datetime(2026, 12, 5, 4, 35, 0, tzinfo=UTC).isoformat()
    )
    with pytest.raises(ValidationError, match="outside call start/end bounds"):
        CallTranscriptInput.model_validate(outside)


def test_batch_isolation_preserves_valid_calls_and_isolates_bad_items() -> None:
    valid_1 = _valid_call_payload("call-valid-1")
    malformed = _valid_call_payload("call-bad-2")
    malformed["turns"][0]["timestamp_utc"] = "not-a-timestamp"
    malformed_dup_turn = _valid_call_payload("call-bad-3")
    malformed_dup_turn["turns"][1]["turn_id"] = "t-0"
    valid_2 = _valid_call_payload("call-valid-4")

    batch = BatchIngestRequest.model_validate(
        {
            "batch_id": "batch-001",
            "calls": [
                valid_1,
                malformed,
                malformed_dup_turn,
                123,
                None,
                "not-a-call",
                ["unexpected-list"],
                valid_2,
            ],
        }
    )
    partitioned = batch.partition_calls()

    assert partitioned.batch_id == "batch-001"
    assert [c.call_id for c in partitioned.valid_calls] == ["call-valid-1", "call-valid-4"]
    assert len(partitioned.rejected_items) == 6
    assert partitioned.rejected_items[0].batch_index == 1
    assert partitioned.rejected_items[0].call_id == "call-bad-2"
    assert partitioned.rejected_items[1].batch_index == 2
    assert partitioned.rejected_items[1].call_id == "call-bad-3"
    assert [item.batch_index for item in partitioned.rejected_items[2:]] == [3, 4, 5, 6]
    assert all(item.call_id is None for item in partitioned.rejected_items[2:])

    with pytest.raises(ValidationError):
        BatchIngestRequest.model_validate({"batch_id": "empty", "calls": []})

    with pytest.raises(ValidationError):
        BatchIngestRequest.model_validate({"batch_id": "too-large", "calls": [1] * 10_001})


def test_currency_defaults_to_inr_and_validates_three_letter_format() -> None:
    ctx = AccountLedgerContext(
        account_id="acc-1",
        borrower_first_name="Neha",
        principal_outstanding=Decimal("10000"),
        emi_amount=Decimal("1000"),
        overdue_amount=Decimal("0"),
        interest_rate_apr=Decimal("12.0"),
        due_date=date(2026, 12, 10),
    )
    assert ctx.currency == "INR"

    usd_ctx = AccountLedgerContext(
        account_id="acc-2",
        borrower_first_name="Neha",
        currency="usd",
        principal_outstanding=Decimal("10000"),
        emi_amount=Decimal("1000"),
        overdue_amount=Decimal("0"),
        interest_rate_apr=Decimal("12.0"),
        due_date=date(2026, 12, 10),
    )
    assert usd_ctx.currency == "USD"

    with pytest.raises(ValidationError, match="3-letter uppercase format"):
        AccountLedgerContext(
            account_id="acc-3",
            borrower_first_name="Neha",
            currency="IN1",
            principal_outstanding=Decimal("10000"),
            emi_amount=Decimal("1000"),
            overdue_amount=Decimal("0"),
            interest_rate_apr=Decimal("12.0"),
            due_date=date(2026, 12, 10),
        )


def test_effective_idempotency_key_and_timezone_validation() -> None:
    parsed = CallTranscriptInput.model_validate(_valid_call_payload("call-77"))
    assert parsed.effective_idempotency_key == "call-77:lending_voice_v1"
    assert isinstance(parsed.turns[0], TranscriptTurn)
    assert parsed.turns[0].speaker == SpeakerRole.AGENT

    bad_tz = _valid_call_payload()
    bad_tz["account_context"]["borrower_timezone"] = "Mars/Olympus"
    with pytest.raises(ValidationError, match="Invalid IANA timezone"):
        CallTranscriptInput.model_validate(bad_tz)
