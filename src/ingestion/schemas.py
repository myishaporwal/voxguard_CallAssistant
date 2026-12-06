"""Strict input schemas for VoxGuard voice-agent transcript ingestion."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")


def _strip_non_blank(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} cannot be empty or whitespace only.")
    return stripped


def _normalize_to_utc(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")
    return value.astimezone(UTC)


class SpeakerRole(StrEnum):
    """Canonical participant roles in a voice-agent call transcript."""

    AGENT = "AGENT"
    BORROWER = "BORROWER"
    SYSTEM = "SYSTEM"


class CallDirection(StrEnum):
    """Telephony call initiation direction."""

    OUTBOUND = "OUTBOUND"
    INBOUND = "INBOUND"


class CallChannel(StrEnum):
    """Business workflow category for the voice agent."""

    COLLECTIONS = "COLLECTIONS"
    REPAYMENT_REMINDER = "REPAYMENT_REMINDER"
    ONBOARDING_KYC = "ONBOARDING_KYC"
    CUSTOMER_SUPPORT = "CUSTOMER_SUPPORT"


class TranscriptTurn(BaseModel):
    """Single causal utterance or system event within a call transcript."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_index: int = Field(..., ge=0, description="Zero-based causal turn sequence index.")
    speaker: SpeakerRole = Field(..., description="Participant producing this turn.")
    text: str = Field(..., min_length=1, max_length=4000, description="Utterance text.")
    timestamp_utc: datetime = Field(
        ...,
        description="Timezone-aware timestamp normalized to UTC.",
    )
    asr_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional ASR transcription confidence in [0.0, 1.0].",
    )
    tool_calls: list[str] = Field(
        default_factory=list,
        description="Optional agent tool invocations executed on this turn (e.g., flag_dnc).",
    )
    turn_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Optional upstream turn identifier for traceability.",
    )

    @field_validator("text")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        return _strip_non_blank(value, "text")

    @field_validator("turn_id")
    @classmethod
    def _turn_id_not_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _strip_non_blank(value, "turn_id")

    @field_validator("tool_calls")
    @classmethod
    def _tool_calls_not_blank(cls, values: list[str]) -> list[str]:
        return [_strip_non_blank(item, "tool_calls[]") for item in values]

    @field_validator("timestamp_utc")
    @classmethod
    def _require_and_normalize_utc(cls, value: datetime) -> datetime:
        return _normalize_to_utc(value, "timestamp_utc")


class AccountLedgerContext(BaseModel):
    """Canonical structured borrower/loan state used for deterministic grounding & DND checks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    account_id: str = Field(..., min_length=1, max_length=64)
    borrower_first_name: str = Field(..., min_length=1, max_length=100)
    borrower_timezone: str = Field(
        default="Asia/Kolkata",
        min_length=1,
        description="IANA timezone identifier used to enforce local calling-hour DND.",
    )
    currency: str = Field(
        default="INR",
        min_length=3,
        max_length=3,
        description="3-letter uppercase currency code format (e.g., INR, USD).",
    )
    principal_outstanding: Decimal = Field(..., ge=Decimal("0"))
    emi_amount: Decimal = Field(..., ge=Decimal("0"))
    overdue_amount: Decimal = Field(..., ge=Decimal("0"))
    late_fee_applicable: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    interest_rate_apr: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    due_date: date = Field(..., description="Official installment due date.")
    days_past_due: int = Field(default=0, ge=0)
    max_settlement_discount_pct: Decimal = Field(
        default=Decimal("0"),
        ge=Decimal("0"),
        le=Decimal("100"),
        description="Maximum settlement/waiver discount percentage authorized for this account.",
    )
    dnc_registered: bool = Field(
        default=False,
        description="Whether borrower is already on Do-Not-Call registry prior to call.",
    )
    prior_attempts_today: int = Field(default=0, ge=0)
    prior_attempts_7d: int = Field(default=0, ge=0)

    @field_validator("account_id", "borrower_first_name")
    @classmethod
    def _strip_identifiers(cls, value: str, info: Any) -> str:
        return _strip_non_blank(value, info.field_name)

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not _CURRENCY_RE.match(normalized):
            raise ValueError(
                f"currency must match 3-letter uppercase format ^[A-Z]{{3}}$ (got {value!r})."
            )
        return normalized

    @field_validator("borrower_timezone")
    @classmethod
    def _validate_iana_timezone(cls, value: str) -> str:
        cleaned = _strip_non_blank(value, "borrower_timezone")
        try:
            ZoneInfo(cleaned)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Invalid IANA timezone: {value!r}") from exc
        return cleaned


class CallMetadata(BaseModel):
    """Operational and telephony metadata for a single voice-agent session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str = Field(..., min_length=1, max_length=64)
    agent_model_version: str = Field(..., min_length=1, max_length=64)
    campaign_id: str = Field(..., min_length=1, max_length=64)
    direction: CallDirection = Field(default=CallDirection.OUTBOUND)
    channel: CallChannel = Field(default=CallChannel.COLLECTIONS)
    call_started_at_utc: datetime = Field(
        ...,
        description="Timezone-aware call start timestamp normalized to UTC.",
    )
    call_ended_at_utc: datetime = Field(
        ...,
        description="Timezone-aware call end timestamp normalized to UTC.",
    )
    language: str = Field(default="en-IN", min_length=2, max_length=16)

    @field_validator("agent_id", "agent_model_version", "campaign_id", "language")
    @classmethod
    def _strip_metadata_strings(cls, value: str, info: Any) -> str:
        return _strip_non_blank(value, info.field_name)

    @field_validator("call_started_at_utc", "call_ended_at_utc")
    @classmethod
    def _require_and_normalize_utc(cls, value: datetime, info: Any) -> datetime:
        return _normalize_to_utc(value, info.field_name)

    @model_validator(mode="after")
    def _validate_call_window(self) -> CallMetadata:
        if self.call_ended_at_utc < self.call_started_at_utc:
            raise ValueError("call_ended_at_utc cannot precede call_started_at_utc.")
        return self


class CallTranscriptInput(BaseModel):
    """Complete validated input payload for auditing one voice-agent call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str = Field(..., min_length=1, max_length=128)
    idempotency_key: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description=(
            "Optional client-supplied idempotency token; defaults to call_id + policy_version."
        ),
    )
    policy_version: str = Field(
        default="lending_voice_v1",
        min_length=1,
        max_length=64,
        description="Target immutable policy version to audit this call against.",
    )
    metadata: CallMetadata
    account_context: AccountLedgerContext
    turns: list[TranscriptTurn] = Field(..., min_length=1, max_length=500)

    @field_validator("call_id", "policy_version")
    @classmethod
    def _strip_required_ids(cls, value: str, info: Any) -> str:
        return _strip_non_blank(value, info.field_name)

    @field_validator("idempotency_key")
    @classmethod
    def _strip_optional_idempotency_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _strip_non_blank(value, "idempotency_key")

    @property
    def effective_idempotency_key(self) -> str:
        """Resolved idempotency token defaulting to call_id:policy_version."""
        return self.idempotency_key or f"{self.call_id}:{self.policy_version}"

    @model_validator(mode="after")
    def _validate_causal_turn_order(self) -> CallTranscriptInput:
        prev_idx = -1
        prev_ts: datetime | None = None
        seen_turn_ids: set[str] = set()
        for turn in self.turns:
            if turn.turn_index <= prev_idx:
                raise ValueError(
                    "turn_index must be strictly increasing "
                    f"(got {turn.turn_index} after {prev_idx})."
                )
            if turn.turn_id is not None:
                if turn.turn_id in seen_turn_ids:
                    raise ValueError(
                        f"Duplicate turn_id {turn.turn_id!r} within call {self.call_id!r}."
                    )
                seen_turn_ids.add(turn.turn_id)
            if prev_ts is not None and turn.timestamp_utc < prev_ts:
                raise ValueError(
                    f"Turn {turn.turn_index} timestamp precedes turn {prev_idx} timestamp."
                )
            if (
                turn.timestamp_utc < self.metadata.call_started_at_utc
                or turn.timestamp_utc > self.metadata.call_ended_at_utc
            ):
                raise ValueError(
                    f"Turn {turn.turn_index} timestamp falls outside call start/end bounds."
                )
            prev_idx = turn.turn_index
            prev_ts = turn.timestamp_utc
        return self


class CallValidationFailure(BaseModel):
    """Isolated schema validation error for a single call inside a batch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_index: int = Field(..., ge=0)
    call_id: str | None = None
    error_code: str = Field(default="SCHEMA_VALIDATION_FAILED", min_length=1, max_length=64)
    error_message: str = Field(..., min_length=1, max_length=2000)


class BatchPartitionResult(BaseModel):
    """Result of per-call validation isolating malformed entries without dropping valid calls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_id: str | None = None
    valid_calls: list[CallTranscriptInput] = Field(default_factory=list)
    rejected_items: list[CallValidationFailure] = Field(default_factory=list)


class BatchIngestRequest(BaseModel):
    """Batch ingestion request supporting per-call failure isolation."""

    model_config = ConfigDict(extra="forbid")

    batch_id: str | None = Field(default=None, min_length=1, max_length=128)
    calls: list[Any] = Field(
        ...,
        min_length=1,
        max_length=10_000,
    )

    @field_validator("batch_id")
    @classmethod
    def _strip_batch_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _strip_non_blank(value, "batch_id")

    def partition_calls(self) -> BatchPartitionResult:
        """Validate each item independently so malformed objects/scalars never drop valid calls."""
        valid_calls: list[CallTranscriptInput] = []
        rejected_items: list[CallValidationFailure] = []

        for idx, raw_item in enumerate(self.calls):
            if isinstance(raw_item, CallTranscriptInput):
                valid_calls.append(raw_item)
                continue

            extracted_call_id: str | None = None
            if isinstance(raw_item, dict):
                raw_call_id = raw_item.get("call_id")
                if isinstance(raw_call_id, str) and raw_call_id.strip():
                    extracted_call_id = raw_call_id.strip()

            try:
                validated = CallTranscriptInput.model_validate(raw_item)
                valid_calls.append(validated)
            except ValidationError as exc:
                rejected_items.append(
                    CallValidationFailure(
                        batch_index=idx,
                        call_id=extracted_call_id,
                        error_code="SCHEMA_VALIDATION_FAILED",
                        error_message=str(exc)[:2000],
                    )
                )

        return BatchPartitionResult(
            batch_id=self.batch_id,
            valid_calls=valid_calls,
            rejected_items=rejected_items,
        )
