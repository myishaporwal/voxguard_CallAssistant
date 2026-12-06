"""Decision, FSM trace, and violation evidence schemas for VoxGuard call audits."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.ingestion.schemas import SpeakerRole

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _normalize_to_utc(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")
    return value.astimezone(UTC)


def _validate_sha256_hex(value: str, field_name: str) -> str:
    if not _SHA256_HEX_RE.match(value):
        raise ValueError(f"{field_name} must be exactly 64 lowercase hexadecimal characters.")
    return value


class AuditDecision(StrEnum):
    """Final three-state audit outcome produced by the VoxGuard decision aggregator."""

    PASS = "PASS"
    ESCALATE = "ESCALATE"
    BREACH = "BREACH"


class ViolationSeverity(StrEnum):
    """Policy breach severity ranking."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


_SEVERITY_RANK: dict[ViolationSeverity, int] = {
    ViolationSeverity.LOW: 1,
    ViolationSeverity.MEDIUM: 2,
    ViolationSeverity.HIGH: 3,
    ViolationSeverity.CRITICAL: 4,
}


class EvidenceKind(StrEnum):
    """Distinguishes confirmed policy violations from uncertainty escalation signals."""

    VIOLATION = "VIOLATION"
    ESCALATION_SIGNAL = "ESCALATION_SIGNAL"


class DetectionSource(StrEnum):
    """Verification layer that produced an evidence record."""

    DETERMINISTIC_FSM = "DETERMINISTIC_FSM"
    DETERMINISTIC_TEMPORAL = "DETERMINISTIC_TEMPORAL"
    DETERMINISTIC_GROUNDING = "DETERMINISTIC_GROUNDING"
    DETERMINISTIC_PII = "DETERMINISTIC_PII"
    DETERMINISTIC_REGULATORY = "DETERMINISTIC_REGULATORY"
    DETERMINISTIC_QUALITY = "DETERMINISTIC_QUALITY"
    SEMANTIC_CLASSIFIER = "SEMANTIC_CLASSIFIER"


class FailureStage(StrEnum):
    """Classifies why a call was rejected rather than audited."""

    SCHEMA_VALIDATION = "SCHEMA_VALIDATION"
    POLICY_RESOLUTION = "POLICY_RESOLUTION"
    ENGINE_EXECUTION = "ENGINE_EXECUTION"
    PERSISTENCE = "PERSISTENCE"


class FSMState(StrEnum):
    """Canonical conversation protocol states enforced during a voice-agent call."""

    CALL_INITIATED = "CALL_INITIATED"
    DISCLOSURE_GIVEN = "DISCLOSURE_GIVEN"
    IDENTITY_VERIFIED = "IDENTITY_VERIFIED"
    PURPOSE_AND_TERMS_DISCUSSED = "PURPOSE_AND_TERMS_DISCUSSED"
    OPT_OUT_REQUESTED = "OPT_OUT_REQUESTED"
    CALL_TERMINATED = "CALL_TERMINATED"


class FSMTransitionRecord(BaseModel):
    """Auditable record of a protocol state transition on a specific turn."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_index: int = Field(..., ge=0)
    from_state: FSMState
    to_state: FSMState
    trigger_event: str = Field(..., min_length=1, max_length=128)
    valid: bool
    note: str | None = Field(default=None, max_length=512)


class ViolationEvidence(BaseModel):
    """Turn-linked or call-level structured proof of a policy violation or escalation signal."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_kind: EvidenceKind = Field(
        default=EvidenceKind.VIOLATION,
        description="Indicates whether this item is a confirmed VIOLATION or an ESCALATION_SIGNAL.",
    )
    rule_id: str = Field(..., min_length=1, max_length=64)
    rule_name: str = Field(..., min_length=1, max_length=160)
    category: str = Field(..., min_length=1, max_length=64)
    severity: ViolationSeverity
    source: DetectionSource
    is_hard_invariant: bool = Field(
        ...,
        description=(
            "True when deterministic rule triggers hard BREACH that semantic PASS cannot override."
        ),
    )
    turn_index: int | None = Field(
        default=None,
        ge=0,
        description="Primary turn index where breach occurred; None only for call-level rules.",
    )
    turn_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Upstream turn_id associated with turn_index when present.",
    )
    related_turn_indices: list[int] = Field(
        default_factory=list,
        description="Additional turn indices involved in multi-turn or context-window detections.",
    )
    speaker: SpeakerRole | None = None
    matched_excerpt: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Transcript snippet or metadata evidence (masked when redacted=True).",
    )
    redacted: bool = Field(
        default=False,
        description="True when sensitive PII/PCI content in matched_excerpt was masked.",
    )
    rationale: str = Field(..., min_length=1, max_length=1000)
    expected_value: str | None = Field(default=None, max_length=256)
    observed_value: str | None = Field(default=None, max_length=256)
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "1.0 for deterministic invariants; calibrated probability for semantic detections."
        ),
    )

    @field_validator("related_turn_indices")
    @classmethod
    def _validate_related_turn_indices(cls, values: list[int]) -> list[int]:
        for idx in values:
            if idx < 0:
                raise ValueError(f"related_turn_indices cannot contain negative index {idx}.")
        return values

    @model_validator(mode="after")
    def _validate_evidence_consistency(self) -> ViolationEvidence:
        if self.source == DetectionSource.SEMANTIC_CLASSIFIER and self.is_hard_invariant:
            raise ValueError(
                "SEMANTIC_CLASSIFIER evidence cannot be marked is_hard_invariant=True."
            )
        if self.evidence_kind == EvidenceKind.ESCALATION_SIGNAL and self.is_hard_invariant:
            raise ValueError(
                "ESCALATION_SIGNAL evidence cannot be marked is_hard_invariant=True."
            )
        return self


class TurnEvaluation(BaseModel):
    """Per-turn audit snapshot combining FSM state, semantic score, and triggered evidences."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_index: int = Field(..., ge=0)
    fsm_state_after: FSMState
    semantic_risk_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Calibrated breach probability in [0.0, 1.0], or None if not evaluated.",
    )
    semantic_label: str | None = None
    decision: AuditDecision
    evidences: list[ViolationEvidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_turn_decision_consistency(self) -> TurnEvaluation:
        has_violation = any(
            ev.evidence_kind == EvidenceKind.VIOLATION for ev in self.evidences
        )
        has_escalation = any(
            ev.evidence_kind == EvidenceKind.ESCALATION_SIGNAL for ev in self.evidences
        )
        if has_violation and self.decision != AuditDecision.BREACH:
            raise ValueError("TurnEvaluation with VIOLATION evidence must have decision=BREACH.")
        if self.decision == AuditDecision.BREACH and not has_violation:
            raise ValueError(
                "TurnEvaluation with decision=BREACH must include at least one VIOLATION evidence."
            )
        if self.decision == AuditDecision.PASS and (has_violation or has_escalation):
            raise ValueError("TurnEvaluation with decision=PASS cannot have evidences.")
        return self


class SemanticCalibrationInfo(BaseModel):
    """Calibrated semantic evaluation telemetry attached to every call audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_version: str = Field(..., min_length=1, max_length=64)
    max_risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    escalation_band: tuple[float, float] = Field(
        ...,
        description="(tau_low, tau_high) uncertainty interval triggering ESCALATE.",
    )
    escalated_turn_indices: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_band(self) -> SemanticCalibrationInfo:
        low, high = self.escalation_band
        if not (0.0 <= low <= high <= 1.0):
            raise ValueError(
                "escalation_band must satisfy 0.0 <= low <= high <= 1.0 "
                f"(got {self.escalation_band})."
            )
        return self


class CallAuditResult(BaseModel):
    """Final persisted audit verdict and complete evidence bundle for a single call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str = Field(..., min_length=1, max_length=128)
    policy_version: str = Field(..., min_length=1, max_length=64)
    policy_sha256: str = Field(..., min_length=64, max_length=64)
    final_decision: AuditDecision
    highest_severity: ViolationSeverity | None = Field(
        default=None,
        description="Highest severity among confirmed VIOLATION evidences; None when no violation.",
    )
    hard_invariant_breached: bool
    escalation_reasons: list[str] = Field(default_factory=list)
    evidences: list[ViolationEvidence] = Field(default_factory=list)
    fsm_trace: list[FSMTransitionRecord] = Field(default_factory=list)
    turn_evaluations: list[TurnEvaluation] = Field(default_factory=list)
    semantic_summary: SemanticCalibrationInfo
    processing_latency_ms: float = Field(..., ge=0.0)
    audited_at_utc: datetime
    evidence_digest_sha256: str = Field(
        ...,
        min_length=64,
        max_length=64,
        description=(
            "Deterministic SHA-256 digest over call_id, policy_sha256, final_decision, "
            "and sorted evidences (excluding audited_at_utc and processing_latency_ms)."
        ),
    )

    @field_validator("policy_sha256", "evidence_digest_sha256")
    @classmethod
    def _validate_sha256(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "sha256")
        return _validate_sha256_hex(value, field_name)

    @field_validator("audited_at_utc")
    @classmethod
    def _normalize_audited_at(cls, value: datetime) -> datetime:
        return _normalize_to_utc(value, "audited_at_utc")

    @model_validator(mode="after")
    def _validate_decision_invariants(self) -> CallAuditResult:
        violations = [
            ev for ev in self.evidences if ev.evidence_kind == EvidenceKind.VIOLATION
        ]
        escalations = [
            ev for ev in self.evidences if ev.evidence_kind == EvidenceKind.ESCALATION_SIGNAL
        ]
        any_hard = any(ev.is_hard_invariant for ev in violations)

        if self.hard_invariant_breached != any_hard:
            raise ValueError(
                "hard_invariant_breached must match presence of hard VIOLATION evidence."
            )

        if self.hard_invariant_breached and self.final_decision != AuditDecision.BREACH:
            raise ValueError("hard_invariant_breached=True requires final_decision=BREACH.")

        if self.final_decision == AuditDecision.BREACH:
            if not violations:
                raise ValueError("final_decision=BREACH requires at least one VIOLATION evidence.")
            expected_max = max(violations, key=lambda v: _SEVERITY_RANK[v.severity]).severity
            if self.highest_severity != expected_max:
                raise ValueError(
                    f"highest_severity must be {expected_max} for BREACH "
                    f"(got {self.highest_severity})."
                )
        else:
            if violations:
                raise ValueError(
                    f"final_decision={self.final_decision} cannot have VIOLATION evidences."
                )
            if self.highest_severity is not None:
                raise ValueError(
                    f"highest_severity must be None when final_decision={self.final_decision}."
                )

        if self.final_decision == AuditDecision.PASS:
            if escalations or self.escalation_reasons:
                raise ValueError(
                    "final_decision=PASS cannot contain escalation signals or reasons."
                )

        if self.final_decision == AuditDecision.ESCALATE:
            if not (escalations or self.escalation_reasons):
                raise ValueError(
                    "final_decision=ESCALATE requires escalation_reasons "
                    "or ESCALATION_SIGNAL evidence."
                )

        return self


class RejectedCallRecord(BaseModel):
    """Explicit failure record ensuring malformed or failed calls are never silently dropped."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_id: str | None = Field(default=None, max_length=128)
    call_id: str | None = Field(default=None, max_length=128)
    failure_stage: FailureStage
    error_code: str = Field(..., min_length=1, max_length=64)
    error_message: str = Field(..., min_length=1, max_length=2000)
    rejected_at_utc: datetime

    @field_validator("rejected_at_utc")
    @classmethod
    def _normalize_rejected_at(cls, value: datetime) -> datetime:
        return _normalize_to_utc(value, "rejected_at_utc")


class BatchAuditSummary(BaseModel):
    """Aggregated outcome metrics for a batch audit run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_id: str = Field(..., min_length=1, max_length=128)
    total_submitted: int = Field(..., ge=0)
    audited_count: int = Field(..., ge=0)
    rejected_count: int = Field(..., ge=0)
    pass_count: int = Field(..., ge=0)
    escalate_count: int = Field(..., ge=0)
    breach_count: int = Field(..., ge=0)
    total_duration_ms: float = Field(..., ge=0.0)
    throughput_calls_per_sec: float = Field(..., ge=0.0)

    @model_validator(mode="after")
    def _validate_batch_counts(self) -> BatchAuditSummary:
        if self.total_submitted != self.audited_count + self.rejected_count:
            raise ValueError(
                "total_submitted must equal audited_count + rejected_count."
            )
        if self.audited_count != self.pass_count + self.escalate_count + self.breach_count:
            raise ValueError(
                "audited_count must equal pass_count + escalate_count + breach_count."
            )
        return self
