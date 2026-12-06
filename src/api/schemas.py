"""API request/response envelope schemas for VoxGuard FastAPI endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.engine.schemas import CallAuditResult


class HealthResponse(BaseModel):
    """Application and PostgreSQL readiness response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: str
    database: str
    policy_versions_loaded: list[str] = Field(default_factory=list)
    detail: str | None = None


class SingleAuditResponse(BaseModel):
    """Response for single-call synchronous audit with DB idempotency metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    result: CallAuditResult
    created: bool
    idempotency_key: str


class MetricsResponse(BaseModel):
    """Aggregate audit counts, decision distribution, failure counts, and latency metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_audits: int = Field(..., ge=0)
    pass_count: int = Field(..., ge=0)
    escalate_count: int = Field(..., ge=0)
    breach_count: int = Field(..., ge=0)
    rejected_count: int = Field(..., ge=0)
    total_violations: int = Field(..., ge=0)
    total_escalation_signals: int = Field(..., ge=0)
    avg_latency_ms: float = Field(..., ge=0.0)
    p95_latency_ms: float = Field(..., ge=0.0)
    policy_versions_count: int = Field(..., ge=0)


class CallAuditListItem(BaseModel):
    """Summary row for paginated GET /audit listing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str
    policy_version: str
    policy_sha256: str
    final_decision: str
    highest_severity: str | None = None
    hard_invariant_breached: bool
    findings_count: int = Field(..., ge=0)
    max_risk_score: float | None = None
    processing_latency_ms: float = Field(..., ge=0.0)
    audited_at_utc: str
    evidence_digest_sha256: str


class PaginatedAuditsResponse(BaseModel):
    """Paginated response for GET /audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    items: list[CallAuditListItem] = Field(default_factory=list)
    total: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)


class ErrorResponse(BaseModel):
    """Structured error payload for API error handlers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    error_code: str
    message: str
    detail: Any | None = None
