"""FastAPI route definitions for VoxGuard health, audit, batch, retrieval, and metrics."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from src.api.dependencies import (
    get_pipeline,
    get_policy_registry,
    get_repository,
    get_semantic_model,
)
from src.api.schemas import (
    ErrorResponse,
    HealthResponse,
    MetricsResponse,
    PaginatedAuditsResponse,
    SingleAuditResponse,
)
from src.engine.aggregator import audit_call
from src.engine.pipeline import AuditPipeline, BatchAuditResult
from src.engine.schemas import (
    AuditDecision,
    CallAuditResult,
    EvidenceKind,
    ViolationSeverity,
)
from src.engine.semantic import SemanticSafetyModel
from src.ingestion.schemas import BatchIngestRequest, CallTranscriptInput
from src.persistence.database import PersistenceError
from src.persistence.repository import AuditRepository
from src.policies.loader import PolicyRegistry

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
    tags=["Health"],
    summary="Check application and PostgreSQL readiness",
)
async def health_check(
    response: Response,
    repo: AuditRepository = Depends(get_repository),  # noqa: B008
    registry: PolicyRegistry = Depends(get_policy_registry),  # noqa: B008
) -> HealthResponse:
    """Verify PostgreSQL connectivity and loaded default policy readiness."""
    try:
        registry.get("lending_voice_v1")
        loaded_versions = ["lending_voice_v1"]
    except Exception:
        loaded_versions = []

    try:
        db_ok = await repo.check_health()
    except PersistenceError as exc:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="degraded",
            database="unavailable",
            policy_versions_loaded=loaded_versions,
            detail=str(exc),
        )

    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="degraded",
            database="unavailable",
            policy_versions_loaded=loaded_versions,
            detail="Database health probe returned unexpected result.",
        )

    return HealthResponse(
        status="ok",
        database="connected",
        policy_versions_loaded=loaded_versions,
    )


@router.post(
    "/audit",
    response_model=SingleAuditResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Audits"],
    summary="Audit a single voice-agent call transcript and persist idempotently",
)
async def audit_single_call(
    call: CallTranscriptInput,
    repo: AuditRepository = Depends(get_repository),  # noqa: B008
    registry: PolicyRegistry = Depends(get_policy_registry),  # noqa: B008
    semantic_model: SemanticSafetyModel = Depends(get_semantic_model),  # noqa: B008
) -> SingleAuditResponse:
    """Audit one call transcript against its declared policy version and persist to PostgreSQL."""
    policy = registry.get(call.policy_version)
    result = await asyncio.to_thread(
        audit_call,
        call,
        policy,
        semantic_model=semantic_model,
    )
    persisted, created = await repo.save_call_audit(
        result,
        policy,
        idempotency_key=call.effective_idempotency_key,
    )
    return SingleAuditResponse(
        result=persisted,
        created=created,
        idempotency_key=call.effective_idempotency_key,
    )


@router.post(
    "/audit/batch",
    response_model=BatchAuditResult,
    responses={
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Audits"],
    summary="Audit a batch of calls with per-call failure isolation and DB persistence",
)
async def audit_batch_calls(
    batch_request: BatchIngestRequest,
    pipeline: AuditPipeline = Depends(get_pipeline),  # noqa: B008
) -> BatchAuditResult:
    """Process a batch of call transcripts, isolating malformed calls without losing valid ones."""
    return await pipeline.process_batch(batch_request)


@router.get(
    "/audit",
    response_model=PaginatedAuditsResponse,
    responses={503: {"model": ErrorResponse}},
    tags=["Audits"],
    summary="List persisted call audits with pagination and filters",
)
async def list_call_audits(
    decision: Annotated[AuditDecision | None, Query()] = None,
    policy_version: str | None = Query(default=None),
    q: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    repo: AuditRepository = Depends(get_repository),  # noqa: B008
) -> PaginatedAuditsResponse:
    """List persisted call audits from PostgreSQL ordered by audited_at_utc DESC."""
    items, total = await repo.list_call_audits(
        decision=decision,
        policy_version=policy_version,
        q=q,
        limit=limit,
        offset=offset,
    )
    return PaginatedAuditsResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/audit/{call_id}",
    response_model=CallAuditResult,
    responses={
        404: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Audits"],
    summary="Retrieve a persisted call audit result by call_id",
)
async def get_call_audit_result(
    call_id: str,
    policy_version: str | None = Query(default=None),
    repo: AuditRepository = Depends(get_repository),  # noqa: B008
) -> CallAuditResult:
    """Fetch a persisted CallAuditResult with evidences and turn evaluations."""
    result = await repo.get_call_audit(call_id, policy_version=policy_version)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audit record for call_id={call_id!r} not found.",
        )
    return result


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    responses={503: {"model": ErrorResponse}},
    tags=["Telemetry"],
    summary="Retrieve aggregate audit, decision-distribution, failure, and latency metrics",
)
async def get_metrics(
    repo: AuditRepository = Depends(get_repository),  # noqa: B008
) -> MetricsResponse:
    """Return persisted audit distribution and latency telemetry."""
    summary = await repo.get_metrics_summary()
    return MetricsResponse(**summary)


@router.get(
    "/violations",
    responses={503: {"model": ErrorResponse}},
    tags=["Explorer"],
    summary="List persisted violations and escalation signals with optional filters",
)
async def list_persisted_violations(
    policy_version: str | None = Query(default=None),
    severity: Annotated[ViolationSeverity | None, Query()] = None,
    rule_id: str | None = Query(default=None),
    evidence_kind: Annotated[EvidenceKind | None, Query()] = None,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: AuditRepository = Depends(get_repository),  # noqa: B008
) -> list[dict[str, Any]]:
    """Query persisted violation and escalation evidence records."""
    return await repo.list_violations(
        policy_version=policy_version,
        severity=severity,
        rule_id=rule_id,
        evidence_kind=evidence_kind,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/policies",
    responses={503: {"model": ErrorResponse}},
    tags=["Policies"],
    summary="List persisted immutable policy versions",
)
async def list_policies(
    repo: AuditRepository = Depends(get_repository),  # noqa: B008
) -> list[dict[str, Any]]:
    """Return persisted immutable policy snapshots and SHA-256 hashes."""
    return await repo.list_policy_versions()
