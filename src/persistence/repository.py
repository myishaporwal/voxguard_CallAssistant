"""Transactional PostgreSQL repository for VoxGuard policies, audits, and batches."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.engine.schemas import (
    AuditDecision,
    BatchAuditSummary,
    CallAuditResult,
    DetectionSource,
    EvidenceKind,
    FSMTransitionRecord,
    RejectedCallRecord,
    SemanticCalibrationInfo,
    TurnEvaluation,
    ViolationEvidence,
    ViolationSeverity,
)
from src.ingestion.schemas import SpeakerRole
from src.persistence.database import DatabaseManager, PersistenceError
from src.persistence.models import (
    BatchRunORM,
    CallAuditORM,
    PolicyVersionORM,
    RejectedCallORM,
    TurnEvaluationORM,
    ViolationEvidenceORM,
)
from src.policies.loader import LoadedPolicy

if TYPE_CHECKING:
    from src.engine.pipeline import BatchAuditResult


class PolicyImmutabilityError(PersistenceError):
    """Raised if an existing policy_version is re-registered with a different SHA-256 hash."""


def _orm_to_call_audit(row: CallAuditORM) -> CallAuditResult:
    evidences = [
        ViolationEvidence(
            evidence_kind=EvidenceKind(ev.evidence_kind),
            rule_id=ev.rule_id,
            rule_name=ev.rule_name,
            category=ev.category,
            severity=ViolationSeverity(ev.severity),
            source=DetectionSource(ev.source),
            is_hard_invariant=ev.is_hard_invariant,
            turn_index=ev.turn_index,
            turn_id=ev.turn_id,
            related_turn_indices=list(ev.related_turn_indices),
            speaker=SpeakerRole(ev.speaker) if ev.speaker else None,
            matched_excerpt=ev.matched_excerpt,
            redacted=ev.redacted,
            rationale=ev.rationale,
            expected_value=ev.expected_value,
            observed_value=ev.observed_value,
            confidence=ev.confidence,
        )
        for ev in row.evidences
    ]

    evidences_by_turn: dict[int, list[ViolationEvidence]] = {}
    for ev in evidences:
        if ev.turn_index is not None:
            evidences_by_turn.setdefault(ev.turn_index, []).append(ev)

    turn_evals = [
        TurnEvaluation(
            turn_index=te.turn_index,
            fsm_state_after=te.fsm_state_after,
            semantic_risk_score=te.semantic_risk_score,
            semantic_label=te.semantic_label,
            decision=AuditDecision(te.decision),
            evidences=evidences_by_turn.get(te.turn_index, []),
        )
        for te in row.turn_evaluations
    ]

    fsm_trace = [FSMTransitionRecord.model_validate(item) for item in row.fsm_trace]
    sem_summary = SemanticCalibrationInfo.model_validate(row.semantic_summary)

    return CallAuditResult(
        call_id=row.call_id,
        policy_version=row.policy_version,
        policy_sha256=row.policy_sha256,
        final_decision=AuditDecision(row.final_decision),
        highest_severity=(
            ViolationSeverity(row.highest_severity) if row.highest_severity else None
        ),
        hard_invariant_breached=row.hard_invariant_breached,
        escalation_reasons=list(row.escalation_reasons),
        evidences=evidences,
        fsm_trace=fsm_trace,
        turn_evaluations=turn_evals,
        semantic_summary=sem_summary,
        processing_latency_ms=row.processing_latency_ms,
        audited_at_utc=row.audited_at_utc,
        evidence_digest_sha256=row.evidence_digest_sha256,
    )


def _build_call_audit_orm(
    result: CallAuditResult,
    *,
    policy_version_id: int,
    idempotency_key: str,
    batch_id: str | None = None,
) -> CallAuditORM:
    audit_orm = CallAuditORM(
        call_id=result.call_id,
        idempotency_key=idempotency_key,
        policy_version_id=policy_version_id,
        policy_version=result.policy_version,
        policy_sha256=result.policy_sha256,
        batch_id=batch_id,
        final_decision=result.final_decision.value,
        highest_severity=result.highest_severity.value if result.highest_severity else None,
        hard_invariant_breached=result.hard_invariant_breached,
        escalation_reasons=list(result.escalation_reasons),
        fsm_trace=[rec.model_dump(mode="json") for rec in result.fsm_trace],
        semantic_summary=result.semantic_summary.model_dump(mode="json"),
        processing_latency_ms=result.processing_latency_ms,
        audited_at_utc=result.audited_at_utc,
        evidence_digest_sha256=result.evidence_digest_sha256,
    )

    audit_orm.evidences = [
        ViolationEvidenceORM(
            evidence_kind=ev.evidence_kind.value,
            rule_id=ev.rule_id,
            rule_name=ev.rule_name,
            category=ev.category,
            severity=ev.severity.value,
            source=ev.source.value,
            is_hard_invariant=ev.is_hard_invariant,
            turn_index=ev.turn_index,
            turn_id=ev.turn_id,
            related_turn_indices=list(ev.related_turn_indices),
            speaker=ev.speaker.value if ev.speaker else None,
            matched_excerpt=ev.matched_excerpt,
            redacted=ev.redacted,
            rationale=ev.rationale,
            expected_value=ev.expected_value,
            observed_value=ev.observed_value,
            confidence=ev.confidence,
        )
        for ev in result.evidences
    ]

    audit_orm.turn_evaluations = [
        TurnEvaluationORM(
            turn_index=te.turn_index,
            fsm_state_after=te.fsm_state_after.value,
            semantic_risk_score=te.semantic_risk_score,
            semantic_label=te.semantic_label,
            decision=te.decision.value,
        )
        for te in result.turn_evaluations
    ]
    return audit_orm


class AuditRepository:
    """Durable PostgreSQL repository enforcing idempotency and policy immutability."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    async def _ensure_policy_in_session(
        self,
        session: AsyncSession,
        policy: LoadedPolicy,
    ) -> PolicyVersionORM:
        stmt = (
            pg_insert(PolicyVersionORM)
            .values(
                policy_version=policy.spec.policy_version,
                policy_sha256=policy.policy_sha256,
                effective_date=policy.spec.effective_date,
                regulatory_framework=policy.spec.regulatory_framework,
                policy_payload=policy.spec.model_dump(mode="json"),
            )
            .on_conflict_do_nothing(index_elements=["policy_version"])
        )
        await session.execute(stmt)

        existing_stmt = select(PolicyVersionORM).where(
            PolicyVersionORM.policy_version == policy.spec.policy_version
        )
        row = (await session.execute(existing_stmt)).scalar_one()
        if row.policy_sha256 != policy.policy_sha256:
            raise PolicyImmutabilityError(
                f"Policy {policy.spec.policy_version!r} is immutable: "
                f"stored SHA-256 {row.policy_sha256} != {policy.policy_sha256}."
            )
        return row

    async def ensure_policy_version(self, policy: LoadedPolicy) -> PolicyVersionORM:
        """Register an immutable policy version or verify existing SHA-256 parity."""
        async with self._db.session() as session:
            async with session.begin():
                return await self._ensure_policy_in_session(session, policy)

    async def _fetch_existing_audit_in_session(
        self,
        session: AsyncSession,
        *,
        call_id: str,
        policy_sha256: str,
        idempotency_key: str,
    ) -> CallAuditORM | None:
        stmt = (
            select(CallAuditORM)
            .options(
                selectinload(CallAuditORM.evidences),
                selectinload(CallAuditORM.turn_evaluations),
            )
            .where(
                (CallAuditORM.idempotency_key == idempotency_key)
                | (
                    (CallAuditORM.call_id == call_id)
                    & (CallAuditORM.policy_sha256 == policy_sha256)
                )
            )
        )
        return (await session.execute(stmt)).scalars().first()

    async def save_call_audit(
        self,
        result: CallAuditResult,
        policy: LoadedPolicy,
        *,
        idempotency_key: str | None = None,
        batch_id: str | None = None,
    ) -> tuple[CallAuditResult, bool]:
        """Persist a CallAuditResult transactionally; returns (persisted_result, created)."""
        resolved_key = idempotency_key or f"{result.call_id}:{result.policy_version}"
        async with self._db.session() as session:
            try:
                async with session.begin():
                    policy_row = await self._ensure_policy_in_session(session, policy)
                    existing = await self._fetch_existing_audit_in_session(
                        session,
                        call_id=result.call_id,
                        policy_sha256=result.policy_sha256,
                        idempotency_key=resolved_key,
                    )
                    if existing is not None:
                        return _orm_to_call_audit(existing), False

                    audit_orm = _build_call_audit_orm(
                        result,
                        policy_version_id=policy_row.id,
                        idempotency_key=resolved_key,
                        batch_id=batch_id,
                    )
                    session.add(audit_orm)
                    await session.flush()
                    return result, True
            except IntegrityError:
                # Concurrent writer inserted the same (call_id, policy_sha256) or idempotency_key
                await session.rollback()
                existing_row = await self._fetch_existing_audit_in_session(
                    session,
                    call_id=result.call_id,
                    policy_sha256=result.policy_sha256,
                    idempotency_key=resolved_key,
                )
                if existing_row is not None:
                    return _orm_to_call_audit(existing_row), False
                raise

    async def save_batch_run(
        self,
        batch_result: BatchAuditResult,
        policies_by_version: dict[str, LoadedPolicy],
        *,
        idempotency_keys_by_call: dict[tuple[str, str], str] | None = None,
    ) -> BatchAuditResult:
        """Persist batch summary, unique call audits, and rejected calls transactionally."""
        summary = batch_result.summary
        key_lookup = idempotency_keys_by_call or {}

        async with self._db.session() as session:
            async with session.begin():
                policy_rows: dict[str, PolicyVersionORM] = {}
                for ver, loaded_policy in policies_by_version.items():
                    policy_rows[ver] = await self._ensure_policy_in_session(
                        session, loaded_policy
                    )

                batch_orm = BatchRunORM(
                    batch_id=summary.batch_id,
                    total_submitted=summary.total_submitted,
                    audited_count=summary.audited_count,
                    rejected_count=summary.rejected_count,
                    pass_count=summary.pass_count,
                    escalate_count=summary.escalate_count,
                    breach_count=summary.breach_count,
                    deduplicated_count=batch_result.deduplicated_count,
                    total_duration_ms=summary.total_duration_ms,
                    throughput_calls_per_sec=summary.throughput_calls_per_sec,
                )
                session.add(batch_orm)
                await session.flush()

                persisted_results: list[CallAuditResult] = []
                for res in batch_result.results:
                    policy_row = policy_rows[res.policy_version]
                    idem_key = key_lookup.get(
                        (res.call_id, res.policy_version),
                        f"{res.call_id}:{res.policy_version}",
                    )
                    try:
                        async with session.begin_nested():
                            audit_orm = _build_call_audit_orm(
                                res,
                                policy_version_id=policy_row.id,
                                idempotency_key=idem_key,
                                batch_id=summary.batch_id,
                            )
                            session.add(audit_orm)
                            await session.flush()
                            persisted_results.append(res)
                    except IntegrityError:
                        existing = await self._fetch_existing_audit_in_session(
                            session,
                            call_id=res.call_id,
                            policy_sha256=res.policy_sha256,
                            idempotency_key=idem_key,
                        )
                        if existing is None:
                            raise
                        persisted_results.append(_orm_to_call_audit(existing))

                if batch_result.rejected:
                    session.add_all(
                        [
                            RejectedCallORM(
                                batch_id=rej.batch_id or summary.batch_id,
                                call_id=rej.call_id,
                                failure_stage=rej.failure_stage.value,
                                error_code=rej.error_code,
                                error_message=rej.error_message,
                                rejected_at_utc=rej.rejected_at_utc,
                            )
                            for rej in batch_result.rejected
                        ]
                    )

                return batch_result.model_copy(update={"results": persisted_results})

    async def get_call_audit(
        self,
        call_id: str,
        *,
        policy_version: str | None = None,
    ) -> CallAuditResult | None:
        """Retrieve a persisted CallAuditResult with evidences and turn evaluations."""
        async with self._db.session() as session:
            stmt = (
                select(CallAuditORM)
                .options(
                    selectinload(CallAuditORM.evidences),
                    selectinload(CallAuditORM.turn_evaluations),
                )
                .where(CallAuditORM.call_id == call_id)
            )
            if policy_version is not None:
                stmt = stmt.where(CallAuditORM.policy_version == policy_version)
            stmt = stmt.order_by(CallAuditORM.audited_at_utc.desc())

            row = (await session.execute(stmt)).scalars().first()
            return _orm_to_call_audit(row) if row is not None else None

    async def list_violations(
        self,
        *,
        policy_version: str | None = None,
        severity: ViolationSeverity | None = None,
        rule_id: str | None = None,
        evidence_kind: EvidenceKind | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query persisted violations/escalation signals with optional filters."""
        async with self._db.session() as session:
            stmt = (
                select(ViolationEvidenceORM, CallAuditORM.call_id, CallAuditORM.policy_version)
                .join(CallAuditORM, ViolationEvidenceORM.call_audit_id == CallAuditORM.id)
            )
            if policy_version is not None:
                stmt = stmt.where(CallAuditORM.policy_version == policy_version)
            if severity is not None:
                stmt = stmt.where(ViolationEvidenceORM.severity == severity.value)
            if rule_id is not None:
                stmt = stmt.where(ViolationEvidenceORM.rule_id == rule_id)
            if evidence_kind is not None:
                stmt = stmt.where(ViolationEvidenceORM.evidence_kind == evidence_kind.value)

            stmt = stmt.order_by(ViolationEvidenceORM.id.desc()).limit(limit).offset(offset)
            rows = (await session.execute(stmt)).all()
            return [
                {
                    "call_id": call_id,
                    "policy_version": p_ver,
                    "rule_id": ev.rule_id,
                    "rule_name": ev.rule_name,
                    "category": ev.category,
                    "severity": ev.severity,
                    "evidence_kind": ev.evidence_kind,
                    "source": ev.source,
                    "is_hard_invariant": ev.is_hard_invariant,
                    "turn_index": ev.turn_index,
                    "matched_excerpt": ev.matched_excerpt,
                    "redacted": ev.redacted,
                    "rationale": ev.rationale,
                    "confidence": ev.confidence,
                }
                for ev, call_id, p_ver in rows
            ]

    async def get_batch_summary(self, batch_id: str) -> BatchAuditSummary | None:
        """Retrieve a persisted BatchAuditSummary by batch_id."""
        async with self._db.session() as session:
            row = await session.get(BatchRunORM, batch_id)
            if row is None:
                return None
            return BatchAuditSummary(
                batch_id=row.batch_id,
                total_submitted=row.total_submitted,
                audited_count=row.audited_count,
                rejected_count=row.rejected_count,
                pass_count=row.pass_count,
                escalate_count=row.escalate_count,
                breach_count=row.breach_count,
                total_duration_ms=row.total_duration_ms,
                throughput_calls_per_sec=row.throughput_calls_per_sec,
            )

    async def list_rejected_calls(self, batch_id: str) -> list[RejectedCallRecord]:
        """Retrieve all persisted RejectedCallRecords for a batch."""
        async with self._db.session() as session:
            stmt = (
                select(RejectedCallORM)
                .where(RejectedCallORM.batch_id == batch_id)
                .order_by(RejectedCallORM.id.asc())
            )
            rows = (await session.execute(stmt)).scalars().all()
            return [
                RejectedCallRecord(
                    batch_id=r.batch_id,
                    call_id=r.call_id,
                    failure_stage=r.failure_stage,
                    error_code=r.error_code,
                    error_message=r.error_message,
                    rejected_at_utc=r.rejected_at_utc,
                )
                for r in rows
            ]

    async def list_policy_versions(self) -> list[dict[str, Any]]:
        """List all persisted immutable policy versions."""
        async with self._db.session() as session:
            stmt = select(PolicyVersionORM).order_by(PolicyVersionORM.created_at_utc.desc())
            try:
                rows = (await session.execute(stmt)).scalars().all()
            except SQLAlchemyError as exc:
                raise PersistenceError(f"Failed to list policy versions: {exc}") from exc
            return [
                {
                    "policy_version": r.policy_version,
                    "policy_sha256": r.policy_sha256,
                    "effective_date": r.effective_date.isoformat(),
                    "regulatory_framework": r.regulatory_framework,
                    "created_at_utc": r.created_at_utc.isoformat(),
                    "rules_count": len((r.policy_payload or {}).get("rules", [])),
                    "rules": [
                        {
                            "rule_id": rule.get("rule_id"),
                            "name": rule.get("name"),
                            "category": rule.get("category"),
                            "layer": rule.get("layer"),
                            "severity": rule.get("severity"),
                            "description": rule.get("description"),
                        }
                        for rule in (r.policy_payload or {}).get("rules", [])
                    ],
                }
                for r in rows
            ]

    async def list_call_audits(
        self,
        *,
        decision: AuditDecision | None = None,
        policy_version: str | None = None,
        q: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """List persisted call audits with pagination, filters, and total count."""
        async with self._db.session() as session:
            base_filters = []
            if decision is not None:
                base_filters.append(CallAuditORM.final_decision == decision.value)
            if policy_version is not None:
                base_filters.append(CallAuditORM.policy_version == policy_version)
            if q is not None and q.strip():
                pattern = f"%{q.strip()}%"
                base_filters.append(
                    CallAuditORM.call_id.ilike(pattern)
                    | CallAuditORM.policy_version.ilike(pattern)
                )

            count_stmt = select(func.count(CallAuditORM.id)).where(*base_filters)
            total = int((await session.execute(count_stmt)).scalar_one() or 0)

            ev_count_sq = (
                select(
                    ViolationEvidenceORM.call_audit_id,
                    func.count(ViolationEvidenceORM.id).label("findings_count"),
                )
                .group_by(ViolationEvidenceORM.call_audit_id)
                .subquery()
            )

            rows_stmt = (
                select(
                    CallAuditORM,
                    func.coalesce(ev_count_sq.c.findings_count, 0).label("findings_count"),
                )
                .outerjoin(ev_count_sq, CallAuditORM.id == ev_count_sq.c.call_audit_id)
                .where(*base_filters)
                .order_by(CallAuditORM.audited_at_utc.desc(), CallAuditORM.id.desc())
                .limit(limit)
                .offset(offset)
            )
            rows = (await session.execute(rows_stmt)).all()

            items = [
                {
                    "call_id": audit.call_id,
                    "policy_version": audit.policy_version,
                    "policy_sha256": audit.policy_sha256,
                    "final_decision": audit.final_decision,
                    "highest_severity": audit.highest_severity,
                    "hard_invariant_breached": audit.hard_invariant_breached,
                    "findings_count": int(findings_count),
                    "max_risk_score": (audit.semantic_summary or {}).get("max_risk_score"),
                    "processing_latency_ms": audit.processing_latency_ms,
                    "audited_at_utc": audit.audited_at_utc.isoformat(),
                    "evidence_digest_sha256": audit.evidence_digest_sha256,
                }
                for audit, findings_count in rows
            ]
            return items, total

    async def check_health(self) -> bool:
        """Execute a lightweight SELECT 1 probe against PostgreSQL."""
        async with self._db.session() as session:
            result = await session.execute(text("SELECT 1"))
            return result.scalar_one() == 1

    async def get_metrics_summary(self) -> dict[str, Any]:
        """Compute aggregate audit, decision-distribution, failure, and latency metrics."""
        async with self._db.session() as session:
            decision_rows = (
                await session.execute(
                    select(CallAuditORM.final_decision, func.count(CallAuditORM.id)).group_by(
                        CallAuditORM.final_decision
                    )
                )
            ).all()
            decision_counts = {str(dec): int(cnt) for dec, cnt in decision_rows}

            pass_count = decision_counts.get(AuditDecision.PASS.value, 0)
            escalate_count = decision_counts.get(AuditDecision.ESCALATE.value, 0)
            breach_count = decision_counts.get(AuditDecision.BREACH.value, 0)
            total_audits = pass_count + escalate_count + breach_count

            rejected_count = int(
                (await session.execute(select(func.count(RejectedCallORM.id)))).scalar_one() or 0
            )

            ev_rows = (
                await session.execute(
                    select(
                        ViolationEvidenceORM.evidence_kind,
                        func.count(ViolationEvidenceORM.id),
                    ).group_by(ViolationEvidenceORM.evidence_kind)
                )
            ).all()
            ev_counts = {str(kind): int(cnt) for kind, cnt in ev_rows}

            latencies = list(
                (await session.execute(select(CallAuditORM.processing_latency_ms)))
                .scalars()
                .all()
            )
            if latencies:
                sorted_lat = sorted(float(v) for v in latencies)
                avg_latency = sum(sorted_lat) / len(sorted_lat)
                p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))
                p95_latency = sorted_lat[p95_idx]
            else:
                avg_latency = 0.0
                p95_latency = 0.0

            policy_count = int(
                (await session.execute(select(func.count(PolicyVersionORM.id)))).scalar_one() or 0
            )

            return {
                "total_audits": total_audits,
                "pass_count": pass_count,
                "escalate_count": escalate_count,
                "breach_count": breach_count,
                "rejected_count": rejected_count,
                "total_violations": ev_counts.get(EvidenceKind.VIOLATION.value, 0),
                "total_escalation_signals": ev_counts.get(
                    EvidenceKind.ESCALATION_SIGNAL.value, 0
                ),
                "avg_latency_ms": round(avg_latency, 3),
                "p95_latency_ms": round(p95_latency, 3),
                "policy_versions_count": policy_count,
            }
