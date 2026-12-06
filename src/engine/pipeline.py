"""Bounded concurrent batch audit pipeline with per-call isolation and idempotency."""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

if TYPE_CHECKING:
    from src.persistence.repository import AuditRepository

from src.engine.aggregator import audit_call
from src.engine.schemas import (
    AuditDecision,
    BatchAuditSummary,
    CallAuditResult,
    FailureStage,
    RejectedCallRecord,
)
from src.engine.semantic import SemanticSafetyModel, get_default_semantic_model
from src.ingestion.schemas import BatchIngestRequest, CallTranscriptInput
from src.policies.loader import PolicyLoadError, PolicyRegistry


class BatchPipelineError(ValueError):
    """Raised when a batch request envelope itself is invalid or empty."""


class BatchAuditResult(BaseModel):
    """Complete output of a batch audit execution including isolated failures."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: BatchAuditSummary
    results: list[CallAuditResult] = Field(default_factory=list)
    rejected: list[RejectedCallRecord] = Field(default_factory=list)
    deduplicated_count: int = Field(default=0, ge=0)


class AuditPipeline:
    """Bounded-concurrency call audit pipeline with idempotency and failure isolation."""

    def __init__(
        self,
        *,
        policy_registry: PolicyRegistry | None = None,
        semantic_model: SemanticSafetyModel | None = None,
        repository: AuditRepository | None = None,
        max_concurrency: int = 8,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1.")
        self._registry = policy_registry or PolicyRegistry()
        self._semantic_model = semantic_model or get_default_semantic_model()
        self._repository = repository
        self._max_concurrency = max_concurrency
        self._idempotency_store: dict[str, CallAuditResult] = {}

    @property
    def max_concurrency(self) -> int:
        """Configured bounded concurrency limit."""
        return self._max_concurrency

    def _audit_validated_call(
        self,
        call: CallTranscriptInput,
        *,
        batch_id: str | None = None,
    ) -> CallAuditResult | RejectedCallRecord:
        try:
            policy = self._registry.get(call.policy_version)
        except PolicyLoadError as exc:
            return RejectedCallRecord(
                batch_id=batch_id,
                call_id=call.call_id,
                failure_stage=FailureStage.POLICY_RESOLUTION,
                error_code="POLICY_LOAD_FAILED",
                error_message=str(exc)[:2000],
                rejected_at_utc=datetime.now(UTC),
            )

        try:
            return audit_call(
                call,
                policy,
                semantic_model=self._semantic_model,
            )
        except Exception as exc:
            return RejectedCallRecord(
                batch_id=batch_id,
                call_id=call.call_id,
                failure_stage=FailureStage.ENGINE_EXECUTION,
                error_code=type(exc).__name__.upper()[:64],
                error_message=str(exc)[:2000],
                rejected_at_utc=datetime.now(UTC),
            )

    def audit_single(
        self,
        payload: dict[str, Any] | CallTranscriptInput,
        *,
        batch_id: str | None = None,
    ) -> CallAuditResult | RejectedCallRecord:
        """Validate, idempotently resolve, and audit one call with full error isolation."""
        if isinstance(payload, CallTranscriptInput):
            call = payload
        else:
            raw_call_id = (
                payload.get("call_id").strip()
                if isinstance(payload, dict)
                and isinstance(payload.get("call_id"), str)
                and payload.get("call_id").strip()
                else None
            )
            try:
                call = CallTranscriptInput.model_validate(payload)
            except ValidationError as exc:
                return RejectedCallRecord(
                    batch_id=batch_id,
                    call_id=raw_call_id,
                    failure_stage=FailureStage.SCHEMA_VALIDATION,
                    error_code="SCHEMA_VALIDATION_FAILED",
                    error_message=str(exc)[:2000],
                    rejected_at_utc=datetime.now(UTC),
                )

        idem_key = call.effective_idempotency_key
        if idem_key in self._idempotency_store:
            return self._idempotency_store[idem_key]

        outcome = self._audit_validated_call(call, batch_id=batch_id)
        if isinstance(outcome, CallAuditResult):
            self._idempotency_store[idem_key] = outcome
        return outcome

    async def process_batch(
        self,
        request: BatchIngestRequest | dict[str, Any],
    ) -> BatchAuditResult:
        """Process a batch with per-call isolation, idempotency, and bounded concurrency."""
        t0 = time.perf_counter()

        if isinstance(request, BatchIngestRequest):
            batch_req = request
        else:
            try:
                batch_req = BatchIngestRequest.model_validate(request)
            except ValidationError as exc:
                raise BatchPipelineError(f"Invalid batch request envelope: {exc}") from exc

        batch_id = batch_req.batch_id or f"batch-{uuid.uuid4().hex[:12]}"
        partitioned = batch_req.partition_calls()

        rejected: list[RejectedCallRecord] = [
            RejectedCallRecord(
                batch_id=batch_id,
                call_id=item.call_id,
                failure_stage=FailureStage.SCHEMA_VALIDATION,
                error_code=item.error_code,
                error_message=item.error_message,
                rejected_at_utc=datetime.now(UTC),
            )
            for item in partitioned.rejected_items
        ]

        # Deduplicate valid calls by effective_idempotency_key while preserving order
        unique_to_evaluate: dict[str, CallTranscriptInput] = {}
        call_keys_in_order: list[str] = []
        dedup_count = 0

        for call in partitioned.valid_calls:
            idem_key = call.effective_idempotency_key
            call_keys_in_order.append(idem_key)
            if idem_key in self._idempotency_store or idem_key in unique_to_evaluate:
                dedup_count += 1
                continue
            unique_to_evaluate[idem_key] = call

        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def _run_one(
            key: str,
            call_obj: CallTranscriptInput,
        ) -> tuple[str, CallAuditResult | RejectedCallRecord]:
            async with semaphore:
                outcome = await asyncio.to_thread(
                    self._audit_validated_call,
                    call_obj,
                    batch_id=batch_id,
                )
                return key, outcome

        tasks = [_run_one(k, c) for k, c in unique_to_evaluate.items()]
        evaluated_outcomes = await asyncio.gather(*tasks)

        new_results_by_key: dict[str, CallAuditResult] = {}
        failed_keys: set[str] = set()
        for key, outcome in evaluated_outcomes:
            if isinstance(outcome, CallAuditResult):
                self._idempotency_store[key] = outcome
                new_results_by_key[key] = outcome
            else:
                failed_keys.add(key)
                rejected.append(outcome)

        # Preserve unique CallAuditResult list in deterministic first-seen order
        unique_results: list[CallAuditResult] = []
        emitted_keys: set[str] = set()
        pass_count = 0
        escalate_count = 0
        breach_count = 0

        for key in call_keys_in_order:
            if key in failed_keys:
                # Duplicate submissions of a call that failed policy/engine resolution
                # are not counted as audited.
                if key not in emitted_keys:
                    emitted_keys.add(key)
                else:
                    rejected.append(
                        RejectedCallRecord(
                            batch_id=batch_id,
                            call_id=key.split(":", 1)[0],
                            failure_stage=FailureStage.ENGINE_EXECUTION,
                            error_code="DUPLICATE_OF_FAILED_CALL",
                            error_message="Duplicate submission of a failed call.",
                            rejected_at_utc=datetime.now(UTC),
                        )
                    )
                continue

            result = self._idempotency_store.get(key) or new_results_by_key.get(key)
            if result is None:
                continue

            if key not in emitted_keys:
                emitted_keys.add(key)
                unique_results.append(result)

            if result.final_decision == AuditDecision.PASS:
                pass_count += 1
            elif result.final_decision == AuditDecision.ESCALATE:
                escalate_count += 1
            elif result.final_decision == AuditDecision.BREACH:
                breach_count += 1

        total_duration_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
        audited_count = pass_count + escalate_count + breach_count
        total_submitted = audited_count + len(rejected)
        throughput = (total_submitted / total_duration_ms) * 1000.0

        summary = BatchAuditSummary(
            batch_id=batch_id,
            total_submitted=total_submitted,
            audited_count=audited_count,
            rejected_count=len(rejected),
            pass_count=pass_count,
            escalate_count=escalate_count,
            breach_count=breach_count,
            total_duration_ms=round(total_duration_ms, 3),
            throughput_calls_per_sec=round(throughput, 2),
        )

        batch_result = BatchAuditResult(
            summary=summary,
            results=unique_results,
            rejected=rejected,
            deduplicated_count=dedup_count,
        )

        if self._repository is not None:
            policies_by_version = {
                res.policy_version: self._registry.get(res.policy_version)
                for res in unique_results
            }
            idempotency_keys_by_call = {
                (call.call_id, call.policy_version): call.effective_idempotency_key
                for call in partitioned.valid_calls
            }
            return await self._repository.save_batch_run(
                batch_result,
                policies_by_version,
                idempotency_keys_by_call=idempotency_keys_by_call,
            )

        return batch_result
