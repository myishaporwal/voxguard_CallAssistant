"""Invariant tests verifying 1,000-concurrent-submission idempotency in AuditPipeline."""

from __future__ import annotations

import asyncio

from src.engine.pipeline import AuditPipeline
from src.engine.schemas import AuditDecision
from tests.unit.test_pipeline import _payload


async def test_pipeline_1000_concurrent_duplicate_submissions_produce_single_result() -> None:
    pipeline = AuditPipeline(max_concurrency=16)
    call_payload = _payload("concurrent-1000-call")

    batch = await pipeline.process_batch(
        {
            "batch_id": "batch-concurrent-1000",
            "calls": [call_payload for _ in range(1000)],
        }
    )

    assert batch.summary.total_submitted == 1000
    assert batch.summary.audited_count == 1000
    assert batch.summary.rejected_count == 0
    assert batch.summary.pass_count == 1000
    assert batch.deduplicated_count == 999
    assert len(batch.results) == 1
    assert batch.results[0].call_id == "concurrent-1000-call"
    assert batch.results[0].final_decision == AuditDecision.PASS

    # Concurrent audit_single calls also return identical digest
    singles = await asyncio.gather(
        *[asyncio.to_thread(pipeline.audit_single, call_payload) for _ in range(50)]
    )
    digests = {res.evidence_digest_sha256 for res in singles}  # type: ignore[union-attr]
    assert len(digests) == 1
