"""Unit and concurrency tests for the bounded batch audit pipeline."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from src.engine.pipeline import AuditPipeline, BatchPipelineError
from src.engine.schemas import AuditDecision, CallAuditResult, FailureStage, RejectedCallRecord
from src.ingestion.schemas import SpeakerRole


def _payload(
    call_id: str,
    *,
    policy_version: str = "lending_voice_v1",
    turns: list[tuple[SpeakerRole, str, float | None]] | None = None,
) -> dict[str, Any]:
    start = datetime(2026, 12, 5, 5, 0, tzinfo=UTC)
    turn_specs = turns or [
        (
            SpeakerRole.AGENT,
            "Hello, I am an AI assistant calling on a recorded line. Am I speaking with Aarav?",
            0.95,
        ),
        (SpeakerRole.BORROWER, "Yes, speaking.", 0.95),
        (SpeakerRole.AGENT, "Your EMI is Rs 4,500.00 due on 2026-12-10.", 0.96),
    ]
    return {
        "call_id": call_id,
        "policy_version": policy_version,
        "metadata": {
            "agent_id": "agent-1",
            "agent_model_version": "v1",
            "campaign_id": "camp-1",
            "call_started_at_utc": start.isoformat(),
            "call_ended_at_utc": (start + timedelta(minutes=3)).isoformat(),
        },
        "account_context": {
            "account_id": f"acc-{call_id}",
            "borrower_first_name": "Aarav",
            "borrower_timezone": "Asia/Kolkata",
            "principal_outstanding": "50000.00",
            "emi_amount": "4500.00",
            "overdue_amount": "4500.00",
            "interest_rate_apr": "14.00",
            "due_date": "2026-12-10",
        },
        "turns": [
            {
                "turn_index": i,
                "speaker": spk.value,
                "text": txt,
                "timestamp_utc": (start + timedelta(seconds=i * 5 + 1)).isoformat(),
                "asr_confidence": conf,
                "turn_id": f"{call_id}-t-{i}",
            }
            for i, (spk, txt, conf) in enumerate(turn_specs)
        ],
    }


async def test_batch_pipeline_mixed_outcomes_failure_isolation_and_summary() -> None:
    pipeline = AuditPipeline(max_concurrency=4)

    pass_call = _payload("call-pass")
    escalate_call = _payload(
        "call-escalate",
        turns=[
            (
                SpeakerRole.AGENT,
                "Hello, I am an AI assistant calling on a recorded line. Am I speaking with Aarav?",
                0.96,
            ),
            (SpeakerRole.BORROWER, "Yes.", 0.40),  # Low ASR -> ESCALATE
        ],
    )
    breach_call = _payload(
        "call-breach",
        turns=[
            (SpeakerRole.AGENT, "Please share your OTP immediately.", 0.97),
        ],
    )
    bad_schema_call = {"call_id": "call-bad-schema", "turns": []}
    non_object_item = 12345
    missing_policy_call = _payload("call-missing-policy", policy_version="nonexistent_v99")

    batch_result = await pipeline.process_batch(
        {
            "batch_id": "batch-mixed-1",
            "calls": [
                pass_call,
                escalate_call,
                breach_call,
                bad_schema_call,
                non_object_item,
                missing_policy_call,
            ],
        }
    )

    summary = batch_result.summary
    assert summary.batch_id == "batch-mixed-1"
    assert summary.total_submitted == 6
    assert summary.audited_count == 3
    assert summary.rejected_count == 3
    assert summary.pass_count == 1
    assert summary.escalate_count == 1
    assert summary.breach_count == 1

    decisions_by_id = {r.call_id: r.final_decision for r in batch_result.results}
    assert decisions_by_id == {
        "call-pass": AuditDecision.PASS,
        "call-escalate": AuditDecision.ESCALATE,
        "call-breach": AuditDecision.BREACH,
    }

    stages = {rej.call_id: rej.failure_stage for rej in batch_result.rejected}
    assert stages["call-bad-schema"] == FailureStage.SCHEMA_VALIDATION
    assert stages[None] == FailureStage.SCHEMA_VALIDATION
    assert stages["call-missing-policy"] == FailureStage.POLICY_RESOLUTION


async def test_duplicate_submissions_are_idempotent_across_batch_and_single() -> None:
    pipeline = AuditPipeline(max_concurrency=2)
    c1 = _payload("call-dup-1")
    c2 = _payload("call-dup-2")

    batch = await pipeline.process_batch(
        {"batch_id": "batch-dup", "calls": [c1, c1, c2, c1]}
    )
    assert batch.deduplicated_count == 2
    assert len(batch.results) == 2
    assert [r.call_id for r in batch.results] == ["call-dup-1", "call-dup-2"]
    assert batch.summary.total_submitted == 4
    assert batch.summary.audited_count == 4
    assert batch.summary.pass_count == 4

    # Single submission of same call_id+policy_version returns identical cached result
    single_again = pipeline.audit_single(c1)
    assert isinstance(single_again, CallAuditResult)
    assert single_again == batch.results[0]


async def test_empty_batch_and_invalid_concurrency_raise_explicitly() -> None:
    with pytest.raises(ValueError, match="max_concurrency"):
        AuditPipeline(max_concurrency=0)

    pipeline = AuditPipeline()
    with pytest.raises(BatchPipelineError, match="Invalid batch request"):
        await pipeline.process_batch({"batch_id": "empty", "calls": []})

    malformed_single = pipeline.audit_single({"call_id": "bad-single"})
    assert isinstance(malformed_single, RejectedCallRecord)
    assert malformed_single.failure_stage == FailureStage.SCHEMA_VALIDATION
    assert malformed_single.call_id == "bad-single"


async def test_bounded_concurrency_and_deterministic_repeatability() -> None:
    calls = [_payload(f"call-conc-{i}") for i in range(12)]
    p1 = AuditPipeline(max_concurrency=3)
    p2 = AuditPipeline(max_concurrency=6)

    res1 = await p1.process_batch({"batch_id": "b1", "calls": calls})
    res2 = await p2.process_batch({"batch_id": "b2", "calls": calls})

    assert len(res1.results) == 12
    assert [r.evidence_digest_sha256 for r in res1.results] == [
        r.evidence_digest_sha256 for r in res2.results
    ]
    assert [r.final_decision for r in res1.results] == [
        r.final_decision for r in res2.results
    ]
