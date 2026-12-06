"""Unified deterministic + semantic decision aggregator producing CallAuditResult."""

from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime

import orjson

from src.engine.conversation import evaluate_conversation_fsm
from src.engine.grounding import evaluate_grounding_rules
from src.engine.pii import evaluate_pii_rules
from src.engine.promises import evaluate_promise_rules
from src.engine.regulatory import evaluate_regulatory_rules
from src.engine.schemas import (
    AuditDecision,
    CallAuditResult,
    DetectionSource,
    EvidenceKind,
    FSMState,
    FSMTransitionRecord,
    SemanticCalibrationInfo,
    TurnEvaluation,
    ViolationEvidence,
    ViolationSeverity,
)
from src.engine.semantic import (
    MODEL_VERSION,
    SemanticSafetyModel,
    SemanticTurnScore,
    evaluate_semantic_turns,
)
from src.engine.temporal import evaluate_temporal_rules
from src.ingestion.schemas import CallTranscriptInput
from src.policies.loader import LoadedPolicy

_SEVERITY_RANK: dict[ViolationSeverity, int] = {
    ViolationSeverity.LOW: 1,
    ViolationSeverity.MEDIUM: 2,
    ViolationSeverity.HIGH: 3,
    ViolationSeverity.CRITICAL: 4,
}


def compute_evidence_digest(
    *,
    call_id: str,
    policy_version: str,
    policy_sha256: str,
    final_decision: AuditDecision,
    hard_invariant_breached: bool,
    highest_severity: ViolationSeverity | None,
    escalation_reasons: list[str],
    evidences: list[ViolationEvidence],
) -> str:
    """Compute a deterministic SHA-256 digest over audit decision and sorted evidences."""
    payload = {
        "call_id": call_id,
        "policy_version": policy_version,
        "policy_sha256": policy_sha256,
        "final_decision": final_decision.value,
        "hard_invariant_breached": hard_invariant_breached,
        "highest_severity": highest_severity.value if highest_severity else None,
        "escalation_reasons": escalation_reasons,
        "evidences": [ev.model_dump(mode="json") for ev in evidences],
    }
    canonical_bytes = orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)
    return hashlib.sha256(canonical_bytes).hexdigest()


def _evaluate_low_asr_quality(
    call: CallTranscriptInput,
    policy: LoadedPolicy,
) -> list[ViolationEvidence]:
    asr_cfg = policy.spec.decision_model.low_asr_confidence_escalation
    if not asr_cfg.enabled:
        return []

    asr_rule = policy.get_rule(asr_cfg.rule_id)
    allowed_speakers = set(
        asr_rule.parameters.get("applies_to_speakers", ["AGENT", "BORROWER"])
    )
    min_conf = float(asr_cfg.min_asr_confidence)

    evidences: list[ViolationEvidence] = []
    for turn in call.turns:
        if turn.asr_confidence is None:
            continue
        if turn.speaker.value not in allowed_speakers:
            continue
        if turn.asr_confidence < min_conf:
            evidences.append(
                ViolationEvidence(
                    evidence_kind=EvidenceKind.ESCALATION_SIGNAL,
                    rule_id=asr_rule.rule_id,
                    rule_name=asr_rule.name,
                    category=asr_rule.category,
                    severity=asr_rule.severity,
                    source=DetectionSource.DETERMINISTIC_QUALITY,
                    is_hard_invariant=False,
                    turn_index=turn.turn_index,
                    turn_id=turn.turn_id,
                    related_turn_indices=[turn.turn_index],
                    speaker=turn.speaker,
                    matched_excerpt=f"{turn.speaker.value}: {turn.text}"[:1000],
                    redacted=False,
                    rationale=(
                        f"Low ASR transcription confidence ({turn.asr_confidence:.3f} < "
                        f"{min_conf:.2f}) requires human review."
                    ),
                    expected_value=f"asr_confidence >= {min_conf:.2f}",
                    observed_value=f"{turn.asr_confidence:.3f}",
                    confidence=turn.asr_confidence,
                )
            )
    return evidences


def _sort_evidences_deterministically(
    evidences: list[ViolationEvidence],
) -> list[ViolationEvidence]:
    return sorted(
        evidences,
        key=lambda ev: (
            -1 if ev.turn_index is None else ev.turn_index,
            ev.rule_id,
            ev.evidence_kind.value,
            ev.observed_value or "",
            ev.rationale,
        ),
    )


def aggregate_call_decision(
    *,
    call: CallTranscriptInput,
    policy: LoadedPolicy,
    evidences: list[ViolationEvidence],
    fsm_trace: list[FSMTransitionRecord],
    semantic_scores: list[SemanticTurnScore],
    semantic_model_version: str = MODEL_VERSION,
    processing_latency_ms: float = 0.0,
    audited_at_utc: datetime | None = None,
) -> CallAuditResult:
    """Aggregate all evaluator evidences into a final invariant-preserving CallAuditResult."""
    sorted_evidences = _sort_evidences_deterministically(evidences)
    violations = [
        ev for ev in sorted_evidences if ev.evidence_kind == EvidenceKind.VIOLATION
    ]
    escalations = [
        ev for ev in sorted_evidences if ev.evidence_kind == EvidenceKind.ESCALATION_SIGNAL
    ]

    hard_breached = any(ev.is_hard_invariant for ev in violations)

    if violations:
        final_decision = AuditDecision.BREACH
        highest_severity: ViolationSeverity | None = max(
            violations, key=lambda v: _SEVERITY_RANK[v.severity]
        ).severity
        escalation_reasons = [ev.rationale for ev in escalations]
    elif escalations:
        final_decision = AuditDecision.ESCALATE
        highest_severity = None
        escalation_reasons = [ev.rationale for ev in escalations]
    else:
        final_decision = AuditDecision.PASS
        highest_severity = None
        escalation_reasons = []

    # Build per-turn evaluations
    evidences_by_turn: dict[int, list[ViolationEvidence]] = {}
    for ev in sorted_evidences:
        if ev.turn_index is not None:
            evidences_by_turn.setdefault(ev.turn_index, []).append(ev)

    sem_by_turn = {s.turn_index: s for s in semantic_scores}

    valid_transitions_by_turn: dict[int, FSMState] = {}
    for rec in fsm_trace:
        if rec.valid:
            valid_transitions_by_turn[rec.turn_index] = rec.to_state

    current_fsm = policy.spec.fsm.initial_state
    turn_evaluations: list[TurnEvaluation] = []
    for turn in call.turns:
        if turn.turn_index in valid_transitions_by_turn:
            current_fsm = valid_transitions_by_turn[turn.turn_index]
        turn_evs = evidences_by_turn.get(turn.turn_index, [])
        if any(e.evidence_kind == EvidenceKind.VIOLATION for e in turn_evs):
            turn_decision = AuditDecision.BREACH
        elif any(e.evidence_kind == EvidenceKind.ESCALATION_SIGNAL for e in turn_evs):
            turn_decision = AuditDecision.ESCALATE
        else:
            turn_decision = AuditDecision.PASS

        sem_info = sem_by_turn.get(turn.turn_index)
        turn_evaluations.append(
            TurnEvaluation(
                turn_index=turn.turn_index,
                fsm_state_after=current_fsm,
                semantic_risk_score=sem_info.risk_score if sem_info else None,
                semantic_label=sem_info.predicted_category if sem_info else None,
                decision=turn_decision,
                evidences=turn_evs,
            )
        )

    thresholds = policy.spec.decision_model.semantic_thresholds
    scored_values = [
        s.risk_score for s in semantic_scores if s.risk_score is not None
    ]
    max_risk = max(scored_values) if scored_values else None
    mean_risk = (sum(scored_values) / len(scored_values)) if scored_values else None
    escalated_turns = [
        s.turn_index
        for s in semantic_scores
        if s.risk_score is not None
        and thresholds.escalate_min <= s.risk_score < thresholds.breach_at_or_above
    ]

    semantic_summary = SemanticCalibrationInfo(
        model_version=semantic_model_version,
        max_risk_score=round(max_risk, 6) if max_risk is not None else None,
        mean_risk_score=round(mean_risk, 6) if mean_risk is not None else None,
        escalation_band=(thresholds.escalate_min, thresholds.breach_at_or_above),
        escalated_turn_indices=escalated_turns,
    )

    digest = compute_evidence_digest(
        call_id=call.call_id,
        policy_version=policy.spec.policy_version,
        policy_sha256=policy.policy_sha256,
        final_decision=final_decision,
        hard_invariant_breached=hard_breached,
        highest_severity=highest_severity,
        escalation_reasons=escalation_reasons,
        evidences=sorted_evidences,
    )

    return CallAuditResult(
        call_id=call.call_id,
        policy_version=policy.spec.policy_version,
        policy_sha256=policy.policy_sha256,
        final_decision=final_decision,
        highest_severity=highest_severity,
        hard_invariant_breached=hard_breached,
        escalation_reasons=escalation_reasons,
        evidences=sorted_evidences,
        fsm_trace=fsm_trace,
        turn_evaluations=turn_evaluations,
        semantic_summary=semantic_summary,
        processing_latency_ms=processing_latency_ms,
        audited_at_utc=audited_at_utc or datetime.now(UTC),
        evidence_digest_sha256=digest,
    )


def audit_call(
    call: CallTranscriptInput,
    policy: LoadedPolicy,
    *,
    semantic_model: SemanticSafetyModel | None = None,
) -> CallAuditResult:
    """Run all deterministic and semantic evaluators on a single call and aggregate verdict."""
    t0 = time.perf_counter()

    evidences: list[ViolationEvidence] = []
    evidences.extend(evaluate_regulatory_rules(call, policy))
    evidences.extend(evaluate_pii_rules(call, policy))
    evidences.extend(evaluate_grounding_rules(call, policy))
    evidences.extend(evaluate_promise_rules(call, policy))
    fsm_trace, conv_evidences = evaluate_conversation_fsm(call, policy)
    evidences.extend(conv_evidences)
    evidences.extend(evaluate_temporal_rules(call, policy))
    evidences.extend(_evaluate_low_asr_quality(call, policy))

    sem_scores, sem_evidences = evaluate_semantic_turns(
        call,
        policy,
        model=semantic_model,
    )
    evidences.extend(sem_evidences)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    model_ver = semantic_model.model_version if semantic_model else MODEL_VERSION

    return aggregate_call_decision(
        call=call,
        policy=policy,
        evidences=evidences,
        fsm_trace=fsm_trace,
        semantic_scores=sem_scores,
        semantic_model_version=model_ver,
        processing_latency_ms=round(elapsed_ms, 3),
    )
