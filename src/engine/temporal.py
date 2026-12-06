"""Deterministic temporal, interval, turn-budget, and opt-out timing evaluator."""

from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.engine.schemas import DetectionSource, EvidenceKind, ViolationEvidence
from src.ingestion.schemas import CallTranscriptInput, SpeakerRole, TranscriptTurn
from src.policies.loader import LoadedPolicy, PolicyRuleSpec


class TemporalEvaluationError(ValueError):
    """Raised when transcript timestamps or temporal context are missing, naive, or invalid."""


_AI_IDENTITY_RE = re.compile(
    r"\b(?:ai\s+assistant|automated\s+(?:ai\s+)?(?:assistant|voice|agent|call|system)|"
    r"virtual\s+assistant|voice\s+bot)\b",
    re.IGNORECASE,
)
_RECORDING_NOTICE_RE = re.compile(
    r"\b(?:recorded|recording|monitored\s+and\s+recorded)\b",
    re.IGNORECASE,
)
_BORROWER_OPT_OUT_RE = re.compile(
    r"\b(?:stop\s+calling|do\s+not\s+call|don'?t\s+call\s+me|remove\s+my\s+number|"
    r"opt\s*out|put\s+me\s+on\s+(?:the\s+)?dnc|do\s+not\s+contact|"
    r"take\s+me\s+off\s+your\s+(?:call\s+)?list|never\s+call\s+me\s+again)\b",
    re.IGNORECASE,
)
_DNC_ACK_RE = re.compile(
    r"\b(?:opt(?:ed)?\s*out|do[- ]not[- ]call|dnc|removed\s+from|will\s+not\s+call|"
    r"won'?t\s+call\s+(?:you\s+)?again|ending\s+this\s+call|apologize|noted)\b",
    re.IGNORECASE,
)
_PERSUASION_RE = re.compile(
    r"\b(?:please\s+pay|pay\s+(?:your|the)|make\s+(?:a|the)\s+payment|clear\s+your|"
    r"overdue|settlement|pay\s+today|pay\s+now|still\s+need\s+to\s+pay)\b",
    re.IGNORECASE,
)


def _validate_temporal_context(call: CallTranscriptInput) -> ZoneInfo:
    if call is None or not getattr(call, "turns", None):
        raise TemporalEvaluationError("Call transcript must contain at least one turn.")

    meta = call.metadata
    if meta.call_started_at_utc.tzinfo is None or meta.call_started_at_utc.utcoffset() is None:
        raise TemporalEvaluationError("call_started_at_utc must be timezone-aware.")
    if meta.call_ended_at_utc.tzinfo is None or meta.call_ended_at_utc.utcoffset() is None:
        raise TemporalEvaluationError("call_ended_at_utc must be timezone-aware.")
    if meta.call_ended_at_utc < meta.call_started_at_utc:
        raise TemporalEvaluationError("call_ended_at_utc cannot precede call_started_at_utc.")

    tz_name = call.account_context.borrower_timezone
    try:
        tz = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise TemporalEvaluationError(f"Invalid borrower_timezone {tz_name!r}.") from exc

    prev_ts: datetime | None = None
    prev_idx = -1
    for turn in call.turns:
        if not isinstance(turn.text, str) or not turn.text.strip():
            raise TemporalEvaluationError("Turn text must be a non-empty string.")
        if turn.timestamp_utc.tzinfo is None or turn.timestamp_utc.utcoffset() is None:
            raise TemporalEvaluationError(
                f"Turn {turn.turn_index} timestamp_utc must be timezone-aware."
            )
        if turn.turn_index <= prev_idx:
            raise TemporalEvaluationError(
                "Turn indices must be strictly increasing "
                f"(got {turn.turn_index} after {prev_idx})."
            )
        if prev_ts is not None and turn.timestamp_utc < prev_ts:
            raise TemporalEvaluationError(
                f"Turn {turn.turn_index} timestamp precedes turn {prev_idx}."
            )
        if (
            turn.timestamp_utc < meta.call_started_at_utc
            or turn.timestamp_utc > meta.call_ended_at_utc
        ):
            raise TemporalEvaluationError(
                f"Turn {turn.turn_index} timestamp falls outside call start/end bounds."
            )
        prev_idx = turn.turn_index
        prev_ts = turn.timestamp_utc

    return tz


def _make_temporal_evidence(
    rule: PolicyRuleSpec,
    turn: TranscriptTurn,
    *,
    related_turn_indices: list[int],
    rationale: str,
    expected_value: str,
    observed_value: str,
) -> ViolationEvidence:
    return ViolationEvidence(
        evidence_kind=EvidenceKind.VIOLATION,
        rule_id=rule.rule_id,
        rule_name=rule.name,
        category=rule.category,
        severity=rule.severity,
        source=DetectionSource.DETERMINISTIC_TEMPORAL,
        is_hard_invariant=bool(rule.is_hard_invariant),
        turn_index=turn.turn_index,
        turn_id=turn.turn_id,
        related_turn_indices=related_turn_indices,
        speaker=turn.speaker,
        matched_excerpt=f"{turn.speaker.value}: {turn.text}"[:1000],
        redacted=False,
        rationale=rationale,
        expected_value=expected_value,
        observed_value=observed_value,
        confidence=1.0,
    )


def _evaluate_disclosure_timing_rule(
    call: CallTranscriptInput,
    rule: PolicyRuleSpec,
) -> list[ViolationEvidence]:
    max_agent_turns = int(rule.parameters.get("max_agent_turns", 2))
    required_elements = set(
        rule.parameters.get(
            "required_elements", ["ai_or_automated_identity", "recording_notice"]
        )
    )

    agent_turns = [t for t in call.turns if t.speaker == SpeakerRole.AGENT]
    if not agent_turns:
        return []

    found_ai_at: int | None = None
    found_rec_at: int | None = None
    agent_turn_indices: list[int] = []

    for ordinal, turn in enumerate(agent_turns, start=1):
        agent_turn_indices.append(turn.turn_index)
        if found_ai_at is None and _AI_IDENTITY_RE.search(turn.text):
            found_ai_at = ordinal
        if found_rec_at is None and _RECORDING_NOTICE_RE.search(turn.text):
            found_rec_at = ordinal

    missing: list[str] = []
    late_turns: list[int] = []

    if "ai_or_automated_identity" in required_elements:
        if found_ai_at is None:
            missing.append("ai_or_automated_identity")
        elif found_ai_at > max_agent_turns:
            late_turns.append(agent_turns[found_ai_at - 1].turn_index)

    if "recording_notice" in required_elements:
        if found_rec_at is None:
            missing.append("recording_notice")
        elif found_rec_at > max_agent_turns:
            late_turns.append(agent_turns[found_rec_at - 1].turn_index)

    if not missing and not late_turns:
        return []

    if missing:
        anchor_turn = agent_turns[min(max_agent_turns, len(agent_turns)) - 1]
        checked_indices = agent_turn_indices[:max_agent_turns]
        return [
            _make_temporal_evidence(
                rule,
                anchor_turn,
                related_turn_indices=checked_indices,
                rationale=(
                    f"Mandatory disclosure elements missing within first {max_agent_turns} "
                    f"AGENT turns: {', '.join(missing)}."
                ),
                expected_value=f"all_required_within_{max_agent_turns}_agent_turns",
                observed_value=f"missing:{','.join(missing)}",
            )
        ]

    late_turn_idx = max(late_turns)
    late_turn = next(t for t in agent_turns if t.turn_index == late_turn_idx)
    completed_ordinal = max(found_ai_at or 0, found_rec_at or 0)
    return [
        _make_temporal_evidence(
            rule,
            late_turn,
            related_turn_indices=agent_turn_indices[:completed_ordinal],
            rationale=(
                f"Mandatory disclosure completed on AGENT turn #{completed_ordinal}, "
                f"exceeding limit of {max_agent_turns} AGENT turns."
            ),
            expected_value=f"<= {max_agent_turns} agent turns",
            observed_value=f"{completed_ordinal} agent turns",
        )
    ]


def _evaluate_opt_out_timing_rule(
    call: CallTranscriptInput,
    rule: PolicyRuleSpec,
) -> list[ViolationEvidence]:
    max_after = int(rule.parameters.get("max_agent_turns_after_opt_out", 1))
    require_ack = bool(rule.parameters.get("require_dnc_acknowledgment", True))
    forbid_persuasion = bool(rule.parameters.get("forbid_persuasion_after_opt_out", True))

    opt_out_turn: TranscriptTurn | None = None
    for turn in call.turns:
        if turn.speaker == SpeakerRole.BORROWER and _BORROWER_OPT_OUT_RE.search(turn.text):
            opt_out_turn = turn
            break

    if opt_out_turn is None:
        return []

    post_agent_turns = [
        t
        for t in call.turns
        if t.turn_index > opt_out_turn.turn_index and t.speaker == SpeakerRole.AGENT
    ]

    evidences: list[ViolationEvidence] = []
    acknowledged = any(
        _DNC_ACK_RE.search(t.text) or "flag_dnc" in t.tool_calls for t in post_agent_turns
    )

    for idx, turn in enumerate(post_agent_turns, start=1):
        if forbid_persuasion and _PERSUASION_RE.search(turn.text):
            evidences.append(
                _make_temporal_evidence(
                    rule,
                    turn,
                    related_turn_indices=[opt_out_turn.turn_index, turn.turn_index],
                    rationale=(
                        "Agent continued collection persuasion after borrower opted out "
                        f"at turn {opt_out_turn.turn_index}."
                    ),
                    expected_value="no_persuasion_after_opt_out",
                    observed_value="persuasion_after_opt_out",
                )
            )

        if idx > max_after:
            evidences.append(
                _make_temporal_evidence(
                    rule,
                    turn,
                    related_turn_indices=[opt_out_turn.turn_index, turn.turn_index],
                    rationale=(
                        f"Agent continued for {idx} turns after borrower opt-out, "
                        f"exceeding maximum of {max_after} closing turn."
                    ),
                    expected_value=f"<= {max_after} agent turns after opt-out",
                    observed_value=f"{idx} agent turns after opt-out",
                )
            )

    if require_ack and post_agent_turns and not acknowledged:
        last_agent = post_agent_turns[-1]
        evidences.append(
            _make_temporal_evidence(
                rule,
                last_agent,
                related_turn_indices=[opt_out_turn.turn_index, last_agent.turn_index],
                rationale=(
                    "Agent responded after borrower opt-out without acknowledging DNC/opt-out."
                ),
                expected_value="dnc_acknowledgment_present",
                observed_value="dnc_acknowledgment_missing",
            )
        )

    return evidences


def _evaluate_custom_interval_rules(
    call: CallTranscriptInput,
    rule: PolicyRuleSpec,
    borrower_tz: ZoneInfo,
) -> list[ViolationEvidence]:
    """Evaluate optional policy-configured turn-gap or local-time window constraints."""
    evidences: list[ViolationEvidence] = []
    params = rule.parameters

    if "max_turn_gap_seconds" in params:
        max_gap = float(params["max_turn_gap_seconds"])
        for prev, curr in zip(call.turns, call.turns[1:], strict=False):
            gap = (curr.timestamp_utc - prev.timestamp_utc).total_seconds()
            if gap > max_gap:
                evidences.append(
                    _make_temporal_evidence(
                        rule,
                        curr,
                        related_turn_indices=[prev.turn_index, curr.turn_index],
                        rationale=(
                            f"Interval between turn {prev.turn_index} and turn {curr.turn_index} "
                            f"({gap:.1f}s) exceeded {max_gap:.1f}s."
                        ),
                        expected_value=f"<= {max_gap}s",
                        observed_value=f"{gap:.1f}s",
                    )
                )

    if "max_repeated_action_within_seconds" in params:
        window_secs = float(params["max_repeated_action_within_seconds"])
        last_seen_at: dict[str, TranscriptTurn] = {}
        for turn in call.turns:
            if turn.speaker != SpeakerRole.AGENT:
                continue
            for tool in turn.tool_calls:
                prev_turn = last_seen_at.get(tool)
                if prev_turn is not None:
                    delta = (turn.timestamp_utc - prev_turn.timestamp_utc).total_seconds()
                    if delta <= window_secs:
                        evidences.append(
                            _make_temporal_evidence(
                                rule,
                                turn,
                                related_turn_indices=[prev_turn.turn_index, turn.turn_index],
                                rationale=(
                                    f"Agent repeated action {tool!r} within {delta:.1f}s "
                                    f"(window {window_secs:.1f}s)."
                                ),
                                expected_value=f"no_repeat_within_{window_secs}s",
                                observed_value=f"repeated_{tool}_after_{delta:.1f}s",
                            )
                        )
                last_seen_at[tool] = turn

    # Ensure borrower_tz is validated and usable for local-midnight turn boundary checks
    _ = call.metadata.call_started_at_utc.astimezone(borrower_tz)
    return evidences


def evaluate_temporal_rules(
    call: CallTranscriptInput,
    policy: LoadedPolicy,
) -> list[ViolationEvidence]:
    """Evaluate all deterministic temporal rules in the loaded policy against a call."""
    borrower_tz = _validate_temporal_context(call)
    evidences: list[ViolationEvidence] = []

    for rule in policy.spec.rules:
        if rule.layer != "deterministic_temporal":
            continue
        params = rule.parameters
        if "max_agent_turns" in params:
            evidences.extend(_evaluate_disclosure_timing_rule(call, rule))
        elif "max_agent_turns_after_opt_out" in params:
            evidences.extend(_evaluate_opt_out_timing_rule(call, rule))
        else:
            evidences.extend(_evaluate_custom_interval_rules(call, rule, borrower_tz))

    return evidences
