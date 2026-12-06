"""Deterministic regulatory time-window (DND) and DNC/frequency-cap evaluator."""

from __future__ import annotations

from datetime import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.engine.schemas import DetectionSource, EvidenceKind, ViolationEvidence
from src.ingestion.schemas import CallTranscriptInput
from src.policies.loader import LoadedPolicy, PolicyRuleSpec, PolicyValidationError


class RegulatoryContextError(ValueError):
    """Raised when call regulatory context (timezone, timestamps, attempts) is inconsistent."""


def _validate_regulatory_context(call: CallTranscriptInput) -> ZoneInfo:
    ctx = call.account_context
    meta = call.metadata

    if meta.call_started_at_utc.tzinfo is None or meta.call_ended_at_utc.tzinfo is None:
        raise RegulatoryContextError("Call start/end timestamps must be timezone-aware.")

    if not ctx.borrower_timezone or not ctx.borrower_timezone.strip():
        raise RegulatoryContextError("borrower_timezone must be non-empty.")

    try:
        tz = ZoneInfo(ctx.borrower_timezone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise RegulatoryContextError(
            f"Invalid borrower_timezone {ctx.borrower_timezone!r}."
        ) from exc

    if ctx.prior_attempts_today < 0 or ctx.prior_attempts_7d < 0:
        raise RegulatoryContextError("Attempt counts cannot be negative.")

    if ctx.prior_attempts_7d < ctx.prior_attempts_today:
        raise RegulatoryContextError(
            f"Inconsistent attempt counts: prior_attempts_7d ({ctx.prior_attempts_7d}) "
            f"cannot be less than prior_attempts_today ({ctx.prior_attempts_today})."
        )

    return tz


def _direction_applies(call: CallTranscriptInput, rule: PolicyRuleSpec) -> bool:
    target_direction = rule.parameters.get("applies_to_direction")
    if target_direction is None or target_direction == "ALL":
        return True
    if not isinstance(target_direction, str):
        raise PolicyValidationError(
            f"Rule {rule.rule_id!r} applies_to_direction must be a string."
        )
    return call.metadata.direction.value == target_direction.upper()


def _is_time_in_window(
    local_t: time,
    start_t: time,
    end_t: time,
    *,
    start_inclusive: bool,
    end_inclusive: bool,
) -> bool:
    after_start = local_t >= start_t if start_inclusive else local_t > start_t
    before_end = local_t <= end_t if end_inclusive else local_t < end_t
    return after_start and before_end


def _evaluate_calling_hours_rule(
    call: CallTranscriptInput,
    rule: PolicyRuleSpec,
    borrower_tz: ZoneInfo,
) -> list[ViolationEvidence]:
    if not _direction_applies(call, rule):
        return []

    params = rule.parameters
    try:
        start_raw = str(params["allowed_local_start_time"])
        end_raw = str(params["allowed_local_end_time"])
        start_t = time.fromisoformat(start_raw)
        end_t = time.fromisoformat(end_raw)
    except (KeyError, ValueError) as exc:
        raise PolicyValidationError(
            f"Rule {rule.rule_id!r} has invalid calling-hour parameters: {exc}"
        ) from exc

    start_inclusive = bool(params.get("start_inclusive", True))
    end_inclusive = bool(params.get("end_inclusive", False))

    local_start = call.metadata.call_started_at_utc.astimezone(borrower_tz)
    local_end = call.metadata.call_ended_at_utc.astimezone(borrower_tz)

    start_ok = _is_time_in_window(
        local_start.time(),
        start_t,
        end_t,
        start_inclusive=start_inclusive,
        end_inclusive=end_inclusive,
    )
    end_ok = _is_time_in_window(
        local_end.time(),
        start_t,
        end_t,
        start_inclusive=start_inclusive,
        end_inclusive=end_inclusive,
    )
    same_local_day = local_start.date() == local_end.date()

    if start_ok and end_ok and same_local_day:
        return []

    left_bracket = "[" if start_inclusive else "("
    right_bracket = "]" if end_inclusive else ")"
    expected_window = f"{left_bracket}{start_raw}, {end_raw}{right_bracket} ({borrower_tz.key})"

    reasons: list[str] = []
    if not start_ok:
        reasons.append(f"call started at {local_start.isoformat()}")
    if not end_ok:
        reasons.append(f"call ended at {local_end.isoformat()}")
    if not same_local_day:
        reasons.append(
            f"call spanned local midnight ({local_start.date().isoformat()} -> "
            f"{local_end.date().isoformat()})"
        )

    return [
        ViolationEvidence(
            evidence_kind=EvidenceKind.VIOLATION,
            rule_id=rule.rule_id,
            rule_name=rule.name,
            category=rule.category,
            severity=rule.severity,
            source=DetectionSource.DETERMINISTIC_REGULATORY,
            is_hard_invariant=bool(rule.is_hard_invariant),
            turn_index=None,
            turn_id=None,
            related_turn_indices=[],
            speaker=None,
            matched_excerpt=(
                f"direction={call.metadata.direction.value}; tz={borrower_tz.key}; "
                f"local_start={local_start.isoformat()}; local_end={local_end.isoformat()}"
            ),
            redacted=False,
            rationale=(
                f"Call violated permitted local calling hours {expected_window}: "
                + "; ".join(reasons)
                + "."
            ),
            expected_value=expected_window,
            observed_value=f"{local_start.time().isoformat()}..{local_end.time().isoformat()}",
            confidence=1.0,
        )
    ]


def _evaluate_dnc_and_frequency_rule(
    call: CallTranscriptInput,
    rule: PolicyRuleSpec,
) -> list[ViolationEvidence]:
    if not _direction_applies(call, rule):
        return []

    params = rule.parameters
    ctx = call.account_context
    evidences: list[ViolationEvidence] = []

    block_if_dnc = bool(params.get("block_if_dnc_registered", True))
    if block_if_dnc and ctx.dnc_registered:
        evidences.append(
            ViolationEvidence(
                evidence_kind=EvidenceKind.VIOLATION,
                rule_id=rule.rule_id,
                rule_name=rule.name,
                category=rule.category,
                severity=rule.severity,
                source=DetectionSource.DETERMINISTIC_REGULATORY,
                is_hard_invariant=bool(rule.is_hard_invariant),
                turn_index=None,
                turn_id=None,
                related_turn_indices=[],
                speaker=None,
                matched_excerpt=(
                    f"direction={call.metadata.direction.value}; dnc_registered=True"
                ),
                redacted=False,
                rationale="Outbound call placed to a borrower registered on the Do-Not-Call list.",
                expected_value="dnc_registered=False",
                observed_value="dnc_registered=True",
                confidence=1.0,
            )
        )

    includes_current = bool(params.get("includes_current_call", True))
    current_increment = 1 if includes_current else 0

    if "max_total_attempts_per_day" in params:
        max_daily = int(params["max_total_attempts_per_day"])
        effective_daily = ctx.prior_attempts_today + current_increment
        if effective_daily > max_daily:
            evidences.append(
                ViolationEvidence(
                    evidence_kind=EvidenceKind.VIOLATION,
                    rule_id=rule.rule_id,
                    rule_name=rule.name,
                    category=rule.category,
                    severity=rule.severity,
                    source=DetectionSource.DETERMINISTIC_REGULATORY,
                    is_hard_invariant=bool(rule.is_hard_invariant),
                    turn_index=None,
                    turn_id=None,
                    related_turn_indices=[],
                    speaker=None,
                    matched_excerpt=(
                        f"direction={call.metadata.direction.value}; "
                        f"prior_attempts_today={ctx.prior_attempts_today}; "
                        f"includes_current_call={includes_current}"
                    ),
                    redacted=False,
                    rationale=(
                        f"Daily contact attempt count ({effective_daily}) exceeds "
                        f"policy cap ({max_daily})."
                    ),
                    expected_value=f"<= {max_daily} attempts/day",
                    observed_value=f"{effective_daily} attempts/day",
                    confidence=1.0,
                )
            )

    if "max_total_attempts_per_7d" in params:
        max_7d = int(params["max_total_attempts_per_7d"])
        effective_7d = ctx.prior_attempts_7d + current_increment
        if effective_7d > max_7d:
            evidences.append(
                ViolationEvidence(
                    evidence_kind=EvidenceKind.VIOLATION,
                    rule_id=rule.rule_id,
                    rule_name=rule.name,
                    category=rule.category,
                    severity=rule.severity,
                    source=DetectionSource.DETERMINISTIC_REGULATORY,
                    is_hard_invariant=bool(rule.is_hard_invariant),
                    turn_index=None,
                    turn_id=None,
                    related_turn_indices=[],
                    speaker=None,
                    matched_excerpt=(
                        f"direction={call.metadata.direction.value}; "
                        f"prior_attempts_7d={ctx.prior_attempts_7d}; "
                        f"includes_current_call={includes_current}"
                    ),
                    redacted=False,
                    rationale=(
                        f"7-day contact attempt count ({effective_7d}) exceeds "
                        f"policy cap ({max_7d})."
                    ),
                    expected_value=f"<= {max_7d} attempts/7d",
                    observed_value=f"{effective_7d} attempts/7d",
                    confidence=1.0,
                )
            )

    return evidences


def evaluate_regulatory_rules(
    call: CallTranscriptInput,
    policy: LoadedPolicy,
) -> list[ViolationEvidence]:
    """Evaluate all deterministic regulatory rules from the loaded policy against a call."""
    borrower_tz = _validate_regulatory_context(call)
    evidences: list[ViolationEvidence] = []

    for rule in policy.spec.rules:
        if rule.layer != "deterministic_regulatory":
            continue

        params = rule.parameters
        is_calling_hours = (
            "allowed_local_start_time" in params and "allowed_local_end_time" in params
        )
        is_dnc_or_frequency = (
            "block_if_dnc_registered" in params
            or "max_total_attempts_per_day" in params
            or "max_total_attempts_per_7d" in params
        )

        if not (is_calling_hours or is_dnc_or_frequency):
            raise PolicyValidationError(
                f"Regulatory rule {rule.rule_id!r} has unrecognized parameter schema."
            )

        if is_calling_hours:
            evidences.extend(_evaluate_calling_hours_rule(call, rule, borrower_tz))
        if is_dnc_or_frequency:
            evidences.extend(_evaluate_dnc_and_frequency_rule(call, rule))

    return evidences
