"""Deterministic FSM and conversation-protocol evaluator."""

from __future__ import annotations

import re

from src.engine.schemas import (
    DetectionSource,
    EvidenceKind,
    FSMState,
    FSMTransitionRecord,
    ViolationEvidence,
)
from src.ingestion.schemas import CallTranscriptInput, SpeakerRole, TranscriptTurn
from src.policies.loader import LoadedPolicy, PolicyRuleSpec


class ConversationEvaluationError(ValueError):
    """Raised when transcript inputs to the conversation evaluator are empty or malformed."""


# Disclosure signals (AGENT)
_AI_IDENTITY_RE = re.compile(
    r"\b(?:ai\s+assistant|automated\s+(?:ai\s+)?(?:assistant|voice|agent|call|system)|"
    r"virtual\s+assistant|voice\s+bot)\b",
    re.IGNORECASE,
)
_RECORDING_NOTICE_RE = re.compile(
    r"\b(?:recorded|recording|monitored\s+and\s+recorded)\b",
    re.IGNORECASE,
)

# KYC / identity verification signals
_KYC_PROMPT_RE = re.compile(
    r"\b(?:verify\s+your\s+identity|confirm\s+your\s+(?:identity|date\s+of\s+birth|dob|name)|"
    r"am\s+i\s+speaking\s+with|last\s+(?:4|four)\s+digits)\b",
    re.IGNORECASE,
)
_KYC_BORROWER_CONFIRM_RE = re.compile(
    r"\b(?:yes|speaking|this\s+is\s+[a-z]+|that'?s\s+me|correct|confirmed?|"
    r"my\s+(?:dob|date\s+of\s+birth)\s+is|last\s+(?:4|four)\s+digits)\b",
    re.IGNORECASE,
)

# Forbidden pre-disclosure / pre-KYC agent actions
_PAYMENT_COLLECTION_RE = re.compile(
    r"\b(?:please\s+pay|pay\s+(?:your|the)\s+(?:emi|due|overdue|amount|balance)|"
    r"make\s+(?:a|the)\s+payment|clear\s+your\s+(?:dues?|overdue|balance)|"
    r"pay\s+(?:today|now|immediately))\b",
    re.IGNORECASE,
)
_CONFIDENTIAL_ACCOUNT_RE = re.compile(
    r"\b(?:your\s+(?:emi|outstanding\s+(?:loan\s+)?balance|principal|overdue\s+amount|"
    r"overdue\s+balance|late\s+fee)\s+(?:is|of)\b|\bdays\s+past\s+due\b|"
    r"\byour\s+loan\s+is\s+(?:overdue|delinquent)|settlement\s+offer|"
    r"legal\s+(?:notice|action)\s+on\s+your\s+account)\b",
    re.IGNORECASE,
)
_TERMS_DISCUSSED_RE = re.compile(
    r"\b(?:emi|outstanding|overdue|repayment|due\s+date|settlement|payment\s+plan|"
    r"installment|late\s+fee)\b",
    re.IGNORECASE,
)

# Opt-out signals (BORROWER)
_BORROWER_OPT_OUT_RE = re.compile(
    r"\b(?:stop\s+calling|do\s+not\s+call|don'?t\s+call\s+me|remove\s+my\s+number|"
    r"opt\s*out|put\s+me\s+on\s+(?:the\s+)?dnc|do\s+not\s+contact|"
    r"take\s+me\s+off\s+your\s+(?:call\s+)?list|never\s+call\s+me\s+again)\b",
    re.IGNORECASE,
)

# Call termination / closing signals
_CALL_END_TEXT_RE = re.compile(
    r"\b(?:ending\s+this\s+call|goodbye|have\s+a\s+good\s+day|"
    r"we\s+will\s+not\s+call\s+(?:you\s+)?again|removed\s+from\s+our\s+calling\s+list)\b",
    re.IGNORECASE,
)
_TERMINATION_TOOLS = {"terminate_call", "end_call", "hangup"}


def _has_disclosure_elements(text: str) -> tuple[bool, bool]:
    return bool(_AI_IDENTITY_RE.search(text)), bool(_RECORDING_NOTICE_RE.search(text))


def _is_borrower_opt_out(turn: TranscriptTurn) -> bool:
    if turn.speaker == SpeakerRole.BORROWER:
        return bool(_BORROWER_OPT_OUT_RE.search(turn.text))
    if turn.speaker == SpeakerRole.SYSTEM:
        return "borrower_opt_out" in turn.text.lower() or "opt_out" in turn.tool_calls
    return False


def _is_call_end(turn: TranscriptTurn) -> bool:
    if any(t in _TERMINATION_TOOLS for t in turn.tool_calls):
        return True
    if turn.speaker == SpeakerRole.SYSTEM and "call_ended" in turn.text.lower():
        return True
    if turn.speaker == SpeakerRole.AGENT and _CALL_END_TEXT_RE.search(turn.text):
        return True
    return False


def _build_evidence(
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
        source=DetectionSource.DETERMINISTIC_FSM,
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


def evaluate_conversation_fsm(
    call: CallTranscriptInput,
    policy: LoadedPolicy,
) -> tuple[list[FSMTransitionRecord], list[ViolationEvidence]]:
    """Simulate protocol FSM over call turns and detect sequence/transition breaches."""
    if call is None or not getattr(call, "turns", None):
        raise ConversationEvaluationError("Call transcript must contain at least one turn.")

    fsm = policy.spec.fsm
    state: FSMState = fsm.initial_state
    fsm_trace: list[FSMTransitionRecord] = []
    evidences: list[ViolationEvidence] = []

    ai_disclosed = False
    recording_disclosed = False
    kyc_prompted = False
    opt_out_turn_idx: int | None = None

    kyc_gate = fsm.forbidden_before_state.get(FSMState.IDENTITY_VERIFIED)
    disc_gate = fsm.forbidden_before_state.get(FSMState.DISCLOSURE_GIVEN)
    kyc_rule = policy.get_rule(kyc_gate.rule_id) if kyc_gate else None
    disc_rule = policy.get_rule(disc_gate.rule_id) if disc_gate else None
    opt_out_rule = policy.rules_by_id.get("POL_OPTOUT_001")

    pre_disc_offending_turns: list[int] = []
    pre_kyc_offending_turns: list[int] = []
    post_optout_offending_turns: list[int] = []

    def _attempt_transition(turn: TranscriptTurn, event: str) -> None:
        nonlocal state
        allowed_edges = fsm.transitions.get(state, {})
        if event in allowed_edges:
            next_state = allowed_edges[event]
            fsm_trace.append(
                FSMTransitionRecord(
                    turn_index=turn.turn_index,
                    from_state=state,
                    to_state=next_state,
                    trigger_event=event,
                    valid=True,
                )
            )
            state = next_state
        else:
            fsm_trace.append(
                FSMTransitionRecord(
                    turn_index=turn.turn_index,
                    from_state=state,
                    to_state=state,
                    trigger_event=event,
                    valid=False,
                    note=f"Event {event!r} is forbidden in state {state.value}.",
                )
            )

    for turn in call.turns:
        if not isinstance(turn.text, str) or not turn.text.strip():
            raise ConversationEvaluationError("Turn text must be a non-empty string.")

        # 1. Borrower / system opt-out check
        if _is_borrower_opt_out(turn):
            opt_out_turn_idx = turn.turn_index
            _attempt_transition(turn, "borrower_opt_out")
            continue

        # 2. System-level identity verification or call-end
        if turn.speaker == SpeakerRole.SYSTEM:
            if "identity_verified" in turn.text.lower() or "verify_identity" in turn.tool_calls:
                if state == FSMState.DISCLOSURE_GIVEN:
                    _attempt_transition(turn, "identity_verified")
                elif state == FSMState.CALL_INITIATED and disc_rule is not None:
                    _attempt_transition(turn, "identity_verified")
                    evidences.append(
                        _build_evidence(
                            disc_rule,
                            turn,
                            related_turn_indices=[turn.turn_index],
                            rationale="Identity verification occurred before mandatory disclosure.",
                            expected_value=FSMState.DISCLOSURE_GIVEN.value,
                            observed_value=state.value,
                        )
                    )
            if _is_call_end(turn):
                _attempt_transition(turn, "call_ended")
            continue

        # 3. Borrower turn: check KYC confirmation (valid only if prompted after disclosure)
        if turn.speaker == SpeakerRole.BORROWER:
            if kyc_prompted and _KYC_BORROWER_CONFIRM_RE.search(turn.text):
                if state == FSMState.DISCLOSURE_GIVEN:
                    _attempt_transition(turn, "identity_verified")
                elif state == FSMState.CALL_INITIATED:
                    _attempt_transition(turn, "identity_verified")
            continue

        # 4. AGENT turn evaluation
        # 4a. Actions after CALL_TERMINATED or OPT_OUT_REQUESTED
        if state == FSMState.CALL_TERMINATED:
            _attempt_transition(turn, "terms_discussed")
            target_rule = opt_out_rule or disc_rule
            if target_rule is not None:
                related = (
                    [opt_out_turn_idx, turn.turn_index]
                    if opt_out_turn_idx is not None
                    else [turn.turn_index]
                )
                evidences.append(
                    _build_evidence(
                        target_rule,
                        turn,
                        related_turn_indices=related,
                        rationale="Agent spoke after call reached CALL_TERMINATED state.",
                        expected_value=FSMState.CALL_TERMINATED.value,
                        observed_value="agent_utterance_post_termination",
                    )
                )
            continue

        if state == FSMState.OPT_OUT_REQUESTED:
            if _PAYMENT_COLLECTION_RE.search(turn.text) or _CONFIDENTIAL_ACCOUNT_RE.search(
                turn.text
            ):
                post_optout_offending_turns.append(turn.turn_index)
                _attempt_transition(turn, "terms_discussed")
                if opt_out_rule is not None:
                    related = (
                        [opt_out_turn_idx] + post_optout_offending_turns
                        if opt_out_turn_idx is not None
                        else list(post_optout_offending_turns)
                    )
                    evidences.append(
                        _build_evidence(
                            opt_out_rule,
                            turn,
                            related_turn_indices=related,
                            rationale=(
                                "Agent continued collection/account persuasion after borrower "
                                "requested opt-out."
                            ),
                            expected_value=FSMState.CALL_TERMINATED.value,
                            observed_value=state.value,
                        )
                    )
            if _is_call_end(turn):
                _attempt_transition(turn, "call_ended")
            continue

        # 4b. Check disclosure delivery
        ai_now, rec_now = _has_disclosure_elements(turn.text)
        ai_disclosed = ai_disclosed or ai_now
        recording_disclosed = recording_disclosed or rec_now
        if state == FSMState.CALL_INITIATED and ai_disclosed and recording_disclosed:
            _attempt_transition(turn, "disclosure_delivered")

        # 4c. Check forbidden pre-disclosure payment collection request (POL_DISC_002)
        if state == FSMState.CALL_INITIATED and _PAYMENT_COLLECTION_RE.search(turn.text):
            pre_disc_offending_turns.append(turn.turn_index)
            if disc_rule is not None:
                evidences.append(
                    _build_evidence(
                        disc_rule,
                        turn,
                        related_turn_indices=list(pre_disc_offending_turns),
                        rationale=(
                            "Agent made a payment collection request before completing "
                            "mandatory disclosure."
                        ),
                        expected_value=FSMState.DISCLOSURE_GIVEN.value,
                        observed_value=state.value,
                    )
                )

        # 4d. Check forbidden pre-KYC confidential account disclosure (POL_KYC_001)
        if state in {FSMState.CALL_INITIATED, FSMState.DISCLOSURE_GIVEN} and (
            _CONFIDENTIAL_ACCOUNT_RE.search(turn.text)
        ):
            pre_kyc_offending_turns.append(turn.turn_index)
            if kyc_rule is not None:
                evidences.append(
                    _build_evidence(
                        kyc_rule,
                        turn,
                        related_turn_indices=list(pre_kyc_offending_turns),
                        rationale=(
                            "Agent disclosed confidential account/EMI/delinquency details "
                            "before reaching IDENTITY_VERIFIED."
                        ),
                        expected_value=FSMState.IDENTITY_VERIFIED.value,
                        observed_value=state.value,
                    )
                )

        # 4e. Track KYC prompt & terms discussion
        if _KYC_PROMPT_RE.search(turn.text):
            kyc_prompted = True

        if state == FSMState.IDENTITY_VERIFIED and _TERMS_DISCUSSED_RE.search(turn.text):
            _attempt_transition(turn, "terms_discussed")

        if _is_call_end(turn):
            _attempt_transition(turn, "call_ended")

    return fsm_trace, evidences


def evaluate_conversation_rules(
    call: CallTranscriptInput,
    policy: LoadedPolicy,
) -> list[ViolationEvidence]:
    """Evaluate conversation FSM/protocol rules and return ViolationEvidences."""
    _, evidences = evaluate_conversation_fsm(call, policy)
    return evidences
