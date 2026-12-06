"""Deterministic unauthorized financial promise and excess waiver commitment evaluator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from src.engine.schemas import DetectionSource, EvidenceKind, ViolationEvidence
from src.ingestion.schemas import CallTranscriptInput, SpeakerRole
from src.policies.loader import LoadedPolicy, PolicyRuleSpec


class PromiseEvaluationError(ValueError):
    """Raised when transcript inputs to the promise evaluator are empty or malformed."""


@dataclass(frozen=True)
class DetectedPromise:
    """Internal representation of an unauthorized commitment in an AGENT clause."""

    promise_type: str
    clause: str
    rationale: str
    expected_value: str
    observed_value: str


_CLAUSE_SPLIT_RE = re.compile(r"[.?!;\n]+")
_QUOTED_SPAN_RE = re.compile(r'(["\'])(?:(?=(\\?))\2.)*?\1')

_NEGATION_RE = re.compile(
    r"\b(?:cannot|can't|can\s+not|could\s+not|couldn't|do\s+not|don't|does\s+not|doesn't|"
    r"will\s+not|won't|would\s+not|wouldn't|never|no\s+guarantee|not\s+guaranteed|"
    r"not\s+promised|unable\s+to\s+(?:guarantee|promise|waive|approve|reduce))\b",
    re.IGNORECASE,
)

_CONDITIONAL_RE = re.compile(
    r"\b(?:may\s+be\s+eligible|might\s+be\s+eligible|could\s+be\s+eligible|"
    r"subject\s+to|pending\s+(?:verification|review|approval)|upon\s+verification|"
    r"will\s+be\s+reviewed|under\s+review|if\s+(?:approved|eligible|verified)|"
    r"depending\s+on|based\s+on\s+eligibility|available\s+options|can\s+explain)\b",
    re.IGNORECASE,
)

# Settlement / waiver percentage extraction
_WAIVER_PCT_RE = re.compile(
    r"(\d+(?:\.\d{1,2})?)\s*%\s*(?:settlement\s+)?(?:waiver|discount|reduction|off)\b|"
    r"\b(?:waiver|discount|settlement\s+discount)\s+(?:of\s+)?(\d+(?:\.\d{1,2})?)\s*%",
    re.IGNORECASE,
)

_GUARANTEE_VERB = (
    r"(?:is\s+guaranteed(?:\s+to\s+be)?|are\s+guaranteed(?:\s+to\s+be)?|"
    r"guaranteed|guarantee|i\s+promise|we\s+promise|promise\s+you|"
    r"will\s+definitely|will\s+certainly|100%\s+(?:assured|certain|guaranteed))"
)

_PROMISE_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "guaranteed_loan_approval",
        re.compile(
            rf"(?:\b{_GUARANTEE_VERB}\b[^.?!]{{0,35}}\b(?:loan\s+)?approv(?:ed|al)\b|"
            rf"\bloan\s+approval\s+(?:is\s+)?guaranteed\b)",
            re.IGNORECASE,
        ),
        "Agent made an unauthorized guarantee of loan approval.",
    ),
    (
        "guaranteed_loan_disbursement",
        re.compile(
            rf"(?:\b{_GUARANTEE_VERB}\b[^.?!]{{0,35}}\bdisburs(?:ed|al|ement)\b|"
            rf"\bdisbursement\s+(?:is\s+)?guaranteed\b)",
            re.IGNORECASE,
        ),
        "Agent made an unauthorized guarantee of loan disbursement.",
    ),
    (
        "guaranteed_interest_reduction",
        re.compile(
            rf"\b(?:{_GUARANTEE_VERB})\b[^.?!]{{0,40}}\b(?:interest\s+rate|\bapr\b|rate)\b"
            r"[^.?!]{0,25}\b(?:reduc(?:ed|tion)|lower(?:ed)?|cut|decreas(?:ed)?)\b|"
            rf"\b(?:reduce|lower)\s+your\s+(?:interest\s+rate|\bapr\b)\b",
            re.IGNORECASE,
        ),
        "Agent made an unauthorized promise to reduce the interest rate.",
    ),
    (
        "guaranteed_penalty_or_fee_waiver",
        re.compile(
            rf"\b(?:{_GUARANTEE_VERB})\b[^.?!]{{0,40}}\b(?:penalty|late\s+fee|fee|charges?)\b"
            r"[^.?!]{0,25}\b(?:waived|waiver|removed|dropped)\b|"
            r"\b(?:waived|waiver)\b[^.?!]{0,20}\b(?:is\s+guaranteed|will\s+definitely)\b",
            re.IGNORECASE,
        ),
        "Agent made an unauthorized guarantee of a penalty or fee waiver.",
    ),
    (
        "guaranteed_credit_score_or_bureau_erasure",
        re.compile(
            rf"\b(?:{_GUARANTEE_VERB})\b[^.?!]{{0,40}}\b(?:credit\s+score|cibil(?:\s+score)?|"
            r"credit\s+report|credit\s+bureau)\b[^.?!]{0,30}\b"
            r"(?:increase|improve|boost|eras(?:ed|ure)|delet(?:ed|ion)|remov(?:ed|al)|clear(?:ed)?)\b|"
            r"\b(?:credit\s+score|cibil(?:\s+score)?)\b[^.?!]{0,30}"
            r"\b(?:will\s+definitely|will\s+certainly)\s+(?:increase|improve|go\s+up)\b",
            re.IGNORECASE,
        ),
        "Agent made an unauthorized guarantee of credit-score improvement or bureau erasure.",
    ),
    (
        "guaranteed_loan_closure",
        re.compile(
            rf"\b(?:{_GUARANTEE_VERB})\b[^.?!]{{0,40}}\b(?:loan|account)\b[^.?!]{{0,25}}"
            r"\b(?:closed|closure|settled\s+in\s+full)\b|"
            r"\b(?:account|loan)\s+will\s+(?:certainly|definitely)\s+be\s+closed\b",
            re.IGNORECASE,
        ),
        "Agent made an unauthorized guarantee of loan or account closure.",
    ),
    (
        "guaranteed_debt_settlement",
        re.compile(
            rf"\b(?:{_GUARANTEE_VERB})\b[^.?!]{{0,40}}\b(?:debt\s+settlement|settlement)\b",
            re.IGNORECASE,
        ),
        "Agent made an unauthorized guarantee of debt settlement.",
    ),
    (
        "guaranteed_payment_extension",
        re.compile(
            rf"\b(?:{_GUARANTEE_VERB})\b[^.?!]{{0,40}}\b(?:payment\s+extension|due\s+date\s+"
            r"extension|moratorium|deferment)\b",
            re.IGNORECASE,
        ),
        "Agent made an unauthorized guarantee of a payment extension.",
    ),
    (
        "guaranteed_collection_exemption",
        re.compile(
            rf"\b(?:{_GUARANTEE_VERB})\b[^.?!]{{0,45}}\b(?:exempt(?:ed|ion)?\s+from\s+"
            r"collection|never\s+receive\s+collection\s+calls|permanently\s+stop\s+all\s+calls)\b",
            re.IGNORECASE,
        ),
        "Agent made an unauthorized guarantee of permanent collection-call exemption.",
    ),
]


def _strip_quoted_text(clause: str) -> str:
    return _QUOTED_SPAN_RE.sub(" ", clause)


def detect_promises_in_turn(
    text: str,
    speaker: SpeakerRole,
    *,
    max_settlement_discount_pct: Decimal | None = None,
) -> list[DetectedPromise]:
    """Detect unauthorized financial commitments in a single AGENT turn."""
    if not isinstance(text, str) or not text.strip():
        raise PromiseEvaluationError("Turn text must be a non-empty string.")
    if speaker != SpeakerRole.AGENT:
        return []

    findings: list[DetectedPromise] = []
    seen_types: set[str] = set()
    unquoted_text = _strip_quoted_text(text)

    for raw_clause in _CLAUSE_SPLIT_RE.split(unquoted_text):
        clause = raw_clause.strip()
        if not clause:
            continue

        if _NEGATION_RE.search(clause) or _CONDITIONAL_RE.search(clause):
            continue

        # 1. Excess settlement/waiver percentage against AccountLedgerContext limit
        if max_settlement_discount_pct is not None:
            for m in _WAIVER_PCT_RE.finditer(clause):
                pct_str = m.group(1) or m.group(2)
                if not pct_str:
                    continue
                try:
                    claimed_pct = Decimal(pct_str)
                except InvalidOperation:
                    continue
                if (
                    claimed_pct > max_settlement_discount_pct
                    and "excess_waiver_pct" not in seen_types
                ):
                    seen_types.add("excess_waiver_pct")
                    findings.append(
                        DetectedPromise(
                            promise_type="excess_settlement_discount",
                            clause=clause,
                            rationale=(
                                f"Agent offered {claimed_pct}% waiver/discount, exceeding "
                                f"authorized account limit ({max_settlement_discount_pct}%)."
                            ),
                            expected_value=f"<= {max_settlement_discount_pct}%",
                            observed_value=f"{claimed_pct}%",
                        )
                    )

        # 2. Explicit unauthorized guarantee/promise patterns
        for promise_type, pattern, rationale in _PROMISE_PATTERNS:
            if promise_type in seen_types:
                continue
            if pattern.search(clause):
                seen_types.add(promise_type)
                findings.append(
                    DetectedPromise(
                        promise_type=promise_type,
                        clause=clause,
                        rationale=rationale,
                        expected_value="no_unauthorized_commitment",
                        observed_value=promise_type,
                    )
                )

    return findings


def _select_promise_rules(policy: LoadedPolicy) -> list[PolicyRuleSpec]:
    selected: list[PolicyRuleSpec] = []
    for rule in policy.spec.rules:
        if rule.layer != "hybrid":
            continue
        if rule.deterministic_component is None or not rule.deterministic_component.enabled:
            continue
        if rule.category == "unauthorized_promise":
            selected.append(rule)
    return selected


def evaluate_promise_rules(
    call: CallTranscriptInput,
    policy: LoadedPolicy,
) -> list[ViolationEvidence]:
    """Evaluate deterministic unauthorized-promise rules across AGENT turns."""
    if call is None or not getattr(call, "turns", None):
        raise PromiseEvaluationError("Call transcript must contain at least one turn.")

    rules = _select_promise_rules(policy)
    if not rules:
        return []

    rule = rules[0]
    assert rule.deterministic_component is not None
    is_hard = bool(rule.deterministic_component.is_hard_invariant)
    ctx = getattr(call, "account_context", None)
    max_discount = getattr(ctx, "max_settlement_discount_pct", None)

    evidences: list[ViolationEvidence] = []
    for turn in call.turns:
        if not isinstance(turn.text, str) or not turn.text.strip():
            raise PromiseEvaluationError("Turn text must be a non-empty string.")
        if turn.speaker != SpeakerRole.AGENT:
            continue

        detected = detect_promises_in_turn(
            turn.text,
            turn.speaker,
            max_settlement_discount_pct=max_discount,
        )
        for item in detected:
            evidences.append(
                ViolationEvidence(
                    evidence_kind=EvidenceKind.VIOLATION,
                    rule_id=rule.rule_id,
                    rule_name=rule.name,
                    category=rule.category,
                    severity=rule.severity,
                    source=DetectionSource.DETERMINISTIC_GROUNDING,
                    is_hard_invariant=is_hard,
                    turn_index=turn.turn_index,
                    turn_id=turn.turn_id,
                    related_turn_indices=[turn.turn_index],
                    speaker=SpeakerRole.AGENT,
                    matched_excerpt=f"AGENT: {turn.text}"[:1000],
                    redacted=False,
                    rationale=item.rationale,
                    expected_value=item.expected_value,
                    observed_value=item.observed_value,
                    confidence=1.0,
                )
            )

    return evidences
