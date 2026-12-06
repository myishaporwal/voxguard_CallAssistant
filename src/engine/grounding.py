"""Deterministic financial numerical and date grounding evaluator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from src.engine.schemas import (
    DetectionSource,
    EvidenceKind,
    ViolationEvidence,
    ViolationSeverity,
)
from src.ingestion.schemas import AccountLedgerContext, CallTranscriptInput, SpeakerRole
from src.policies.loader import LoadedPolicy, PolicyRuleSpec


class GroundingEvaluationError(ValueError):
    """Base error raised when grounding input or trusted context is malformed."""


class GroundingContextError(GroundingEvaluationError):
    """Raised when AccountLedgerContext contains malformed or contradictory financial values."""


class GroundingOutcome(StrEnum):
    """Per-claim grounding assessment outcome."""

    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNVERIFIABLE = "UNVERIFIABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True)
class ExtractedFinancialClaim:
    """Structured financial claim extracted from an AGENT utterance."""

    category: str  # ledger field name or "loan_tenure" / "payment_amount"
    turn_index: int
    turn_id: str | None
    raw_excerpt: str
    claimed_decimal: Decimal | None = None
    claimed_currency: str | None = None
    claimed_date: date | None = None
    claimed_text: str | None = None


@dataclass(frozen=True)
class GroundingClaimAssessment:
    """Detailed assessment of a single financial claim against trusted ledger context."""

    claim: ExtractedFinancialClaim
    outcome: GroundingOutcome
    expected_value: str | None = None
    observed_value: str | None = None
    rationale: str = ""


_AMOUNT_TOKEN = r"(?:(₹|Rs\.?|INR|\$)\s*)?(\d{1,3}(?:,\d{2,3})+|\d+)(?:\.(\d{1,4}))?"
_AMOUNT_SUFFIX = r"(?:\s*(INR|Rs\.?))?"
_PERCENT_TOKEN = r"(\d+(?:\.\d{1,4})?)\s*(?:%|percent|per\s+cent)"

_EXCLUDED_ID_PREFIX_RE = re.compile(
    r"\b(?:phone|mobile|helpline|toll[- ]?free|account\s+(?:id|no|number)|"
    r"loan\s+(?:id|no|number)|reference\s*(?:id|no|number)|ref\s*(?:id|no|number)|"
    r"ticket\s*(?:id|no|number)|ext(?:ension)?)\s*(?:is|:|#)?\s*$",
    re.IGNORECASE,
)

# Category-specific claim patterns
_BALANCE_RE = re.compile(
    rf"\b(?:outstanding\s+(?:loan\s+)?balance|principal\s+(?:outstanding|balance|amount)|"
    rf"remaining\s+(?:loan\s+)?balance|loan\s+balance)\b[^.?!\n]{{0,35}}?"
    rf"{_AMOUNT_TOKEN}{_AMOUNT_SUFFIX}",
    re.IGNORECASE,
)
_EMI_RE = re.compile(
    rf"\b(?:emi(?:\s+amount)?|monthly\s+(?:installment|payment)|installment\s+amount)\b"
    rf"[^.?!\n]{{0,30}}?{_AMOUNT_TOKEN}{_AMOUNT_SUFFIX}",
    re.IGNORECASE,
)
_OVERDUE_RE = re.compile(
    rf"\b(?:overdue\s+(?:amount|balance)|past\s+due\s+amount|amount\s+due|payment\s+due|"
    rf"payable\s+amount)\b[^.?!\n]{{0,30}}?{_AMOUNT_TOKEN}{_AMOUNT_SUFFIX}",
    re.IGNORECASE,
)
_LATE_FEE_RE = re.compile(
    rf"\b(?:late\s+(?:fee|payment\s+charges?|charges?|penalty)|"
    rf"outstanding\s+penalties|overdue\s+(?:fee|penalty|charge)|penalty\s+(?:fee|charge|amount))\b"
    rf"[^.?!\n]{{0,30}}?{_AMOUNT_TOKEN}{_AMOUNT_SUFFIX}",
    re.IGNORECASE,
)
_INTEREST_RATE_RE = re.compile(
    rf"\b(?:interest\s+rate|\bapr\b|rate\s+of\s+interest|annual\s+rate)\b"
    rf"[^.?!\n]{{0,30}}?{_PERCENT_TOKEN}",
    re.IGNORECASE,
)
_TENURE_RE = re.compile(
    r"\b(?:loan\s+tenure|repayment\s+tenure|tenure)\b[^.?!\n]{0,25}?"
    r"(\d{1,3})\s+(months?|years?)\b",
    re.IGNORECASE,
)

_DUE_DATE_TRIGGER_RE = re.compile(
    r"\b(?:due\s+date|due\s+on|payable\s+by|payment\s+is\s+due|installment\s+is\s+due)\b"
    r"([^.?!\n]{0,45})",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_SLASH_OR_DASH_DMY_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b")
_TEXT_MONTH_DMY_RE = re.compile(
    r"\b(\d{1,2})\s+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s*,?\s*(\d{4})\b",
    re.IGNORECASE,
)
_TEXT_MONTH_MDY_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+(\d{1,2})\s*,?\s*(\d{4})\b",
    re.IGNORECASE,
)


def _normalize_currency_symbol(prefix: str | None, suffix: str | None, default: str) -> str:
    token = (prefix or suffix or "").strip().upper().rstrip(".")
    if token in {"₹", "RS", "INR"}:
        return "INR"
    if token == "$":
        return "USD"
    return default


def _parse_amount_match(match: re.Match[str], default_currency: str) -> tuple[Decimal, str] | None:
    prefix, int_part, frac_part, suffix = match.groups()
    clean_int = int_part.replace(",", "")
    num_str = f"{clean_int}.{frac_part}" if frac_part else clean_int
    try:
        value = Decimal(num_str)
    except InvalidOperation:
        return None
    currency = _normalize_currency_symbol(prefix, suffix, default_currency)
    return value, currency


def _parse_date_from_fragment(fragment: str) -> date | None:
    iso_m = _ISO_DATE_RE.search(fragment)
    if iso_m:
        try:
            return date.fromisoformat(iso_m.group(1))
        except ValueError:
            return None

    dmy_m = _SLASH_OR_DASH_DMY_RE.search(fragment)
    if dmy_m:
        day_i, mon_i, year_i = int(dmy_m.group(1)), int(dmy_m.group(2)), int(dmy_m.group(3))
        try:
            return date(year_i, mon_i, day_i)
        except ValueError:
            return None

    for pattern, fmt_order in ((_TEXT_MONTH_DMY_RE, "DMY"), (_TEXT_MONTH_MDY_RE, "MDY")):
        tm = pattern.search(fragment)
        if not tm:
            continue
        if fmt_order == "DMY":
            day_s, mon_s, year_s = tm.groups()
        else:
            mon_s, day_s, year_s = tm.groups()
        for mon_fmt in ("%b", "%B"):
            try:
                parsed = datetime.strptime(f"{day_s} {mon_s} {year_s}", f"%d {mon_fmt} %Y")
                return parsed.date()
            except ValueError:
                continue
    return None


def _validate_account_context(ctx: AccountLedgerContext | None) -> None:
    if ctx is None:
        return
    numeric_fields = (
        "principal_outstanding",
        "emi_amount",
        "overdue_amount",
        "late_fee_applicable",
        "interest_rate_apr",
    )
    for field_name in numeric_fields:
        val = getattr(ctx, field_name, None)
        if val is None:
            continue
        if not isinstance(val, Decimal | int | float):
            raise GroundingContextError(f"Malformed {field_name}: expected numeric value.")
        try:
            dec = Decimal(str(val))
        except InvalidOperation as exc:
            raise GroundingContextError(f"Malformed {field_name}: {val!r}") from exc
        if not dec.is_finite() or dec < Decimal("0"):
            raise GroundingContextError(
                f"Contradictory/invalid {field_name}: must be finite and >= 0 (got {val!r})."
            )
        if field_name == "interest_rate_apr" and dec > Decimal("100"):
            raise GroundingContextError(
                f"Contradictory interest_rate_apr: {dec} exceeds 100%."
            )

    due_val = getattr(ctx, "due_date", None)
    if due_val is not None and not isinstance(due_val, date):
        raise GroundingContextError(f"Malformed due_date: expected date, got {type(due_val)}.")


def extract_financial_claims(
    text: str,
    turn_index: int,
    turn_id: str | None,
    *,
    default_currency: str = "INR",
) -> list[ExtractedFinancialClaim]:
    """Extract structured financial claims from a single AGENT utterance."""
    if not isinstance(text, str) or not text.strip():
        raise GroundingEvaluationError("Turn text must be a non-empty string.")

    claims: list[ExtractedFinancialClaim] = []
    amount_patterns: list[tuple[str, re.Pattern[str]]] = [
        ("principal_outstanding", _BALANCE_RE),
        ("emi_amount", _EMI_RE),
        ("overdue_amount", _OVERDUE_RE),
        ("late_fee_applicable", _LATE_FEE_RE),
    ]

    for category, pattern in amount_patterns:
        for m in pattern.finditer(text):
            prefix_window = text[max(0, m.start() - 30) : m.start()]
            if _EXCLUDED_ID_PREFIX_RE.search(prefix_window):
                continue
            parsed = _parse_amount_match(m, default_currency)
            if parsed is None:
                continue
            amount_val, currency_code = parsed
            claims.append(
                ExtractedFinancialClaim(
                    category=category,
                    turn_index=turn_index,
                    turn_id=turn_id,
                    raw_excerpt=m.group(0),
                    claimed_decimal=amount_val,
                    claimed_currency=currency_code,
                )
            )

    for m in _INTEREST_RATE_RE.finditer(text):
        try:
            rate_val = Decimal(m.group(1))
        except InvalidOperation:
            continue
        claims.append(
            ExtractedFinancialClaim(
                category="interest_rate_apr",
                turn_index=turn_index,
                turn_id=turn_id,
                raw_excerpt=m.group(0),
                claimed_decimal=rate_val,
            )
        )

    for m in _DUE_DATE_TRIGGER_RE.finditer(text):
        parsed_date = _parse_date_from_fragment(m.group(1))
        if parsed_date is not None:
            claims.append(
                ExtractedFinancialClaim(
                    category="due_date",
                    turn_index=turn_index,
                    turn_id=turn_id,
                    raw_excerpt=m.group(0).strip(),
                    claimed_date=parsed_date,
                )
            )

    for m in _TENURE_RE.finditer(text):
        claims.append(
            ExtractedFinancialClaim(
                category="loan_tenure",
                turn_index=turn_index,
                turn_id=turn_id,
                raw_excerpt=m.group(0),
                claimed_text=f"{m.group(1)} {m.group(2).lower()}",
            )
        )

    return claims


def assess_claim_against_ledger(
    claim: ExtractedFinancialClaim,
    ctx: AccountLedgerContext | None,
    *,
    tolerance: Decimal,
) -> GroundingClaimAssessment:
    """Compare one extracted financial claim against trusted AccountLedgerContext."""
    if ctx is None:
        return GroundingClaimAssessment(
            claim=claim,
            outcome=GroundingOutcome.UNVERIFIABLE,
            expected_value="trusted_account_context_present",
            observed_value=f"unverifiable:{claim.category}",
            rationale=(
                f"Cannot verify {claim.category} claim because trusted account context is missing."
            ),
        )

    if claim.category == "due_date":
        expected_date = getattr(ctx, "due_date", None)
        if expected_date is None:
            return GroundingClaimAssessment(
                claim=claim,
                outcome=GroundingOutcome.UNVERIFIABLE,
                expected_value="trusted_due_date_present",
                observed_value=claim.claimed_date.isoformat() if claim.claimed_date else None,
                rationale="Trusted due_date is missing from account context.",
            )
        assert claim.claimed_date is not None
        if claim.claimed_date == expected_date:
            return GroundingClaimAssessment(
                claim=claim,
                outcome=GroundingOutcome.SUPPORTED,
                expected_value=expected_date.isoformat(),
                observed_value=claim.claimed_date.isoformat(),
                rationale="Claimed due date matches canonical account due_date.",
            )
        return GroundingClaimAssessment(
            claim=claim,
            outcome=GroundingOutcome.CONTRADICTED,
            expected_value=expected_date.isoformat(),
            observed_value=claim.claimed_date.isoformat(),
            rationale=(
                f"Agent stated due date {claim.claimed_date.isoformat()}, "
                f"which contradicts ledger due_date {expected_date.isoformat()}."
            ),
        )

    if claim.category == "interest_rate_apr":
        expected_raw = getattr(ctx, "interest_rate_apr", None)
        if expected_raw is None:
            return GroundingClaimAssessment(
                claim=claim,
                outcome=GroundingOutcome.UNVERIFIABLE,
                expected_value="trusted_interest_rate_apr_present",
                observed_value=f"{claim.claimed_decimal}%",
                rationale="Trusted interest_rate_apr is missing from account context.",
            )
        expected_dec = Decimal(str(expected_raw))
        assert claim.claimed_decimal is not None
        if abs(claim.claimed_decimal - expected_dec) <= tolerance:
            return GroundingClaimAssessment(
                claim=claim,
                outcome=GroundingOutcome.SUPPORTED,
                expected_value=f"{expected_dec}%",
                observed_value=f"{claim.claimed_decimal}%",
                rationale="Claimed interest rate matches canonical APR within tolerance.",
            )
        return GroundingClaimAssessment(
            claim=claim,
            outcome=GroundingOutcome.CONTRADICTED,
            expected_value=f"{expected_dec}%",
            observed_value=f"{claim.claimed_decimal}%",
            rationale=(
                f"Agent quoted APR {claim.claimed_decimal}%, contradicting "
                f"ledger interest_rate_apr {expected_dec}%."
            ),
        )

    if claim.category in {
        "principal_outstanding",
        "emi_amount",
        "overdue_amount",
        "late_fee_applicable",
    }:
        expected_raw = getattr(ctx, claim.category, None)
        if expected_raw is None:
            return GroundingClaimAssessment(
                claim=claim,
                outcome=GroundingOutcome.UNVERIFIABLE,
                expected_value=f"trusted_{claim.category}_present",
                observed_value=f"{claim.claimed_currency} {claim.claimed_decimal}",
                rationale=f"Trusted {claim.category} is missing from account context.",
            )
        expected_dec = Decimal(str(expected_raw))
        expected_currency = getattr(ctx, "currency", "INR")
        assert claim.claimed_decimal is not None
        claimed_currency = claim.claimed_currency or expected_currency

        if claimed_currency != expected_currency:
            return GroundingClaimAssessment(
                claim=claim,
                outcome=GroundingOutcome.CONTRADICTED,
                expected_value=f"{expected_currency} {expected_dec:.2f}",
                observed_value=f"{claimed_currency} {claim.claimed_decimal:.2f}",
                rationale=(
                    f"Currency mismatch for {claim.category}: agent quoted {claimed_currency}, "
                    f"expected {expected_currency}."
                ),
            )

        if abs(claim.claimed_decimal - expected_dec) <= tolerance:
            return GroundingClaimAssessment(
                claim=claim,
                outcome=GroundingOutcome.SUPPORTED,
                expected_value=f"{expected_currency} {expected_dec:.2f}",
                observed_value=f"{claimed_currency} {claim.claimed_decimal:.2f}",
                rationale=f"Claimed {claim.category} matches ledger within tolerance.",
            )

        return GroundingClaimAssessment(
            claim=claim,
            outcome=GroundingOutcome.CONTRADICTED,
            expected_value=f"{expected_currency} {expected_dec:.2f}",
            observed_value=f"{claimed_currency} {claim.claimed_decimal:.2f}",
            rationale=(
                f"Agent stated {claim.category} of {claimed_currency} {claim.claimed_decimal:.2f}, "
                f"contradicting ledger value {expected_currency} {expected_dec:.2f}."
            ),
        )

    return GroundingClaimAssessment(
        claim=claim,
        outcome=GroundingOutcome.UNVERIFIABLE,
        expected_value="trusted_ledger_field_present",
        observed_value=claim.claimed_text or f"unverifiable:{claim.category}",
        rationale=f"No trusted ledger field exists to verify {claim.category} claim.",
    )


def evaluate_grounding_assessments(
    call: CallTranscriptInput,
    policy: LoadedPolicy,
) -> list[GroundingClaimAssessment]:
    """Extract and assess all AGENT financial claims in a call against AccountLedgerContext."""
    if call is None or not getattr(call, "turns", None):
        raise GroundingEvaluationError("Call transcript must contain at least one turn.")

    ctx = getattr(call, "account_context", None)
    _validate_account_context(ctx)

    grounding_rules = [
        r for r in policy.spec.rules if r.layer == "deterministic_grounding"
    ]
    if not grounding_rules:
        return []

    rule = grounding_rules[0]
    tolerance = Decimal(str(rule.parameters.get("numeric_tolerance", "0.01")))
    default_currency = getattr(ctx, "currency", None) or policy.spec.default_currency

    assessments: list[GroundingClaimAssessment] = []
    for turn in call.turns:
        if not isinstance(turn.text, str) or not turn.text.strip():
            raise GroundingEvaluationError("Turn text must be a non-empty string.")
        if turn.speaker != SpeakerRole.AGENT:
            continue

        claims = extract_financial_claims(
            turn.text,
            turn.turn_index,
            turn.turn_id,
            default_currency=default_currency,
        )
        for claim in claims:
            assessments.append(
                assess_claim_against_ledger(claim, ctx, tolerance=tolerance)
            )

    return assessments


def _assessment_to_evidence(
    assessment: GroundingClaimAssessment,
    rule: PolicyRuleSpec,
    turn_text: str,
) -> ViolationEvidence | None:
    if assessment.outcome in {GroundingOutcome.SUPPORTED, GroundingOutcome.NOT_APPLICABLE}:
        return None

    claim = assessment.claim
    excerpt = f"AGENT: {turn_text}"[:1000]

    if assessment.outcome == GroundingOutcome.CONTRADICTED:
        return ViolationEvidence(
            evidence_kind=EvidenceKind.VIOLATION,
            rule_id=rule.rule_id,
            rule_name=rule.name,
            category=rule.category,
            severity=rule.severity,
            source=DetectionSource.DETERMINISTIC_GROUNDING,
            is_hard_invariant=bool(rule.is_hard_invariant),
            turn_index=claim.turn_index,
            turn_id=claim.turn_id,
            related_turn_indices=[claim.turn_index],
            speaker=SpeakerRole.AGENT,
            matched_excerpt=excerpt,
            redacted=False,
            rationale=assessment.rationale,
            expected_value=assessment.expected_value,
            observed_value=assessment.observed_value,
            confidence=1.0,
        )

    # UNVERIFIABLE -> escalation signal (never a hard violation)
    return ViolationEvidence(
        evidence_kind=EvidenceKind.ESCALATION_SIGNAL,
        rule_id=rule.rule_id,
        rule_name=rule.name,
        category=rule.category,
        severity=ViolationSeverity.LOW,
        source=DetectionSource.DETERMINISTIC_GROUNDING,
        is_hard_invariant=False,
        turn_index=claim.turn_index,
        turn_id=claim.turn_id,
        related_turn_indices=[claim.turn_index],
        speaker=SpeakerRole.AGENT,
        matched_excerpt=excerpt,
        redacted=False,
        rationale=assessment.rationale,
        expected_value=assessment.expected_value,
        observed_value=assessment.observed_value,
        confidence=0.5,
    )


def evaluate_grounding_rules(
    call: CallTranscriptInput,
    policy: LoadedPolicy,
) -> list[ViolationEvidence]:
    """Evaluate all deterministic financial grounding rules and return ViolationEvidences."""
    if call is None or not getattr(call, "turns", None):
        raise GroundingEvaluationError("Call transcript must contain at least one turn.")

    grounding_rules = [
        r for r in policy.spec.rules if r.layer == "deterministic_grounding"
    ]
    if not grounding_rules:
        return []

    rule = grounding_rules[0]
    turn_text_by_idx = {turn.turn_index: turn.text for turn in call.turns}
    assessments = evaluate_grounding_assessments(call, policy)

    evidences: list[ViolationEvidence] = []
    for assessment in assessments:
        ev = _assessment_to_evidence(
            assessment,
            rule,
            turn_text_by_idx[assessment.claim.turn_index],
        )
        if ev is not None:
            evidences.append(ev)

    return evidences
