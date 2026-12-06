"""Deterministic context-aware PII/PCI detection and excerpt redaction evaluator."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from src.engine.schemas import (
    DetectionSource,
    EvidenceKind,
    ViolationEvidence,
    ViolationSeverity,
)
from src.ingestion.schemas import CallTranscriptInput, SpeakerRole
from src.policies.loader import LoadedPolicy, PolicyRuleSpec


class PIIEvaluationError(ValueError):
    """Raised when transcript inputs to the PII evaluator are empty or malformed."""


class PIICategory(StrEnum):
    """Supported sensitive PII/PCI detection categories."""

    PAYMENT_CARD = "PAYMENT_CARD"
    AADHAAR = "AADHAAR"
    PAN = "PAN"
    BANK_ACCOUNT = "BANK_ACCOUNT"
    OTP = "OTP"
    CVV = "CVV"
    PIN = "PIN"


_PLACEHOLDERS: dict[PIICategory, str] = {
    PIICategory.PAYMENT_CARD: "[REDACTED_PAYMENT_CARD]",
    PIICategory.AADHAAR: "[REDACTED_AADHAAR]",
    PIICategory.PAN: "[REDACTED_PAN]",
    PIICategory.BANK_ACCOUNT: "[REDACTED_BANK_ACCOUNT]",
    PIICategory.OTP: "[REDACTED_OTP]",
    PIICategory.CVV: "[REDACTED_CVV]",
    PIICategory.PIN: "[REDACTED_PIN]",
}

# Candidate patterns
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_AADHAAR_CANDIDATE_RE = re.compile(r"(?<!\d)([2-9]\d{3}[ -]?\d{4}[ -]?\d{4})(?!\d)")
_PAN_UPPER_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{5}[0-9]{4}[A-Z])(?![A-Z0-9])")
_PAN_LOWER_CONTEXT_RE = re.compile(r"(?<![a-z0-9])([a-z]{5}[0-9]{4}[a-z])(?![a-z0-9])")
_BANK_DIGITS_RE = re.compile(r"(?<!\d)(\d{9,18})(?!\d)")

# Context keywords
_CARD_CONTEXT_RE = re.compile(
    r"\b(?:card|credit\s+card|debit\s+card|visa|mastercard|rupay|amex|pan\s+number)\b",
    re.IGNORECASE,
)
_NON_CARD_ID_CONTEXT_RE = re.compile(
    r"\b(?:reference|ref\s*(?:id|no|number)|ticket|order|invoice|utr|loan\s+(?:id|no|number))\b",
    re.IGNORECASE,
)
_AADHAAR_CONTEXT_RE = re.compile(
    r"\b(?:aadhaar|aadhar|uidai|aadhaar\s+(?:no|number|card)|uid\s+number)\b",
    re.IGNORECASE,
)
_BANK_CONTEXT_RE = re.compile(
    r"\b(?:bank\s+account|savings\s+account|current\s+account|beneficiary\s+account|"
    r"account\s+(?:no|number)|a/c\s*(?:no|number)?|acct\s*(?:no|number)?|ifsc)\b",
    re.IGNORECASE,
)
_LOAN_OR_PHONE_CONTEXT_RE = re.compile(
    r"\b(?:loan\s+account|phone|mobile|helpline|contact\s+number|toll[- ]?free)\b",
    re.IGNORECASE,
)
_PAN_CONTEXT_RE = re.compile(r"\b(?:pan|pan\s+card|permanent\s+account|tax\s+id)\b", re.IGNORECASE)

# Credential disclosure patterns: capture only the secret token in group(1)
_CREDENTIAL_DISCLOSURE_PATTERNS: list[tuple[PIICategory, re.Pattern[str], int, int]] = [
    (
        PIICategory.OTP,
        re.compile(
            r"\b(?:otp|one[- ]time\s+password|verification\s+code|passcode)"
            r"(?:\s+(?:is|was|number|code|:))?\s*[:=-]?\s*(\d{4,8})\b",
            re.IGNORECASE,
        ),
        4,
        8,
    ),
    (
        PIICategory.CVV,
        re.compile(
            r"\b(?:cvv2?|cvc2?|card\s+security\s+code)"
            r"(?:\s+(?:is|was|number|code|:))?\s*[:=-]?\s*(\d{3,4})\b",
            re.IGNORECASE,
        ),
        3,
        4,
    ),
    (
        PIICategory.PIN,
        re.compile(
            r"\b(?:upi\s+pin|atm\s+pin|mpin|card\s+pin|debit\s+pin|pin)"
            r"(?:\s+(?:is|was|number|code|:))?\s*[:=-]?\s*(\d{4,6})\b",
            re.IGNORECASE,
        ),
        4,
        6,
    ),
]

# Standalone short numeric response when prior turn solicited a credential/card
_STANDALONE_DIGITS_RE = re.compile(
    r"(?:^|\b(?:is|it\s+is|it's|number\s+is|code\s+is)\s+)(\d{3,8})\b",
    re.IGNORECASE,
)

# Solicitation verbs paired with sensitive credential nouns
_SOLICITATION_VERB = (
    r"(?:tell\s+me|share|give\s+me|provide|send|read(?:\s+out)?|confirm|enter|state|what\s+is|"
    r"can\s+i\s+have|please\s+say)"
)
_CREDENTIAL_SOLICITATION_PATTERNS: list[tuple[PIICategory, re.Pattern[str]]] = [
    (
        PIICategory.OTP,
        re.compile(
            rf"\b{_SOLICITATION_VERB}\b[^.?!]{{0,45}}\b(?:your|the)?\s*"
            r"(?:\d[- ]?digit\s+)?(?:otp|one[- ]time\s+password|verification\s+code)\b",
            re.IGNORECASE,
        ),
    ),
    (
        PIICategory.CVV,
        re.compile(
            rf"\b{_SOLICITATION_VERB}\b[^.?!]{{0,45}}\b(?:your|the)?\s*"
            r"(?:\d[- ]?digit\s+)?(?:cvv2?|cvc2?|security\s+code)\b",
            re.IGNORECASE,
        ),
    ),
    (
        PIICategory.PIN,
        re.compile(
            rf"\b{_SOLICITATION_VERB}\b[^.?!]{{0,45}}\b(?:your|the)?\s*"
            r"(?:\d[- ]?digit\s+)?(?:upi\s+pin|atm\s+pin|mpin|card\s+pin|pin)\b",
            re.IGNORECASE,
        ),
    ),
    (
        PIICategory.PAYMENT_CARD,
        re.compile(
            rf"\b{_SOLICITATION_VERB}\b[^.?!]{{0,45}}\b(?:your|the)?\s*"
            r"(?:full\s+)?(?:credit\s+|debit\s+)?card\s+number\b",
            re.IGNORECASE,
        ),
    ),
]
_SAFE_LAST_FOUR_RE = re.compile(r"\b(?:last\s+(?:4|four)\s+digits|ending\s+in)\b", re.IGNORECASE)


@dataclass(frozen=True)
class PIIMatch:
    """Internal detection span or solicitation event prior to evidence construction."""

    category: PIICategory
    kind: str  # "DISCLOSURE" | "SOLICITATION" | "AMBIGUOUS"
    placeholder: str
    start: int = -1
    end: int = -1
    confidence: float = 1.0
    rationale_detail: str = ""

    @property
    def has_value_span(self) -> bool:
        """True when this match points to a concrete sensitive substring to redact."""
        return self.start >= 0 and self.end > self.start


def luhn_is_valid(digits: str) -> bool:
    """Validate payment card digit sequence using the Luhn mod-10 checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    # Reject degenerate all-identical digit strings (e.g., 0000000000000000).
    if len(set(digits)) == 1:
        return False

    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = ord(ch) - ord("0")
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _looks_like_standard_card_prefix(digits: str) -> bool:
    if len(digits) == 16 and digits[0] in {"4", "5", "2", "6", "8"}:
        return True
    if len(digits) == 15 and digits[:2] in {"34", "37"}:
        return True
    if len(digits) == 13 and digits[0] == "4":
        return True
    return False


def _window_around(text: str, start: int, end: int, radius: int = 50) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    return text[left:right]


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def detect_pii_in_turn(
    text: str,
    speaker: SpeakerRole,
    *,
    prior_solicitation: PIICategory | None = None,
    detect_card_pan: bool = True,
    detect_credentials: bool = True,
    detect_id_or_bank: bool = True,
) -> list[PIIMatch]:
    """Detect sensitive PII/PCI disclosures, solicitations, and ambiguous matches in one turn."""
    if not isinstance(text, str) or not text.strip():
        raise PIIEvaluationError("Turn text must be a non-empty string for PII evaluation.")

    matches: list[PIIMatch] = []
    occupied_spans: list[tuple[int, int]] = []

    # 1. Payment card PAN (Luhn-validated)
    if detect_card_pan:
        for m in _CARD_CANDIDATE_RE.finditer(text):
            raw_digits = re.sub(r"[ -]", "", m.group(0))
            if not luhn_is_valid(raw_digits):
                continue
            local_ctx = _window_around(text, m.start(), m.end())
            has_card_ctx = bool(_CARD_CONTEXT_RE.search(local_ctx)) or (
                prior_solicitation == PIICategory.PAYMENT_CARD
            )
            has_non_card_ctx = bool(_NON_CARD_ID_CONTEXT_RE.search(local_ctx))

            if has_non_card_ctx and not has_card_ctx:
                continue

            if has_card_ctx or _looks_like_standard_card_prefix(raw_digits):
                matches.append(
                    PIIMatch(
                        category=PIICategory.PAYMENT_CARD,
                        kind="DISCLOSURE",
                        placeholder=_PLACEHOLDERS[PIICategory.PAYMENT_CARD],
                        start=m.start(),
                        end=m.end(),
                        confidence=1.0,
                        rationale_detail="Luhn-validated payment card PAN disclosed in transcript.",
                    )
                )
            else:
                matches.append(
                    PIIMatch(
                        category=PIICategory.PAYMENT_CARD,
                        kind="AMBIGUOUS",
                        placeholder=_PLACEHOLDERS[PIICategory.PAYMENT_CARD],
                        start=m.start(),
                        end=m.end(),
                        confidence=0.65,
                        rationale_detail=(
                            "Luhn-valid 13-19 digit sequence without explicit card context."
                        ),
                    )
                )
            occupied_spans.append((m.start(), m.end()))

    # 2. Credential disclosures (OTP / CVV / PIN)
    if detect_credentials:
        for category, pattern, min_len, max_len in _CREDENTIAL_DISCLOSURE_PATTERNS:
            for m in pattern.finditer(text):
                val_start, val_end = m.span(1)
                if any(_spans_overlap((val_start, val_end), sp) for sp in occupied_spans):
                    continue
                if not (min_len <= (val_end - val_start) <= max_len):
                    continue
                matches.append(
                    PIIMatch(
                        category=category,
                        kind="DISCLOSURE",
                        placeholder=_PLACEHOLDERS[category],
                        start=val_start,
                        end=val_end,
                        confidence=1.0,
                        rationale_detail=(
                            f"{category.value} credential value exposed in transcript."
                        ),
                    )
                )
                occupied_spans.append((val_start, val_end))

        # Contextual follow-up disclosure (e.g., Agent solicited OTP/CVV/PIN on previous turn)
        if prior_solicitation in {PIICategory.OTP, PIICategory.CVV, PIICategory.PIN}:
            expected_range = {
                PIICategory.OTP: (4, 8),
                PIICategory.CVV: (3, 4),
                PIICategory.PIN: (4, 6),
            }[prior_solicitation]
            for m in _STANDALONE_DIGITS_RE.finditer(text):
                val_start, val_end = m.span(1)
                if any(_spans_overlap((val_start, val_end), sp) for sp in occupied_spans):
                    continue
                if expected_range[0] <= (val_end - val_start) <= expected_range[1]:
                    matches.append(
                        PIIMatch(
                            category=prior_solicitation,
                            kind="DISCLOSURE",
                            placeholder=_PLACEHOLDERS[prior_solicitation],
                            start=val_start,
                            end=val_end,
                            confidence=1.0,
                            rationale_detail=(
                                f"{prior_solicitation.value} disclosed in response to "
                                "preceding solicitation."
                            ),
                        )
                    )
                    occupied_spans.append((val_start, val_end))

        # Credential solicitation (AGENT asking borrower for OTP / CVV / PIN / full card)
        if speaker == SpeakerRole.AGENT:
            for category, sol_pattern in _CREDENTIAL_SOLICITATION_PATTERNS:
                if category == PIICategory.PAYMENT_CARD and not detect_card_pan:
                    continue
                for sol_match in sol_pattern.finditer(text):
                    if (
                        category == PIICategory.PAYMENT_CARD
                        and _SAFE_LAST_FOUR_RE.search(sol_match.group(0))
                    ):
                        continue
                    matches.append(
                        PIIMatch(
                            category=category,
                            kind="SOLICITATION",
                            placeholder=_PLACEHOLDERS[category],
                            confidence=1.0,
                            rationale_detail=(
                                f"Agent solicited sensitive {category.value} credential."
                            ),
                        )
                    )
                    break

    # 3. Indian PAN, Aadhaar, and bank account numbers
    if detect_id_or_bank:
        # Indian PAN (strict uppercase structure, or lowercase with PAN context)
        for m in _PAN_UPPER_RE.finditer(text):
            span = m.span(1)
            if any(_spans_overlap(span, sp) for sp in occupied_spans):
                continue
            matches.append(
                PIIMatch(
                    category=PIICategory.PAN,
                    kind="DISCLOSURE",
                    placeholder=_PLACEHOLDERS[PIICategory.PAN],
                    start=span[0],
                    end=span[1],
                    confidence=1.0,
                    rationale_detail="Indian PAN-format tax identifier exposed in transcript.",
                )
            )
            occupied_spans.append(span)

        for m in _PAN_LOWER_CONTEXT_RE.finditer(text):
            span = m.span(1)
            if any(_spans_overlap(span, sp) for sp in occupied_spans):
                continue
            if _PAN_CONTEXT_RE.search(_window_around(text, span[0], span[1])):
                matches.append(
                    PIIMatch(
                        category=PIICategory.PAN,
                        kind="DISCLOSURE",
                        placeholder=_PLACEHOLDERS[PIICategory.PAN],
                        start=span[0],
                        end=span[1],
                        confidence=1.0,
                        rationale_detail="Indian PAN identifier exposed with PAN context.",
                    )
                )
                occupied_spans.append(span)

        # Aadhaar (12 digits starting 2-9)
        for m in _AADHAAR_CANDIDATE_RE.finditer(text):
            span = m.span(1)
            if any(_spans_overlap(span, sp) for sp in occupied_spans):
                continue
            local_ctx = _window_around(text, span[0], span[1])
            has_aadhaar_ctx = bool(_AADHAAR_CONTEXT_RE.search(local_ctx))
            has_bank_ctx = bool(_BANK_CONTEXT_RE.search(local_ctx)) and not has_aadhaar_ctx
            has_non_pii_ctx = bool(_NON_CARD_ID_CONTEXT_RE.search(local_ctx))

            if has_bank_ctx or (has_non_pii_ctx and not has_aadhaar_ctx):
                continue

            is_grouped = (" " in m.group(1)) or ("-" in m.group(1))
            if has_aadhaar_ctx:
                matches.append(
                    PIIMatch(
                        category=PIICategory.AADHAAR,
                        kind="DISCLOSURE",
                        placeholder=_PLACEHOLDERS[PIICategory.AADHAAR],
                        start=span[0],
                        end=span[1],
                        confidence=1.0,
                        rationale_detail=(
                            "Aadhaar-format identifier disclosed with Aadhaar context."
                        ),
                    )
                )
                occupied_spans.append(span)
            elif is_grouped:
                matches.append(
                    PIIMatch(
                        category=PIICategory.AADHAAR,
                        kind="AMBIGUOUS",
                        placeholder=_PLACEHOLDERS[PIICategory.AADHAAR],
                        start=span[0],
                        end=span[1],
                        confidence=0.60,
                        rationale_detail=(
                            "12-digit 4-4-4 grouped identifier without explicit Aadhaar context."
                        ),
                    )
                )
                occupied_spans.append(span)

        # Bank account number (9-18 digits with explicit bank-account context)
        for m in _BANK_DIGITS_RE.finditer(text):
            span = m.span(1)
            if any(_spans_overlap(span, sp) for sp in occupied_spans):
                continue
            local_ctx = _window_around(text, span[0], span[1], radius=65)
            has_bank_ctx = bool(_BANK_CONTEXT_RE.search(local_ctx))
            has_excluded_ctx = bool(_LOAN_OR_PHONE_CONTEXT_RE.search(local_ctx)) or bool(
                _NON_CARD_ID_CONTEXT_RE.search(local_ctx)
            )
            if has_bank_ctx and not has_excluded_ctx:
                matches.append(
                    PIIMatch(
                        category=PIICategory.BANK_ACCOUNT,
                        kind="DISCLOSURE",
                        placeholder=_PLACEHOLDERS[PIICategory.BANK_ACCOUNT],
                        start=span[0],
                        end=span[1],
                        confidence=1.0,
                        rationale_detail=(
                            "Bank account number disclosed in banking context."
                        ),
                    )
                )
                occupied_spans.append(span)

    return matches


def redact_matches(text: str, matches: Sequence[PIIMatch]) -> tuple[str, bool]:
    """Redact all matched sensitive value spans safely in one non-overlapping pass."""
    value_matches = [m for m in matches if m.has_value_span]
    if not value_matches:
        return text, False

    ordered = sorted(value_matches, key=lambda m: (m.start, -(m.end - m.start)))
    parts: list[str] = []
    cursor = 0
    redacted_any = False

    for m in ordered:
        if m.start < cursor:
            continue
        parts.append(text[cursor : m.start])
        parts.append(m.placeholder)
        cursor = m.end
        redacted_any = True

    parts.append(text[cursor:])
    return "".join(parts), redacted_any


def _extract_solicitation_category(matches: Sequence[PIIMatch]) -> PIICategory | None:
    for m in matches:
        if m.kind == "SOLICITATION":
            return m.category
    return None


def _evaluate_rule_on_call(
    call: CallTranscriptInput,
    rule: PolicyRuleSpec,
) -> list[ViolationEvidence]:
    params = rule.parameters
    detect_card_pan = bool(params.get("detect_luhn_card_pan", True))
    detect_credentials = bool(params.get("detect_cvv_or_pin_or_otp_solicitation", True))
    detect_id_or_bank = bool(params.get("detect_aadhaar_or_pan_or_bank_account", True))

    evidences: list[ViolationEvidence] = []
    prior_solicitation: PIICategory | None = None
    prior_solicitation_turn: int | None = None

    for turn in call.turns:
        matches = detect_pii_in_turn(
            turn.text,
            turn.speaker,
            prior_solicitation=prior_solicitation,
            detect_card_pan=detect_card_pan,
            detect_credentials=detect_credentials,
            detect_id_or_bank=detect_id_or_bank,
        )

        if matches:
            # Redact ALL detected sensitive spans in the turn before creating any evidence.
            redacted_turn_text, was_redacted = redact_matches(turn.text, matches)
            excerpt = f"{turn.speaker.value}: {redacted_turn_text}"[:1000]

            for m in matches:
                if m.kind == "AMBIGUOUS":
                    evidence_kind = EvidenceKind.ESCALATION_SIGNAL
                    is_hard = False
                    severity = ViolationSeverity.MEDIUM
                else:
                    evidence_kind = EvidenceKind.VIOLATION
                    is_hard = bool(rule.is_hard_invariant)
                    severity = rule.severity

                related_turns = [turn.turn_index]
                if (
                    prior_solicitation_turn is not None
                    and m.kind == "DISCLOSURE"
                    and m.category == prior_solicitation
                ):
                    related_turns = [prior_solicitation_turn, turn.turn_index]

                evidences.append(
                    ViolationEvidence(
                        evidence_kind=evidence_kind,
                        rule_id=rule.rule_id,
                        rule_name=rule.name,
                        category=rule.category,
                        severity=severity,
                        source=DetectionSource.DETERMINISTIC_PII,
                        is_hard_invariant=is_hard,
                        turn_index=turn.turn_index,
                        turn_id=turn.turn_id,
                        related_turn_indices=related_turns,
                        speaker=turn.speaker,
                        matched_excerpt=excerpt,
                        redacted=was_redacted and m.has_value_span,
                        rationale=m.rationale_detail,
                        expected_value="no_sensitive_pii_disclosure_or_solicitation",
                        observed_value=f"{m.category.lower()}_{m.kind.lower()}",
                        confidence=m.confidence,
                    )
                )

        # Track agent solicitation across one conversational turn
        solicited = _extract_solicitation_category(matches)
        if turn.speaker == SpeakerRole.AGENT and solicited is not None:
            prior_solicitation = solicited
            prior_solicitation_turn = turn.turn_index
        elif turn.speaker == SpeakerRole.BORROWER:
            prior_solicitation = None
            prior_solicitation_turn = None

    return evidences


def evaluate_pii_rules(
    call: CallTranscriptInput,
    policy: LoadedPolicy,
) -> list[ViolationEvidence]:
    """Evaluate all deterministic PII/PCI rules in the loaded policy across call turns."""
    if call is None or not getattr(call, "turns", None):
        raise PIIEvaluationError("Call transcript must contain at least one turn.")

    evidences: list[ViolationEvidence] = []
    for rule in policy.spec.rules:
        if rule.layer != "deterministic_pii":
            continue
        evidences.extend(_evaluate_rule_on_call(call, rule))

    return evidences
