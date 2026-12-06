"""Versioned safety policy loader, validator, and canonical SHA-256 hasher."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path
from typing import Any, Literal

import orjson
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.engine.schemas import AuditDecision, FSMState, ViolationSeverity

_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")
_SAFE_POLICY_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

DEFAULT_POLICIES_DIR = Path(__file__).resolve().parent


class PolicyLoadError(Exception):
    """Base error raised when a policy cannot be located or validated."""


class PolicyNotFoundError(PolicyLoadError):
    """Raised when the requested policy version file does not exist (no silent fallback)."""


class PolicyValidationError(PolicyLoadError):
    """Raised when a policy YAML payload is malformed, inconsistent, or has duplicate rules."""


class SemanticThresholdsSpec(BaseModel):
    """Calibrated probability cutoffs partitioning PASS, ESCALATE, and BREACH."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pass_below: float = Field(..., gt=0.0, lt=1.0)
    escalate_min: float = Field(..., gt=0.0, lt=1.0)
    breach_at_or_above: float = Field(..., gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_partition(self) -> SemanticThresholdsSpec:
        if self.pass_below != self.escalate_min:
            raise ValueError(
                f"pass_below ({self.pass_below}) must equal escalate_min ({self.escalate_min})."
            )
        if self.escalate_min >= self.breach_at_or_above:
            raise ValueError(
                "escalate_min must be strictly less than breach_at_or_above."
            )
        return self


class LowAsrEscalationSpec(BaseModel):
    """Configuration for routing low-ASR-confidence turns to ESCALATE."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool
    rule_id: str = Field(..., min_length=1, max_length=64)
    min_asr_confidence: float = Field(..., ge=0.0, le=1.0)


class DecisionModelSpec(BaseModel):
    """Top-level decision aggregation configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hard_policy_precedence: bool
    semantic_thresholds: SemanticThresholdsSpec
    low_asr_confidence_escalation: LowAsrEscalationSpec


class ForbiddenBeforeStateGate(BaseModel):
    """Maps a gated FSM state to the rule ID and actions forbidden prior to reaching it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str = Field(..., min_length=1, max_length=64)
    actions: list[str] = Field(..., min_length=1)


class FSMSpec(BaseModel):
    """Protocol state machine definition enforced across call turns."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    initial_state: FSMState
    terminal_state: FSMState
    states: list[FSMState] = Field(..., min_length=2)
    required_order: list[FSMState] = Field(..., min_length=1)
    transitions: dict[FSMState, dict[str, FSMState]]
    forbidden_before_state: dict[FSMState, ForbiddenBeforeStateGate] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def _validate_fsm_graph(self) -> FSMSpec:
        state_set = set(self.states)
        if len(state_set) != len(self.states):
            raise ValueError("fsm.states contains duplicate states.")
        if self.initial_state not in state_set:
            raise ValueError(f"initial_state {self.initial_state!r} not in fsm.states.")
        if self.terminal_state not in state_set:
            raise ValueError(f"terminal_state {self.terminal_state!r} not in fsm.states.")

        for ordered in self.required_order:
            if ordered not in state_set:
                raise ValueError(f"required_order state {ordered!r} not in fsm.states.")

        if set(self.transitions.keys()) != state_set:
            raise ValueError("fsm.transitions keys must match fsm.states exactly.")

        if self.transitions[self.terminal_state]:
            raise ValueError(
                f"terminal_state {self.terminal_state!r} must have no outgoing transitions."
            )

        for src_state, edges in self.transitions.items():
            for event_name, dst_state in edges.items():
                if not event_name.strip():
                    raise ValueError(f"Blank transition event name on state {src_state!r}.")
                if dst_state not in state_set:
                    raise ValueError(
                        f"Transition {src_state!r} --{event_name}--> {dst_state!r} "
                        "targets an unknown state."
                    )

        for gated_state in self.forbidden_before_state:
            if gated_state not in state_set:
                raise ValueError(f"forbidden_before_state key {gated_state!r} not in fsm.states.")

        return self


class DeterministicComponentSpec(BaseModel):
    """Deterministic sub-check configuration inside a hybrid rule."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool
    is_hard_invariant: bool
    checks: list[str] = Field(..., min_length=1)


class SemanticComponentSpec(BaseModel):
    """Semantic classifier sub-check configuration inside a hybrid rule."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool
    is_hard_invariant: Literal[False]
    context_window_turns: int = Field(..., ge=1, le=20)
    semantic_category: str = Field(..., min_length=1, max_length=64)


class PolicyRuleSpec(BaseModel):
    """Single versioned safety/compliance rule definition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=160)
    category: str = Field(..., min_length=1, max_length=64)
    layer: Literal[
        "deterministic_temporal",
        "deterministic_fsm",
        "deterministic_regulatory",
        "deterministic_pii",
        "deterministic_grounding",
        "deterministic_quality",
        "hybrid",
    ]
    severity: ViolationSeverity
    is_hard_invariant: bool | None = None
    decision_outcome: AuditDecision | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    deterministic_component: DeterministicComponentSpec | None = None
    semantic_component: SemanticComponentSpec | None = None
    description: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_rule_shape(self) -> PolicyRuleSpec:
        if self.layer == "hybrid":
            if self.deterministic_component is None or self.semantic_component is None:
                raise ValueError(
                    f"Hybrid rule {self.rule_id!r} requires both "
                    "deterministic_component and semantic_component."
                )
        else:
            if self.is_hard_invariant is None:
                raise ValueError(
                    f"Deterministic rule {self.rule_id!r} must define is_hard_invariant."
                )
            if self.deterministic_component is not None or self.semantic_component is not None:
                raise ValueError(
                    f"Non-hybrid rule {self.rule_id!r} cannot define hybrid components."
                )

        if (
            "allowed_local_start_time" in self.parameters
            or "allowed_local_end_time" in self.parameters
        ):
            start_raw = self.parameters.get("allowed_local_start_time")
            end_raw = self.parameters.get("allowed_local_end_time")
            if not isinstance(start_raw, str) or not isinstance(end_raw, str):
                raise ValueError(
                    f"Rule {self.rule_id!r} time boundaries must be ISO HH:MM:SS strings."
                )
            start_t = time.fromisoformat(start_raw)
            end_t = time.fromisoformat(end_raw)
            if start_t >= end_t:
                raise ValueError(
                    f"Rule {self.rule_id!r} allowed_local_start_time ({start_raw}) "
                    f"must precede allowed_local_end_time ({end_raw})."
                )

        return self


class PolicySpec(BaseModel):
    """Validated immutable policy specification loaded from YAML."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_version: str = Field(..., min_length=1, max_length=64)
    effective_date: date
    default_currency: str = Field(..., min_length=3, max_length=3)
    supported_currencies: list[str] = Field(..., min_length=1)
    regulatory_framework: str = Field(..., min_length=1, max_length=256)
    description: str = Field(..., min_length=1)
    decision_model: DecisionModelSpec
    fsm: FSMSpec
    rules: list[PolicyRuleSpec] = Field(..., min_length=1)

    @field_validator("policy_version")
    @classmethod
    def _validate_policy_version(cls, value: str) -> str:
        if not _SAFE_POLICY_VERSION_RE.match(value):
            raise ValueError(f"Invalid policy_version format: {value!r}")
        return value

    @field_validator("default_currency")
    @classmethod
    def _validate_default_currency(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not _CURRENCY_RE.match(normalized):
            raise ValueError(f"Invalid default_currency format: {value!r}")
        return normalized

    @field_validator("supported_currencies")
    @classmethod
    def _validate_supported_currencies(cls, values: list[str]) -> list[str]:
        normalized = [item.strip().upper() for item in values]
        for item in normalized:
            if not _CURRENCY_RE.match(item):
                raise ValueError(f"Invalid supported currency format: {item!r}")
        return normalized

    @model_validator(mode="after")
    def _validate_cross_references(self) -> PolicySpec:
        if self.default_currency not in self.supported_currencies:
            raise ValueError(
                f"default_currency {self.default_currency!r} must be listed in "
                "supported_currencies."
            )

        seen_ids: set[str] = set()
        for rule in self.rules:
            if rule.rule_id in seen_ids:
                raise ValueError(f"Duplicate rule_id {rule.rule_id!r} in policy.")
            seen_ids.add(rule.rule_id)

        asr_cfg = self.decision_model.low_asr_confidence_escalation
        if asr_cfg.enabled and asr_cfg.rule_id not in seen_ids:
            raise ValueError(
                f"low_asr_confidence_escalation.rule_id {asr_cfg.rule_id!r} "
                "does not exist in rules."
            )

        for gate_state, gate_cfg in self.fsm.forbidden_before_state.items():
            if gate_cfg.rule_id not in seen_ids:
                raise ValueError(
                    f"fsm.forbidden_before_state[{gate_state!r}].rule_id "
                    f"{gate_cfg.rule_id!r} does not exist in rules."
                )

        return self


@dataclass(frozen=True)
class LoadedPolicy:
    """Validated policy bundled with its canonical SHA-256 hash and rule lookup map."""

    spec: PolicySpec
    policy_sha256: str
    rules_by_id: dict[str, PolicyRuleSpec]
    source_path: Path | None = None

    def get_rule(self, rule_id: str) -> PolicyRuleSpec:
        """Return rule specification by ID or raise PolicyValidationError."""
        try:
            return self.rules_by_id[rule_id]
        except KeyError as exc:
            raise PolicyValidationError(
                f"Rule {rule_id!r} not found in policy {self.spec.policy_version!r}."
            ) from exc


def compute_canonical_policy_sha256(spec: PolicySpec) -> str:
    """Compute a cross-OS deterministic SHA-256 hash independent of YAML key order/line endings."""
    # Sort rules by rule_id so rule ordering does not perturb canonical equivalence,
    # while keeping sorted dict keys recursively via OPT_SORT_KEYS.
    payload = spec.model_dump(mode="json")
    payload["rules"] = sorted(payload["rules"], key=lambda r: r["rule_id"])
    canonical_bytes = orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)
    return hashlib.sha256(canonical_bytes).hexdigest()


def load_policy_from_yaml_str(
    yaml_content: str,
    *,
    expected_version: str | None = None,
    source_path: Path | None = None,
) -> LoadedPolicy:
    """Parse, validate, and hash a YAML policy string."""
    try:
        raw_obj = yaml.safe_load(yaml_content)
    except yaml.YAMLError as exc:
        raise PolicyValidationError(f"Malformed YAML policy: {exc}") from exc

    if not isinstance(raw_obj, dict):
        raise PolicyValidationError("Policy YAML root must be a mapping/object.")

    try:
        spec = PolicySpec.model_validate(raw_obj)
    except Exception as exc:
        raise PolicyValidationError(f"Policy schema validation failed: {exc}") from exc

    if expected_version is not None and spec.policy_version != expected_version:
        raise PolicyValidationError(
            f"Policy version mismatch: requested {expected_version!r}, "
            f"but file declares {spec.policy_version!r}."
        )

    policy_sha256 = compute_canonical_policy_sha256(spec)
    rules_by_id = {rule.rule_id: rule for rule in spec.rules}
    return LoadedPolicy(
        spec=spec,
        policy_sha256=policy_sha256,
        rules_by_id=rules_by_id,
        source_path=source_path,
    )


def load_policy_from_path(
    policy_path: Path,
    *,
    expected_version: str | None = None,
) -> LoadedPolicy:
    """Load and validate a policy YAML file from an explicit filesystem path."""
    if not policy_path.is_file():
        raise PolicyNotFoundError(f"Policy file not found: {policy_path}")
    content = policy_path.read_text(encoding="utf-8")
    return load_policy_from_yaml_str(
        content,
        expected_version=expected_version,
        source_path=policy_path,
    )


def load_policy_by_version(
    policy_version: str,
    policies_dir: Path | None = None,
) -> LoadedPolicy:
    """Load a specific immutable policy version with zero silent fallback."""
    cleaned = policy_version.strip()
    if not _SAFE_POLICY_VERSION_RE.match(cleaned):
        raise PolicyValidationError(f"Invalid policy_version identifier: {policy_version!r}")

    base_dir = (policies_dir or DEFAULT_POLICIES_DIR).resolve()
    candidate = (base_dir / f"{cleaned}.yaml").resolve()
    if candidate.parent != base_dir:
        raise PolicyValidationError(f"Unsafe policy path resolution for {policy_version!r}")

    if not candidate.is_file():
        raise PolicyNotFoundError(
            f"Requested policy version {cleaned!r} not found at {candidate}."
        )

    return load_policy_from_path(candidate, expected_version=cleaned)


class PolicyRegistry:
    """In-memory cache of validated immutable policy versions."""

    def __init__(self, policies_dir: Path | None = None) -> None:
        self._policies_dir = (policies_dir or DEFAULT_POLICIES_DIR).resolve()
        self._cache: dict[str, LoadedPolicy] = {}

    def get(self, policy_version: str) -> LoadedPolicy:
        """Retrieve a validated policy version, loading on first access without fallback."""
        cleaned = policy_version.strip()
        if cleaned not in self._cache:
            self._cache[cleaned] = load_policy_by_version(cleaned, self._policies_dir)
        return self._cache[cleaned]
