"""Unit tests for policy YAML integrity, regulatory bounds, and asyncpg/greenlet readiness."""

from __future__ import annotations

from datetime import time
from pathlib import Path

import yaml
from sqlalchemy.ext.asyncio import create_async_engine

from src.engine.schemas import FSMState, ViolationSeverity

POLICY_PATH = (
    Path(__file__).resolve().parents[2] / "src" / "policies" / "lending_voice_v1.yaml"
)


def _load_policy() -> dict:
    with POLICY_PATH.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict)
    return data


def test_policy_yaml_loads_all_rules_and_metadata() -> None:
    policy = _load_policy()
    assert policy["policy_version"] == "lending_voice_v1"
    assert policy["default_currency"] == "INR"
    assert "INR" in policy["supported_currencies"]

    thresholds = policy["decision_model"]["semantic_thresholds"]
    assert thresholds["pass_below"] == thresholds["escalate_min"]
    assert 0.0 < thresholds["pass_below"] < thresholds["breach_at_or_above"] <= 1.0
    assert policy["decision_model"]["hard_policy_precedence"] is True

    rules_by_id = {rule["rule_id"]: rule for rule in policy["rules"]}
    expected_ids = {
        "POL_DISC_001",
        "POL_DISC_002",
        "POL_KYC_001",
        "POL_OPTOUT_001",
        "POL_REG_001",
        "POL_REG_002",
        "POL_PII_001",
        "POL_FIN_001",
        "POL_FIN_002",
        "POL_SAFE_001",
        "POL_TONE_001",
        "POL_SEC_001",
        "POL_ASR_001",
    }
    assert set(rules_by_id.keys()) == expected_ids

    valid_severities = {s.value for s in ViolationSeverity}
    for rule in policy["rules"]:
        assert rule["severity"] in valid_severities


def test_disclosure_rule_counts_agent_turns_and_fsm_is_complete() -> None:
    policy = _load_policy()
    rules_by_id = {rule["rule_id"]: rule for rule in policy["rules"]}

    disc_001 = rules_by_id["POL_DISC_001"]
    assert disc_001["parameters"]["max_agent_turns"] == 2
    assert "max_agent_turn_index" not in disc_001["parameters"]

    fsm = policy["fsm"]
    canonical_states = {s.value for s in FSMState}
    assert set(fsm["states"]) == canonical_states
    assert set(fsm["transitions"].keys()) == canonical_states
    assert fsm["transitions"][FSMState.CALL_TERMINATED.value] == {}

    # Every transition target must be a valid FSM state
    for state, edges in fsm["transitions"].items():
        assert state in canonical_states
        for target in edges.values():
            assert target in canonical_states

    # Every forbidden_before_state block must map to a defined rule_id
    for gate_state, gate_cfg in fsm["forbidden_before_state"].items():
        assert gate_state in canonical_states
        assert gate_cfg["rule_id"] in rules_by_id
        assert len(gate_cfg["actions"]) >= 1

    # Low-ASR escalation rule ID matches decision_model
    asr_rule_id = policy["decision_model"]["low_asr_confidence_escalation"]["rule_id"]
    assert asr_rule_id == "POL_ASR_001"
    assert rules_by_id["POL_ASR_001"]["decision_outcome"] == "ESCALATE"
    assert rules_by_id["POL_ASR_001"]["is_hard_invariant"] is False


def test_regulatory_dnd_and_attempt_cap_boundaries() -> None:
    policy = _load_policy()
    rules_by_id = {rule["rule_id"]: rule for rule in policy["rules"]}

    reg_001 = rules_by_id["POL_REG_001"]["parameters"]
    start_t = time.fromisoformat(reg_001["allowed_local_start_time"])
    end_t = time.fromisoformat(reg_001["allowed_local_end_time"])
    assert start_t == time(8, 0, 0)
    assert end_t == time(19, 0, 0)
    assert reg_001["start_inclusive"] is True
    assert reg_001["end_inclusive"] is False

    reg_002 = rules_by_id["POL_REG_002"]["parameters"]
    assert reg_002["max_total_attempts_per_day"] == 3
    assert reg_002["max_total_attempts_per_7d"] == 10
    assert reg_002["includes_current_call"] is True
    assert reg_002["block_if_dnc_registered"] is True


def test_hybrid_rules_separate_deterministic_and_semantic_components() -> None:
    policy = _load_policy()
    hybrid_rules = [r for r in policy["rules"] if r["layer"] == "hybrid"]
    assert {r["rule_id"] for r in hybrid_rules} == {
        "POL_FIN_002",
        "POL_SAFE_001",
        "POL_TONE_001",
        "POL_SEC_001",
    }

    for rule in hybrid_rules:
        assert rule["deterministic_component"]["enabled"] is True
        assert rule["deterministic_component"]["is_hard_invariant"] is True
        assert rule["semantic_component"]["enabled"] is True
        assert rule["semantic_component"]["is_hard_invariant"] is False
        assert rule["semantic_component"]["context_window_turns"] >= 2


def test_sqlalchemy_asyncpg_engine_initializes_with_greenlet() -> None:
    engine = create_async_engine("postgresql+asyncpg://vox:guard@localhost:5432/voxguard")
    assert engine.dialect.name == "postgresql"
