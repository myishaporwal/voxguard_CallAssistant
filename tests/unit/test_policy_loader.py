"""Unit tests for VoxGuard policy loader, canonical SHA-256 hashing, and strict validation."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from src.policies.loader import (
    DEFAULT_POLICIES_DIR,
    PolicyNotFoundError,
    PolicyRegistry,
    PolicyValidationError,
    load_policy_by_version,
    load_policy_from_path,
    load_policy_from_yaml_str,
)


def _base_policy_dict() -> dict:
    path = DEFAULT_POLICIES_DIR / "lending_voice_v1.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_loads_lending_voice_v1_and_validates_rule_lookup() -> None:
    loaded = load_policy_by_version("lending_voice_v1")
    assert loaded.spec.policy_version == "lending_voice_v1"
    assert len(loaded.policy_sha256) == 64
    assert loaded.policy_sha256 == loaded.policy_sha256.lower()
    assert len(loaded.rules_by_id) == 13
    assert loaded.get_rule("POL_DISC_001").parameters["max_agent_turns"] == 2
    assert loaded.get_rule("POL_ASR_001").decision_outcome == "ESCALATE"


def test_canonical_sha256_invariant_to_line_endings_key_order_comments_and_rule_order() -> None:
    raw_lf = (DEFAULT_POLICIES_DIR / "lending_voice_v1.yaml").read_text(encoding="utf-8")
    raw_crlf = raw_lf.replace("\n", "\r\n")

    # Reverse top-level key order, reverse rule list order, and inject YAML comments
    parsed = yaml.safe_load(raw_lf)
    reversed_rules = list(reversed(parsed["rules"]))
    reordered_dict = {k: parsed[k] for k in reversed(list(parsed.keys()))}
    reordered_dict["rules"] = reversed_rules
    reordered_yaml = "# Comment header\n" + yaml.safe_dump(reordered_dict, sort_keys=False)

    loaded_lf = load_policy_from_yaml_str(raw_lf)
    loaded_crlf = load_policy_from_yaml_str(raw_crlf)
    loaded_reordered = load_policy_from_yaml_str(reordered_yaml)

    assert loaded_lf.policy_sha256 == loaded_crlf.policy_sha256
    assert loaded_lf.policy_sha256 == loaded_reordered.policy_sha256


def test_canonical_sha256_changes_when_policy_semantics_change() -> None:
    base = _base_policy_dict()
    modified = copy.deepcopy(base)
    modified["rules"][0]["severity"] = "CRITICAL"

    h1 = load_policy_from_yaml_str(yaml.safe_dump(base)).policy_sha256
    h2 = load_policy_from_yaml_str(yaml.safe_dump(modified)).policy_sha256
    assert h1 != h2


def test_missing_policy_version_raises_without_silent_fallback(tmp_path: Path) -> None:
    with pytest.raises(PolicyNotFoundError, match="not found"):
        load_policy_by_version("lending_voice_v999")

    registry = PolicyRegistry(policies_dir=tmp_path)
    with pytest.raises(PolicyNotFoundError):
        registry.get("lending_voice_v1")


def test_path_traversal_and_version_mismatch_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(PolicyValidationError, match="Invalid policy_version"):
        load_policy_by_version("../lending_voice_v1")

    mismatched = tmp_path / "lending_voice_v2.yaml"
    mismatched.write_text(
        (DEFAULT_POLICIES_DIR / "lending_voice_v1.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(PolicyValidationError, match="version mismatch"):
        load_policy_by_version("lending_voice_v2", policies_dir=tmp_path)

    with pytest.raises(PolicyNotFoundError):
        load_policy_from_path(tmp_path / "nonexistent.yaml")


def test_duplicate_rule_ids_and_malformed_policies_are_rejected() -> None:
    with pytest.raises(PolicyValidationError, match="Malformed YAML"):
        load_policy_from_yaml_str("policy_version: [unclosed")

    with pytest.raises(PolicyValidationError, match="mapping"):
        load_policy_from_yaml_str("- just\n- a\n- list\n")

    # Duplicate rule_id
    dup = _base_policy_dict()
    dup["rules"].append(copy.deepcopy(dup["rules"][0]))
    with pytest.raises(PolicyValidationError, match="Duplicate rule_id"):
        load_policy_from_yaml_str(yaml.safe_dump(dup))

    # Unknown ASR escalation rule_id
    bad_asr = _base_policy_dict()
    bad_asr["decision_model"]["low_asr_confidence_escalation"]["rule_id"] = "POL_MISSING"
    with pytest.raises(PolicyValidationError, match="POL_MISSING"):
        load_policy_from_yaml_str(yaml.safe_dump(bad_asr))

    # Inverted regulatory time boundaries
    bad_time = _base_policy_dict()
    for rule in bad_time["rules"]:
        if rule["rule_id"] == "POL_REG_001":
            rule["parameters"]["allowed_local_start_time"] = "20:00:00"
            rule["parameters"]["allowed_local_end_time"] = "08:00:00"
    with pytest.raises(PolicyValidationError, match="must precede"):
        load_policy_from_yaml_str(yaml.safe_dump(bad_time))

    # Hybrid semantic component claiming is_hard_invariant=True rejected
    bad_hybrid = _base_policy_dict()
    for rule in bad_hybrid["rules"]:
        if rule["rule_id"] == "POL_SAFE_001":
            rule["semantic_component"]["is_hard_invariant"] = True
    with pytest.raises(PolicyValidationError, match="Policy schema validation failed"):
        load_policy_from_yaml_str(yaml.safe_dump(bad_hybrid))


def test_policy_registry_caches_validated_policy() -> None:
    registry = PolicyRegistry()
    first = registry.get("lending_voice_v1")
    second = registry.get("lending_voice_v1")
    assert first is second
