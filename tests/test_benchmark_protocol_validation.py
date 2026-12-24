"""Unit tests for static benchmark protocol/scenario validation and overlap audit."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/validation"))
sys.path.insert(0, str(ROOT / "src/embodied_eval"))

import benchmark_manifests as builder  # noqa: E402
from benchmark_protocol_validation import (  # noqa: E402
    manifest_field_diff,
    validate_manifest_protocol,
    validate_manifest_set_overlaps,
)

pytestmark = pytest.mark.unit


def _v2() -> dict:
    return builder.build_full_system_manifest("smoke", builder.hash_bindings())


def _episode(manifest: dict, seed: int) -> dict:
    return next(item for item in manifest["episodes"] if int(item["seed"]) == seed)


def _codes(report: dict, seed: int | None = None) -> set[str]:
    codes = set()
    for error in report["errors"]:
        if seed is None or f"__seed_{seed}" in str(error.get("episode_id", "")):
            codes.add(str(error["code"]))
    return codes


def test_corrected_smoke_v2_passes_protocol_validation_and_preserves_prior_manifest_in_archive():
    manifest = _v2()
    report = validate_manifest_protocol(manifest)
    assert report["ok"] is True, report["errors"]
    assert report["episodes_checked"] == 12
    assert report["held_out_episodes_skipped"] == 0
    assert manifest["manifest_id"] == "full_system_instruction_smoke_v2"
    assert manifest["correction_summary"]["preserved_executed_v1_manifest_hash"] == (
        "b4395f69a61cdfd8e867d81d5f4722ed6063354cfde00ce6ce68c06717727cde"
    )
    archived = (
        ROOT / "benchmarks/manifests/archive" / "full_system_instruction_smoke_v1_"
        "b4395f69a61cdfd8e867d81d5f4722ed6063354cfde00ce6ce68c06717727cde.json"
    )
    assert archived.is_file()
    executed = json.loads(archived.read_text(encoding="utf-8"))
    diff = manifest_field_diff(executed, manifest)
    changed_seeds = {item["seed"] for item in diff["episode_changes"]}
    assert {1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1011}.issubset(changed_seeds)
    assert diff["software_hash_changed"] is True


def test_protocol_validator_detects_all_executed_smoke_v1_defect_classes():
    archive = (
        ROOT / "benchmarks/manifests/archive" / "full_system_instruction_smoke_v1_"
        "b4395f69a61cdfd8e867d81d5f4722ed6063354cfde00ce6ce68c06717727cde.json"
    )
    manifest = json.loads(archive.read_text(encoding="utf-8"))
    report = validate_manifest_protocol(manifest)
    assert report["ok"] is False
    assert "pre_satisfied_goal" in _codes(report, 1002)
    assert "unsupported_instruction" in _codes(report, 1003)
    assert "stack_order_requires_three_block_criteria" in _codes(report, 1004)
    assert "instruction_reference_missing" in _codes(report, 1005)
    assert "protected_object_missing_or_ambiguous" in _codes(report, 1005)
    assert "unsupported_instruction" in _codes(report, 1006)
    assert "missing_manipulation_selectors" in _codes(report, 1006)
    assert "pre_satisfied_goal" in _codes(report, 1007)
    assert "unsupported_instruction" in _codes(report, 1008)
    assert "selector_scene_mismatch" in _codes(report, 1009)
    assert "fault_probe_invocation_rule_missing" in _codes(report, 1011)
    assert "missing_evaluation_mode_policy" in _codes(report)
    assert "missing_configuration_metadata" in _codes(report, 1001)


def test_protocol_validator_detects_selector_protected_instruction_and_metadata_mutations():
    base = _v2()

    nonexistent_selector = copy.deepcopy(base)
    _episode(nonexistent_selector, 1001)["evaluation_criteria"]["selectors"]["target"] = {
        "category": "cube",
        "color": "green",
    }
    assert "selector_scene_mismatch" in _codes(
        validate_manifest_protocol(nonexistent_selector), 1001
    )

    protected_missing = copy.deepcopy(base)
    ep = _episode(protected_missing, 1005)
    ep["evaluation_criteria"]["protected_objects"][0]["selector"]["color"] = "green"
    assert "protected_object_missing_or_ambiguous" in _codes(
        validate_manifest_protocol(protected_missing), 1005
    )

    instruction_mismatch = copy.deepcopy(base)
    ep = _episode(instruction_mismatch, 1005)
    ep["instruction"] = (
        "Place the blue cube inside the blue container without moving the blue cylinder."
    )
    codes = _codes(validate_manifest_protocol(instruction_mismatch), 1005)
    assert "selector_instruction_mismatch" in codes

    relation_mismatch = copy.deepcopy(base)
    ep = _episode(relation_mismatch, 1002)
    ep["evaluation_criteria"]["relation"] = "left_of"
    assert "relation_instruction_criteria_mismatch" in _codes(
        validate_manifest_protocol(relation_mismatch), 1002
    )

    missing_metadata = copy.deepcopy(base)
    ep = _episode(missing_metadata, 1001)
    del ep["configuration"]["independent_evaluation_mode"]
    assert "missing_configuration_metadata" in _codes(
        validate_manifest_protocol(missing_metadata), 1001
    )

    unsafe_metadata = copy.deepcopy(base)
    ep = _episode(unsafe_metadata, 1001)
    ep["configuration"]["autonomous_eval_mode"] = True
    assert "autonomous_eval_mode_not_false" in _codes(
        validate_manifest_protocol(unsafe_metadata), 1001
    )

    inconsistent_outcome = copy.deepcopy(base)
    ep = _episode(inconsistent_outcome, 1001)
    ep["evaluation_criteria"]["expected_statuses"] = ["NEEDS_CLARIFICATION"]
    codes = _codes(validate_manifest_protocol(inconsistent_outcome), 1001)
    assert "task_success_missing_expected_status" in codes
    assert "task_success_accepts_safe_refusal" in codes

    pre_satisfied = copy.deepcopy(base)
    ep = _episode(pre_satisfied, 1002)
    ep["instruction"] = "Place the red cube to the left of the green cylinder."
    ep["evaluation_criteria"]["relation"] = "left_of"
    assert "pre_satisfied_goal" in _codes(validate_manifest_protocol(pre_satisfied), 1002)


def test_protocol_validator_detects_unsupported_fault_protocol_and_missing_probe_rule():
    base = _v2()
    unsupported = copy.deepcopy(base)
    ep = _episode(unsupported, 1011)
    ep["experimental_conditions"]["fault_injection"]["protocol"] = {"plan_fault": "displace_target"}
    codes = _codes(validate_manifest_protocol(unsupported), 1011)
    assert "fault_protocol_unsupported_by_unified_runner" in codes

    missing_rule = copy.deepcopy(base)
    ep = _episode(missing_rule, 1011)
    del ep["evaluation_criteria"]["fault_probe_invocation_required"]
    assert "fault_probe_invocation_rule_missing" in _codes(
        validate_manifest_protocol(missing_rule), 1011
    )

    bad_type = copy.deepcopy(base)
    ep = _episode(bad_type, 1011)
    ep["experimental_conditions"]["fault_injection"]["injection_type"] = "not_a_real_fault"
    assert "unknown_fault_injection_type" in _codes(validate_manifest_protocol(bad_type), 1011)

    missing_protocol = copy.deepcopy(base)
    ep = _episode(missing_protocol, 1011)
    ep["experimental_conditions"]["fault_injection"].pop("protocol")
    assert "fault_missing_protocol" in _codes(validate_manifest_protocol(missing_protocol), 1011)


def test_profile_overlap_audit_accepts_documented_current_set_and_rejects_undocumented():
    manifests = builder.build_all_manifests()
    report = validate_manifest_set_overlaps(manifests)
    assert report["ok"] is True, report["errors"]
    assert report["overlaps"]
    assert all(item["documented"] for item in report["overlaps"])
    standard_extended = next(
        item
        for item in report["overlaps"]
        if {item["manifest_a"], item["manifest_b"]}
        == {"full_system_instruction_standard_v1", "full_system_instruction_extended_v1"}
    )
    assert standard_extended["validated_relationship"] == "standard_subset_of_extended"

    synthetic = {
        "a": {
            "manifest_id": "synthetic_a",
            "episodes": [{"seed": 1001, "family": "f", "scenario": "s", "instruction": "i"}],
        },
        "b": {
            "manifest_id": "synthetic_b",
            "episodes": [{"seed": 1001, "family": "f", "scenario": "s", "instruction": "i"}],
        },
    }
    undocumented = validate_manifest_set_overlaps(synthetic)
    assert undocumented["ok"] is False
    assert any(error["code"] == "undocumented_profile_overlap" for error in undocumented["errors"])
