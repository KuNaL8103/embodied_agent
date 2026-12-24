"""Unit tests for versioned benchmark manifests, hashing and validation."""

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

from embodied_eval.benchmark_manifest import (  # noqa: E402
    ABLATION_CONFIGS,
    DEFERRED_FAULT_FAMILIES,
    DEVELOPMENT_SEEDS,
    HELD_OUT_SEEDS,
    ManifestError,
    canonical_hash,
    episode_allowed_in_mode,
    finalize_manifest,
    manifest_compatible_with_record,
    validate_manifest,
    verify_live_hashes,
)

pytestmark = pytest.mark.unit


def _rehash(manifest: dict) -> dict:
    manifest.pop("manifest_hash", None)
    manifest["manifest_hash"] = canonical_hash(manifest)
    return manifest


def test_all_manifests_build_deterministically_with_required_profiles_and_counts():
    first = builder.build_all_manifests()
    second = builder.build_all_manifests()
    assert set(first) == set(second)
    assert len(first) == 8
    for filename, manifest in first.items():
        assert manifest["manifest_hash"] == second[filename]["manifest_hash"]
        summary = validate_manifest(manifest, execution_mode=None)
        assert summary["manifest_hash"] == manifest["manifest_hash"]
        assert summary["episode_count"] == len(manifest["episodes"])
        assert manifest["manifest_status"] == "FROZEN_BEFORE_EXECUTION"
        ids = [item["episode_id"] for item in manifest["episodes"]]
        assert len(set(ids)) == len(ids)
        for item in manifest["episodes"]:
            assert item["suite"] == manifest["suite"]
            assert item["profile"] == manifest["profile"]
            if item["split"] == "development":
                assert item["seed"] in DEVELOPMENT_SEEDS
            else:
                assert item["seed"] in HELD_OUT_SEEDS
                assert item["split"] == "held_out"
    smoke = validate_manifest(
        first["full_system_instruction_smoke_v2.json"], execution_mode="development"
    )
    assert smoke["episode_count"] == 12
    assert smoke["development_episode_count"] == 12
    assert len(smoke["family_counts"]) >= 6
    assert smoke["manifest_id"] == "full_system_instruction_smoke_v2"
    assert smoke["manifest_version"] == 2
    smoke_manifest = first["full_system_instruction_smoke_v2.json"]
    assert smoke_manifest["evaluation_mode_policy"]["autonomous_nodes_eval_mode"] is False
    assert smoke_manifest["protocol_revision"] == "smoke_v2_protocol_corrections"
    assert all(
        episode["configuration"]["independent_evaluation_mode"] == "evaluator_ground_truth"
        and episode["configuration"]["autonomous_eval_mode"] is False
        and episode["configuration"]["autonomous_packages_eval_mode"] is False
        for episode in smoke_manifest["episodes"]
    )
    standard = validate_manifest(
        first["full_system_instruction_standard_v1.json"], execution_mode=None
    )
    assert standard["episode_count"] == 50
    assert standard["held_out_episode_count"] == 50
    assert len(standard["family_counts"]) >= 10
    extended = validate_manifest(
        first["full_system_instruction_extended_v1.json"], execution_mode=None
    )
    assert extended["episode_count"] == 100
    assert len(extended["family_counts"]) >= 10
    physical = validate_manifest(
        first["physical_manipulation_consolidated_v2.json"], execution_mode="development"
    )
    assert physical["episode_count"] == 80
    assert physical["family_counts"]["container_pick_place"] == 30
    assert physical["family_counts"]["relative_placement"] == 10
    assert physical["family_counts"]["two_block_stack"] == 10
    assert physical["family_counts"]["three_block_stack"] == 10
    assert physical["family_counts"]["push_region"] == 10
    assert physical["family_counts"]["grasp_slip_stress"] == 10
    physical_manifest = first["physical_manipulation_consolidated_v2.json"]
    assert physical_manifest["legacy_reference"]["manifest_hash"] == (
        "a306bdac0d08fdebb79133daf2a5497a68ae17c20101850bbd4076836e901c80"
    )
    container = [
        item for item in physical_manifest["episodes"] if item["family"] == "container_pick_place"
    ]
    assert sum(1 for item in container if item["configuration"]["target_shape"] == "cube") == 16
    assert sum(1 for item in container if item["configuration"]["target_shape"] == "cylinder") == 14
    nominal = first["deferred_nominal_population_v1.json"]
    assert len(nominal["episodes"]) == 20
    assert len({item["seed"] for item in nominal["episodes"]}) == 20
    assert all(
        item["experimental_conditions"]["fault_injection"] is None for item in nominal["episodes"]
    )
    faults = first["deferred_fault_population_v1.json"]
    assert len(faults["episodes"]) == 33
    fault_counts = {}
    for item in faults["episodes"]:
        fault_counts[item["family"]] = fault_counts.get(item["family"], 0) + 1
    assert set(fault_counts) == set(DEFERRED_FAULT_FAMILIES)
    assert all(count >= 3 for count in fault_counts.values())
    ablations = first["ablations_v1.json"]
    assert set(ABLATION_CONFIGS).issubset(ablations["ablations"])
    assert (
        ablations["ablations"]["validated_plan_boundary"]["unvalidated_plan_execution_allowed"]
        is False
    )
    assert (
        ablations["ablations"]["localization_source"]["privileged_oracle"][
            "ordinary_autonomy_allowed"
        ]
        is False
    )
    qualification = first["system_integration_qualification_v1.json"]
    assert len(qualification["episodes"]) == 1
    assert qualification["episodes"][0]["case_kind"] == "qualification"
    assert qualification["episodes"][0]["seed"] in DEVELOPMENT_SEEDS
    assert qualification["episodes"][0]["configuration"]["eval_mode"] is False
    assert (
        qualification["episodes"][0]["configuration"]["eval_mode_for_independent_evaluation"]
        is False
    )
    assert qualification["episodes"][0]["configuration"]["independent_evaluation_mode"] == (
        "public_scene_graph_fresh_observation"
    )


def test_held_out_manifests_are_gated_in_development_mode():
    manifests = builder.build_all_manifests()
    for filename in (
        "full_system_instruction_standard_v1.json",
        "full_system_instruction_extended_v1.json",
    ):
        manifest = manifests[filename]
        with pytest.raises(ManifestError, match="held-out"):
            validate_manifest(manifest, execution_mode="development")
        summary = validate_manifest(manifest, execution_mode="held_out_evaluation")
        assert summary["held_out_episode_count"] >= 50
        episode = manifest["episodes"][0]
        assert episode_allowed_in_mode(episode, "development") is False
        assert episode_allowed_in_mode(episode, "held_out_evaluation") is True
    smoke = manifests["full_system_instruction_smoke_v2.json"]
    assert validate_manifest(smoke, execution_mode="development")["episode_count"] == 12
    assert all(episode_allowed_in_mode(item, "development") for item in smoke["episodes"])


def test_validation_rejects_duplicate_ids_missing_fields_and_bad_seed_relationships():
    manifest = copy.deepcopy(builder.build_full_system_manifest("smoke", builder.hash_bindings()))
    base = validate_manifest(manifest, execution_mode="development")
    assert base["episode_count"] == 12

    duplicate = copy.deepcopy(manifest)
    duplicate["episodes"][1]["episode_id"] = duplicate["episodes"][0]["episode_id"]
    _rehash(duplicate)
    with pytest.raises(ManifestError, match="duplicate episode_id"):
        validate_manifest(duplicate, execution_mode="development")

    missing = copy.deepcopy(manifest)
    del missing["episodes"][0]["evaluation_criteria"]
    _rehash(missing)
    with pytest.raises(ManifestError, match="missing required fields"):
        validate_manifest(missing, execution_mode="development")

    held_seed_in_dev = copy.deepcopy(manifest)
    held_seed_in_dev["episodes"][0]["seed"] = 9001
    _rehash(held_seed_in_dev)
    with pytest.raises(ManifestError, match="outside reserved range"):
        validate_manifest(held_seed_in_dev, execution_mode="development")

    dev_seed_heldout_split = copy.deepcopy(manifest)
    dev_seed_heldout_split["episodes"][0]["split"] = "held_out"
    dev_seed_heldout_split["episodes"][0]["seed"] = 1001
    _rehash(dev_seed_heldout_split)
    with pytest.raises(ManifestError, match="outside reserved range"):
        validate_manifest(dev_seed_heldout_split, execution_mode=None)

    bad_family = copy.deepcopy(manifest)
    bad_family["episodes"][0]["family"] = "not_a_real_family"
    _rehash(bad_family)
    with pytest.raises(ManifestError, match="not valid for suite"):
        validate_manifest(bad_family, execution_mode="development")

    bad_profile = copy.deepcopy(manifest)
    bad_profile["episodes"][0]["profile"] = "standard"
    _rehash(bad_profile)
    with pytest.raises(ManifestError, match="not declared in manifest profiles|does not match"):
        validate_manifest(bad_profile, execution_mode="development")

    bad_case_kind = copy.deepcopy(manifest)
    bad_case_kind["episodes"][0]["case_kind"] = "qualification"
    _rehash(bad_case_kind)
    with pytest.raises(ManifestError, match="case_kind 'qualification' is not valid"):
        validate_manifest(bad_case_kind, execution_mode="development")


def test_validation_rejects_tampered_and_incompatible_hashes_and_live_changes():
    manifest = copy.deepcopy(builder.build_qualification_manifest(builder.hash_bindings()))
    assert validate_manifest(manifest, execution_mode="development")["episode_count"] == 1
    tampered = copy.deepcopy(manifest)
    tampered["episodes"][0]["deadline_s"] = 9999.0
    with pytest.raises(ManifestError, match="manifest_hash mismatch"):
        validate_manifest(tampered, execution_mode="development")

    bad_hash = copy.deepcopy(manifest)
    bad_hash["required_config_hash"] = "0" * 64
    with pytest.raises(ManifestError, match="required_config_hash"):
        validate_manifest(bad_hash, execution_mode="development")

    bad_software_map = copy.deepcopy(manifest)
    first_key = sorted(bad_software_map["software_hashes"])[0]
    bad_software_map["software_hashes"][first_key] = "0" * 64
    _rehash(bad_software_map)
    with pytest.raises(ManifestError, match="required_software_hash"):
        validate_manifest(bad_software_map, execution_mode="development")

    incompatible = copy.deepcopy(manifest)
    incompatible["software_hashes"][first_key] = "1" * 64
    incompatible["required_software_hash"] = canonical_hash(incompatible["software_hashes"])
    _rehash(incompatible)
    validate_manifest(incompatible, execution_mode="development")
    live = verify_live_hashes(incompatible, ROOT)
    assert live["ok"] is False
    assert any(item["path"] == first_key for item in live["mismatches"])

    record = {
        "manifest_hash": manifest["manifest_hash"],
        "required_software_hash": manifest["required_software_hash"],
        "required_config_hash": manifest["required_config_hash"],
        "required_software_version": manifest["required_software_version"],
    }
    assert manifest_compatible_with_record(manifest, record)[0] is True
    mismatch = dict(record, required_config_hash="different")
    assert manifest_compatible_with_record(manifest, mismatch)[0] is False
    wrong = dict(record, manifest_hash="0" * 64)
    assert manifest_compatible_with_record(manifest, wrong)[0] is False


def test_ablation_validation_enforces_safety_and_oracle_isolation_rules():
    manifest = copy.deepcopy(builder.build_ablation_manifest(builder.hash_bindings()))
    validate_manifest(manifest, execution_mode=None)

    unsafe = copy.deepcopy(manifest)
    unsafe["ablations"]["recovery_enabled_vs_disabled"]["safety_handling_always_intact"] = False
    _rehash(unsafe)
    with pytest.raises(ManifestError, match="safety_handling_always_intact"):
        validate_manifest(unsafe, execution_mode=None)

    executing_unvalidated = copy.deepcopy(manifest)
    executing_unvalidated["ablations"]["validated_plan_boundary"][
        "unvalidated_plan_execution_allowed"
    ] = True
    _rehash(executing_unvalidated)
    with pytest.raises(ManifestError, match="unvalidated plans may never reach robot motion"):
        validate_manifest(executing_unvalidated, execution_mode=None)

    oracle_autonomy = copy.deepcopy(manifest)
    oracle_autonomy["ablations"]["localization_source"]["privileged_oracle"][
        "ordinary_autonomy_allowed"
    ] = True
    _rehash(oracle_autonomy)
    with pytest.raises(
        ManifestError, match="privileged oracle localization must be evaluator-only"
    ):
        validate_manifest(oracle_autonomy, execution_mode=None)

    oracle_executes = copy.deepcopy(manifest)
    for episode in oracle_executes["episodes"]:
        condition = episode["experimental_conditions"]["ablation"]
        if condition["arm"] == "privileged_oracle_evaluator_only":
            condition["execute_robot_motion"] = True
            break
    _rehash(oracle_executes)
    with pytest.raises(ManifestError, match="must not reach robot execution"):
        validate_manifest(oracle_executes, execution_mode=None)

    heldout = copy.deepcopy(builder.build_full_system_manifest("standard", builder.hash_bindings()))
    heldout["episodes"][0]["split"] = "development"
    _rehash(heldout)
    with pytest.raises(ManifestError, match="outside reserved range"):
        validate_manifest(heldout, execution_mode=None)


def test_write_manifest_freezes_refuses_silent_overwrite_and_archives_replace(tmp_path):
    manifest = builder.build_qualification_manifest(builder.hash_bindings())
    path = tmp_path / "manifests/qualification.json"
    first = builder.write_manifest(manifest, path)
    assert first["written"] is True
    assert first["manifest_hash"] == manifest["manifest_hash"]
    assert builder.write_manifest(manifest, path)["unchanged"] is True
    changed = copy.deepcopy(manifest)
    changed["description"] += " revised"
    changed = finalize_manifest(changed)
    with pytest.raises(RuntimeError, match="frozen manifest already exists"):
        builder.write_manifest(changed, path, replace=False)
    replaced = builder.write_manifest(changed, path, replace=True)
    assert replaced["written"] is True
    assert replaced["previous_manifest_hash"] == manifest["manifest_hash"]
    archive = (
        tmp_path
        / "manifests/archive"
        / (f"{manifest['manifest_id']}_{manifest['manifest_hash']}.json")
    )
    assert archive.is_file()
    history = (tmp_path / "manifests/manifest_history.jsonl").read_text(encoding="utf-8")
    assert manifest["manifest_hash"] in history
    assert changed["manifest_hash"] in history
    validated = validate_manifest(json.loads(path.read_text(encoding="utf-8")), execution_mode=None)
    assert validated["manifest_hash"] == changed["manifest_hash"]


def test_tracked_manifest_dir_validates_when_present():
    manifest_dir = ROOT / "benchmarks/manifests"
    if not manifest_dir.is_dir():
        pytest.skip("manifests not yet frozen")
    report = builder.verify_manifests(manifest_dir, verify_live=False)
    assert report["ok"] is True, report
    assert len(report["manifests"]) >= 8
