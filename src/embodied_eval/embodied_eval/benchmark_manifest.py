"""Versioned benchmark manifest schema, deterministic hashing and validation.

This module belongs to the isolated evaluator/benchmark side of the privileged
boundary (decision D7).  It never executes benchmark episodes and never feeds
evaluation data into autonomous packages.  Manifests are validated before
execution, hashed deterministically, frozen before any run, and checked for
compatibility on resume.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_VERSION = 2
DEVELOPMENT_SEEDS = frozenset(range(1001, 1061))
HELD_OUT_SEEDS = frozenset(range(9001, 9101))

INSTRUCTION_FAMILIES = (
    "single_object_pick_place",
    "spatially_conditioned_placement",
    "multi_object_sorting",
    "size_based_stacking",
    "constraint_aware_manipulation",
    "obstacle_aware_manipulation",
    "pushing",
    "cluttered_environments",
    "unseen_object_arrangements",
    "ambiguous_or_impossible_instructions",
    "failure_injection_and_recovery",
)

PHYSICAL_FAMILIES = (
    "container_pick_place",
    "relative_placement",
    "two_block_stack",
    "three_block_stack",
    "push_region",
    "grasp_slip_stress",
)

DEFERRED_FAULT_FAMILIES = (
    "grasp_failure",
    "grasp_slip",
    "object_displacement",
    "temporary_perception_failure",
    "occlusion",
    "unreachable_grasp",
    "obstructed_motion",
    "unexpected_collision",
    "stale_scene",
    "invalid_llm_plan",
    "user_cancellation",
)

ALLOWED_SUITES = (
    "physical_manipulation_consolidated_v2",
    "full_system_instruction",
    "deferred_nominal_population_v1",
    "deferred_fault_population_v1",
    "ablation_suite_v1",
    "system_integration_qualification_v1",
)
ALLOWED_PROFILES = ("smoke", "standard", "extended", "default")
ALLOWED_SPLITS = ("development", "held_out")
ALLOWED_CASE_KINDS = ("benchmark", "qualification", "calibration")
ALLOWED_EXECUTION_MODES = ("development", "held_out_evaluation")
ABLATION_CONFIGS = (
    "recovery_enabled_vs_disabled",
    "closed_loop_verification_enabled_vs_disabled",
    "validated_plan_boundary",
    "localization_source",
    "motion_planning_backend",
    "arrangement_split",
)
REQUIRED_TOP_LEVEL_FIELDS = (
    "manifest_id",
    "manifest_version",
    "schema_version",
    "suite",
    "profile",
    "title",
    "description",
    "profiles",
    "episode_count",
    "software_version",
    "required_software_version",
    "required_software_hash",
    "required_config_hash",
    "software_hashes",
    "config_hashes",
    "families",
    "artifact_locations",
    "retry_policy_default",
    "episodes",
    "manifest_hash",
)
REQUIRED_EPISODE_FIELDS = (
    "episode_id",
    "suite",
    "profile",
    "family",
    "split",
    "seed",
    "scenario",
    "configuration",
    "instruction",
    "target_specification",
    "experimental_conditions",
    "evaluation_criteria",
    "deadline_s",
    "retry_policy",
    "artifact_location",
    "case_kind",
)


class ManifestError(ValueError):
    """Raised when a benchmark manifest violates the frozen protocol schema."""


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_hash(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def compute_manifest_hash(manifest: dict[str, Any]) -> str:
    copy = dict(manifest)
    copy.pop("manifest_hash", None)
    return canonical_hash(copy)


def finalize_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(manifest))
    result["manifest_hash"] = compute_manifest_hash(result)
    return result


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _require_mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ManifestError(f"{context} must be a mapping")
    return value


def _require_nonempty_string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{context} must be a non-empty string")
    return value.strip()


def _require_finite_positive(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(f"{context} must be a number")
    number = float(value)
    if number != number or number <= 0.0 or number == float("inf"):
        raise ManifestError(f"{context} must be finite and positive")
    return number


def _require_int(value: Any, context: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{context} must be an integer")
    if minimum is not None and value < minimum:
        raise ManifestError(f"{context} must be >= {minimum}")
    return int(value)


def expected_families_for_suite(suite: str) -> tuple[str, ...]:
    if suite == "physical_manipulation_consolidated_v2":
        return PHYSICAL_FAMILIES
    if suite == "deferred_fault_population_v1":
        return DEFERRED_FAULT_FAMILIES
    return INSTRUCTION_FAMILIES


def _validate_retry_policy(policy: Any, context: str) -> None:
    mapping = _require_mapping(policy, context)
    max_attempts = _require_int(mapping.get("max_attempts"), f"{context}.max_attempts", minimum=1)
    if max_attempts > 10:
        raise ManifestError(f"{context}.max_attempts is unreasonably large ({max_attempts})")
    retry_on = mapping.get("retry_on")
    if not isinstance(retry_on, list) or not all(isinstance(item, str) for item in retry_on):
        raise ManifestError(f"{context}.retry_on must be a list of strings")
    if mapping.get("operator_reset_policy") != "never_auto_reset":
        raise ManifestError(
            f"{context}.operator_reset_policy must be 'never_auto_reset' (operator resets are "
            "never performed silently by the executive/runner)"
        )


def _validate_hashes(manifest: dict[str, Any]) -> None:
    for key in ("software_hashes", "config_hashes"):
        mapping = _require_mapping(manifest.get(key), key)
        if not mapping:
            raise ManifestError(f"{key} must not be empty")
        for relative, digest in mapping.items():
            _require_nonempty_string(relative, f"{key} path")
            if not _is_sha256(digest):
                raise ManifestError(
                    f"{key}[{relative!r}] must be a 64-character SHA-256 hex digest"
                )
    software_hash = _require_nonempty_string(
        manifest.get("required_software_hash"), "required_software_hash"
    )
    config_hash = _require_nonempty_string(
        manifest.get("required_config_hash"), "required_config_hash"
    )
    if not _is_sha256(software_hash) or not _is_sha256(config_hash):
        raise ManifestError("required software/config hashes must be SHA-256 hex digests")
    if canonical_hash(manifest["software_hashes"]) != software_hash:
        raise ManifestError(
            "required_software_hash does not match canonical hash of software_hashes"
        )
    if canonical_hash(manifest["config_hashes"]) != config_hash:
        raise ManifestError("required_config_hash does not match canonical hash of config_hashes")


def _validate_episode(
    episode: Any,
    index: int,
    *,
    suite: str,
    manifest_profile: str,
    manifest_profiles: set[str],
    manifest_families: set[str],
    manifest_retry_default: dict[str, Any],
) -> dict[str, Any]:
    context = f"episodes[{index}]"
    item = _require_mapping(episode, context)
    missing = [field for field in REQUIRED_EPISODE_FIELDS if field not in item]
    if missing:
        raise ManifestError(f"{context} missing required fields: {', '.join(missing)}")
    episode_id = _require_nonempty_string(item["episode_id"], f"{context}.episode_id")
    if episode_id != item["episode_id"]:
        raise ManifestError(f"{context}.episode_id must not have surrounding whitespace")
    if item["suite"] != suite:
        raise ManifestError(
            f"{context} ({episode_id}) suite {item['suite']!r} does not match manifest suite {suite!r}"
        )
    profile = _require_nonempty_string(item["profile"], f"{context}.profile")
    if profile not in ALLOWED_PROFILES:
        raise ManifestError(f"{context}.profile {profile!r} is not an allowed profile")
    if profile not in manifest_profiles:
        raise ManifestError(f"{context}.profile {profile!r} is not declared in manifest profiles")
    if profile != manifest_profile:
        raise ManifestError(
            f"{context}.profile {profile!r} does not match manifest profile {manifest_profile!r}"
        )
    family = _require_nonempty_string(item["family"], f"{context}.family")
    allowed_families = expected_families_for_suite(suite)
    if family not in allowed_families:
        raise ManifestError(
            f"{context}.family {family!r} is not valid for suite {suite!r}; "
            f"allowed: {', '.join(allowed_families)}"
        )
    if family not in manifest_families:
        raise ManifestError(f"{context}.family {family!r} is not declared in manifest families")
    split = _require_nonempty_string(item["split"], f"{context}.split")
    if split not in ALLOWED_SPLITS:
        raise ManifestError(f"{context}.split {split!r} is invalid")
    seed = _require_int(item["seed"], f"{context}.seed", minimum=1)
    if split == "development":
        if seed not in DEVELOPMENT_SEEDS:
            raise ManifestError(
                f"{context} development seed {seed} is outside reserved range 1001-1060"
            )
    else:
        if seed not in HELD_OUT_SEEDS:
            raise ManifestError(
                f"{context} held-out seed {seed} is outside reserved range 9001-9100"
            )
    _require_nonempty_string(item["scenario"], f"{context}.scenario")
    configuration = _require_mapping(item["configuration"], f"{context}.configuration")
    if not configuration:
        raise ManifestError(f"{context}.configuration must not be empty")
    instruction = str(item["instruction"] or "").strip()
    target_spec = item["target_specification"]
    if isinstance(target_spec, str):
        has_target = bool(target_spec.strip())
    elif isinstance(target_spec, dict):
        has_target = bool(target_spec)
    else:
        raise ManifestError(f"{context}.target_specification must be a mapping or string")
    if not instruction and not has_target:
        raise ManifestError(
            f"{context} must define a natural-language instruction or structured target specification"
        )
    if suite in ("full_system_instruction", "deferred_nominal_population_v1") and not instruction:
        raise ManifestError(f"{context} requires a non-empty natural-language instruction")
    conditions = _require_mapping(
        item["experimental_conditions"], f"{context}.experimental_conditions"
    )
    if "fault_injection" not in conditions:
        raise ManifestError(f"{context}.experimental_conditions must define fault_injection")
    fault = conditions.get("fault_injection")
    if fault is not None:
        fault_map = _require_mapping(fault, f"{context}.experimental_conditions.fault_injection")
        for key in ("injection_type", "trigger", "evaluation_only", "expected_recovery"):
            if key not in fault_map:
                raise ManifestError(
                    f"{context}.experimental_conditions.fault_injection missing {key!r}"
                )
        if suite == "deferred_fault_population_v1" and not bool(fault_map.get("evaluation_only")):
            raise ManifestError(f"{context} fault injection must be explicitly evaluation_only")
    if suite == "deferred_fault_population_v1" and fault is None:
        raise ManifestError(
            f"{context} deferred fault population requires fault_injection metadata"
        )
    if suite == "deferred_nominal_population_v1" and fault is not None:
        raise ManifestError(f"{context} nominal population must not request fault injection")
    evaluation = _require_mapping(item["evaluation_criteria"], f"{context}.evaluation_criteria")
    if not evaluation:
        raise ManifestError(f"{context}.evaluation_criteria must not be empty")
    _require_finite_positive(item["deadline_s"], f"{context}.deadline_s")
    _validate_retry_policy(item["retry_policy"], f"{context}.retry_policy")
    if item["retry_policy"].get("max_attempts") != manifest_retry_default.get("max_attempts"):
        # Per-episode retry policies may be stricter, but not exceed the manifest default.
        if int(item["retry_policy"].get("max_attempts", 0)) > int(
            manifest_retry_default.get("max_attempts", 0)
        ):
            raise ManifestError(f"{context}.retry_policy exceeds manifest default")
    _require_nonempty_string(item["artifact_location"], f"{context}.artifact_location")
    case_kind = _require_nonempty_string(item["case_kind"], f"{context}.case_kind")
    if case_kind not in ALLOWED_CASE_KINDS:
        raise ManifestError(f"{context}.case_kind {case_kind!r} is invalid")
    if suite == "system_integration_qualification_v1":
        if case_kind != "qualification":
            raise ManifestError(f"{context} qualification suite requires case_kind='qualification'")
        if configuration.get("eval_mode_for_independent_evaluation") is not False or (
            "eval_mode" in configuration and configuration.get("eval_mode") is not False
        ):
            raise ManifestError(
                f"{context} qualification suite requires eval_mode=false with no privileged "
                "evaluation mode on the autonomous path"
            )
        if (
            str(configuration.get("independent_evaluation_mode", ""))
            != "public_scene_graph_fresh_observation"
        ):
            raise ManifestError(
                f"{context} qualification suite requires independent_evaluation_mode="
                "'public_scene_graph_fresh_observation'"
            )
    if suite not in (
        "system_integration_qualification_v1",
        "physical_manipulation_consolidated_v2",
    ):
        if case_kind == "qualification":
            raise ManifestError(f"{context} case_kind 'qualification' is not valid for {suite}")
    return item


def _validate_suite_rules(manifest: dict[str, Any], episodes: list[dict[str, Any]]) -> None:
    suite = str(manifest["suite"])
    profile = str(manifest["profile"])
    count = len(episodes)
    splits = {str(item["split"]) for item in episodes}
    families = {str(item["family"]) for item in episodes}
    seeds = [int(item["seed"]) for item in episodes]
    if suite == "full_system_instruction":
        if profile == "smoke":
            if count != 12:
                raise ManifestError(f"smoke profile requires 12 episodes, got {count}")
            if splits != {"development"}:
                raise ManifestError("smoke profile must use development split only")
            if len(families) < 6:
                raise ManifestError("smoke profile requires at least 6 instruction families")
            if len(set(seeds)) != len(seeds):
                raise ManifestError("smoke profile must use distinct development seeds")
        elif profile == "standard":
            if count != 50:
                raise ManifestError(f"standard profile requires 50 episodes, got {count}")
            if splits != {"held_out"}:
                raise ManifestError("standard profile must use held_out split only")
            if len(families) < 10:
                raise ManifestError("standard profile requires at least 10 instruction families")
            if len(set(seeds)) != len(seeds):
                raise ManifestError("standard profile must use distinct held-out seeds")
        elif profile == "extended":
            if count < 100:
                raise ManifestError(f"extended profile requires >=100 episodes, got {count}")
            if splits != {"held_out"}:
                raise ManifestError("extended profile must use held_out split only")
            if len(families) < 10:
                raise ManifestError("extended profile requires at least 10 instruction families")
            if len(set(seeds)) != len(seeds):
                raise ManifestError("extended profile must use distinct held-out seeds")
        else:
            raise ManifestError("full_system_instruction requires smoke/standard/extended profile")
    elif suite == "physical_manipulation_consolidated_v2":
        if profile != "default":
            raise ManifestError("physical manipulation suite requires profile 'default'")
        if count != 80:
            raise ManifestError(f"physical manipulation cohort requires 80 episodes, got {count}")
        if splits != {"development"}:
            raise ManifestError("physical manipulation cohort must use development split only")
        counts: dict[str, int] = {}
        for item in episodes:
            counts[item["family"]] = counts.get(item["family"], 0) + 1
        for family, minimum in (
            ("container_pick_place", 30),
            ("relative_placement", 10),
            ("two_block_stack", 10),
            ("three_block_stack", 10),
            ("push_region", 10),
            ("grasp_slip_stress", 10),
        ):
            if counts.get(family, 0) < minimum:
                raise ManifestError(
                    f"physical manipulation family {family!r} requires >= {minimum} episodes, "
                    f"got {counts.get(family, 0)}"
                )
        container = [item for item in episodes if item["family"] == "container_pick_place"]
        cube_count = sum(
            1
            for item in container
            if str(item.get("configuration", {}).get("target_shape", "")).lower() == "cube"
        )
        cylinder_count = sum(
            1
            for item in container
            if str(item.get("configuration", {}).get("target_shape", "")).lower() == "cylinder"
        )
        if cube_count < 1 or cylinder_count < 1 or cube_count + cylinder_count != len(container):
            raise ManifestError(
                "physical manipulation container episodes must cover both cubes and cylinders "
                "with target_shape metadata"
            )
        legacy = manifest.get("legacy_reference")
        if not isinstance(legacy, dict) or not _is_sha256(legacy.get("manifest_hash")):
            raise ManifestError(
                "physical manipulation successor must record legacy_reference.manifest_hash"
            )
    elif suite == "deferred_nominal_population_v1":
        if profile != "default":
            raise ManifestError("deferred nominal population requires profile 'default'")
        if count != 20:
            raise ManifestError(f"deferred nominal population requires 20 episodes, got {count}")
        if splits != {"development"}:
            raise ManifestError("deferred nominal population must use development split only")
        if len(set(seeds)) != len(seeds):
            raise ManifestError("deferred nominal population requires 20 distinct seeds")
        if len(families) < 4:
            raise ManifestError(
                "deferred nominal population must cover multiple instruction families"
            )
    elif suite == "deferred_fault_population_v1":
        if profile != "default":
            raise ManifestError("deferred fault population requires profile 'default'")
        if splits != {"development"}:
            raise ManifestError("deferred fault population must use development split only")
        counts = {}
        for item in episodes:
            counts[item["family"]] = counts.get(item["family"], 0) + 1
        if set(counts) != set(DEFERRED_FAULT_FAMILIES):
            raise ManifestError(
                f"deferred fault population must cover all 11 fault scenarios; got {sorted(counts)}"
            )
        for family, family_count in counts.items():
            if family_count < 3:
                raise ManifestError(
                    f"deferred fault scenario {family!r} requires >=3 repeated episodes, "
                    f"got {family_count}"
                )
    elif suite == "ablation_suite_v1":
        if profile != "default":
            raise ManifestError("ablation suite requires profile 'default'")
        ablations = _require_mapping(manifest.get("ablations"), "ablations")
        missing = [name for name in ABLATION_CONFIGS if name not in ablations]
        if missing:
            raise ManifestError(f"ablation suite missing ablation configurations: {missing}")
        for name, config in ablations.items():
            mapping = _require_mapping(config, f"ablations.{name}")
            arms = mapping.get("arms")
            if not isinstance(arms, list) or len(arms) < 2:
                raise ManifestError(f"ablations.{name}.arms must list at least two arms")
            if mapping.get("safety_handling_always_intact") is not True:
                raise ManifestError(f"ablations.{name}.safety_handling_always_intact must be true")
            if name == "validated_plan_boundary":
                if mapping.get("non_executing_symbolic_boundary") is not True:
                    raise ManifestError(
                        "validated_plan_boundary must remain a non-executing symbolic comparison"
                    )
                if mapping.get("unvalidated_plan_execution_allowed") is not False:
                    raise ManifestError("unvalidated plans may never reach robot motion")
            if name == "localization_source":
                oracle = _require_mapping(
                    mapping.get("privileged_oracle"),
                    "ablations.localization_source.privileged_oracle",
                )
                if (
                    oracle.get("evaluator_only") is not True
                    or oracle.get("ordinary_autonomy_allowed") is not False
                ):
                    raise ManifestError(
                        "privileged oracle localization must be evaluator-only and unavailable by default"
                    )
            if (
                name == "motion_planning_backend"
                and mapping.get("collision_checking_required") is not True
            ):
                raise ManifestError("motion planning ablation must require collision checking")
            if name == "arrangement_split":
                if mapping.get("held_out_execution_gate") != "held_out_evaluation_only":
                    raise ManifestError(
                        "held-out arrangement ablation must require held_out_evaluation only"
                    )
        for item in episodes:
            condition = item["experimental_conditions"].get("ablation")
            if not isinstance(condition, dict):
                raise ManifestError(
                    f"episode {item['episode_id']} missing experimental_conditions.ablation"
                )
            name = str(condition.get("config", ""))
            if name not in ablations:
                raise ManifestError(
                    f"episode {item['episode_id']} references unknown ablation {name!r}"
                )
            arms = [str(value) for value in ablations[name].get("arms", [])]
            if str(condition.get("arm", "")) not in arms:
                raise ManifestError(
                    f"episode {item['episode_id']} references unknown arm {condition.get('arm')!r}"
                )
            if name == "validated_plan_boundary" and condition.get("execute_robot_motion", False):
                raise ManifestError(
                    "validated_plan_boundary ablation episodes must not execute robot motion"
                )
            if (
                name == "localization_source"
                and condition.get("arm") == "privileged_oracle_evaluator_only"
                and condition.get("execute_robot_motion", False)
            ):
                raise ManifestError(
                    "privileged oracle localization ablation must not reach robot execution"
                )
        if len(splits) > 1:
            # Held-out arms are allowed in the manifest definition but are gated by execution mode.
            pass
    elif suite == "system_integration_qualification_v1":
        if profile != "default":
            raise ManifestError("qualification suite requires profile 'default'")
        if count < 1 or count > 2:
            raise ManifestError("qualification suite supports 1-2 bounded cases")
        if splits != {"development"}:
            raise ManifestError("qualification suite must use development seeds only")


def validate_manifest(
    manifest: Any,
    *,
    execution_mode: str | None = "development",
    verify_hash: bool = True,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Validate manifest schema, hashes, split disjointness and mode gating.

    ``execution_mode='development'`` rejects any held-out episode (held-out
    seeds 9001-9100 are reserved for explicit held-out evaluation only).
    ``execution_mode=None`` performs schema/hash validation for inspection.
    """

    if execution_mode is not None and execution_mode not in ALLOWED_EXECUTION_MODES:
        raise ManifestError(f"unknown execution mode {execution_mode!r}")
    payload = _require_mapping(manifest, "manifest")
    missing = [field for field in REQUIRED_TOP_LEVEL_FIELDS if field not in payload]
    if missing:
        raise ManifestError(f"manifest missing required fields: {', '.join(missing)}")
    if payload["schema_version"] != MANIFEST_SCHEMA_VERSION:
        raise ManifestError(
            f"unsupported manifest schema_version {payload['schema_version']!r}; "
            f"expected {MANIFEST_SCHEMA_VERSION}"
        )
    _require_nonempty_string(payload["manifest_id"], "manifest_id")
    _require_int(payload["manifest_version"], "manifest_version", minimum=1)
    suite = _require_nonempty_string(payload["suite"], "suite")
    if suite not in ALLOWED_SUITES:
        raise ManifestError(f"unknown suite {suite!r}")
    profile = _require_nonempty_string(payload["profile"], "profile")
    if profile not in ALLOWED_PROFILES:
        raise ManifestError(f"unknown profile {profile!r}")
    _require_nonempty_string(payload["title"], "title")
    _require_nonempty_string(payload["description"], "description")
    profiles = payload["profiles"]
    if (
        not isinstance(profiles, list)
        or not profiles
        or not all(isinstance(item, str) and item for item in profiles)
    ):
        raise ManifestError("profiles must be a non-empty list of strings")
    if profile not in profiles:
        raise ManifestError(f"manifest profile {profile!r} must be listed in profiles")
    for unknown_profile in set(profiles) - set(ALLOWED_PROFILES):
        raise ManifestError(f"unknown profile {unknown_profile!r} in profiles")
    _require_nonempty_string(payload["software_version"], "software_version")
    _require_nonempty_string(payload["required_software_version"], "required_software_version")
    if verify_hashes:
        _validate_hashes(payload)
    _require_mapping(payload["artifact_locations"], "artifact_locations")
    if "runs_root" not in payload["artifact_locations"]:
        raise ManifestError("artifact_locations.runs_root is required")
    _validate_retry_policy(payload["retry_policy_default"], "retry_policy_default")
    families_decl = payload["families"]
    if not isinstance(families_decl, list) or not families_decl:
        raise ManifestError("families must be a non-empty list")
    family_minimums: dict[str, int] = {}
    for index, family_decl in enumerate(families_decl):
        mapping = _require_mapping(family_decl, f"families[{index}]")
        family = _require_nonempty_string(mapping.get("family"), f"families[{index}].family")
        minimum = _require_int(
            mapping.get("minimum_episodes"), f"families[{index}].minimum_episodes", minimum=1
        )
        if family in family_minimums:
            raise ManifestError(f"duplicate family declaration {family!r}")
        family_minimums[family] = minimum
    episodes_raw = payload["episodes"]
    if not isinstance(episodes_raw, list) or not episodes_raw:
        raise ManifestError("episodes must be a non-empty list")
    if _require_int(payload["episode_count"], "episode_count", minimum=1) != len(episodes_raw):
        raise ManifestError(
            f"episode_count {payload['episode_count']} does not match len(episodes) "
            f"{len(episodes_raw)}"
        )
    manifest_families = set(family_minimums)
    manifest_profiles = set(profiles)
    seen_ids: set[str] = set()
    episodes: list[dict[str, Any]] = []
    for index, raw in enumerate(episodes_raw):
        episode = _validate_episode(
            raw,
            index,
            suite=suite,
            manifest_profile=profile,
            manifest_profiles=manifest_profiles,
            manifest_families=manifest_families,
            manifest_retry_default=payload["retry_policy_default"],
        )
        episode_id = str(episode["episode_id"])
        if episode_id in seen_ids:
            raise ManifestError(f"duplicate episode_id {episode_id!r}")
        seen_ids.add(episode_id)
        episodes.append(episode)
    # Declared families must cover episode families and minimum counts.
    actual_counts: dict[str, int] = {}
    for item in episodes:
        actual_counts[item["family"]] = actual_counts.get(item["family"], 0) + 1
    extra_families = set(actual_counts) - manifest_families
    if extra_families:
        raise ManifestError(f"episodes reference undeclared families: {sorted(extra_families)}")
    for family, minimum in family_minimums.items():
        if actual_counts.get(family, 0) < minimum:
            raise ManifestError(
                f"family {family!r} has {actual_counts.get(family, 0)} episodes, "
                f"below declared minimum {minimum}"
            )
    # Disjoint seed ranges and no development/held-out overlap.
    development_seeds = {int(item["seed"]) for item in episodes if item["split"] == "development"}
    held_out_seeds = {int(item["seed"]) for item in episodes if item["split"] == "held_out"}
    if development_seeds & held_out_seeds:
        raise ManifestError(
            f"development and held-out seeds overlap: {sorted(development_seeds & held_out_seeds)}"
        )
    if not development_seeds.issubset(DEVELOPMENT_SEEDS):
        raise ManifestError("development seeds must be in 1001-1060")
    if not held_out_seeds.issubset(HELD_OUT_SEEDS):
        raise ManifestError("held-out seeds must be in 9001-9100")
    _validate_suite_rules(payload, episodes)
    if verify_hash:
        recorded_hash = _require_nonempty_string(payload.get("manifest_hash"), "manifest_hash")
        computed_hash = compute_manifest_hash(payload)
        if recorded_hash != computed_hash:
            raise ManifestError(
                f"manifest_hash mismatch: recorded={recorded_hash} computed={computed_hash}"
            )
    if execution_mode == "development" and held_out_seeds:
        raise ManifestError(
            "held-out seeds are disallowed in development execution mode; "
            "held-out evaluation requires explicit held_out_evaluation mode"
        )
    return {
        "manifest_id": payload["manifest_id"],
        "manifest_version": payload["manifest_version"],
        "manifest_hash": payload.get("manifest_hash", ""),
        "suite": suite,
        "profile": profile,
        "episode_count": len(episodes),
        "family_counts": dict(sorted(actual_counts.items())),
        "development_episode_count": sum(1 for item in episodes if item["split"] == "development"),
        "held_out_episode_count": sum(1 for item in episodes if item["split"] == "held_out"),
        "case_kinds": dict(
            sorted(
                {
                    kind: sum(1 for item in episodes if item["case_kind"] == kind)
                    for kind in sorted({str(item["case_kind"]) for item in episodes})
                }.items()
            )
        ),
    }


def episode_allowed_in_mode(episode: dict[str, Any], execution_mode: str) -> bool:
    split = str(episode.get("split", ""))
    if split == "held_out":
        return execution_mode == "held_out_evaluation"
    return execution_mode in ALLOWED_EXECUTION_MODES


def manifest_compatible_with_record(
    manifest: dict[str, Any], record: dict[str, Any]
) -> tuple[bool, str]:
    checks = (
        ("manifest_hash", str(manifest.get("manifest_hash", ""))),
        ("required_software_hash", str(manifest.get("required_software_hash", ""))),
        ("required_config_hash", str(manifest.get("required_config_hash", ""))),
        ("required_software_version", str(manifest.get("required_software_version", ""))),
    )
    for key, expected in checks:
        actual = str(record.get(key, ""))
        if actual != expected:
            return False, f"{key} mismatch: record={actual!r} manifest={expected!r}"
    return True, "ok"


def verify_live_hashes(manifest: dict[str, Any], repo_root: Path | str) -> dict[str, Any]:
    """Verify manifest software/config hashes against the live repository files."""

    root = Path(repo_root)
    mismatches: list[dict[str, str]] = []
    checked = 0
    for section in ("software_hashes", "config_hashes"):
        mapping = manifest.get(section, {})
        if not isinstance(mapping, dict):
            raise ManifestError(f"{section} must be a mapping")
        for relative, expected in sorted(mapping.items()):
            path = root / relative
            checked += 1
            if not path.is_file():
                mismatches.append(
                    {"path": relative, "expected": str(expected), "actual": "MISSING"}
                )
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected:
                mismatches.append({"path": relative, "expected": str(expected), "actual": digest})
    return {"ok": not mismatches, "checked_files": checked, "mismatches": mismatches}


def load_manifest_file(
    path: Path | str,
    *,
    execution_mode: str | None = "development",
    verify_live: bool = False,
    repo_root: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"benchmark manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"invalid manifest JSON: {exc}") from exc
    summary = validate_manifest(manifest, execution_mode=execution_mode)
    if verify_live:
        live = verify_live_hashes(manifest, repo_root or manifest_path.resolve().parents[2])
        if not live["ok"]:
            raise ManifestError(
                f"manifest live hash check failed: {json.dumps(live['mismatches'][:5])}"
            )
        summary["live_hashes_verified"] = True
    return manifest, summary
