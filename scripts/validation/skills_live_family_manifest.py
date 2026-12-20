#!/usr/bin/env python3
"""Frozen manifest for the full perception-driven manipulation validation cohort.

Development seeds only (1001-1060), disjoint from held-out seeds 9001-9100 and
separate from pilot/calibration cases.  This module only builds and verifies
the manifest; it never executes episodes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_ROOT = REPO_ROOT / "artifacts/manipulation_skills/live_validation"
DEFAULT_MANIFEST_PATH = ARTIFACTS_ROOT / "manifest/frozen_manifest.json"
HOLD_OUT = set(range(9001, 9101))
DEVELOPMENT_SEEDS = set(range(1001, 1061))
CALIBRATION_SEEDS = {1001, 1002, 1003, 1004, 1005}
PILOT_CASES = {
    ("basic_pick_place", 1011),
    ("basic_pick_place", 1033),
    ("spatial_placement", 1049),
    ("stacking", 1050),
    ("pushing", 1052),
}

# Thirty container episodes covering cube and cylinder targets with dimensions
# that fit the fixed basic_pick_place container under the existing conservative
# gripper/container release-clearance policy.  Seeds are development-only and
# exclude calibration (1001-1005) and pilot seed numbers (1011, 1033, 1049,
# 1050, 1052); no held-out seed is used.
CONTAINER_CUBE_SEEDS = [
    1007,
    1008,
    1009,
    1010,
    1016,
    1019,
    1022,
    1024,
    1026,
    1027,
    1030,
    1036,
    1043,
    1044,
    1046,
    1054,
]
CONTAINER_CYLINDER_SEEDS = [
    1015,
    1017,
    1019,
    1020,
    1023,
    1030,
    1031,
    1032,
    1036,
    1040,
    1042,
    1043,
    1046,
    1047,
]
RELATIVE_SEEDS = list(range(1022, 1032))
TWO_BLOCK_SEEDS = [1032, 1034, 1035, 1036, 1037, 1038, 1039, 1040, 1041, 1042]
THREE_BLOCK_SEEDS = [1043, 1044, 1045, 1046, 1047, 1048, 1051, 1053, 1054, 1055]
PUSH_SEEDS = [1056, 1057, 1058, 1059, 1060, 1006, 1007, 1008, 1009, 1010]
SLIP_SEEDS = list(range(1022, 1032))

CUBE_SELECTOR = {
    "node_kind": "semantic_object",
    "color": "red",
    "shapes": ["box"],
    "preferred_labels": ["cube", "rectangular_block", "block"],
}
CYLINDER_SELECTOR = {
    "node_kind": "semantic_object",
    "color": "blue",
    "shapes": ["cylinder"],
    "preferred_labels": ["cylinder", "cup"],
}
CONTAINER_SELECTOR = {
    "node_kind": "semantic_object",
    "label_contains": "container",
    "color": "blue",
}
RELATIVE_REF_SELECTOR = {
    "node_kind": "semantic_object",
    "color": "green",
    "shapes": ["cylinder"],
    "preferred_labels": ["cylinder", "cup"],
}
STACK_TARGET_SELECTOR = {
    "node_kind": "semantic_object",
    "color": "red",
    "shapes": ["box"],
    "preferred_labels": ["cube", "rectangular_block", "block"],
}
STACK_SUPPORT_SELECTOR = {
    "node_kind": "semantic_object",
    "color": "green",
    "shapes": ["box"],
    "preferred_labels": ["cube", "rectangular_block", "block"],
}
STACK_SECOND_TARGET_SELECTOR = {
    "node_kind": "semantic_object",
    "color": "yellow",
    "shapes": ["box"],
    "preferred_labels": ["cube", "rectangular_block", "block"],
}
PUSH_TARGET_SELECTOR = {
    "node_kind": "semantic_object",
    "color": "yellow",
    "shapes": ["box"],
    "preferred_labels": ["cube", "rectangular_block", "block"],
}
REGION_SELECTOR = {"node_kind": "visual_region", "color": "green"}

FAMILY_SPECS = {
    "container_pick_place": {
        "minimum_episodes": 30,
        "required_success_rate": 0.80,
        "deadline_s": 900.0,
        "description": "pick observed cube or cylinder and place inside observed container",
    },
    "relative_placement": {
        "minimum_episodes": 10,
        "required_success_rate": 0.80,
        "deadline_s": 900.0,
        "description": "pick observed red cube and place left_of observed green cylinder",
    },
    "two_block_stack": {
        "minimum_episodes": 10,
        "required_success_rate": 0.80,
        "deadline_s": 900.0,
        "description": "pick observed red cube and stack on observed green support cube",
    },
    "three_block_stack": {
        "minimum_episodes": 10,
        "required_success_rate": 0.80,
        "deadline_s": 1200.0,
        "description": "stack observed red cube on green, then observed yellow cube on red",
    },
    "push_region": {
        "minimum_episodes": 10,
        "required_success_rate": 0.80,
        "deadline_s": 900.0,
        "description": "push observed yellow cube into observed marked goal region",
    },
    "grasp_slip_stress": {
        "minimum_episodes": 10,
        "required_success_rate": 0.90,
        "deadline_s": 600.0,
        "description": "low-effort (0.2 N) grasp must physically fail/slip and be reported GRASP_SLIP",
    },
}

CONFIG_FILES = [
    "config/skills.yaml",
    "config/skill_catalog.yaml",
    "config/motion.yaml",
    "config/scene.yaml",
    "config/perception.yaml",
    "config/profiles/cpu_only.yaml",
    "config/robot.yaml",
    "config/simulation.yaml",
    "config/safety.yaml",
    "config/cameras.yaml",
    "config/objects.yaml",
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _case(
    *,
    family: str,
    scenario: str,
    seed: int,
    suffix: str,
    target: dict[str, Any],
    sequence: list[dict[str, Any]],
    evaluation: dict[str, Any],
    destination: dict[str, Any] | None = None,
    reference: dict[str, Any] | None = None,
    support: dict[str, Any] | None = None,
    second_target: dict[str, Any] | None = None,
    description: str = "",
) -> dict[str, Any]:
    episode_id = f"{family}__{scenario}__seed_{seed}"
    if suffix:
        episode_id += f"__{suffix}"
    case = {
        "episode_id": episode_id,
        "family": family,
        "seed": int(seed),
        "scenario": scenario,
        "target": target,
        "sequence": sequence,
        "evaluation": evaluation,
        "deadline_s": float(FAMILY_SPECS[family]["deadline_s"]),
        "description": description,
        "split": "development_live_final_cohort",
    }
    if destination is not None:
        case["destination"] = destination
    if reference is not None:
        case["reference"] = reference
    if support is not None:
        case["support"] = support
    if second_target is not None:
        case["second_target"] = second_target
    return case


def build_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    # 30 container episodes: 16 cube targets and 14 cylinder targets.
    for suffix, seeds, target, target_eval, desc in (
        (
            "cube",
            CONTAINER_CUBE_SEEDS,
            CUBE_SELECTOR,
            {"category": "cube", "color": "red"},
            "pick observed red cube and place inside observed blue container",
        ),
        (
            "cylinder",
            CONTAINER_CYLINDER_SEEDS,
            CYLINDER_SELECTOR,
            {"category": "cylinder", "color": "blue"},
            "pick observed blue cylinder and place inside observed blue container",
        ),
    ):
        for seed in seeds:
            cases.append(
                _case(
                    family="container_pick_place",
                    scenario="basic_pick_place",
                    seed=seed,
                    suffix=suffix,
                    target=target,
                    destination=CONTAINER_SELECTOR,
                    sequence=[
                        {
                            "skill": "pick",
                            "target_role": "target",
                            "parameters": {
                                "target_object_id": "{target}",
                                "visual_verification": False,
                            },
                        },
                        {
                            "skill": "place",
                            "target_role": "target",
                            "reference_role": "destination",
                            "placement_relation": "inside",
                            "parameters": {
                                "held_object_id": "{target}",
                                "destination": {
                                    "kind": "container",
                                    "container_object_id": "{destination}",
                                },
                                "settle_time_s": 0.5,
                            },
                        },
                    ],
                    evaluation={
                        "selectors": {
                            "target": target_eval,
                            "destination": {"category": "container", "color": "blue"},
                        },
                    },
                    description=desc,
                )
            )
    for seed in RELATIVE_SEEDS:
        cases.append(
            _case(
                family="relative_placement",
                scenario="spatial_placement",
                seed=seed,
                suffix="",
                target=CUBE_SELECTOR,
                reference=RELATIVE_REF_SELECTOR,
                sequence=[
                    {
                        "skill": "pick",
                        "target_role": "target",
                        "parameters": {
                            "target_object_id": "{target}",
                            "visual_verification": False,
                        },
                    },
                    {
                        "skill": "place",
                        "target_role": "target",
                        "reference_role": "reference",
                        "placement_relation": "left_of",
                        "parameters": {
                            "held_object_id": "{target}",
                            "destination": {
                                "kind": "relative_object",
                                "reference_object_id": "{reference}",
                                "relation": "left_of",
                            },
                            "settle_time_s": 0.5,
                        },
                    },
                ],
                evaluation={
                    "selectors": {
                        "target": {"category": "cube", "color": "red"},
                        "reference": {"category": "cylinder", "color": "green"},
                    },
                },
                description="pick observed red cube and place left_of observed green cylinder",
            )
        )
    for seed in TWO_BLOCK_SEEDS:
        cases.append(
            _case(
                family="two_block_stack",
                scenario="stacking",
                seed=seed,
                suffix="",
                target=STACK_TARGET_SELECTOR,
                support=STACK_SUPPORT_SELECTOR,
                sequence=[
                    {
                        "skill": "pick",
                        "target_role": "target",
                        "parameters": {
                            "target_object_id": "{target}",
                            "visual_verification": False,
                        },
                    },
                    {
                        "skill": "stack",
                        "target_role": "target",
                        "reference_role": "support",
                        "placement_relation": "on_top_of",
                        "parameters": {
                            "held_object_id": "{target}",
                            "support_object_id": "{support}",
                            "settle_time_s": 0.5,
                        },
                    },
                ],
                evaluation={
                    "selectors": {
                        "target": {"category": "cube", "color": "red"},
                        "support": {"category": "cube", "color": "green"},
                    },
                },
                description="pick observed red cube and stack on observed green support cube",
            )
        )
    for seed in THREE_BLOCK_SEEDS:
        cases.append(
            _case(
                family="three_block_stack",
                scenario="stacking",
                seed=seed,
                suffix="",
                target=STACK_TARGET_SELECTOR,
                support=STACK_SUPPORT_SELECTOR,
                second_target=STACK_SECOND_TARGET_SELECTOR,
                sequence=[
                    {
                        "skill": "pick",
                        "target_role": "target",
                        "parameters": {
                            "target_object_id": "{target}",
                            "visual_verification": False,
                        },
                    },
                    {
                        "skill": "stack",
                        "target_role": "target",
                        "reference_role": "support",
                        "placement_relation": "on_top_of",
                        "parameters": {
                            "held_object_id": "{target}",
                            "support_object_id": "{support}",
                            "settle_time_s": 0.5,
                        },
                    },
                    {
                        "skill": "pick",
                        "target_role": "second_target",
                        "parameters": {
                            "target_object_id": "{second_target}",
                            "visual_verification": False,
                        },
                    },
                    {
                        "skill": "stack",
                        "target_role": "second_target",
                        "reference_role": "target",
                        "placement_relation": "on_top_of",
                        "parameters": {
                            "held_object_id": "{second_target}",
                            "support_object_id": "{target}",
                            "settle_time_s": 0.5,
                        },
                    },
                ],
                evaluation={
                    "selectors": {
                        "target": {"category": "cube", "color": "red"},
                        "support": {"category": "cube", "color": "green"},
                        "second_target": {"category": "cube", "color": "yellow"},
                    },
                },
                description="stack observed red cube on green, then observed yellow cube on red",
            )
        )
    for seed in PUSH_SEEDS:
        cases.append(
            _case(
                family="push_region",
                scenario="pushing",
                seed=seed,
                suffix="",
                target=PUSH_TARGET_SELECTOR,
                destination=REGION_SELECTOR,
                sequence=[
                    {
                        "skill": "push",
                        "target_role": "target",
                        "reference_role": "destination",
                        "placement_relation": "inside",
                        "parameters": {
                            "target_object_id": "{target}",
                            "destination_object_id": "{destination}",
                        },
                    },
                ],
                evaluation={
                    "selectors": {
                        "target": {"category": "cube", "color": "yellow"},
                        "destination": {"color": "green"},
                    },
                },
                description="push observed yellow cube into observed marked goal region",
            )
        )
    for seed in SLIP_SEEDS:
        cases.append(
            _case(
                family="grasp_slip_stress",
                scenario="basic_pick_place",
                seed=seed,
                suffix="",
                target=CUBE_SELECTOR,
                sequence=[
                    {
                        "skill": "pick",
                        "target_role": "target",
                        "parameters": {
                            "target_object_id": "{target}",
                            "visual_verification": False,
                            "close_max_effort_n": 0.2,
                        },
                    },
                ],
                evaluation={
                    "selectors": {"target": {"category": "cube", "color": "red"}},
                    "assigned_effort_n": 0.2,
                    "expected_detection_outcome": "GRASP_SLIP",
                },
                description="low-effort 0.2 N grasp must physically fail/slip and report GRASP_SLIP",
            )
        )
    query_map = {
        "container_pick_place": {
            "cube": ["red cube", "blue container"],
            "cylinder": ["blue cylinder", "blue container"],
        },
        "relative_placement": ["red cube", "green cylinder"],
        "two_block_stack": ["red cube", "green cube"],
        "three_block_stack": ["yellow cube", "red cube", "green cube"],
        "push_region": ["yellow cube", "marked region"],
        "grasp_slip_stress": ["red cube"],
    }
    for case in cases:
        family = str(case["family"])
        mapping = query_map[family]
        if isinstance(mapping, dict):
            suffix = str(case["episode_id"]).rsplit("__", 1)[-1]
            case["post_manipulation_queries"] = list(mapping.get(suffix, ["cube", "container"]))
        else:
            case["post_manipulation_queries"] = list(mapping)
    return cases


def collect_source_hashes(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for root in (
        "src/embodied_skills/embodied_skills",
        "src/embodied_scene/embodied_scene",
        "src/embodied_motion/embodied_motion",
        "src/embodied_perception/embodied_perception",
        "src/embodied_sim/embodied_sim",
        "src/embodied_eval/embodied_eval",
    ):
        for path in sorted((repo_root / root).glob("*.py")):
            if path.name.startswith("test_"):
                continue
            hashes[str(path.relative_to(repo_root))] = _sha256_file(path)
    for relative in (
        "src/embodied_interfaces/action/ExecuteSkill.action",
        "src/embodied_interfaces/action/UpdateScene.action",
        "src/embodied_interfaces/msg/ObjectNode.msg",
        "src/embodied_interfaces/msg/SafetyStatus.msg",
        "src/embodied_interfaces/srv/TriggerEstop.srv",
        "src/embodied_interfaces/srv/ResetSafety.srv",
        "src/embodied_interfaces/srv/GetGroundTruth.srv",
        "src/embodied_bringup/launch/skills.launch.py",
    ):
        path = repo_root / relative
        if path.is_file():
            hashes[relative] = _sha256_file(path)
    return hashes


def collect_script_hashes(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for relative in (
        "scripts/validation/skills_live_validation.py",
        "scripts/validation/skills_live_family_manifest.py",
        "scripts/validation/skills_live_family_runner.py",
        "scripts/validation/skills_runtime_qualification.py",
    ):
        path = repo_root / relative
        if path.is_file():
            hashes[relative] = _sha256_file(path)
    return hashes


def build_family_manifest(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    cases = build_cases()
    episode_ids = [str(case["episode_id"]) for case in cases]
    if len(set(episode_ids)) != len(episode_ids):
        raise RuntimeError("duplicate episode identifier in family manifest")
    for case in cases:
        seed = int(case["seed"])
        if seed in HOLD_OUT:
            raise RuntimeError(f"held-out seed {seed} is forbidden in live validation")
        if seed not in DEVELOPMENT_SEEDS:
            raise RuntimeError(f"seed {seed} is outside development split 1001-1060")
        if seed in CALIBRATION_SEEDS:
            raise RuntimeError(f"seed {seed} is reserved for calibration cases")
        if (str(case["scenario"]), seed) in PILOT_CASES:
            raise RuntimeError(
                f"pilot case {(case['scenario'], seed)!r} is excluded from final cohort"
            )
    family_summary = []
    for family, spec in FAMILY_SPECS.items():
        members = [case for case in cases if case["family"] == family]
        if len(members) < int(spec["minimum_episodes"]):
            raise RuntimeError(
                f"family {family} has {len(members)} episodes; minimum {spec['minimum_episodes']}"
            )
        family_summary.append(
            {
                "family": family,
                "episode_count": len(members),
                "minimum_episodes": int(spec["minimum_episodes"]),
                "required_success_rate": float(spec["required_success_rate"]),
                "deadline_s": float(spec["deadline_s"]),
                "episode_ids": [case["episode_id"] for case in members],
                "description": str(spec["description"]),
            }
        )
    config_hashes = {
        relative: _sha256_file(repo_root / relative)
        for relative in CONFIG_FILES
        if (repo_root / relative).is_file()
    }
    source_hashes = collect_source_hashes(repo_root)
    script_hashes = collect_script_hashes(repo_root)
    manifest = {
        "protocol_version": 2,
        "split": "development_live_final_validation",
        "mode": "live_ros_independent_evaluation",
        "description": (
            "Frozen full perception-driven live manipulation validation cohort; "
            "development seeds only; pilot/calibration withheld; evaluator-only "
            "ground-truth checks."
        ),
        "software_version": "0.1.0",
        "manifest_status": "FROZEN_BEFORE_EXECUTION",
        "held_out_seeds_excluded": True,
        "held_out_range": [9001, 9100],
        "development_seed_range": [1001, 1060],
        "excluded_pilot_cases": [
            {"scenario": scenario, "seed": seed} for scenario, seed in sorted(PILOT_CASES)
        ],
        "excluded_calibration_seeds": sorted(CALIBRATION_SEEDS),
        "eval_mode_for_independent_evaluation": True,
        "autonomous_eval_mode_false_proof_required": True,
        "resource_profile": "cpu_only",
        "camera_rate_hz": 0.25,
        "camera_resolution": [640, 480],
        "settle_observation_delay_s": 0.8,
        "sample_trace_period_s": 0.25,
        "families": family_summary,
        "figures": {
            "nominal_family_episode_count": sum(
                len([c for c in cases if c["family"] == f])
                for f in FAMILY_SPECS
                if f != "grasp_slip_stress"
            ),
            "slip_experiment_episode_count": len(
                [c for c in cases if c["family"] == "grasp_slip_stress"]
            ),
            "total_episode_count": len(cases),
        },
        "cases": cases,
        "episode_ids": episode_ids,
        "config_hashes": config_hashes,
        "runtime_source_hashes": source_hashes,
        "validation_script_hashes": script_hashes,
        "artifact_locations": {
            "manifest": "artifacts/manipulation_skills/live_validation/manifest/frozen_manifest.json",
            "runs_root": "artifacts/manipulation_skills/live_validation/runs/{manifest_hash}",
            "case_result": "artifacts/manipulation_skills/live_validation/runs/{manifest_hash}/cases/{episode_id}.json",
            "attempt_result": "artifacts/manipulation_skills/live_validation/runs/{manifest_hash}/attempts/{episode_id}_attempt_{attempt:02d}.json",
            "stack_log": "artifacts/manipulation_skills/live_validation/runs/{manifest_hash}/logs/{episode_id}_attempt_{attempt:02d}.log",
            "summary": "artifacts/manipulation_skills/live_validation/runs/{manifest_hash}/summary.json",
        },
    }
    manifest["manifest_hash"] = canonical_hash(manifest)
    return manifest


def verify_manifest_payload(
    manifest: dict[str, Any], *, repo_root: Path = REPO_ROOT
) -> dict[str, Any]:
    payload = {k: v for k, v in manifest.items() if k != "manifest_hash"}
    expected_hash = canonical_hash(payload)
    if str(manifest.get("manifest_hash", "")) != expected_hash:
        raise RuntimeError(
            f"manifest hash mismatch: stored {manifest.get('manifest_hash')!r}, computed {expected_hash!r}"
        )
    cases = list(manifest.get("cases", []))
    ids = [str(case.get("episode_id", "")) for case in cases]
    if len(set(ids)) != len(ids) or any(not item for item in ids):
        raise RuntimeError("manifest episode identifiers are missing or duplicated")
    family_counts: dict[str, int] = {}
    for case in cases:
        family = str(case["family"])
        family_counts[family] = family_counts.get(family, 0) + 1
        seed = int(case["seed"])
        if seed in HOLD_OUT or not (1001 <= seed <= 1060):
            raise RuntimeError(f"invalid seed {seed} in episode {case['episode_id']}")
        if seed in CALIBRATION_SEEDS or (str(case["scenario"]), seed) in PILOT_CASES:
            raise RuntimeError(f"calibration/pilot overlap in episode {case['episode_id']}")
        for key in ("target", "sequence", "evaluation", "deadline_s"):
            if not case.get(key):
                raise RuntimeError(f"episode {case['episode_id']} missing {key}")
        if float(case["deadline_s"]) <= 0.0:
            raise RuntimeError(f"episode {case['episode_id']} has non-positive deadline")
    for family, spec in FAMILY_SPECS.items():
        count = family_counts.get(family, 0)
        if count < int(spec["minimum_episodes"]):
            raise RuntimeError(
                f"family {family} missing episodes: {count} < {spec['minimum_episodes']}"
            )
    if set(family_counts) != set(FAMILY_SPECS):
        raise RuntimeError(f"unexpected manifest families: {sorted(family_counts)}")
    return {
        "manifest_hash": expected_hash,
        "total_episodes": len(cases),
        "family_counts": family_counts,
        "config_hashes": dict(manifest.get("config_hashes", {})),
        "runtime_source_hashes": dict(manifest.get("runtime_source_hashes", {})),
        "validation_script_hashes": dict(manifest.get("validation_script_hashes", {})),
    }


def software_fingerprint(
    manifest: dict[str, Any], *, repo_root: Path = REPO_ROOT
) -> dict[str, Any]:
    current_config = {
        relative: _sha256_file(repo_root / relative)
        for relative in CONFIG_FILES
        if (repo_root / relative).is_file()
    }
    current_source = collect_source_hashes(repo_root)
    current_scripts = collect_script_hashes(repo_root)
    checks = {
        "software_version": str(manifest.get("software_version")) == "0.1.0",
        "config_hashes": current_config == dict(manifest.get("config_hashes", {})),
        "runtime_source_hashes": current_source == dict(manifest.get("runtime_source_hashes", {})),
        "validation_script_hashes": current_scripts
        == dict(manifest.get("validation_script_hashes", {})),
    }
    mismatches: dict[str, Any] = {}
    for label, current, expected in (
        ("config_hashes", current_config, dict(manifest.get("config_hashes", {}))),
        ("runtime_source_hashes", current_source, dict(manifest.get("runtime_source_hashes", {}))),
        (
            "validation_script_hashes",
            current_scripts,
            dict(manifest.get("validation_script_hashes", {})),
        ),
    ):
        changed = sorted(
            key for key in set(current) | set(expected) if current.get(key) != expected.get(key)
        )
        if changed:
            mismatches[label] = changed
    return {"compatible": all(checks.values()), "checks": checks, "mismatches": mismatches}


def load_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_frozen_manifest(
    manifest: dict[str, Any],
    path: Path = DEFAULT_MANIFEST_PATH,
    *,
    replace: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    verify_manifest_payload(manifest, repo_root=repo_root)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    previous_hash = None
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        previous_hash = str(previous.get("manifest_hash", ""))
        if previous_hash == manifest["manifest_hash"]:
            return {
                "written": False,
                "unchanged": True,
                "manifest_hash": previous_hash,
                "path": str(path),
            }
        if not replace:
            raise RuntimeError(
                f"frozen manifest already exists with different hash {previous_hash}; "
                "use explicit --replace to archive it before refreezing"
            )
        archive = path.parent / "archive" / f"frozen_manifest_{previous_hash or 'unknown'}.json"
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            archive.write_text(
                json.dumps(previous, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        history = path.parent / "manifest_history.jsonl"
        with history.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "wall_time_unix": time.time(),
                        "previous_manifest_hash": previous_hash,
                        "new_manifest_hash": manifest["manifest_hash"],
                        "reason": "explicit refreeze after software/config change",
                        "archived_at": str(archive),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "written": True,
        "unchanged": False,
        "manifest_hash": manifest["manifest_hash"],
        "previous_manifest_hash": previous_hash,
        "path": str(path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    write = sub.add_parser("write-manifest")
    write.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    write.add_argument("--replace", action="store_true")
    verify = sub.add_parser("verify-manifest")
    verify.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    verify.add_argument("--allow-software-mismatch", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "write-manifest":
        manifest = build_family_manifest()
        report = write_frozen_manifest(manifest, Path(args.manifest), replace=bool(args.replace))
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    manifest = load_manifest(Path(args.manifest))
    verification = verify_manifest_payload(manifest)
    fingerprint = software_fingerprint(manifest)
    print(
        json.dumps(
            {"verification": verification, "software": fingerprint}, indent=2, sort_keys=True
        )
    )
    if not fingerprint["compatible"] and not args.allow_software_mismatch:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
