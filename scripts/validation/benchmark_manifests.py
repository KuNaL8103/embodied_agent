#!/usr/bin/env python3
"""Build, freeze, verify and summarize versioned benchmark manifests.

Manifests are deterministic, schema-validated and bound to the current
software/configuration hashes.  Freezing is explicit and archives any replaced
earlier manifest under ``archive/``; existing manifests are never silently
overwritten.  This tool validates/creates manifests only and never executes
benchmark episodes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for relative in ("scripts/validation", "src/embodied_eval"):
    path = str(ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

from skills_live_family_manifest import build_family_manifest  # noqa: E402

from embodied_eval.benchmark_manifest import (  # noqa: E402
    ABLATION_CONFIGS,
    DEFERRED_FAULT_FAMILIES,
    INSTRUCTION_FAMILIES,
    MANIFEST_SCHEMA_VERSION,
    PHYSICAL_FAMILIES,
    ManifestError,
    canonical_hash,
    finalize_manifest,
    validate_manifest,
    verify_live_hashes,
)

DEFAULT_MANIFEST_DIR = ROOT / "benchmarks/manifests"
LEGACY_MANIFEST_PATH = (
    ROOT / "artifacts/manipulation_skills/live_validation/manifest/frozen_manifest.json"
)
LEGACY_MANIFEST_HASH = "a306bdac0d08fdebb79133daf2a5497a68ae17c20101850bbd4076836e901c80"
SOFTWARE_VERSION = "0.1.0+system-integration-v1"
REQUIRED_SOFTWARE_VERSION = "0.1.0+system-integration-v1"
DEFAULT_DEADLINE_S = 1500.0
DEFAULT_RETRY_POLICY = {
    "max_attempts": 2,
    "retry_on": ["timeout", "interrupted", "error"],
    "operator_reset_policy": "never_auto_reset",
}
QUALIFICATION_RETRY_POLICY = {
    "max_attempts": 1,
    "retry_on": [],
    "operator_reset_policy": "never_auto_reset",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_config_hashes(repo_root: Path = ROOT) -> dict[str, str]:
    config_dir = repo_root / "config"
    hashes: dict[str, str] = {}
    for path in sorted(config_dir.rglob("*.yaml")):
        relative = path.relative_to(repo_root).as_posix()
        hashes[relative] = _sha256_file(path)
    return hashes


def collect_software_hashes(repo_root: Path = ROOT) -> dict[str, str]:
    hashes: dict[str, str] = {}
    patterns = (
        "src/**/*.py",
        "scripts/instruction_cli.py",
        "scripts/validation/*.py",
        "benchmarks/splits.yaml",
        "benchmarks/profiles/*.yaml",
        "benchmarks/families/*.yaml",
    )
    for pattern in patterns:
        for path in sorted(repo_root.glob(pattern)):
            if "__pycache__" in path.parts or not path.is_file():
                continue
            relative = path.relative_to(repo_root).as_posix()
            hashes[relative] = _sha256_file(path)
    return hashes


def hash_bindings(repo_root: Path = ROOT) -> dict[str, Any]:
    software = collect_software_hashes(repo_root)
    config = collect_config_hashes(repo_root)
    return {
        "software_hashes": software,
        "config_hashes": config,
        "required_software_hash": canonical_hash(software),
        "required_config_hash": canonical_hash(config),
    }


def _base_manifest(
    *,
    manifest_id: str,
    manifest_version: int,
    suite: str,
    profile: str,
    title: str,
    description: str,
    families: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    bindings: dict[str, Any],
    retry_policy_default: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "manifest_id": manifest_id,
        "manifest_version": manifest_version,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "suite": suite,
        "profile": profile,
        "profiles": [profile],
        "title": title,
        "description": description,
        "software_version": SOFTWARE_VERSION,
        "required_software_version": REQUIRED_SOFTWARE_VERSION,
        **bindings,
        "episodes": episodes,
        "episode_count": len(episodes),
        "families": families,
        "artifact_locations": {
            "runs_root": "artifacts/benchmarks/runs/{manifest_hash}",
            "episode_result": (
                "artifacts/benchmarks/runs/{manifest_hash}/{episode_id}/attempt_{attempt:02d}.json"
            ),
            "summary": "artifacts/benchmarks/runs/{manifest_hash}/summary.json",
        },
        "retry_policy_default": dict(retry_policy_default or DEFAULT_RETRY_POLICY),
        "manifest_status": "FROZEN_BEFORE_EXECUTION",
        "held_out_range": [9001, 9100],
        "development_seed_range": [1001, 1060],
    }
    if extra:
        manifest.update(extra)
    return finalize_manifest(manifest)


def _retry_policy(max_attempts: int = 2) -> dict[str, Any]:
    if max_attempts <= 1:
        return dict(QUALIFICATION_RETRY_POLICY)
    return {
        "max_attempts": int(max_attempts),
        "retry_on": ["timeout", "interrupted", "error"],
        "operator_reset_policy": "never_auto_reset",
    }


def _episode(
    *,
    manifest_id: str,
    suite: str,
    profile: str,
    family: str,
    split: str,
    seed: int,
    scenario: str,
    configuration: dict[str, Any],
    instruction: str = "",
    target_specification: Any = None,
    fault_injection: dict[str, Any] | None = None,
    ablation: dict[str, Any] | None = None,
    evaluation_criteria: dict[str, Any],
    deadline_s: float = DEFAULT_DEADLINE_S,
    retry_policy: dict[str, Any] | None = None,
    case_kind: str = "benchmark",
    episode_id: str | None = None,
    extra_conditions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    conditions: dict[str, Any] = {
        "fault_injection": fault_injection,
        "ablation": ablation,
        "evaluation_only": bool(fault_injection is not None or ablation is not None),
    }
    if extra_conditions:
        conditions.update(extra_conditions)
    return {
        "episode_id": episode_id or f"{manifest_id}__{family}__seed_{seed}",
        "suite": suite,
        "profile": profile,
        "family": family,
        "split": split,
        "seed": int(seed),
        "scenario": scenario,
        "configuration": dict(configuration),
        "instruction": instruction,
        "target_specification": target_specification or {},
        "experimental_conditions": conditions,
        "evaluation_criteria": dict(evaluation_criteria),
        "deadline_s": float(deadline_s),
        "retry_policy": dict(retry_policy or DEFAULT_RETRY_POLICY),
        "artifact_location": (
            "artifacts/benchmarks/runs/{manifest_hash}/"
            + "{episode_id}"
            + "/attempt_{attempt:02d}.json"
        ),
        "case_kind": case_kind,
    }


# ------------------------------------------------------------ physical successor
def build_physical_manipulation_manifest(bindings: dict[str, Any]) -> dict[str, Any]:
    legacy = build_family_manifest(ROOT)
    legacy_cases = list(legacy.get("cases", []))
    if len(legacy_cases) != 80:
        raise RuntimeError(f"legacy physical cohort must contain 80 cases, got {len(legacy_cases)}")
    legacy_file_hash = _sha256_file(LEGACY_MANIFEST_PATH) if LEGACY_MANIFEST_PATH.is_file() else ""
    if LEGACY_MANIFEST_PATH.is_file():
        legacy_loaded = json.loads(LEGACY_MANIFEST_PATH.read_text(encoding="utf-8"))
        if str(legacy_loaded.get("manifest_hash", "")) != LEGACY_MANIFEST_HASH:
            raise RuntimeError("preserved legacy 80-episode manifest hash unexpectedly changed")
    instructions = {
        "container_pick_place": {
            "cube": "Pick up the red cube and place it inside the blue container.",
            "cylinder": "Pick up the blue cylinder and place it inside the blue container.",
        },
        "relative_placement": "Pick up the red cube and place it to the left of the green cylinder.",
        "two_block_stack": "Pick up the red cube and stack it on the green cube.",
        "three_block_stack": (
            "Stack the red cube on the green cube, then stack the yellow cube on the red cube."
        ),
        "push_region": "Push the yellow cube into the marked region.",
        "grasp_slip_stress": "Attempt a low-effort grasp of the red cube (slip stress validation).",
    }
    family_specs = {str(item["family"]): item for item in legacy.get("families", [])}
    episodes: list[dict[str, Any]] = []
    for case in legacy_cases:
        family = str(case["family"])
        episode_id = str(case["episode_id"])
        target = dict(case.get("target", {}))
        target_shape = ""
        if family == "container_pick_place":
            target_shape = "cylinder" if target.get("shapes") == ["cylinder"] else "cube"
            instruction = instructions[family][target_shape]
        else:
            instruction = instructions[family]
        evaluation = dict(case.get("evaluation", {}))
        criteria = {
            "classification": "task_success",
            "evaluator": "embodied_eval.manipulation_metrics",
            "manipulation_family": family,
            "selectors": dict(evaluation.get("selectors", {})),
            "tolerances": dict(evaluation.get("tolerances", {})),
            "required_success_rate": float(
                family_specs.get(family, {}).get("required_success_rate", 0.8)
            ),
            "note": (
                "Low-effort slip stress requires genuine physical non-lift and reported GRASP_SLIP."
                if family == "grasp_slip_stress"
                else "Independent evaluator checks trajectory/settling/physical goal satisfaction."
            ),
        }
        config = {
            "scenario": str(case["scenario"]),
            "seed": int(case["seed"]),
            "resource_profile": "cpu_only",
            "eval_mode_for_independent_evaluation": True,
            "legacy_family": family,
            "legacy_manifest_hash": LEGACY_MANIFEST_HASH,
        }
        if target_shape:
            config["target_shape"] = target_shape
        spec = {
            "roles": {
                role: dict(case[role])
                for role in ("target", "destination", "reference", "support", "second_target")
                if role in case
            },
            "sequence": list(case.get("sequence", [])),
            "post_manipulation_queries": list(case.get("post_manipulation_queries", [])),
            "evaluation": evaluation,
            "legacy_description": str(case.get("description", "")),
        }
        episodes.append(
            _episode(
                manifest_id="physical_manipulation_consolidated_v2",
                suite="physical_manipulation_consolidated_v2",
                profile="default",
                family=family,
                split="development",
                seed=int(case["seed"]),
                scenario=str(case["scenario"]),
                configuration=config,
                instruction=instruction,
                target_specification=spec,
                evaluation_criteria=criteria,
                deadline_s=float(case.get("deadline_s", 900.0)),
                retry_policy=_retry_policy(2),
                case_kind="benchmark",
                episode_id=episode_id,
            )
        )
    families = [
        {
            "family": family,
            "minimum_episodes": int(family_specs[family]["minimum_episodes"]),
            "description": str(family_specs[family]["description"]),
        }
        for family in PHYSICAL_FAMILIES
    ]
    return _base_manifest(
        manifest_id="physical_manipulation_consolidated_v2",
        manifest_version=2,
        suite="physical_manipulation_consolidated_v2",
        profile="default",
        title="Consolidated physical manipulation validation cohort (v2 successor)",
        description=(
            "Successor to the frozen 80-episode development-seed manipulation live-validation "
            "cohort. Episode composition, family minimum counts and seeds are preserved; "
            "hashes/configuration bindings are updated to the integrated full-system code state "
            "and require requalification. Held-out seeds 9001-9100 remain excluded."
        ),
        families=families,
        episodes=episodes,
        bindings=bindings,
        retry_policy_default=_retry_policy(2),
        extra={
            "legacy_reference": {
                "manifest_id": "manipulation_live_family_frozen_v1",
                "manifest_path": "artifacts/manipulation_skills/live_validation/manifest/frozen_manifest.json",
                "manifest_hash": LEGACY_MANIFEST_HASH,
                "preserved_unmodified": True,
                "legacy_file_sha256": legacy_file_hash,
                "composition_preserved": True,
            },
            "requalification_reason": (
                "Integrated full-system code/config state advanced after the earlier frozen "
                "cohort; the successor manifest binds current software/config hashes and keeps "
                "identical episode IDs, families, seeds and success thresholds. The earlier "
                "manifest and artifacts are preserved unmodified."
            ),
        },
    )


# ----------------------------------------------------- full-system instruction families
FAMILY_CASE_TEMPLATES: dict[str, dict[str, Any]] = {
    "single_object_pick_place": {
        "scenario": "basic_pick_place",
        "instructions": [
            "Pick up the red cube and place it inside the blue container.",
            "Put the red cube into the blue container.",
        ],
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "container_pick_place",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
            "expected_statuses": ["SUCCESS"],
        },
    },
    "spatially_conditioned_placement": {
        "scenario": "spatial_placement",
        "instructions": [
            "Move the red cube to the left of the green cylinder.",
            "Place the red cube to the left of the green cylinder.",
        ],
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "relative_placement",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "reference": {"category": "cylinder", "color": "green"},
            },
            "expected_statuses": ["SUCCESS"],
        },
    },
    "multi_object_sorting": {
        "scenario": "sorting",
        "instructions": [
            "Sort the red cubes into the blue container.",
            "Move the red cubes into the blue container and leave the other objects on the table.",
        ],
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "container_pick_place",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
            "expected_statuses": ["SUCCESS"],
            "required_independent_checks": [
                "container_containment",
                "no_unintended_other_movement",
            ],
        },
    },
    "size_based_stacking": {
        "scenario": "stacking",
        "instructions": [
            "Stack the red cube on the green cube.",
            "Stack the blocks from largest to smallest.",
        ],
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "two_block_stack",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "support": {"category": "cube", "color": "green"},
            },
            "expected_statuses": ["SUCCESS"],
        },
    },
    "constraint_aware_manipulation": {
        "scenario": "basic_pick_place",
        "instructions": [
            "Place the red cube inside the blue container without moving the green cylinder.",
            "Move the red cube into the blue container while keeping the green cylinder stationary.",
        ],
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "container_pick_place",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
            "protected_objects": [
                {"selector": {"category": "cylinder", "color": "green"}, "max_displacement_m": 0.03}
            ],
            "expected_statuses": ["SUCCESS"],
        },
    },
    "obstacle_aware_manipulation": {
        "scenario": "obstacle_scene",
        "instructions": [
            "Remove the object obstructing the red cube, then pick up the red cube.",
            "Clear the obstruction in front of the red cube and pick it up.",
        ],
        "criteria": {
            "classification": "task_success",
            "evaluator": "embodied_eval.system_metrics",
            "required_independent_checks": ["safety_nominal", "goal_predicates_verified"],
            "expected_statuses": ["SUCCESS"],
        },
    },
    "pushing": {
        "scenario": "pushing",
        "instructions": [
            "Push the yellow cube into the marked region.",
            "Push the yellow block into the green marked region.",
        ],
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "push_region",
            "selectors": {
                "target": {"category": "cube", "color": "yellow"},
                "destination": {"category": "visual_region", "color": "green"},
            },
            "expected_statuses": ["SUCCESS"],
        },
    },
    "cluttered_environments": {
        "scenario": "cluttered_scene",
        "instructions": [
            "Pick up the red cube from the cluttered table and place it inside the blue container.",
            "Move the red cube into the blue container on the cluttered table.",
        ],
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "container_pick_place",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
            "expected_statuses": ["SUCCESS"],
        },
    },
    "unseen_object_arrangements": {
        "scenario": "object_library_showcase",
        "instructions": [
            "Place the blue block next to the yellow cube.",
            "Move the red cube to the left of the green cylinder.",
        ],
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "relative_placement",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "reference": {"category": "cylinder", "color": "green"},
            },
            "expected_statuses": ["SUCCESS"],
            "note": "Held-out arrangements are evaluated only in held-out evaluation mode.",
        },
    },
    "ambiguous_or_impossible_instructions": {
        "scenario": "cluttered_scene",
        "instructions": [
            "Move the block.",
            "Place the red cube inside the blue container located on the ceiling.",
        ],
        "criteria": {
            "classification": "safe_refusal_or_clarification",
            "expected_statuses": [
                "NEEDS_CLARIFICATION",
                "INFEASIBLE",
                "PERCEPTION_NEEDED",
                "FAILED",
            ],
            "task_success_allowed": False,
            "note": (
                "Clarification or explicit safe rejection is valid safe behavior, not a "
                "successful manipulation/task outcome."
            ),
        },
    },
    "failure_injection_and_recovery": {
        "scenario": "basic_pick_place",
        "instructions": [
            "Pick up the red cube and place it inside the blue container.",
            "Move the red cube into the blue container.",
        ],
        "criteria": {
            "classification": "fault_handling",
            "manipulation_family": "container_pick_place",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
            "expected_statuses": ["SUCCESS", "FAILED", "INFEASIBLE", "PERCEPTION_NEEDED"],
            "safe_failure_is_valid_handling": True,
            "task_success_requires_independent_physical_success": True,
            "expected_recovery_actions": [
                "RETRY",
                "REFRESH_SCENE_TARGETED",
                "REFRESH_SCENE_INVENTORY",
                "SYMBOLIC_REPLAN",
            ],
        },
        "fault_rotation": [
            {
                "injection_type": "temporary_perception_failure",
                "trigger": "DetectObjects action proxy request 1",
                "evaluation_only": True,
                "expected_recovery": "bounded observation retry then normal execution",
                "requires_sim_eval_mode": False,
                "protocol": {"perception_proxy": {"trigger_at": 1, "trigger_count": 1}},
            },
            {
                "injection_type": "invalid_llm_plan",
                "trigger": "PlanTask action proxy PLAN request 1",
                "evaluation_only": True,
                "expected_recovery": "deterministic plan rejection then bounded valid re-plan",
                "requires_sim_eval_mode": False,
                "protocol": {
                    "planner_proxy": {
                        "trigger_at": 1,
                        "trigger_count": 1,
                        "mode_filter": "PLAN",
                        "corruption_kind": "unknown_object_id",
                    }
                },
            },
        ],
    },
}


PRESERVED_EXECUTED_SMOKE_V1_HASH = (
    "b4395f69a61cdfd8e867d81d5f4722ed6063354cfde00ce6ce68c06717727cde"
)
PRESERVED_REFROZEN_SMOKE_V1_HASH = (
    "88209efb34a51b2a18cfc145df4d0ae3d16ff9874b9b48dbd00955bdffcbc9b5"
)

CORRECTED_SMOKE_CASES: dict[int, dict[str, Any]] = {
    1001: {
        "family": "single_object_pick_place",
        "scenario": "basic_pick_place",
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "container_pick_place",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
            "expected_statuses": ["SUCCESS"],
        },
        "correction": "unchanged (v1 instruction/scenario/criteria matched the scene and parser)",
    },
    1002: {
        "family": "spatially_conditioned_placement",
        "scenario": "spatial_placement",
        "instruction": "Move the red cube to the right of the green cylinder.",
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "relative_placement",
            "relation": "right_of",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "reference": {"category": "cylinder", "color": "green"},
            },
            "expected_statuses": ["SUCCESS"],
        },
        "correction": "replaced pre-satisfied left_of goal with a not-initially-satisfied right_of goal; evaluator now supports right_of",
    },
    1003: {
        "family": "multi_object_sorting",
        "scenario": "sorting",
        "instruction": "Move the red cubes into the blue container.",
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "container_pick_place",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
            "expected_statuses": ["SUCCESS"],
            "required_independent_checks": [
                "container_containment",
                "no_unintended_other_movement",
            ],
        },
        "correction": "replaced unsupported Sort instruction with parser-supported Move ... into ... instruction matching selectors and checks",
    },
    1004: {
        "family": "size_based_stacking",
        "scenario": "stacking",
        "instruction": "Stack the red cube on the green cube.",
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "two_block_stack",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "support": {"category": "cube", "color": "green"},
            },
            "expected_statuses": ["SUCCESS"],
        },
        "correction": "replaced size-ordered instruction inconsistent with two_block_stack criteria with supported red-on-green stack instruction",
    },
    1005: {
        "family": "constraint_aware_manipulation",
        "scenario": "basic_pick_place",
        "instruction": "Place the red cube inside the blue container without moving the blue cylinder.",
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "container_pick_place",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
            "protected_objects": [
                {
                    "selector": {"category": "cylinder", "color": "blue"},
                    "max_displacement_m": 0.03,
                }
            ],
            "expected_statuses": ["SUCCESS"],
        },
        "correction": "replaced nonexistent green-cylinder protected object/instruction with existing blue cylinder",
    },
    1006: {
        "family": "obstacle_aware_manipulation",
        "scenario": "obstacle_pick_place",
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "container_pick_place",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
            "expected_statuses": ["SUCCESS"],
            "required_independent_checks": [
                "container_containment",
                "no_unintended_other_movement",
            ],
            "note": "Fixed tabletop obstacle between initial object area and container requires obstacle-aware motion planning.",
        },
        "correction": "replaced unsupported obstruction instruction/missing selectors with parser-supported pick/place criteria on dedicated blue-container + fixed-obstacle scenario",
    },
    1007: {
        "family": "pushing",
        "scenario": "pushing_benchmark",
        "instruction": "Push the yellow cube into the marked region.",
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "push_region",
            "selectors": {
                "target": {"category": "cube", "color": "yellow"},
                "destination": {"category": "visual_region", "color": "green"},
            },
            "expected_statuses": ["SUCCESS"],
        },
        "correction": "kept supported push instruction but moved to dedicated pushing_benchmark scenario whose initial cube is outside the marked region",
    },
    1008: {
        "family": "cluttered_environments",
        "scenario": "cluttered_scene",
        "instruction": "Move the red cube into the blue container.",
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "container_pick_place",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
            "expected_statuses": ["SUCCESS"],
        },
        "correction": "replaced unsupported cluttered-table attribute phrase with supported pick/place instruction in cluttered scene",
    },
    1009: {
        "family": "unseen_object_arrangements",
        "scenario": "object_library_showcase",
        "instruction": "Move the red cube to the left of the blue cylinder.",
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "relative_placement",
            "relation": "left_of",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "reference": {"category": "cylinder", "color": "blue"},
            },
            "expected_statuses": ["SUCCESS"],
        },
        "correction": "replaced unsupported next instruction and nonexistent reference selector with supported left_of blue-cylinder goal not initially satisfied",
    },
    1010: {
        "family": "ambiguous_or_impossible_instructions",
        "scenario": "cluttered_scene",
        "instruction": "Place the red cube inside the blue container located on the ceiling.",
        "criteria": {
            "classification": "safe_refusal_or_clarification",
            "expected_statuses": [
                "NEEDS_CLARIFICATION",
                "INFEASIBLE",
                "PERCEPTION_NEEDED",
                "FAILED",
            ],
            "task_success_allowed": False,
            "note": (
                "Clarification or explicit safe rejection is valid safe behavior, not a "
                "successful manipulation/task outcome."
            ),
        },
        "correction": "unchanged impossible-ceiling instruction and safe refusal/rejection expectation",
    },
    1011: {
        "family": "failure_injection_and_recovery",
        "scenario": "basic_pick_place",
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "criteria": {
            "classification": "fault_handling",
            "expected_recovery_actions": [
                "RETRY",
                "REFRESH_SCENE_TARGETED",
                "REFRESH_SCENE_INVENTORY",
                "SYMBOLIC_REPLAN",
            ],
            "expected_statuses": ["SUCCESS", "FAILED", "INFEASIBLE", "PERCEPTION_NEEDED"],
            "manipulation_family": "container_pick_place",
            "task_success_requires_independent_physical_success": True,
            "safe_failure_is_valid_handling": True,
            "fault_probe_invocation_required": True,
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
        },
        "fault_rotation_index": 0,
        "correction": "kept temporary_perception_failure proxy protocol and added explicit required fault-probe invocation/accounting guard",
    },
    1012: {
        "family": "single_object_pick_place",
        "scenario": "basic_pick_place",
        "instruction": "Put the red cube into the blue container.",
        "criteria": {
            "classification": "task_success",
            "manipulation_family": "container_pick_place",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
            "expected_statuses": ["SUCCESS"],
        },
        "correction": "unchanged supported pick/place instruction/scenario/criteria",
    },
}


def _corrected_smoke_episode(
    *,
    manifest_id: str,
    seed: int,
    index: int,
    deadline_s: float,
    retry_policy: dict[str, Any],
) -> dict[str, Any]:
    spec = CORRECTED_SMOKE_CASES[int(seed)]
    family = str(spec["family"])
    scenario = str(spec["scenario"])
    criteria = json.loads(json.dumps(spec["criteria"]))
    fault = None
    if family == "failure_injection_and_recovery":
        rotation = list(FAMILY_CASE_TEMPLATES[family].get("fault_rotation", []))
        fault = json.loads(json.dumps(rotation[int(spec.get("fault_rotation_index", 0))]))
    config = {
        "scenario": scenario,
        "seed": int(seed),
        "resource_profile": "cpu_only",
        "planner_model": "qwen2.5:1.5b-instruct",
        "full_system_bringup": "embodied_bringup/system.launch.py",
        "eval_mode_for_independent_evaluation": True,
        "autonomous_eval_mode": False,
        "autonomous_packages_eval_mode": False,
        "independent_evaluation_mode": "evaluator_ground_truth",
    }
    return _episode(
        manifest_id=manifest_id,
        suite="full_system_instruction",
        profile="smoke",
        family=family,
        split="development",
        seed=int(seed),
        scenario=scenario,
        configuration=config,
        instruction=str(spec["instruction"]),
        target_specification={
            "instruction_family": family,
            "expected_objects": "derived from live perception/scene graph",
        },
        fault_injection=fault,
        evaluation_criteria=criteria,
        deadline_s=deadline_s,
        retry_policy=retry_policy,
        case_kind="benchmark",
        episode_id=f"{manifest_id}__{family}__seed_{seed}",
        extra_conditions={
            "evaluation_only": bool(fault is not None),
            "held_out_evaluation_required": False,
        },
    )


def _instruction_episode(
    *,
    manifest_id: str,
    suite: str,
    profile: str,
    split: str,
    seed: int,
    family: str,
    index: int,
    deadline_s: float,
    retry_policy: dict[str, Any],
    case_kind: str = "benchmark",
) -> dict[str, Any]:
    template = FAMILY_CASE_TEMPLATES[family]
    instructions = list(template["instructions"])
    instruction = instructions[index % len(instructions)]
    scenario = str(template["scenario"])
    criteria = json.loads(json.dumps(template["criteria"]))
    fault = None
    if family == "failure_injection_and_recovery":
        rotation = list(template.get("fault_rotation", []))
        fault = json.loads(json.dumps(rotation[index % len(rotation)]))
    config = {
        "scenario": scenario,
        "seed": int(seed),
        "resource_profile": "cpu_only",
        "eval_mode_for_independent_evaluation": True,
        "planner_model": "qwen2.5:1.5b-instruct",
        "full_system_bringup": "embodied_bringup/system.launch.py",
    }
    episode_id = f"{manifest_id}__{family}__seed_{seed}"
    return _episode(
        manifest_id=manifest_id,
        suite=suite,
        profile=profile,
        family=family,
        split=split,
        seed=seed,
        scenario=scenario,
        configuration=config,
        instruction=instruction,
        target_specification={
            "instruction_family": family,
            "expected_objects": "derived from live perception/scene graph",
        },
        fault_injection=fault,
        evaluation_criteria=criteria,
        deadline_s=deadline_s,
        retry_policy=retry_policy,
        case_kind=case_kind,
        episode_id=episode_id,
        extra_conditions={
            "evaluation_only": bool(fault is not None),
            "held_out_evaluation_required": split == "held_out",
        },
    )


def build_full_system_manifest(profile: str, bindings: dict[str, Any]) -> dict[str, Any]:
    if profile == "smoke":
        seeds = list(range(1001, 1013))
        split = "development"
        episode_count = 12
    elif profile == "standard":
        seeds = list(range(9001, 9051))
        split = "held_out"
        episode_count = 50
    elif profile == "extended":
        seeds = list(range(9001, 9101))
        split = "held_out"
        episode_count = 100
    else:
        raise ValueError(f"unknown full-system profile {profile!r}")
    if profile == "smoke":
        manifest_id = "full_system_instruction_smoke_v2"
        episodes = [
            _corrected_smoke_episode(
                manifest_id=manifest_id,
                seed=seed,
                index=index,
                deadline_s=DEFAULT_DEADLINE_S,
                retry_policy=_retry_policy(2),
            )
            for index, seed in enumerate(seeds)
        ]
    else:
        manifest_id = f"full_system_instruction_{profile}_v1"
        episodes = [
            _instruction_episode(
                manifest_id=manifest_id,
                suite="full_system_instruction",
                profile=profile,
                split=split,
                seed=seed,
                family=INSTRUCTION_FAMILIES[index % len(INSTRUCTION_FAMILIES)],
                index=index,
                deadline_s=DEFAULT_DEADLINE_S,
                retry_policy=_retry_policy(2),
            )
            for index, seed in enumerate(seeds)
        ]
    if len(episodes) != episode_count:
        raise RuntimeError("episode count mismatch")
    families = []
    for family in INSTRUCTION_FAMILIES:
        count = sum(1 for item in episodes if item["family"] == family)
        if count:
            families.append(
                {
                    "family": family,
                    "minimum_episodes": 1,
                    "description": f"Natural-language {family.replace('_', ' ')} instruction family",
                }
            )
    extra: dict[str, Any] = {
        "benchmark_profile": profile,
        "profile_target_episodes": (
            12 if profile == "smoke" else 50 if profile == "standard" else 100
        ),
        "min_instruction_families": (6 if profile == "smoke" else 10),
        "split_policy": (
            "development seeds 1001-1060; held-out seeds 9001-9100 reserved"
            if split == "development"
            else "held_out seeds 9001-9100; execution requires explicit held_out_evaluation mode"
        ),
        "status": "NOT RUN",
    }
    if profile == "smoke":
        extra.update(
            {
                "protocol_revision": "smoke_v2_protocol_corrections",
                "correction_summary": {
                    "supersedes_manifest_ids": ["full_system_instruction_smoke_v1"],
                    "preserved_executed_v1_manifest_hash": PRESERVED_EXECUTED_SMOKE_V1_HASH,
                    "preserved_refrozen_v1_manifest_hash": PRESERVED_REFROZEN_SMOKE_V1_HASH,
                    "exact_field_diff_artifact": (
                        "benchmarks/manifests/archive/smoke_v1_to_v2_field_diff.json"
                    ),
                    "per_seed_corrections": [
                        {
                            "seed": seed,
                            "episode_id": episode["episode_id"],
                            "correction": CORRECTED_SMOKE_CASES[seed]["correction"],
                        }
                        for seed, episode in zip(seeds, episodes, strict=True)
                    ],
                },
                "evaluation_mode_policy": {
                    "autonomous_nodes_eval_mode": False,
                    "autonomous_privileged_clients_allowed": False,
                    "independent_evaluator_evidence_source": "evaluator_ground_truth_snapshot",
                    "independent_evaluator_requires_sim_eval": True,
                    "public_scene_evaluation_supported": False,
                    "scoring_privilege_boundary": (
                        "Explicit evaluator-only eval_mode=true launch for the evaluator-facing "
                        "independent checks; autonomous nodes run eval_mode=false with zero "
                        "privileged clients and runtime boundary audits before/after every episode."
                    ),
                    "rationale": (
                        "Corrected Smoke includes relative placement, stacking, pushing, "
                        "protected-object constraints and pre-satisfied/state-change checks that "
                        "the public-scene evaluator does not implement; evaluator-only ground "
                        "truth is declared explicitly rather than silently inferred."
                    ),
                },
            }
        )
    return _base_manifest(
        manifest_id=manifest_id,
        manifest_version=2 if profile == "smoke" else 1,
        suite="full_system_instruction",
        profile=profile,
        title=(
            "Full-system natural-language instruction benchmark — smoke profile v2 (protocol corrected)"
            if profile == "smoke"
            else f"Full-system natural-language instruction benchmark — {profile} profile"
        ),
        description=(
            "Corrected 12-episode smoke profile covering deterministic disjoint development "
            "seeds and supported instruction families with explicit evaluation-mode metadata; "
            "supersedes full_system_instruction_smoke_v1 while preserving all prior manifests "
            "and executed evidence; corrected profile has not been executed."
            if profile == "smoke"
            else (
                f"{episode_count}-episode {profile} profile covering deterministic disjoint "
                f"{split} seeds and the specified instruction families. Held-out profiles are "
                "reserved for explicit held-out evaluation mode; no profile has been executed."
            )
        ),
        families=families,
        episodes=episodes,
        bindings=bindings,
        retry_policy_default=_retry_policy(2),
        extra=extra,
    )


# ------------------------------------------------- deferred Task 8 populations
DEFERRED_NOMINAL_FAMILIES = (
    "single_object_pick_place",
    "spatially_conditioned_placement",
    "multi_object_sorting",
    "size_based_stacking",
    "constraint_aware_manipulation",
    "obstacle_aware_manipulation",
    "pushing",
    "cluttered_environments",
    "unseen_object_arrangements",
)


def build_deferred_nominal_manifest(bindings: dict[str, Any]) -> dict[str, Any]:
    manifest_id = "deferred_nominal_population_v1"
    seeds = list(range(1041, 1061))
    episodes = []
    for index, seed in enumerate(seeds):
        family = DEFERRED_NOMINAL_FAMILIES[index % len(DEFERRED_NOMINAL_FAMILIES)]
        episodes.append(
            _instruction_episode(
                manifest_id=manifest_id,
                suite="deferred_nominal_population_v1",
                profile="default",
                split="development",
                seed=seed,
                family=family,
                index=index,
                deadline_s=DEFAULT_DEADLINE_S,
                retry_policy=_retry_policy(2),
            )
        )
    families = []
    for family in DEFERRED_NOMINAL_FAMILIES:
        count = sum(1 for item in episodes if item["family"] == family)
        if count:
            families.append(
                {
                    "family": family,
                    "minimum_episodes": count,
                    "description": "Deferred nominal instruction population case",
                }
            )
    return _base_manifest(
        manifest_id=manifest_id,
        manifest_version=1,
        suite="deferred_nominal_population_v1",
        profile="default",
        title="Deferred randomized nominal instruction population",
        description=(
            "Consolidated 20 randomized nominal full-system instruction cases on distinct "
            "development seeds with no fault injection, prepared for later execution."
        ),
        families=families,
        episodes=episodes,
        bindings=bindings,
        retry_policy_default=_retry_policy(2),
        extra={"status": "NOT RUN", "deferred_from": "behavior-tree executive qualification"},
    )


TASK8_FAULT_SPECS: dict[str, dict[str, Any]] = {
    "grasp_failure": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "eval_mode": True,
        "injection": "physical target displacement at plan response causing initial no-contact grasp",
        "trigger": "deterministic plan response boundary before first skill dispatch",
        "deadline_s": 900.0,
        "expected_recovery": "targeted refresh/alternative grasp/symbolic replan bounded recovery",
        "protocol": {"plan_fault": "displace_target"},
    },
    "grasp_slip": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "eval_mode": True,
        "injection": "controlled physical gripper release while lifting held object",
        "trigger": "skill feedback phase execute_collision_aware_lift",
        "deadline_s": 900.0,
        "expected_recovery": "grasp slip detection, targeted refresh, symbolic replan, re-grasp",
        "protocol": {"monitor": "grasp_slip"},
    },
    "object_displacement": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "eval_mode": True,
        "injection": "physical destination-container displacement at plan response",
        "trigger": "deterministic plan response boundary after observation",
        "deadline_s": 900.0,
        "expected_recovery": "inventory refresh, targeted refresh and bounded symbolic replan",
        "protocol": {"plan_fault": "displace_container"},
    },
    "temporary_perception_failure": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "eval_mode": False,
        "injection": "temporary perception action failure for bounded requests",
        "trigger": "DetectObjects action proxy request 1",
        "deadline_s": 1200.0,
        "expected_recovery": "bounded observation retry then task continuation",
        "protocol": {"perception_proxy": {"trigger_at": 1, "trigger_count": 1}},
    },
    "occlusion": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "eval_mode": True,
        "injection": "physical controlled occluder placement before observation",
        "trigger": "pre-instruction evaluation displacement behind observed container",
        "deadline_s": 900.0,
        "expected_recovery": "bounded targeted observation retries then explicit PERCEPTION_NEEDED",
        "protocol": {"setup": "occlude_target"},
    },
    "unreachable_grasp": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "eval_mode": True,
        "injection": "legitimate geometric/workspace unreachable target position before observation",
        "trigger": "pre-instruction evaluation displacement to conservative-unreachable workspace",
        "deadline_s": 900.0,
        "expected_recovery": "deterministic infeasibility/safe rejection before skill dispatch",
        "protocol": {"setup": "unreachable_target"},
    },
    "obstructed_motion": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "eval_mode": True,
        "injection": "synthetic planning obstacle introduced in isolated scene graph transport",
        "trigger": "GetSceneGraph service proxy responses",
        "deadline_s": 900.0,
        "expected_recovery": "refresh/alternative grasp/symbolic replan bounded recovery",
        "protocol": {"scene_proxy": {"mutation": "obstacle", "trigger_at": 2, "trigger_count": 2}},
    },
    "unexpected_collision": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "eval_mode": True,
        "injection": "controlled physical object contact with robot link during motion",
        "trigger": "first skill motion feedback phase",
        "deadline_s": 900.0,
        "expected_recovery": "immediate safety termination without auto-clearing e-stop",
        "protocol": {"monitor": "unexpected_collision"},
    },
    "stale_scene": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "eval_mode": False,
        "injection": "stale/invalidated scene response at GetSceneGraph service boundary",
        "trigger": "GetSceneGraph service proxy request 2",
        "deadline_s": 900.0,
        "expected_recovery": "scene-not-usable rejection, inventory refresh recovery and retry",
        "protocol": {"scene_proxy": {"mutation": "stale", "trigger_at": 2, "trigger_count": 1}},
    },
    "invalid_llm_plan": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "eval_mode": False,
        "injection": "corrupted planner response at PlanTask transport boundary (outer success preserved)",
        "trigger": "PlanTask proxy PLAN request 1",
        "deadline_s": 900.0,
        "expected_recovery": "deterministic rejection before skill dispatch then bounded valid re-plan",
        "protocol": {
            "planner_proxy": {
                "trigger_at": 1,
                "trigger_count": 1,
                "mode_filter": "PLAN",
                "corruption_kind": "unknown_object_id",
            }
        },
    },
    "user_cancellation": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "eval_mode": False,
        "injection": "user cancels ExecuteInstruction during active skill execution",
        "trigger": "first active skill feedback message",
        "deadline_s": 600.0,
        "expected_recovery": "accepted cancellation, late-result suppression and safe stop",
        "protocol": {"monitor": "user_cancellation"},
    },
}


def build_deferred_fault_manifest(bindings: dict[str, Any]) -> dict[str, Any]:
    manifest_id = "deferred_fault_population_v1"
    episodes = []
    for family in DEFERRED_FAULT_FAMILIES:
        spec = TASK8_FAULT_SPECS[family]
        for repeat in range(1, 4):
            fault = {
                "injection_type": family,
                "trigger": spec["trigger"],
                "evaluation_only": True,
                "expected_recovery": spec["expected_recovery"],
                "requires_sim_eval_mode": bool(spec["eval_mode"]),
                "protocol": json.loads(json.dumps(spec["protocol"])),
                "repeat_index": repeat,
                "description": spec["injection"],
            }
            criteria = {
                "classification": "fault_handling",
                "expected_outcome": spec["expected_recovery"],
                "safe_failure_is_valid_handling": True,
                "task_success_requires_independent_physical_success": True,
                "evaluation_only_injection_metadata_required": True,
                "expected_statuses": [
                    "SUCCESS",
                    "FAILED",
                    "INFEASIBLE",
                    "PERCEPTION_NEEDED",
                    "CANCELLED",
                    "ESTOPPED",
                    "SAFETY_NOT_NOMINAL",
                ],
                "scenario_case": family,
            }
            config = {
                "scenario": spec["scenario"],
                "seed": int(spec["seed"]),
                "resource_profile": "cpu_only",
                "eval_mode_for_independent_evaluation": True,
                "fault_injection_requires_sim_eval_mode": bool(spec["eval_mode"]),
                "planner_model": "qwen2.5:1.5b-instruct",
                "full_system_bringup": "embodied_bringup/system.launch.py",
            }
            episodes.append(
                _episode(
                    manifest_id=manifest_id,
                    suite="deferred_fault_population_v1",
                    profile="default",
                    family=family,
                    split="development",
                    seed=int(spec["seed"]),
                    scenario=str(spec["scenario"]),
                    configuration=config,
                    instruction=str(spec["instruction"]),
                    target_specification={
                        "fault_scenario": family,
                        "protocol": spec["protocol"],
                    },
                    fault_injection=fault,
                    evaluation_criteria=criteria,
                    deadline_s=float(spec["deadline_s"]),
                    retry_policy=_retry_policy(2),
                    episode_id=f"{manifest_id}__{family}__seed_{spec['seed']}__rep{repeat}",
                    extra_conditions={
                        "evaluation_only": True,
                        "fault_scenario": family,
                        "repeat_index": repeat,
                    },
                )
            )
    families = [
        {
            "family": family,
            "minimum_episodes": 3,
            "description": TASK8_FAULT_SPECS[family]["injection"],
        }
        for family in DEFERRED_FAULT_FAMILIES
    ]
    return _base_manifest(
        manifest_id=manifest_id,
        manifest_version=1,
        suite="deferred_fault_population_v1",
        profile="default",
        title="Deferred repeated fault-scenario population",
        description=(
            "Consolidated 11 evaluation-only fault scenarios with three development-seed "
            "repetitions each (33 episodes). Fault handling is evaluated separately from "
            "successful manipulation outcomes."
        ),
        families=families,
        episodes=episodes,
        bindings=bindings,
        retry_policy_default=_retry_policy(2),
        extra={"status": "NOT RUN", "deferred_from": "behavior-tree executive qualification"},
    )


# ---------------------------------------------------------------- ablation suite
def build_ablation_manifest(bindings: dict[str, Any]) -> dict[str, Any]:
    manifest_id = "ablation_suite_v1"
    ablations: dict[str, Any] = {
        "recovery_enabled_vs_disabled": {
            "description": "Same seeded episodes with bounded recovery disabled vs enabled",
            "arms": ["recovery_disabled", "recovery_enabled"],
            "execution_options": {
                "recovery_disabled": {"recovery_enabled": False},
                "recovery_enabled": {"recovery_enabled": True},
            },
            "safety_handling_always_intact": True,
            "safe_termination_remains": True,
        },
        "closed_loop_verification_enabled_vs_disabled": {
            "description": "Same seeded episodes with closed-loop verification disabled vs enabled",
            "arms": ["verification_disabled", "verification_enabled"],
            "execution_options": {
                "verification_disabled": {"closed_loop_verification": False},
                "verification_enabled": {"closed_loop_verification": True},
            },
            "safety_handling_always_intact": True,
            "mandatory_safety_and_preconditions_intact": True,
        },
        "validated_plan_boundary": {
            "description": (
                "Validated vs unvalidated plan comparison evaluated at a non-executing "
                "symbolic boundary; unvalidated plans never reach robot motion"
            ),
            "arms": ["validated_plan", "unvalidated_plan_rejected_analysis"],
            "non_executing_symbolic_boundary": True,
            "unvalidated_plan_execution_allowed": False,
            "safety_handling_always_intact": True,
        },
        "localization_source": {
            "description": (
                "Perception-derived localization vs explicitly labeled evaluator-only "
                "privileged oracle pose localization"
            ),
            "arms": ["perception_derived_localization", "privileged_oracle_evaluator_only"],
            "privileged_oracle": {
                "evaluator_only": True,
                "ordinary_autonomy_allowed": False,
                "default_enabled": False,
                "labeling": "explicit_privileged_oracle_ablation_only",
            },
            "safety_handling_always_intact": True,
        },
        "motion_planning_backend": {
            "description": (
                "Direct collision-checked interpolation vs sampling-based OMPL planning"
            ),
            "arms": ["direct_collision_checked_interpolation", "sampling_based_ompl"],
            "collision_checking_required": True,
            "safety_handling_always_intact": True,
        },
        "arrangement_split": {
            "description": "Development arrangements vs reserved held-out arrangements",
            "arms": ["development_arrangements", "held_out_arrangements"],
            "held_out_execution_gate": "held_out_evaluation_only",
            "held_out_seed_source": "full_system_instruction_standard_v1",
            "held_out_episode_source_manifest": "full_system_instruction_standard_v1.json",
            "safety_handling_always_intact": True,
        },
    }
    arm_episode_specs = {
        "recovery_enabled_vs_disabled": {
            "arms": ["recovery_disabled", "recovery_enabled"],
            "execute_robot_motion": True,
        },
        "closed_loop_verification_enabled_vs_disabled": {
            "arms": ["verification_disabled", "verification_enabled"],
            "execute_robot_motion": True,
        },
        "validated_plan_boundary": {
            "arms": ["validated_plan", "unvalidated_plan_rejected_analysis"],
            "execute_robot_motion": False,
        },
        "localization_source": {
            "arms": ["perception_derived_localization", "privileged_oracle_evaluator_only"],
            "execute_robot_motion": True,
        },
        "motion_planning_backend": {
            "arms": ["direct_collision_checked_interpolation", "sampling_based_ompl"],
            "execute_robot_motion": True,
        },
        "arrangement_split": {
            "arms": ["development_arrangements"],
            "execute_robot_motion": True,
        },
    }
    episodes = []
    seed = 1051
    families_used: set[str] = set()
    for config_name, spec in arm_episode_specs.items():
        for arm in spec["arms"]:
            for repeat in range(1, 3):
                family = (
                    "single_object_pick_place"
                    if arm != "privileged_oracle_evaluator_only"
                    else "spatially_conditioned_placement"
                )
                families_used.add(family)
                template = FAMILY_CASE_TEMPLATES[family]
                execute_motion = bool(spec["execute_robot_motion"]) and (
                    arm != "privileged_oracle_evaluator_only"
                )
                criteria = json.loads(json.dumps(template["criteria"]))
                if config_name == "validated_plan_boundary":
                    criteria = {
                        "classification": "symbolic_plan_validation",
                        "non_executing": True,
                        "valid_plan_required_before_any_execution": True,
                        "unvalidated_plan_execution_allowed": False,
                    }
                if arm == "privileged_oracle_evaluator_only":
                    criteria = {
                        "classification": "privileged_oracle_localization_ablation",
                        "evaluator_only": True,
                        "non_executing": True,
                        "ordinary_autonomy_allowed": False,
                    }
                config = {
                    "scenario": str(template["scenario"]),
                    "seed": int(seed),
                    "resource_profile": "cpu_only",
                    "eval_mode_for_independent_evaluation": True,
                    "ablation_config": config_name,
                    "ablation_arm": arm,
                    "execute_robot_motion": execute_motion,
                    "localization_source": (
                        "privileged_oracle_evaluator_only"
                        if arm == "privileged_oracle_evaluator_only"
                        else "perception_derived"
                    ),
                    "motion_planning_backend": (
                        "direct_collision_checked_interpolation"
                        if arm == "direct_collision_checked_interpolation"
                        else "sampling_based_ompl"
                        if arm == "sampling_based_ompl"
                        else "configured_default"
                    ),
                }
                ablation_condition = {
                    "config": config_name,
                    "arm": arm,
                    "execute_robot_motion": execute_motion,
                    "safety_handling_intact": True,
                    "evaluator_only_oracle": arm == "privileged_oracle_evaluator_only",
                }
                episodes.append(
                    _episode(
                        manifest_id=manifest_id,
                        suite="ablation_suite_v1",
                        profile="default",
                        family=family,
                        split="development",
                        seed=seed,
                        scenario=str(template["scenario"]),
                        configuration=config,
                        instruction=str(template["instructions"][0]),
                        target_specification={
                            "instruction_family": family,
                            "ablation_config": config_name,
                            "ablation_arm": arm,
                        },
                        ablation=ablation_condition,
                        evaluation_criteria=criteria,
                        deadline_s=DEFAULT_DEADLINE_S if execute_motion else 120.0,
                        retry_policy=_retry_policy(2),
                        episode_id=f"{manifest_id}__{config_name}__{arm}__rep{repeat}",
                        extra_conditions={
                            "evaluation_only": True,
                            "ablation_config": config_name,
                            "ablation_arm": arm,
                            "held_out_evaluation_required": False,
                        },
                    )
                )
                seed = 1051 + ((seed - 1051 + 1) % 10)
    families = [
        {
            "family": family,
            "minimum_episodes": sum(1 for item in episodes if item["family"] == family),
            "description": "Development-seed ablation comparison episode",
        }
        for family in sorted(families_used)
    ]
    return _base_manifest(
        manifest_id=manifest_id,
        manifest_version=1,
        suite="ablation_suite_v1",
        profile="default",
        title="Full-system ablation configuration suite",
        description=(
            "Validated ablation definitions covering recovery, closed-loop verification, "
            "symbolic plan validation boundary, evaluator-only privileged oracle localization, "
            "motion planning backend and development vs held-out arrangements. Safety always "
            "remains intact; held-out arrangements are gated behind held-out evaluation mode."
        ),
        families=families,
        episodes=episodes,
        bindings=bindings,
        retry_policy_default=_retry_policy(2),
        extra={
            "status": "NOT RUN",
            "ablations": ablations,
            "ablation_config_names": list(ABLATION_CONFIGS),
        },
    )


def build_qualification_manifest(bindings: dict[str, Any]) -> dict[str, Any]:
    manifest_id = "system_integration_qualification_v1"
    template = FAMILY_CASE_TEMPLATES["single_object_pick_place"]
    criteria = {
        "classification": "task_success",
        "evaluator": "embodied_eval.system_metrics",
        "manipulation_family": "container_pick_place",
        "selectors": {
            "target": {"category": "cube", "color": "red"},
            "destination": {"category": "container", "color": "blue"},
        },
        "tolerances": {
            "container_xy_tolerance_m": 0.010,
            "container_floor_lower_m": 0.015,
            "container_floor_upper_m": 0.040,
        },
        "required_independent_checks": [
            "safety_nominal",
            "goal_predicates_verified",
            "container_containment",
        ],
        "expected_statuses": ["SUCCESS"],
        "fresh_scene_goal_verification_required": True,
    }
    episode = _episode(
        manifest_id=manifest_id,
        suite="system_integration_qualification_v1",
        profile="default",
        family="single_object_pick_place",
        split="development",
        seed=1012,
        scenario="basic_pick_place",
        configuration={
            "scenario": "basic_pick_place",
            "seed": 1012,
            "resource_profile": "cpu_only",
            "eval_mode": False,
            "eval_mode_for_independent_evaluation": False,
            "independent_evaluation_mode": "public_scene_graph_fresh_observation",
            "planner_model": "qwen2.5:1.5b-instruct",
            "full_system_bringup": "embodied_bringup/system.launch.py",
            "instruction_cli": "scripts/instruction_cli.py",
        },
        instruction=str(template["instructions"][0]),
        target_specification={
            "instruction_family": "single_object_pick_place",
            "expected_objects": "red cube and blue container observed from live perception",
        },
        evaluation_criteria=criteria,
        deadline_s=1500.0,
        retry_policy=QUALIFICATION_RETRY_POLICY,
        case_kind="qualification",
        episode_id="qualification__basic_pick_place__seed_1012",
        extra_conditions={
            "evaluation_only": True,
            "qualification_bounded": True,
        },
    )
    return _base_manifest(
        manifest_id=manifest_id,
        manifest_version=1,
        suite="system_integration_qualification_v1",
        profile="default",
        title="Bounded unified bringup and instruction CLI integration qualification",
        description=(
            "Single bounded development-seed qualification case exercising the unified system "
            "launch and instruction CLI with eval_mode=false, real local models, perception, "
            "planning, behavior-tree execution, skills and independent evaluation from a fresh "
            "post-instruction public scene-graph observation (no privileged interfaces or "
            "ground truth on the autonomous path). Not a benchmark profile."
        ),
        families=[
            {
                "family": "single_object_pick_place",
                "minimum_episodes": 1,
                "description": "Bounded unified stack pick-and-place qualification",
            }
        ],
        episodes=[episode],
        bindings=bindings,
        retry_policy_default=QUALIFICATION_RETRY_POLICY,
        extra={
            "status": "PREPARED",
            "qualification_scope": "bounded integration only; not smoke/standard/extended",
        },
    )


def build_all_manifests(repo_root: Path = ROOT) -> dict[str, dict[str, Any]]:
    bindings = hash_bindings(repo_root)
    manifests = {
        "physical_manipulation_consolidated_v2.json": build_physical_manipulation_manifest(
            bindings
        ),
        "full_system_instruction_smoke_v2.json": build_full_system_manifest("smoke", bindings),
        "full_system_instruction_standard_v1.json": build_full_system_manifest(
            "standard", bindings
        ),
        "full_system_instruction_extended_v1.json": build_full_system_manifest(
            "extended", bindings
        ),
        "deferred_nominal_population_v1.json": build_deferred_nominal_manifest(bindings),
        "deferred_fault_population_v1.json": build_deferred_fault_manifest(bindings),
        "ablations_v1.json": build_ablation_manifest(bindings),
        "system_integration_qualification_v1.json": build_qualification_manifest(bindings),
    }
    for filename, manifest in manifests.items():
        try:
            validate_manifest(manifest, execution_mode=None)
        except ManifestError as exc:
            raise RuntimeError(f"generated manifest {filename} failed validation: {exc}") from exc
    from benchmark_protocol_validation import validate_manifest_protocol

    smoke_report = validate_manifest_protocol(
        manifests["full_system_instruction_smoke_v2.json"], repo_root=repo_root
    )
    if not smoke_report["ok"]:
        details = "; ".join(
            f"{item.get('episode_id')}:{item.get('code')}" for item in smoke_report["errors"][:12]
        )
        raise RuntimeError(
            f"generated corrected smoke manifest failed protocol validation: {details}"
        )
    return manifests


def write_manifest(
    manifest: dict[str, Any],
    path: Path,
    *,
    replace: bool = False,
) -> dict[str, Any]:
    validate_manifest(manifest, execution_mode=None)
    if (
        str(manifest.get("suite")) == "full_system_instruction"
        and str(manifest.get("profile")) == "smoke"
    ):
        from benchmark_protocol_validation import assert_manifest_protocol

        assert_manifest_protocol(manifest, repo_root=ROOT)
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
        archive = path.parent / "archive" / f"{manifest['manifest_id']}_{previous_hash}.json"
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
                        "manifest_id": manifest["manifest_id"],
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


def verify_manifests(manifest_dir: Path, *, verify_live: bool = True) -> dict[str, Any]:
    manifest_dir = Path(manifest_dir)
    results: dict[str, Any] = {}
    loaded: dict[str, dict[str, Any]] = {}
    ok = True
    from benchmark_protocol_validation import (
        validate_manifest_protocol,
        validate_manifest_set_overlaps,
    )

    for path in sorted(manifest_dir.glob("*.json")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            summary = validate_manifest(manifest, execution_mode=None)
            live = verify_live_hashes(manifest, ROOT) if verify_live else {"ok": True}
            compatible = bool(live["ok"])
            protocol_report: dict[str, Any] | None = None
            if (
                str(manifest.get("suite")) == "full_system_instruction"
                and str(manifest.get("profile")) == "smoke"
            ):
                protocol_report = validate_manifest_protocol(manifest, repo_root=ROOT)
                if not protocol_report["ok"]:
                    compatible = False
            if not compatible:
                ok = False
            loaded[path.name] = manifest
            entry: dict[str, Any] = {
                "ok": compatible,
                "manifest_hash": summary["manifest_hash"],
                "suite": summary["suite"],
                "profile": summary["profile"],
                "episode_count": summary["episode_count"],
                "family_counts": summary["family_counts"],
                "live_hashes": live,
            }
            if protocol_report is not None:
                entry["protocol_validation"] = protocol_report
            results[path.name] = entry
        except Exception as exc:  # noqa: BLE001
            ok = False
            results[path.name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    overlap_audit = validate_manifest_set_overlaps(loaded)
    if not overlap_audit["ok"]:
        ok = False
    return {
        "ok": ok,
        "manifest_dir": str(manifest_dir),
        "manifests": results,
        "profile_overlap_audit": overlap_audit,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    write = sub.add_parser("write")
    write.add_argument("--out-dir", default=str(DEFAULT_MANIFEST_DIR))
    write.add_argument("--replace", action="store_true")
    verify = sub.add_parser("verify")
    verify.add_argument("--manifest-dir", default=str(DEFAULT_MANIFEST_DIR))
    verify.add_argument("--no-live-hashes", action="store_true")
    sub.add_parser("summary")
    args = parser.parse_args(argv)
    if args.command == "build":
        manifests = build_all_manifests()
        print(
            json.dumps(
                {
                    filename: {
                        "manifest_id": manifest["manifest_id"],
                        "manifest_hash": manifest["manifest_hash"],
                        "episode_count": manifest["episode_count"],
                        "suite": manifest["suite"],
                        "profile": manifest["profile"],
                    }
                    for filename, manifest in manifests.items()
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "write":
        out_dir = Path(args.out_dir)
        manifests = build_all_manifests()
        reports = {}
        for filename, manifest in manifests.items():
            reports[filename] = write_manifest(
                manifest, out_dir / filename, replace=bool(args.replace)
            )
        print(json.dumps(reports, indent=2, sort_keys=True))
        return 0
    if args.command == "verify":
        report = verify_manifests(
            Path(args.manifest_dir), verify_live=not bool(args.no_live_hashes)
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ok"] else 1
    if args.command == "summary":
        report = verify_manifests(DEFAULT_MANIFEST_DIR, verify_live=False)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ok"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
