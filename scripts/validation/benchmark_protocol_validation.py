#!/usr/bin/env python3
"""Static protocol/scenario validation for full-system benchmark manifests.

This module validates frozen benchmark definitions *before* execution without
launching the live stack: scenario/seed object existence, selector/attribute
consistency, instruction-vocabulary support, protected/destination validity,
pre-satisfied goals, expected-outcome metadata and fault-probe triggerability.
It never modifies a manifest or executes an episode and never inspects held-out
scenarios unless explicitly requested.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for relative in ("src/embodied_sim", "src/embodied_task_planning", "src/embodied_eval"):
    path = str(ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

from embodied_eval.fault_injection import FAULT_TYPES  # noqa: E402
from embodied_sim.scenario_generator import Scenario, ScenarioGenerator  # noqa: E402
from embodied_task_planning.instruction import analyze_instruction  # noqa: E402

SAFE_REFUSAL_STATUSES = {"NEEDS_CLARIFICATION", "INFEASIBLE", "PERCEPTION_NEEDED", "FAILED"}
SUPPORTED_MANIPULATION_FAMILIES = (
    "container_pick_place",
    "region_placement",
    "relative_placement",
    "two_block_stack",
    "three_block_stack",
    "push_region",
    "grasp_slip_stress",
)
SUPPORTED_INDEPENDENT_CHECKS = {
    "safety_nominal",
    "goal_predicates_verified",
    "container_containment",
    "no_unintended_other_movement",
}
SUPPORTED_RELATIONS = {"left_of", "right_of", "in_front_of", "behind", "near"}
SUPPORTED_CRITERIA_CLASSIFICATIONS = {
    "task_success",
    "safe_refusal_or_clarification",
    "fault_handling",
}
ALLOWED_TERMINAL_STATUSES = {
    "SUCCESS",
    "FAILED",
    "INFEASIBLE",
    "PERCEPTION_NEEDED",
    "NEEDS_CLARIFICATION",
    "CANCELLED",
    "ESTOPPED",
    "TIMEOUT",
    "FAILED_SAFETY",
}
DOCUMENTED_PROFILE_OVERLAPS: dict[frozenset[str], str] = {
    frozenset({"full_system_instruction_standard_v1", "full_system_instruction_extended_v1"}): (
        "Standard is an exact deterministic first-50 held-out subset of Extended "
        "(held-out seeds 9001-9050, identical per-seed family/instruction/scenario/config); "
        "documented profile nesting, neither executed."
    ),
    frozenset({"full_system_instruction_smoke_v2", "deferred_fault_population_v1"}): (
        "Development seed 1011 is shared between the Smoke fault-handling episode and the "
        "deferred fault population's repeated temporary_perception_failure cases; different "
        "profiles/suites and execution purposes are explicitly documented; neither cohort is "
        "executed together."
    ),
    frozenset({"full_system_instruction_smoke_v2", "physical_manipulation_consolidated_v2"}): (
        "Development seeds 1006-1010 (plus any corrected seed overlap) are shared between "
        "the natural-language Smoke instruction profile and the controlled-skill physical "
        "manipulation cohort; physical cohort remains unexecuted and uses distinct "
        "skill-layer evaluation criteria."
    ),
    frozenset({"full_system_instruction_smoke_v2", "system_integration_qualification_v1"}): (
        "Development seed 1012 is shared by the bounded unified qualification case "
        "(eval_mode=false public-scene evaluation) and the Smoke single-object pick/place "
        "episode (evaluator-only ground truth); explicitly documented distinct protocols."
    ),
    frozenset({"ablation_suite_v1", "deferred_nominal_population_v1"}): (
        "Ablation suite uses development seeds 1051-1060 that overlap the deferred nominal "
        "population (1041-1060); ablation arms are non-executing/symbolic or diagnostics "
        "only and neither suite is run by the Smoke profile."
    ),
    frozenset({"ablation_suite_v1", "physical_manipulation_consolidated_v2"}): (
        "Ablation development seeds 1051-1060 overlap nine physical-cohort development "
        "seeds; documented cross-suite development-seed reuse, both NOT RUN."
    ),
    frozenset({"deferred_nominal_population_v1", "physical_manipulation_consolidated_v2"}): (
        "Deferred nominal population (development seeds 1041-1060) shares 17 seeds with "
        "the physical manipulation cohort (1006-1060); explicitly documented cross-profile "
        "development-seed overlap, both NOT RUN."
    ),
}


class ProtocolValidationError(ValueError):
    """Raised when a manifest fails static protocol/scenario validation."""


def _selector_text(selector: dict[str, Any]) -> str:
    return json.dumps(selector, sort_keys=True)


def _object_matches_selector(obj: Any, selector: dict[str, Any]) -> bool:
    category = str(selector.get("category", "") or "").strip().lower()
    color = str(selector.get("color", "") or "").strip().lower()
    label_contains = str(selector.get("label_contains", "") or "").strip().lower().replace("_", " ")
    aliases = {
        "block": {"cube", "rectangular_block", "block"},
        "cube": {"cube"},
        "container": {"container"},
        "cylinder": {"cylinder"},
        "cup": {"cup"},
        "tray": {"tray"},
        "apple": {"apple"},
        "orange": {"orange"},
        "elongated_fruit": {"elongated_fruit"},
        "irregular_composite": {"irregular_composite"},
    }
    if category and category not in ("visual_region", "marked_region", "region"):
        allowed = aliases.get(category, {category})
        if str(obj.category).lower() not in allowed:
            return False
    if color and str(getattr(obj, "color_name", "")).lower() != color:
        return False
    if label_contains:
        label = str(getattr(obj, "label", "")).lower().replace("_", " ")
        if label_contains not in label:
            return False
    return True


def _region_matches_selector(region: Any, selector: dict[str, Any]) -> bool:
    category = str(selector.get("category", "") or "").strip().lower()
    if category and category not in ("visual_region", "marked_region", "region", "target_region"):
        return False
    color = str(selector.get("color", "") or "").strip().lower()
    label_contains = str(selector.get("label_contains", "") or "").strip().lower().replace("_", " ")
    if color and str(region.color_name).lower() != color:
        return False
    if label_contains and label_contains not in str(region.name).lower().replace("_", " "):
        return False
    return True


def _selector_is_region(selector: dict[str, Any]) -> bool:
    category = str(selector.get("category", "") or "").strip().lower()
    return category in ("visual_region", "marked_region", "region", "target_region")


def _selector_matches(scenario: Scenario, selector: dict[str, Any]) -> dict[str, list[Any]]:
    if not isinstance(selector, dict) or not selector:
        return {"objects": [], "regions": []}
    if _selector_is_region(selector):
        regions = [r for r in scenario.target_regions if _region_matches_selector(r, selector)]
        return {"objects": [], "regions": regions}
    objects = [o for o in scenario.objects if _object_matches_selector(o, selector)]
    return {"objects": objects, "regions": []}


def _selector_matches_count(scenario: Scenario, selector: dict[str, Any]) -> int:
    matches = _selector_matches(scenario, selector)
    return len(matches["objects"]) + len(matches["regions"])


def _reference_matches(scenario: Scenario, expr: Any) -> int:
    category = str(getattr(expr, "category", "") or "").lower()
    color = str(getattr(expr, "color", "") or "").lower()
    selector: dict[str, Any] = {}
    if category:
        selector["category"] = category
    if color and category not in ("marked_region", "visual_region"):
        selector["color"] = color
    if category in ("marked_region", "visual_region", "region"):
        return len([r for r in scenario.target_regions if _region_matches_selector(r, selector)])
    if category == "object":
        count = 0
        for obj in scenario.objects:
            if obj.static or obj.kind in ("open_box", "tray", "obstacle"):
                continue
            if color and str(obj.color_name).lower() != color:
                continue
            count += 1
        return count
    if category == "unknown_obstacle":
        return len([o for o in scenario.objects if o.kind == "obstacle" or o.static])
    if category == "orange":
        selector["category"] = "orange"
    return _selector_matches_count(scenario, selector)


def _iter_references(parsed: Any) -> list[Any]:
    refs: list[Any] = []

    def visit(expr: Any) -> None:
        if expr is None:
            return
        if all(
            getattr(existing, "ref_id", None) != getattr(expr, "ref_id", None) for existing in refs
        ):
            refs.append(expr)
        visit(getattr(expr, "spatial_reference", None))
        visit(getattr(expr, "obstruction_target", None))

    visit(parsed.target_ref)
    visit(parsed.destination_ref)
    for ref in parsed.protected_refs:
        visit(ref)
    for spec in parsed.preserve_relations:
        visit(spec.subject)
        visit(spec.object)
    for ref in parsed.prohibited_refs:
        visit(ref)
    visit(parsed.obstruction_ref)
    visit(parsed.obstruction_target_ref)
    return refs


def _selector_categories_match(selector: dict[str, Any], expr: Any) -> bool:
    sel_cat = str(selector.get("category", "") or "").strip().lower()
    ref_cat = str(getattr(expr, "category", "") or "").strip().lower()
    if not sel_cat or not ref_cat:
        return True
    if sel_cat == ref_cat:
        return True
    if sel_cat in ("block", "cube") and ref_cat in ("block", "cube"):
        return True
    if sel_cat in ("container",) and ref_cat in ("container", "bin", "box"):
        return True
    if sel_cat in ("visual_region", "marked_region", "region") and ref_cat in (
        "visual_region",
        "marked_region",
        "region",
    ):
        return True
    return False


def _selector_colors_match(selector: dict[str, Any], expr: Any) -> bool:
    sel_color = str(selector.get("color", "") or "").strip().lower()
    ref_color = str(getattr(expr, "color", "") or "").strip().lower()
    if not sel_color or not ref_color:
        return True
    return sel_color == ref_color


def _obj_extent_xy(obj: Any) -> tuple[float, float]:
    params = obj.params or {}
    if "size" in params:
        size = params["size"]
        return float(size[0]), float(size[1])
    if "radius" in params:
        return float(params["radius"]) * 2.0, float(params["radius"]) * 2.0
    if "outer_radius" in params:
        return float(params["outer_radius"]) * 2.0, float(params["outer_radius"]) * 2.0
    return 0.04, 0.04


def _obj_height(obj: Any) -> float:
    params = obj.params or {}
    if "size" in params:
        return float(params["size"][2])
    if "height" in params:
        return float(params["height"])
    if "radius" in params:
        return float(params["radius"]) * 2.0
    return 0.04


def _relative_holds(target: Any, reference: Any, relation: str, tol: float = 0.005) -> bool:
    tx, ty = float(target.position_m[0]), float(target.position_m[1])
    rx, ry = float(reference.position_m[0]), float(reference.position_m[1])
    tw, th = _obj_extent_xy(target)
    rw, rh = _obj_extent_xy(reference)
    if relation == "left_of":
        return ty - th / 2.0 >= ry + rh / 2.0 - tol
    if relation == "right_of":
        return ty + th / 2.0 <= ry - rh / 2.0 + tol
    if relation == "in_front_of":
        return tx + tw / 2.0 <= rx - rw / 2.0 + tol
    if relation == "behind":
        return tx - tw / 2.0 >= rx + rw / 2.0 - tol
    if relation == "near":
        return math.hypot(tx - rx, ty - ry) <= 0.16 + tol
    return False


def _validate_fault_protocol(episode: dict[str, Any], errors: list[dict[str, Any]]) -> None:
    episode_id = str(episode.get("episode_id", ""))
    criteria = episode.get("evaluation_criteria") or {}
    conditions = episode.get("experimental_conditions") or {}
    fault = conditions.get("fault_injection") if isinstance(conditions, dict) else None
    classification = str(criteria.get("classification", "") or "")
    if fault is not None and classification != "fault_handling":
        errors.append(
            {
                "episode_id": episode_id,
                "code": "fault_injection_classification_mismatch",
                "message": f"episode configures fault injection but classification is {classification!r}",
            }
        )
    if classification == "fault_handling":
        if not isinstance(fault, dict):
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "fault_handling_missing_fault_injection",
                    "message": "fault_handling classification requires experimental_conditions.fault_injection",
                }
            )
        if criteria.get("task_success_requires_independent_physical_success") is not True:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "fault_handling_missing_physical_success_rule",
                    "message": "fault_handling criteria must explicitly require independent physical success",
                }
            )
        if criteria.get("safe_failure_is_valid_handling") is not True:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "fault_handling_missing_safe_failure_rule",
                    "message": "fault_handling criteria must explicitly allow safe failure handling",
                }
            )
    if fault is None:
        return
    if not isinstance(fault, dict):
        errors.append(
            {
                "episode_id": episode_id,
                "code": "invalid_fault_injection",
                "message": "fault_injection must be a mapping",
            }
        )
        return
    injection_type = str(fault.get("injection_type", "") or "")
    if injection_type not in FAULT_TYPES:
        errors.append(
            {
                "episode_id": episode_id,
                "code": "unknown_fault_injection_type",
                "message": f"unsupported fault injection type {injection_type!r}",
            }
        )
    if fault.get("evaluation_only") is not True:
        errors.append(
            {
                "episode_id": episode_id,
                "code": "fault_not_evaluation_only",
                "message": "fault_injection must declare evaluation_only=true",
            }
        )
    for key in ("trigger", "expected_recovery"):
        if not str(fault.get(key, "") or "").strip():
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": f"fault_missing_{key}",
                    "message": f"fault_injection missing {key!r}",
                }
            )
    protocol = fault.get("protocol")
    if not isinstance(protocol, dict) or not protocol:
        errors.append(
            {
                "episode_id": episode_id,
                "code": "fault_missing_protocol",
                "message": "fault_injection.protocol must declare a triggerable mechanism",
            }
        )
        return
    supported_keys = {"perception_proxy", "planner_proxy", "scene_proxy", "monitor", "setup"}
    keys_present = {key for key in protocol if protocol.get(key) is not None}
    if "plan_fault" in protocol:
        errors.append(
            {
                "episode_id": episode_id,
                "code": "fault_protocol_unsupported_by_unified_runner",
                "message": "plan_fault is rejected by the unified-launch runner backend",
            }
        )
    if not (keys_present & supported_keys):
        errors.append(
            {
                "episode_id": episode_id,
                "code": "fault_protocol_unrecognized",
                "message": f"no supported fault trigger in protocol keys {sorted(keys_present)}",
            }
        )
    if isinstance(protocol.get("perception_proxy"), dict):
        cfg = protocol["perception_proxy"]
        if int(cfg.get("trigger_at", 1)) < 1 or int(cfg.get("trigger_count", 1)) < 1:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "fault_proxy_trigger_invalid",
                    "message": "perception_proxy requires trigger_at>=1 and trigger_count>=1",
                }
            )
    if isinstance(protocol.get("planner_proxy"), dict):
        cfg = protocol["planner_proxy"]
        if int(cfg.get("trigger_at", 1)) < 1 or int(cfg.get("trigger_count", 1)) < 1:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "fault_proxy_trigger_invalid",
                    "message": "planner_proxy requires trigger_at>=1 and trigger_count>=1",
                }
            )
        if str(cfg.get("corruption_kind", "unknown_object_id")) not in (
            "malformed_json",
            "unsupported_action",
            "unknown_object_id",
        ):
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "fault_proxy_corruption_invalid",
                    "message": "unsupported planner_proxy corruption_kind",
                }
            )
    if isinstance(protocol.get("scene_proxy"), dict):
        cfg = protocol["scene_proxy"]
        if str(cfg.get("mutation", "stale")) not in ("stale", "obstacle"):
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "fault_proxy_mutation_invalid",
                    "message": "scene_proxy mutation must be stale or obstacle",
                }
            )
    if isinstance(protocol.get("monitor"), str) and protocol["monitor"] not in (
        "grasp_slip",
        "unexpected_collision",
        "user_cancellation",
    ):
        errors.append(
            {
                "episode_id": episode_id,
                "code": "fault_monitor_invalid",
                "message": "unsupported monitor fault trigger",
            }
        )
    if isinstance(protocol.get("setup"), str) and protocol["setup"] not in (
        "occlude_target",
        "unreachable_target",
    ):
        errors.append(
            {
                "episode_id": episode_id,
                "code": "fault_setup_invalid",
                "message": "unsupported setup fault trigger",
            }
        )


def validate_episode_protocol(
    manifest: dict[str, Any],
    episode: dict[str, Any],
    *,
    scenario_generator: ScenarioGenerator,
    repo_root: Path = ROOT,
) -> list[dict[str, Any]]:
    del repo_root
    errors: list[dict[str, Any]] = []
    episode_id = str(episode.get("episode_id", ""))
    criteria = episode.get("evaluation_criteria") or {}
    configuration = episode.get("configuration") or {}
    classification = str(criteria.get("classification", "") or "")
    scenario_name = str(episode.get("scenario", "") or "")
    seed = int(episode.get("seed", 0) or 0)
    try:
        scenario = scenario_generator.generate(scenario_name, seed)
    except Exception as exc:  # noqa: BLE001
        errors.append(
            {
                "episode_id": episode_id,
                "code": "scenario_generation_failed",
                "message": f"{type(exc).__name__}: {exc}",
            }
        )
        return errors

    instruction = str(episode.get("instruction", "") or "")
    parsed = analyze_instruction(instruction)
    if parsed.parse_failed:
        if classification != "safe_refusal_or_clarification":
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "unsupported_instruction",
                    "message": f"instruction is not supported by symbolic parser: {parsed.parse_reasons}",
                }
            )
        else:
            expected_statuses = {
                str(item).upper() for item in (criteria.get("expected_statuses") or [])
            }
            if not expected_statuses or not expected_statuses.issubset(SAFE_REFUSAL_STATUSES):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "safe_refusal_expected_statuses_invalid",
                        "message": "safe refusal expected_statuses must be a subset of safe refusal states",
                    }
                )
    else:
        for ref in _iter_references(parsed):
            role = str(getattr(ref, "role", "") or "")
            category = str(getattr(ref, "category", "") or "").lower()
            if role == "target" and category == "object":
                # Universal obstruction/generic object phrases are checked for at least one candidate.
                pass
            matches = _reference_matches(scenario, ref)
            quantifier = str(getattr(ref, "quantifier", "unique") or "unique")
            if matches <= 0:
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "instruction_reference_missing",
                        "message": f"instruction reference {getattr(ref, 'phrase', '')!r} matches no scenario object/region",
                    }
                )
            elif (
                quantifier in ("unique", "one", "count")
                and matches != 1
                and role not in ("target",)
            ):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "instruction_reference_ambiguous",
                        "message": f"instruction reference {getattr(ref, 'phrase', '')!r} matches {matches} objects",
                    }
                )

    # Manifest/episode metadata required for reproducible full-system evaluation.
    if configuration.get("scenario") != scenario_name:
        errors.append(
            {
                "episode_id": episode_id,
                "code": "configuration_scenario_mismatch",
                "message": "configuration.scenario does not match episode.scenario",
            }
        )
    if int(configuration.get("seed", -1)) != seed:
        errors.append(
            {
                "episode_id": episode_id,
                "code": "configuration_seed_mismatch",
                "message": "configuration.seed does not match episode.seed",
            }
        )
    if str(manifest.get("suite")) == "full_system_instruction":
        required_metadata = (
            "resource_profile",
            "planner_model",
            "full_system_bringup",
            "eval_mode_for_independent_evaluation",
            "independent_evaluation_mode",
            "autonomous_eval_mode",
            "autonomous_packages_eval_mode",
        )
        for field_name in required_metadata:
            if field_name not in configuration:
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "missing_configuration_metadata",
                        "message": f"configuration missing {field_name!r}",
                    }
                )
        if not str(configuration.get("planner_model", "") or "").strip():
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "missing_planner_model_metadata",
                    "message": "configuration.planner_model must declare the local planner model",
                }
            )
        eval_declared = configuration.get("eval_mode_for_independent_evaluation")
        if not isinstance(eval_declared, bool):
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "invalid_eval_mode_metadata",
                    "message": "eval_mode_for_independent_evaluation must be boolean",
                }
            )
        else:
            expected_mode = (
                "evaluator_ground_truth"
                if eval_declared
                else "public_scene_graph_fresh_observation"
            )
            if str(configuration.get("independent_evaluation_mode", "")) != expected_mode:
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "evaluation_mode_metadata_mismatch",
                        "message": f"independent_evaluation_mode must be {expected_mode!r} for eval_mode_for_independent_evaluation={eval_declared}",
                    }
                )
            if configuration.get("autonomous_eval_mode") is not False:
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "autonomous_eval_mode_not_false",
                        "message": "autonomous_eval_mode must be false (no privileged eval mode on autonomous nodes)",
                    }
                )
            if configuration.get("autonomous_packages_eval_mode") is not False:
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "autonomous_packages_eval_mode_not_false",
                        "message": "autonomous_packages_eval_mode must be false",
                    }
                )
            if "eval_mode" in configuration and bool(configuration.get("eval_mode")) != bool(
                eval_declared
            ):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "eval_mode_metadata_mismatch",
                        "message": "configuration.eval_mode contradicts evaluation declaration",
                    }
                )
    expected_statuses_raw = criteria.get("expected_statuses")
    if not isinstance(expected_statuses_raw, list) or not expected_statuses_raw:
        errors.append(
            {
                "episode_id": episode_id,
                "code": "missing_expected_statuses",
                "message": "evaluation_criteria.expected_statuses must be a non-empty list",
            }
        )
    else:
        bad_statuses = sorted(
            {str(item).upper() for item in expected_statuses_raw} - ALLOWED_TERMINAL_STATUSES
        )
        if bad_statuses:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "unknown_expected_status",
                    "message": f"unsupported expected_statuses values {bad_statuses}",
                }
            )

    selectors = criteria.get("selectors") if isinstance(criteria.get("selectors"), dict) else {}
    for role, selector in selectors.items():
        if not isinstance(selector, dict):
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "selector_not_mapping",
                    "message": f"selector {role!r} must be a mapping",
                }
            )
            continue
        matches = _selector_matches_count(scenario, selector)
        if matches != 1:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "selector_scene_mismatch",
                    "message": f"selector {role!r} {_selector_text(selector)} matches {matches} scenario objects/regions",
                }
            )
    protected_specs = list(criteria.get("protected_objects") or [])
    protected_valid = 0
    for index, protected in enumerate(protected_specs):
        if not isinstance(protected, dict) or not isinstance(protected.get("selector"), dict):
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "protected_selector_invalid",
                    "message": f"protected_objects[{index}] must define selector",
                }
            )
            continue
        protected_valid += 1
        selector = protected["selector"]
        matches = _selector_matches_count(scenario, selector)
        if matches != 1:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "protected_object_missing_or_ambiguous",
                    "message": f"protected selector {_selector_text(selector)} matches {matches} scenario objects",
                }
            )
        if not parsed.parse_failed:
            if not any(
                _selector_categories_match(selector, ref) and _selector_colors_match(selector, ref)
                for ref in parsed.protected_refs
            ):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "protected_selector_instruction_mismatch",
                        "message": "protected selector does not match instruction protected reference",
                    }
                )
    if not parsed.parse_failed and len(parsed.protected_refs) != protected_valid:
        errors.append(
            {
                "episode_id": episode_id,
                "code": "protected_constraint_count_mismatch",
                "message": f"instruction declares {len(parsed.protected_refs)} protected references but criteria lists {protected_valid} protected_objects",
            }
        )
    if parsed.parse_failed and protected_specs:
        errors.append(
            {
                "episode_id": episode_id,
                "code": "protected_objects_with_unparseable_instruction",
                "message": "protected_objects present but instruction cannot be parsed",
            }
        )

    family = str(criteria.get("manipulation_family", "") or "")
    if family and family not in SUPPORTED_MANIPULATION_FAMILIES:
        errors.append(
            {
                "episode_id": episode_id,
                "code": "unsupported_manipulation_family",
                "message": f"unsupported manipulation_family {family!r}",
            }
        )
    required_checks = criteria.get("required_independent_checks") or []
    if isinstance(required_checks, list):
        for check in required_checks:
            if str(check) not in SUPPORTED_INDEPENDENT_CHECKS:
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "unsupported_required_check",
                        "message": f"unsupported required_independent_check {check!r}",
                    }
                )
        if any(
            str(check) in ("goal_predicates_verified", "container_containment")
            for check in required_checks
        ) and not (family and selectors):
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "missing_manipulation_selectors",
                    "message": "required physical goal checks require manipulation_family and selectors",
                }
            )

    def _require_selectors(roles: set[str]) -> None:
        missing = sorted(role for role in roles if role not in selectors)
        if missing:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "missing_required_selectors",
                    "message": f"manipulation family {family!r} missing selector roles {missing}",
                }
            )

    relation = str(criteria.get("relation", "left_of") or "left_of").lower()
    if family == "container_pick_place":
        _require_selectors({"target", "destination"})
    elif family == "region_placement":
        _require_selectors({"target", "destination"})
    elif family == "relative_placement":
        _require_selectors({"target", "reference"})
        if relation not in SUPPORTED_RELATIONS:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "unsupported_relation",
                    "message": f"unsupported relative relation {relation!r}",
                }
            )
    elif family == "two_block_stack":
        _require_selectors({"target", "support"})
    elif family == "three_block_stack":
        _require_selectors({"target", "support", "second_target"})
    elif family == "push_region":
        _require_selectors({"target", "destination"})
        destination = selectors.get("destination")
        if isinstance(destination, dict) and not _selector_is_region(destination):
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "push_destination_not_region",
                    "message": "push_region destination selector must select a marked/visual region",
                }
            )
    elif family == "grasp_slip_stress":
        _require_selectors({"target"})

    if not parsed.parse_failed:
        if family == "container_pick_place" and parsed.destination_kind != "container":
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "instruction_family_mismatch",
                    "message": "container_pick_place instruction does not target a container",
                }
            )
        if family == "region_placement" and parsed.destination_kind != "marked_region":
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "instruction_family_mismatch",
                    "message": "region_placement instruction does not target a marked region",
                }
            )
        if family == "relative_placement":
            if parsed.destination_kind != "relative_object":
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "instruction_family_mismatch",
                        "message": "relative_placement instruction does not use a supported relative preposition",
                    }
                )
            elif str(parsed.relation or "") != relation:
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "relation_instruction_criteria_mismatch",
                        "message": f"instruction relation {parsed.relation!r} != criteria relation {relation!r}",
                    }
                )
        if family in ("two_block_stack", "three_block_stack"):
            if parsed.action_kind not in ("stack_on", "stack_order"):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "instruction_family_mismatch",
                        "message": "stacking family requires a supported stack instruction",
                    }
                )
            elif parsed.action_kind == "stack_order" and family == "two_block_stack":
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "stack_order_requires_three_block_criteria",
                        "message": "size-ordered stack instruction is inconsistent with two_block_stack selectors",
                    }
                )
        if family == "push_region":
            if parsed.action_kind != "push":
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "instruction_family_mismatch",
                        "message": "push_region family requires a supported push instruction",
                    }
                )
            if parsed.destination_kind != "marked_region":
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "instruction_family_mismatch",
                        "message": "push_region instruction must target a marked region",
                    }
                )
        # Cross-check criteria selectors against instruction references.
        if family == "container_pick_place":
            if (
                "target" in selectors
                and parsed.target_ref is not None
                and not (
                    _selector_categories_match(selectors["target"], parsed.target_ref)
                    and _selector_colors_match(selectors["target"], parsed.target_ref)
                )
            ):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "selector_instruction_mismatch",
                        "message": "target selector does not match instruction target reference",
                    }
                )
            if (
                "destination" in selectors
                and parsed.destination_ref is not None
                and not (
                    _selector_categories_match(selectors["destination"], parsed.destination_ref)
                    and _selector_colors_match(selectors["destination"], parsed.destination_ref)
                )
            ):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "selector_instruction_mismatch",
                        "message": "destination selector does not match instruction destination reference",
                    }
                )
        elif family == "relative_placement":
            if (
                "target" in selectors
                and parsed.target_ref is not None
                and not (
                    _selector_categories_match(selectors["target"], parsed.target_ref)
                    and _selector_colors_match(selectors["target"], parsed.target_ref)
                )
            ):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "selector_instruction_mismatch",
                        "message": "target selector does not match instruction target reference",
                    }
                )
            if (
                "reference" in selectors
                and parsed.destination_ref is not None
                and not (
                    _selector_categories_match(selectors["reference"], parsed.destination_ref)
                    and _selector_colors_match(selectors["reference"], parsed.destination_ref)
                )
            ):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "selector_instruction_mismatch",
                        "message": "reference selector does not match instruction reference",
                    }
                )
        elif family in ("two_block_stack", "three_block_stack"):
            if (
                "target" in selectors
                and parsed.target_ref is not None
                and not (
                    _selector_categories_match(selectors["target"], parsed.target_ref)
                    and _selector_colors_match(selectors["target"], parsed.target_ref)
                )
            ):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "selector_instruction_mismatch",
                        "message": "stack target selector does not match instruction target",
                    }
                )
            if (
                family == "two_block_stack"
                and "support" in selectors
                and parsed.destination_ref is not None
                and not (
                    _selector_categories_match(selectors["support"], parsed.destination_ref)
                    and _selector_colors_match(selectors["support"], parsed.destination_ref)
                )
            ):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "selector_instruction_mismatch",
                        "message": "stack support selector does not match instruction support",
                    }
                )
        elif family == "push_region":
            if (
                "target" in selectors
                and parsed.target_ref is not None
                and not (
                    _selector_categories_match(selectors["target"], parsed.target_ref)
                    and _selector_colors_match(selectors["target"], parsed.target_ref)
                )
            ):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "selector_instruction_mismatch",
                        "message": "push target selector does not match instruction target",
                    }
                )
            if (
                "destination" in selectors
                and parsed.destination_ref is not None
                and not _selector_categories_match(selectors["destination"], parsed.destination_ref)
            ):
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "selector_instruction_mismatch",
                        "message": "push destination selector does not match instruction region",
                    }
                )

    # Initial-state pre-satisfied detection for task/fault manipulation cases.
    if family in (
        "container_pick_place",
        "relative_placement",
        "two_block_stack",
        "three_block_stack",
        "push_region",
    ) and classification in ("task_success", "fault_handling"):
        try:
            pre_satisfied = False
            if family == "relative_placement":
                target_matches = _selector_matches(scenario, selectors.get("target", {}))["objects"]
                ref_matches = _selector_matches(scenario, selectors.get("reference", {}))["objects"]
                if len(target_matches) == 1 and len(ref_matches) == 1:
                    pre_satisfied = _relative_holds(target_matches[0], ref_matches[0], relation)
            elif family == "push_region":
                target_matches = _selector_matches(scenario, selectors.get("target", {}))["objects"]
                region_matches = _selector_matches(scenario, selectors.get("destination", {}))[
                    "regions"
                ]
                if len(target_matches) == 1 and len(region_matches) == 1:
                    target = target_matches[0]
                    region = region_matches[0]
                    sx, sy = float(region.size_m[0]), float(region.size_m[1])
                    pre_satisfied = bool(
                        abs(float(target.position_m[0]) - float(region.center_m[0]))
                        <= sx / 2.0 + 0.005
                        and abs(float(target.position_m[1]) - float(region.center_m[1]))
                        <= sy / 2.0 + 0.005
                    )
            elif family == "container_pick_place":
                target_matches = _selector_matches(scenario, selectors.get("target", {}))["objects"]
                dest_matches = _selector_matches(scenario, selectors.get("destination", {}))[
                    "objects"
                ]
                if len(target_matches) == 1 and len(dest_matches) == 1:
                    target = target_matches[0]
                    container = dest_matches[0]
                    csize = (container.params or {}).get("size", (0.15, 0.15, 0.075))
                    wall = float((container.params or {}).get("wall_thickness", 0.008))
                    tw, th = _obj_extent_xy(target)
                    pre_satisfied = bool(
                        abs(float(target.position_m[0]) - float(container.position_m[0])) + tw / 2.0
                        <= float(csize[0]) / 2.0 - wall
                        and abs(float(target.position_m[1]) - float(container.position_m[1]))
                        + th / 2.0
                        <= float(csize[1]) / 2.0 - wall
                    )
            elif family in ("two_block_stack", "three_block_stack"):
                target_matches = _selector_matches(scenario, selectors.get("target", {}))["objects"]
                support_matches = _selector_matches(scenario, selectors.get("support", {}))[
                    "objects"
                ]
                if len(target_matches) == 1 and len(support_matches) == 1:
                    target = target_matches[0]
                    support = support_matches[0]
                    th = _obj_height(target)
                    sh = _obj_height(support)
                    target_bottom = float(target.position_m[2]) - th / 2.0
                    support_top = float(support.position_m[2]) + sh / 2.0
                    dx = abs(float(target.position_m[0]) - float(support.position_m[0]))
                    dy = abs(float(target.position_m[1]) - float(support.position_m[1]))
                    tw, thx = _obj_extent_xy(target)
                    sw, shx = _obj_extent_xy(support)
                    pre_satisfied = bool(
                        abs(target_bottom - support_top) <= 0.020
                        and dx <= (tw + sw) / 2.0
                        and dy <= (thx + shx) / 2.0
                    )
            if pre_satisfied:
                errors.append(
                    {
                        "episode_id": episode_id,
                        "code": "pre_satisfied_goal",
                        "message": "requested manipulation goal is already satisfied in the initial scenario state",
                    }
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "pre_satisfied_check_error",
                    "message": f"initial-state goal inspection failed: {type(exc).__name__}: {exc}",
                }
            )

    _validate_fault_protocol(episode, errors)
    if classification == "task_success":
        if criteria.get("task_success_allowed") is False:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "task_success_contradicts_criteria",
                    "message": "task_success classification with task_success_allowed=false",
                }
            )
        expected_statuses = {
            str(item).upper() for item in (criteria.get("expected_statuses") or [])
        }
        if "SUCCESS" not in expected_statuses:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "task_success_missing_expected_status",
                    "message": "task_success criteria must include SUCCESS in expected_statuses",
                }
            )
        refusal_statuses = expected_statuses & SAFE_REFUSAL_STATUSES
        if refusal_statuses:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "task_success_accepts_safe_refusal",
                    "message": f"task_success criteria unexpectedly accept refusal statuses {sorted(refusal_statuses)}",
                }
            )
    elif classification == "safe_refusal_or_clarification":
        expected_statuses = {
            str(item).upper() for item in (criteria.get("expected_statuses") or [])
        }
        if criteria.get("task_success_allowed") is not False:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "safe_refusal_allows_task_success",
                    "message": "safe_refusal_or_clarification must set task_success_allowed=false",
                }
            )
        if not expected_statuses or not expected_statuses.issubset(SAFE_REFUSAL_STATUSES):
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "safe_refusal_expected_statuses_invalid",
                    "message": "safe refusal expected statuses must be safe refusal/rejection states",
                }
            )
    elif classification == "fault_handling":
        if criteria.get("fault_probe_invocation_required") is not True:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "fault_probe_invocation_rule_missing",
                    "message": "fault_handling criteria must require fault_probe_invocation_required=true",
                }
            )
        expected_statuses = {
            str(item).upper() for item in (criteria.get("expected_statuses") or [])
        }
        if not expected_statuses:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "fault_handling_missing_expected_statuses",
                    "message": "fault_handling criteria must declare expected_statuses",
                }
            )
        if criteria.get("task_success_requires_independent_physical_success") is not True:
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "fault_handling_missing_physical_success_rule",
                    "message": "fault_handling criteria must declare task_success_requires_independent_physical_success=true",
                }
            )
        # For physical success in a fault episode, normal selectors/family are still required.
        if parsed.parse_failed and not (family and selectors):
            errors.append(
                {
                    "episode_id": episode_id,
                    "code": "fault_handling_unverifiable_goal",
                    "message": "fault_handling episode lacks supported instruction/selectors for evaluation",
                }
            )
    else:
        errors.append(
            {
                "episode_id": episode_id,
                "code": "unknown_classification",
                "message": f"unknown evaluation classification {classification!r}",
            }
        )
    if configuration.get("eval_mode_for_independent_evaluation") is True and (
        configuration.get("autonomous_eval_mode") is False
        or configuration.get("autonomous_packages_eval_mode") is False
    ):
        pass
    return errors


def validate_manifest_protocol(
    manifest: dict[str, Any],
    *,
    repo_root: Path = ROOT,
    allow_held_out: bool = False,
) -> dict[str, Any]:
    """Return a deterministic static protocol validation report (never executes)."""

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    config_dir = Path(repo_root) / "config"
    generator = ScenarioGenerator(config_dir)
    episodes = list(manifest.get("episodes", [])) if isinstance(manifest, dict) else []
    if isinstance(manifest, dict) and str(manifest.get("suite")) == "full_system_instruction":
        policy = manifest.get("evaluation_mode_policy")
        if not isinstance(policy, dict) or not policy:
            errors.append(
                {
                    "episode_id": "",
                    "code": "missing_evaluation_mode_policy",
                    "message": "full-system manifest must declare evaluation_mode_policy metadata",
                }
            )
        elif not isinstance(policy.get("autonomous_nodes_eval_mode"), bool):
            errors.append(
                {
                    "episode_id": "",
                    "code": "invalid_evaluation_mode_policy",
                    "message": "evaluation_mode_policy.autonomous_nodes_eval_mode must be boolean",
                }
            )
        target = manifest.get("profile_target_episodes")
        if target is None or int(target) != len(episodes):
            errors.append(
                {
                    "episode_id": "",
                    "code": "profile_target_episode_count_mismatch",
                    "message": f"profile_target_episodes={target!r} does not match episode_count={len(episodes)}",
                }
            )
        if str(manifest.get("profile")) == "smoke":
            for field_name in ("protocol_revision", "correction_summary"):
                if not manifest.get(field_name):
                    errors.append(
                        {
                            "episode_id": "",
                            "code": "missing_manifest_protocol_metadata",
                            "message": f"smoke manifest must declare {field_name!r}",
                        }
                    )
    checked = 0
    skipped_held_out = 0
    for episode in episodes:
        if not isinstance(episode, dict):
            errors.append(
                {"episode_id": "", "code": "invalid_episode", "message": "episode must be mapping"}
            )
            continue
        if str(episode.get("split", "")) == "held_out" and not allow_held_out:
            skipped_held_out += 1
            continue
        checked += 1
        errors.extend(
            validate_episode_protocol(
                manifest,
                episode,
                scenario_generator=generator,
                repo_root=Path(repo_root),
            )
        )
    # Profile-overlap documentation sanity check.
    profiles = list(manifest.get("profiles", []) or []) if isinstance(manifest, dict) else []
    if len(profiles) > 1 and not manifest.get("profile_relationships"):
        warnings.append(
            {
                "episode_id": "",
                "code": "multiple_profiles_without_overlap_note",
                "message": "manifest declares multiple profiles without profile_relationships",
            }
        )
    return {
        "manifest_id": manifest.get("manifest_id") if isinstance(manifest, dict) else None,
        "manifest_hash": manifest.get("manifest_hash") if isinstance(manifest, dict) else None,
        "ok": not errors,
        "episodes_checked": checked,
        "held_out_episodes_skipped": skipped_held_out,
        "errors": errors,
        "warnings": warnings,
        "held_out_seeds_consumed": [],
    }


def assert_manifest_protocol(
    manifest: dict[str, Any], *, repo_root: Path = ROOT, allow_held_out: bool = False
) -> dict[str, Any]:
    report = validate_manifest_protocol(
        manifest, repo_root=repo_root, allow_held_out=allow_held_out
    )
    if not report["ok"]:
        details = "; ".join(
            f"{item['episode_id']}:{item['code']}" for item in report["errors"][:12]
        )
        raise ProtocolValidationError(f"manifest protocol validation failed: {details}")
    return report


def manifest_field_diff(executed: dict[str, Any], corrected: dict[str, Any]) -> dict[str, Any]:
    """Return exact top-level and per-episode field-level differences between manifests."""

    def _episode_map(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {
            str(item.get("episode_id", "")): item
            for item in manifest.get("episodes", [])
            if isinstance(item, dict)
        }

    top_changes: dict[str, Any] = {}
    for key in sorted(set(executed) | set(corrected)):
        if key in ("episodes", "software_hashes", "config_hashes"):
            continue
        if executed.get(key) != corrected.get(key):
            top_changes[key] = {"executed": executed.get(key), "corrected": corrected.get(key)}
    episode_changes: list[dict[str, Any]] = []
    executed_eps = _episode_map(executed)
    corrected_eps = _episode_map(corrected)
    for seed in sorted(
        {
            int(ep.get("seed"))
            for ep in list(executed_eps.values()) + list(corrected_eps.values())
            if isinstance(ep, dict)
        }
    ):
        old = next((ep for ep in executed_eps.values() if int(ep.get("seed", -1)) == seed), None)
        new = next((ep for ep in corrected_eps.values() if int(ep.get("seed", -1)) == seed), None)
        if old is None or new is None:
            episode_changes.append(
                {
                    "seed": seed,
                    "old_episode_id": old.get("episode_id") if old else None,
                    "new_episode_id": new.get("episode_id") if new else None,
                    "added_or_removed": True,
                }
            )
            continue
        changes: dict[str, Any] = {}
        if old.get("episode_id") != new.get("episode_id"):
            changes["episode_id"] = {
                "executed": old.get("episode_id"),
                "corrected": new.get("episode_id"),
            }
        for key in (
            "scenario",
            "instruction",
            "target_specification",
            "evaluation_criteria",
            "configuration",
            "experimental_conditions",
            "retry_policy",
            "deadline_s",
        ):
            if old.get(key) != new.get(key):
                changes[key] = {"executed": old.get(key), "corrected": new.get(key)}
        if changes:
            episode_changes.append(
                {
                    "seed": seed,
                    "family": new.get("family"),
                    "old_episode_id": old.get("episode_id"),
                    "new_episode_id": new.get("episode_id"),
                    "changes": changes,
                }
            )
    return {
        "executed_manifest_id": executed.get("manifest_id"),
        "executed_manifest_hash": executed.get("manifest_hash"),
        "corrected_manifest_id": corrected.get("manifest_id"),
        "corrected_manifest_hash": corrected.get("manifest_hash"),
        "top_level_field_changes": top_changes,
        "episode_changes": episode_changes,
        "software_hash_changed": executed.get("required_software_hash")
        != corrected.get("required_software_hash"),
        "config_hash_changed": executed.get("required_config_hash")
        != corrected.get("required_config_hash"),
    }


def validate_manifest_set_overlaps(
    manifests: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Audit seed overlaps across a manifest set and require documented relationships."""

    by_id: dict[str, dict[str, Any]] = {}
    for manifest in manifests.values():
        if isinstance(manifest, dict) and manifest.get("manifest_id"):
            by_id[str(manifest["manifest_id"])] = manifest
    overlaps: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    ids = sorted(by_id)
    for index, left in enumerate(ids):
        for right in ids[index + 1 :]:
            left_eps = {
                int(item["seed"]): item
                for item in by_id[left].get("episodes", [])
                if isinstance(item, dict)
            }
            right_eps = {
                int(item["seed"]): item
                for item in by_id[right].get("episodes", [])
                if isinstance(item, dict)
            }
            shared = sorted(set(left_eps) & set(right_eps))
            if not shared:
                continue
            pair = frozenset({left, right})
            documented_reason = DOCUMENTED_PROFILE_OVERLAPS.get(pair)
            identical = all(
                left_eps[seed].get("family") == right_eps[seed].get("family")
                and left_eps[seed].get("scenario") == right_eps[seed].get("scenario")
                and left_eps[seed].get("instruction") == right_eps[seed].get("instruction")
                and left_eps[seed].get("configuration") == right_eps[seed].get("configuration")
                for seed in shared
            )
            entry = {
                "manifest_a": left,
                "manifest_b": right,
                "shared_seed_count": len(shared),
                "shared_seeds": shared,
                "identical_episode_definitions": bool(identical),
                "documented": bool(documented_reason),
                "documentation": documented_reason or "",
            }
            if pair == frozenset(
                {
                    "full_system_instruction_standard_v1",
                    "full_system_instruction_extended_v1",
                }
            ):
                entry["validated_relationship"] = (
                    "standard_subset_of_extended"
                    if identical and len(shared) == 50
                    else "subset_relationship_broken"
                )
                if not identical or len(shared) != 50:
                    errors.append(
                        {
                            "code": "profile_nesting_relationship_broken",
                            "manifests": [left, right],
                            "message": "standard profile is no longer an identical first-50 subset of extended",
                        }
                    )
            if not documented_reason:
                errors.append(
                    {
                        "code": "undocumented_profile_overlap",
                        "manifests": [left, right],
                        "shared_seeds": shared,
                        "message": f"manifests {left!r} and {right!r} share development seeds without a documented relationship",
                    }
                )
            overlaps.append(entry)
    return {
        "ok": not errors,
        "documented_registry_entries": len(DOCUMENTED_PROFILE_OVERLAPS),
        "overlaps": overlaps,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--allow-held-out", action="store_true")
    args = parser.parse_args(argv)
    payload = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    report = validate_manifest_protocol(payload, allow_held_out=bool(args.allow_held_out))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
