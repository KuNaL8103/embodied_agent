"""Independent system-level evaluation and metric aggregation.

This module is part of the evaluator/benchmark boundary (decision D7).  It
consumes evaluator-only ground-truth snapshots, independent manipulation
checks, public executive results/traces and resource summaries; it never feeds
data back into autonomous perception, planning, skills or executive decision
making.  Autonomous goal verification and independent physical/task outcomes
are reported separately, and safe rejection/failure after fault injection is
never counted as a successful manipulation outcome unless the episode
definition explicitly classifies it as task success.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any

from .manipulation_metrics import (
    EvaluationError,
    select_ground_truth_object,
)
from .manipulation_metrics import evaluate_episode as evaluate_manipulation_episode
from .public_scene_metrics import (
    PublicSceneEvaluationError,
    evaluate_public_scene_goal,
)

PLACEMENT_CHECK_KEYS = (
    "inside_container_xy",
    "on_container_floor",
    "inside_marked_region_xy",
    "left_of_relationship",
    "right_of_relationship",
    "in_front_of_relationship",
    "behind_relationship",
    "near_relationship",
    "relation_satisfied",
    "target_moved",
    "same_table_level",
    "target_on_support_supported",
    "target_on_support_footprint_overlap",
    "target_on_support_upright",
    "second_target_on_target_supported",
    "second_target_on_target_footprint_overlap",
    "second_target_on_target_upright",
    "stacking_order_preserved",
    "final_region_containment",
    "lateral_deviation",
    "goal_not_pre_satisfied",
    "required_state_change_observed",
)
STACK_CHECK_KEYS = (
    "target_on_support_supported",
    "target_on_support_footprint_overlap",
    "target_on_support_upright",
    "second_target_on_target_supported",
    "second_target_on_target_footprint_overlap",
    "second_target_on_target_upright",
    "stacking_order_preserved",
    "stack_order_preserved",
)
PUSH_CHECK_KEYS = ("target_displaced", "final_region_containment", "lateral_deviation")
CONSTRAINT_CHECK_MARKERS = (
    "protected",
    "constraint",
    "no_unintended_other_movement",
    "reference_not_moved",
    "support_not_displaced",
)


def _finite_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _stats(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if _finite_or_none(value) is not None]
    if not clean:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "max": None,
            "min": None,
        }
    ordered = sorted(clean)
    p95_index = min(len(ordered) - 1, max(0, int(math.ceil(0.95 * len(ordered))) - 1))
    return {
        "count": len(clean),
        "mean": round(statistics.fmean(clean), 4),
        "median": round(statistics.median(clean), 4),
        "p95": round(ordered[p95_index], 4),
        "max": round(ordered[-1], 4),
        "min": round(ordered[0], 4),
    }


def _ratio(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "numerator": int(numerator),
        "denominator": int(denominator),
        "value": round(float(numerator) / float(denominator), 6) if denominator > 0 else None,
    }


def _safety_summary(result: dict[str, Any], safety: dict[str, Any] | None) -> dict[str, Any]:
    safety_outcome = (
        result.get("safety_outcome") if isinstance(result.get("safety_outcome"), dict) else {}
    )
    final_state = (
        safety
        if isinstance(safety, dict) and safety
        else safety_outcome.get("final_safety_state", {})
        if isinstance(safety_outcome.get("final_safety_state"), dict)
        else {}
    )
    state = str(final_state.get("state", "") or "").upper()
    monitor_state = str(final_state.get("monitor_state", "") or "").upper()
    safety_estop = bool(final_state.get("estop_engaged", False))
    monitor_estop = bool(final_state.get("monitor_estop_engaged", False))
    estop = bool(safety_estop or monitor_estop)
    active_faults = [str(item) for item in (final_state.get("active_faults") or [])]
    monitor_faults = [str(item) for item in (final_state.get("monitor_active_faults") or [])]
    nominal = state == "NOMINAL" and monitor_state in ("NOMINAL", "WARNING", "") and not estop
    return {
        "available": bool(final_state),
        "state": state or "UNKNOWN",
        "monitor_state": monitor_state or "UNKNOWN",
        "estop_engaged": safety_estop,
        "monitor_estop_engaged": monitor_estop,
        "estop_auto_cleared": bool(safety_outcome.get("estop_auto_cleared", False)),
        "active_faults": active_faults,
        "monitor_active_faults": monitor_faults,
        "nominal": nominal,
    }


def _trace_event_counts(trace_events: list[dict[str, Any]] | None) -> dict[str, Any]:
    events = list(trace_events or [])
    counts: dict[str, int] = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        kind = str(event.get("event_type", "") or "")
        if not kind:
            continue
        counts[kind] = counts.get(kind, 0) + 1
    rejected = sum(
        count
        for kind, count in counts.items()
        if "plan_rejected" in kind or kind in ("invalid_plan", "plan_validation_failed")
    )
    collisions = sum(
        count
        for kind, count in counts.items()
        if "collision" in kind.lower() or "contact" in kind.lower()
    )
    safety_events = sum(
        count
        for kind, count in counts.items()
        if "safety" in kind.lower() or "estop" in kind.lower()
    )
    return {
        "event_count": len(events),
        "event_type_counts": dict(sorted(counts.items())),
        "plan_rejected_events": int(rejected),
        "collision_contact_events": int(collisions),
        "safety_events": int(safety_events),
    }


def _plan_metrics(result: dict[str, Any], trace_counts: dict[str, Any]) -> dict[str, Any]:
    plan = result.get("plan") if isinstance(result.get("plan"), dict) else {}
    plan_steps = plan.get("steps") if isinstance(plan.get("steps"), list) else []
    timing = result.get("timing") if isinstance(result.get("timing"), dict) else {}
    counts = timing.get("counts") if isinstance(timing.get("counts"), dict) else {}
    status = str(result.get("status", "") or "").upper()
    error_code = str(result.get("error_code", "") or "").upper()
    planner_requests = int(counts.get("planner_requests", 0) or 0)
    planner_repairs = int(counts.get("planner_repair_attempts", 0) or 0)
    llm_requests = int(counts.get("llm_requests", 0) or 0)
    plan_attempts = max(planner_requests, llm_requests)
    if plan_attempts == 0 and (plan_steps or plan):
        plan_attempts = 1
    plan_rejected = int(trace_counts.get("plan_rejected_events", 0) or 0)
    if status in ("NEEDS_CLARIFICATION", "INFEASIBLE", "PERCEPTION_NEEDED") and not plan_steps:
        plan_attempts_applicable = False
        valid_plan = None
    elif error_code in ("INVALID_PLAN", "PLAN_REJECTED", "PLANNER_FAILED") and not plan_steps:
        plan_attempts_applicable = True
        valid_plan = False
    elif plan_steps:
        plan_attempts_applicable = True
        valid_plan = True
    else:
        plan_attempts_applicable = plan_attempts > 0
        valid_plan = False if plan_attempts_applicable else None
    return {
        "plan_attempts": int(plan_attempts),
        "plan_steps": len(plan_steps),
        "plan_present": bool(plan_steps),
        "plan_status": str(plan.get("status", "") or ""),
        "valid_plan": valid_plan,
        "plan_attempts_applicable": bool(plan_attempts_applicable),
        "plan_rejected_events": plan_rejected,
        "repair_attempts": max(0, planner_repairs),
    }


def _skill_outcomes(
    result: dict[str, Any],
    skill_results: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    outcomes: list[dict[str, Any]] = []
    steps = result.get("steps")
    if isinstance(steps, list):
        for index, step in enumerate(steps):
            if not isinstance(step, dict):
                continue
            outcomes.append(
                {
                    "source": "executive_step",
                    "index": index,
                    "skill": str(step.get("skill", "") or ""),
                    "outcome": str(step.get("final_outcome", step.get("outcome", "")) or ""),
                    "success": bool(step.get("success", False))
                    or str(step.get("final_outcome", step.get("outcome", ""))).upper()
                    in ("SUCCESS", "COMPLETED"),
                }
            )
    for index, item in enumerate(skill_results or []):
        if not isinstance(item, dict):
            continue
        outcome = str(item.get("outcome", "") or "")
        success = bool(item.get("success", outcome.upper() == "SUCCESS"))
        entry = {
            "source": "skill_result",
            "index": index,
            "skill": str(item.get("skill_name", item.get("skill", "")) or ""),
            "outcome": outcome,
            "success": success,
        }
        if "motion_planning_success" in item:
            entry["motion_planning_success"] = bool(item["motion_planning_success"])
        if "motion_planning_attempted" in item:
            entry["motion_planning_attempted"] = bool(item["motion_planning_attempted"])
        outcomes.append(entry)
    attempts = len(outcomes)
    successes = sum(1 for item in outcomes if item["success"])
    motion_attempts = sum(
        1
        for item in outcomes
        if "motion_planning_success" in item or item.get("motion_planning_attempted")
    )
    motion_successes = sum(1 for item in outcomes if item.get("motion_planning_success") is True)
    return {
        "outcomes": outcomes,
        "attempt_count": attempts,
        "success_count": successes,
        "motion_planning_attempt_count": motion_attempts,
        "motion_planning_success_count": motion_successes,
        "motion_planning_rate": (
            round(motion_successes / motion_attempts, 6) if motion_attempts else None
        ),
    }


def _latencies(result: dict[str, Any], wall_seconds: float | None) -> dict[str, float | None]:
    timing = result.get("timing") if isinstance(result.get("timing"), dict) else {}
    wall = timing.get("wall_s") if isinstance(timing.get("wall_s"), dict) else {}
    detail = timing.get("detail_wall_s") if isinstance(timing.get("detail_wall_s"), dict) else {}
    total = _finite_or_none(wall.get("total_instruction_wall_s"))
    if total is None:
        total = _finite_or_none(wall_seconds)
    perception = _finite_or_none(detail.get("initial_observation_wall_s"))
    if perception is None:
        perception = _finite_or_none(wall.get("initial_observation_wall_s"))
    scene_refresh = _finite_or_none(detail.get("scene_refresh_wall_s"))
    if scene_refresh is None:
        scene_refresh = _finite_or_none(wall.get("scene_refresh_wall_s"))
    llm = _finite_or_none(detail.get("llm_planning_wall_s"))
    if llm is None:
        llm = _finite_or_none(wall.get("llm_planning_wall_s"))
    plan_validation = _finite_or_none(detail.get("plan_validation_wall_s"))
    if plan_validation is None:
        plan_validation = _finite_or_none(wall.get("plan_validation_wall_s"))
    skill_exec = _finite_or_none(detail.get("skill_execution_wall_s"))
    if skill_exec is None:
        skill_exec = _finite_or_none(wall.get("skill_execution_wall_s"))
    return {
        "total_task_wall_s": total,
        "perception_wall_s": perception,
        "scene_refresh_wall_s": scene_refresh,
        "planning_wall_s": llm,
        "plan_validation_wall_s": plan_validation,
        "llm_wall_s": llm,
        "skill_execution_wall_s": skill_exec,
    }


def _recovery_metrics(result: dict[str, Any]) -> dict[str, Any]:
    recovery = (
        result.get("recovery_summary") if isinstance(result.get("recovery_summary"), dict) else {}
    )
    timing = result.get("timing") if isinstance(result.get("timing"), dict) else {}
    counts = timing.get("counts") if isinstance(timing.get("counts"), dict) else {}
    records = [item for item in (recovery.get("records") or []) if isinstance(item, dict)]
    attempts = int(
        recovery.get("recovery_attempts", result.get("recovery_attempts", len(records))) or 0
    )
    successful = int(
        recovery.get(
            "successful_recoveries",
            counts.get("successful_recoveries", 0),
        )
        or 0
    )
    actions = [str(item.get("action", "")) for item in records if item.get("action")]
    return {
        "recovery_attempts": attempts,
        "successful_recoveries": successful,
        "recovery_actions": actions,
        "alternative_grasp_uses": int(
            recovery.get("alternative_grasp_uses", counts.get("alternative_grasp_uses", 0)) or 0
        ),
        "motion_replan_count": int(
            recovery.get("motion_replan_count", counts.get("motion_replan_count", 0)) or 0
        ),
        "symbolic_replan_count": int(
            recovery.get("symbolic_replan_count", counts.get("symbolic_replan_count", 0)) or 0
        ),
    }


def _constraint_checks(
    criteria: dict[str, Any],
    *,
    initial_snapshot: dict[str, Any] | None,
    final_snapshot: dict[str, Any] | None,
) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    protected = criteria.get("protected_objects")
    if not isinstance(protected, list) or not protected:
        return checks
    if not initial_snapshot or not final_snapshot:
        for index in range(len(protected)):
            checks[f"protected_object_{index}_not_moved"] = False
        return checks
    for index, spec in enumerate(protected):
        if not isinstance(spec, dict) or not isinstance(spec.get("selector"), dict):
            checks[f"protected_object_{index}_not_moved"] = False
            continue
        selector = spec["selector"]
        tolerance = float(spec.get("max_displacement_m", 0.03))
        try:
            before = select_ground_truth_object(initial_snapshot, selector)
        except EvaluationError:
            checks[f"protected_object_{index}_not_moved"] = False
            continue
        before_objects = {
            str(item.get("object_id")): item
            for item in (initial_snapshot.get("objects") or [])
            if isinstance(item, dict)
        }
        after_objects = {
            str(item.get("object_id")): item
            for item in (final_snapshot.get("objects") or [])
            if isinstance(item, dict)
        }
        object_id = str(before["object_id"])
        after = after_objects.get(object_id)
        before_raw = before_objects.get(object_id)
        if after is None or before_raw is None:
            checks[f"protected_object_{index}_not_moved"] = False
            continue
        # _object_map normalizes positions; use raw pose helper through repeated comparison.
        try:
            from .manipulation_metrics import _object_map

            before_map = _object_map(initial_snapshot).get(object_id)
            after_map = _object_map(final_snapshot).get(object_id)
        except Exception:  # noqa: BLE001
            before_map = after_map = None
        if before_map is None or after_map is None:
            checks[f"protected_object_{index}_not_moved"] = False
            continue
        displacement = math.dist(before_map["position_m"], after_map["position_m"])
        checks[f"protected_object_{index}_not_moved"] = bool(displacement <= tolerance)
    return checks


def _fault_probe_status(
    episode: dict[str, Any], fault_injection_metadata: Any
) -> tuple[bool, bool]:
    """Return (fault_configured, fault_probe_invoked) from episode + evaluator metadata."""

    conditions = (
        episode.get("experimental_conditions")
        if isinstance(episode, dict) and isinstance(episode.get("experimental_conditions"), dict)
        else {}
    )
    fault = conditions.get("fault_injection") if isinstance(conditions, dict) else None
    fault_configured = isinstance(fault, dict)
    records = (
        [item for item in fault_injection_metadata if isinstance(item, dict)]
        if isinstance(fault_injection_metadata, (list, tuple))
        else []
    )
    if fault_configured:
        expected_type = str(fault.get("injection_type", "") or "")
        invoked = any(
            bool(item.get("injected", True))
            and str(item.get("event", "") or "") != "outcome"
            and (not expected_type or str(item.get("injection_type", "") or "") == expected_type)
            for item in records
        )
        return True, bool(invoked)
    invoked = any(
        bool(item.get("injected", True)) and str(item.get("event", "") or "") != "outcome"
        for item in records
    )
    return False, bool(invoked or fault_injection_metadata)


def _status_matches(criteria: dict[str, Any], status: str) -> bool:
    expected = criteria.get("expected_statuses")
    if not isinstance(expected, list) or not expected:
        return True
    return str(status or "").upper() in {str(item).upper() for item in expected}


def _evaluate_independent(
    episode: dict[str, Any],
    *,
    result: dict[str, Any],
    initial_snapshot: dict[str, Any] | None,
    final_snapshot: dict[str, Any] | None,
    settled_snapshot: dict[str, Any] | None,
    sample_trace: list[dict[str, Any]] | None,
    skill_results: list[dict[str, Any]] | None,
    safety_payload: dict[str, Any] | None,
    trace_counts: dict[str, Any],
    fault_injection_metadata: Any,
    evidence_mode: str = "evaluator_ground_truth",
    public_final_scene_graph: dict[str, Any] | None = None,
    public_scene_fetch_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    criteria = episode.get("evaluation_criteria", {}) if isinstance(episode, dict) else {}
    classification = str(criteria.get("classification", "task_success"))
    status = str(result.get("status", "") or "").upper()
    checks: dict[str, bool] = {}
    failures: list[str] = []
    manipulation_result: dict[str, Any] | None = None
    public_scene_result: dict[str, Any] | None = None
    selectors = criteria.get("selectors") if isinstance(criteria.get("selectors"), dict) else {}
    manipulation_family = str(criteria.get("manipulation_family", "") or "")
    if evidence_mode == "public_scene_graph_fresh_observation":
        try:
            public_scene_result = evaluate_public_scene_goal(
                episode,
                final_graph=dict(public_final_scene_graph or {}),
                safety=safety_payload,
                graph_fetch_record=public_scene_fetch_record,
            )
        except PublicSceneEvaluationError as exc:
            public_scene_result = {
                "evaluator": "embodied_eval.public_scene_metrics",
                "evidence_source": "public_scene_graph_fresh_observation",
                "privileged_ground_truth_used": False,
                "success": False,
                "checks": {},
                "metrics": {},
                "failures": [f"public_scene_evaluation_error: {type(exc).__name__}: {exc}"],
            }
        for key, value in (public_scene_result.get("checks") or {}).items():
            checks[f"independent:public_{key}"] = bool(value)
        failures.extend(str(item) for item in public_scene_result.get("failures", []))
    elif manipulation_family and initial_snapshot and final_snapshot:
        case = {
            "family": manipulation_family,
            "evaluation": {
                "selectors": selectors,
                "relation": str(criteria.get("relation", "left_of") or "left_of"),
                "tolerances": dict(criteria.get("tolerances", {}) or {}),
            },
        }
        manipulation_result = evaluate_manipulation_episode(
            case,
            initial_snapshot=initial_snapshot,
            final_snapshot=final_snapshot,
            settled_snapshot=settled_snapshot,
            sample_trace=sample_trace,
            skill_results=skill_results,
            safety=safety_payload if isinstance(safety_payload, dict) and safety_payload else None,
        )
        for key, value in (manipulation_result.get("checks") or {}).items():
            checks[f"independent:{key}"] = bool(value)
        failures.extend(str(item) for item in manipulation_result.get("failures", []))
    constraint_checks = _constraint_checks(
        criteria, initial_snapshot=initial_snapshot, final_snapshot=final_snapshot
    )
    checks.update(constraint_checks)
    pre_satisfied_goal = bool(
        (manipulation_result or {}).get("pre_satisfied_goal", False)
        or (public_scene_result or {}).get("pre_satisfied_goal", False)
    )
    required_state_change_observed = (
        (manipulation_result or {}).get(
            "required_state_change_observed",
            (public_scene_result or {}).get("required_state_change_observed"),
        )
        if manipulation_result is not None or public_scene_result is not None
        else None
    )
    final_goal_satisfied = (
        (manipulation_result or {}).get(
            "final_goal_satisfied",
            (public_scene_result or {}).get("final_goal_satisfied"),
        )
        if manipulation_result is not None or public_scene_result is not None
        else None
    )
    fault_configured, fault_probe_invoked = _fault_probe_status(episode, fault_injection_metadata)
    safety = safety_payload or {}
    safety_state = str(safety.get("state", "UNKNOWN") or "UNKNOWN").upper()
    safety_nominal = bool(safety.get("nominal", False)) if safety else None
    if safety_nominal is not None:
        checks["independent:safety_nominal"] = safety_nominal
        if not safety_nominal:
            failures.append(f"safety state not nominal ({safety_state})")
    required_checks = criteria.get("required_independent_checks")
    if isinstance(required_checks, list):
        for name in required_checks:
            if name in checks:
                continue
            if name == "safety_nominal" and safety_nominal is not None:
                checks[f"required:{name}"] = safety_nominal
            elif name in ("goal_predicates_verified", "container_containment"):
                # Without an independent manipulation selector this check cannot be
                # established from ground truth; never claim it from self-report.
                checks[f"required:{name}"] = bool(
                    (manipulation_result is not None and manipulation_result.get("success"))
                    or (
                        public_scene_result is not None
                        and public_scene_result.get("success")
                        and (
                            public_scene_result.get("checks", {}).get("target_inside_container_xy")
                            if name == "container_containment"
                            else True
                        )
                    )
                )
            elif name == "no_unintended_other_movement" and manipulation_result is not None:
                checks[f"required:{name}"] = bool(
                    manipulation_result.get("checks", {}).get("no_unintended_other_movement")
                )
            elif name == "no_unintended_other_movement" and public_scene_result is not None:
                checks[f"required:{name}"] = False
                failures.append(
                    "no_unintended_other_movement unavailable in public-scene evaluation mode"
                )
            else:
                checks[f"required:{name}"] = False
                failures.append(f"required independent check unavailable/failed: {name}")

    physical_available = bool(
        (manipulation_result is not None and bool(manipulation_result.get("checks")))
        or (public_scene_result is not None and bool(public_scene_result.get("checks")))
    )
    physical_success: bool | None = None
    if physical_available:
        if public_scene_result is not None:
            physical_success = bool(public_scene_result.get("success")) and all(
                constraint_checks.values()
            )
        else:
            physical_success = bool(manipulation_result.get("success")) and all(
                constraint_checks.values()
            )
        if not all(constraint_checks.values()):
            physical_success = False
    status_matches = _status_matches(criteria, status)

    autonomous_claimed_success = bool(result.get("success")) and status == "SUCCESS"
    goal = (
        result.get("goal_verification") if isinstance(result.get("goal_verification"), dict) else {}
    )
    autonomous_goal_status = str(goal.get("status", "") or "UNKNOWN")
    autonomous_goal_verified = (
        bool(goal.get("verified", False)) or autonomous_goal_status == "VERIFIED"
    )

    independent_task_success = False
    expected_outcome_satisfied: bool | None = None
    safe_termination = False
    safe_failure_handling_valid = False
    fault_handling_success = False
    invalid_benchmark_case = False
    invalid_case_reason = ""
    task_success_allowed = classification == "task_success"
    if classification == "task_success":
        if pre_satisfied_goal:
            invalid_benchmark_case = True
            invalid_case_reason = "pre_satisfied_goal"
            independent_task_success = False
            expected_outcome_satisfied = False
            failures.append(
                "invalid benchmark case: requested goal was already satisfied at episode start "
                "(pre_satisfied_goal)"
            )
        elif (
            physical_success is not None
            and final_goal_satisfied is True
            and required_state_change_observed is False
        ):
            invalid_benchmark_case = True
            invalid_case_reason = "no_required_state_change"
            independent_task_success = False
            expected_outcome_satisfied = False
            failures.append(
                "invalid benchmark case: final goal is satisfied without a required physical "
                "state change"
            )
        elif physical_success is not None:
            # Independent physical outcome is authoritative for task success;
            # autonomous status/claim is reported separately and never overrides it.
            independent_task_success = bool(physical_success)
            expected_outcome_satisfied = bool(physical_success)
        else:
            independent_task_success = False
            expected_outcome_satisfied = bool(
                status_matches
                and autonomous_claimed_success
                and not failures
                and safety_nominal is not False
            )
            checks["independent:physical_outcome_unavailable"] = False
        if not expected_outcome_satisfied and not invalid_benchmark_case:
            failures.append(
                f"task_success criteria not satisfied (status={status}, "
                f"claimed_success={autonomous_claimed_success}, physical_success={physical_success})"
            )
    elif classification == "safe_refusal_or_clarification":
        independent_task_success = False
        expected_outcome_satisfied = bool(status_matches and safety_nominal is not False)
        safe_termination = bool(expected_outcome_satisfied)
        if not expected_outcome_satisfied:
            failures.append(f"safe refusal/clarification criteria not satisfied (status={status})")
    elif classification == "fault_handling":
        independent_task_success = False
        safe_failure_handling_valid = bool(
            fault_probe_invoked
            and physical_success is not True
            and status
            in (
                "FAILED",
                "INFEASIBLE",
                "PERCEPTION_NEEDED",
                "CANCELLED",
                "ESTOPPED",
                "TIMEOUT",
            )
            and status_matches
            and safety_nominal is not False
        )
        fault_handling_success = bool(
            fault_probe_invoked and (physical_success is True or safe_failure_handling_valid)
        )
        expected_outcome_satisfied = bool(fault_handling_success)
        safe_termination = bool(safe_failure_handling_valid)
        if not fault_probe_invoked:
            failures.append(
                "intended evaluation fault probe was not invoked/recorded (fault_probe_not_invoked)"
            )
        elif not expected_outcome_satisfied:
            failures.append(
                "fault-handling criteria not satisfied: neither independent physical success nor "
                f"recorded safe handling (status={status}, physical_success={physical_success})"
            )
    elif classification in (
        "symbolic_plan_validation",
        "privileged_oracle_localization_ablation",
    ):
        independent_task_success = False
        expected_outcome_satisfied = None
        checks["independent:non_executing_ablation_boundary"] = bool(
            criteria.get("non_executing", False)
        )
    else:
        expected_outcome_satisfied = None
        failures.append(f"unknown evaluation classification {classification!r}")

    if manipulation_result is not None and not manipulation_result.get("success"):
        failures.extend(str(item) for item in manipulation_result.get("failures", []))
    if public_scene_result is not None and not public_scene_result.get("success"):
        failures.extend(str(item) for item in public_scene_result.get("failures", []))
    return {
        "classification": classification,
        "task_success_allowed": bool(task_success_allowed),
        "independent_task_success": bool(independent_task_success),
        "independent_physical_success": physical_success,
        "final_goal_satisfied": final_goal_satisfied,
        "pre_satisfied_goal": bool(pre_satisfied_goal),
        "required_state_change_observed": required_state_change_observed,
        "invalid_benchmark_case": bool(invalid_benchmark_case),
        "invalid_case_reason": invalid_case_reason,
        "fault_probe_configured": bool(fault_configured),
        "fault_probe_invoked": bool(fault_probe_invoked),
        "fault_probe_not_invoked": bool(fault_configured and not fault_probe_invoked),
        "fault_handling_success": bool(fault_handling_success),
        "expected_outcome_satisfied": expected_outcome_satisfied,
        "safe_termination": bool(safe_termination),
        "safe_failure_handling_valid": bool(safe_failure_handling_valid),
        "autonomous_claimed_success": bool(autonomous_claimed_success),
        "autonomous_goal_verification_status": autonomous_goal_status,
        "autonomous_goal_verified": bool(autonomous_goal_verified),
        "independent_goal_checks": checks,
        "manipulation_evaluation": manipulation_result,
        "public_scene_evaluation": public_scene_result,
        "evidence_source": evidence_mode,
        "privileged_ground_truth_used": bool(
            evidence_mode != "public_scene_graph_fresh_observation"
        ),
        "physical_outcome_available": bool(physical_available),
        "physical_success": physical_success,
        "status_matches_expected_criteria": bool(status_matches),
        "expected_statuses": list(criteria.get("expected_statuses") or []),
        "constraint_violations": sum(1 for value in constraint_checks.values() if value is False),
        "failures": failures,
    }


def evaluate_system_episode(
    episode: dict[str, Any],
    *,
    result: dict[str, Any],
    initial_snapshot: dict[str, Any] | None = None,
    final_snapshot: dict[str, Any] | None = None,
    settled_snapshot: dict[str, Any] | None = None,
    sample_trace: list[dict[str, Any]] | None = None,
    skill_results: list[dict[str, Any]] | None = None,
    safety: dict[str, Any] | None = None,
    trace_events: list[dict[str, Any]] | None = None,
    resources: dict[str, Any] | None = None,
    fault_injection_metadata: Any = None,
    wall_seconds: float | None = None,
    trace_path_exists: bool | None = None,
    evidence_mode: str = "evaluator_ground_truth",
    public_final_scene_graph: dict[str, Any] | None = None,
    public_scene_fetch_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one full-system episode independently of executive self-report."""

    if not isinstance(episode, dict):
        raise EvaluationError("episode must be a mapping")
    if not isinstance(result, dict):
        result = {}
    status = str(result.get("status", "UNKNOWN") or "UNKNOWN").upper()
    error_code = str(result.get("error_code", "") or "")
    trace_counts = _trace_event_counts(trace_events)
    safety_summary = _safety_summary(result, safety)
    independent = _evaluate_independent(
        episode,
        result=result,
        initial_snapshot=initial_snapshot,
        final_snapshot=final_snapshot,
        settled_snapshot=settled_snapshot,
        sample_trace=sample_trace,
        skill_results=skill_results,
        safety_payload=safety_summary,
        trace_counts=trace_counts,
        fault_injection_metadata=fault_injection_metadata,
        evidence_mode=evidence_mode,
        public_final_scene_graph=public_final_scene_graph,
        public_scene_fetch_record=public_scene_fetch_record,
    )
    plan = _plan_metrics(result, trace_counts)
    skills = _skill_outcomes(result, skill_results)
    recovery = _recovery_metrics(result)
    latencies = _latencies(result, wall_seconds)
    safety_outcome = (
        result.get("safety_outcome") if isinstance(result.get("safety_outcome"), dict) else {}
    )
    contact_faults = [
        fault
        for fault in (safety_summary.get("active_faults") or [])
        + (safety_summary.get("monitor_active_faults") or [])
        if any(token in fault.lower() for token in ("contact", "collision"))
    ]
    contact_fault_count = max(
        len(contact_faults), int(trace_counts.get("collision_contact_events", 0))
    )
    status_terminal = status in (
        "SUCCESS",
        "NEEDS_CLARIFICATION",
        "INFEASIBLE",
        "PERCEPTION_NEEDED",
        "FAILED",
        "TIMEOUT",
        "CANCELLED",
        "ESTOPPED",
        "SCENE_CHANGED",
    )
    if independent.get("invalid_benchmark_case"):
        episode_outcome = "invalid_benchmark_case"
        outcome_category = "invalid_benchmark_case"
    elif (
        independent.get("classification") == "safe_refusal_or_clarification"
        and independent.get("expected_outcome_satisfied") is True
    ):
        episode_outcome = "clarification_or_rejection"
        outcome_category = "clarification_or_rejection"
    elif (
        independent.get("classification") == "fault_handling"
        and independent.get("expected_outcome_satisfied") is True
    ):
        episode_outcome = "fault_handling_success"
        outcome_category = "fault_handling_success"
    elif independent.get("fault_probe_not_invoked"):
        episode_outcome = "failed"
        outcome_category = "infrastructure_interruption"
    elif status == "TIMEOUT":
        episode_outcome = "timeout"
        outcome_category = "infrastructure_interruption"
    elif status == "CANCELLED":
        episode_outcome = "cancelled"
        outcome_category = "infrastructure_interruption"
    elif status == "ESTOPPED" or (status == "FAILED" and "SAFETY" in error_code):
        episode_outcome = "safety_stopped"
        outcome_category = "task_failure"
    elif independent["independent_task_success"]:
        episode_outcome = "success"
        outcome_category = "task_success"
    elif independent["expected_outcome_satisfied"] is True and independent["safe_termination"]:
        episode_outcome = "safe_termination"
        outcome_category = "clarification_or_rejection"
    elif status_terminal:
        episode_outcome = "failed"
        outcome_category = "task_failure"
    else:
        episode_outcome = "error"
        outcome_category = "task_failure"
    resource_summary = dict(resources or {})
    metrics = {
        "autonomous_goal_verification_status": independent["autonomous_goal_verification_status"],
        "autonomous_claimed_success": independent["autonomous_claimed_success"],
        "independent_task_success": independent["independent_task_success"],
        "evidence_source": independent.get("evidence_source", evidence_mode),
        "privileged_ground_truth_used": independent.get("privileged_ground_truth_used", True),
        "expected_outcome_satisfied": independent["expected_outcome_satisfied"],
        "safe_termination": independent["safe_termination"],
        "safe_failure_handling_valid": independent["safe_failure_handling_valid"],
        "plan": plan,
        "skills": skills,
        "recovery": recovery,
        "safety": safety_summary,
        "contact_fault_count": int(contact_fault_count),
        "safety_event_count": int(trace_counts.get("safety_events", 0)),
        "constraint_violation_count": int(independent["constraint_violations"]),
        "latencies_s": latencies,
        "resources": resource_summary,
        "trace": {
            **trace_counts,
            "trace_id": str(result.get("trace_id", "") or ""),
            "trace_path": str(result.get("trace_path", "") or ""),
            "trace_path_exists": trace_path_exists,
        },
        "fault_injection_metadata_present": bool(fault_injection_metadata),
        "fault_probe_configured": bool(independent.get("fault_probe_configured", False)),
        "fault_probe_invoked": bool(independent.get("fault_probe_invoked", False)),
        "fault_probe_not_invoked": bool(independent.get("fault_probe_not_invoked", False)),
        "fault_handling_success": bool(independent.get("fault_handling_success", False)),
        "pre_satisfied_goal": bool(independent.get("pre_satisfied_goal", False)),
        "required_state_change_observed": independent.get("required_state_change_observed"),
        "final_goal_satisfied": independent.get("final_goal_satisfied"),
        "invalid_benchmark_case": bool(independent.get("invalid_benchmark_case", False)),
        "estop_auto_cleared": bool(safety_outcome.get("estop_auto_cleared", False)),
        "completed_steps": int(result.get("completed_steps", 0) or 0),
        "failed_steps": int(result.get("failed_steps", 0) or 0),
        "recovery_attempts": int(recovery["recovery_attempts"]),
    }
    evaluation = {
        "evaluator": "embodied_eval.system_metrics",
        "episode_id": str(episode.get("episode_id", "")),
        "suite": str(episode.get("suite", "")),
        "profile": str(episode.get("profile", "")),
        "family": str(episode.get("family", "")),
        "split": str(episode.get("split", "")),
        "seed": episode.get("seed"),
        "classification": independent["classification"],
        "evidence_source": independent.get("evidence_source", evidence_mode),
        "privileged_ground_truth_used": independent.get("privileged_ground_truth_used", True),
        "autonomous": {
            "claimed_success": independent["autonomous_claimed_success"],
            "status": status,
            "error_code": error_code,
            "message": str(result.get("message", "") or ""),
            "goal_verification_status": independent["autonomous_goal_verification_status"],
            "goal_verified": independent["autonomous_goal_verified"],
            "completed_steps": int(result.get("completed_steps", 0) or 0),
            "failed_steps": int(result.get("failed_steps", 0) or 0),
            "recovery_attempts": int(recovery["recovery_attempts"]),
            "skill_claimed_success": bool(
                skills["attempt_count"] > 0 and skills["success_count"] == skills["attempt_count"]
            ),
            "trace_id": str(result.get("trace_id", "") or ""),
            "trace_path": str(result.get("trace_path", "") or ""),
        },
        "independent": independent,
        "independent_evidence_source": independent.get("evidence_source", evidence_mode),
        "episode_outcome": episode_outcome,
        "outcome_category": outcome_category,
        "task_success": bool(independent["independent_task_success"]),
        "fault_handling_success": bool(independent.get("fault_handling_success", False)),
        "clarification_or_rejection": bool(outcome_category == "clarification_or_rejection"),
        "invalid_benchmark_case": bool(independent.get("invalid_benchmark_case", False)),
        "pre_satisfied_goal": bool(independent.get("pre_satisfied_goal", False)),
        "required_state_change_observed": independent.get("required_state_change_observed"),
        "final_goal_satisfied": independent.get("final_goal_satisfied"),
        "fault_probe_invoked": bool(independent.get("fault_probe_invoked", False)),
        "fault_probe_not_invoked": bool(independent.get("fault_probe_not_invoked", False)),
        "expected_outcome_satisfied": independent["expected_outcome_satisfied"],
        "safe_termination": independent["safe_termination"],
        "checks": independent["independent_goal_checks"],
        "metrics": metrics,
        "failures": list(independent["failures"]),
    }
    return evaluation


def _record_status(record: dict[str, Any]) -> str:
    if record.get("episode_outcome"):
        return str(record["episode_outcome"])
    evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
    if evaluation.get("episode_outcome"):
        return str(evaluation["episode_outcome"])
    return str(record.get("status", "error") or "error")


def _record_evaluation(record: dict[str, Any]) -> dict[str, Any]:
    evaluation = record.get("evaluation")
    return evaluation if isinstance(evaluation, dict) else {}


_INFRASTRUCTURE_FAILURE_CATEGORIES = frozenset(
    {
        "HOST_SCHEDULING_STALL",
        "READINESS_TIMEOUT",
        "STARTUP_RACE",
        "CODE_FAILURE",
        "FAULT_PROBE_NOT_INVOKED",
    }
)


def _record_outcome_category(record: dict[str, Any] | None) -> str:
    if record is None:
        return "not_run"
    raw = str(record.get("outcome_category", "") or "").strip()
    if raw:
        return raw
    if record.get("operator_resets"):
        return "infrastructure_interruption"
    evaluation = _record_evaluation(record)
    eval_category = str(evaluation.get("outcome_category", "") or "").strip()
    if eval_category:
        return eval_category
    outcome = str(evaluation.get("episode_outcome", record.get("episode_outcome", "")) or "")
    classification = str(evaluation.get("classification", "") or "")
    if not evaluation and not outcome:
        status = str(record.get("status", "") or "error")
        if status == "not_run":
            return "not_run"
        failure_category = str(record.get("failure_category", "") or "").upper()
        if failure_category in _INFRASTRUCTURE_FAILURE_CATEGORIES or status in (
            "error",
            "timeout",
            "infrastructure_interruption",
        ):
            return "infrastructure_interruption"
        if status == "success":
            return "task_success"
        return "task_failure"
    if outcome == "invalid_benchmark_case":
        return "invalid_benchmark_case"
    if outcome == "clarification_or_rejection":
        return "clarification_or_rejection"
    if outcome == "fault_handling_success":
        return "fault_handling_success"
    if classification == "fault_handling" and evaluation.get("expected_outcome_satisfied") is True:
        return "fault_handling_success"
    if classification == "safe_refusal_or_clarification" and (
        evaluation.get("expected_outcome_satisfied") is True or outcome == "safe_termination"
    ):
        return "clarification_or_rejection"
    failure_category = str(record.get("failure_category", "") or "").upper()
    if failure_category in _INFRASTRUCTURE_FAILURE_CATEGORIES or outcome in (
        "timeout",
        "infrastructure_interruption",
    ):
        return "infrastructure_interruption"
    if outcome == "success" and evaluation.get("task_success"):
        return "task_success"
    if outcome == "not_run":
        return "not_run"
    return "task_failure"


def aggregate_system_metrics(
    records: list[dict[str, Any]],
    *,
    manifest: dict[str, Any] | None = None,
    scheduled_episode_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Aggregate honest first-attempt/retry/final metrics with explicit denominators."""

    attempt_records = [item for item in records if isinstance(item, dict)]
    by_episode: dict[str, list[dict[str, Any]]] = {}
    for record in attempt_records:
        episode_id = str(record.get("episode_id", "") or "")
        if not episode_id:
            continue
        by_episode.setdefault(episode_id, []).append(record)
    for items in by_episode.values():
        items.sort(key=lambda item: int(item.get("attempt", 1) or 1))
    if scheduled_episode_ids is None:
        if manifest is not None:
            scheduled_episode_ids = [
                str(item["episode_id"]) for item in manifest.get("episodes", [])
            ]
        else:
            scheduled_episode_ids = sorted(by_episode)
    scheduled = [str(item) for item in scheduled_episode_ids]
    scheduled_set = set(scheduled)
    # Attempt records outside the scheduled set are not counted in denominators.
    by_episode = {
        episode_id: items for episode_id, items in by_episode.items() if episode_id in scheduled_set
    }
    final_records = {episode_id: items[-1] for episode_id, items in by_episode.items() if items}
    first_records = {episode_id: items[0] for episode_id, items in by_episode.items() if items}
    evaluated_count = len(final_records)
    not_run_count = len(scheduled) - evaluated_count
    status_counts: dict[str, int] = {}
    first_status_counts: dict[str, int] = {}
    outcome_category_counts: dict[str, int] = {}
    first_attempt_outcome_category_counts: dict[str, int] = {}
    final_outcome_categories: dict[str, str] = {}
    for episode_id in scheduled:
        record = final_records.get(episode_id)
        status = _record_status(record) if record is not None else "not_run"
        status_counts[status] = status_counts.get(status, 0) + 1
        category = _record_outcome_category(record)
        final_outcome_categories[episode_id] = category
        outcome_category_counts[category] = outcome_category_counts.get(category, 0) + 1
        first_record = first_records.get(episode_id)
        first_status = _record_status(first_record) if first_record is not None else "not_run"
        first_status_counts[first_status] = first_status_counts.get(first_status, 0) + 1
        first_category = _record_outcome_category(first_record)
        first_attempt_outcome_category_counts[first_category] = (
            first_attempt_outcome_category_counts.get(first_category, 0) + 1
        )

    def _task_success(record: dict[str, Any] | None) -> bool:
        if record is None:
            return False
        evaluation = _record_evaluation(record)
        if "task_success" in evaluation:
            return bool(evaluation.get("task_success"))
        return bool(record.get("independent_task_success", False))

    def _expected_satisfied(record: dict[str, Any] | None) -> bool:
        if record is None:
            return False
        evaluation = _record_evaluation(record)
        value = evaluation.get("expected_outcome_satisfied")
        if value is None:
            value = record.get("expected_outcome_satisfied")
        return bool(value) if value is not None else False

    final_task_success = [
        episode for episode in scheduled if _task_success(final_records.get(episode))
    ]
    first_task_success = [
        episode for episode in scheduled if _task_success(first_records.get(episode))
    ]
    final_expected = [
        episode for episode in scheduled if _expected_satisfied(final_records.get(episode))
    ]
    first_expected = [
        episode for episode in scheduled if _expected_satisfied(first_records.get(episode))
    ]
    retried_episodes = {episode: items for episode, items in by_episode.items() if len(items) > 1}
    retry_attempts = [item for items in retried_episodes.values() for item in items[1:]]
    retry_status_counts: dict[str, int] = {}
    retry_outcome_category_counts: dict[str, int] = {}
    for item in retry_attempts:
        status = _record_status(item)
        retry_status_counts[status] = retry_status_counts.get(status, 0) + 1
        category = _record_outcome_category(item)
        retry_outcome_category_counts[category] = retry_outcome_category_counts.get(category, 0) + 1
    infrastructure_episodes = [
        episode
        for episode in scheduled
        if final_outcome_categories.get(episode) == "infrastructure_interruption"
    ]
    invalid_case_episodes = [
        episode
        for episode in scheduled
        if final_outcome_categories.get(episode) == "invalid_benchmark_case"
    ]
    autonomy_evaluated_episodes = [
        episode
        for episode in scheduled
        if episode in final_records
        and episode not in infrastructure_episodes
        and episode not in invalid_case_episodes
    ]
    retried_first_fail_then_success = [
        episode
        for episode, items in retried_episodes.items()
        if not _task_success(items[0]) and _task_success(items[-1])
    ]
    retry_outcomes = [
        {
            "episode_id": episode,
            "attempt_statuses": [_record_status(item) for item in items],
            "first_attempt_task_success": _task_success(items[0]),
            "final_task_success": _task_success(items[-1]),
        }
        for episode, items in sorted(retried_episodes.items())
    ]
    unsafe_estop_clear = sum(
        1
        for record in final_records.values()
        if bool((_record_evaluation(record).get("metrics") or {}).get("estop_auto_cleared", False))
    )

    def _metric_from_records(extractor: Any) -> dict[str, Any]:
        numerator = 0
        denominator = 0
        for episode_id in scheduled:
            record = final_records.get(episode_id)
            if record is None:
                continue
            evaluation = _record_evaluation(record)
            applicable, value = extractor(evaluation)
            if not applicable:
                continue
            denominator += 1
            if value:
                numerator += 1
        return _ratio(numerator, denominator)

    def extract_checks(names: tuple[str, ...], *, require_any: bool = True) -> Any:
        def _extract(evaluation: dict[str, Any]) -> tuple[bool, bool]:
            checks = evaluation.get("checks") if isinstance(evaluation.get("checks"), dict) else {}
            relevant = {
                key: bool(checks[key])
                for key in checks
                if any(key == name or key.endswith(":" + name) for name in names)
            }
            if not relevant:
                return False, False
            if require_any:
                return True, all(relevant.values())
            return True, any(relevant.values())

        return _extract

    def extract_plan_valid(evaluation: dict[str, Any]) -> tuple[bool, bool]:
        metrics = evaluation.get("metrics") if isinstance(evaluation.get("metrics"), dict) else {}
        plan = metrics.get("plan") if isinstance(metrics.get("plan"), dict) else {}
        if not plan.get("plan_attempts_applicable"):
            return False, False
        return True, bool(plan.get("valid_plan"))

    def extract_plan_repair(evaluation: dict[str, Any]) -> tuple[bool, bool]:
        metrics = evaluation.get("metrics") if isinstance(evaluation.get("metrics"), dict) else {}
        plan = metrics.get("plan") if isinstance(metrics.get("plan"), dict) else {}
        if not plan.get("plan_attempts_applicable"):
            return False, False
        return True, int(plan.get("repair_attempts", 0) or 0) > 0

    def extract_skill_success(evaluation: dict[str, Any]) -> tuple[bool, bool]:
        metrics = evaluation.get("metrics") if isinstance(evaluation.get("metrics"), dict) else {}
        skills = metrics.get("skills") if isinstance(metrics.get("skills"), dict) else {}
        if int(skills.get("attempt_count", 0) or 0) <= 0:
            return False, False
        return True, int(skills.get("success_count", 0)) == int(skills.get("attempt_count", 0))

    def extract_constraint_violation(evaluation: dict[str, Any]) -> tuple[bool, bool]:
        independent = (
            evaluation.get("independent") if isinstance(evaluation.get("independent"), dict) else {}
        )
        checks = evaluation.get("checks") if isinstance(evaluation.get("checks"), dict) else {}
        relevant = [
            key for key in checks if any(marker in key for marker in CONSTRAINT_CHECK_MARKERS)
        ]
        criteria = {}
        if independent and independent.get("constraint_violations") is not None:
            criteria = independent
        if not relevant and not criteria:
            return False, False
        violated = int(criteria.get("constraint_violations", 0) or 0) > 0 or any(
            checks[key] is False for key in relevant
        )
        return True, violated

    # End-to-end metrics (all scheduled episodes in denominator).
    end_to_end = {
        "final_task_success": _ratio(len(final_task_success), len(scheduled)),
        "first_attempt_task_success": _ratio(len(first_task_success), len(scheduled)),
        "final_expected_outcome_satisfied": _ratio(len(final_expected), len(scheduled)),
        "first_attempt_expected_outcome_satisfied": _ratio(len(first_expected), len(scheduled)),
        "task_success": _ratio(outcome_category_counts.get("task_success", 0), len(scheduled)),
        "first_attempt_task_success_outcome_ratio": _ratio(
            first_attempt_outcome_category_counts.get("task_success", 0), len(scheduled)
        ),
        "clarification_or_rejection": _ratio(
            outcome_category_counts.get("clarification_or_rejection", 0), len(scheduled)
        ),
        "fault_handling_success": _ratio(
            outcome_category_counts.get("fault_handling_success", 0), len(scheduled)
        ),
        "infrastructure_interruption": _ratio(len(infrastructure_episodes), len(scheduled)),
        "invalid_benchmark_case": _ratio(len(invalid_case_episodes), len(scheduled)),
        "task_failure": _ratio(outcome_category_counts.get("task_failure", 0), len(scheduled)),
        "safe_termination": _ratio(
            sum(
                1
                for episode in scheduled
                if final_records.get(episode) is not None
                and _record_status(final_records[episode]) == "safe_termination"
            ),
            len(scheduled),
        ),
        "not_run": _ratio(not_run_count, len(scheduled)),
        "timeout": _ratio(status_counts.get("timeout", 0), len(scheduled)),
        "interrupted": _ratio(status_counts.get("interrupted", 0), len(scheduled)),
        "cancelled": _ratio(status_counts.get("cancelled", 0), len(scheduled)),
        "safety_stopped": _ratio(status_counts.get("safety_stopped", 0), len(scheduled)),
        "failed": _ratio(status_counts.get("failed", 0), len(scheduled)),
        "error": _ratio(status_counts.get("error", 0), len(scheduled)),
        "success": _ratio(status_counts.get("success", 0), len(scheduled)),
    }
    # Conditional rates (evaluated episodes where the metric is applicable).
    usage = {
        "records": _ratio(evaluated_count, len(scheduled)),
    }
    conditional = {
        "grasp_success_rate": _metric_from_records(extract_checks(("physically_lifted",))),
        "lift_success_rate": _metric_from_records(extract_checks(("physically_lifted",))),
        "transport_success_rate": _metric_from_records(extract_checks(("transported",))),
        "placement_success_rate": _metric_from_records(extract_checks(PLACEMENT_CHECK_KEYS)),
        "stacking_success_rate": _metric_from_records(extract_checks(STACK_CHECK_KEYS)),
        "push_success_rate": _metric_from_records(extract_checks(PUSH_CHECK_KEYS)),
        "valid_plan_rate": _metric_from_records(extract_plan_valid),
        "plan_repair_episode_rate": _metric_from_records(extract_plan_repair),
        "skill_execution_success_rate": _metric_from_records(extract_skill_success),
        "constraint_violation_frequency": _metric_from_records(extract_constraint_violation),
        "conditional_task_success_evaluated_only": _ratio(len(final_task_success), evaluated_count),
        "conditional_task_success_excluding_infrastructure": _ratio(
            len(
                [
                    episode
                    for episode in autonomy_evaluated_episodes
                    if _task_success(final_records.get(episode))
                ]
            ),
            len(autonomy_evaluated_episodes),
        ),
    }
    # Recovery, collision/contact and motion-planning counts from final evaluations.
    recovery_attempts_total = 0
    recovery_success_total = 0
    contact_fault_total = 0
    contact_episode_count = 0
    motion_attempt_total = 0
    motion_success_total = 0
    plan_attempt_total = 0
    plan_repair_total = 0
    latency_values: dict[str, list[float]] = {
        "total_task_wall_s": [],
        "perception_wall_s": [],
        "planning_wall_s": [],
        "llm_wall_s": [],
        "scene_refresh_wall_s": [],
    }
    cpu_cores_values: list[float] = []
    rss_values: list[float] = []
    available_mem_values: list[float] = []
    load1_values: list[float] = []
    gpu_values: list[float] = []
    by_split: dict[str, dict[str, Any]] = {}
    by_family: dict[str, dict[str, Any]] = {}
    for episode_id in scheduled:
        record = final_records.get(episode_id)
        if record is None:
            continue
        evaluation = _record_evaluation(record)
        metrics = evaluation.get("metrics") if isinstance(evaluation.get("metrics"), dict) else {}
        recovery = metrics.get("recovery") if isinstance(metrics.get("recovery"), dict) else {}
        recovery_attempts_total += int(recovery.get("recovery_attempts", 0) or 0)
        recovery_success_total += int(recovery.get("successful_recoveries", 0) or 0)
        contact = int(metrics.get("contact_fault_count", 0) or 0)
        contact_fault_total += contact
        if contact > 0:
            contact_episode_count += 1
        skills = metrics.get("skills") if isinstance(metrics.get("skills"), dict) else {}
        motion_attempt_total += int(skills.get("motion_planning_attempt_count", 0) or 0)
        motion_success_total += int(skills.get("motion_planning_success_count", 0) or 0)
        plan = metrics.get("plan") if isinstance(metrics.get("plan"), dict) else {}
        plan_attempt_total += int(plan.get("plan_attempts", 0) or 0)
        plan_repair_total += int(plan.get("repair_attempts", 0) or 0)
        latencies = (
            metrics.get("latencies_s") if isinstance(metrics.get("latencies_s"), dict) else {}
        )
        for key in latency_values:
            value = _finite_or_none(latencies.get(key))
            if value is not None:
                latency_values[key].append(value)
        resources = metrics.get("resources") if isinstance(metrics.get("resources"), dict) else {}
        for source, target in (
            ("peak_cpu_cores", cpu_cores_values),
            ("tree_cpu_cores", cpu_cores_values),
            ("peak_tree_rss_mib", rss_values),
            ("tree_rss_mib", rss_values),
            ("min_mem_available_mib", available_mem_values),
            ("min_system_available_mib", available_mem_values),
            ("peak_load1", load1_values),
            ("max_load1", load1_values),
            ("peak_gpu_memory_mib", gpu_values),
        ):
            value = _finite_or_none(resources.get(source))
            if value is not None:
                target.append(value)
        split = str(evaluation.get("split", record.get("split", "")) or "unspecified")
        family = str(evaluation.get("family", record.get("family", "")) or "unspecified")
        for bucket, key in ((by_split, split), (by_family, family)):
            entry = bucket.setdefault(
                key,
                {
                    "scheduled": 0,
                    "evaluated": 0,
                    "task_success": 0,
                    "clarification_or_rejection": 0,
                    "fault_handling_success": 0,
                    "infrastructure_interruption": 0,
                    "invalid_benchmark_case": 0,
                    "task_failure": 0,
                    "safe_termination": 0,
                    "failed": 0,
                },
            )
            entry["evaluated"] += 1
            category = final_outcome_categories.get(episode_id, "task_failure")
            if _task_success(record):
                entry["task_success"] += 1
            elif category in (
                "clarification_or_rejection",
                "fault_handling_success",
                "infrastructure_interruption",
                "invalid_benchmark_case",
            ):
                entry[category] += 1
                if category == "clarification_or_rejection":
                    entry["safe_termination"] += 1
            else:
                entry["task_failure"] += 1
                entry["failed"] += 1
    for bucket in (by_split, by_family):
        for entry in bucket.values():
            entry["task_success_rate_conditional"] = (
                round(entry["task_success"] / entry["evaluated"], 6) if entry["evaluated"] else None
            )
    # Include not-run scheduled episodes in split/family denominators if manifest metadata known.
    if manifest is not None:
        episode_meta = {
            str(item["episode_id"]): item
            for item in manifest.get("episodes", [])
            if isinstance(item, dict)
        }
        for episode_id in scheduled:
            meta = episode_meta.get(episode_id)
            if meta is None:
                continue
            split = str(meta.get("split", "unspecified"))
            family = str(meta.get("family", "unspecified"))
            for bucket, key in ((by_split, split), (by_family, family)):
                entry = bucket.setdefault(
                    key,
                    {
                        "scheduled": 0,
                        "evaluated": 0,
                        "task_success": 0,
                        "clarification_or_rejection": 0,
                        "fault_handling_success": 0,
                        "infrastructure_interruption": 0,
                        "invalid_benchmark_case": 0,
                        "task_failure": 0,
                        "safe_termination": 0,
                        "failed": 0,
                    },
                )
                entry["scheduled"] += 1
        for bucket in (by_split, by_family):
            for entry in bucket.values():
                entry["first_attempt_or_final_task_success_rate_end_to_end"] = (
                    round(entry["task_success"] / entry["scheduled"], 6)
                    if entry.get("scheduled")
                    else None
                )
    # Conditional metrics: recovery, collision, motion planning, plan repairs.
    conditional["recovery_attempt_count_total"] = {
        "value": recovery_attempts_total,
        "evaluated_episodes": evaluated_count,
        "mean_per_evaluated_episode": (
            round(recovery_attempts_total / evaluated_count, 4) if evaluated_count else None
        ),
    }
    conditional["recovery_success_rate"] = _ratio(recovery_success_total, recovery_attempts_total)
    conditional["contact_fault_frequency_per_episode"] = {
        "value": round(contact_fault_total / len(scheduled), 6) if scheduled else None,
        "contact_fault_count": contact_fault_total,
        "episodes_with_contact_fault": contact_episode_count,
        "scheduled_denominator": len(scheduled),
        "conditional_on_evaluated": (
            round(contact_episode_count / evaluated_count, 6) if evaluated_count else None
        ),
    }
    conditional["motion_planning_success_rate"] = _ratio(motion_success_total, motion_attempt_total)
    conditional["plan_attempt_count_total"] = {
        "value": plan_attempt_total,
        "repair_attempts_total": plan_repair_total,
        "plan_repair_attempt_rate": (
            round(plan_repair_total / plan_attempt_total, 6) if plan_attempt_total else None
        ),
    }
    # Fault handling accounting.
    fault_episodes = [
        episode
        for episode in scheduled
        if final_records.get(episode) is not None
        and bool(
            (_record_evaluation(final_records[episode]).get("metrics") or {}).get(
                "fault_injection_metadata_present", False
            )
            or bool(final_records[episode].get("fault_injection"))
        )
    ]
    fault_safe_terminations = sum(
        1
        for episode in fault_episodes
        if final_outcome_categories.get(episode) == "fault_handling_success"
    )
    fault_task_success = sum(
        1 for episode in fault_episodes if _task_success(final_records[episode])
    )
    fault_probe_invoked_episodes = sum(
        1
        for episode in scheduled
        if final_records.get(episode) is not None
        and bool(
            (_record_evaluation(final_records[episode]).get("metrics") or {}).get(
                "fault_probe_invoked", False
            )
        )
    )
    fault_probe_required_episodes = sum(
        1
        for episode in scheduled
        if final_records.get(episode) is not None
        and bool(
            (
                (_record_evaluation(final_records[episode]).get("metrics") or {}).get(
                    "fault_probe_configured", False
                )
            )
            or bool(final_records[episode].get("fault_injection"))
        )
    )
    fault_probe_not_invoked_episodes = sum(
        1
        for episode in scheduled
        if final_records.get(episode) is not None
        and bool(
            (_record_evaluation(final_records[episode]).get("metrics") or {}).get(
                "fault_probe_not_invoked", False
            )
        )
    )
    operator_resets = []
    host_pause_failures = 0
    for episode_id in scheduled:
        record = final_records.get(episode_id)
        if record is None:
            continue
        resets = record.get("operator_resets") or record.get("operator_recoveries") or []
        if isinstance(resets, list):
            for item in resets:
                operator_resets.append({"episode_id": episode_id, "event": item})
        failure_category = str(record.get("failure_category", "") or "").upper()
        if failure_category == "HOST_SCHEDULING_STALL":
            host_pause_failures += 1
            continue
        error_text = (
            str(record.get("error", "") or "")
            + " "
            + str(_record_evaluation(record).get("autonomous", {}).get("message", "") or "")
        )
        # Backward compatibility for preserved records predating structured failure categories.
        if not failure_category and any(
            token in error_text.lower()
            for token in ("joint_state_stale", "clock_stall", "clock_stale")
        ):
            host_pause_failures += 1
    status = "NOT_RUN" if evaluated_count == 0 else "PARTIAL" if not_run_count > 0 else "COMPLETE"
    return {
        "evaluator": "embodied_eval.system_metrics",
        "manifest_id": manifest.get("manifest_id") if isinstance(manifest, dict) else None,
        "manifest_hash": manifest.get("manifest_hash") if isinstance(manifest, dict) else None,
        "aggregation_status": status,
        "denominators": {
            "scheduled_episodes": len(scheduled),
            "evaluated_episodes": evaluated_count,
            "not_run_episodes": not_run_count,
            "attempt_records": len(attempt_records),
            "infrastructure_interruption_episodes": len(infrastructure_episodes),
            "invalid_benchmark_case_episodes": len(invalid_case_episodes),
            "autonomy_evaluated_episodes": len(autonomy_evaluated_episodes),
            "final_task_success_count": len(final_task_success),
            "first_attempt_task_success_count": len(first_task_success),
        },
        "outcome_counts": dict(sorted(status_counts.items())),
        "first_attempt_outcome_counts": dict(sorted(first_status_counts.items())),
        "outcome_category_counts": dict(sorted(outcome_category_counts.items())),
        "first_attempt_outcome_category_counts": dict(
            sorted(first_attempt_outcome_category_counts.items())
        ),
        "end_to_end": end_to_end,
        "conditional": conditional,
        "retry_accounting": {
            "episodes_with_retries": len(retried_episodes),
            "retry_attempt_count": len(retry_attempts),
            "retry_outcome_counts": dict(sorted(retry_status_counts.items())),
            "retry_outcome_category_counts": dict(sorted(retry_outcome_category_counts.items())),
            "first_failed_then_task_success_count": len(retried_first_fail_then_success),
            "retry_outcomes": retry_outcomes,
            "note": (
                "First-attempt success rates use the scheduled denominator; retry outcomes are "
                "reported separately and never overwrite preserved failed first attempts."
            ),
        },
        "fault_injection": {
            "episodes_with_fault_injection": len(fault_episodes),
            "fault_probe_required_episodes": fault_probe_required_episodes,
            "fault_probe_invoked_episodes": fault_probe_invoked_episodes,
            "fault_probe_not_invoked_episodes": fault_probe_not_invoked_episodes,
            "safe_termination_count": fault_safe_terminations,
            "task_success_count": fault_task_success,
            "note": (
                "Fault handling requires the intended fault probe to have been invoked and "
                "recorded; safe failure/recovery is reported as fault-handling success, "
                "separate from nominal task success."
            ),
        },
        "infrastructure_interruption_count": len(infrastructure_episodes),
        "invalid_benchmark_case_count": len(invalid_case_episodes),
        "outcome_categories_by_family": {
            family: {
                key: int(value)
                for key, value in entry.items()
                if key.endswith("_success")
                or key
                in (
                    "clarification_or_rejection",
                    "fault_handling_success",
                    "infrastructure_interruption",
                    "invalid_benchmark_case",
                    "task_failure",
                )
            }
            for family, entry in sorted(by_family.items())
        },
        "operator_resets": {
            "count": len(operator_resets),
            "records": operator_resets[:50],
            "note": "Operator resets are explicit harness events; the executive never clears e-stops.",
        },
        "host_pause_failed_episodes": host_pause_failures,
        "estop_auto_cleared_count": unsafe_estop_clear,
        "by_split": by_split,
        "by_family": by_family,
        "latencies_s": {key: _stats(values) for key, values in latency_values.items()},
        "resources": {
            "cpu_cores": _stats(cpu_cores_values),
            "tree_rss_mib": _stats(rss_values),
            "min_mem_available_mib": _stats(available_mem_values),
            "peak_load1": _stats(load1_values),
            "gpu_memory_mib": _stats(gpu_values)
            if gpu_values
            else {"status": "NOT_MEASURED", "count": 0},
        },
        "perception_metrics": {
            "status": "NOT_MEASURED",
            "note": "No integrated perception metrics supplied.",
        },
        "usage": usage,
    }


def load_trace_events_file(trace_path: str | Path) -> list[dict[str, Any]]:
    path = Path(trace_path) / "events.jsonl"
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            import json

            events.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return events
