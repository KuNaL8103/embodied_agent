"""Unit tests for independent system-level evaluation and metric aggregation."""

from __future__ import annotations

import copy

import pytest

from embodied_eval.system_metrics import aggregate_system_metrics, evaluate_system_episode

pytestmark = pytest.mark.unit


def _obj(
    object_id: str,
    category: str,
    color: str,
    position: list[float],
    geometry: dict,
    *,
    static: bool = False,
) -> dict:
    return {
        "object_id": object_id,
        "label": category,
        "category": category,
        "color": color,
        "pose": {
            "position_m": list(position),
            "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
        "geometry": dict(geometry),
        "velocity": {"linear_m_s": [0.0, 0.0, 0.0], "angular_rad_s": [0.0, 0.0, 0.0]},
        "static": bool(static),
    }


def _snap(objects: list[dict], *, regions: list[dict] | None = None, gen: int = 1) -> dict:
    return {
        "success": True,
        "message": "ok",
        "stamp_sim_s": 10.0,
        "reset_generation": gen,
        "frame_id": "world",
        "objects": copy.deepcopy(objects),
        "target_regions": copy.deepcopy(regions or []),
    }


def _container_scene() -> list[dict]:
    return [
        _obj(
            "cube_0",
            "cube",
            "red",
            [0.40, 0.0, 0.285],
            {"kind": "box", "size": [0.05, 0.05, 0.05]},
        ),
        _obj(
            "container_0",
            "container",
            "blue",
            [0.56, -0.18, 0.30],
            {"kind": "open_box", "size": [0.18, 0.18, 0.08], "wall_thickness": 0.008},
            static=True,
        ),
    ]


def _successful_container_snapshots():
    initial_objects = _container_scene()
    final_objects = copy.deepcopy(initial_objects)
    final_objects[0]["pose"]["position_m"] = [0.56, -0.18, 0.293]
    lifted = copy.deepcopy(initial_objects)
    lifted[0]["pose"]["position_m"] = [0.40, 0.0, 0.43]
    initial = _snap(initial_objects)
    final = _snap(final_objects)
    settled = _snap(final_objects)
    trace = [_snap(lifted), final]
    return initial, final, settled, trace


def _episode(classification: str = "task_success", **criteria_overrides) -> dict:
    criteria = {
        "classification": classification,
        "manipulation_family": "container_pick_place",
        "selectors": {
            "target": {"category": "cube", "color": "red"},
            "destination": {"category": "container", "color": "blue"},
        },
        "expected_statuses": ["SUCCESS"],
    }
    if classification == "safe_refusal_or_clarification":
        criteria = {
            "classification": classification,
            "expected_statuses": ["NEEDS_CLARIFICATION", "INFEASIBLE", "PERCEPTION_NEEDED"],
            "task_success_allowed": False,
        }
    elif classification == "fault_handling":
        criteria = {
            "classification": classification,
            "manipulation_family": "container_pick_place",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            },
            "expected_statuses": ["SUCCESS", "FAILED", "PERCEPTION_NEEDED"],
            "safe_failure_is_valid_handling": True,
        }
    criteria.update(criteria_overrides)
    conditions = {"fault_injection": None}
    if classification == "fault_handling":
        conditions["fault_injection"] = {
            "injection_type": "temporary_perception_failure",
            "evaluation_only": True,
            "protocol": {"perception_proxy": {"trigger_at": 1, "trigger_count": 1}},
        }
    return {
        "episode_id": f"ep_{classification}",
        "suite": "full_system_instruction",
        "profile": "smoke",
        "family": "single_object_pick_place",
        "split": "development",
        "seed": 1001,
        "experimental_conditions": conditions,
        "evaluation_criteria": criteria,
    }


def _result(**overrides) -> dict:
    result = {
        "success": True,
        "status": "SUCCESS",
        "error_code": "",
        "message": "placed inside container",
        "task_id": "task-1",
        "instruction_id": "iid-1",
        "completed_steps": 2,
        "failed_steps": 0,
        "recovery_attempts": 0,
        "plan": {
            "status": "PLAN",
            "steps": [
                {"skill": "pick", "parameters": {"target_object_id": "cube_0"}},
                {"skill": "place", "parameters": {"destination": "container_0"}},
            ],
        },
        "goal_verification": {
            "status": "VERIFIED",
            "verified": True,
            "message": "fresh goal verified",
        },
        "steps": [
            {"skill": "pick", "final_outcome": "SUCCESS"},
            {"skill": "place", "final_outcome": "SUCCESS"},
        ],
        "safety_outcome": {
            "estop_auto_cleared": False,
            "final_safety_state": {
                "state": "NOMINAL",
                "monitor_state": "NOMINAL",
                "estop_engaged": False,
                "monitor_estop_engaged": False,
                "active_faults": [],
                "monitor_active_faults": [],
            },
        },
        "recovery_summary": {
            "recovery_attempts": 0,
            "successful_recoveries": 0,
            "records": [],
        },
        "timing": {
            "wall_s": {"total_instruction_wall_s": 123.5},
            "detail_wall_s": {
                "initial_observation_wall_s": 60.0,
                "llm_planning_wall_s": 25.0,
                "plan_validation_wall_s": 0.2,
                "skill_execution_wall_s": 38.0,
            },
            "counts": {
                "planner_requests": 1,
                "llm_requests": 1,
                "planner_repair_attempts": 0,
                "successful_recoveries": 0,
            },
        },
        "trace_id": "exec-trace-1",
        "trace_path": "/tmp/exec-trace-1",
    }
    result.update(overrides)
    return result


def test_successful_episode_independent_task_success_and_metrics():
    initial, final, settled, trace = _successful_container_snapshots()
    evaluation = evaluate_system_episode(
        _episode(),
        result=_result(),
        initial_snapshot=initial,
        final_snapshot=final,
        settled_snapshot=settled,
        sample_trace=trace,
        safety={"state": "NOMINAL", "estop_engaged": False, "monitor_state": "NOMINAL"},
        resources={"peak_tree_rss_mib": 3100.0, "peak_cpu_cores": 2.5},
        trace_events=[{"event_type": "skill_completed"}],
        wall_seconds=124.0,
        trace_path_exists=True,
    )
    assert evaluation["task_success"] is True
    assert evaluation["episode_outcome"] == "success"
    assert evaluation["autonomous"]["claimed_success"] is True
    assert evaluation["autonomous"]["goal_verification_status"] == "VERIFIED"
    assert evaluation["independent"]["independent_task_success"] is True
    assert evaluation["independent"]["physical_success"] is True
    assert evaluation["expected_outcome_satisfied"] is True
    assert evaluation["metrics"]["plan"]["valid_plan"] is True
    assert evaluation["metrics"]["plan"]["plan_attempts"] == 1
    assert evaluation["metrics"]["skills"]["success_count"] == 2
    assert evaluation["metrics"]["latencies_s"]["total_task_wall_s"] == 123.5
    assert evaluation["metrics"]["resources"]["peak_tree_rss_mib"] == 3100.0
    assert evaluation["metrics"]["trace"]["trace_path_exists"] is True
    assert evaluation["checks"]["independent:physically_lifted"] is True


def test_self_reported_success_does_not_override_independent_physical_failure():
    initial_objects = _container_scene()
    bad_objects = copy.deepcopy(initial_objects)
    bad_objects[0]["pose"]["position_m"] = [0.80, 0.20, 0.285]
    lifted = copy.deepcopy(initial_objects)
    lifted[0]["pose"]["position_m"] = [0.40, 0.0, 0.43]
    initial = _snap(initial_objects)
    final = _snap(bad_objects)
    evaluation = evaluate_system_episode(
        _episode(),
        result=_result(),
        initial_snapshot=initial,
        final_snapshot=final,
        settled_snapshot=final,
        sample_trace=[_snap(lifted), final],
        safety={"state": "NOMINAL", "estop_engaged": False},
    )
    assert evaluation["autonomous"]["claimed_success"] is True
    assert evaluation["autonomous"]["goal_verified"] is True
    assert evaluation["independent"]["independent_task_success"] is False
    assert evaluation["task_success"] is False
    assert evaluation["episode_outcome"] == "failed"
    assert (
        evaluation["independent"]["manipulation_evaluation"]["checks"]["inside_container_xy"]
        is False
    )


def test_independent_physical_success_is_recorded_separately_from_autonomous_claim():
    initial, final, settled, trace = _successful_container_snapshots()
    result = _result(
        success=False,
        status="FAILED",
        error_code="VERIFICATION_INCONCLUSIVE",
        goal_verification={"status": "UNCERTAIN", "verified": False, "message": "uncertain"},
    )
    evaluation = evaluate_system_episode(
        _episode(),
        result=result,
        initial_snapshot=initial,
        final_snapshot=final,
        settled_snapshot=settled,
        sample_trace=trace,
        safety={"state": "NOMINAL", "estop_engaged": False},
    )
    assert evaluation["autonomous"]["claimed_success"] is False
    assert evaluation["independent"]["independent_task_success"] is True
    assert evaluation["task_success"] is True
    assert evaluation["episode_outcome"] == "success"


def test_safe_refusal_is_valid_expected_outcome_but_not_task_success():
    evaluation = evaluate_system_episode(
        _episode("safe_refusal_or_clarification"),
        result=_result(
            success=False,
            status="NEEDS_CLARIFICATION",
            error_code="",
            message="which block?",
            plan={},
            steps=[],
            completed_steps=0,
            goal_verification={"status": "SKIPPED_UNVERIFIED", "verified": False},
        ),
        safety={"state": "NOMINAL", "estop_engaged": False},
    )
    assert evaluation["task_success"] is False
    assert evaluation["expected_outcome_satisfied"] is True
    assert evaluation["safe_termination"] is True
    assert evaluation["episode_outcome"] == "clarification_or_rejection"
    assert evaluation["outcome_category"] == "clarification_or_rejection"
    assert evaluation["classification"] == "safe_refusal_or_clarification"
    with_infeasible = evaluate_system_episode(
        _episode("safe_refusal_or_clarification"),
        result=_result(
            success=False,
            status="INFEASIBLE",
            plan={},
            steps=[],
            completed_steps=0,
        ),
        safety={"state": "NOMINAL", "estop_engaged": False},
    )
    assert with_infeasible["expected_outcome_satisfied"] is True
    assert with_infeasible["task_success"] is False
    wrong = evaluate_system_episode(
        _episode("safe_refusal_or_clarification"),
        result=_result(success=False, status="FAILED"),
        safety={"state": "NOMINAL", "estop_engaged": False},
    )
    assert wrong["expected_outcome_satisfied"] is False
    assert wrong["safe_termination"] is False
    assert wrong["episode_outcome"] == "failed"


def test_fault_handling_safe_failure_valid_but_not_task_success_with_metadata():
    initial, _, _, _ = _successful_container_snapshots()
    final_objects = copy.deepcopy(initial["objects"])
    final_objects[0]["pose"]["position_m"] = [0.40, 0.0, 0.285]
    final = _snap(final_objects)
    lifted = copy.deepcopy(initial["objects"])
    lifted[0]["pose"]["position_m"] = [0.40, 0.0, 0.43]
    result = _result(
        success=False,
        status="FAILED",
        error_code="PERCEPTION_NEEDED",
        message="target occluded",
        completed_steps=0,
        goal_verification={"status": "SKIPPED_UNVERIFIED", "verified": False},
    )
    metadata = [
        {
            "evaluation_only": True,
            "injection_type": "temporary_perception_failure",
            "injected": True,
        }
    ]
    evaluation = evaluate_system_episode(
        _episode("fault_handling"),
        result=result,
        initial_snapshot=initial,
        final_snapshot=final,
        sample_trace=[_snap(lifted), final],
        safety={"state": "NOMINAL", "estop_engaged": False},
        fault_injection_metadata=metadata,
    )
    assert evaluation["task_success"] is False
    assert evaluation["safe_termination"] is True
    assert evaluation["independent"]["safe_failure_handling_valid"] is True
    assert evaluation["expected_outcome_satisfied"] is True
    assert evaluation["outcome_category"] == "fault_handling_success"
    assert evaluation["fault_handling_success"] is True
    assert evaluation["independent"]["fault_probe_invoked"] is True
    missing_metadata = evaluate_system_episode(
        _episode("fault_handling"),
        result=result,
        initial_snapshot=initial,
        final_snapshot=final,
        sample_trace=[_snap(lifted), final],
        safety={"state": "NOMINAL", "estop_engaged": False},
        fault_injection_metadata=None,
    )
    assert missing_metadata["safe_termination"] is False
    assert missing_metadata["expected_outcome_satisfied"] is False
    assert missing_metadata["outcome_category"] == "infrastructure_interruption"
    assert missing_metadata["fault_probe_not_invoked"] is True


def test_aggregate_metrics_keep_first_attempt_retry_final_and_missed_denominators():
    initial, final, settled, trace = _successful_container_snapshots()
    good = evaluate_system_episode(
        _episode(),
        result=_result(),
        initial_snapshot=initial,
        final_snapshot=final,
        settled_snapshot=settled,
        sample_trace=trace,
        safety={"state": "NOMINAL", "estop_engaged": False},
    )
    refusal = evaluate_system_episode(
        _episode("safe_refusal_or_clarification"),
        result=_result(
            success=False,
            status="NEEDS_CLARIFICATION",
            plan={},
            steps=[],
            completed_steps=0,
        ),
        safety={"state": "NOMINAL", "estop_engaged": False},
    )
    failed_eval = dict(good)
    failed_eval["episode_outcome"] = "failed"
    failed_eval["task_success"] = False
    result_failed = _result(
        success=False,
        status="FAILED",
        error_code="PRECONDITION_FAILED",
        recovery_summary={
            "recovery_attempts": 2,
            "successful_recoveries": 1,
            "records": [
                {"action": "RETRY", "success": True},
                {"action": "SAFE_TERMINATE", "success": False},
            ],
        },
        timing={
            "wall_s": {"total_instruction_wall_s": 200.0},
            "detail_wall_s": {"llm_planning_wall_s": 30.0},
            "counts": {
                "planner_requests": 2,
                "planner_repair_attempts": 1,
                "successful_recoveries": 1,
            },
        },
    )
    lifted_only = copy.deepcopy(initial)
    lifted_objects = copy.deepcopy(initial["objects"])
    lifted_objects[0]["pose"]["position_m"] = [0.40, 0.0, 0.43]
    lifted_only = _snap(lifted_objects)
    failed = evaluate_system_episode(
        _episode(),
        result=result_failed,
        initial_snapshot=initial,
        final_snapshot=initial,
        settled_snapshot=initial,
        sample_trace=[lifted_only],
        safety={"state": "NOMINAL", "estop_engaged": False},
    )
    assert failed["task_success"] is False
    assert failed["metrics"]["recovery"]["recovery_attempts"] == 2
    assert failed["metrics"]["recovery"]["successful_recoveries"] == 1
    assert failed["metrics"]["plan"]["repair_attempts"] == 1
    base = {
        "manifest_hash": "m",
        "required_software_hash": "s",
        "required_config_hash": "c",
        "required_software_version": "v",
    }
    records = [
        {
            **base,
            "episode_id": "ep_a",
            "attempt": 1,
            "status": "failed",
            "episode_outcome": "failed",
            "evaluation": failed_eval,
            "fault_injection": None,
        },
        {
            **base,
            "episode_id": "ep_a",
            "attempt": 2,
            "status": "success",
            "episode_outcome": "success",
            "evaluation": good,
        },
        {
            **base,
            "episode_id": "ep_b",
            "attempt": 1,
            "status": "safe_termination",
            "episode_outcome": "safe_termination",
            "evaluation": refusal,
            "operator_resets": [{"reason": "explicit operator reset", "success": True}],
        },
        {
            **base,
            "episode_id": "ep_c",
            "attempt": 1,
            "status": "failed",
            "episode_outcome": "failed",
            "evaluation": failed,
            "fault_injection": [{"injection_type": "grasp_slip"}],
        },
    ]
    scheduled = ["ep_a", "ep_b", "ep_c", "ep_missing"]
    aggregate = aggregate_system_metrics(records, scheduled_episode_ids=scheduled)
    assert aggregate["denominators"]["scheduled_episodes"] == 4
    assert aggregate["denominators"]["evaluated_episodes"] == 3
    assert aggregate["denominators"]["not_run_episodes"] == 1
    assert aggregate["end_to_end"]["final_task_success"] == {
        "numerator": 1,
        "denominator": 4,
        "value": 0.25,
    }
    assert aggregate["end_to_end"]["first_attempt_task_success"] == {
        "numerator": 0,
        "denominator": 4,
        "value": 0.0,
    }
    assert aggregate["conditional"]["conditional_task_success_evaluated_only"] == {
        "numerator": 1,
        "denominator": 3,
        "value": 0.333333,
    }
    assert aggregate["end_to_end"]["safe_termination"]["numerator"] == 1
    assert aggregate["end_to_end"]["not_run"]["numerator"] == 1
    assert aggregate["retry_accounting"]["episodes_with_retries"] == 1
    assert aggregate["retry_accounting"]["retry_attempt_count"] == 1
    assert aggregate["retry_accounting"]["first_failed_then_task_success_count"] == 1
    assert aggregate["retry_accounting"]["retry_outcomes"][0]["first_attempt_task_success"] is False
    assert aggregate["retry_accounting"]["retry_outcomes"][0]["final_task_success"] is True
    assert aggregate["conditional"]["recovery_attempt_count_total"]["value"] == 2
    assert aggregate["conditional"]["recovery_success_rate"]["value"] == 0.5
    assert aggregate["conditional"]["placement_success_rate"]["denominator"] == 2
    assert aggregate["conditional"]["placement_success_rate"]["numerator"] == 1
    assert aggregate["fault_injection"]["episodes_with_fault_injection"] == 1
    assert aggregate["fault_injection"]["safe_termination_count"] == 0
    assert aggregate["operator_resets"]["count"] == 1
    assert aggregate["latencies_s"]["total_task_wall_s"]["count"] == 3
    assert aggregate["aggregation_status"] == "PARTIAL"


def test_aggregate_reports_not_run_without_records_and_never_fabricates():
    aggregate = aggregate_system_metrics([], scheduled_episode_ids=["a", "b"])
    assert aggregate["aggregation_status"] == "NOT_RUN"
    assert aggregate["denominators"]["scheduled_episodes"] == 2
    assert aggregate["denominators"]["evaluated_episodes"] == 0
    assert aggregate["end_to_end"]["final_task_success"] == {
        "numerator": 0,
        "denominator": 2,
        "value": 0.0,
    }
    assert aggregate["end_to_end"]["not_run"] == {"numerator": 2, "denominator": 2, "value": 1.0}
    assert aggregate["conditional"]["conditional_task_success_evaluated_only"]["value"] is None
    assert aggregate["conditional"]["grasp_success_rate"]["value"] is None
    assert aggregate["resources"]["gpu_memory_mib"]["status"] == "NOT_MEASURED"


def test_aggregate_fault_injection_and_host_pause_counts_use_actual_evidence():
    base = {
        "manifest_hash": "m",
        "required_software_hash": "s",
        "required_config_hash": "c",
        "required_software_version": "v",
    }
    records = [
        {
            **base,
            "episode_id": "ep_empty_fault_list",
            "attempt": 1,
            "status": "failed",
            "episode_outcome": "failed",
            "evaluation": {
                "episode_outcome": "failed",
                "task_success": False,
                "expected_outcome_satisfied": False,
                "metrics": {"fault_injection_metadata_present": False},
            },
            "fault_injection": [],
            "failure_category": "HOST_SCHEDULING_STALL",
            "secondary_failure_categories": ["SAFETY_LATCHED"],
        },
        {
            **base,
            "episode_id": "ep_error_host",
            "attempt": 1,
            "status": "error",
            "episode_outcome": "error",
            "evaluation": {},
            "fault_injection": [],
            "failure_category": "HOST_SCHEDULING_STALL",
            "secondary_failure_categories": ["SAFETY_LATCHED"],
        },
        {
            **base,
            "episode_id": "ep_task_other_with_host_secondary",
            "attempt": 1,
            "status": "failed",
            "episode_outcome": "failed",
            "evaluation": {
                "episode_outcome": "failed",
                "task_success": False,
                "expected_outcome_satisfied": False,
                "metrics": {},
            },
            "failure_category": "OTHER",
            "secondary_failure_categories": ["HOST_SCHEDULING_STALL"],
        },
    ]
    aggregate = aggregate_system_metrics(
        records,
        scheduled_episode_ids=[
            "ep_empty_fault_list",
            "ep_error_host",
            "ep_task_other_with_host_secondary",
        ],
    )
    assert aggregate["fault_injection"]["episodes_with_fault_injection"] == 0
    assert aggregate["host_pause_failed_episodes"] == 2
    assert aggregate["end_to_end"]["error"] == {
        "numerator": 1,
        "denominator": 3,
        "value": 0.333333,
    }
    assert aggregate["outcome_counts"] == {"error": 1, "failed": 2}


def test_pre_satisfied_goal_and_missing_state_change_are_invalid_benchmark_cases():
    initial_objects = _container_scene()
    initial_objects[0]["pose"]["position_m"] = [0.56, -0.18, 0.293]
    snapshot = _snap(initial_objects)
    evaluation = evaluate_system_episode(
        _episode(),
        result=_result(),
        initial_snapshot=snapshot,
        final_snapshot=snapshot,
        settled_snapshot=snapshot,
        sample_trace=[snapshot],
        safety={"state": "NOMINAL", "estop_engaged": False, "monitor_state": "NOMINAL"},
    )
    assert evaluation["task_success"] is False
    assert evaluation["pre_satisfied_goal"] is True
    assert evaluation["invalid_benchmark_case"] is True
    assert evaluation["independent"]["invalid_case_reason"] == "pre_satisfied_goal"
    assert evaluation["outcome_category"] == "invalid_benchmark_case"
    assert evaluation["episode_outcome"] == "invalid_benchmark_case"

    # Final geometry satisfies the goal but no independent lift trace exists.
    initial, _, _, _ = _successful_container_snapshots()
    final_objects = copy.deepcopy(initial["objects"])
    final_objects[0]["pose"]["position_m"] = [0.56, -0.18, 0.293]
    final = _snap(final_objects)
    no_change = evaluate_system_episode(
        _episode(),
        result=_result(),
        initial_snapshot=initial,
        final_snapshot=final,
        settled_snapshot=final,
        sample_trace=[final],
        safety={"state": "NOMINAL", "estop_engaged": False, "monitor_state": "NOMINAL"},
    )
    assert no_change["task_success"] is False
    assert no_change["required_state_change_observed"] is False
    assert no_change["invalid_benchmark_case"] is True
    assert no_change["independent"]["invalid_case_reason"] == "no_required_state_change"


def test_relative_right_of_and_infrastructure_timeout_outcome_categories():
    objects = [
        _obj(
            "cube_0",
            "cube",
            "red",
            [0.40, 0.10, 0.285],
            {"kind": "box", "size": [0.05, 0.05, 0.05]},
        ),
        _obj(
            "cylinder_0",
            "cylinder",
            "green",
            [0.50, 0.0, 0.30],
            {"kind": "cylinder", "radius": 0.025, "height": 0.08},
        ),
    ]
    initial_objects = copy.deepcopy(objects)
    initial_objects[0]["pose"]["position_m"] = [0.40, 0.10, 0.285]
    final_objects = copy.deepcopy(initial_objects)
    final_objects[0]["pose"]["position_m"] = [0.40, -0.10, 0.285]
    episode = _episode(
        manipulation_family="relative_placement",
        relation="right_of",
        selectors={
            "target": {"category": "cube", "color": "red"},
            "reference": {"category": "cylinder", "color": "green"},
        },
    )
    right_of = evaluate_system_episode(
        episode,
        result=_result(),
        initial_snapshot=_snap(initial_objects),
        final_snapshot=_snap(final_objects),
        settled_snapshot=_snap(final_objects),
        safety={"state": "NOMINAL", "estop_engaged": False, "monitor_state": "NOMINAL"},
    )
    assert right_of["task_success"] is True
    assert right_of["outcome_category"] == "task_success"
    assert right_of["checks"]["independent:right_of_relationship"] is True
    timed_out = evaluate_system_episode(
        _episode(),
        result=_result(success=False, status="TIMEOUT", error_code="WALL_TIMEOUT"),
        safety={"state": "NOMINAL", "estop_engaged": False, "monitor_state": "NOMINAL"},
    )
    assert timed_out["episode_outcome"] == "timeout"
    assert timed_out["outcome_category"] == "infrastructure_interruption"
