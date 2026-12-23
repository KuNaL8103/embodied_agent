"""Unit tests for public-scene independent evaluation used with eval_mode=false."""

from __future__ import annotations

import copy

import pytest

from embodied_eval.public_scene_metrics import (
    EVIDENCE_SOURCE,
    PublicSceneEvaluationError,
    evaluate_public_scene_goal,
    scene_graph_to_evaluation_snapshot,
    select_scene_object,
)
from embodied_eval.system_metrics import evaluate_system_episode

pytestmark = pytest.mark.unit


def _episode() -> dict:
    return {
        "episode_id": "qualification__basic_pick_place__seed_1012",
        "suite": "system_integration_qualification_v1",
        "profile": "default",
        "family": "single_object_pick_place",
        "split": "development",
        "seed": 1012,
        "configuration": {
            "eval_mode": False,
            "eval_mode_for_independent_evaluation": False,
            "independent_evaluation_mode": "public_scene_graph_fresh_observation",
        },
        "instruction": "Pick up the red cube and place it inside the blue container.",
        "evaluation_criteria": {
            "classification": "task_success",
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
            "expected_statuses": ["SUCCESS"],
        },
        "deadline_s": 1500.0,
        "retry_policy": {
            "max_attempts": 1,
            "retry_on": [],
            "operator_reset_policy": "never_auto_reset",
        },
    }


def _graph() -> dict:
    return {
        "schema_version": "1.0",
        "scene_id": "scene-test",
        "metadata": {
            "scene_version": 3,
            "reset_generation": 0,
            "observation_id": "obs-3",
            "observation_timestamp_s": 12.0,
            "scene_freshness": "STABLE_AGED",
            "planning_usable": True,
            "processing_status": "OK",
            "source_mode": "live_ros",
            "warnings": [],
        },
        "objects": [
            {
                "object_id": "obj_container_1",
                "label": "container",
                "aliases": ["blue container", "container"],
                "color": "blue",
                "node_kind": "semantic_object",
                "position_m": [0.5, 0.1, 0.33],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "yaw_rad": 0.0,
                "size_m": [0.22, 0.16, 0.10],
                "shape": "container",
                "footprint_center_xy": [0.5, 0.1],
                "footprint_yaw_rad": 0.0,
                "footprint_length_m": 0.22,
                "footprint_width_m": 0.16,
                "geometry_valid": True,
                "geometry_quality": 0.9,
                "visibility_state": "VISIBLE",
                "partial_observation": False,
                "interior": {
                    "valid": True,
                    "shape": "box",
                    "center_xy": [0.5, 0.1],
                    "yaw_rad": 0.0,
                    "inner_length_m": 0.20,
                    "inner_width_m": 0.14,
                    "inner_radius_m": 0.0,
                    "floor_height_m": 0.008,
                    "rim_height_m": 0.10,
                    "wall_thickness_m": 0.01,
                    "bottom_thickness_m": 0.008,
                    "source": "observed_interior_floor",
                },
                "metadata": {},
            },
            {
                "object_id": "obj_cube_1",
                "label": "cube",
                "aliases": ["red cube", "cube"],
                "color": "red",
                "node_kind": "semantic_object",
                "position_m": [0.505, 0.105, 0.308],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "yaw_rad": 0.0,
                "size_m": [0.04, 0.04, 0.04],
                "shape": "box",
                "footprint_center_xy": [0.505, 0.105],
                "footprint_yaw_rad": 0.0,
                "footprint_length_m": 0.04,
                "footprint_width_m": 0.04,
                "geometry_valid": True,
                "geometry_quality": 0.86,
                "visibility_state": "VISIBLE",
                "partial_observation": False,
                "metadata": {},
            },
        ],
        "relations": [
            {
                "subject_id": "obj_cube_1",
                "predicate": "inside",
                "object_id": "obj_container_1",
                "status": "ASSERTED",
                "confidence": 0.92,
            }
        ],
        "abstentions": [],
    }


def _safety() -> dict:
    return {
        "state": "NOMINAL",
        "estop_engaged": False,
        "active_faults": [],
        "monitor_state": "NOMINAL",
        "monitor_estop_engaged": False,
        "monitor_active_faults": [],
        "nominal": True,
    }


def test_public_scene_goal_succeeds_from_geometry_and_inside_relation():
    result = evaluate_public_scene_goal(
        _episode(),
        final_graph=_graph(),
        safety=_safety(),
        graph_fetch_record={"success": True, "message": "fresh update"},
    )
    assert result["success"] is True
    assert result["evidence_source"] == EVIDENCE_SOURCE
    assert result["privileged_ground_truth_used"] is False
    assert result["checks"]["target_inside_container_xy"] is True
    assert result["checks"]["target_on_container_floor"] is True
    assert result["checks"]["inside_relation_asserted"] is True
    assert result["checks"]["public_scene_graph_usable"] is True
    assert result["failures"] == []


def test_public_scene_goal_rejects_outside_floor_missing_relation_and_stale_graph():
    episode = _episode()
    graph = _graph()
    graph["objects"][1]["position_m"] = [0.62, 0.1, 0.308]
    result = evaluate_public_scene_goal(episode, final_graph=graph, safety=_safety())
    assert result["success"] is False
    assert result["checks"]["target_inside_container_xy"] is False

    graph = _graph()
    graph["objects"][1]["position_m"] = [0.505, 0.105, 0.40]
    result = evaluate_public_scene_goal(episode, final_graph=graph, safety=_safety())
    assert result["success"] is False
    assert result["checks"]["target_on_container_floor"] is False

    graph = _graph()
    graph["relations"] = []
    result = evaluate_public_scene_goal(episode, final_graph=graph, safety=_safety())
    assert result["success"] is False
    assert result["checks"]["inside_relation_asserted"] is False

    graph = copy.deepcopy(_graph())
    graph["metadata"]["planning_usable"] = False
    result = evaluate_public_scene_goal(episode, final_graph=graph, safety=_safety())
    assert result["success"] is False
    assert result["checks"]["public_scene_graph_usable"] is False


def test_public_scene_goal_rejects_non_nominal_safety_and_failed_fetch():
    graph = _graph()
    safety = _safety()
    safety["state"] = "ESTOP"
    safety["estop_engaged"] = True
    result = evaluate_public_scene_goal(
        _episode(),
        final_graph=graph,
        safety=safety,
        graph_fetch_record={"success": False, "message": "scene update timeout"},
    )
    assert result["success"] is False
    assert result["checks"]["final_safety_nominal"] is False
    assert result["checks"]["public_graph_service_success"] is False


def test_public_scene_selector_requires_unique_geometry_valid_match():
    graph = _graph()
    target = select_scene_object(graph, {"category": "cube", "color": "red"})
    assert target["object_id"] == "obj_cube_1"
    duplicate = copy.deepcopy(graph)
    extra = copy.deepcopy(duplicate["objects"][1])
    extra["object_id"] = "obj_cube_2"
    duplicate["objects"].append(extra)
    with pytest.raises(PublicSceneEvaluationError, match="expected exactly one"):
        select_scene_object(duplicate, {"category": "cube", "color": "red"})


def test_system_metrics_public_evidence_mode_is_separate_from_autonomous_claim():
    graph = _graph()
    result_payload = {
        "success": True,
        "status": "SUCCESS",
        "instruction_id": "q-1",
        "task_id": "task-1",
        "goal_verification": {
            "status": "VERIFIED",
            "verified": True,
            "message": "fresh scene goal verified",
        },
        "trace_id": "trace-1",
        "trace_path": "/tmp/does-not-matter",
        "completed_steps": 2,
        "failed_steps": 0,
        "recovery": {"attempts": 0},
        "safety_outcome": {
            "estop_auto_cleared": False,
            "final_safety_state": {
                "state": "NOMINAL",
                "monitor_state": "NOMINAL",
                "estop_engaged": False,
                "monitor_estop_engaged": False,
            },
        },
    }
    evaluation = evaluate_system_episode(
        _episode(),
        result=result_payload,
        safety=_safety(),
        trace_events=[{"event": "task_started"}, {"event": "task_completed"}],
        wall_seconds=10.0,
        trace_path_exists=True,
        evidence_mode="public_scene_graph_fresh_observation",
        final_snapshot=None,
        public_final_scene_graph=graph,
        public_scene_fetch_record={"success": True, "message": "fresh update"},
    )
    assert evaluation["task_success"] is True
    assert evaluation["episode_outcome"] == "success"
    assert evaluation["evidence_source"] == "public_scene_graph_fresh_observation"
    assert evaluation["privileged_ground_truth_used"] is False
    assert evaluation["autonomous"]["claimed_success"] is True
    assert evaluation["autonomous"]["goal_verified"] is True
    assert evaluation["independent"]["public_scene_evaluation"]["success"] is True
    assert evaluation["independent"]["manipulation_evaluation"] is None
    assert graph["metadata"]["source_mode"] == "live_ros"
    snapshot = scene_graph_to_evaluation_snapshot(graph)
    assert snapshot["evidence_source"] == EVIDENCE_SOURCE
    assert snapshot["privileged_ground_truth_used"] is False
    assert len(snapshot["objects"]) == 2
