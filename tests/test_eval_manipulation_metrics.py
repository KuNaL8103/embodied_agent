"""Unit tests for evaluator-only independent manipulation checks."""

from __future__ import annotations

import copy

import pytest

from embodied_eval.manipulation_metrics import (
    EvaluationError,
    evaluate_episode,
    select_ground_truth_object,
    select_ground_truth_region,
)

pytestmark = pytest.mark.unit


def _obj(
    object_id: str,
    category: str,
    color: str,
    position: list[float],
    geometry: dict,
    *,
    static: bool = False,
    orientation: list[float] | None = None,
) -> dict:
    return {
        "object_id": object_id,
        "label": category,
        "category": category,
        "color": color,
        "pose": {
            "position_m": list(position),
            "orientation_xyzw": list(orientation or [0.0, 0.0, 0.0, 1.0]),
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


def _container_scene() -> tuple[list[dict], list[dict]]:
    objects = [
        _obj(
            "cube_0", "cube", "red", [0.40, 0.0, 0.285], {"kind": "box", "size": [0.05, 0.05, 0.05]}
        ),
        _obj(
            "cylinder_0",
            "cylinder",
            "blue",
            [0.36, 0.15, 0.30],
            {"kind": "cylinder", "radius": 0.025, "height": 0.08},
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
    return objects, []


def _container_final(objects: list[dict]) -> list[dict]:
    out = copy.deepcopy(objects)
    out[0]["pose"]["position_m"] = [0.56, -0.18, 0.293]
    return out


def _trace_for(objects: list[dict], object_id: str, z: float) -> list[dict]:
    raised = copy.deepcopy(objects)
    for obj in raised:
        if obj["object_id"] == object_id:
            obj["pose"]["position_m"][2] = z
    return [_snap(raised)]


def test_ground_truth_result_snapshot_preserves_categories_colors_metadata_and_regions():
    from embodied_eval.client import GroundTruthResult

    result = GroundTruthResult(
        success=True,
        message="sim_time_s=1.0",
        object_ids=["cube_0"],
        labels=["red cube"],
        poses=[
            {
                "position_m": [0.4, 0.0, 0.285],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            }
        ],
        categories=["cube"],
        colors=["red"],
        stamp_sim_s=1.0,
        frame_id="world",
        reset_generation=1,
        metadata=[
            {
                "static": False,
                "geometry": {"kind": "box", "size": [0.04, 0.04, 0.04]},
                "velocity": {
                    "linear_m_s": [0.0, 0.0, 0.0],
                    "angular_rad_s": [0.0, 0.0, 0.0],
                },
            }
        ],
        target_regions=[
            {
                "name": "goal_region",
                "center_m": [0.5, 0.0, 0.2606],
                "size_m": [0.12, 0.12],
                "color_name": "green",
            }
        ],
    )
    snapshot = result.to_evaluation_snapshot()
    selected = select_ground_truth_object(snapshot, {"category": "cube", "color": "red"})
    assert selected["object_id"] == "cube_0"
    assert selected["geometry"]["kind"] == "box"
    assert selected["static"] is False
    assert select_ground_truth_region(snapshot, {"color": "green"})["name"] == "goal_region"
    assert snapshot["objects"][0]["label"] == "red cube"
    assert snapshot["reset_generation"] == 1


def test_select_ground_truth_object_requires_unique_category_and_color_match():
    objects = [
        _obj(
            "cube_0",
            "cube",
            "red",
            [0.4, 0.0, 0.285],
            {"kind": "box", "size": [0.04, 0.04, 0.04]},
        ),
        _obj(
            "cube_1",
            "cube",
            "blue",
            [0.5, 0.1, 0.285],
            {"kind": "box", "size": [0.04, 0.04, 0.04]},
        ),
    ]
    snapshot = _snap(objects)
    with pytest.raises(EvaluationError):
        select_ground_truth_object(snapshot, {"category": "cube", "color": "red", "static": True})
    assert (
        select_ground_truth_object(snapshot, {"category": "cube", "color": "red"})["object_id"]
        == "cube_0"
    )


def test_container_pick_place_passes_with_lift_trace_and_container_floor():
    initial_objects, regions = _container_scene()
    initial = _snap(initial_objects, regions=regions)
    final = _snap(_container_final(initial_objects), regions=regions)
    settled = copy.deepcopy(final)
    case = {
        "family": "container_pick_place",
        "evaluation": {
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            }
        },
    }
    result = evaluate_episode(
        case,
        initial_snapshot=initial,
        final_snapshot=final,
        settled_snapshot=settled,
        sample_trace=_trace_for(initial_objects, "cube_0", 0.43),
        safety={"state": "NOMINAL", "estop_engaged": False},
    )
    assert result["success"] is True
    assert result["checks"]["physically_lifted"] is True
    assert result["checks"]["inside_container_xy"] is True
    assert result["checks"]["on_container_floor"] is True
    assert result["checks"]["stable_after_settling"] is True


def test_container_pick_place_rejects_missing_lift_trace_or_outside_destination():
    initial_objects, _ = _container_scene()
    initial = _snap(initial_objects)
    final = _snap(_container_final(initial_objects))
    case = {
        "family": "container_pick_place",
        "evaluation": {
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            }
        },
    }
    missing_trace = evaluate_episode(
        case, initial_snapshot=initial, final_snapshot=final, settled_snapshot=final
    )
    assert missing_trace["success"] is False
    assert missing_trace["checks"]["physically_lifted"] is False
    bad_objects = _container_final(initial_objects)
    bad_objects[0]["pose"]["position_m"] = [0.80, 0.20, 0.285]
    outside = evaluate_episode(
        case,
        initial_snapshot=initial,
        final_snapshot=_snap(bad_objects),
        settled_snapshot=_snap(bad_objects),
        sample_trace=_trace_for(initial_objects, "cube_0", 0.43),
    )
    assert outside["success"] is False
    assert outside["checks"]["inside_container_xy"] is False


def test_relative_placement_checks_left_of_and_neighbor_displacement():
    objects = [
        _obj(
            "cube_0",
            "cube",
            "red",
            [0.40, -0.10, 0.285],
            {"kind": "box", "size": [0.05, 0.05, 0.05]},
        ),
        _obj(
            "cylinder_0",
            "cylinder",
            "green",
            [0.50, 0.0, 0.30],
            {"kind": "cylinder", "radius": 0.025, "height": 0.08},
        ),
        _obj(
            "cube_1",
            "cube",
            "blue",
            [0.42, -0.15, 0.285],
            {"kind": "box", "size": [0.05, 0.05, 0.05]},
        ),
    ]
    final_objects = copy.deepcopy(objects)
    final_objects[0]["pose"]["position_m"] = [0.40, 0.10, 0.285]
    initial = _snap(objects)
    final = _snap(final_objects)
    settled = _snap(final_objects)
    case = {
        "family": "relative_placement",
        "evaluation": {
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "reference": {"category": "cylinder", "color": "green"},
            }
        },
    }
    result = evaluate_episode(
        case, initial_snapshot=initial, final_snapshot=final, settled_snapshot=settled
    )
    assert result["success"] is True
    assert result["checks"]["left_of_relationship"] is True
    assert result["pre_satisfied_goal"] is False
    # Overlapping the reference center with only the target's edge beyond the
    # reference center must fail independent footprint separation.
    overlap = copy.deepcopy(objects)
    overlap[0]["pose"]["position_m"] = [0.40, 0.02, 0.285]
    overlap_failed = evaluate_episode(
        case,
        initial_snapshot=initial,
        final_snapshot=_snap(overlap),
        settled_snapshot=_snap(overlap),
    )
    assert overlap_failed["success"] is False
    assert overlap_failed["checks"]["left_of_relationship"] is False
    # Moving the relation target to negative y violates left_of and moves neighbor.
    bad = copy.deepcopy(objects)
    bad[0]["pose"]["position_m"] = [0.40, -0.14, 0.285]
    failed = evaluate_episode(
        case, initial_snapshot=initial, final_snapshot=_snap(bad), settled_snapshot=_snap(bad)
    )
    assert failed["success"] is False
    assert failed["checks"]["left_of_relationship"] is False
    # A goal already satisfied initially and left unchanged is an invalid case.
    pre_satisfied = evaluate_episode(
        case,
        initial_snapshot=_snap(final_objects),
        final_snapshot=_snap(final_objects),
        settled_snapshot=_snap(final_objects),
    )
    assert pre_satisfied["success"] is False
    assert pre_satisfied["pre_satisfied_goal"] is True
    assert pre_satisfied["checks"]["goal_not_pre_satisfied"] is False
    # Right-of relation support and no-movement invalidation.
    right_case = {
        "family": "relative_placement",
        "evaluation": {
            "relation": "right_of",
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "reference": {"category": "cylinder", "color": "green"},
            },
        },
    }
    right_result = evaluate_episode(
        right_case,
        initial_snapshot=initial,
        final_snapshot=_snap(objects),
        settled_snapshot=_snap(objects),
    )
    assert right_result["success"] is False  # no target movement
    assert right_result["checks"]["target_moved"] is False
    assert right_result["checks"]["right_of_relationship"] is True


def test_two_and_three_block_stack_checks_support_overlap_and_order():
    green = _obj(
        "cube_0", "cube", "green", [0.50, 0.0, 0.285], {"kind": "box", "size": [0.05, 0.05, 0.05]}
    )
    red = _obj(
        "cube_1", "cube", "red", [0.40, 0.0, 0.285], {"kind": "box", "size": [0.05, 0.05, 0.05]}
    )
    yellow = _obj(
        "cube_2", "cube", "yellow", [0.62, 0.0, 0.285], {"kind": "box", "size": [0.05, 0.05, 0.05]}
    )
    initial = _snap([red, green, yellow])
    two_final_objs = copy.deepcopy([red, green, yellow])
    two_final_objs[0]["pose"]["position_m"] = [0.50, 0.0, 0.335]
    two_final = _snap(two_final_objs)
    two_case = {
        "family": "two_block_stack",
        "evaluation": {
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "support": {"category": "cube", "color": "green"},
            }
        },
    }
    two = evaluate_episode(
        two_case, initial_snapshot=initial, final_snapshot=two_final, settled_snapshot=two_final
    )
    assert two["success"] is True
    assert two["checks"]["target_on_support_supported"] is True
    assert two["checks"]["target_on_support_footprint_overlap"] is True
    # A floating upper block with a large support gap is not a valid stack.
    hover = copy.deepcopy(two_final_objs)
    hover[0]["pose"]["position_m"][2] = 0.45
    hover_failed = evaluate_episode(
        two_case,
        initial_snapshot=initial,
        final_snapshot=_snap(hover),
        settled_snapshot=_snap(hover),
    )
    assert hover_failed["success"] is False
    assert hover_failed["checks"]["target_on_support_supported"] is False
    # Three-block order: yellow on red on green.
    three_final_objs = copy.deepcopy(two_final_objs)
    three_final_objs[2]["pose"]["position_m"] = [0.50, 0.0, 0.385]
    three_final = _snap(three_final_objs)
    three_case = {
        "family": "three_block_stack",
        "evaluation": {
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "support": {"category": "cube", "color": "green"},
                "second_target": {"category": "cube", "color": "yellow"},
            }
        },
    }
    three = evaluate_episode(
        three_case,
        initial_snapshot=initial,
        final_snapshot=three_final,
        settled_snapshot=three_final,
    )
    assert three["success"] is True
    assert three["checks"]["stacking_order_preserved"] is True
    # Wrong order (yellow below red) fails.
    wrong_objs = copy.deepcopy(three_final_objs)
    wrong_objs[0]["pose"]["position_m"] = [0.50, 0.0, 0.285]
    wrong_objs[1]["pose"]["position_m"] = [0.50, 0.0, 0.335]
    wrong_objs[2]["pose"]["position_m"] = [0.50, 0.0, 0.385]
    wrong = evaluate_episode(
        three_case,
        initial_snapshot=initial,
        final_snapshot=_snap(wrong_objs),
        settled_snapshot=_snap(wrong_objs),
    )
    assert wrong["success"] is False


def test_push_region_checks_containment_lateral_and_neighbor_movement():
    cube = _obj(
        "cube_0", "cube", "yellow", [0.45, 0.08, 0.285], {"kind": "box", "size": [0.05, 0.05, 0.05]}
    )
    block = _obj(
        "block_0",
        "rectangular_block",
        "green",
        [0.45, -0.20, 0.285],
        {"kind": "box", "size": [0.07, 0.04, 0.035]},
    )
    regions = [
        {
            "name": "push_region",
            "center_m": [0.62, 0.08, 0.2606],
            "size_m": [0.14, 0.14],
            "color_name": "green",
        }
    ]
    initial = _snap([cube, block], regions=regions)
    final_objs = copy.deepcopy([cube, block])
    final_objs[0]["pose"]["position_m"] = [0.62, 0.08, 0.285]
    final = _snap(final_objs, regions=regions)
    case = {
        "family": "push_region",
        "evaluation": {
            "selectors": {
                "target": {"category": "cube", "color": "yellow"},
                "destination": {"color": "green"},
            }
        },
    }
    result = evaluate_episode(
        case, initial_snapshot=initial, final_snapshot=final, settled_snapshot=final
    )
    assert result["success"] is True
    assert result["checks"]["final_region_containment"] is True
    assert result["checks"]["lateral_deviation"] is True
    # Neighbor movement beyond tolerance fails.
    neighbor = copy.deepcopy(final_objs)
    neighbor[1]["pose"]["position_m"][1] += 0.08
    neighbor_fail = evaluate_episode(
        case,
        initial_snapshot=initial,
        final_snapshot=_snap(neighbor, regions=regions),
        settled_snapshot=_snap(neighbor, regions=regions),
    )
    assert neighbor_fail["success"] is False
    assert neighbor_fail["checks"]["no_unintended_other_movement"] is False


def test_slip_stress_requires_physical_failure_and_matching_reported_outcome():
    cube = _obj(
        "cube_0", "cube", "red", [0.40, 0.0, 0.285], {"kind": "box", "size": [0.05, 0.05, 0.05]}
    )
    initial = _snap([cube])
    final = _snap([cube])
    case = {
        "family": "grasp_slip_stress",
        "evaluation": {
            "selectors": {"target": {"category": "cube", "color": "red"}},
            "assigned_effort_n": 0.2,
        },
    }
    result = evaluate_episode(
        case,
        initial_snapshot=initial,
        final_snapshot=final,
        settled_snapshot=final,
        sample_trace=[_snap([cube])],
        skill_results=[{"outcome": "GRASP_SLIP", "success": False}],
    )
    assert result["success"] is True
    assert result["metrics"]["detected_slip"] is True
    assert result["checks"]["genuine_physical_slip"] is True
    # Claiming success with no physical lift is a mismatch.
    mismatch = evaluate_episode(
        case,
        initial_snapshot=initial,
        final_snapshot=final,
        settled_snapshot=final,
        sample_trace=[_snap([cube])],
        skill_results=[{"outcome": "SUCCESS", "success": True}],
    )
    assert mismatch["success"] is False
    assert mismatch["checks"]["autonomous_skill_detected_slip"] is False
    # Physically lifting the object while reporting slip is also inconsistent.
    lifted = copy.deepcopy(cube)
    lifted["pose"]["position_m"][2] += 0.10
    lifted_fail = evaluate_episode(
        case,
        initial_snapshot=initial,
        final_snapshot=_snap([lifted]),
        settled_snapshot=_snap([lifted]),
        sample_trace=[_snap([lifted])],
        skill_results=[{"outcome": "GRASP_SLIP", "success": False}],
    )
    assert lifted_fail["success"] is False
    assert lifted_fail["checks"]["genuine_physical_slip"] is False


def test_evaluator_rejects_reset_generation_mismatch_and_bad_selection():
    objects, regions = _container_scene()
    initial = _snap(objects, regions=regions, gen=1)
    final = _snap(_container_final(objects), regions=regions, gen=2)
    case = {
        "family": "container_pick_place",
        "evaluation": {
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            }
        },
    }
    result = evaluate_episode(
        case,
        initial_snapshot=initial,
        final_snapshot=final,
        settled_snapshot=final,
        sample_trace=_trace_for(objects, "cube_0", 0.43),
    )
    assert result["success"] is False
    assert result["checks"]["reset_generation_consistent"] is False
    with pytest.raises(EvaluationError):
        select_ground_truth_object(initial, {"category": "cube", "color": "purple"})
    region = select_ground_truth_region(
        _snap(
            [],
            regions=[
                {
                    "name": "push_region",
                    "center_m": [0.5, 0.0, 0.26],
                    "size_m": [0.1, 0.1],
                    "color_name": "green",
                }
            ],
        ),
        {"color": "green"},
    )
    assert region["name"] == "push_region"
