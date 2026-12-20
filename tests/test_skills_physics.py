"""Controlled physical integration tests for manipulation skill cores."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts/validation") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/validation"))

from skills_physics_fixture import (  # noqa: E402
    FIXTURE_DISCLOSURE,
    ControlledEpisode,
    fixture_object_id_for_node,
    gt_object_pose,
    start_controlled_episode,
)

pytestmark = pytest.mark.sim


def _run_skill(
    episode: ControlledEpisode, name: str, params: dict[str, Any], timeout_s: float = 180.0
):
    from embodied_skills.context import CancelToken
    from embodied_skills.registry import SKILLS
    from embodied_skills.skill_base import SkillGuards

    return SKILLS[name].run(
        params,
        episode.context,
        guards=SkillGuards(),
        cancel=CancelToken(),
        timeout_s=timeout_s,
    )


def test_controlled_pick_and_place_into_container_physically_succeeds():
    episode = start_controlled_episode("basic_pick_place", 1011)
    assert "not autonomous perception-driven manipulation" in FIXTURE_DISCLOSURE
    cube = episode.find_object_id(label="cube", color="red")
    container = episode.find_object_id(label="container", color="blue")
    assert cube is not None and container is not None
    cube_sid = fixture_object_id_for_node(episode, cube)
    initial = gt_object_pose(episode, cube_sid)
    pick = _run_skill(
        episode,
        "pick",
        {"target_object_id": cube, "visual_verification": True, "close_max_effort_n": 2.0},
    )
    assert pick.success, pick.message
    assert pick.outcome.value == "SUCCESS"
    assert episode.holding.state.value == "VERIFIED_HELD"
    lifted = gt_object_pose(episode, cube_sid)
    assert lifted[2] - initial[2] >= 0.08
    place = _run_skill(
        episode,
        "place",
        {
            "held_object_id": cube,
            "destination": {"kind": "container", "container_object_id": container},
            "settle_time_s": 0.5,
        },
    )
    assert place.success, place.message
    assert place.outcome.value == "SUCCESS"
    assert episode.holding.state.value == "RELEASED"
    assert "inside" in str(place.effects)
    final = gt_object_pose(episode, cube_sid)
    container_node = episode.session.get_known_node(container)
    assert container_node is not None
    assert abs(final[0] - container_node.position_m[0]) < 0.08
    assert abs(final[1] - container_node.position_m[1]) < 0.08
    assert final[2] > initial[2] + 0.002
    safety = episode.transport.safety_state()
    assert safety.state == "NOMINAL"
    assert not safety.estop_engaged
    assert not safety.active_faults


def test_controlled_three_block_stack_and_push_region_physically_succeed():
    episode = start_controlled_episode("stacking", 1050)
    red = episode.find_object_id(label="cube", color="red")
    green = episode.find_object_id(label="cube", color="green")
    yellow = episode.find_object_id(label="cube", color="yellow")
    assert red is not None and green is not None and yellow is not None
    red_sid = fixture_object_id_for_node(episode, red)
    yellow_sid = fixture_object_id_for_node(episode, yellow)
    green_initial = gt_object_pose(episode, fixture_object_id_for_node(episode, green))
    for cube, support in ((red, green), (yellow, red)):
        pick = _run_skill(
            episode,
            "pick",
            {"target_object_id": cube, "visual_verification": True, "close_max_effort_n": 2.0},
        )
        assert pick.success, pick.message
        stack = _run_skill(
            episode,
            "stack",
            {"held_object_id": cube, "support_object_id": support, "settle_time_s": 0.5},
        )
        assert stack.success, stack.message
        assert "on_top_of" in str(stack.effects)
        assert "supported_by" in str(stack.effects)
        retreat_sync = stack.details["retreat"]["plan"]["sync"]
        assert retreat_sync["allowed_contact_target_id"] == cube
        assert set(retreat_sync["allowed_contact_target_ids"]) == {cube, support}
    red_final = gt_object_pose(episode, red_sid)
    yellow_final = gt_object_pose(episode, yellow_sid)
    assert red_final[2] > green_initial[2] + 0.035
    assert yellow_final[2] > red_final[2] + 0.035
    assert episode.holding.state.value == "RELEASED"
    assert episode.transport.safety_state().state == "NOMINAL"

    pushing = start_controlled_episode("pushing", 1045)
    cube = pushing.find_object_id(label="cube", color="yellow")
    region = pushing.find_region_id()
    assert cube is not None and region is not None
    cube_sid = fixture_object_id_for_node(pushing, cube)
    before = np.asarray(gt_object_pose(pushing, cube_sid), dtype=float)
    pushed = _run_skill(
        pushing,
        "push",
        {"target_object_id": cube, "destination_object_id": region},
    )
    assert pushed.success, pushed.message
    assert pushed.outcome.value == "SUCCESS"
    after = np.asarray(gt_object_pose(pushing, cube_sid), dtype=float)
    assert float(np.linalg.norm(after[:2] - before[:2])) > 0.02
    assert abs(float(after[2] - before[2])) < 0.02
    assert "in_region" in str(pushed.effects)
    assert pushing.transport.safety_state().state == "NOMINAL"


def test_controlled_slip_stress_detects_genuine_physical_non_lift():
    episode = start_controlled_episode("basic_pick_place", 1011)
    cube = episode.find_object_id(label="cube", color="red")
    assert cube is not None
    cube_sid = fixture_object_id_for_node(episode, cube)
    initial = gt_object_pose(episode, cube_sid)
    result = _run_skill(
        episode,
        "pick",
        {
            "target_object_id": cube,
            "visual_verification": True,
            "close_max_effort_n": 0.2,
        },
    )
    assert not result.success
    assert result.outcome.value == "GRASP_SLIP"
    final = gt_object_pose(episode, cube_sid)
    assert final[2] - initial[2] < 0.03
    assert episode.holding.state.value in ("LOST", "UNCERTAIN")
    assert episode.transport.safety_state().state == "NOMINAL"
    assert math.isfinite(final[0] + final[1] + final[2])


def test_controlled_smooth_cylinder_grasp_holds_without_creep_slip():
    episode = start_controlled_episode("basic_pick_place", 1033)
    assert int(episode.world.model.opt.noslip_iterations) >= 1
    cylinder = episode.find_object_id(label="cylinder", color="blue")
    assert cylinder is not None
    cylinder_sid = fixture_object_id_for_node(episode, cylinder)
    pick = _run_skill(
        episode,
        "pick",
        {"target_object_id": cylinder, "visual_verification": False},
    )
    assert pick.success, pick.message
    assert pick.outcome.value == "SUCCESS"
    width_after_pick = episode.world.gripper_width_m()
    center_after_pick = gt_object_pose(episode, cylinder_sid)
    for _ in range(1500):
        episode.world.control_step()
    width_after_hold = episode.world.gripper_width_m()
    center_after_hold = gt_object_pose(episode, cylinder_sid)
    assert abs(width_after_hold - width_after_pick) < 0.004
    assert abs(center_after_hold[2] - center_after_pick[2]) < 0.015
    assert episode.transport.safety_state().state == "NOMINAL"
    assert not episode.transport.safety_state().active_faults
