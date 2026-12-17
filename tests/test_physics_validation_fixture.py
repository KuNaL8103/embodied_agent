"""Headless tests for the isolated contact-physics validation fixture."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/validation"))

from controlled_grasp_fixture import (  # noqa: E402
    FIXTURE_DISCLOSURE,
    DirectGraspFixture,
    FixtureThresholds,
)

pytestmark = pytest.mark.sim


def test_fixture_thresholds_frozen_and_meaningful():
    thresholds = FixtureThresholds.load(ROOT / "config")
    assert thresholds.min_actual_lift_m >= 0.08
    assert thresholds.min_actual_lift_m < thresholds.lift_height_m
    assert thresholds.hold_duration_s >= 0.5
    assert thresholds.max_relative_displacement_m <= 0.03
    assert thresholds.min_contact_force_sum_n > 0.1
    assert thresholds.max_final_arm_error_rad <= 0.05
    assert thresholds.require_nominal_safety is True
    assert thresholds.require_goal_success is True


@pytest.mark.parametrize("category,seed", [("cube", 1001), ("cylinder", 1001)])
def test_controlled_fixture_physically_lifts_objects(category, seed):
    fixture = DirectGraspFixture(config_dir=ROOT / "config")
    result = fixture.run_episode(category, seed)
    assert result["fixture_disclosure"] == FIXTURE_DISCLOSURE
    assert "not autonomous" in result["fixture_disclosure"]
    assert result["success"] is True, result.get("failure_reasons")
    assert result["lift_height_m"] >= fixture.thresholds.min_actual_lift_m
    assert result["relative_displacement_m"] <= fixture.thresholds.max_relative_displacement_m
    assert result["contact"]["gripper_object_contact_count"] >= 1
    assert (
        result["contact"]["gripper_object_contact_force_sum_n"]
        >= fixture.thresholds.min_contact_force_sum_n
    )
    assert result["safety"]["initial_state"] == "NOMINAL"
    assert result["safety"]["final_state"] == "NOMINAL"
    assert result["safety"]["faults_seen"] == []
    assert result["phases"]["arm_pre_grasp"]["status"] == "SUCCEEDED"
    assert result["phases"]["arm_approach"]["status"] == "SUCCEEDED"
    assert result["phases"]["arm_lift"]["status"] == "SUCCEEDED"
    assert result["phases"]["gripper_close"]["status"] in ("stalled", "reached")
    assert result["phases"]["gripper_close"]["stalled"] is True or (
        result["phases"]["gripper_close"]["position_m"] <= 0.052
    )
    assert result["reset_after_episode"]["success"] is True
    assert result["ik"]["pre"]["success"] is True
    assert result["ik"]["grasp"]["success"] is True
    assert result["ik"]["lift"]["success"] is True
