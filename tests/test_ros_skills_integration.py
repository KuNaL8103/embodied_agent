"""ROS 2 integration tests for the /skills/execute skill server node."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

pytestmark = [pytest.mark.integration, pytest.mark.mock]


@pytest.fixture()
def harness_factory():
    from skills_ros_test_utils import SkillsRosHarness

    created: list[SkillsRosHarness] = []

    def make(**kwargs):
        instance = SkillsRosHarness(**kwargs)
        created.append(instance)
        instance.start()
        return instance

    yield make
    for instance in created:
        instance.stop()


def test_skill_server_rejects_unknown_invalid_and_executes_motion(harness_factory):
    harness = harness_factory()
    unknown, _ = harness.execute(harness.make_goal("fly_to_moon"), timeout_s=10.0)
    assert unknown is not None
    assert unknown.success is False
    assert unknown.outcome == "UNKNOWN_SKILL"
    assert unknown.skill_name == "fly_to_moon"

    malformed, _ = harness.execute(
        harness.make_goal("move_home", parameters_json="{not-json"), timeout_s=10.0
    )
    assert malformed is not None
    assert malformed.success is False
    assert malformed.outcome == "INVALID_PARAMETERS"
    assert "parameters_json" in malformed.message

    validation_failure, _ = harness.execute(
        harness.make_goal("reach", parameters={"target_pose": {"position_m": [0.5]}}),
        timeout_s=10.0,
    )
    assert validation_failure is not None
    assert validation_failure.outcome == "INVALID_PARAMETERS"

    feedback: list = []
    home, _ = harness.execute(
        harness.make_goal("move_home", timeout_s=30.0),
        feedback=feedback,
        timeout_s=40.0,
    )
    assert home is not None
    assert home.success is True, home.message
    assert home.outcome == "SUCCESS"
    assert home.skill_name == "move_home"
    assert home.scene_version == 1
    assert home.reset_generation == 0
    holding = json.loads(home.holding_state_json)
    assert holding["state"] == "EMPTY"
    effects = json.loads(home.effects_json)
    assert "robot_at_home" in effects["verified"]
    timings = json.loads(home.stage_timings_json)
    assert "plan_to_home_pose" in timings

    feedback.clear()
    moved, _ = harness.execute(
        harness.make_goal("move_to_perception_pose", timeout_s=30.0),
        feedback=feedback,
        timeout_s=40.0,
    )
    assert moved is not None
    assert moved.success is True, moved.message
    assert moved.outcome == "SUCCESS"
    details = json.loads(moved.details_json)
    verification = details.get("verification", {})
    assert verification.get("max_joint_error_rad", 1.0) < 0.03
    effects = json.loads(moved.effects_json)
    assert "robot_at_perception_pose" in effects["verified"]
    assert any(feedback_item.feedback.phase for feedback_item in feedback)
    # The fake scene service was used for the session without privileged interfaces.
    assert harness.scene_service_calls >= 2
    scene_services = {
        name for name, _ in harness.node.get_service_names_and_types() if name.startswith("/scene/")
    }
    assert "/scene/get_graph" in scene_services
    assert not any("/sim_eval" in name or "/eval/" in name for name in scene_services)


def test_skill_server_busy_cancellation_timeout_and_recovery(harness_factory):
    harness = harness_factory()
    # Ensure a nominal home state first.
    warmup, _ = harness.execute(harness.make_goal("move_home", timeout_s=30.0), timeout_s=40.0)
    assert warmup is not None and warmup.success, warmup.message if warmup else "no result"

    # Busy: hold the first goal in the scene service while a second arrives.
    harness.set_scene_delay(1.2)
    harness.scene_service_entered.clear()
    feedback: list = []
    first_handle, first_future = harness.start_goal(
        harness.make_goal("move_home", timeout_s=30.0), feedback=feedback
    )
    assert first_handle is not None
    harness.wait_until(lambda: harness.scene_service_entered.is_set(), 5.0, "first scene call")
    busy, _ = harness.execute(harness.make_goal("move_home", timeout_s=10.0), timeout_s=15.0)
    assert busy is not None
    assert busy.success is False
    assert busy.outcome == "BUSY"
    first_result = harness.wait_result(first_future, timeout_s=40.0)
    assert first_result.success is True, first_result.message

    # Cancellation while the active skill waits for scene access.
    harness.set_scene_delay(1.5)
    harness.scene_service_entered.clear()
    cancel_feedback: list = []
    cancel_handle, cancel_future = harness.start_goal(
        harness.make_goal("move_to_perception_pose", timeout_s=30.0),
        feedback=cancel_feedback,
    )
    assert cancel_handle is not None
    harness.wait_until(lambda: harness.scene_service_entered.is_set(), 5.0, "cancel scene call")
    cancel_send = cancel_handle.cancel_goal_async()
    harness.wait_until(lambda: cancel_send.done(), 5.0, "cancel goal response")
    cancelled = harness.wait_result(cancel_future, timeout_s=20.0)
    assert cancelled is not None
    assert cancelled.success is False
    assert cancelled.outcome == "CANCELLED"
    assert "cancel" in cancelled.message.lower()

    # After cancellation the lock is released and a new request succeeds.
    harness.set_scene_delay(0.0)
    recovered, _ = harness.execute(harness.make_goal("move_home", timeout_s=30.0), timeout_s=40.0)
    assert recovered is not None and recovered.success, recovered.message if recovered else "none"

    # Deadline timeout in the skill core after scene setup.
    timed_out, _ = harness.execute(
        harness.make_goal("move_to_perception_pose", timeout_s=0.000001),
        timeout_s=15.0,
    )
    assert timed_out is not None
    assert timed_out.success is False
    assert timed_out.outcome == "TIMEOUT"

    # A stale explicit scene version guard rejects deterministically.
    stale, _ = harness.execute(
        harness.make_goal("move_home", expected_scene_version=9999, timeout_s=10.0),
        timeout_s=15.0,
    )
    assert stale is not None
    assert stale.success is False
    assert stale.outcome == "STALE_SCENE"
    assert "9999" in stale.message
    assert time.monotonic() > 0.0
