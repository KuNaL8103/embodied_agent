"""Headless MuJoCo simulation-core tests (no ROS, no rendering)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from embodied_sim.configuration import load_robot_config
from embodied_sim.sim_world import SimWorld
from embodied_sim.trajectory_controller import (
    ERROR_INVALID_GOAL,
    ERROR_INVALID_JOINTS,
    ERROR_OLD_HEADER_TIMESTAMP,
    ERROR_SUCCESSFUL,
    TrajectoryError,
    TrajectoryPoint,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
ROBOT_CFG = load_robot_config(CONFIG_DIR)
NAMES = list(ROBOT_CFG.ros_joint_names)
HOME = np.asarray(ROBOT_CFG.home_arm_qpos, dtype=float)

pytestmark = pytest.mark.sim


@pytest.fixture
def world():
    instance = SimWorld(
        config_dir=CONFIG_DIR,
        scenario_name="basic_pick_place",
        seed=1001,
        preserve_clock=False,
    )
    yield instance
    del instance


def _run_until_arm_outcome(world: SimWorld, goal_id: str, max_ticks: int = 3000):
    for _ in range(max_ticks):
        world.control_step()
        outcome = world.arm_controller.active_outcome(goal_id)
        if outcome is not None:
            return outcome
    raise AssertionError(f"arm goal {goal_id} did not finish within {max_ticks} ticks")


def _run_until_gripper_outcome(world: SimWorld, goal_id: str, max_ticks: int = 600):
    for _ in range(max_ticks):
        world.control_step()
        outcome = world.gripper_controller.active_outcome(goal_id)
        if outcome is not None:
            return outcome
    raise AssertionError(f"gripper goal {goal_id} did not finish within {max_ticks} ticks")


def test_panda_model_loads_with_verified_mappings_and_stable_initial_state(world):
    assert world.model.nq == 30
    assert world.model.nu == 8
    assert abs(world.timestep_s - 0.002) < 1e-12
    assert world.control_period_s == 0.01
    assert world.substeps_per_control == 5
    snap = world.robot_state_snapshot()
    assert snap.joint_names[:7] == ROBOT_CFG.ros_joint_names
    assert snap.joint_names[7:] == ROBOT_CFG.ros_gripper_joints
    assert np.allclose(snap.arm_positions, HOME, atol=1e-6)
    assert np.allclose(snap.finger_positions, ROBOT_CFG.home_gripper_qpos)
    assert np.all(np.isfinite(snap.joint_positions))
    assert abs(float(np.linalg.norm(snap.tcp_quaternion_xyzw)) - 1.0) < 1e-9
    assert world.gripper_width_m() == pytest.approx(0.08)
    # Finger body separation follows the total finger displacement convention.
    left_id = world.model.body("left_finger").id
    right_id = world.model.body("right_finger").id
    separation = float(np.linalg.norm(world.data.xpos[left_id] - world.data.xpos[right_id]))
    assert separation == pytest.approx(0.08, abs=1e-3)
    diag = world.diagnostics()
    assert diag["safety"]["state"] == "NOMINAL"
    assert "cube_0" not in str(diag)
    assert "container_0" not in str(diag)


def test_thousand_physics_step_stability_and_object_support(world):
    provider = None
    from embodied_sim.privileged import GroundTruthProvider

    provider = GroundTruthProvider(world)
    initial = {
        obj["object_id"]: np.asarray(obj["pose"]["position_m"])
        for obj in provider.get_ground_truth()["objects"]
    }
    for _ in range(200):  # 200 control ticks = 1000 physics steps = 2.0 s simulation time
        info = world.control_step()
        assert info.safety.state == "NOMINAL"
        assert info.contact_summary.faults == {}
    assert world.metrics.physics_steps == 1000
    assert world.sim_time_s == pytest.approx(2.0, abs=1e-6)
    assert np.isfinite(world.data.qpos).all() and np.isfinite(world.data.qvel).all()
    assert np.isfinite(world.data.qacc).all()
    summary = world.last_contact_summary
    assert summary.counts.get("object_support_contact", 0) > 0
    assert summary.faults == {}
    final = {
        obj["object_id"]: np.asarray(obj["pose"]["position_m"])
        for obj in provider.get_ground_truth()["objects"]
    }
    for object_id, start in initial.items():
        drift = float(np.linalg.norm(final[object_id] - start))
        assert drift < 0.005, f"{object_id} drifted {drift:.4f} m at rest"
    arm_error = float(np.max(np.abs(world.robot_state_snapshot().arm_positions - HOME)))
    assert arm_error < 0.02


def test_arm_trajectory_executes_through_actuators_and_tracks(world):
    goal_id = "arm-move"
    target = HOME + np.array([0.12, 0.04, -0.03, 0.06, 0.02, -0.04, 0.03])
    world.submit_arm_goal(
        goal_id,
        NAMES,
        [TrajectoryPoint(tuple(float(v) for v in target), 0.9)],
    )
    assert world.arm_controller.active_goal_id == goal_id
    feedback_seen = False
    for _ in range(300):
        world.control_step()
        if world.arm_controller.last_desired is not None:
            feedback_seen = True
        outcome = world.arm_controller.active_outcome(goal_id)
        if outcome is not None:
            break
    else:
        raise AssertionError("arm goal did not finish")
    assert feedback_seen
    assert outcome.status == "SUCCEEDED"
    assert outcome.error_code == ERROR_SUCCESSFUL
    assert outcome.metrics is not None
    assert outcome.metrics.rmse_rad <= 0.05
    assert outcome.metrics.final_error_rad <= ROBOT_CFG.default_goal_tolerance
    assert outcome.metrics.final_error_rad == pytest.approx(
        float(np.max(np.abs(world.robot_state_snapshot().arm_positions - target))), abs=1e-3
    )
    assert outcome.metrics.duration_sim_s >= 0.9
    assert world.safety.state == "NOMINAL"


def test_invalid_arm_goals_rejected_without_starting_controller(world):
    def submit(goal_id: str, joint_names, points, **kwargs):
        return world.submit_arm_goal(goal_id, joint_names, points, **kwargs)

    with pytest.raises(TrajectoryError) as exc:
        submit("bad1", ["unknown"] + NAMES[1:], [TrajectoryPoint(tuple(HOME), 1.0)])
    assert exc.value.code == ERROR_INVALID_JOINTS
    with pytest.raises(TrajectoryError) as exc:
        submit("bad2", [NAMES[0]] + NAMES[:-1], [TrajectoryPoint(tuple(HOME), 1.0)])
    assert exc.value.code == ERROR_INVALID_JOINTS
    with pytest.raises(TrajectoryError) as exc:
        submit("bad3", NAMES, [TrajectoryPoint((np.nan,) * 7, 1.0)])
    assert exc.value.code == ERROR_INVALID_GOAL
    with pytest.raises(TrajectoryError) as exc:
        submit(
            "bad4", NAMES, [TrajectoryPoint(tuple(HOME + np.array([0, 0, 0, 0, 0, 3.0, 0])), 1.0)]
        )
    assert exc.value.code == ERROR_INVALID_GOAL
    with pytest.raises(TrajectoryError) as exc:
        submit("bad5", NAMES, [TrajectoryPoint(tuple(HOME + 0.5), 0.05)])
    assert exc.value.code == ERROR_INVALID_GOAL
    # Header stamp relative to current simulation time.
    world.run_control_ticks(500)
    with pytest.raises(TrajectoryError) as exc:
        submit(
            "bad7",
            NAMES,
            [TrajectoryPoint(tuple(HOME), 1.0)],
            header_timestamp_s=0.5,
        )
    assert exc.value.code == ERROR_OLD_HEADER_TIMESTAMP
    assert world.arm_controller.active_goal_id is None
    # Concurrent arm goal rejection policy.
    target = HOME + np.array([0.1, 0, 0, 0, 0, 0, 0])
    world.submit_arm_goal("active", NAMES, [TrajectoryPoint(tuple(float(v) for v in target), 1.0)])
    with pytest.raises(TrajectoryError) as exc:
        submit("second", NAMES, [TrajectoryPoint(tuple(float(v) for v in target), 1.0)])
    assert exc.value.code == ERROR_INVALID_GOAL
    assert "concurrent" in exc.value.message
    world.cancel_arm_goal("active")
    outcome = _run_until_arm_outcome(world, "active")
    assert outcome.status == "CANCELED"


def test_gripper_commands_and_invalid_gripper_requests(world):
    world.submit_gripper_goal("open", 0.08)
    outcome = _run_until_gripper_outcome(world, "open")
    assert outcome.reached_goal is True and outcome.status == "reached"
    world.submit_gripper_goal("half", 0.05)
    world.control_step()
    with pytest.raises(TrajectoryError) as exc:
        world.submit_gripper_goal("concurrent", 0.03)
    assert exc.value.code == ERROR_INVALID_GOAL
    assert "concurrent" in exc.value.message
    world.cancel_gripper_goal("half")
    outcome = _run_until_gripper_outcome(world, "half")
    assert outcome.status == "canceled"
    for kwargs, match in [
        ({"position_m": 0.2}, "outside supported range"),
        ({"position_m": -0.1}, "outside supported range"),
        ({"position_m": 0.04, "max_effort_n": -1.0}, "max_effort"),
        ({"position_m": 0.04, "max_effort_n": 500.0}, "exceeds actuator limit"),
        ({"position_m": float("nan")}, "finite"),
    ]:
        with pytest.raises(TrajectoryError) as exc:
            world.submit_gripper_goal("invalid", **kwargs)
        assert exc.value.code == ERROR_INVALID_GOAL
        assert match in exc.value.message
    # Limited-effort close reaches target without exceeding the force cap.
    world.submit_gripper_goal("limited-close", 0.0, max_effort_n=2.0)
    outcome = _run_until_gripper_outcome(world, "limited-close", max_ticks=600)
    assert outcome.status in ("reached", "stalled")
    assert world.gripper_width_m() <= 0.08
    # Full close on empty scene reaches zero width within tolerance.
    world.reset(preserve_clock=False)
    world.submit_gripper_goal("close", 0.0)
    outcome = _run_until_gripper_outcome(world, "close", max_ticks=600)
    assert outcome.status == "reached"
    assert outcome.reached_goal is True
    assert outcome.position_m <= ROBOT_CFG.gripper_position_tolerance + 1e-6


def test_estop_cancel_and_safety_reset_behavior(world):
    target = HOME + np.array([0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    world.reset(preserve_clock=False)
    world.submit_arm_goal("long", NAMES, [TrajectoryPoint(tuple(float(v) for v in target), 2.0)])
    world.run_control_ticks(30)
    before_q = world.robot_state_snapshot().arm_positions.copy()
    world.trigger_estop("unit test estop")
    assert world.safety.state == "ESTOP" and world.safety.estop_latched
    info = world.control_step()
    outcome = world.arm_controller.active_outcome("long")
    assert outcome is not None
    assert outcome.status == "ESTOP"
    assert outcome.error_code == ERROR_INVALID_GOAL
    assert info.safety.state == "ESTOP"
    assert world.metrics.estop_latency_s is not None
    assert world.metrics.estop_latency_s < 0.5
    world.run_control_ticks(50)
    # Holding policy keeps the arm controlled and stationary rather than uncontrolled.
    after_q = world.robot_state_snapshot().arm_positions.copy()
    velocity = world.robot_state_snapshot().arm_velocities
    assert np.isfinite(after_q).all()
    assert float(np.max(np.abs(velocity))) < 0.1
    assert float(np.linalg.norm(after_q - before_q)) < 0.2
    # New motion is rejected while latched.
    with pytest.raises(TrajectoryError) as exc:
        world.submit_arm_goal("blocked", NAMES, [TrajectoryPoint(tuple(HOME), 1.0)])
    assert exc.value.code == ERROR_INVALID_GOAL
    assert "safety state is ESTOP" in exc.value.message
    with pytest.raises(TrajectoryError):
        world.submit_gripper_goal("blocked-grip", 0.04)
    # Latch survives scenario reset.
    report = world.reset(preserve_clock=True)
    assert report["estop_latched"] is True
    assert world.safety.state == "ESTOP"
    with pytest.raises(TrajectoryError):
        world.submit_arm_goal("blocked2", NAMES, [TrajectoryPoint(tuple(HOME), 1.0)])
    world.run_control_ticks(10)
    # Explicit reset clears the latch only when stopped and safe.
    ok, message = world.reset_safety("unit explicit reset")
    assert ok is True and "NOMINAL" in message
    assert world.safety.state == "NOMINAL"
    world.submit_arm_goal(
        "after-reset", NAMES, [TrajectoryPoint(tuple(float(v) for v in target), 1.0)]
    )
    outcome = _run_until_arm_outcome(world, "after-reset")
    assert outcome.status == "SUCCEEDED"

    # Cancellation mid-motion.
    world.reset(preserve_clock=False)
    world.submit_arm_goal(
        "cancel-me", NAMES, [TrajectoryPoint(tuple(float(v) for v in target), 2.0)]
    )
    world.run_control_ticks(40)
    world.cancel_arm_goal("cancel-me")
    outcome = _run_until_arm_outcome(world, "cancel-me")
    assert outcome.status == "CANCELED"
    assert world.metrics.last_cancel_latency_s is not None
    assert world.metrics.last_cancel_latency_s < 0.5
    world.run_control_ticks(30)
    assert world.safety.state == "NOMINAL"


def test_reset_generation_clock_stale_goals_and_deterministic_reset(world):
    world.reset(preserve_clock=False)
    initial_hash = world.physical_state_hash()
    initial_scenario_hash = world.scenario_hash
    assert world.reset_generation >= 1
    world.run_control_ticks(20)
    assert world.physical_state_hash() != initial_hash
    target = HOME + np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    world.submit_arm_goal("old", NAMES, [TrajectoryPoint(tuple(float(v) for v in target), 2.0)])
    world.run_control_ticks(10)
    generation_before = world.reset_generation
    sim_time_before = world.sim_time_s
    report = world.reset(preserve_clock=True)
    assert report["reset_generation"] == generation_before + 1
    assert report["clock_preserved"] is True
    assert world.sim_time_s >= sim_time_before
    assert world.scenario_hash == initial_scenario_hash
    old_outcome = world.arm_controller.active_outcome("old")
    assert old_outcome is not None
    assert old_outcome.status == "CANCELLED_BY_RESET"
    assert world.arm_controller.active_goal_id is None
    assert world.physical_state_hash(include_time=False) == world.physical_state_hash(
        include_time=False
    )
    # Deterministic reset (non-preserved clock) restores identical physical state.
    assert world.reset(preserve_clock=False)["reset_generation"] == generation_before + 2
    assert world.sim_time_s == 0.0
    assert world.physical_state_hash() == initial_hash
    # Changing seed changes scenario identity and generation.
    report2 = world.reset(scenario_name="basic_pick_place", seed=1002, preserve_clock=False)
    assert report2["scenario_hash"] != initial_scenario_hash
    assert report2["seed"] == 1002
    assert world.scenario_hash == report2["scenario_hash"]


def test_identical_deterministic_commands_reproduce_physical_state_hash():
    def run_replay():
        sim = SimWorld(
            config_dir=CONFIG_DIR,
            scenario_name="basic_pick_place",
            seed=1001,
            preserve_clock=False,
        )
        sim.reset(scenario_name="basic_pick_place", seed=1001, preserve_clock=False)
        sim.run_control_ticks(10)
        target = HOME + np.array([0.1, 0.03, -0.02, 0.05, 0.0, -0.03, 0.02])
        sim.submit_arm_goal(
            "replay-arm",
            NAMES,
            [TrajectoryPoint(tuple(float(v) for v in target), 0.5)],
        )
        sim.submit_gripper_goal("replay-grip", 0.05)
        outcome_arm = None
        outcome_grip = None
        for _ in range(500):
            sim.control_step()
            if outcome_arm is None:
                outcome_arm = sim.arm_controller.active_outcome("replay-arm")
            if outcome_grip is None:
                outcome_grip = sim.gripper_controller.active_outcome("replay-grip")
            if outcome_arm is not None and outcome_grip is not None:
                break
        assert outcome_arm is not None and outcome_arm.status == "SUCCEEDED"
        assert outcome_grip is not None and outcome_grip.status == "reached"
        sim.run_control_ticks(20)
        return sim.physical_state_hash(), outcome_arm.metrics.as_dict()

    hash_a, metrics_a = run_replay()
    hash_b, metrics_b = run_replay()
    assert hash_a == hash_b
    assert metrics_a == metrics_b


def test_tf_hierarchy_ownership_and_quaternion_normalization(world):
    snapshot = world.tf_snapshot()
    static = snapshot["static"]
    dynamic = snapshot["dynamic"]
    children = [r["child_frame_id"] for r in static + dynamic]
    assert len(children) == len(set(children)), "TF frame ownership must be unique"
    assert set(r["child_frame_id"] for r in static) == {
        "panda_link0",
        "panda_hand_tcp",
        "table",
        "camera_color_optical_frame",
    }
    assert {
        "panda_link1",
        "panda_link2",
        "panda_link3",
        "panda_link4",
        "panda_link5",
        "panda_link6",
        "panda_link7",
        "panda_hand",
        "panda_leftfinger",
        "panda_rightfinger",
        "camera_link",
    } == set(r["child_frame_id"] for r in dynamic)
    for record in static + dynamic:
        quat = np.asarray(record["rotation_xyzw"])
        assert abs(float(np.linalg.norm(quat)) - 1.0) < 1e-9
        assert record["parent_frame_id"] != record["child_frame_id"]
    # No privileged movable-object frames are published.
    for obj in world.scenario.objects:
        assert obj.object_id not in children
    # TCP static offset is relative to panda_hand and matches the configured offset.
    tcp = next(r for r in static if r["child_frame_id"] == "panda_hand_tcp")
    assert tcp["parent_frame_id"] == "panda_hand"
    assert tcp["translation"] == pytest.approx([0.0, 0.0, 0.1034])
    camera_optical = next(r for r in static if r["child_frame_id"] == "camera_color_optical_frame")
    assert camera_optical["parent_frame_id"] == "camera_link"
    assert camera_optical["is_static"] is True
    camera_link = next(r for r in dynamic if r["child_frame_id"] == "camera_link")
    assert camera_link["parent_frame_id"] == "world"
    # Transform availability is not tied to privileged object poses.
    assert snapshot["reset_generation"] == world.reset_generation
    assert snapshot["stamp_sim_s"] == pytest.approx(world.sim_time_s)
