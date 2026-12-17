"""Unit tests for trajectory validation, controllers, safety, and conversions."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from embodied_sim.configuration import load_robot_config
from embodied_sim.contact_monitor import (
    CATEGORY_GRIPPER_OBJECT,
    CATEGORY_OBJECT_OBJECT,
    CATEGORY_OBJECT_SUPPORT,
    CATEGORY_ROBOT_OBJECT,
    CATEGORY_ROBOT_STATIC,
    CATEGORY_ROBOT_TABLE,
    CATEGORY_SELF,
    GRIPPER,
    INTERACTIVE_OBJECT,
    MOVABLE,
    ROBOT,
    STATIC_ENV,
    TABLE,
    classify_pair,
)
from embodied_sim.gripper_controller import (
    GripperCommandRequest,
    GripperController,
    ctrl_to_width,
    width_to_ctrl,
    width_to_normalized,
)
from embodied_sim.safety import DEGRADED, ESTOP, NOMINAL, SafetyManager
from embodied_sim.trajectory_controller import (
    ERROR_GOAL_TOLERANCE_VIOLATED,
    ERROR_INVALID_GOAL,
    ERROR_INVALID_JOINTS,
    ERROR_OLD_HEADER_TIMESTAMP,
    ERROR_PATH_TOLERANCE_VIOLATED,
    ERROR_SUCCESSFUL,
    ArmTrajectoryController,
    TrajectoryError,
    TrajectoryPoint,
    build_arm_trajectory,
    map_joint_names,
    validate_tolerance_joints,
)
from embodied_sim.transforms import (
    BODY_TO_OPTICAL_QUAT_XYZW,
    BODY_TO_OPTICAL_ROTATION,
    camera_link_rotation_from_mujoco_camera,
    look_at_xyaxes,
    matrix_to_quat_xyzw,
    normalize_quat_xyzw,
    quat_from_yaw,
    quat_mul_wxyz,
    quat_wxyz_to_matrix,
    quat_wxyz_to_xyzw,
    relative_transform,
    rotation_world_from_mujoco_camera,
)

ROOT = Path(__file__).resolve().parents[1]
ROBOT_CFG = load_robot_config(ROOT / "config")
HOME = np.asarray(ROBOT_CFG.home_arm_qpos, dtype=float)
NAMES = list(ROBOT_CFG.ros_joint_names)

pytestmark = pytest.mark.unit


def test_joint_name_mapping_rejects_unknown_duplicate_and_missing():
    assert map_joint_names(ROBOT_CFG, NAMES) == list(range(7))
    reordered = [NAMES[i] for i in [6, 5, 4, 3, 2, 1, 0]]
    assert map_joint_names(ROBOT_CFG, reordered) == [6, 5, 4, 3, 2, 1, 0]
    with pytest.raises(TrajectoryError) as exc:
        map_joint_names(ROBOT_CFG, ["bad_joint"] + NAMES[1:])
    assert exc.value.code == ERROR_INVALID_JOINTS
    with pytest.raises(TrajectoryError) as exc:
        map_joint_names(ROBOT_CFG, [NAMES[0]] + NAMES[:-1])
    assert exc.value.code == ERROR_INVALID_JOINTS
    with pytest.raises(TrajectoryError) as exc:
        map_joint_names(ROBOT_CFG, NAMES[:-1])
    assert exc.value.code == ERROR_INVALID_JOINTS


def test_tolerance_validation_and_defaults():
    default = validate_tolerance_joints(ROBOT_CFG, None, 0.05, context="goal_tolerance")
    assert np.allclose(default, 0.05)
    parsed = validate_tolerance_joints(
        ROBOT_CFG, [(NAMES[0], 0.02), (NAMES[3], 0.0)], 0.05, context="goal_tolerance"
    )
    assert parsed[0] == 0.02 and parsed[3] == 0.05
    with pytest.raises(TrajectoryError) as exc:
        validate_tolerance_joints(ROBOT_CFG, [("bad", 0.1)], 0.05, context="goal")
    assert exc.value.code == ERROR_INVALID_JOINTS
    with pytest.raises(TrajectoryError) as exc:
        validate_tolerance_joints(
            ROBOT_CFG, [(NAMES[0], 0.1), (NAMES[0], 0.2)], 0.05, context="goal"
        )
    assert exc.value.code == ERROR_INVALID_JOINTS
    with pytest.raises(TrajectoryError) as exc:
        validate_tolerance_joints(ROBOT_CFG, [(NAMES[0], -0.1)], 0.05, context="goal")
    assert exc.value.code == ERROR_INVALID_GOAL


def test_valid_trajectory_validation_and_sampling():
    target = HOME + np.array([0.2, -0.1, 0.05, 0.15, 0.0, 0.1, -0.1])
    trajectory = build_arm_trajectory(
        ROBOT_CFG,
        NAMES,
        [TrajectoryPoint(tuple(float(v) for v in target), 1.0)],
        HOME,
    )
    assert trajectory.duration_s == pytest.approx(1.0)
    start, start_vel = trajectory.sample(0.0)
    assert np.allclose(start, HOME) and np.allclose(start_vel, 0.0)
    end, end_vel = trajectory.sample(1.0)
    assert np.allclose(end, target) and np.allclose(end_vel, 0.0)
    mid, mid_vel = trajectory.sample(0.5)
    assert np.allclose(mid, 0.5 * (HOME + target), atol=0.05)
    assert np.all(np.isfinite(mid_vel))
    assert np.allclose(trajectory.peak_velocity(), 1.5 * np.abs(target - HOME))
    assert np.allclose(trajectory.peak_acceleration(), 6.0 * np.abs(target - HOME))
    # Reordered joint names are mapped to canonical order.
    reordered = [NAMES[i] for i in [2, 0, 1, 3, 4, 5, 6]]
    reordered_positions = [float(target[NAMES.index(name)]) for name in reordered]
    traj2 = build_arm_trajectory(
        ROBOT_CFG,
        reordered,
        [TrajectoryPoint(tuple(reordered_positions), 1.0)],
        HOME,
    )
    assert np.allclose(traj2.final_positions, target)


@pytest.mark.parametrize(
    ("points", "code", "match"),
    [
        ([], ERROR_INVALID_GOAL, "no points"),
        (
            [TrajectoryPoint(tuple(np.full(7, np.nan)), 1.0)],
            ERROR_INVALID_GOAL,
            "non-finite",
        ),
        (
            [TrajectoryPoint(tuple(HOME), -0.1)],
            ERROR_INVALID_GOAL,
            "negative timestamp",
        ),
        (
            [
                TrajectoryPoint(tuple(HOME + 0.1), 1.0),
                TrajectoryPoint(tuple(HOME + 0.2), 1.0),
            ],
            ERROR_INVALID_GOAL,
            "strictly increasing",
        ),
        (
            [TrajectoryPoint((0.0, 0.0, 0.0, 3.5, 0.0, 0.0, 0.0), 1.0)],
            ERROR_INVALID_GOAL,
            "non-finite|position limits",
        ),
        (
            [TrajectoryPoint(tuple(HOME + np.array([0.0, 0, 0, 2.0, 0, 0, 0])), 1.0)],
            ERROR_INVALID_GOAL,
            "position limits",
        ),
        (
            [TrajectoryPoint(tuple(HOME + 0.5), 0.05)],
            ERROR_INVALID_GOAL,
            "velocity limit",
        ),
        (
            [TrajectoryPoint(tuple(HOME + 0.1), 0.1)],
            ERROR_INVALID_GOAL,
            "acceleration limit",
        ),
        (
            [TrajectoryPoint(tuple(HOME + 0.1), 35.0)],
            ERROR_INVALID_GOAL,
            "execution timeout",
        ),
        (
            [TrajectoryPoint(tuple(HOME + 0.5), 0.0)],
            ERROR_INVALID_GOAL,
            "differs from current state",
        ),
    ],
)
def test_invalid_trajectories_rejected(points, code, match):
    with pytest.raises(TrajectoryError) as excinfo:
        build_arm_trajectory(ROBOT_CFG, NAMES, points, HOME)
    assert excinfo.value.code == code
    import re

    assert re.search(match, excinfo.value.message)


def test_invalid_dimensions_and_old_header_timestamp_rejected():
    with pytest.raises(TrajectoryError) as exc:
        build_arm_trajectory(
            ROBOT_CFG,
            NAMES,
            [TrajectoryPoint((0.0,) * 6, 1.0)],
            HOME,
        )
    assert exc.value.code == ERROR_INVALID_GOAL
    with pytest.raises(TrajectoryError) as exc:
        build_arm_trajectory(
            ROBOT_CFG,
            NAMES,
            [TrajectoryPoint(tuple(HOME), 1.0)],
            HOME,
            header_timestamp_s=1.0,
            current_sim_time_s=10.0,
        )
    assert exc.value.code == ERROR_OLD_HEADER_TIMESTAMP
    with pytest.raises(TrajectoryError) as exc:
        build_arm_trajectory(
            ROBOT_CFG,
            NAMES,
            [TrajectoryPoint(tuple(HOME), 1.0)],
            HOME,
            header_timestamp_s=20.0,
            current_sim_time_s=10.0,
        )
    assert exc.value.code == ERROR_OLD_HEADER_TIMESTAMP


def test_arm_controller_requires_actual_tracking_not_elapsed_time():
    controller = ArmTrajectoryController(ROBOT_CFG)
    target = HOME + np.array([0.15, 0, 0, 0, 0, 0, 0])
    trajectory = build_arm_trajectory(
        ROBOT_CFG,
        NAMES,
        [TrajectoryPoint(tuple(float(v) for v in target), 0.5)],
        HOME,
    )
    controller.start_goal(
        "g1",
        trajectory,
        0.0,
        HOME,
        path_tolerance=np.full(7, 10.0),
        goal_tolerance=np.full(7, 0.05),
        goal_time_tolerance_s=0.2,
        execution_timeout_s=2.0,
    )
    outcome = None
    now = 0.0
    for _ in range(100):
        now += 0.01
        output = controller.control_step(now, 0.01, HOME, np.zeros(7))
        if output.outcome is not None:
            outcome = output.outcome
            break
    assert outcome is not None
    assert outcome.status == "GOAL_TOLERANCE_VIOLATED"
    assert outcome.error_code == ERROR_GOAL_TOLERANCE_VIOLATED

    # Now follow the desired positions exactly and require success.
    controller2 = ArmTrajectoryController(ROBOT_CFG)
    controller2.start_goal(
        "g2",
        trajectory,
        0.0,
        HOME,
        path_tolerance=np.full(7, 10.0),
        goal_tolerance=np.full(7, 0.05),
        goal_time_tolerance_s=0.2,
        execution_timeout_s=2.0,
    )
    outcome2 = None
    now = 0.0
    desired = HOME.copy()
    for _ in range(100):
        now += 0.01
        desired, velocity = trajectory.sample(now)
        output = controller2.control_step(now, 0.01, desired, velocity)
        if output.outcome is not None:
            outcome2 = output.outcome
            break
    assert outcome2 is not None
    assert outcome2.status == "SUCCEEDED"
    assert outcome2.error_code == ERROR_SUCCESSFUL
    assert outcome2.metrics is not None and outcome2.metrics.final_error_rad <= 0.05


def test_arm_controller_path_violation_cancel_and_estop():
    target = HOME + np.array([0.2, 0, 0, 0, 0, 0, 0])
    trajectory = build_arm_trajectory(
        ROBOT_CFG,
        NAMES,
        [TrajectoryPoint(tuple(float(v) for v in target), 1.0)],
        HOME,
    )
    controller = ArmTrajectoryController(ROBOT_CFG)
    controller.start_goal(
        "g",
        trajectory,
        0.0,
        HOME,
        path_tolerance=np.full(7, 0.01),
        goal_tolerance=np.full(7, 0.05),
        goal_time_tolerance_s=0.2,
        execution_timeout_s=2.0,
    )
    output = controller.control_step(0.5, 0.01, HOME, np.zeros(7))
    assert output.outcome is not None
    assert output.outcome.status == "PATH_TOLERANCE_VIOLATED"
    assert output.outcome.error_code == ERROR_PATH_TOLERANCE_VIOLATED

    controller.start_goal(
        "g-cancel",
        trajectory,
        0.0,
        HOME,
        path_tolerance=np.full(7, 10.0),
        goal_tolerance=np.full(7, 0.05),
        goal_time_tolerance_s=0.2,
        execution_timeout_s=2.0,
    )
    assert controller.request_cancel("g-cancel")
    output = controller.control_step(0.1, 0.01, HOME, np.zeros(7))
    assert output.outcome is not None and output.outcome.status == "CANCELED"

    controller.start_goal(
        "g-estop",
        trajectory,
        0.0,
        HOME,
        path_tolerance=np.full(7, 10.0),
        goal_tolerance=np.full(7, 0.05),
        goal_time_tolerance_s=0.2,
        execution_timeout_s=2.0,
    )
    controller.request_estop_stop()
    output = controller.control_step(0.1, 0.01, HOME, np.zeros(7))
    assert output.outcome is not None and output.outcome.status == "ESTOP"
    assert output.desired_positions.tolist() == pytest.approx(HOME.tolist())


def test_gripper_width_mapping_conventions():
    assert width_to_normalized(0.0, ROBOT_CFG) == 0.0
    assert width_to_normalized(0.08, ROBOT_CFG) == 1.0
    assert width_to_normalized(0.04, ROBOT_CFG) == 0.5
    assert width_to_ctrl(0.0, ROBOT_CFG) == 0.0
    assert width_to_ctrl(0.08, ROBOT_CFG) == 255.0
    assert width_to_ctrl(0.04, ROBOT_CFG) == pytest.approx(127.5)
    assert ctrl_to_width(width_to_ctrl(0.03, ROBOT_CFG), ROBOT_CFG) == pytest.approx(0.03)
    assert width_to_ctrl(-1.0, ROBOT_CFG) == 0.0
    assert width_to_ctrl(1.0, ROBOT_CFG) == 255.0


def _make_gripper_controller():
    return GripperController(
        ROBOT_CFG,
        actuator_stiffness_n_per_m=100.0,
        actuator_damping_n_s_per_m=10.0,
        actuator_gain=0.01568627451,
    )


def test_gripper_controller_reached_stall_timeout_and_effort_limit():
    controller = _make_gripper_controller()
    request = GripperCommandRequest("g1", 0.05, 0.0, 3.0)
    controller.start_goal(request, 0.0, 0.08)
    width = 0.08
    outcome = None
    for step in range(400):
        width = max(0.05, width - 0.001)
        if abs(width - 0.05) < 1e-9:
            width = 0.0495  # outside tolerance 0.003? 0.0005 is inside
            width = 0.0495
        now = step * 0.01
        output = controller.control_step(
            now, 0.01, np.array([width / 2, width / 2]), np.array([-0.05, -0.05]), 0.0
        )
        if output.outcome is not None:
            outcome = output.outcome
            break
    assert outcome is not None and outcome.status == "reached"
    assert outcome.reached_goal is True and outcome.stalled is False

    controller = _make_gripper_controller()
    controller.start_goal(GripperCommandRequest("g2", 0.0, 0.0, 3.0), 0.0, 0.05)
    outcome = None
    for step in range(400):
        now = step * 0.01
        output = controller.control_step(
            now,
            0.01,
            np.array([0.025, 0.025]),
            np.zeros(2),
            -1.5,
            gripper_contact=True,
        )
        if output.outcome is not None:
            outcome = output.outcome
            break
    assert outcome is not None and outcome.status == "stalled"
    assert outcome.reached_goal is False and outcome.stalled is True
    assert outcome.contact_evidence is True

    controller = _make_gripper_controller()
    controller.start_goal(GripperCommandRequest("g3", 0.0, 0.0, 0.2), 0.0, 0.05)
    width = 0.05
    outcome = None
    for step in range(100):
        width -= 0.0005  # moving faster than stall threshold, never reaches target
        now = step * 0.01
        output = controller.control_step(
            now,
            0.01,
            np.array([width / 2, width / 2]),
            np.array([-0.025, -0.025]),
            0.0,
        )
        if output.outcome is not None:
            outcome = output.outcome
            break
    assert outcome is not None and outcome.status == "timeout"

    controller = _make_gripper_controller()
    controller.start_goal(GripperCommandRequest("g4", 0.0, 1.0, 3.0), 0.0, 0.04)
    output = controller.control_step(
        0.01,
        0.01,
        np.array([0.02, 0.02]),
        np.array([-0.02, -0.02]),
        -0.5,
    )
    force = 0.01568627451 * output.gripper_ctrl - 100.0 * 0.02 - 10.0 * (-0.02)
    assert abs(force) <= 1.05


def test_contact_pair_classification():
    assert classify_pair(ROBOT, ROBOT) == CATEGORY_SELF
    assert classify_pair(ROBOT, GRIPPER) == CATEGORY_SELF
    assert classify_pair(ROBOT, TABLE) == CATEGORY_ROBOT_TABLE
    assert classify_pair(GRIPPER, TABLE) == CATEGORY_ROBOT_TABLE
    assert classify_pair(ROBOT, STATIC_ENV) == CATEGORY_ROBOT_STATIC
    assert classify_pair(ROBOT, MOVABLE) == CATEGORY_ROBOT_OBJECT
    assert classify_pair(GRIPPER, MOVABLE) == CATEGORY_GRIPPER_OBJECT
    assert classify_pair(GRIPPER, INTERACTIVE_OBJECT) == CATEGORY_GRIPPER_OBJECT
    assert classify_pair(MOVABLE, TABLE) == CATEGORY_OBJECT_SUPPORT
    assert classify_pair(MOVABLE, INTERACTIVE_OBJECT) == CATEGORY_OBJECT_SUPPORT
    assert classify_pair(MOVABLE, MOVABLE) == CATEGORY_OBJECT_OBJECT


def test_safety_latch_transitions_and_reset_requirements():
    safety = SafetyManager()
    assert safety.state == NOMINAL and safety.motion_allowed()
    safety.update_faults({"robot_table_contact": "contact"}, sim_time_s=1.0)
    assert safety.state == DEGRADED and not safety.motion_allowed()
    ok, _ = safety.reset("clear", safe_condition=False, sim_time_s=2.0)
    assert ok is False and safety.state == DEGRADED
    safety.update_faults({}, sim_time_s=2.0)
    assert safety.state == NOMINAL
    snapshot = safety.trigger_estop("test", sim_time_s=3.0)
    assert snapshot.state == ESTOP and snapshot.estop_engaged
    safety.on_scenario_reset(4.0)
    assert safety.state == ESTOP and safety.estop_latched
    safety.update_faults({"robot_object_contact": "x"}, 4.0)
    assert safety.state == ESTOP
    ok, _ = safety.reset("explicit", safe_condition=True, sim_time_s=5.0)
    assert ok and safety.state == NOMINAL and not safety.estop_latched
    assert len(safety.events()) >= 4


def test_transform_and_camera_conventions():
    assert BODY_TO_OPTICAL_QUAT_XYZW == pytest.approx(
        normalize_quat_xyzw((-0.5, 0.5, -0.5, 0.5)), abs=1e-9
    )
    assert np.allclose(BODY_TO_OPTICAL_ROTATION @ BODY_TO_OPTICAL_ROTATION.T, np.eye(3))
    quat = quat_from_yaw(math.radians(30.0))
    matrix = quat_wxyz_to_matrix(quat)
    xyzw = quat_wxyz_to_xyzw(quat)
    assert np.allclose(matrix_to_quat_xyzw(matrix), xyzw, atol=1e-12)
    assert np.allclose(
        quat_wxyz_to_matrix(quat_mul_wxyz(quat, quat_from_yaw(0.1))),
        quat_wxyz_to_matrix(quat) @ quat_wxyz_to_matrix(quat_from_yaw(0.1)),
        atol=1e-12,
    )
    xyaxes = np.asarray(look_at_xyaxes((1.0, -0.5, 0.9), (0.45, 0.0, 0.3)))
    x_axis, y_axis = xyaxes[:3], xyaxes[3:]
    assert abs(np.linalg.norm(x_axis) - 1.0) < 1e-9
    assert abs(np.linalg.norm(y_axis) - 1.0) < 1e-9
    assert abs(float(np.dot(x_axis, y_axis))) < 1e-9
    camera_link_rot = camera_link_rotation_from_mujoco_camera(
        rotation_world_from_mujoco_camera((1.0, -0.5, 0.9), (0.45, 0.0, 0.3))
    )
    # MuJoCo camera x right/y up/z backward; camera_link x forward/y left/z up.
    rot_cam = rotation_world_from_mujoco_camera((1.0, -0.5, 0.9), (0.45, 0.0, 0.3))
    assert np.allclose(camera_link_rot[:, 0], -rot_cam[:, 2])
    assert np.allclose(camera_link_rot[:, 1], -rot_cam[:, 0])
    assert np.allclose(camera_link_rot[:, 2], rot_cam[:, 1])
    local_pos, local_rot = relative_transform(
        (1.0, 0.0, 0.0), np.eye(3), (1.0, 2.0, 0.0), np.eye(3)
    )
    assert np.allclose(local_pos, (0.0, 2.0, 0.0))
    assert np.allclose(local_rot, np.eye(3))


def test_rendering_worker_latest_frame_only_and_generation_drop(monkeypatch):
    import threading
    import time

    import embodied_sim.rendering as rendering

    started = threading.Event()
    release = threading.Event()

    class FakeRenderer:
        instances = []

        def __init__(self, model, camera_cfg, calibration, camera_id=None, *args, **kwargs):
            self.closed = False
            FakeRenderer.instances.append(self)

        def set_generation(self, generation):
            pass

        def close(self):
            self.closed = True

        def render(self, snapshot):
            started.set()
            release.wait(timeout=2.0)
            return rendering.FrameBundle(
                rgb=np.zeros((1, 1, 3), dtype=np.uint8),
                depth=np.zeros((1, 1), dtype=np.float32),
                calibration=None,
                camera_pose=None,
                stamp_sim_s=snapshot.stamp_sim_s,
                sim_time_s=snapshot.sim_time_s,
                generation=snapshot.generation,
                sequence=snapshot.sequence,
                rgb_latency_ms=1.0,
                depth_latency_ms=0.5,
                total_latency_ms=1.5,
            )

    monkeypatch.setattr(rendering, "CameraRenderer", FakeRenderer)
    generation = {"value": 0}
    received = []
    worker = rendering.RenderingWorker(
        model=None,
        camera_cfg=None,
        calibration=None,
        on_frame=received.append,
        current_generation_getter=lambda: generation["value"],
    )
    worker.start()
    base = dict(qpos=np.zeros(3), qvel=np.zeros(3), sim_time_s=0.0)
    worker.submit(rendering.RenderSnapshot(stamp_sim_s=0.0, generation=0, sequence=1, **base))
    assert started.wait(timeout=1.0)
    worker.submit(rendering.RenderSnapshot(stamp_sim_s=0.1, generation=0, sequence=2, **base))
    worker.submit(rendering.RenderSnapshot(stamp_sim_s=0.2, generation=0, sequence=3, **base))
    stats = worker.stats()
    assert stats.queue_depth == 1
    assert stats.pending is True
    assert stats.frames_dropped_superseded == 1
    release.set()
    assert worker.wait_idle(timeout_s=2.0)
    deadline = time.monotonic() + 2.0
    while len(received) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(received) == 2
    assert [frame.sequence for frame in received] == [1, 3]

    # Stale generation while rendering is dropped and never published.
    started.clear()
    release.clear()
    generation["value"] = 1
    worker.set_generation(1)
    worker.submit(rendering.RenderSnapshot(stamp_sim_s=0.3, generation=1, sequence=4, **base))
    assert started.wait(timeout=1.0)
    generation["value"] = 2
    release.set()
    assert worker.wait_idle(timeout_s=2.0)
    stats = worker.stats()
    assert stats.frames_dropped_stale_generation >= 1
    assert len(received) == 2
    worker.close()
    assert worker.stats().worker_alive is False
    assert FakeRenderer.instances and FakeRenderer.instances[0].closed


def test_velocity_aware_cubic_hermite_interpolation_and_limits():
    delta = np.array([0.2, -0.1, 0.05, 0.08, -0.04, 0.06, 0.03])
    target = HOME + delta
    end_velocity = np.array([0.15, -0.05, 0.02, 0.03, 0.0, 0.02, 0.01])
    points = [
        TrajectoryPoint(tuple(HOME), 0.0, velocities=(0.0,) * 7),
        TrajectoryPoint(tuple(target), 1.0, velocities=tuple(end_velocity)),
    ]
    trajectory = build_arm_trajectory(ROBOT_CFG, NAMES, points, HOME)
    assert np.allclose(trajectory.sample(0.0)[0], HOME)
    assert np.allclose(trajectory.sample(0.0)[1], np.zeros(7), atol=1e-9)
    end_position, end_sample_velocity = trajectory.sample(1.0)
    assert np.allclose(end_position, target)
    # The controller holds at the final point after the trajectory duration.
    assert np.allclose(end_sample_velocity, np.zeros(7))
    mid_position, mid_velocity = trajectory.sample(0.5)
    assert np.all(np.isfinite(mid_position)) and np.all(np.isfinite(mid_velocity))
    # Cubic Hermite exactly matches boundary derivatives just inside the segment.
    near_start = trajectory.segments[0].sample_full(1e-5)
    assert np.max(np.abs(near_start[1])) < 1e-3
    near_end = trajectory.segments[0].sample_full(1.0 - 1e-5)
    assert np.max(np.abs(near_end[1] - end_velocity)) < 2e-3
    # Analytic peak bounds dominate dense samples.
    dense_times = np.linspace(0.0, 1.0, 201)
    samples = [trajectory.segments[0].sample_full(float(t)) for t in dense_times]
    dense_peak_velocity = np.max(np.abs(np.asarray([s[1] for s in samples])), axis=0)
    dense_peak_acceleration = np.max(np.abs(np.asarray([s[2] for s in samples])), axis=0)
    assert np.all(dense_peak_velocity <= trajectory.peak_velocity() + 1e-6)
    assert np.all(dense_peak_acceleration <= trajectory.peak_acceleration() + 1e-3)

    # Zero-velocity points reproduce the historical smoothstep interpolation.
    smooth = build_arm_trajectory(
        ROBOT_CFG,
        NAMES,
        [TrajectoryPoint(tuple(target), 1.0)],
        HOME,
    )
    hermite_zero = build_arm_trajectory(
        ROBOT_CFG,
        NAMES,
        [
            TrajectoryPoint(tuple(HOME), 0.0, velocities=(0.0,) * 7),
            TrajectoryPoint(tuple(target), 1.0, velocities=(0.0,) * 7),
        ],
        HOME,
    )
    for sample_time in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert np.allclose(smooth.sample(sample_time)[0], hermite_zero.sample(sample_time)[0])
        assert np.allclose(smooth.sample(sample_time)[1], hermite_zero.sample(sample_time)[1])

    # Invalid velocity arrays or velocity-limit violations are rejected.
    with pytest.raises(TrajectoryError) as exc:
        build_arm_trajectory(
            ROBOT_CFG,
            NAMES,
            [TrajectoryPoint(tuple(HOME), 0.0, velocities=(0.0,) * 6)],
            HOME,
        )
    assert exc.value.code == ERROR_INVALID_GOAL
    with pytest.raises(TrajectoryError) as exc:
        build_arm_trajectory(
            ROBOT_CFG,
            NAMES,
            [TrajectoryPoint(tuple(HOME), 0.0, velocities=(float("nan"),) + (0.0,) * 6)],
            HOME,
        )
    assert exc.value.code == ERROR_INVALID_GOAL
    with pytest.raises(TrajectoryError) as exc:
        build_arm_trajectory(
            ROBOT_CFG,
            NAMES,
            [
                TrajectoryPoint(tuple(HOME), 0.0, velocities=(0.0,) * 7),
                TrajectoryPoint(tuple(target), 1.0, velocities=(5.0,) + (0.0,) * 6),
            ],
            HOME,
        )
    assert exc.value.code == ERROR_INVALID_GOAL
    assert "velocity exceeds limit" in exc.value.message
