"""Unit tests for robot kinematics, Jacobians, and Mink inverse kinematics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from embodied_motion.collision_objects import CollisionObject
from embodied_motion.configuration import load_motion_config
from embodied_motion.ik_solver import IkSolver, solve_ik
from embodied_motion.kinematics import KinematicsError, RobotKinematics
from embodied_motion.planning_scene import PlanningScene
from embodied_motion.planning_types import (
    FailureReason,
    GeometryType,
    Pose,
)
from embodied_sim.configuration import load_robot_config
from embodied_sim.scenario_generator import TABLE_CENTER, TABLE_HALF_EXTENTS

ROOT = Path(__file__).resolve().parents[1]
ROBOT_CFG = load_robot_config(ROOT / "config")
MOTION_CFG = load_motion_config(ROOT / "config")
HOME = np.asarray(ROBOT_CFG.home_arm_qpos, dtype=float)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def kinematics() -> RobotKinematics:
    return RobotKinematics(ROBOT_CFG)


@pytest.fixture(scope="module")
def ik_solver(kinematics: RobotKinematics) -> IkSolver:
    return IkSolver(kinematics, MOTION_CFG)


@pytest.fixture(scope="module")
def scene() -> PlanningScene:
    return PlanningScene(ROBOT_CFG, MOTION_CFG)


def test_motion_configuration_and_static_table_match_simulation():
    assert MOTION_CFG.table.position_m == TABLE_CENTER
    assert MOTION_CFG.table.half_extents_m == TABLE_HALF_EXTENTS
    assert MOTION_CFG.ik.position_tolerance_m == pytest.approx(0.001)
    assert MOTION_CFG.ik.orientation_tolerance_rad == pytest.approx(0.01)
    assert MOTION_CFG.timing.backend == "toppra"
    assert MOTION_CFG.timing.parametrizer == "ParametrizeConstAccel"
    assert MOTION_CFG.timing.limit_scale <= 1.0
    assert len(MOTION_CFG.supported_pose_frames) >= 3


def test_robot_kinematics_mappings_and_home_tcp(kinematics: RobotKinematics):
    summary = kinematics.summary()
    assert len(summary["arm_joint_names_ros"]) == 7
    assert summary["arm_joint_names_mjcf"] == [f"joint{i}" for i in range(1, 8)]
    assert summary["arm_joint_names_ros"] == [f"panda_joint{i}" for i in range(1, 8)]
    assert summary["arm_qpos_indices"] == [0, 1, 2, 3, 4, 5, 6]
    assert summary["arm_dof_indices"] == [0, 1, 2, 3, 4, 5, 6]
    assert summary["tcp_offset_in_hand_m"] == pytest.approx([0.0, 0.0, 0.1034])
    pose = kinematics.forward_kinematics(HOME)
    assert pose.position == pytest.approx((0.554499478, 0.0, 0.521102429), abs=1e-6)
    assert np.linalg.norm(pose.quaternion_xyzw) == pytest.approx(1.0, abs=1e-12)
    rotation = pose.rotation_matrix()
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize(
    "bad_q",
    [
        [0.0] * 6,
        [0.0] * 8,
        [np.nan, 0, 0, -1.5, 0, 1.5, 0],
        [np.inf, 0, 0, -1.5, 0, 1.5, 0],
        [0, 0, 0, 1.0, 0, 1.5, 0],
        [-3.5, 0, 0, -1.5, 0, 1.5, 0],
    ],
)
def test_forward_kinematics_rejects_invalid_joint_inputs(kinematics: RobotKinematics, bad_q):
    with pytest.raises(KinematicsError):
        kinematics.forward_kinematics(bad_q)


def test_forward_kinematics_rejects_unknown_frame(kinematics: RobotKinematics):
    with pytest.raises(KinematicsError) as exc:
        kinematics.forward_kinematics(HOME, frame="unknown_frame")
    assert exc.value.reason is FailureReason.INVALID_FRAME


def _finite_difference_jacobian(
    kinematics: RobotKinematics, q: np.ndarray, epsilon: float = 1e-7
) -> np.ndarray:
    jacobian = np.zeros((6, 7), dtype=float)
    for index in range(7):
        plus = q.copy()
        minus = q.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        pose_plus = kinematics.forward_kinematics(plus)
        pose_minus = kinematics.forward_kinematics(minus)
        jacobian[:3, index] = (pose_plus.position - pose_minus.position) / (2.0 * epsilon)
        delta_rotation = pose_plus.rotation_matrix() @ pose_minus.rotation_matrix().T
        jacobian[3:, index] = np.array(
            [
                delta_rotation[2, 1] - delta_rotation[1, 2],
                delta_rotation[0, 2] - delta_rotation[2, 0],
                delta_rotation[1, 0] - delta_rotation[0, 1],
            ]
        ) / (4.0 * epsilon)
    return jacobian


@pytest.mark.parametrize(
    "configuration",
    [
        HOME,
        HOME + np.array([0.3, -0.2, 0.1, 0.2, -0.1, 0.2, 0.1]),
        np.array([-2.88, 1.75, 2.88, -3.06, 2.88, 3.74, -2.88]),
        np.array(
            [-2.3335374, 0.05044173, -1.87621434, -0.4582987, 0.05432067, 2.08941445, 1.08566077]
        ),
        np.array([0.0, 0.0, 0.0, -0.1, 0.0, 1.57, 0.0]),
    ],
)
def test_tcp_jacobian_matches_finite_differences(kinematics: RobotKinematics, configuration):
    q = np.asarray(configuration, dtype=float)
    jacobian = kinematics.tcp_jacobian(q)
    assert jacobian.shape == (6, 7)
    assert np.isfinite(jacobian).all()
    finite_difference = _finite_difference_jacobian(kinematics, q)
    assert np.max(np.abs(jacobian - finite_difference)) < 2e-5
    # Row blocks use the documented world-frame linear/angular convention.
    assert np.linalg.norm(jacobian[:3, :]) > 0.1
    assert np.linalg.norm(jacobian[3:, :]) > 0.1


def test_jacobian_near_singularity_reports_finite_values_and_condition(
    kinematics: RobotKinematics,
):
    near_singular = np.array(
        [-2.3335374, 0.05044173, -1.87621434, -0.4582987, 0.05432067, 2.08941445, 1.08566077]
    )
    jacobian = kinematics.tcp_jacobian(near_singular)
    assert np.isfinite(jacobian).all()
    singular_values = kinematics.tcp_jacobian_singular_values(near_singular)
    assert np.all(singular_values >= 0.0)
    assert singular_values[-1] < 1e-2
    assert kinematics.jacobian_condition_number(near_singular) > 50.0
    # Extended-arm representative near singularity still has finite FK/Jacobian.
    extended = np.array([0.0, 0.0, 0.0, -0.07, 0.0, 1.57, 0.0])
    assert np.isfinite(kinematics.tcp_jacobian(extended)).all()
    assert math.isfinite(kinematics.manipulability(extended))


def test_ik_round_trips_reachable_poses_and_returns_candidates(
    kinematics: RobotKinematics, ik_solver: IkSolver, scene: PlanningScene
):
    snapshot = scene.snapshot()
    checker = scene.create_checker_from_snapshot(snapshot)
    targets = [
        HOME,
        HOME + np.array([0.20, -0.15, 0.08, 0.12, -0.08, 0.10, 0.08]),
        HOME + np.array([-0.20, 0.12, -0.06, -0.10, 0.08, -0.08, -0.06]),
        HOME + np.array([0.28, 0.0, 0.12, 0.20, 0.0, 0.18, 0.0]),
    ]
    rng = np.random.default_rng(11)
    for index, target_q in enumerate(targets):
        assert scene.check_state(target_q).valid
        target_pose = kinematics.forward_kinematics(target_q)
        seed = np.clip(
            target_q + rng.normal(0.0, 0.08, size=7),
            [pair[0] for pair in ROBOT_CFG.joint_position_limits],
            [pair[1] for pair in ROBOT_CFG.joint_position_limits],
        )
        result = ik_solver.solve(
            target_pose,
            seed,
            checker=checker,
            gripper_width_m=snapshot.gripper_width_m,
            number_of_restarts=2,
            timeout_s=1.0,
        )
        assert result.success, f"case {index}: {result.failure_reason} {result.message}"
        assert result.solution is not None
        assert result.position_error_m <= MOTION_CFG.ik.position_tolerance_m
        assert result.orientation_error_rad <= MOTION_CFG.ik.orientation_tolerance_rad
        assert result.collision_valid
        assert len(result.candidates) >= 1
        assert all(
            candidate.collision_valid
            for candidate in result.candidates
            if candidate.within_tolerance
        )
        # Independently re-evaluate recovered TCP pose through FK.
        recovered = kinematics.forward_kinematics(result.solution)
        pos_error, ori_error = kinematics.pose_error(recovered, target_pose)
        assert pos_error <= MOTION_CFG.ik.position_tolerance_m
        assert ori_error <= MOTION_CFG.ik.orientation_tolerance_rad
        limits = np.asarray(ROBOT_CFG.joint_position_limits)
        assert np.all(result.solution >= limits[:, 0] - 1e-6)
        assert np.all(result.solution <= limits[:, 1] + 1e-6)


def test_ik_functional_wrapper_matches_solver(kinematics, ik_solver, scene):
    target = kinematics.forward_kinematics(
        HOME + np.array([0.1, -0.08, 0.05, 0.08, -0.05, 0.08, 0.05])
    )
    checker = scene.create_checker_from_snapshot(scene.snapshot())
    result = solve_ik(
        target,
        HOME,
        ik_solver=ik_solver,
        checker=checker,
        number_of_restarts=1,
        timeout_s=1.0,
    )
    assert result.success
    assert result.position_error_m <= MOTION_CFG.ik.position_tolerance_m


def test_ik_rejects_invalid_inputs_and_reports_typed_failures(
    kinematics: RobotKinematics, ik_solver: IkSolver, scene: PlanningScene
):
    target = kinematics.forward_kinematics(HOME)
    with pytest.raises(ValueError):
        Pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        Pose((math.nan, 0.0, 0.0))

    frame_result = ik_solver.solve(target, HOME, frame_id="unsupported_frame")
    assert not frame_result.success
    assert frame_result.failure_reason is FailureReason.INVALID_FRAME

    bad_seed_shape = ik_solver.solve(target, [0.0] * 6)
    assert not bad_seed_shape.success
    assert bad_seed_shape.failure_reason is FailureReason.INVALID_SEED

    bad_seed_nan = ik_solver.solve(target, [math.nan] + list(HOME[1:]))
    assert not bad_seed_nan.success
    assert bad_seed_nan.failure_reason is FailureReason.INVALID_SEED

    bad_seed_limit = ik_solver.solve(target, [0.0, 0.0, 0.0, 1.0, 0.0, 1.5, 0.0])
    assert not bad_seed_limit.success
    assert bad_seed_limit.failure_reason is FailureReason.INVALID_SEED

    bad_tolerance = ik_solver.solve(target, HOME, position_tolerance_m=-1.0)
    assert not bad_tolerance.success
    assert bad_tolerance.failure_reason is FailureReason.INVALID_INPUT


def test_ik_unreachable_timeout_and_collision_invalid_cases(
    kinematics: RobotKinematics, ik_solver: IkSolver, scene: PlanningScene
):
    checker = scene.create_checker_from_snapshot(scene.snapshot())
    far_pose = Pose((5.0, 0.0, 1.0), kinematics.forward_kinematics(HOME).orientation_xyzw)
    unreachable = ik_solver.solve(
        far_pose,
        HOME,
        checker=checker,
        maximum_iterations=25,
        timeout_s=0.5,
        number_of_restarts=1,
    )
    assert not unreachable.success
    assert unreachable.failure_reason in {
        FailureReason.UNREACHABLE,
        FailureReason.ITERATION_EXHAUSTED,
        FailureReason.TIMEOUT,
    }

    timeout = ik_solver.solve(
        target_pose=kinematics.forward_kinematics(HOME), seed_configuration=HOME, timeout_s=1e-9
    )
    assert not timeout.success
    assert timeout.failure_reason is FailureReason.TIMEOUT

    goal_q = HOME + np.array([0.1, -0.05, 0.04, 0.06, -0.03, 0.05, 0.02])
    goal_pose = kinematics.forward_kinematics(goal_q)
    obstacle = CollisionObject(
        "ik_obstacle",
        GeometryType.BOX,
        goal_pose.position_m,
        size_m=(0.08, 0.08, 0.08),
        source="controlled_fixture",
    )
    blocked_scene = PlanningScene(ROBOT_CFG, MOTION_CFG, initial_objects=[obstacle])
    blocked_checker = blocked_scene.create_checker_from_snapshot(blocked_scene.snapshot())
    colliding = ik_solver.solve(
        goal_pose,
        goal_q,
        checker=blocked_checker,
        number_of_restarts=2,
        timeout_s=1.0,
    )
    assert not colliding.success
    assert colliding.failure_reason in {
        FailureReason.COLLISION_INVALID,
        FailureReason.ITERATION_EXHAUSTED,
        FailureReason.TIMEOUT,
    }
    assert colliding.solution is None
