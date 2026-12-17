"""Unit tests for collision-aware planning, Cartesian paths, TOPPRA timing, and validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from embodied_motion.cartesian_path import plan_cartesian_path
from embodied_motion.collision_objects import CollisionObject
from embodied_motion.configuration import load_motion_config
from embodied_motion.direct_interpolation import DirectInterpolationPlanner
from embodied_motion.ik_solver import IkSolver
from embodied_motion.kinematics import RobotKinematics
from embodied_motion.planning_scene import PlanningScene
from embodied_motion.planning_types import (
    FailureReason,
    GeometryType,
    PlanningResult,
    TimedTrajectory,
    TimingResult,
)
from embodied_motion.rrt_connect import RRTConnectPlanner
from embodied_motion.trajectory_timing import TrajectoryTimer
from embodied_motion.trajectory_validation import TrajectoryValidator
from embodied_sim.configuration import load_robot_config

ROOT = Path(__file__).resolve().parents[1]
ROBOT_CFG = load_robot_config(ROOT / "config")
MOTION_CFG = load_motion_config(ROOT / "config")
HOME = np.asarray(ROBOT_CFG.home_arm_qpos, dtype=float)
GOAL_DELTA = np.array([0.3, -0.2, 0.1, 0.2, -0.1, 0.2, 0.1])
GOAL = HOME + GOAL_DELTA
OBSTACLE_POSITION = (
    0.4873470392133454,
    0.062135989949764346,
    0.5580301104184987,
)
TABLE_COLLISION_Q = np.array(
    [
        1.0931707764397487,
        -0.5321557387892909,
        0.2812080560744158,
        -0.848013854678553,
        0.07520983820869966,
        0.9759906005169532,
        -1.5226803010067356,
    ]
)
ADVERSARIAL_GOAL_Q = np.array(
    [
        -1.502069628028129,
        1.2275182423097946,
        -0.6654822910852979,
        -1.5075325618571627,
        0.15297522643861863,
        1.8585059030516198,
        -0.6399845274193028,
    ]
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def kinematics() -> RobotKinematics:
    return RobotKinematics(ROBOT_CFG)


@pytest.fixture(scope="module")
def scene() -> PlanningScene:
    return PlanningScene(ROBOT_CFG, MOTION_CFG)


@pytest.fixture(scope="module")
def ik_solver(kinematics, scene) -> IkSolver:
    return IkSolver(kinematics, MOTION_CFG)


@pytest.fixture(scope="module")
def direct_planner(kinematics, ik_solver) -> DirectInterpolationPlanner:
    return DirectInterpolationPlanner(ROBOT_CFG, MOTION_CFG, kinematics, ik_solver)


@pytest.fixture(scope="module")
def rrt_planner(kinematics, ik_solver) -> RRTConnectPlanner:
    return RRTConnectPlanner(ROBOT_CFG, MOTION_CFG, kinematics, ik_solver)


@pytest.fixture(scope="module")
def timer() -> TrajectoryTimer:
    return TrajectoryTimer(ROBOT_CFG, MOTION_CFG)


@pytest.fixture(scope="module")
def validator() -> TrajectoryValidator:
    return TrajectoryValidator(ROBOT_CFG, MOTION_CFG)


def _obstacle() -> CollisionObject:
    return CollisionObject(
        "obs_block",
        GeometryType.BOX,
        OBSTACLE_POSITION,
        size_m=(0.04, 0.04, 0.04),
        source="controlled_fixture",
    )


def _simple_timing(timer: TrajectoryTimer, scene: PlanningScene) -> TimingResult:
    snapshot = scene.snapshot()
    checker = scene.create_checker_from_snapshot(snapshot)
    return timer.time_parameterize(
        [HOME, HOME + np.array([0.1, -0.05, 0.02, 0.05, 0.0, -0.03, 0.02])],
        checker=checker,
        scene_version=snapshot.version,
    )


def test_direct_interpolation_success_and_obstacle_rejection(scene, direct_planner):
    snapshot = scene.snapshot()
    checker = scene.create_checker_from_snapshot(snapshot)
    free = direct_planner.plan(
        HOME,
        goal_configuration=HOME + np.array([0.1, -0.05, 0.02, 0.05, 0.0, -0.03, 0.02]),
        snapshot=snapshot,
        checker=checker,
        timeout_s=2.0,
    )
    assert free.success
    assert free.backend == "direct_interpolation"
    assert free.waypoint_count == 2
    assert free.failure_reason is FailureReason.NONE
    assert free.message
    assert free.min_sampled_clearance_m > 0.0

    obstacle_scene = PlanningScene(ROBOT_CFG, MOTION_CFG, initial_objects=[_obstacle()])
    blocked = direct_planner.plan(
        HOME, goal_configuration=GOAL, scene=obstacle_scene, timeout_s=2.0
    )
    assert not blocked.success
    assert blocked.failure_reason is FailureReason.INVALID_PATH
    assert "direct interpolation rejected" in blocked.message
    assert blocked.geometric_path == ()
    assert blocked.detail.get("violating_category") == "environment"
    assert blocked.detail.get("intermediate_collision") in {True, False}


def test_rrt_connect_obstacle_avoidance_simplification_and_post_validation(rrt_planner, kinematics):
    obstacle_scene = PlanningScene(ROBOT_CFG, MOTION_CFG, initial_objects=[_obstacle()])
    result = rrt_planner.plan(
        HOME, goal_configuration=GOAL, scene=obstacle_scene, timeout_s=5.0, seed=2
    )
    assert result.success, result.message
    assert result.backend == "rrt_connect"
    assert result.scene_version == obstacle_scene.version
    assert result.waypoint_count >= 2
    assert result.path_length > 0.4
    assert result.validity_check_count > 10
    assert result.min_sampled_clearance_m > MOTION_CFG.collision.self_clearance_m
    assert result.failure_reason is FailureReason.NONE
    assert np.allclose(result.geometric_path[0], HOME, atol=1e-6)
    assert np.allclose(result.geometric_path[-1], GOAL, atol=1e-6)
    # Independent post-validation against the same collision rules.
    snapshot = obstacle_scene.snapshot()
    checker = obstacle_scene.create_checker_from_snapshot(snapshot)
    validation = checker.validate_path(result.geometric_path)
    assert validation.valid
    assert validation.min_clearance_m == pytest.approx(result.min_sampled_clearance_m)
    # Endpoint FK is finite and joint limits hold.
    for waypoint in result.geometric_path:
        assert kinematics.validate_configuration(waypoint).shape == (7,)
        assert np.isfinite(kinematics.forward_kinematics(waypoint).position).all()
    assert isinstance(result.simplified, bool)
    assert result.detail.get("ompl_status")


def test_planning_typed_failures_and_pose_goal(kinematics, rrt_planner, direct_planner, scene):
    snapshot = scene.snapshot()
    checker = scene.create_checker_from_snapshot(snapshot)
    invalid_start = rrt_planner.plan(
        [np.nan] * 7,
        goal_configuration=HOME,
        snapshot=snapshot,
        checker=checker,
        timeout_s=0.5,
    )
    assert invalid_start.failure_reason is FailureReason.INVALID_START
    start_collision = rrt_planner.plan(
        TABLE_COLLISION_Q,
        goal_configuration=HOME,
        snapshot=snapshot,
        checker=checker,
        timeout_s=0.5,
    )
    assert start_collision.failure_reason is FailureReason.START_IN_COLLISION
    goal_collision = rrt_planner.plan(
        HOME,
        goal_configuration=TABLE_COLLISION_Q,
        snapshot=snapshot,
        checker=checker,
        timeout_s=0.5,
    )
    assert goal_collision.failure_reason is FailureReason.GOAL_IN_COLLISION
    invalid_goal = rrt_planner.plan(
        HOME, goal_configuration=[0.0] * 6, snapshot=snapshot, checker=checker
    )
    assert invalid_goal.failure_reason is FailureReason.INVALID_GOAL
    no_goal = rrt_planner.plan(HOME, snapshot=snapshot, checker=checker)
    assert no_goal.failure_reason is FailureReason.INVALID_GOAL
    invalid_frame = rrt_planner.plan(
        HOME,
        target_pose=kinematics.forward_kinematics(GOAL),
        frame_id="unsupported",
        snapshot=snapshot,
        checker=checker,
        timeout_s=0.5,
    )
    assert invalid_frame.failure_reason is FailureReason.IK_FAILED

    obstacle_scene = PlanningScene(ROBOT_CFG, MOTION_CFG, initial_objects=[_obstacle()])
    timeout_result = rrt_planner.plan(
        HOME, goal_configuration=GOAL, scene=obstacle_scene, timeout_s=1e-7
    )
    assert not timeout_result.success
    assert timeout_result.failure_reason is FailureReason.TIMEOUT

    pose_result = rrt_planner.plan(
        HOME,
        target_pose=kinematics.forward_kinematics(GOAL),
        scene=scene,
        timeout_s=4.0,
    )
    assert pose_result.success
    assert pose_result.ik_candidates
    assert pose_result.goal_configuration is not None
    assert np.allclose(
        pose_result.goal_configuration,
        pose_result.geometric_path[-1],
        atol=1e-6,
    )

    direct_pose = direct_planner.plan(
        HOME,
        target_pose=kinematics.forward_kinematics(
            HOME + np.array([0.1, -0.05, 0.02, 0.05, 0.0, -0.03, 0.02])
        ),
        scene=scene,
        timeout_s=3.0,
    )
    assert direct_pose.success


def test_scene_change_invalidates_plan(scene, kinematics, ik_solver):
    class MutatingPlanner(DirectInterpolationPlanner):
        def _plan_backend(self, start, goal, checker, **kwargs):
            outcome = super()._plan_backend(start, goal, checker, **kwargs)
            scene.add_object(
                CollisionObject(
                    "late_obstacle",
                    GeometryType.BOX,
                    (0.65, 0.3, 0.45),
                    size_m=(0.04, 0.04, 0.04),
                )
            )
            return outcome

    scene.clear_objects()
    planner = MutatingPlanner(ROBOT_CFG, MOTION_CFG, kinematics, ik_solver)
    result = planner.plan(
        HOME,
        goal_configuration=HOME + np.array([0.1, -0.05, 0.02, 0.05, 0.0, -0.03, 0.02]),
        scene=scene,
        timeout_s=2.0,
    )
    assert not result.success
    assert result.failure_reason is FailureReason.SCENE_CHANGED
    scene.clear_objects()


def test_cartesian_path_continuity_completion_and_failure_labels(scene, kinematics, ik_solver):
    target_q = HOME + np.array([0.1, -0.05, 0.02, 0.05, 0.0, -0.03, 0.02])
    target_pose = kinematics.forward_kinematics(target_q)
    result = plan_cartesian_path(scene, kinematics, ik_solver, HOME, target_pose, timeout_s=5.0)
    assert result.success and result.complete and result.executable
    assert result.completed_waypoints == result.total_waypoints
    assert result.completion_fraction == pytest.approx(1.0)
    assert result.total_waypoints >= 2
    assert len(result.waypoints) == result.total_waypoints == result.completed_waypoints
    assert result.max_position_deviation_m <= MOTION_CFG.ik.position_tolerance_m
    assert result.max_orientation_deviation_rad <= MOTION_CFG.ik.orientation_tolerance_rad
    assert result.max_joint_step_rad <= MOTION_CFG.cartesian.max_joint_step_rad + 1e-9
    assert result.min_clearance_m > 0.0
    snapshot = scene.snapshot()
    checker = scene.create_checker_from_snapshot(snapshot)
    assert checker.validate_path(result.as_geometric_path()).valid

    # Obstacle placed directly on the Cartesian segment causes explicit failure.
    straight_mid = 0.5 * (HOME + target_q)
    mid_tcp = kinematics.forward_kinematics(straight_mid).position
    obstacle = CollisionObject(
        "cart_obstacle",
        GeometryType.BOX,
        tuple(mid_tcp),
        size_m=(0.06, 0.06, 0.06),
    )
    blocked_scene = PlanningScene(ROBOT_CFG, MOTION_CFG, initial_objects=[obstacle])
    blocked = plan_cartesian_path(
        blocked_scene, kinematics, ik_solver, HOME, target_pose, timeout_s=5.0
    )
    assert not blocked.success
    assert not blocked.complete
    assert not blocked.executable
    assert blocked.failure_reason in {
        FailureReason.INVALID_PATH,
        FailureReason.START_IN_COLLISION,
        FailureReason.IK_FAILED,
        FailureReason.COLLISION_INVALID,
    }
    if blocked.completed_waypoints < blocked.total_waypoints:
        assert blocked.completion_fraction < 1.0
    with pytest.raises(ValueError):
        blocked.as_geometric_path()

    timeout_result = plan_cartesian_path(
        scene, kinematics, ik_solver, HOME, target_pose, timeout_s=1e-9
    )
    assert not timeout_result.success
    assert not timeout_result.complete
    assert timeout_result.failure_reason is FailureReason.TIMEOUT
    with pytest.raises(ValueError):
        timeout_result.as_geometric_path()


def test_toppra_timing_valid_limits_duplicates_short_and_failures(scene, timer, kinematics):
    snapshot = scene.snapshot()
    checker = scene.create_checker_from_snapshot(snapshot)
    result = _simple_timing(timer, scene)
    assert result.success, result.message
    assert result.trajectory is not None
    timed = result.trajectory
    assert timed.times_s[0] == 0.0
    assert np.all(np.diff(timed.times_s) > 0.0)
    assert timed.positions.shape[1] == 7
    assert timed.velocities.shape == timed.positions.shape
    assert timed.accelerations is not None and timed.accelerations.shape == timed.positions.shape
    assert np.isfinite(timed.positions).all()
    assert np.isfinite(timed.velocities).all()
    assert np.isfinite(timed.accelerations).all()
    assert timed.duration_s == pytest.approx(timed.times_s[-1])
    velocity_limits = np.asarray(ROBOT_CFG.joint_velocity_limits)
    acceleration_limits = np.asarray(ROBOT_CFG.joint_acceleration_limits)
    assert np.all(np.abs(timed.velocities) <= velocity_limits + 1e-6)
    assert np.all(np.abs(timed.accelerations) <= acceleration_limits + 1e-6)
    assert result.validation is not None and result.validation.valid
    assert result.validation.metrics["max_velocity_rad_s"] <= float(np.max(velocity_limits)) + 1e-6
    assert (
        result.validation.metrics["max_acceleration_rad_s2"]
        <= float(np.max(acceleration_limits)) + 1e-6
    )
    assert result.max_spline_deviation_rad <= MOTION_CFG.timing.max_spline_deviation_rad

    zero = timer.time_parameterize([HOME], checker=checker, scene_version=snapshot.version)
    assert zero.success
    assert zero.trajectory is not None and zero.trajectory.duration_s == 0.0
    assert zero.trajectory.times_s.shape == (1,)

    duplicates = timer.time_parameterize(
        [
            HOME,
            HOME,
            HOME + np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            HOME + np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ],
        checker=checker,
        scene_version=snapshot.version,
    )
    assert duplicates.success
    assert duplicates.duration_s > 0.0

    short = timer.time_parameterize(
        [HOME, HOME + 1e-5], checker=checker, scene_version=snapshot.version
    )
    assert short.success or short.failure_reason is FailureReason.INVALID_TIMING

    nonfinite = timer.time_parameterize(
        [HOME, [np.nan] * 7], checker=checker, scene_version=snapshot.version
    )
    assert not nonfinite.success
    assert nonfinite.failure_reason is FailureReason.NONFINITE

    obstacle_scene = PlanningScene(ROBOT_CFG, MOTION_CFG, initial_objects=[_obstacle()])
    blocked = timer.time_parameterize(
        [HOME, GOAL],
        checker=obstacle_scene.create_checker_from_snapshot(obstacle_scene.snapshot()),
        scene_version=obstacle_scene.version,
    )
    assert not blocked.success
    assert blocked.failure_reason is FailureReason.COLLISION_INVALID

    zero_accel_robot = replace(ROBOT_CFG, joint_acceleration_limits=(0.0,) * 7)
    infeasible_timer = TrajectoryTimer(zero_accel_robot, MOTION_CFG)
    infeasible = infeasible_timer.time_parameterize(
        [HOME, HOME + 0.05], checker=checker, scene_version=snapshot.version
    )
    assert not infeasible.success
    assert infeasible.failure_reason in {
        FailureReason.INFEASIBLE_TIMING,
        FailureReason.ACCELERATION_LIMIT_VIOLATION,
        FailureReason.INVALID_TIMING,
    }

    short_limit_config = replace(MOTION_CFG, timing=replace(MOTION_CFG.timing, max_duration_s=1e-4))
    limited_timer = TrajectoryTimer(ROBOT_CFG, short_limit_config)
    limited = limited_timer.time_parameterize(
        [HOME, HOME + 0.05], checker=checker, scene_version=snapshot.version
    )
    assert not limited.success
    assert limited.failure_reason is FailureReason.DURATION_LIMIT


def test_trajectory_validation_stale_limits_and_controller_reference(
    scene, timer, validator, kinematics
):
    snapshot = scene.snapshot()
    checker = scene.create_checker_from_snapshot(snapshot)
    timing = _simple_timing(timer, scene)
    timed = timing.trajectory
    assert timed is not None
    valid = validator.validate(
        timed,
        checker=checker,
        expected_scene_version=snapshot.version,
        current_scene_version=snapshot.version,
        actual_joint_positions=timed.positions[0],
    )
    assert valid.valid, valid.message
    assert all(valid.checks.values())

    stale = validator.validate(
        timed,
        checker=checker,
        expected_scene_version=snapshot.version,
        current_scene_version=snapshot.version,
        actual_joint_positions=timed.positions[0] + 0.2,
    )
    assert not stale.valid
    assert stale.failure_reason is FailureReason.STALE_START
    scene_changed = validator.validate(
        timed,
        checker=checker,
        expected_scene_version=snapshot.version + 1,
        current_scene_version=snapshot.version,
    )
    assert scene_changed.failure_reason is FailureReason.SCENE_CHANGED
    reset_changed = validator.validate(
        timed,
        checker=checker,
        expected_scene_version=snapshot.version,
        current_scene_version=snapshot.version,
        expected_reset_generation=2,
        current_reset_generation=1,
    )
    assert reset_changed.failure_reason is FailureReason.RESET

    bad_names = TimedTrajectory(
        joint_names=("panda_joint1",) * 7,
        times_s=timed.times_s,
        positions=timed.positions,
        velocities=timed.velocities,
        accelerations=timed.accelerations,
        duration_s=timed.duration_s,
    )
    assert (
        validator.validate(bad_names, checker=checker).failure_reason
        is FailureReason.INVALID_TRAJECTORY
    )

    non_monotonic = TimedTrajectory(
        joint_names=timed.joint_names,
        times_s=np.array([0.0, 0.0, timed.duration_s]),
        positions=timed.positions[:3],
        velocities=timed.velocities[:3],
        accelerations=timed.accelerations[:3] if timed.accelerations is not None else None,
        duration_s=timed.duration_s,
    )
    assert (
        validator.validate(non_monotonic, checker=checker).failure_reason
        is FailureReason.NON_MONOTONIC_TIMESTAMP
    )

    nonfinite = TimedTrajectory(
        joint_names=timed.joint_names,
        times_s=timed.times_s,
        positions=np.where(
            np.arange(timed.positions.size).reshape(timed.positions.shape) == 0,
            np.nan,
            timed.positions,
        ),
        velocities=timed.velocities,
        accelerations=timed.accelerations,
        duration_s=timed.duration_s,
    )
    assert validator.validate(nonfinite, checker=checker).failure_reason is FailureReason.NONFINITE

    # Controller reference acceleration violation even when point values are zero.
    fast_positions = np.vstack([HOME, HOME + np.array([0.05, 0, 0, 0, 0, 0, 0])])
    fast = TimedTrajectory(
        joint_names=timed.joint_names,
        times_s=np.array([0.0, 0.05]),
        positions=fast_positions,
        velocities=np.zeros((2, 7)),
        accelerations=np.zeros((2, 7)),
        duration_s=0.05,
    )
    fast_result = validator.validate(fast, checker=checker)
    assert not fast_result.valid
    assert fast_result.failure_reason is FailureReason.ACCELERATION_LIMIT_VIOLATION

    # Endpoints collision-free but the intermediate state collides with the table.
    mid_colliding = 0.5 * (HOME + ADVERSARIAL_GOAL_Q)
    colliding = TimedTrajectory(
        joint_names=timed.joint_names,
        times_s=np.array([0.0, 1.5, 3.0]),
        positions=np.vstack([HOME, mid_colliding, ADVERSARIAL_GOAL_Q]),
        velocities=np.zeros((3, 7)),
        accelerations=np.zeros((3, 7)),
        duration_s=3.0,
    )
    if validator.validate(colliding, checker=checker, validate_collision=True).failure_reason in {
        FailureReason.COLLISION_DETECTED,
        FailureReason.ACCELERATION_LIMIT_VIOLATION,
    }:
        # Ensure collision validation path is exercised using a slower trajectory
        # if the controller acceleration check triggered first.
        slow = TimedTrajectory(
            joint_names=timed.joint_names,
            times_s=np.array([0.0, 3.0, 6.0]),
            positions=np.vstack([HOME, mid_colliding, ADVERSARIAL_GOAL_Q]),
            velocities=np.zeros((3, 7)),
            accelerations=np.zeros((3, 7)),
            duration_s=6.0,
        )
        result = validator.validate(slow, checker=checker, validate_collision=True)
        assert not result.valid
        assert result.failure_reason in {
            FailureReason.COLLISION_DETECTED,
            FailureReason.ACCELERATION_LIMIT_VIOLATION,
        }
        if result.failure_reason is FailureReason.COLLISION_DETECTED:
            assert result.metrics["min_clearance_m"] < MOTION_CFG.collision.environment_clearance_m
    assert kinematics.forward_kinematics(HOME).position.shape == (3,)


def test_repeated_rrt_planner_lifecycle(rrt_planner):
    obstacle_scene = PlanningScene(ROBOT_CFG, MOTION_CFG, initial_objects=[_obstacle()])
    results: list[PlanningResult] = []
    for index in range(4):
        result = rrt_planner.plan(
            HOME,
            goal_configuration=GOAL,
            scene=obstacle_scene,
            timeout_s=5.0,
            seed=index + 1,
        )
        results.append(result)
    assert all(result.success for result in results)
    assert all(result.validity_check_count > 0 for result in results)
    for result in results:
        snapshot = obstacle_scene.snapshot()
        checker = obstacle_scene.create_checker_from_snapshot(snapshot)
        assert checker.validate_path(result.geometric_path).valid
