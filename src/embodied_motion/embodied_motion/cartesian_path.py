"""Collision-aware Cartesian straight-line path generation with sequential IK."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .configuration import CartesianConfig, MotionConfig
from .ik_solver import IkSolver
from .kinematics import KinematicsError, RobotKinematics
from .planning_scene import PlanningScene
from .planning_types import (
    CartesianPathResult,
    FailureReason,
    Pose,
    orientation_error_rad,
)


def _interpolate_orientation(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
    relative = start.T @ end
    rotvec = Rotation.from_matrix(relative).as_rotvec()
    return start @ Rotation.from_rotvec(rotvec * fraction).as_matrix()


def plan_cartesian_path(
    scene: PlanningScene,
    kinematics: RobotKinematics,
    ik_solver: IkSolver,
    start_configuration: Any,
    target_pose: Pose,
    *,
    frame_id: str | None = None,
    translation_step_m: float | None = None,
    orientation_step_rad: float | None = None,
    max_joint_step_rad: float | None = None,
    timeout_s: float | None = None,
    gripper_width_m: float | None = None,
) -> CartesianPathResult:
    """Generate a continuous collision-checked TCP straight-line joint path."""
    started = time.perf_counter()
    motion_cfg: MotionConfig = scene.motion_cfg
    cfg: CartesianConfig = motion_cfg.cartesian
    step_pos = cfg.translation_step_m if translation_step_m is None else float(translation_step_m)
    step_ori = (
        cfg.orientation_step_rad if orientation_step_rad is None else float(orientation_step_rad)
    )
    max_joint = cfg.max_joint_step_rad if max_joint_step_rad is None else float(max_joint_step_rad)
    timeout = cfg.timeout_s if timeout_s is None else float(timeout_s)
    width = scene.gripper_width_m if gripper_width_m is None else float(gripper_width_m)
    snapshot = scene.snapshot()
    version = snapshot.version

    def failure_result(
        reason: FailureReason,
        message: str,
        *,
        waypoints: list[np.ndarray],
        total: int,
        max_pos_dev: float = 0.0,
        max_ori_dev: float = 0.0,
        max_step: float = 0.0,
        min_clearance: float = 0.0,
        failed_index: int | None = None,
    ) -> CartesianPathResult:
        completed = len(waypoints)
        fraction = (
            1.0
            if total <= 1 and completed >= 1
            else (max(0.0, float(completed - 1) / float(total - 1)) if total > 1 else 0.0)
        )
        return CartesianPathResult(
            success=False,
            complete=False,
            executable=False,
            waypoints=tuple(np.asarray(q, dtype=float).copy() for q in waypoints),
            completed_waypoints=int(completed),
            total_waypoints=int(total),
            completion_fraction=float(fraction),
            max_position_deviation_m=float(max_pos_dev),
            max_orientation_deviation_rad=float(max_ori_dev),
            max_joint_step_rad=float(max_step),
            failure_reason=reason,
            message=message,
            planning_time_s=float(time.perf_counter() - started),
            scene_version=int(version),
            min_clearance_m=float(min_clearance),
            failed_waypoint_index=failed_index,
        )

    if not isinstance(target_pose, Pose):
        return failure_result(
            FailureReason.INVALID_POSE,
            "target_pose must be a Pose",
            waypoints=[],
            total=0,
        )
    for name, value, positive in (
        ("translation_step_m", step_pos, True),
        ("orientation_step_rad", step_ori, True),
        ("max_joint_step_rad", max_joint, True),
        ("timeout_s", timeout, True),
    ):
        if not math.isfinite(value) or (positive and value <= 0.0):
            return failure_result(
                FailureReason.INVALID_INPUT,
                f"{name} must be finite and positive",
                waypoints=[],
                total=0,
            )
    frame = frame_id or motion_cfg.robot_base_frame
    if frame not in motion_cfg.supported_pose_frames:
        return failure_result(
            FailureReason.INVALID_FRAME,
            f"unsupported frame {frame!r}",
            waypoints=[],
            total=0,
        )
    try:
        start_q = kinematics.validate_configuration(
            start_configuration, reason=FailureReason.INVALID_START
        )
    except KinematicsError as exc:
        return failure_result(exc.reason, str(exc), waypoints=[], total=0)
    checker = scene.create_checker_from_snapshot(snapshot)
    start_check = checker.check_state(start_q, gripper_width_m=width)
    if not start_check.valid:
        return failure_result(
            FailureReason.START_IN_COLLISION,
            f"start configuration is in collision: {start_check.violating_pair}",
            waypoints=[],
            total=0,
            min_clearance=start_check.min_clearance_m,
        )
    start_pose = kinematics.forward_kinematics(start_q, gripper_width_m=width)
    start_rotation = start_pose.rotation_matrix()
    target_rotation = target_pose.rotation_matrix()
    position_distance = float(np.linalg.norm(target_pose.position - start_pose.position))
    orientation_distance = orientation_error_rad(start_rotation, target_rotation)
    steps = max(
        1,
        int(math.ceil(position_distance / step_pos)),
        int(math.ceil(orientation_distance / step_ori)),
    )
    total_waypoints = steps + 1
    if position_distance <= 1e-12 and orientation_distance <= 1e-12:
        steps = 0
        total_waypoints = 1
    waypoints: list[np.ndarray] = [start_q.copy()]
    max_pos_dev = 0.0
    max_ori_dev = 0.0
    max_step_seen = 0.0
    min_clearance = start_check.min_clearance_m
    deadline = time.monotonic() + timeout
    previous = start_q.copy()
    for index in range(1, steps + 1):
        if time.monotonic() >= deadline:
            return failure_result(
                FailureReason.TIMEOUT,
                f"Cartesian path planning timed out at waypoint {index}/{steps}",
                waypoints=waypoints,
                total=total_waypoints,
                max_pos_dev=max_pos_dev,
                max_ori_dev=max_ori_dev,
                max_step=max_step_seen,
                min_clearance=min_clearance,
                failed_index=index,
            )
        if scene.version != version:
            return failure_result(
                FailureReason.SCENE_CHANGED,
                "planning scene changed while generating Cartesian path",
                waypoints=waypoints,
                total=total_waypoints,
                max_pos_dev=max_pos_dev,
                max_ori_dev=max_ori_dev,
                max_step=max_step_seen,
                min_clearance=min_clearance,
                failed_index=index,
            )
        fraction = float(index) / float(steps)
        desired_position = start_pose.position + fraction * (
            target_pose.position - start_pose.position
        )
        desired_rotation = _interpolate_orientation(start_rotation, target_rotation, fraction)
        desired_pose = Pose.from_matrix(desired_position, desired_rotation)
        remaining = max(0.001, deadline - time.monotonic())
        ik_result = ik_solver.solve(
            desired_pose,
            previous,
            frame_id=frame,
            timeout_s=min(remaining, motion_cfg.ik.timeout_s),
            checker=checker,
            gripper_width_m=width,
        )
        if not ik_result.success or ik_result.solution is None:
            return failure_result(
                FailureReason.IK_FAILED,
                f"sequential IK failed at waypoint {index}/{steps}: {ik_result.message}",
                waypoints=waypoints,
                total=total_waypoints,
                max_pos_dev=max_pos_dev,
                max_ori_dev=max_ori_dev,
                max_step=max_step_seen,
                min_clearance=min_clearance,
                failed_index=index,
            )
        solution = np.asarray(ik_result.solution, dtype=float)
        if not np.isfinite(solution).all():
            return failure_result(
                FailureReason.NONFINITE,
                f"non-finite IK solution at waypoint {index}",
                waypoints=waypoints,
                total=total_waypoints,
                max_pos_dev=max_pos_dev,
                max_ori_dev=max_ori_dev,
                max_step=max_step_seen,
                min_clearance=min_clearance,
                failed_index=index,
            )
        try:
            kinematics.validate_configuration(solution)
        except KinematicsError as exc:
            return failure_result(
                exc.reason,
                f"joint-limit violation at waypoint {index}: {exc}",
                waypoints=waypoints,
                total=total_waypoints,
                max_pos_dev=max_pos_dev,
                max_ori_dev=max_ori_dev,
                max_step=max_step_seen,
                min_clearance=min_clearance,
                failed_index=index,
            )
        step_size = float(np.max(np.abs(solution - previous)))
        if step_size > max_joint + 1e-9:
            return failure_result(
                FailureReason.JOINT_DISCONTINUITY,
                f"joint discontinuity {step_size:.4f} rad exceeds limit "
                f"{max_joint:.4f} rad at waypoint {index}",
                waypoints=waypoints,
                total=total_waypoints,
                max_pos_dev=max_pos_dev,
                max_ori_dev=max_ori_dev,
                max_step=max(max_step_seen, step_size),
                min_clearance=min_clearance,
                failed_index=index,
            )
        motion_result = checker.check_motion(previous, solution, gripper_width_m=width)
        if not motion_result.valid:
            return failure_result(
                FailureReason.INVALID_PATH,
                f"collision on Cartesian segment {index}: {motion_result.message}",
                waypoints=waypoints,
                total=total_waypoints,
                max_pos_dev=max_pos_dev,
                max_ori_dev=max_ori_dev,
                max_step=max(max_step_seen, step_size),
                min_clearance=min(min_clearance, motion_result.min_clearance_m),
                failed_index=index,
            )
        achieved = kinematics.forward_kinematics(solution, gripper_width_m=width)
        pos_dev, ori_dev = kinematics.pose_error(achieved, desired_pose)
        max_pos_dev = max(max_pos_dev, pos_dev)
        max_ori_dev = max(max_ori_dev, ori_dev)
        max_step_seen = max(max_step_seen, step_size)
        min_clearance = min(min_clearance, motion_result.min_clearance_m)
        waypoints.append(solution.copy())
        previous = solution
    if scene.version != version:
        return failure_result(
            FailureReason.SCENE_CHANGED,
            "planning scene changed during Cartesian path generation",
            waypoints=waypoints,
            total=total_waypoints,
            max_pos_dev=max_pos_dev,
            max_ori_dev=max_ori_dev,
            max_step=max_step_seen,
            min_clearance=min_clearance,
        )
    return CartesianPathResult(
        success=True,
        complete=True,
        executable=True,
        waypoints=tuple(w.copy() for w in waypoints),
        completed_waypoints=len(waypoints),
        total_waypoints=int(total_waypoints),
        completion_fraction=1.0,
        max_position_deviation_m=float(max_pos_dev),
        max_orientation_deviation_rad=float(max_ori_dev),
        max_joint_step_rad=float(max_step_seen),
        failure_reason=FailureReason.NONE,
        message=(
            f"Cartesian path complete: {len(waypoints)}/{total_waypoints} waypoints, "
            f"max residual {max_pos_dev * 1000:.3f} mm / {max_ori_dev:.5f} rad"
        ),
        planning_time_s=float(time.perf_counter() - started),
        scene_version=int(version),
        min_clearance_m=float(min_clearance),
    )
