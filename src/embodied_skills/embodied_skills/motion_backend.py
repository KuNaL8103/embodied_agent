"""Isolated motion-planning integration for autonomous manipulation skills."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from embodied_motion.cartesian_path import plan_cartesian_path
from embodied_motion.collision_objects import (
    AllowedContactPolicy,
    CarriedObjectAttachment,
    CollisionObject,
)
from embodied_motion.configuration import load_motion_config
from embodied_motion.direct_interpolation import DirectInterpolationPlanner
from embodied_motion.ik_solver import IkSolver
from embodied_motion.kinematics import RobotKinematics
from embodied_motion.planning_scene import PlanningScene
from embodied_motion.planning_types import (
    ExecutionResult,
    ExecutionStatus,
    FailureReason,
    IkResult,
    Pose,
    TimedTrajectory,
)
from embodied_motion.rrt_connect import RRTConnectPlanner
from embodied_motion.trajectory_timing import TrajectoryTimer
from embodied_motion.trajectory_validation import TrajectoryValidator
from embodied_scene.collision import scene_graph_to_collision_objects
from embodied_scene.configuration import SceneConfig, load_scene_config
from embodied_sim.configuration import load_robot_config

from .context import CancelToken, GripperFeedback, RobotSnapshot, SafetyState
from .types import GraspCandidateModel, OutcomeCode


@dataclass
class PlannedMotion:
    success: bool
    backend: str
    message: str
    outcome: OutcomeCode = OutcomeCode.SUCCESS
    trajectory: TimedTrajectory | None = None
    planning_scene_version: int = 0
    reset_generation: int = 0
    planning_time_s: float = 0.0
    timing_time_s: float = 0.0
    duration_s: float = 0.0
    min_clearance_m: float = 0.0
    waypoint_count: int = 0
    max_speed_scale_applied: float = 1.0
    failure_reason: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "backend": self.backend,
            "message": self.message,
            "outcome": self.outcome.value,
            "planning_scene_version": int(self.planning_scene_version),
            "reset_generation": int(self.reset_generation),
            "planning_time_s": float(self.planning_time_s),
            "timing_time_s": float(self.timing_time_s),
            "duration_s": float(self.duration_s),
            "min_clearance_m": float(self.min_clearance_m),
            "waypoint_count": int(self.waypoint_count),
            "max_speed_scale_applied": float(self.max_speed_scale_applied),
            "failure_reason": self.failure_reason,
            "detail": dict(self.detail),
        }


def _scale_timed_trajectory(trajectory: TimedTrajectory, factor: float) -> TimedTrajectory:
    scale = max(1.0, float(factor))
    if scale <= 1.0 + 1e-12:
        return trajectory
    return TimedTrajectory(
        joint_names=trajectory.joint_names,
        times_s=trajectory.times_s * scale,
        positions=trajectory.positions.copy(),
        velocities=trajectory.velocities / scale,
        accelerations=(
            trajectory.accelerations / (scale * scale)
            if trajectory.accelerations is not None
            else None
        ),
        duration_s=float(trajectory.duration_s) * scale,
        metadata={**dict(trajectory.metadata), "speed_scale": scale},
    )


def outcome_from_execution(result: ExecutionResult) -> OutcomeCode:
    if result.outcome is ExecutionStatus.SUCCEEDED:
        return OutcomeCode.SUCCESS
    mapping = {
        ExecutionStatus.CANCELLED: OutcomeCode.CANCELLED,
        ExecutionStatus.ESTOPPED: OutcomeCode.ESTOPPED,
        ExecutionStatus.TIMEOUT: OutcomeCode.TIMEOUT,
        ExecutionStatus.SCENE_CHANGED: OutcomeCode.STALE_SCENE,
        ExecutionStatus.STALE_START: OutcomeCode.STALE_SCENE,
        ExecutionStatus.STATE_STALE: OutcomeCode.STALE_SCENE,
        ExecutionStatus.RESET: OutcomeCode.RESET_INVALIDATED,
        ExecutionStatus.COLLISION: OutcomeCode.COLLISION_EVENT,
        ExecutionStatus.TRACKING_ERROR: OutcomeCode.EXECUTION_FAILED,
        ExecutionStatus.INVALID_TRAJECTORY: OutcomeCode.EXECUTION_FAILED,
        ExecutionStatus.GOAL_REJECTED: OutcomeCode.EXECUTION_FAILED,
        ExecutionStatus.SERVER_UNAVAILABLE: OutcomeCode.EXECUTION_FAILED,
    }
    return mapping.get(result.outcome, OutcomeCode.EXECUTION_FAILED)


def outcome_from_failure_reason(reason: FailureReason) -> OutcomeCode:
    if reason is FailureReason.TIMEOUT:
        return OutcomeCode.TIMEOUT
    if reason in (
        FailureReason.SCENE_CHANGED,
        FailureReason.STALE_START,
        FailureReason.INVALID_SCENE,
    ):
        return OutcomeCode.STALE_SCENE
    if reason is FailureReason.RESET:
        return OutcomeCode.RESET_INVALIDATED
    if reason in (
        FailureReason.COLLISION_INVALID,
        FailureReason.COLLISION_DETECTED,
        FailureReason.START_IN_COLLISION,
        FailureReason.GOAL_IN_COLLISION,
        FailureReason.INVALID_PATH,
    ):
        return OutcomeCode.COLLISION_EVENT
    if reason in (
        FailureReason.UNREACHABLE,
        FailureReason.IK_FAILED,
        FailureReason.JOINT_LIMIT_VIOLATION,
        FailureReason.SOLVER_FAILURE,
        FailureReason.CONVERGENCE_FAILED,
        FailureReason.ITERATION_EXHAUSTED,
        FailureReason.INVALID_GOAL,
    ):
        return OutcomeCode.UNREACHABLE
    if reason in (FailureReason.PLANNER_BUSY,):
        return OutcomeCode.BUSY
    return OutcomeCode.MOTION_PLAN_FAILED


class LocalMotionBackend:
    """ROS-independent motion planning/collision layer with injected execution transport."""

    def __init__(
        self,
        *,
        config_dir: Path | str | None = None,
        robot_cfg: Any | None = None,
        motion_cfg: Any | None = None,
        scene_cfg: SceneConfig | None = None,
        skills_config: Any,
        transport: Any,
    ) -> None:
        self.config_dir = Path(config_dir) if config_dir is not None else None
        self.robot_cfg = robot_cfg or load_robot_config(self.config_dir)
        self.motion_cfg = motion_cfg or load_motion_config(self.config_dir)
        self.scene_cfg = scene_cfg or load_scene_config(self.config_dir)
        self.skills_config = skills_config
        self.transport = transport
        self.kinematics = RobotKinematics(self.robot_cfg)
        self.ik_solver = IkSolver(self.kinematics, self.motion_cfg)
        self.scene = PlanningScene(self.robot_cfg, self.motion_cfg)
        self.direct_planner = DirectInterpolationPlanner(
            self.robot_cfg, self.motion_cfg, self.kinematics, self.ik_solver
        )
        self.rrt_planner = RRTConnectPlanner(
            self.robot_cfg, self.motion_cfg, self.kinematics, self.ik_solver
        )
        self.timer = TrajectoryTimer(self.robot_cfg, self.motion_cfg)
        self.validator = TrajectoryValidator(self.robot_cfg, self.motion_cfg)
        self.last_synced_scene_version = 0
        self.last_synced_reset_generation = 0
        self.last_allowed_contact_target = ""
        self.sync_count = 0
        self.sync_times_s: list[float] = []
        self.last_sync_objects: list[str] = []
        self.last_sync_carried_id: str = ""
        self._allowed_contacts: tuple[AllowedContactPolicy, ...] = ()
        self._max_gripper_width_m = float(skills_config.gripper.max_width_m)

    def _clamped_width(self, gripper_width_m: float) -> float:
        width = float(gripper_width_m)
        if not math.isfinite(width):
            return 0.0
        return min(max(width, 0.0), self._max_gripper_width_m)

    # ------------------------------------------------------------------ sync
    def _allowed_policy(
        self,
        target_id: str,
        links: Sequence[str],
        *,
        extra_target_ids: Sequence[str] = (),
        carried_contact_object_ids: Sequence[str] = (),
        allow_carried_table_contact: bool = False,
    ) -> tuple[AllowedContactPolicy, ...]:
        policies: list[AllowedContactPolicy] = []
        target_ids: list[str] = []
        for value in (target_id, *extra_target_ids):
            text = str(value or "")
            if text and text not in target_ids:
                target_ids.append(text)
        if target_ids:
            policies.append(
                AllowedContactPolicy(
                    context_id=f"stage_contact:{'|'.join(target_ids)}",
                    robot_links=tuple(str(v) for v in links),
                    object_ids=tuple(target_ids),
                    reason="narrow stage-specific intended contact policy",
                )
            )
        carried_ids = tuple(str(v) for v in carried_contact_object_ids if str(v))
        if carried_ids or allow_carried_table_contact:
            policies.append(
                AllowedContactPolicy(
                    context_id="stage_carried_support_contact",
                    robot_links=(),
                    object_ids=(),
                    reason="narrow intended carried-object support contact policy",
                    carried_contact_object_ids=carried_ids,
                    allow_carried_table_contact=bool(allow_carried_table_contact),
                )
            )
        return tuple(policies)

    def sync_scene(
        self,
        session: Any,
        *,
        exclude_object_ids: Sequence[str] = (),
        carried: CarriedObjectAttachment | None = None,
        extra_objects: Sequence[CollisionObject] = (),
        allowed_contact_target_id: str = "",
        allowed_contact_target_ids: Sequence[str] = (),
        allowed_contact_links: Sequence[str] | None = None,
        carried_contact_object_ids: Sequence[str] = (),
        allow_carried_table_contact: bool = False,
        robot_snapshot: RobotSnapshot | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if not session.has_graph:
            raise RuntimeError("cannot synchronize motion scene without a scene graph")
        graph = session.planning_graph(exclude_object_ids=exclude_object_ids)
        collision_objects = list(
            scene_graph_to_collision_objects(
                graph,
                self.scene_cfg.collision,
                expected_scene_version=session.scene_version,
                expected_reset_generation=session.reset_generation,
                expected_observation_id=session.observation_id,
                allow_offline_replay=False,
            )
        )
        existing_ids = {obj.object_id for obj in collision_objects}
        for extra in extra_objects:
            if not isinstance(extra, CollisionObject):
                raise TypeError("extra_objects must be CollisionObject instances")
            if extra.object_id in existing_ids:
                collision_objects = [o for o in collision_objects if o.object_id != extra.object_id]
            if carried is not None and extra.object_id == carried.collision_object.object_id:
                continue
            collision_objects.append(extra)
            existing_ids.add(extra.object_id)
        if carried is not None:
            carried_id = carried.collision_object.object_id
            collision_objects = [o for o in collision_objects if o.object_id != carried_id]
        links = (
            tuple(allowed_contact_links)
            if allowed_contact_links is not None
            else tuple(self.skills_config.motion.arm_allowed_contact_links)
        )
        combined_target_ids: list[str] = []
        for value in (allowed_contact_target_id, *allowed_contact_target_ids):
            text = str(value or "")
            if text and text not in combined_target_ids:
                combined_target_ids.append(text)
        policies = self._allowed_policy(
            str(allowed_contact_target_id or ""),
            links,
            extra_target_ids=tuple(combined_target_ids[1:])
            if combined_target_ids
            and combined_target_ids[0] == str(allowed_contact_target_id or "")
            else tuple(combined_target_ids),
            carried_contact_object_ids=carried_contact_object_ids,
            allow_carried_table_contact=allow_carried_table_contact,
        )
        snapshot = robot_snapshot if robot_snapshot is not None else self.transport.robot_snapshot()
        if not snapshot.valid or len(snapshot.arm_q) != 7:
            raise RuntimeError("valid robot joint state is required to synchronize motion scene")
        # Detach any previous carried representation before replacing geometry.
        existing_carried = self.scene.carried_object
        if existing_carried is not None and (
            carried is None
            or existing_carried.collision_object.object_id != carried.collision_object.object_id
        ):
            self.scene.detach_carried_object(existing_carried.collision_object.object_id)
        update = self.scene.atomic_update(
            objects=collision_objects,
            replace_objects=True,
            allowed_contacts=list(policies),
        )
        if not update.success:
            raise RuntimeError(f"planning scene update failed: {update.message}")
        if carried is not None:
            current_carried = self.scene.carried_object
            if current_carried is None:
                self.scene.attach_carried_object(carried.collision_object, carried.pose_in_tcp)
            elif current_carried.collision_object.object_id == carried.collision_object.object_id:
                # Reattach if geometry/pose changed.
                self.scene.detach_carried_object(current_carried.collision_object.object_id)
                self.scene.attach_carried_object(carried.collision_object, carried.pose_in_tcp)
        self.scene.update_reset_generation(int(session.reset_generation))
        self.scene.update_robot_state(
            snapshot.arm_q,
            gripper_width_m=self._clamped_width(float(snapshot.gripper_width_m)),
            timestamp_s=snapshot.timestamp_s,
            reset_generation=int(session.reset_generation),
        )
        self.last_synced_scene_version = int(session.scene_version)
        self.last_synced_reset_generation = int(session.reset_generation)
        self.last_allowed_contact_target = str(allowed_contact_target_id or "")
        self._allowed_contacts = policies
        self.sync_count += 1
        elapsed = float(time.perf_counter() - started)
        self.sync_times_s.append(elapsed)
        self.last_sync_objects = [obj.object_id for obj in collision_objects]
        self.last_sync_carried_id = (
            carried.collision_object.object_id if carried is not None else ""
        )
        return {
            "planning_scene_version": int(self.scene.version),
            "scene_version": int(session.scene_version),
            "reset_generation": int(session.reset_generation),
            "object_count": len(collision_objects),
            "object_ids": list(self.last_sync_objects),
            "carried_object_id": self.last_sync_carried_id,
            "allowed_contact_target_id": self.last_allowed_contact_target,
            "allowed_contact_target_ids": list(combined_target_ids),
            "carried_contact_object_ids": [str(v) for v in carried_contact_object_ids],
            "allow_carried_table_contact": bool(allow_carried_table_contact),
            "sync_time_s": elapsed,
        }

    def update_robot_state(
        self,
        snapshot: RobotSnapshot,
        *,
        reset_generation: int | None = None,
    ) -> None:
        if reset_generation is not None:
            self.scene.update_reset_generation(int(reset_generation))
        if snapshot.valid and len(snapshot.arm_q) == 7:
            self.scene.update_robot_state(
                snapshot.arm_q,
                gripper_width_m=self._clamped_width(float(snapshot.gripper_width_m)),
                timestamp_s=snapshot.timestamp_s,
            )

    # ------------------------------------------------------------- kinematics
    def forward_kinematics(self, arm_q: Sequence[float], gripper_width_m: float) -> Pose:
        return self.kinematics.forward_kinematics(
            np.asarray(arm_q, dtype=float),
            gripper_width_m=self._clamped_width(float(gripper_width_m)),
        )

    def joint_limit_margin(self, arm_q: Sequence[float]) -> float:
        q = np.asarray(arm_q, dtype=float)
        limits = np.asarray(self.robot_cfg.joint_position_limits, dtype=float)
        low = (q - limits[:, 0]) / np.maximum(limits[:, 1] - limits[:, 0], 1e-9)
        high = (limits[:, 1] - q) / np.maximum(limits[:, 1] - limits[:, 0], 1e-9)
        margin = float(min(low.min(), high.min()))
        return max(0.0, min(1.0, 2.0 * margin))

    def solve_ik_pose(
        self,
        target_pose: Pose,
        *,
        seed: Sequence[float] | np.ndarray | None = None,
        frame_id: str = "world",
        gripper_width_m: float = 0.08,
        timeout_s: float | None = None,
        position_tolerance_m: float | None = None,
        orientation_tolerance_rad: float | None = None,
        check_collision: bool = True,
    ) -> dict[str, Any]:
        gripper_width_m = self._clamped_width(gripper_width_m)
        snapshot = self.scene.snapshot()
        seed_q = (
            np.asarray(seed, dtype=float)
            if seed is not None
            else np.asarray(snapshot.robot_joint_positions, dtype=float)
        )
        checker = (
            snapshot.create_checker(self.robot_cfg, self.motion_cfg) if check_collision else None
        )
        started = time.perf_counter()
        result: IkResult = self.ik_solver.solve(
            target_pose,
            seed_q,
            frame_id=frame_id,
            position_tolerance_m=position_tolerance_m,
            orientation_tolerance_rad=orientation_tolerance_rad,
            timeout_s=float(timeout_s or self.skills_config.timeouts.ik_timeout_s),
            number_of_restarts=self.motion_cfg.ik.number_of_restarts,
            checker=checker,
            gripper_width_m=float(gripper_width_m),
        )
        elapsed = float(time.perf_counter() - started)
        if self.scene.version != snapshot.version:
            return {
                "success": False,
                "outcome": OutcomeCode.STALE_SCENE.value,
                "message": "planning scene changed during IK solve",
                "solve_time_s": elapsed,
                "scene_version": int(self.scene.version),
            }
        if not result.success or result.solution is None:
            return {
                "success": False,
                "outcome": outcome_from_failure_reason(result.failure_reason).value,
                "failure_reason": result.failure_reason.value,
                "message": result.message,
                "position_error_m": float(result.position_error_m)
                if math.isfinite(result.position_error_m)
                else None,
                "orientation_error_rad": float(result.orientation_error_rad)
                if math.isfinite(result.orientation_error_rad)
                else None,
                "solve_time_s": elapsed,
                "scene_version": int(snapshot.version),
            }
        solution = np.asarray(result.solution, dtype=float)
        environment_clearance = None
        self_clearance = None
        carried_clearance = None
        try:
            check = self.scene.check_state(solution, gripper_width_m=float(gripper_width_m))
            collision_valid = bool(check.valid)
            min_clearance = float(check.min_clearance_m)
            environment_clearance = float(check.environment_clearance_m)
            self_clearance = float(check.self_clearance_m)
            carried_clearance = (
                float(check.carried_clearance_m) if check.carried_clearance_m is not None else None
            )
            violating_pair = check.violating_pair
        except Exception as exc:  # noqa: BLE001
            collision_valid = False
            min_clearance = 0.0
            violating_pair = f"{type(exc).__name__}: {exc}"
        return {
            "success": True,
            "outcome": OutcomeCode.SUCCESS.value,
            "joint_positions": [float(v) for v in solution],
            "position_error_m": float(result.position_error_m),
            "orientation_error_rad": float(result.orientation_error_rad),
            "iterations": int(result.iterations),
            "restarts_used": int(result.restarts_used),
            "solve_time_s": elapsed,
            "joint_limit_margin": self.joint_limit_margin(solution),
            "collision_valid": collision_valid,
            "min_clearance_m": min_clearance,
            "environment_clearance_m": environment_clearance,
            "self_clearance_m": self_clearance,
            "carried_clearance_m": carried_clearance,
            "violating_pair": violating_pair,
            "scene_version": int(snapshot.version),
            "checker_collision_checked": bool(check_collision),
        }

    # --------------------------------------------------------------- planning
    def _plan_failure(
        self,
        backend: str,
        reason: FailureReason,
        message: str,
        *,
        planning_version: int,
        started: float,
        detail: dict[str, Any] | None = None,
        outcome: OutcomeCode | None = None,
    ) -> PlannedMotion:
        return PlannedMotion(
            success=False,
            backend=backend,
            message=message,
            outcome=outcome or outcome_from_failure_reason(reason),
            planning_scene_version=int(planning_version),
            reset_generation=int(self.scene.reset_generation),
            planning_time_s=float(time.perf_counter() - started),
            failure_reason=reason.value,
            detail=dict(detail or {}),
        )

    def _time_parameterize_and_validate(
        self,
        geometric_path: Sequence[np.ndarray],
        *,
        snapshot: Any,
        checker: Any,
        gripper_width_m: float,
        speed_scale: float = 1.0,
        timeout_remaining_s: float | None = None,
    ) -> tuple[TimedTrajectory | None, float, float, float, str, str]:
        timing_started = time.perf_counter()
        if timeout_remaining_s is not None and timeout_remaining_s <= 0.0:
            return None, 0.0, 0.0, 0.0, FailureReason.TIMEOUT.value, "timing deadline exceeded"
        timing = self.timer.time_parameterize(
            geometric_path,
            checker=checker,
            scene_version=int(snapshot.version),
            gripper_width_m=float(gripper_width_m),
        )
        timing_time = float(time.perf_counter() - timing_started)
        if not timing.success or timing.trajectory is None:
            return (
                None,
                timing_time,
                0.0,
                0.0,
                timing.failure_reason.value,
                timing.message,
            )
        trajectory = timing.trajectory
        applied_scale = 1.0
        if speed_scale > 1.0 + 1e-9:
            scaled = _scale_timed_trajectory(trajectory, float(speed_scale))
            validation = self.validator.validate(
                scaled,
                checker=checker,
                expected_scene_version=int(snapshot.version),
                current_scene_version=int(self.scene.version),
                expected_reset_generation=int(snapshot.reset_generation),
                current_reset_generation=int(self.scene.reset_generation),
                validate_collision=True,
                gripper_width_m=float(gripper_width_m),
            )
            if not validation.valid:
                return (
                    None,
                    timing_time,
                    0.0,
                    0.0,
                    validation.failure_reason.value,
                    "scaled trajectory validation failed: " + validation.message,
                )
            trajectory = scaled
            applied_scale = float(speed_scale)
        min_clearance = (
            float(timing.validation.metrics.get("min_clearance_m", 0.0))
            if timing.validation is not None and "min_clearance_m" in timing.validation.metrics
            else 0.0
        )
        return (
            trajectory,
            timing_time,
            float(timing.duration_s) * applied_scale,
            min_clearance,
            FailureReason.NONE.value,
            timing.message,
        )

    def plan_cartesian(
        self,
        target_pose: Pose,
        *,
        start_q: Sequence[float],
        gripper_width_m: float,
        timeout_s: float | None = None,
        translation_step_m: float | None = None,
        orientation_step_rad: float | None = None,
        max_joint_step_rad: float | None = None,
        speed_scale: float = 1.0,
        frame_id: str = "world",
        time_parameterize: bool = True,
    ) -> PlannedMotion:
        gripper_width_m = self._clamped_width(gripper_width_m)
        started = time.perf_counter()
        snapshot = self.scene.snapshot()
        checker = snapshot.create_checker(self.robot_cfg, self.motion_cfg)
        timeout = float(timeout_s or self.skills_config.timeouts.planning_timeout_s)
        cart = plan_cartesian_path(
            self.scene,
            self.kinematics,
            self.ik_solver,
            np.asarray(start_q, dtype=float),
            target_pose,
            frame_id=frame_id,
            translation_step_m=translation_step_m,
            orientation_step_rad=orientation_step_rad,
            max_joint_step_rad=max_joint_step_rad,
            timeout_s=timeout,
            gripper_width_m=float(gripper_width_m),
        )
        if not cart.success or not cart.complete or not cart.executable:
            reason = cart.failure_reason
            outcome = outcome_from_failure_reason(reason)
            if reason is FailureReason.IK_FAILED:
                outcome = OutcomeCode.UNREACHABLE
            return self._plan_failure(
                "cartesian",
                reason,
                cart.message,
                planning_version=int(snapshot.version),
                started=started,
                outcome=outcome,
                detail={
                    "completed_waypoints": int(cart.completed_waypoints),
                    "total_waypoints": int(cart.total_waypoints),
                    "max_position_deviation_m": float(cart.max_position_deviation_m),
                    "max_orientation_deviation_rad": float(cart.max_orientation_deviation_rad),
                    "max_joint_step_rad": float(cart.max_joint_step_rad),
                    "failed_waypoint_index": cart.failed_waypoint_index,
                },
            )
        waypoint_path = list(cart.waypoints)
        if not time_parameterize:
            return PlannedMotion(
                success=True,
                backend="cartesian",
                message=cart.message,
                trajectory=None,
                planning_scene_version=int(snapshot.version),
                reset_generation=int(snapshot.reset_generation),
                planning_time_s=float(cart.planning_time_s),
                min_clearance_m=float(cart.min_clearance_m),
                waypoint_count=len(waypoint_path),
                detail={
                    "max_position_deviation_m": float(cart.max_position_deviation_m),
                    "max_orientation_deviation_rad": float(cart.max_orientation_deviation_rad),
                    "max_joint_step_rad": float(cart.max_joint_step_rad),
                    "waypoints": [[float(v) for v in q] for q in waypoint_path],
                },
            )
        remaining = max(0.1, timeout - float(time.perf_counter() - started))
        trajectory, timing_time, duration, min_clearance, failure_reason, timing_message = (
            self._time_parameterize_and_validate(
                waypoint_path,
                snapshot=snapshot,
                checker=checker,
                gripper_width_m=float(gripper_width_m),
                speed_scale=float(speed_scale),
                timeout_remaining_s=remaining,
            )
        )
        if trajectory is None:
            return self._plan_failure(
                "cartesian",
                FailureReason.INVALID_TIMING,
                f"Cartesian timing failed ({failure_reason}): {timing_message}",
                planning_version=int(snapshot.version),
                started=started,
            )
        if self.scene.version != snapshot.version:
            return self._plan_failure(
                "cartesian",
                FailureReason.SCENE_CHANGED,
                "planning scene changed during Cartesian timing",
                planning_version=int(snapshot.version),
                started=started,
            )
        return PlannedMotion(
            success=True,
            backend="cartesian",
            message=f"{cart.message}; timing={timing_message}",
            trajectory=trajectory,
            planning_scene_version=int(snapshot.version),
            reset_generation=int(snapshot.reset_generation),
            planning_time_s=float(cart.planning_time_s),
            timing_time_s=float(timing_time),
            duration_s=float(duration),
            min_clearance_m=max(float(cart.min_clearance_m), float(min_clearance)),
            waypoint_count=len(waypoint_path),
            max_speed_scale_applied=max(1.0, float(speed_scale)),
            detail={
                "max_position_deviation_m": float(cart.max_position_deviation_m),
                "max_orientation_deviation_rad": float(cart.max_orientation_deviation_rad),
                "max_joint_step_rad": float(cart.max_joint_step_rad),
            },
        )

    def plan_joint(
        self,
        *,
        start_q: Sequence[float],
        goal_q: Sequence[float] | None = None,
        goal_pose: Pose | None = None,
        frame_id: str = "world",
        gripper_width_m: float = 0.08,
        timeout_s: float | None = None,
        seed: int | None = None,
        prefer_direct: bool | None = None,
        speed_scale: float = 1.0,
    ) -> PlannedMotion:
        gripper_width_m = self._clamped_width(gripper_width_m)
        started = time.perf_counter()
        snapshot = self.scene.snapshot()
        checker = snapshot.create_checker(self.robot_cfg, self.motion_cfg)
        timeout = float(timeout_s or self.skills_config.timeouts.planning_timeout_s)
        start = np.asarray(start_q, dtype=float)
        resolved_goal = None if goal_q is None else np.asarray(goal_q, dtype=float)
        ik_detail: dict[str, Any] = {}
        if resolved_goal is None:
            if goal_pose is None:
                return self._plan_failure(
                    "joint",
                    FailureReason.INVALID_GOAL,
                    "plan_joint requires goal_q or goal_pose",
                    planning_version=int(snapshot.version),
                    started=started,
                )
            ik = self.solve_ik_pose(
                goal_pose,
                seed=start,
                frame_id=frame_id,
                gripper_width_m=float(gripper_width_m),
                timeout_s=min(timeout, float(self.skills_config.timeouts.ik_timeout_s)),
            )
            ik_detail = dict(ik)
            if not ik.get("success"):
                return self._plan_failure(
                    "joint",
                    FailureReason.IK_FAILED,
                    f"goal pose IK failed: {ik.get('message', '')}",
                    planning_version=int(snapshot.version),
                    started=started,
                    outcome=OutcomeCode.UNREACHABLE,
                    detail={"ik": ik_detail},
                )
            resolved_goal = np.asarray(ik["joint_positions"], dtype=float)
        use_direct = (
            bool(self.skills_config.motion.use_direct_when_valid)
            if prefer_direct is None
            else bool(prefer_direct)
        )
        remaining = max(0.1, timeout - float(time.perf_counter() - started))
        result = None
        backend = "direct_interpolation"
        if use_direct:
            result = self.direct_planner.plan(
                start,
                goal_configuration=resolved_goal,
                timeout_s=remaining,
                scene=self.scene,
                snapshot=snapshot,
                checker=checker,
            )
        if result is None or not result.success:
            remaining = max(0.1, timeout - float(time.perf_counter() - started))
            backend = "rrt_connect"
            result = self.rrt_planner.plan(
                start,
                goal_configuration=resolved_goal,
                timeout_s=remaining,
                seed=int(seed if seed is not None else self.skills_config.motion.rrt_seed),
                simplify=bool(self.skills_config.motion.rrt_simplify),
                scene=self.scene,
                snapshot=snapshot,
                checker=checker,
            )
        if not result.success:
            return self._plan_failure(
                backend,
                result.failure_reason,
                result.message,
                planning_version=int(snapshot.version),
                started=started,
                detail={
                    "planner": result.as_dict(),
                    "ik": ik_detail,
                },
            )
        if self.scene.version != snapshot.version:
            return self._plan_failure(
                backend,
                FailureReason.SCENE_CHANGED,
                "planning scene changed during joint planning",
                planning_version=int(snapshot.version),
                started=started,
            )
        path = list(result.geometric_path)
        remaining = max(0.1, timeout - float(time.perf_counter() - started))
        trajectory, timing_time, duration, min_clearance, failure_reason, timing_message = (
            self._time_parameterize_and_validate(
                path,
                snapshot=snapshot,
                checker=checker,
                gripper_width_m=float(gripper_width_m),
                speed_scale=float(speed_scale),
                timeout_remaining_s=remaining,
            )
        )
        if trajectory is None:
            return self._plan_failure(
                backend,
                FailureReason.INVALID_TIMING,
                f"trajectory timing failed ({failure_reason}): {timing_message}",
                planning_version=int(snapshot.version),
                started=started,
                detail={"planner": result.as_dict(), "ik": ik_detail},
            )
        return PlannedMotion(
            success=True,
            backend=backend,
            message=f"{result.message}; timing={timing_message}",
            trajectory=trajectory,
            planning_scene_version=int(snapshot.version),
            reset_generation=int(snapshot.reset_generation),
            planning_time_s=float(result.planning_time_s),
            timing_time_s=float(timing_time),
            duration_s=float(duration),
            min_clearance_m=max(float(result.min_sampled_clearance_m), float(min_clearance)),
            waypoint_count=int(result.waypoint_count),
            max_speed_scale_applied=max(1.0, float(speed_scale)),
            detail={
                "planner": {
                    "backend": result.backend,
                    "path_length": float(result.path_length),
                    "validity_check_count": int(result.validity_check_count),
                    "simplified": bool(result.simplified),
                    "sampled_clearance_m": float(result.min_sampled_clearance_m),
                },
                "ik": ik_detail,
            },
        )

    def execute_planned(
        self,
        planned: PlannedMotion,
        *,
        gripper_width_m: float,
        cancel: CancelToken,
        timeout_s: float | None = None,
    ) -> tuple[ExecutionResult, OutcomeCode]:
        gripper_width_m = self._clamped_width(gripper_width_m)
        if not planned.success or planned.trajectory is None:
            return (
                ExecutionResult(
                    outcome=ExecutionStatus.INVALID_TRAJECTORY,
                    success=False,
                    message=planned.message,
                    action_status=None,
                    action_error_code=None,
                    action_error_string="",
                    feedback_count=0,
                    detail=planned.as_dict(),
                ),
                planned.outcome
                if planned.outcome is not OutcomeCode.SUCCESS
                else OutcomeCode.MOTION_PLAN_FAILED,
            )
        if cancel.is_cancelled:
            return (
                ExecutionResult(
                    outcome=ExecutionStatus.CANCELLED,
                    success=False,
                    message=f"cancelled before execution: {cancel.reason}",
                    action_status=None,
                    action_error_code=None,
                    action_error_string="",
                    feedback_count=0,
                ),
                OutcomeCode.CANCELLED,
            )
        wall_timeout = (
            float(timeout_s)
            if timeout_s is not None
            else max(
                5.0,
                float(planned.duration_s)
                + max(
                    float(self.skills_config.timeouts.execution_wall_margin_s),
                    float(self.motion_cfg.executor.wall_timeout_scale) * float(planned.duration_s),
                ),
            )
        )
        result = self.transport.execute_joint_trajectory(
            planned.trajectory,
            gripper_width_m=float(gripper_width_m),
            expected_scene_version=int(planned.planning_scene_version),
            expected_reset_generation=int(planned.reset_generation),
            cancel=cancel,
            timeout_s=float(wall_timeout),
            scene=self.scene,
        )
        return result, outcome_from_execution(result)

    # --------------------------------------------------------------- gripper
    def command_gripper(
        self,
        position_m: float,
        *,
        max_effort_n: float = 0.0,
        cancel: CancelToken,
        timeout_s: float | None = None,
    ) -> GripperFeedback:
        position_m = self._clamped_width(position_m)
        if cancel.is_cancelled:
            return GripperFeedback(
                accepted=False,
                status="cancelled",
                position_m=0.0,
                error_string=f"cancelled before gripper command: {cancel.reason}",
                cancelled=True,
            )
        feedback = self.transport.gripper_command(
            float(position_m),
            float(max_effort_n),
            cancel=cancel,
            timeout_s=float(timeout_s or self.skills_config.timeouts.gripper_timeout_s),
        )
        snapshot = self.transport.robot_snapshot()
        if snapshot.valid:
            self.scene.update_robot_state(
                snapshot.arm_q,
                gripper_width_m=self._clamped_width(float(snapshot.gripper_width_m)),
                timestamp_s=snapshot.timestamp_s,
            )
        return feedback

    def safety_state(self) -> SafetyState:
        return self.transport.safety_state()

    def robot_snapshot(self) -> RobotSnapshot:
        return self.transport.robot_snapshot()

    # ------------------------------------------------------- grasp validation
    def validate_grasp_candidate(
        self,
        candidate: GraspCandidateModel,
        *,
        node: Any,
        scene_version: int,
        timeout_s: float,
    ) -> dict[str, Any]:
        from .pose_utils import pose_from_spec

        started = time.perf_counter()
        evidence: dict[str, Any] = {
            "ik_evaluated": True,
            "collision_evaluated": True,
            "approach_evaluated": True,
            "timeout_s": float(timeout_s),
        }
        reasons: list[str] = []
        snapshot = self.scene.snapshot()
        if self.scene.version != snapshot.version:
            reasons.append("SCENE_CHANGED_DURING_VALIDATION")
        current = self.transport.robot_snapshot()
        if not current.valid:
            return {
                "feasible": False,
                "rejection_reasons": ["ROBOT_STATE_UNAVAILABLE"],
                "message": current.message,
                **evidence,
            }
        self.update_robot_state(current, reset_generation=None)
        seed = np.asarray(current.arm_q, dtype=float)
        width = float(candidate.opening_m)
        pregrasp_pose = pose_from_spec(candidate.pregrasp_pose)
        grasp_pose = pose_from_spec(candidate.grasp_pose)
        retreat_pose = pose_from_spec(candidate.retreat_pose)
        ik_budget = min(
            max(0.2, float(timeout_s)),
            float(self.skills_config.timeouts.ik_timeout_s) * 2.0,
        )
        ik_pre = self.solve_ik_pose(
            pregrasp_pose,
            seed=seed,
            frame_id=str(candidate.pregrasp_pose.frame_id),
            gripper_width_m=width,
            timeout_s=ik_budget,
            check_collision=True,
        )
        evidence["ik_pregrasp"] = ik_pre
        if not ik_pre.get("success"):
            reasons.append("IK_PRECHECK_FAILED")
            return {
                "feasible": False,
                "rejection_reasons": reasons,
                "message": f"pre-grasp IK failed: {ik_pre.get('message', '')}",
                "ik_reachability": 0.0,
                "collision_feasibility": 0.0,
                **evidence,
            }
        if not ik_pre.get("collision_valid", False):
            reasons.append("PRECHECK_COLLISION")
            evidence["pregrasp_collision"] = {
                "min_clearance_m": ik_pre.get("min_clearance_m"),
                "violating_pair": ik_pre.get("violating_pair"),
            }
        q_pre = np.asarray(ik_pre["joint_positions"], dtype=float)
        ik_grasp = self.solve_ik_pose(
            grasp_pose,
            seed=q_pre,
            frame_id=str(candidate.grasp_pose.frame_id),
            gripper_width_m=width,
            timeout_s=ik_budget,
            check_collision=True,
        )
        evidence["ik_grasp"] = ik_grasp
        if not ik_grasp.get("success"):
            reasons.append("IK_GRASP_FAILED")
            evidence["ik_reachability"] = float(ik_pre.get("joint_limit_margin", 0.0)) * 0.4
            evidence["collision_feasibility"] = 0.0
            return {
                "feasible": False,
                "rejection_reasons": reasons,
                "message": f"grasp IK failed: {ik_grasp.get('message', '')}",
                **evidence,
            }
        q_grasp = np.asarray(ik_grasp["joint_positions"], dtype=float)
        if not ik_grasp.get("collision_valid", False):
            reasons.append("GRASP_COLLISION")
            evidence["grasp_collision"] = {
                "min_clearance_m": ik_grasp.get("min_clearance_m"),
                "violating_pair": ik_grasp.get("violating_pair"),
            }
        if ik_pre.get("collision_valid", True) is not False:
            pass
        # Check explicitly with the current checker for precise clearance.
        grasp_check = self.scene.check_state(q_grasp, gripper_width_m=width)
        evidence["grasp_state_check"] = grasp_check.as_dict()
        if not grasp_check.valid:
            reasons.append("GRASP_STATE_COLLISION")
        margin_grasp = self.joint_limit_margin(q_grasp)
        margin_pre = self.joint_limit_margin(q_pre)
        joint_margin = float(min(margin_grasp, margin_pre))
        if joint_margin < 0.02:
            reasons.append("JOINT_LIMIT_MARGIN")
        evidence["joint_limit_margin"] = joint_margin
        # Straight-line Cartesian approach validation.
        approach = self.plan_cartesian(
            grasp_pose,
            start_q=q_pre,
            gripper_width_m=width,
            timeout_s=min(max(0.5, float(timeout_s)), 6.0),
            translation_step_m=float(self.skills_config.grasp.approach_translation_step_m),
            orientation_step_rad=float(self.skills_config.grasp.approach_orientation_step_rad),
            max_joint_step_rad=float(self.skills_config.grasp.approach_max_joint_step_rad),
            frame_id=str(candidate.grasp_pose.frame_id),
            time_parameterize=False,
        )
        evidence["approach"] = approach.as_dict()
        if not approach.success:
            if approach.outcome is OutcomeCode.UNREACHABLE:
                reasons.append("APPROACH_IK_FAILED")
            elif approach.outcome is OutcomeCode.COLLISION_EVENT:
                reasons.append("APPROACH_COLLISION")
            elif approach.outcome is OutcomeCode.TIMEOUT:
                reasons.append("APPROACH_TIMEOUT")
            else:
                reasons.append("APPROACH_PLANNING_FAILED")
        # Retreat/lift-pose reachability and clearance.
        retreat_ik = self.solve_ik_pose(
            retreat_pose,
            seed=q_grasp,
            frame_id=str(candidate.retreat_pose.frame_id),
            gripper_width_m=width,
            timeout_s=ik_budget,
            check_collision=True,
        )
        evidence["ik_retreat"] = retreat_ik
        retreat_clearance = 0.0
        if not retreat_ik.get("success"):
            reasons.append("NO_SAFE_RETREAT_IK")
        else:
            q_retreat = np.asarray(retreat_ik["joint_positions"], dtype=float)
            retreat_check = self.scene.check_state(q_retreat, gripper_width_m=width)
            evidence["retreat_state_check"] = retreat_check.as_dict()
            retreat_clearance = float(retreat_check.min_clearance_m)
            if not retreat_check.valid:
                reasons.append("NO_SAFE_RETREAT_COLLISION")
        if not approach.success:
            approach_clearance = 0.0
        else:
            approach_clearance = float(approach.min_clearance_m)
        min_clearance = float(
            min(
                float(grasp_check.min_clearance_m),
                retreat_clearance if retreat_ik.get("success") else 0.0,
                approach_clearance,
            )
        )
        evidence["min_clearance_m"] = min_clearance
        evidence["scene_version"] = int(self.scene.version)
        evidence["planning_scene_version"] = int(self.scene.version)
        evidence["evaluation_time_s"] = float(time.perf_counter() - started)
        if self.scene.version != snapshot.version:
            reasons.append("SCENE_CHANGED_DURING_VALIDATION")
        # Score terms for validated candidates.
        target_clearance = max(float(self.skills_config.grasp.neighbor_clearance_target_m), 1e-6)
        min_margin = float(self.skills_config.grasp.min_clearance_margin_m)
        collision_term = max(0.0, min(1.0, (min_clearance - min_margin) / target_clearance))
        position_ok = max(
            0.0,
            1.0
            - 50.0
            * max(
                float(ik_pre.get("position_error_m") or 0.0),
                float(ik_grasp.get("position_error_m") or 0.0),
            ),
        )
        orientation_ok = max(
            0.0,
            1.0
            - 2.0
            * max(
                float(ik_pre.get("orientation_error_rad") or 0.0),
                float(ik_grasp.get("orientation_error_rad") or 0.0),
            ),
        )
        reachability_term = max(
            0.0, min(1.0, 0.4 * position_ok + 0.2 * orientation_ok + 0.4 * joint_margin)
        )
        evidence["ik_reachability"] = float(reachability_term)
        evidence["collision_feasibility"] = float(collision_term)
        feasible = len(reasons) == 0
        evidence["feasible"] = feasible
        evidence["rejection_reasons"] = sorted(set(reasons))
        evidence["message"] = (
            "candidate passed IK, collision and approach planning filters"
            if feasible
            else "candidate rejected: " + ", ".join(sorted(set(reasons)))
        )
        if feasible:
            evidence["q_pregrasp"] = [float(v) for v in q_pre]
            evidence["q_grasp"] = [float(v) for v in q_grasp]
            if retreat_ik.get("success"):
                evidence["q_retreat"] = [float(v) for v in retreat_ik["joint_positions"]]
            evidence["approach_waypoint_count"] = int(approach.waypoint_count)
            evidence["approach_planning_time_s"] = float(approach.planning_time_s)
        return evidence
