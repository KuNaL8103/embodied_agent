"""Mink differential inverse kinematics with multi-restart collision-aware solving."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import mink
import mujoco
import numpy as np

from embodied_sim.configuration import RobotConfig, load_robot_config

from .collision_checker import CollisionChecker
from .configuration import IkConfig, MotionConfig, load_motion_config
from .kinematics import KinematicsError, RobotKinematics
from .planning_types import (
    FailureReason,
    IkCandidate,
    IkResult,
    Pose,
)


class IkSolver:
    """Deterministic Mink IK using the verified Panda model and TCP frame."""

    def __init__(
        self,
        kinematics: RobotKinematics | None = None,
        motion_cfg: MotionConfig | None = None,
        *,
        robot_cfg: RobotConfig | None = None,
        config_dir: Path | str | None = None,
    ) -> None:
        cfg_dir = Path(config_dir) if config_dir is not None else None
        self.robot_cfg = robot_cfg or (
            kinematics.robot_cfg if kinematics is not None else load_robot_config(cfg_dir)
        )
        self.motion_cfg = motion_cfg or load_motion_config(cfg_dir)
        self.kinematics = kinematics or RobotKinematics(self.robot_cfg, config_dir=cfg_dir)
        self.cfg: IkConfig = self.motion_cfg.ik
        self._model = self.kinematics.model
        self._tcp_offset = np.asarray(self.robot_cfg.tcp_offset_in_hand, dtype=float)
        self._arm_limits = np.asarray(self.robot_cfg.joint_position_limits, dtype=float)
        self._self_geom_pairs = self._build_self_geom_pairs()

    def _build_self_geom_pairs(self) -> tuple[tuple[int, int], ...]:
        model = self._model
        robot_bodies = {
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
            for name in (
                "link0",
                "link1",
                "link2",
                "link3",
                "link4",
                "link5",
                "link6",
                "link7",
                "hand",
                "left_finger",
                "right_finger",
            )
        }
        geoms = [
            geom_id
            for geom_id in range(model.ngeom)
            if int(model.geom_bodyid[geom_id]) in robot_bodies
            and (int(model.geom_contype[geom_id]) != 0 or int(model.geom_conaffinity[geom_id]) != 0)
        ]
        pairs: list[tuple[int, int]] = []
        for index, geom1 in enumerate(geoms):
            body1 = int(model.geom_bodyid[geom1])
            for geom2 in geoms[index + 1 :]:
                body2 = int(model.geom_bodyid[geom2])
                if body1 == body2:
                    continue
                if (
                    int(model.body_parentid[body1]) == body2
                    or int(model.body_parentid[body2]) == body1
                ):
                    continue
                pairs.append((geom1, geom2))
        return tuple(pairs)

    def _collision_limit(self) -> mink.CollisionAvoidanceLimit | None:
        if not self.cfg.use_collision_avoidance_limit or not self._self_geom_pairs:
            return None
        pairs = [([first], [second]) for first, second in self._self_geom_pairs]
        return mink.CollisionAvoidanceLimit(
            self._model,
            pairs,
            gain=0.85,
            minimum_distance_from_collisions=self.cfg.collision_minimum_distance_m,
            collision_detection_distance=max(
                self.cfg.collision_detection_distance_m,
                self.cfg.collision_minimum_distance_m + 1e-3,
            ),
            broadphase=True,
        )

    def _validate_inputs(
        self,
        target_pose: Pose,
        seed_configuration: Any,
        frame_id: str,
        position_tolerance_m: float,
        orientation_tolerance_rad: float,
        maximum_iterations: int,
        timeout_s: float,
        number_of_restarts: int,
    ) -> tuple[np.ndarray | None, FailureReason, str]:
        if not isinstance(target_pose, Pose):
            return None, FailureReason.INVALID_POSE, "target_pose must be a Pose"
        if frame_id not in self.motion_cfg.supported_pose_frames:
            return (
                None,
                FailureReason.INVALID_FRAME,
                f"unsupported reference frame {frame_id!r}; supported: "
                f"{self.motion_cfg.supported_pose_frames}",
            )
        for name, value, positive in (
            ("position_tolerance_m", position_tolerance_m, True),
            ("orientation_tolerance_rad", orientation_tolerance_rad, True),
            ("timeout_s", timeout_s, True),
        ):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return None, FailureReason.INVALID_INPUT, f"{name} must be numeric"
            if not math.isfinite(float(value)) or (positive and float(value) <= 0.0):
                return None, FailureReason.INVALID_INPUT, f"{name} must be finite and positive"
        if not isinstance(maximum_iterations, int) or isinstance(maximum_iterations, bool):
            return None, FailureReason.INVALID_INPUT, "maximum_iterations must be an integer"
        if maximum_iterations <= 0:
            return None, FailureReason.INVALID_INPUT, "maximum_iterations must be positive"
        if not isinstance(number_of_restarts, int) or isinstance(number_of_restarts, bool):
            return None, FailureReason.INVALID_INPUT, "number_of_restarts must be an integer"
        if number_of_restarts <= 0:
            return None, FailureReason.INVALID_INPUT, "number_of_restarts must be positive"
        try:
            seed = np.asarray(seed_configuration, dtype=float)
        except (TypeError, ValueError) as exc:
            return None, FailureReason.INVALID_SEED, f"seed configuration is invalid: {exc}"
        if seed.shape != (7,):
            return (
                None,
                FailureReason.INVALID_SEED,
                f"seed configuration must have shape (7,), got {seed.shape}",
            )
        if not np.isfinite(seed).all():
            return None, FailureReason.INVALID_SEED, "seed configuration contains non-finite values"
        if np.any(seed < self._arm_limits[:, 0] - 1e-6) or np.any(
            seed > self._arm_limits[:, 1] + 1e-6
        ):
            return None, FailureReason.INVALID_SEED, "seed configuration violates joint limits"
        return seed.copy(), FailureReason.NONE, ""

    def solve(
        self,
        target_pose: Pose,
        seed_configuration: Any,
        *,
        frame_id: str | None = None,
        position_tolerance_m: float | None = None,
        orientation_tolerance_rad: float | None = None,
        maximum_iterations: int | None = None,
        timeout_s: float | None = None,
        number_of_restarts: int | None = None,
        checker: CollisionChecker | None = None,
        gripper_width_m: float = 0.08,
    ) -> IkResult:
        started = time.perf_counter()
        frame = frame_id or self.motion_cfg.robot_base_frame
        pos_tol = (
            self.cfg.position_tolerance_m
            if position_tolerance_m is None
            else float(position_tolerance_m)
        )
        ori_tol = (
            self.cfg.orientation_tolerance_rad
            if orientation_tolerance_rad is None
            else float(orientation_tolerance_rad)
        )
        max_iterations = (
            self.cfg.max_iterations if maximum_iterations is None else int(maximum_iterations)
        )
        timeout = self.cfg.timeout_s if timeout_s is None else float(timeout_s)
        restarts = (
            self.cfg.number_of_restarts if number_of_restarts is None else int(number_of_restarts)
        )
        seed, failure, message = self._validate_inputs(
            target_pose,
            seed_configuration,
            frame,
            pos_tol,
            ori_tol,
            max_iterations,
            timeout,
            restarts,
        )
        if seed is None:
            return IkResult(
                success=False,
                solution=None,
                position_error_m=math.inf,
                orientation_error_rad=math.inf,
                iterations=0,
                runtime_s=time.perf_counter() - started,
                restarts_used=0,
                failure_reason=failure,
                message=message,
            )
        deadline = time.monotonic() + timeout
        target_rotation = target_pose.rotation_matrix()
        target_position = target_pose.position
        # FrameTask regulates the hand body; translate the TCP target to hand.
        hand_position = target_position - target_rotation @ self._tcp_offset
        target_hand_matrix = np.eye(4)
        target_hand_matrix[:3, :3] = target_rotation
        target_hand_matrix[:3, 3] = hand_position
        rng = np.random.default_rng(self.cfg.random_seed)
        stop_pos = min(self.cfg.solver_convergence_position_m, 0.5 * pos_tol)
        stop_ori = min(self.cfg.solver_convergence_orientation_rad, 0.5 * ori_tol)
        candidates: list[IkCandidate] = []
        restarts_used = 0
        timed_out = False
        solver_failed = False
        solver_failure_message = ""
        best_position_error = math.inf
        best_orientation_error = math.inf
        for restart_index in range(restarts):
            if time.monotonic() >= deadline:
                timed_out = True
                break
            restarts_used += 1
            if restart_index == 0:
                attempt_seed = seed.copy()
            else:
                perturbation = rng.normal(0.0, self.cfg.restart_perturbation_std_rad, size=7)
                attempt_seed = np.clip(
                    seed + perturbation, self._arm_limits[:, 0], self._arm_limits[:, 1]
                )
            q9_seed = np.zeros(self._model.nq, dtype=float)
            for index, qpos_index in enumerate(self.kinematics.arm_qpos_indices):
                q9_seed[qpos_index] = float(attempt_seed[index])
            for qpos_index in self.kinematics.gripper_qpos_indices:
                q9_seed[qpos_index] = 0.5 * float(gripper_width_m)
            config = mink.Configuration(self._model, q=q9_seed)
            task = mink.FrameTask(
                frame_name="hand",
                frame_type="body",
                position_cost=1.0,
                orientation_cost=1.0,
            )
            task.set_target(mink.SE3.from_matrix(target_hand_matrix))
            posture = mink.PostureTask(
                self._model, cost=np.array([self.cfg.posture_cost] * 7 + [0.0, 0.0])
            )
            posture.set_target(q9_seed.copy())
            limits: list[Any] = [
                mink.ConfigurationLimit(self._model, gain=0.95),
                mink.VelocityLimit(
                    self._model,
                    {
                        name: float(limit)
                        for name, limit in zip(
                            self.robot_cfg.mjcf_joint_names,
                            self.robot_cfg.joint_velocity_limits,
                            strict=True,
                        )
                    },
                ),
            ]
            collision_limit = self._collision_limit()
            if collision_limit is not None:
                limits.append(collision_limit)
            attempt_started = time.perf_counter()
            iterations = 0
            converged = False
            last_position_error = math.inf
            last_orientation_error = math.inf
            last_q = attempt_seed.copy()
            for iteration in range(max_iterations):
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
                try:
                    velocity = mink.solve_ik(
                        config,
                        [task, posture],
                        self.cfg.integration_dt_s,
                        solver=self.cfg.solver,
                        damping=self.cfg.damping,
                        limits=limits,
                    )
                    config.integrate_inplace(velocity, self.cfg.integration_dt_s)
                except Exception as exc:  # noqa: BLE001
                    solver_failed = True
                    solver_failure_message = f"{type(exc).__name__}: {exc}"
                    break
                q_candidate = np.asarray(config.q[:7], dtype=float).copy()
                try:
                    current_pose = self.kinematics.forward_kinematics(
                        q_candidate, gripper_width_m=gripper_width_m
                    )
                    last_position_error, last_orientation_error = self.kinematics.pose_error(
                        current_pose, target_pose
                    )
                except KinematicsError as exc:
                    solver_failed = True
                    solver_failure_message = str(exc)
                    break
                iterations = iteration + 1
                last_q = q_candidate
                if last_position_error <= stop_pos and last_orientation_error <= stop_ori:
                    converged = True
                    break
            if timed_out:
                break
            best_position_error = min(best_position_error, last_position_error)
            best_orientation_error = min(best_orientation_error, last_orientation_error)
            if not math.isfinite(last_position_error) or not math.isfinite(last_orientation_error):
                solver_failed = True
                solver_failure_message = "non-finite residual from IK solver"
                continue
            # Independent FK residual (also used inside the loop above).
            try:
                self.kinematics.validate_configuration(last_q)
            except KinematicsError:
                solver_failed = True
                solver_failure_message = "IK candidate violates joint limits"
                continue
            within_tolerance = bool(
                last_position_error <= pos_tol and last_orientation_error <= ori_tol
            )
            collision_valid = True
            clearance: float | None = None
            if checker is not None:
                try:
                    collision_result = checker.check_state(last_q, gripper_width_m=gripper_width_m)
                    collision_valid = collision_result.valid
                    clearance = collision_result.min_clearance_m
                except KinematicsError:
                    collision_valid = False
            normalized_residual = (last_position_error / pos_tol) ** 2 + (
                last_orientation_error / ori_tol
            ) ** 2
            distance_penalty = self.cfg.candidate_seed_distance_cost * float(
                np.sum((last_q - seed) ** 2)
            )
            score = normalized_residual + distance_penalty
            candidates.append(
                IkCandidate(
                    joint_positions=last_q.copy(),
                    position_error_m=float(last_position_error),
                    orientation_error_rad=float(last_orientation_error),
                    iterations=int(iterations),
                    runtime_s=float(time.perf_counter() - attempt_started),
                    restart_index=int(restart_index),
                    collision_valid=bool(collision_valid),
                    within_tolerance=within_tolerance,
                    collision_clearance_m=clearance,
                    score=float(score),
                )
            )
            if converged and last_position_error <= pos_tol and last_orientation_error <= ori_tol:
                # Keep exploring restarts for alternative candidates within the
                # bounded deadline; latency remains bounded by timeout_s.
                continue
        candidates.sort(
            key=lambda candidate: (
                0 if candidate.collision_valid and candidate.within_tolerance else 1,
                0 if candidate.within_tolerance else 1,
                candidate.score,
                candidate.restart_index,
            )
        )
        success_candidates = [
            candidate
            for candidate in candidates
            if candidate.collision_valid and candidate.within_tolerance
        ]
        runtime = time.perf_counter() - started
        if success_candidates:
            best = success_candidates[0]
            return IkResult(
                success=True,
                solution=best.joint_positions.copy(),
                position_error_m=best.position_error_m,
                orientation_error_rad=best.orientation_error_rad,
                iterations=best.iterations,
                runtime_s=runtime,
                restarts_used=restarts_used,
                failure_reason=FailureReason.NONE,
                message=(
                    f"IK converged in {best.iterations} iterations (restart "
                    f"{best.restart_index + 1}) with residual "
                    f"{best.position_error_m * 1000:.3f} mm / "
                    f"{best.orientation_error_rad:.5f} rad"
                ),
                candidates=tuple(candidates),
                collision_valid=True,
                collision_clearance_m=best.collision_clearance_m,
            )
        converged_candidates = [c for c in candidates if c.within_tolerance]
        if timed_out:
            failure_reason = FailureReason.TIMEOUT
            message = f"IK timed out after {runtime * 1000:.1f} ms"
        elif solver_failed and not candidates:
            failure_reason = FailureReason.SOLVER_FAILURE
            message = f"IK solver failure: {solver_failure_message or 'unknown error'}"
        elif converged_candidates:
            failure_reason = FailureReason.COLLISION_INVALID
            message = "IK converged but all candidate configurations are collision-invalid"
        elif best_position_error > max(0.02, 5.0 * pos_tol) or best_orientation_error > max(
            0.25, 5.0 * ori_tol
        ):
            failure_reason = FailureReason.UNREACHABLE
            message = (
                f"IK did not reach target; best residual {best_position_error * 1000:.2f} mm / "
                f"{best_orientation_error:.4f} rad"
            )
        else:
            failure_reason = FailureReason.ITERATION_EXHAUSTED
            message = (
                f"IK exhausted iterations; best residual {best_position_error * 1000:.2f} mm / "
                f"{best_orientation_error:.4f} rad"
            )
        return IkResult(
            success=False,
            solution=None,
            position_error_m=float(best_position_error),
            orientation_error_rad=float(best_orientation_error),
            iterations=int(max((c.iterations for c in candidates), default=0)),
            runtime_s=runtime,
            restarts_used=restarts_used,
            failure_reason=failure_reason,
            message=message,
            candidates=tuple(candidates),
            collision_valid=False,
            collision_clearance_m=None,
        )


def solve_ik(
    target_pose: Pose,
    seed_configuration: Any,
    *,
    position_tolerance_m: float | None = None,
    orientation_tolerance_rad: float | None = None,
    maximum_iterations: int | None = None,
    timeout_s: float | None = None,
    number_of_restarts: int | None = None,
    frame_id: str | None = None,
    ik_solver: IkSolver | None = None,
    checker: CollisionChecker | None = None,
    gripper_width_m: float = 0.08,
    kinematics: RobotKinematics | None = None,
    motion_cfg: MotionConfig | None = None,
    config_dir: Path | str | None = None,
) -> IkResult:
    """Functional IK interface equivalent to IkSolver.solve."""

    solver = ik_solver
    if solver is None:
        solver = IkSolver(
            kinematics=kinematics,
            motion_cfg=motion_cfg,
            config_dir=config_dir,
        )
    return solver.solve(
        target_pose,
        seed_configuration,
        frame_id=frame_id,
        position_tolerance_m=position_tolerance_m,
        orientation_tolerance_rad=orientation_tolerance_rad,
        maximum_iterations=maximum_iterations,
        timeout_s=timeout_s,
        number_of_restarts=number_of_restarts,
        checker=checker,
        gripper_width_m=gripper_width_m,
    )
