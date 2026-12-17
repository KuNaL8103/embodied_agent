"""Final trajectory validation, controller-reference sampling, and stale-plan checks."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from embodied_sim.configuration import RobotConfig
from embodied_sim.trajectory_controller import (
    TrajectoryError,
    TrajectoryPoint,
    build_arm_trajectory,
)

from .collision_checker import CollisionChecker
from .configuration import MotionConfig
from .planning_types import (
    FailureReason,
    TimedTrajectory,
    TrajectoryValidationResult,
)


class TrajectoryValidator:
    """Validate structure, limits, controller interpolation, collision, and freshness."""

    def __init__(self, robot_cfg: RobotConfig, motion_cfg: MotionConfig) -> None:
        self.robot_cfg = robot_cfg
        self.motion_cfg = motion_cfg
        self.canonical_names = tuple(robot_cfg.ros_joint_names)
        self.joint_limits_low = np.array(
            [pair[0] for pair in robot_cfg.joint_position_limits], dtype=float
        )
        self.joint_limits_high = np.array(
            [pair[1] for pair in robot_cfg.joint_position_limits], dtype=float
        )
        self.velocity_limits = np.asarray(robot_cfg.joint_velocity_limits, dtype=float)
        self.acceleration_limits = np.asarray(robot_cfg.joint_acceleration_limits, dtype=float)

    def _failure(
        self,
        reason: FailureReason,
        message: str,
        checks: dict[str, bool],
        metrics: dict[str, float],
        errors: list[str],
    ) -> TrajectoryValidationResult:
        checks.setdefault("valid", False)
        return TrajectoryValidationResult(
            valid=False,
            failure_reason=reason,
            message=message,
            checks=dict(checks),
            metrics=dict(metrics),
            errors=tuple(errors),
        )

    def _canonicalize_names(
        self, joint_names: tuple[str, ...]
    ) -> tuple[list[int] | None, FailureReason, str]:
        names = list(joint_names)
        if len(set(names)) != len(names):
            return None, FailureReason.INVALID_TRAJECTORY, "duplicate joint names in trajectory"
        unknown = [name for name in names if name not in self.canonical_names]
        if unknown:
            return (
                None,
                FailureReason.INVALID_TRAJECTORY,
                f"unknown joint names: {', '.join(sorted(unknown))}",
            )
        missing = [name for name in self.canonical_names if name not in names]
        if missing:
            return (
                None,
                FailureReason.INVALID_TRAJECTORY,
                f"trajectory is missing joints: {', '.join(missing)}",
            )
        if len(names) != len(self.canonical_names):
            return None, FailureReason.INVALID_TRAJECTORY, "unexpected number of joint names"
        # Map canonical column index -> source column index.
        reorder = [names.index(name) for name in self.canonical_names]
        return reorder, FailureReason.NONE, ""

    def validate(
        self,
        trajectory: TimedTrajectory,
        *,
        checker: CollisionChecker | None = None,
        expected_scene_version: int | None = None,
        current_scene_version: int | None = None,
        expected_reset_generation: int | None = None,
        current_reset_generation: int | None = None,
        actual_joint_positions: Any = None,
        start_tolerance_rad: float | None = None,
        validate_collision: bool = True,
        gripper_width_m: float = 0.08,
    ) -> TrajectoryValidationResult:
        checks: dict[str, bool] = {
            "joint_ordering": False,
            "dimensions": False,
            "finite_values": False,
            "monotonic_timestamps": False,
            "timing_consistency": False,
            "position_limits": False,
            "velocity_limits": False,
            "acceleration_limits": False,
            "start_state_consistency": False,
            "endpoint_consistency": False,
            "controller_reference": False,
            "collision_free": False,
            "scene_version": False,
            "reset_generation": False,
        }
        metrics: dict[str, float] = {}
        errors: list[str] = []

        # Freshness checks first.
        if expected_scene_version is not None:
            current = current_scene_version
            if current is None and checker is not None:
                current = checker.scene_version
            if current is None or int(current) != int(expected_scene_version):
                checks["scene_version"] = False
                errors.append(
                    f"planning scene changed: expected version {expected_scene_version}, "
                    f"current {current}"
                )
                return self._failure(
                    FailureReason.SCENE_CHANGED,
                    errors[-1],
                    checks,
                    metrics,
                    errors,
                )
            checks["scene_version"] = True
        else:
            checks["scene_version"] = True
        if expected_reset_generation is not None:
            current_gen = current_reset_generation
            if current_gen is None and checker is not None:
                current_gen = checker.reset_generation
            if current_gen is None or int(current_gen) != int(expected_reset_generation):
                checks["reset_generation"] = False
                errors.append(
                    f"simulation reset generation changed: expected "
                    f"{expected_reset_generation}, current {current_gen}"
                )
                return self._failure(
                    FailureReason.RESET,
                    errors[-1],
                    checks,
                    metrics,
                    errors,
                )
            checks["reset_generation"] = True
        else:
            checks["reset_generation"] = True

        reorder, reason, message = self._canonicalize_names(trajectory.joint_names)
        if reorder is None:
            errors.append(message)
            return self._failure(reason, message, checks, metrics, errors)
        checks["joint_ordering"] = True
        times = np.asarray(trajectory.times_s, dtype=float)
        positions_raw = np.asarray(trajectory.positions, dtype=float)
        velocities_raw = np.asarray(trajectory.velocities, dtype=float)
        accelerations_raw = (
            None
            if trajectory.accelerations is None
            else np.asarray(trajectory.accelerations, dtype=float)
        )
        if (
            times.ndim != 1
            or positions_raw.ndim != 2
            or positions_raw.shape[1] != 7
            or velocities_raw.shape != positions_raw.shape
            or (accelerations_raw is not None and accelerations_raw.shape != positions_raw.shape)
            or times.shape[0] != positions_raw.shape[0]
            or positions_raw.shape[0] < 1
        ):
            errors.append(
                "trajectory dimensions invalid: "
                f"times={times.shape}, positions={positions_raw.shape}, "
                f"velocities={velocities_raw.shape}, "
                f"accelerations={None if accelerations_raw is None else accelerations_raw.shape}"
            )
            return self._failure(
                FailureReason.INVALID_TRAJECTORY, errors[-1], checks, metrics, errors
            )
        if len(reorder) != 7:
            errors.append("joint name mapping invalid")
            return self._failure(
                FailureReason.INVALID_TRAJECTORY, errors[-1], checks, metrics, errors
            )
        positions = positions_raw[:, reorder]
        velocities = velocities_raw[:, reorder]
        accelerations = accelerations_raw[:, reorder] if accelerations_raw is not None else None
        checks["dimensions"] = True
        finite = bool(
            np.isfinite(times).all()
            and np.isfinite(positions).all()
            and np.isfinite(velocities).all()
            and (accelerations is None or np.isfinite(accelerations).all())
        )
        if not finite:
            errors.append("trajectory contains non-finite values")
            return self._failure(FailureReason.NONFINITE, errors[-1], checks, metrics, errors)
        checks["finite_values"] = True
        count = times.shape[0]
        if count > 1:
            if not bool(np.all(np.diff(times) > 0.0)):
                errors.append("timestamps must be strictly increasing")
                return self._failure(
                    FailureReason.NON_MONOTONIC_TIMESTAMP,
                    errors[-1],
                    checks,
                    metrics,
                    errors,
                )
        if times[0] < -1e-12 or abs(float(times[0])) > 1e-9:
            errors.append(f"trajectory must start at t=0, got {times[0]}")
            return self._failure(FailureReason.INVALID_TIMING, errors[-1], checks, metrics, errors)
        checks["monotonic_timestamps"] = True
        duration = float(times[-1])
        metrics["duration_s"] = duration
        if (
            not math.isfinite(trajectory.duration_s)
            or abs(float(trajectory.duration_s) - duration) > 1e-6
        ):
            errors.append(
                f"trajectory duration field {trajectory.duration_s:.6f} s does not match "
                f"last timestamp {duration:.6f} s"
            )
            return self._failure(FailureReason.INVALID_TIMING, errors[-1], checks, metrics, errors)
        if duration > self.robot_cfg.max_execution_timeout_s + 1e-9:
            errors.append(
                f"trajectory duration {duration:.3f} s exceeds execution timeout "
                f"{self.robot_cfg.max_execution_timeout_s:.3f} s"
            )
            return self._failure(FailureReason.DURATION_LIMIT, errors[-1], checks, metrics, errors)
        checks["timing_consistency"] = True
        position_ok = bool(
            np.all(positions >= self.joint_limits_low - 1e-6)
            and np.all(positions <= self.joint_limits_high + 1e-6)
        )
        if not position_ok:
            errors.append("trajectory positions violate joint limits")
            return self._failure(
                FailureReason.JOINT_LIMIT_VIOLATION, errors[-1], checks, metrics, errors
            )
        checks["position_limits"] = True
        velocity_ok = bool(np.all(np.abs(velocities) <= self.velocity_limits + 1e-6))
        if not velocity_ok:
            errors.append("trajectory point velocities violate joint velocity limits")
            return self._failure(
                FailureReason.VELOCITY_LIMIT_VIOLATION, errors[-1], checks, metrics, errors
            )
        checks["velocity_limits"] = True
        if accelerations is not None:
            acceleration_ok = bool(np.all(np.abs(accelerations) <= self.acceleration_limits + 1e-6))
        else:
            acceleration_ok = True
        if not acceleration_ok:
            errors.append("trajectory point accelerations violate joint acceleration limits")
            return self._failure(
                FailureReason.ACCELERATION_LIMIT_VIOLATION,
                errors[-1],
                checks,
                metrics,
                errors,
            )
        checks["acceleration_limits"] = True

        # Start-state consistency.
        tolerance = (
            self.robot_cfg.start_tolerance
            if start_tolerance_rad is None
            else float(start_tolerance_rad)
        )
        if not math.isfinite(tolerance) or tolerance < 0.0:
            errors.append("start_tolerance_rad must be finite and non-negative")
            return self._failure(FailureReason.INVALID_INPUT, errors[-1], checks, metrics, errors)
        start_q = positions[0].copy()
        if actual_joint_positions is not None:
            try:
                actual = np.asarray(actual_joint_positions, dtype=float)
            except (TypeError, ValueError):
                errors.append("actual joint state is not numeric")
                return self._failure(FailureReason.STALE_START, errors[-1], checks, metrics, errors)
            if actual.shape != (7,) or not np.isfinite(actual).all():
                errors.append("actual joint state is invalid")
                return self._failure(FailureReason.STALE_START, errors[-1], checks, metrics, errors)
            start_error = float(np.max(np.abs(actual - start_q)))
            metrics["start_error_rad"] = start_error
            if start_error > tolerance:
                errors.append(
                    f"actual robot state differs from planned start by {start_error:.4f} rad "
                    f"(tolerance {tolerance:.4f} rad)"
                )
                return self._failure(FailureReason.STALE_START, errors[-1], checks, metrics, errors)
            controller_start = actual.copy()
        else:
            controller_start = start_q.copy()
            metrics["start_error_rad"] = 0.0
        checks["start_state_consistency"] = True

        # Reproduce the exact downstream controller interpolation.
        try:
            points = [
                TrajectoryPoint(
                    positions=tuple(float(v) for v in positions[index]),
                    time_from_start_s=float(times[index]),
                    velocities=tuple(float(v) for v in velocities[index]),
                    accelerations=(
                        tuple(float(v) for v in accelerations[index])
                        if accelerations is not None
                        else None
                    ),
                )
                for index in range(count)
            ]
            arm_trajectory = build_arm_trajectory(
                self.robot_cfg,
                list(self.canonical_names),
                points,
                controller_start,
            )
        except TrajectoryError as exc:
            errors.append(f"controller rejected trajectory: {exc.message}")
            reason_map = {
                "velocity limit": FailureReason.VELOCITY_LIMIT_VIOLATION,
                "acceleration limit": FailureReason.ACCELERATION_LIMIT_VIOLATION,
                "position limits": FailureReason.JOINT_LIMIT_VIOLATION,
                "execution timeout": FailureReason.DURATION_LIMIT,
                "differs from current state": FailureReason.STALE_START,
            }
            lowered = exc.message.lower()
            mapped = FailureReason.INVALID_TRAJECTORY
            for token, failure_reason in reason_map.items():
                if token in lowered:
                    mapped = failure_reason
                    break
            return self._failure(mapped, errors[-1], checks, metrics, errors)
        if abs(arm_trajectory.duration_s - duration) > 1e-6:
            errors.append("controller trajectory duration differs from timed trajectory")
            return self._failure(FailureReason.INVALID_TIMING, errors[-1], checks, metrics, errors)
        end_position_error = float(np.max(np.abs(arm_trajectory.final_positions - positions[-1])))
        if end_position_error > 1e-6:
            errors.append("controller trajectory final position differs from timed trajectory")
            return self._failure(
                FailureReason.INVALID_TRAJECTORY, errors[-1], checks, metrics, errors
            )
        checks["endpoint_consistency"] = True

        # Sample the controller reference at the configured control period.
        control_period = float(self.robot_cfg.control_period_s)
        if duration <= 0.0:
            sample_times = np.array([0.0])
        else:
            sample_count = max(1, int(math.ceil(duration / control_period)))
            sample_times = np.linspace(0.0, duration, sample_count + 1)
        reference_positions = np.zeros((len(sample_times), 7), dtype=float)
        reference_velocities = np.zeros((len(sample_times), 7), dtype=float)
        reference_accelerations = np.zeros((len(sample_times), 7), dtype=float)
        for index, sample_time in enumerate(sample_times):
            pos, vel, acc = arm_trajectory.sample_full(float(sample_time))
            reference_positions[index] = pos
            reference_velocities[index] = vel
            reference_accelerations[index] = acc
        if not (
            np.isfinite(reference_positions).all()
            and np.isfinite(reference_velocities).all()
            and np.isfinite(reference_accelerations).all()
        ):
            errors.append("controller reference contains non-finite values")
            return self._failure(FailureReason.NONFINITE, errors[-1], checks, metrics, errors)
        metrics["reference_sample_count"] = float(len(sample_times))
        metrics["max_velocity_rad_s"] = float(np.max(np.abs(reference_velocities)))
        metrics["max_acceleration_rad_s2"] = float(np.max(np.abs(reference_accelerations)))
        max_reference_position_low = float(np.min(reference_positions - self.joint_limits_low))
        max_reference_position_high = float(np.min(self.joint_limits_high - reference_positions))
        if max_reference_position_low < -1e-6 or max_reference_position_high < -1e-6:
            errors.append("controller reference violates joint position limits")
            return self._failure(
                FailureReason.JOINT_LIMIT_VIOLATION, errors[-1], checks, metrics, errors
            )
        if np.any(np.abs(reference_velocities) > self.velocity_limits + 1e-6):
            joint = int(
                np.argmax(np.max(np.abs(reference_velocities), axis=0) - self.velocity_limits)
            )
            errors.append(
                f"controller reference exceeds velocity limit on joint {joint + 1}: "
                f"{np.max(np.abs(reference_velocities[:, joint])):.4f} > "
                f"{self.velocity_limits[joint]:.4f} rad/s"
            )
            return self._failure(
                FailureReason.VELOCITY_LIMIT_VIOLATION, errors[-1], checks, metrics, errors
            )
        if np.any(np.abs(reference_accelerations) > self.acceleration_limits + 1e-6):
            joint = int(
                np.argmax(
                    np.max(np.abs(reference_accelerations), axis=0) - self.acceleration_limits
                )
            )
            errors.append(
                f"controller reference exceeds acceleration limit on joint {joint + 1}: "
                f"{np.max(np.abs(reference_accelerations[:, joint])):.4f} > "
                f"{self.acceleration_limits[joint]:.4f} rad/s^2"
            )
            return self._failure(
                FailureReason.ACCELERATION_LIMIT_VIOLATION,
                errors[-1],
                checks,
                metrics,
                errors,
            )
        endpoint_error = float(np.max(np.abs(reference_positions[0] - positions[0])))
        final_reference_error = float(np.max(np.abs(reference_positions[-1] - positions[-1])))
        metrics["reference_start_error_rad"] = endpoint_error
        metrics["reference_final_error_rad"] = final_reference_error
        if endpoint_error > 1e-6 or final_reference_error > 1e-6:
            errors.append(
                "controller reference endpoints are inconsistent with timed trajectory "
                f"(start {endpoint_error:.6f}, final {final_reference_error:.6f} rad)"
            )
            return self._failure(
                FailureReason.INVALID_TRAJECTORY, errors[-1], checks, metrics, errors
            )
        checks["controller_reference"] = True

        if validate_collision:
            if checker is None:
                errors.append("collision checker is required for trajectory validation")
                return self._failure(
                    FailureReason.INVALID_TRAJECTORY, errors[-1], checks, metrics, errors
                )
            path_validation = checker.validate_path(
                [row for row in positions] if duration <= 0.0 else reference_positions,
                gripper_width_m=gripper_width_m,
            )
            metrics["min_clearance_m"] = float(path_validation.min_clearance_m)
            if not path_validation.valid:
                errors.append("trajectory collision validation failed: " + path_validation.message)
                return self._failure(
                    FailureReason.COLLISION_DETECTED, errors[-1], checks, metrics, errors
                )
            checks["collision_free"] = True
        else:
            checks["collision_free"] = True

        checks["valid"] = True
        return TrajectoryValidationResult(
            valid=True,
            failure_reason=FailureReason.NONE,
            message=(
                f"trajectory validated: duration={duration:.3f} s, "
                f"max velocity={metrics['max_velocity_rad_s']:.3f} rad/s, "
                f"max acceleration={metrics['max_acceleration_rad_s2']:.3f} rad/s^2"
            ),
            checks=checks,
            metrics=metrics,
            errors=(),
        )
