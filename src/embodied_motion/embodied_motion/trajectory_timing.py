"""TOPPRA time-parameterization with geometry-preserving validation."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from embodied_sim.configuration import RobotConfig, load_robot_config

from .collision_checker import CollisionChecker
from .configuration import MotionConfig, TimingConfig, load_motion_config
from .planning_types import (
    FailureReason,
    TimedTrajectory,
    TimingResult,
    TrajectoryValidationResult,
)
from .trajectory_validation import TrajectoryValidator


def _evaluate_polyline(
    waypoints: np.ndarray, cumulative: np.ndarray, sample_s: np.ndarray
) -> np.ndarray:
    result = np.zeros((len(sample_s), waypoints.shape[1]), dtype=float)
    for joint in range(waypoints.shape[1]):
        result[:, joint] = np.interp(sample_s, cumulative, waypoints[:, joint])
    return result


class TrajectoryTimer:
    """Convert collision-validated geometric joint paths into timed trajectories."""

    def __init__(
        self,
        robot_cfg: RobotConfig | None = None,
        motion_cfg: MotionConfig | None = None,
        *,
        config_dir: Any = None,
    ) -> None:
        self.robot_cfg = robot_cfg or load_robot_config(config_dir)
        self.motion_cfg = motion_cfg or load_motion_config(config_dir)
        self.cfg: TimingConfig = self.motion_cfg.timing
        self.validator = TrajectoryValidator(self.robot_cfg, self.motion_cfg)
        self.joint_limits_low = np.array(
            [pair[0] for pair in self.robot_cfg.joint_position_limits], dtype=float
        )
        self.joint_limits_high = np.array(
            [pair[1] for pair in self.robot_cfg.joint_position_limits], dtype=float
        )
        self.velocity_limits = np.asarray(self.robot_cfg.joint_velocity_limits, dtype=float)
        self.acceleration_limits = np.asarray(self.robot_cfg.joint_acceleration_limits, dtype=float)

    def time_parameterize(
        self,
        geometric_path: Any,
        *,
        checker: CollisionChecker | None = None,
        scene_version: int | None = None,
        validate_collision: bool = True,
        gripper_width_m: float | None = None,
    ) -> TimingResult:
        started = time.perf_counter()

        def failure(
            reason: FailureReason,
            message: str,
            *,
            validation: TrajectoryValidationResult | None = None,
            max_deviation: float = 0.0,
        ) -> TimingResult:
            return TimingResult(
                success=False,
                trajectory=None,
                failure_reason=reason,
                message=message,
                timing_time_s=float(time.perf_counter() - started),
                duration_s=0.0,
                max_spline_deviation_rad=float(max_deviation),
                validation=validation,
            )

        try:
            path_array = np.asarray(geometric_path, dtype=float)
        except (TypeError, ValueError) as exc:
            return failure(FailureReason.INVALID_PATH, f"path is not numeric: {exc}")
        if path_array.ndim != 2 or path_array.shape[1] != 7 or path_array.shape[0] < 1:
            return failure(
                FailureReason.INVALID_PATH,
                f"geometric path must have shape (N, 7), got {path_array.shape}",
            )
        if not np.isfinite(path_array).all():
            return failure(FailureReason.NONFINITE, "geometric path contains non-finite values")
        if path_array.shape[0] == 1:
            cleaned = path_array.copy()
        else:
            cleaned_rows = [path_array[0]]
            for row in path_array[1:]:
                if np.max(np.abs(row - cleaned_rows[-1])) > 1e-9:
                    cleaned_rows.append(row)
            cleaned = np.asarray(cleaned_rows, dtype=float)
        if np.any(cleaned < self.joint_limits_low - 1e-6) or np.any(
            cleaned > self.joint_limits_high + 1e-6
        ):
            return failure(
                FailureReason.JOINT_LIMIT_VIOLATION, "geometric path violates joint limits"
            )
        segment_lengths = (
            np.linalg.norm(np.diff(cleaned, axis=0), axis=1)
            if cleaned.shape[0] > 1
            else np.array([], dtype=float)
        )
        total_length = float(np.sum(segment_lengths)) if segment_lengths.size else 0.0
        effective_gripper_width = float(gripper_width_m) if gripper_width_m is not None else 0.08
        if checker is not None and validate_collision:
            geometry_validation = checker.validate_path(
                [row for row in cleaned],
                step_rad=self.cfg.validation_step_rad,
                gripper_width_m=effective_gripper_width,
            )
            if not geometry_validation.valid:
                return failure(
                    FailureReason.COLLISION_INVALID,
                    "geometric path failed collision validation: " + geometry_validation.message,
                )
        else:
            geometry_validation = None
        if total_length <= 1e-9:
            timed = TimedTrajectory(
                joint_names=tuple(self.robot_cfg.ros_joint_names),
                times_s=np.array([0.0]),
                positions=cleaned[0:1].copy(),
                velocities=np.zeros((1, 7), dtype=float),
                accelerations=np.zeros((1, 7), dtype=float),
                duration_s=0.0,
                metadata={
                    "backend": "zero_length_hold",
                    "geometric_waypoint_count": int(cleaned.shape[0]),
                    "parametrizer": self.cfg.parametrizer,
                },
            )
            validation = self.validator.validate(
                timed,
                checker=checker,
                expected_scene_version=scene_version,
                current_scene_version=scene_version,
                validate_collision=bool(validate_collision and checker is not None),
                gripper_width_m=effective_gripper_width,
            )
            if not validation.valid:
                return failure(
                    FailureReason.INVALID_TIMING,
                    "zero-length timed trajectory failed validation: " + validation.message,
                    validation=validation,
                )
            return TimingResult(
                success=True,
                trajectory=timed,
                failure_reason=FailureReason.NONE,
                message="zero-length path timed as a hold trajectory",
                timing_time_s=float(time.perf_counter() - started),
                duration_s=0.0,
                max_velocity_rad_s=np.zeros(7, dtype=float),
                max_acceleration_rad_s2=np.zeros(7, dtype=float),
                max_spline_deviation_rad=0.0,
                validation=validation,
            )

        # Densify the polyline so the cubic spline supplied to TOPPRA is nearly
        # piecewise-linear; validate the actual spline geometry before timing.
        # If spline rounding still cuts into clearance, retry with a finer
        # piecewise-linear resampling to preserve the validated geometric path.
        original_cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
        try:
            import toppra as ta
            import toppra.algorithm as algo
            import toppra.constraint as constraint
        except Exception as exc:  # noqa: BLE001
            return failure(
                FailureReason.BACKEND_ERROR,
                f"TOPPRA backend unavailable: {type(exc).__name__}: {exc}",
            )
        geometric_spline = None
        max_deviation = math.inf
        last_spline_failure = ""
        check_count = max(2, int(math.ceil(total_length / min(self.cfg.validation_step_rad, 0.02))))
        check_s = np.linspace(0.0, total_length, check_count + 1)
        original_positions = _evaluate_polyline(cleaned, original_cumulative, check_s)
        for attempt_index in range(4):
            resolution = self.cfg.path_resolution_rad / float(2**attempt_index)
            candidate_count = max(2, int(math.ceil(total_length / resolution)))
            dense_s = np.linspace(0.0, total_length, candidate_count + 1)
            dense_points = _evaluate_polyline(cleaned, original_cumulative, dense_s)
            try:
                candidate_spline = ta.SplineInterpolator(dense_s, dense_points)
            except Exception as exc:  # noqa: BLE001
                return failure(
                    FailureReason.INVALID_TIMING,
                    f"failed to construct path spline: {type(exc).__name__}: {exc}",
                )
            candidate_positions = np.asarray(candidate_spline(check_s, 0), dtype=float)
            if candidate_positions.ndim == 2 and candidate_positions.shape[0] != len(check_s):
                candidate_positions = candidate_positions.T
            candidate_deviation = float(
                np.max(np.linalg.norm(candidate_positions - original_positions, axis=1))
            )
            if candidate_deviation > self.cfg.max_spline_deviation_rad:
                last_spline_failure = (
                    f"path spline deviates from geometric path by {candidate_deviation:.5f} rad "
                    f"(limit {self.cfg.max_spline_deviation_rad:.5f} rad)"
                )
                continue
            if checker is not None and validate_collision:
                spline_validation = checker.validate_path(
                    [row for row in candidate_positions],
                    step_rad=self.cfg.validation_step_rad,
                    gripper_width_m=effective_gripper_width,
                )
                if not spline_validation.valid:
                    last_spline_failure = (
                        "interpolated spline path failed collision validation: "
                        + spline_validation.message
                    )
                    max_deviation = candidate_deviation
                    continue
            geometric_spline = candidate_spline
            max_deviation = candidate_deviation
            break
        if geometric_spline is None:
            reason = (
                FailureReason.COLLISION_INVALID
                if "collision" in last_spline_failure
                else FailureReason.INVALID_TIMING
            )
            return failure(
                reason,
                f"path interpolation rejected after conservative resampling retries: "
                f"{last_spline_failure}",
                max_deviation=max_deviation,
            )
        scale = float(self.cfg.limit_scale)
        velocity_limits = self.velocity_limits * scale
        acceleration_limits = self.acceleration_limits * scale
        velocity_constraint = constraint.JointVelocityConstraint(
            np.column_stack([-velocity_limits, velocity_limits])
        )
        acceleration_constraint = constraint.JointAccelerationConstraint(
            np.column_stack([-acceleration_limits, acceleration_limits])
        )
        grid_count = max(
            101,
            min(501, int(math.ceil(total_length / self.cfg.validation_step_rad)) + 1),
        )
        gridpoints = np.linspace(0.0, total_length, grid_count)
        try:
            instance = algo.TOPPRA(
                [velocity_constraint, acceleration_constraint],
                geometric_spline,
                gridpoints=gridpoints,
                solver_wrapper=self.cfg.solver_wrapper,
                parametrizer=self.cfg.parametrizer,
            )
            trajectory = instance.compute_trajectory(0.0, 0.0)
        except Exception as exc:  # noqa: BLE001
            return failure(
                FailureReason.INFEASIBLE_TIMING,
                f"TOPPRA timing failed: {type(exc).__name__}: {exc}",
                max_deviation=max_deviation,
            )
        if trajectory is None:
            return failure(
                FailureReason.INFEASIBLE_TIMING,
                "TOPPRA returned no feasible time parameterization",
                max_deviation=max_deviation,
            )
        duration = float(trajectory.duration)
        if not math.isfinite(duration) or duration <= 0.0:
            return failure(
                FailureReason.INVALID_TIMING,
                f"TOPPRA returned invalid duration {duration!r}",
                max_deviation=max_deviation,
            )
        if duration > min(self.cfg.max_duration_s, self.robot_cfg.max_execution_timeout_s) + 1e-9:
            return failure(
                FailureReason.DURATION_LIMIT,
                f"timed trajectory duration {duration:.3f} s exceeds limit "
                f"{min(self.cfg.max_duration_s, self.robot_cfg.max_execution_timeout_s):.3f} s",
                max_deviation=max_deviation,
            )

        def _as_rows(values: np.ndarray, count: int) -> np.ndarray:
            array = np.asarray(values, dtype=float)
            if array.ndim == 1:
                array = array.reshape(-1, 1)
            if array.shape[0] != count and array.shape[1] == count:
                array = array.T
            return array

        dense_time_count = max(1, int(math.ceil(duration / self.cfg.validation_sample_period_s)))
        dense_times = np.linspace(0.0, duration, dense_time_count + 1)
        try:
            dense_positions = _as_rows(
                np.asarray(trajectory.eval(dense_times), dtype=float), len(dense_times)
            )
            dense_velocities = _as_rows(
                np.asarray(trajectory.evald(dense_times), dtype=float), len(dense_times)
            )
            dense_accelerations = _as_rows(
                np.asarray(trajectory.evaldd(dense_times), dtype=float), len(dense_times)
            )
        except Exception as exc:  # noqa: BLE001
            return failure(
                FailureReason.INVALID_TIMING,
                f"failed to sample TOPPRA trajectory: {type(exc).__name__}: {exc}",
                max_deviation=max_deviation,
            )
        if not (
            np.isfinite(dense_positions).all()
            and np.isfinite(dense_velocities).all()
            and np.isfinite(dense_accelerations).all()
        ):
            return failure(
                FailureReason.NONFINITE,
                "TOPPRA sampled trajectory contains non-finite values",
                max_deviation=max_deviation,
            )
        max_velocity = np.max(np.abs(dense_velocities), axis=0)
        max_acceleration = np.max(np.abs(dense_accelerations), axis=0)
        # TOPPRA's discretized constraints can slightly overshoot between grid
        # points for curved/cornered spline paths. Apply a conservative uniform
        # time scaling (same geometric path) until dense sampled limits hold.
        toppra_scale = 1.0
        velocity_ratio = float(np.max(max_velocity / self.velocity_limits))
        acceleration_ratio = math.sqrt(float(np.max(max_acceleration / self.acceleration_limits)))
        if velocity_ratio > 1.0 + 1e-6:
            toppra_scale = max(toppra_scale, velocity_ratio * 1.02)
        if acceleration_ratio > 1.0 + 1e-6:
            toppra_scale = max(toppra_scale, acceleration_ratio * 1.02)
        if np.any(dense_positions < self.joint_limits_low - 1e-6) or np.any(
            dense_positions > self.joint_limits_high + 1e-6
        ):
            return failure(
                FailureReason.JOINT_LIMIT_VIOLATION,
                "TOPPRA trajectory violates joint position limits",
                max_deviation=max_deviation,
            )
        start_error = float(np.max(np.abs(dense_positions[0] - cleaned[0])))
        end_error = float(np.max(np.abs(dense_positions[-1] - cleaned[-1])))
        if start_error > 1e-4 or end_error > 1e-4:
            return failure(
                FailureReason.INVALID_TIMING,
                f"TOPPRA endpoints differ from path endpoints (start {start_error:.5f}, "
                f"end {end_error:.5f} rad)",
                max_deviation=max_deviation,
            )
        # Resample the timed trajectory uniformly at the configured ROS point
        # period, rounded to integer nanoseconds so downstream ROS conversion is
        # exact. Then verify the cubic-Hermite controller interpolation; if its
        # smoothing of TOPPRA acceleration switches exceeds a physical limit,
        # apply a uniform conservative time scaling (positions unchanged).
        point_count = max(1, int(math.ceil(duration / self.motion_cfg.trajectory_sample_period_s)))
        point_times = np.linspace(0.0, duration, point_count + 1)
        try:
            point_positions = _as_rows(
                np.asarray(trajectory.eval(point_times), dtype=float), len(point_times)
            )
            point_velocities = _as_rows(
                np.asarray(trajectory.evald(point_times), dtype=float), len(point_times)
            )
            point_accelerations = _as_rows(
                np.asarray(trajectory.evaldd(point_times), dtype=float), len(point_times)
            )
        except Exception as exc:  # noqa: BLE001
            return failure(
                FailureReason.INVALID_TIMING,
                f"failed to sample ROS trajectory points: {type(exc).__name__}: {exc}",
                max_deviation=max_deviation,
            )

        def _controller_required_scale(
            times: np.ndarray, positions: np.ndarray, velocities: np.ndarray
        ) -> float:
            if len(times) < 2:
                return 1.0
            from embodied_sim.trajectory_controller import TrajectorySegment

            required = 1.0
            for index in range(len(times) - 1):
                duration_segment = float(times[index + 1] - times[index])
                if duration_segment <= 0.0:
                    return math.inf
                segment = TrajectorySegment(
                    t_start=float(times[index]),
                    t_end=float(times[index + 1]),
                    q_start=positions[index],
                    q_end=positions[index + 1],
                    q_start_velocity=velocities[index],
                    q_end_velocity=velocities[index + 1],
                )
                peak_v = segment.peak_velocity()
                peak_a = segment.peak_acceleration()
                if np.any(peak_v > self.velocity_limits + 1e-9):
                    required = max(
                        required,
                        float(np.max(peak_v / np.maximum(self.velocity_limits, 1e-9))),
                    )
                if np.any(peak_a > self.acceleration_limits + 1e-9):
                    required = max(
                        required,
                        float(
                            math.sqrt(np.max(peak_a / np.maximum(self.acceleration_limits, 1e-9)))
                        ),
                    )
            return required

        point_times = point_times * toppra_scale
        point_velocities = point_velocities / toppra_scale
        point_accelerations = point_accelerations / (toppra_scale * toppra_scale)
        initial_scale = _controller_required_scale(point_times, point_positions, point_velocities)
        controller_scale = 1.0
        if not math.isfinite(initial_scale):
            return failure(
                FailureReason.INVALID_TIMING,
                "degenerate timed sampling intervals for controller compatibility",
                max_deviation=max_deviation,
            )
        if initial_scale > 1.0 + 1e-9:
            controller_scale = initial_scale * 1.02
        # Conservative headroom for the downstream feedback controller's
        # measured tracking lag; geometry is unchanged and limits are tightened.
        controller_scale *= 2.0
        max_duration_limit = min(self.cfg.max_duration_s, self.robot_cfg.max_execution_timeout_s)
        timed: TimedTrajectory | None = None
        validation: TrajectoryValidationResult | None = None
        # point_times/velocities/accelerations currently include toppra_scale.
        for attempt in range(5):
            times_ns = np.round(point_times * controller_scale * 1e9).astype(np.int64)
            for index in range(1, len(times_ns)):
                if times_ns[index] <= times_ns[index - 1]:
                    times_ns[index] = times_ns[index - 1] + 1
            times_final = times_ns.astype(float) * 1e-9
            velocities_final = point_velocities / controller_scale
            accelerations_final = point_accelerations / (controller_scale * controller_scale)
            duration_final = float(times_final[-1])
            if duration_final > max_duration_limit + 1e-9:
                return failure(
                    FailureReason.DURATION_LIMIT,
                    f"controller-compatible trajectory duration {duration_final:.3f} s exceeds "
                    f"limit {max_duration_limit:.3f} s",
                    max_deviation=max_deviation,
                )
            timed = TimedTrajectory(
                joint_names=tuple(self.robot_cfg.ros_joint_names),
                times_s=times_final,
                positions=point_positions,
                velocities=velocities_final,
                accelerations=accelerations_final,
                duration_s=duration_final,
                metadata={
                    "backend": "toppra",
                    "parametrizer": self.cfg.parametrizer,
                    "solver_wrapper": self.cfg.solver_wrapper,
                    "limit_scale": scale,
                    "toppra_time_scale": float(toppra_scale),
                    "controller_time_scale": float(toppra_scale * controller_scale),
                    "geometric_waypoint_count": int(cleaned.shape[0]),
                    "spline_grid_count": int(grid_count),
                    "max_spline_deviation_rad": max_deviation,
                },
            )
            validation = self.validator.validate(
                timed,
                checker=checker,
                expected_scene_version=scene_version,
                current_scene_version=scene_version,
                validate_collision=bool(validate_collision and checker is not None),
                gripper_width_m=effective_gripper_width,
            )
            if validation.valid:
                break
            controller_limit_failure = (
                validation.failure_reason
                in (
                    FailureReason.VELOCITY_LIMIT_VIOLATION,
                    FailureReason.ACCELERATION_LIMIT_VIOLATION,
                )
                and "controller rejected" in validation.message
            )
            if not controller_limit_failure or attempt == 4:
                return failure(
                    FailureReason.INVALID_TIMING,
                    "post-timing validation failed: " + validation.message,
                    validation=validation,
                    max_deviation=max_deviation,
                )
            extra = _controller_required_scale(times_final, point_positions, velocities_final)
            if not math.isfinite(extra) or extra <= 1.0:
                extra = 1.02
            controller_scale *= extra * 1.02
        assert timed is not None and validation is not None
        final_max_velocity = np.max(np.abs(timed.velocities), axis=0)
        final_max_acceleration = np.max(np.abs(timed.accelerations), axis=0)
        return TimingResult(
            success=True,
            trajectory=timed,
            failure_reason=FailureReason.NONE,
            message=(
                f"TOPPRA trajectory generated: {timed.duration_s:.3f} s "
                f"(conservative time scale {toppra_scale * controller_scale:.3f}), "
                f"{len(timed.times_s)} points, max velocity "
                f"{np.max(final_max_velocity):.3f} rad/s, max acceleration "
                f"{np.max(final_max_acceleration):.3f} rad/s^2"
            ),
            timing_time_s=float(time.perf_counter() - started),
            duration_s=float(timed.duration_s),
            max_velocity_rad_s=final_max_velocity,
            max_acceleration_rad_s2=final_max_acceleration,
            max_spline_deviation_rad=max_deviation,
            validation=validation,
        )
