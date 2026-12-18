"""ROS-independent joint trajectory validation, interpolation, and arm controller."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .configuration import RobotConfig

ERROR_SUCCESSFUL = 0
ERROR_INVALID_GOAL = -1
ERROR_INVALID_JOINTS = -2
ERROR_OLD_HEADER_TIMESTAMP = -3
ERROR_PATH_TOLERANCE_VIOLATED = -4
ERROR_GOAL_TOLERANCE_VIOLATED = -5

ERROR_CODE_NAMES = {
    ERROR_SUCCESSFUL: "SUCCESSFUL",
    ERROR_INVALID_GOAL: "INVALID_GOAL",
    ERROR_INVALID_JOINTS: "INVALID_JOINTS",
    ERROR_OLD_HEADER_TIMESTAMP: "OLD_HEADER_TIMESTAMP",
    ERROR_PATH_TOLERANCE_VIOLATED: "PATH_TOLERANCE_VIOLATED",
    ERROR_GOAL_TOLERANCE_VIOLATED: "GOAL_TOLERANCE_VIOLATED",
}


class TrajectoryError(ValueError):
    """Trajectory validation failure carrying a standard FollowJointTrajectory code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = message


@dataclass(frozen=True)
class TrajectoryPoint:
    positions: tuple[float, ...]
    time_from_start_s: float
    velocities: tuple[float, ...] | None = None
    accelerations: tuple[float, ...] | None = None


@dataclass(frozen=True)
class TrajectorySegment:
    t_start: float
    t_end: float
    q_start: np.ndarray
    q_end: np.ndarray
    q_start_velocity: np.ndarray | None = None
    q_end_velocity: np.ndarray | None = None

    def _velocities(self) -> tuple[np.ndarray, np.ndarray]:
        start_velocity = (
            np.zeros_like(self.q_start)
            if self.q_start_velocity is None
            else np.asarray(self.q_start_velocity, dtype=float)
        )
        end_velocity = (
            np.zeros_like(self.q_end)
            if self.q_end_velocity is None
            else np.asarray(self.q_end_velocity, dtype=float)
        )
        return start_velocity, end_velocity

    def sample_full(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        duration = self.t_end - self.t_start
        if duration <= 0.0:
            return (
                self.q_end.copy(),
                np.zeros_like(self.q_end),
                np.zeros_like(self.q_end),
            )
        u = (t - self.t_start) / duration
        u = min(max(u, 0.0), 1.0)
        v_start, v_end = self._velocities()
        # Cubic Hermite with zero endpoint velocities is exactly the smoothstep
        # policy used for position-only trajectories.
        h00 = 2.0 * u * u * u - 3.0 * u * u + 1.0
        h10 = u * u * u - 2.0 * u * u + u
        h01 = -2.0 * u * u * u + 3.0 * u * u
        h11 = u * u * u - u * u
        position = (
            h00 * self.q_start
            + h10 * duration * v_start
            + h01 * self.q_end
            + h11 * duration * v_end
        )
        dh00 = (6.0 * u * u - 6.0 * u) / duration
        dh10 = 3.0 * u * u - 4.0 * u + 1.0
        dh01 = (-6.0 * u * u + 6.0 * u) / duration
        dh11 = 3.0 * u * u - 2.0 * u
        velocity = dh00 * self.q_start + dh10 * v_start + dh01 * self.q_end + dh11 * v_end
        acceleration = (
            ((12.0 * u - 6.0) / (duration * duration)) * (self.q_start - self.q_end)
            + ((6.0 * u - 4.0) / duration) * v_start
            + ((6.0 * u - 2.0) / duration) * v_end
        )
        return position, velocity, acceleration

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        position, velocity, _ = self.sample_full(t)
        return position, velocity

    def peak_velocity(self) -> np.ndarray:
        duration = self.t_end - self.t_start
        delta = self.q_end - self.q_start
        if duration <= 0.0:
            return np.zeros_like(delta)
        v_start, v_end = self._velocities()
        if not np.any(v_start) and not np.any(v_end):
            return 1.5 * np.abs(delta) / duration
        # qdot(u) is quadratic; its extrema are endpoints and possible vertex.
        c0 = v_start
        c1 = (6.0 * delta / duration) - 4.0 * v_start - 2.0 * v_end
        c2 = -(6.0 * delta / duration) + 3.0 * v_start + 3.0 * v_end
        peak = np.maximum(np.abs(c0), np.abs(c0 + c1 + c2))
        denominator = 2.0 * c2
        with np.errstate(divide="ignore", invalid="ignore"):
            vertex = np.where(np.abs(c2) > 1e-15, -c1 / denominator, -1.0)
        inside = (vertex > 0.0) & (vertex < 1.0)
        vertex_value = np.abs(c0 + c1 * vertex + c2 * vertex * vertex)
        peak = np.where(inside, np.maximum(peak, vertex_value), peak)
        return peak

    def peak_acceleration(self) -> np.ndarray:
        duration = self.t_end - self.t_start
        delta = self.q_end - self.q_start
        if duration <= 0.0:
            return np.zeros_like(delta)
        v_start, v_end = self._velocities()
        if not np.any(v_start) and not np.any(v_end):
            return 6.0 * np.abs(delta) / (duration * duration)
        # qddot(u) is linear in u, so its maximum magnitude is at an endpoint.
        accel_start = 6.0 * delta / (duration * duration) - (4.0 * v_start + 2.0 * v_end) / duration
        accel_end = -6.0 * delta / (duration * duration) + (2.0 * v_start + 4.0 * v_end) / duration
        return np.maximum(np.abs(accel_start), np.abs(accel_end))


@dataclass(frozen=True)
class ArmTrajectory:
    segments: tuple[TrajectorySegment, ...]
    duration_s: float
    final_positions: np.ndarray
    source_joint_names: tuple[str, ...]

    def sample_full(self, elapsed_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if elapsed_s <= 0.0:
            seg = self.segments[0] if self.segments else None
            if seg is None:
                return (
                    self.final_positions.copy(),
                    np.zeros_like(self.final_positions),
                    np.zeros_like(self.final_positions),
                )
            return seg.sample_full(0.0)
        if elapsed_s >= self.duration_s:
            return (
                self.final_positions.copy(),
                np.zeros_like(self.final_positions),
                np.zeros_like(self.final_positions),
            )
        for segment in self.segments:
            if segment.t_start <= elapsed_s <= segment.t_end:
                return segment.sample_full(elapsed_s)
        return (
            self.final_positions.copy(),
            np.zeros_like(self.final_positions),
            np.zeros_like(self.final_positions),
        )

    def sample(self, elapsed_s: float) -> tuple[np.ndarray, np.ndarray]:
        position, velocity, _ = self.sample_full(elapsed_s)
        return position, velocity

    def peak_velocity(self) -> np.ndarray:
        peak = np.zeros(7)
        for seg in self.segments:
            peak = np.maximum(peak, seg.peak_velocity())
        return peak

    def peak_acceleration(self) -> np.ndarray:
        peak = np.zeros(7)
        for seg in self.segments:
            peak = np.maximum(peak, seg.peak_acceleration())
        return peak


def map_joint_names(robot_cfg: RobotConfig, joint_names: list[str] | tuple[str, ...]) -> list[int]:
    """Map ROS joint names in a goal to canonical arm joint order."""
    names = list(joint_names)
    if len(set(names)) != len(names):
        raise TrajectoryError(ERROR_INVALID_JOINTS, "duplicate joint names in trajectory")
    canonical = list(robot_cfg.ros_joint_names)
    unknown = [name for name in names if name not in canonical]
    if unknown:
        raise TrajectoryError(
            ERROR_INVALID_JOINTS, f"unknown joint names: {', '.join(sorted(unknown))}"
        )
    missing = [name for name in canonical if name not in names]
    if missing:
        raise TrajectoryError(
            ERROR_INVALID_JOINTS,
            f"trajectory must include all seven arm joints; missing: {', '.join(missing)}",
        )
    if len(names) != len(canonical):
        raise TrajectoryError(ERROR_INVALID_JOINTS, "unexpected number of joint names")
    return [names.index(name) for name in canonical]


def validate_tolerance_joints(
    robot_cfg: RobotConfig,
    tolerances: list[tuple[str, float]] | None,
    default_value: float,
    *,
    context: str,
) -> np.ndarray:
    result = np.full(7, float(default_value), dtype=float)
    if not tolerances:
        return result
    canonical = list(robot_cfg.ros_joint_names)
    seen: set[str] = set()
    for name, value in tolerances:
        if name not in canonical:
            raise TrajectoryError(ERROR_INVALID_JOINTS, f"unknown joint in {context}: {name!r}")
        if name in seen:
            raise TrajectoryError(ERROR_INVALID_JOINTS, f"duplicate joint in {context}: {name!r}")
        seen.add(name)
        if not math.isfinite(value) or value < 0.0:
            raise TrajectoryError(
                ERROR_INVALID_GOAL, f"invalid tolerance for joint {name!r} in {context}"
            )
        if value > 0.0:
            result[canonical.index(name)] = float(value)
    return result


def build_arm_trajectory(
    robot_cfg: RobotConfig,
    joint_names: list[str] | tuple[str, ...],
    points: list[TrajectoryPoint],
    current_positions: np.ndarray,
    *,
    header_timestamp_s: float | None = None,
    current_sim_time_s: float | None = None,
) -> ArmTrajectory:
    reorder = map_joint_names(robot_cfg, joint_names)
    if header_timestamp_s is not None and current_sim_time_s is not None:
        if header_timestamp_s > 0.0:
            age = current_sim_time_s - header_timestamp_s
            if age > 0.5 or age < -5.0:
                raise TrajectoryError(
                    ERROR_OLD_HEADER_TIMESTAMP,
                    f"trajectory header timestamp is invalid relative to simulation time "
                    f"(age={age:.3f} s)",
                )
    if not points:
        raise TrajectoryError(ERROR_INVALID_GOAL, "trajectory contains no points")
    current = np.asarray(current_positions, dtype=float)
    if current.shape != (7,) or not np.isfinite(current).all():
        raise TrajectoryError(ERROR_INVALID_GOAL, "current robot state is invalid")
    canonical_points: list[TrajectoryPoint] = []
    previous_time = -1.0
    limits_low = np.array([pair[0] for pair in robot_cfg.joint_position_limits], dtype=float)
    limits_high = np.array([pair[1] for pair in robot_cfg.joint_position_limits], dtype=float)
    velocities = np.asarray(robot_cfg.joint_velocity_limits, dtype=float)
    accelerations = np.asarray(robot_cfg.joint_acceleration_limits, dtype=float)
    for index, point in enumerate(points):
        values = list(point.positions)
        if len(values) != len(joint_names):
            raise TrajectoryError(
                ERROR_INVALID_GOAL,
                f"point {index} has {len(values)} positions for {len(joint_names)} joints",
            )
        ordered = np.array([values[reorder[i]] for i in range(7)], dtype=float)
        if not np.isfinite(ordered).all():
            raise TrajectoryError(ERROR_INVALID_GOAL, f"point {index} contains non-finite values")
        if not math.isfinite(point.time_from_start_s):
            raise TrajectoryError(ERROR_INVALID_GOAL, f"point {index} has invalid timestamp")
        if point.time_from_start_s < 0.0:
            raise TrajectoryError(ERROR_INVALID_GOAL, f"point {index} has negative timestamp")
        if index > 0 and point.time_from_start_s <= previous_time:
            raise TrajectoryError(
                ERROR_INVALID_GOAL, "trajectory point times must be strictly increasing"
            )
        previous_time = point.time_from_start_s
        if np.any(ordered < limits_low - 1e-9) or np.any(ordered > limits_high + 1e-9):
            bad = int(np.argmax((ordered < limits_low) | (ordered > limits_high)))
            raise TrajectoryError(
                ERROR_INVALID_GOAL,
                f"point {index} violates position limits for "
                f"{robot_cfg.ros_joint_names[bad]}: {ordered[bad]:.5f}",
            )
        ordered_velocities: tuple[float, ...] | None = None
        if point.velocities is not None and len(point.velocities) > 0:
            raw_velocities = list(point.velocities)
            if len(raw_velocities) != len(joint_names):
                raise TrajectoryError(
                    ERROR_INVALID_GOAL,
                    f"point {index} has {len(raw_velocities)} velocities for "
                    f"{len(joint_names)} joints",
                )
            ordered_v = np.array([raw_velocities[reorder[i]] for i in range(7)], dtype=float)
            if not np.isfinite(ordered_v).all():
                raise TrajectoryError(
                    ERROR_INVALID_GOAL, f"point {index} contains non-finite velocities"
                )
            if np.any(np.abs(ordered_v) > velocities + 1e-6):
                joint = int(np.argmax(np.abs(ordered_v) - velocities))
                raise TrajectoryError(
                    ERROR_INVALID_GOAL,
                    f"point {index} velocity exceeds limit for "
                    f"{robot_cfg.ros_joint_names[joint]}: "
                    f"{abs(ordered_v[joint]):.4f} > {velocities[joint]:.4f} rad/s",
                )
            ordered_velocities = tuple(float(v) for v in ordered_v)
        ordered_accelerations: tuple[float, ...] | None = None
        if point.accelerations is not None and len(point.accelerations) > 0:
            raw_accelerations = list(point.accelerations)
            if len(raw_accelerations) != len(joint_names):
                raise TrajectoryError(
                    ERROR_INVALID_GOAL,
                    f"point {index} has {len(raw_accelerations)} accelerations for "
                    f"{len(joint_names)} joints",
                )
            ordered_a = np.array([raw_accelerations[reorder[i]] for i in range(7)], dtype=float)
            if not np.isfinite(ordered_a).all():
                raise TrajectoryError(
                    ERROR_INVALID_GOAL, f"point {index} contains non-finite accelerations"
                )
            if np.any(np.abs(ordered_a) > accelerations + 1e-6):
                joint = int(np.argmax(np.abs(ordered_a) - accelerations))
                raise TrajectoryError(
                    ERROR_INVALID_GOAL,
                    f"point {index} acceleration exceeds limit for "
                    f"{robot_cfg.ros_joint_names[joint]}: "
                    f"{abs(ordered_a[joint]):.4f} > {accelerations[joint]:.4f} rad/s^2",
                )
            ordered_accelerations = tuple(float(v) for v in ordered_a)
        canonical_points.append(
            TrajectoryPoint(
                positions=tuple(float(v) for v in ordered),
                time_from_start_s=float(point.time_from_start_s),
                velocities=ordered_velocities,
                accelerations=ordered_accelerations,
            )
        )

    segments: list[TrajectorySegment] = []
    first = canonical_points[0]
    first_q = np.asarray(first.positions, dtype=float)
    first_velocity = (
        np.asarray(first.velocities, dtype=float) if first.velocities is not None else None
    )
    if first.time_from_start_s == 0.0:
        start_error = float(np.max(np.abs(first_q - current)))
        if start_error > robot_cfg.start_tolerance:
            raise TrajectoryError(
                ERROR_INVALID_GOAL,
                f"trajectory starts at t=0 but differs from current state by "
                f"{start_error:.4f} rad (tolerance {robot_cfg.start_tolerance:.4f} rad)",
            )
        previous_q = first_q.copy()
        previous_velocity = first_velocity
        previous_t = 0.0
        start_index = 1
    else:
        segments.append(
            TrajectorySegment(
                t_start=0.0,
                t_end=first.time_from_start_s,
                q_start=current.copy(),
                q_end=first_q.copy(),
                q_start_velocity=None,
                q_end_velocity=first_velocity,
            )
        )
        previous_q = first_q.copy()
        previous_velocity = first_velocity
        previous_t = first.time_from_start_s
        start_index = 1
    for point in canonical_points[start_index:]:
        q = np.asarray(point.positions, dtype=float)
        point_velocity = (
            np.asarray(point.velocities, dtype=float) if point.velocities is not None else None
        )
        segments.append(
            TrajectorySegment(
                t_start=previous_t,
                t_end=point.time_from_start_s,
                q_start=previous_q.copy(),
                q_end=q.copy(),
                q_start_velocity=previous_velocity,
                q_end_velocity=point_velocity,
            )
        )
        previous_q = q.copy()
        previous_velocity = point_velocity
        previous_t = point.time_from_start_s
    if not segments:
        # Single waypoint at t=0 within start tolerance: zero-duration hold goal.
        segments.append(
            TrajectorySegment(t_start=0.0, t_end=0.0, q_start=first_q.copy(), q_end=first_q.copy())
        )
    duration = max(seg.t_end for seg in segments)
    if duration > robot_cfg.max_execution_timeout_s:
        raise TrajectoryError(
            ERROR_INVALID_GOAL,
            f"trajectory duration {duration:.3f} s exceeds execution timeout "
            f"{robot_cfg.max_execution_timeout_s:.3f} s",
        )
    for seg in segments:
        dt = seg.t_end - seg.t_start
        if dt <= 0.0:
            continue
        peak_velocity = seg.peak_velocity()
        peak_acceleration = seg.peak_acceleration()
        if np.any(peak_velocity > velocities + 1e-6):
            joint = int(np.argmax(peak_velocity - velocities))
            raise TrajectoryError(
                ERROR_INVALID_GOAL,
                f"trajectory segment exceeds velocity limit for "
                f"{robot_cfg.ros_joint_names[joint]}: "
                f"{peak_velocity[joint]:.4f} > {velocities[joint]:.4f} rad/s",
            )
        if np.any(peak_acceleration > accelerations + 1e-6):
            joint = int(np.argmax(peak_acceleration - accelerations))
            raise TrajectoryError(
                ERROR_INVALID_GOAL,
                f"trajectory segment exceeds acceleration limit for "
                f"{robot_cfg.ros_joint_names[joint]}: "
                f"{peak_acceleration[joint]:.4f} > {accelerations[joint]:.4f} rad/s^2",
            )
    return ArmTrajectory(
        segments=tuple(segments),
        duration_s=float(duration),
        final_positions=np.asarray(canonical_points[-1].positions, dtype=float),
        source_joint_names=tuple(joint_names),
    )


@dataclass
class GoalMetrics:
    goal_id: str
    control_steps: int = 0
    sum_squared_error: np.ndarray = field(default_factory=lambda: np.zeros(7))
    max_abs_error: np.ndarray = field(default_factory=lambda: np.zeros(7))
    final_abs_error: np.ndarray = field(default_factory=lambda: np.zeros(7))
    max_tracking_error_rad: float = 0.0
    final_error_rad: float = 0.0
    rmse_rad: float = 0.0
    duration_sim_s: float = 0.0
    trajectory_duration_sim_s: float = 0.0

    def update(self, desired: np.ndarray, actual: np.ndarray) -> None:
        error = np.abs(np.asarray(desired) - np.asarray(actual))
        self.control_steps += 1
        self.sum_squared_error += error * error
        self.max_abs_error = np.maximum(self.max_abs_error, error)
        self.max_tracking_error_rad = float(np.max(self.max_abs_error))

    def finalize(
        self, desired: np.ndarray, actual: np.ndarray, now_sim: float, start_sim: float
    ) -> None:
        self.final_abs_error = np.abs(np.asarray(desired) - np.asarray(actual))
        self.final_error_rad = float(np.max(self.final_abs_error))
        if self.control_steps > 0:
            self.rmse_rad = float(
                np.sqrt(float(np.sum(self.sum_squared_error)) / (7.0 * self.control_steps))
            )
        self.duration_sim_s = float(now_sim - start_sim)

    def as_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "control_steps": int(self.control_steps),
            "rmse_rad": round(self.rmse_rad, 6),
            "max_tracking_error_rad": round(self.max_tracking_error_rad, 6),
            "final_error_rad": round(self.final_error_rad, 6),
            "duration_sim_s": round(self.duration_sim_s, 6),
            "trajectory_duration_sim_s": round(self.trajectory_duration_sim_s, 6),
            "max_abs_error_per_joint_rad": [round(float(v), 6) for v in self.max_abs_error],
            "final_abs_error_per_joint_rad": [round(float(v), 6) for v in self.final_abs_error],
        }


@dataclass
class ArmGoalOutcome:
    goal_id: str
    status: str
    error_code: int
    error_string: str
    metrics: GoalMetrics | None
    sim_time_s: float
    wall_time_s: float
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "status": self.status,
            "error_code": int(self.error_code),
            "error_code_name": ERROR_CODE_NAMES.get(int(self.error_code), str(self.error_code)),
            "error_string": self.error_string,
            "sim_time_s": round(self.sim_time_s, 6),
            "wall_time_s": round(self.wall_time_s, 6),
            "metrics": self.metrics.as_dict() if self.metrics else None,
            "detail": self.detail,
        }


@dataclass
class ArmControlOutput:
    arm_ctrl: np.ndarray
    desired_positions: np.ndarray
    desired_velocities: np.ndarray
    active_goal_id: str | None
    state: str
    outcome: ArmGoalOutcome | None
    feedback_due: bool


class ArmTrajectoryController:
    """Feedback-based joint position controller owning arm control state."""

    def __init__(self, robot_cfg: RobotConfig) -> None:
        self.cfg = robot_cfg
        self._hold_q = np.asarray(robot_cfg.home_arm_qpos, dtype=float).copy()
        self._integral = np.zeros(7)
        self._active_goal_id: str | None = None
        self._active_trajectory: ArmTrajectory | None = None
        self._active_start_sim = 0.0
        self._active_started_wall = 0.0
        self._path_tolerance = np.full(7, robot_cfg.default_path_tolerance)
        self._goal_tolerance = np.full(7, robot_cfg.default_goal_tolerance)
        self._goal_time_tolerance = robot_cfg.goal_time_tolerance_s
        self._execution_timeout = robot_cfg.max_execution_timeout_s
        self._cancel_requested = False
        self._estop_stop_requested = False
        self._safety_stop_requested = False
        self._stop_hold_active = False
        self._safety_stop_reason = ""
        self._last_goal_time = 0.0
        self._last_metrics: GoalMetrics | None = None
        self._outcomes: dict[str, ArmGoalOutcome] = {}
        self._outcome_history: list[ArmGoalOutcome] = []
        self._events: list[dict[str, Any]] = []
        self._state = "HOLD"
        self._last_feedback_time = -1e9
        self._last_desired = self._hold_q.copy()
        self._last_desired_velocity = np.zeros(7)
        self._last_actual = self._hold_q.copy()
        self._last_actual_velocity = np.zeros(7)
        self._goal_counter = 0

    @property
    def state(self) -> str:
        return self._state

    @property
    def active_goal_id(self) -> str | None:
        return self._active_goal_id

    @property
    def last_metrics(self) -> GoalMetrics | None:
        return self._last_metrics

    @property
    def last_desired(self) -> np.ndarray:
        return self._last_desired.copy()

    @property
    def last_desired_velocity(self) -> np.ndarray:
        return self._last_desired_velocity.copy()

    @property
    def last_actual(self) -> np.ndarray:
        return self._last_actual.copy()

    @property
    def last_actual_velocity(self) -> np.ndarray:
        return self._last_actual_velocity.copy()

    @property
    def last_error(self) -> np.ndarray:
        return self._last_desired - self._last_actual

    def events(self) -> list[dict[str, Any]]:
        return list(self._events)

    def active_outcome(self, goal_id: str) -> ArmGoalOutcome | None:
        return self._outcomes.get(goal_id)

    def reset(self, sim_time_s: float, arm_positions: np.ndarray) -> None:
        if self._active_goal_id is not None:
            self._record_outcome(
                ArmGoalOutcome(
                    goal_id=self._active_goal_id,
                    status="CANCELLED_BY_RESET",
                    error_code=ERROR_SUCCESSFUL,
                    error_string="canceled by scenario reset",
                    metrics=self._last_metrics,
                    sim_time_s=sim_time_s,
                    wall_time_s=time.time(),
                )
            )
        self._active_goal_id = None
        self._active_trajectory = None
        self._cancel_requested = False
        self._estop_stop_requested = False
        self._safety_stop_requested = False
        self._stop_hold_active = False
        self._safety_stop_reason = ""
        self._state = "HOLD"
        self._hold_q = np.asarray(arm_positions, dtype=float).copy()
        self._integral = np.zeros(7)
        self._last_desired = self._hold_q.copy()
        self._last_desired_velocity = np.zeros(7)
        self._last_actual = self._hold_q.copy()
        self._last_actual_velocity = np.zeros(7)

    def reset_counter(self) -> None:
        self._goal_counter = 0

    def start_goal(
        self,
        goal_id: str,
        trajectory: ArmTrajectory,
        now_sim_s: float,
        arm_positions: np.ndarray,
        *,
        path_tolerance: np.ndarray,
        goal_tolerance: np.ndarray,
        goal_time_tolerance_s: float,
        execution_timeout_s: float,
    ) -> None:
        if self._active_goal_id is not None:
            raise RuntimeError("an arm goal is already active")
        self._active_goal_id = goal_id
        self._active_trajectory = trajectory
        self._active_start_sim = float(now_sim_s)
        self._active_started_wall = time.time()
        self._path_tolerance = np.asarray(path_tolerance, dtype=float).copy()
        self._goal_tolerance = np.asarray(goal_tolerance, dtype=float).copy()
        self._goal_time_tolerance = float(goal_time_tolerance_s)
        self._execution_timeout = float(execution_timeout_s)
        self._cancel_requested = False
        self._estop_stop_requested = False
        self._safety_stop_requested = False
        self._stop_hold_active = False
        self._safety_stop_reason = ""
        self._integral = np.zeros(7)
        current = np.asarray(arm_positions, dtype=float).copy()
        self._hold_q = current
        self._last_actual = current
        self._last_actual_velocity = np.zeros(7)
        self._state = "ACTIVE"
        self._last_feedback_time = -1e9
        metrics = GoalMetrics(goal_id=goal_id, trajectory_duration_sim_s=trajectory.duration_s)
        self._last_metrics = metrics
        self._outcomes.pop(goal_id, None)
        self._events.append(
            {
                "event": "arm_goal_started",
                "goal_id": goal_id,
                "sim_time_s": float(now_sim_s),
                "wall_time_s": time.time(),
                "duration_s": trajectory.duration_s,
            }
        )

    def request_cancel(self, goal_id: str | None = None) -> bool:
        if self._active_goal_id is None:
            return False
        if goal_id is not None and goal_id != self._active_goal_id:
            return False
        self._cancel_requested = True
        return True

    def request_estop_stop(self) -> None:
        self._estop_stop_requested = True
        self._stop_hold_active = False

    def request_safety_stop(self, reason: str) -> None:
        self._safety_stop_requested = True
        self._stop_hold_active = False
        self._safety_stop_reason = reason

    def release_estop_stop(self) -> None:
        self._estop_stop_requested = False
        self._safety_stop_requested = False
        self._stop_hold_active = False
        self._safety_stop_reason = ""

    def _record_outcome(self, outcome: ArmGoalOutcome) -> None:
        self._outcomes[outcome.goal_id] = outcome
        self._outcome_history.append(outcome)
        if len(self._outcome_history) > 200:
            self._outcome_history = self._outcome_history[-200:]
        if outcome.metrics is not None:
            self._last_metrics = outcome.metrics
        self._events.append(
            {
                "event": "arm_goal_finished",
                "goal_id": outcome.goal_id,
                "status": outcome.status,
                "error_code": outcome.error_code,
                "sim_time_s": outcome.sim_time_s,
                "wall_time_s": outcome.wall_time_s,
                "metrics": outcome.metrics.as_dict() if outcome.metrics else None,
            }
        )

    def _outer_control(
        self,
        q_desired: np.ndarray,
        q_actual: np.ndarray,
        dt: float,
        *,
        use_integral: bool,
    ) -> np.ndarray:
        error = q_desired - q_actual
        correction = self.cfg.outer_position_gain * error
        if use_integral:
            self._integral = np.clip(
                self._integral + error * dt,
                -self.cfg.outer_integral_limit,
                self.cfg.outer_integral_limit,
            )
            correction = correction + self.cfg.outer_integral_gain * self._integral
        else:
            self._integral = np.zeros(7)
        correction = np.clip(
            correction, -self.cfg.outer_correction_limit, self.cfg.outer_correction_limit
        )
        return q_desired + correction

    def control_step(
        self,
        now_sim_s: float,
        dt_s: float,
        arm_positions: np.ndarray,
        arm_velocities: np.ndarray,
    ) -> ArmControlOutput:
        q_actual = np.asarray(arm_positions, dtype=float).copy()
        qdot_actual = np.asarray(arm_velocities, dtype=float).copy()
        self._last_actual = q_actual
        self._last_actual_velocity = qdot_actual
        outcome: ArmGoalOutcome | None = None
        feedback_due = False

        stop_requested = self._estop_stop_requested or self._safety_stop_requested
        if stop_requested or self._active_goal_id is None:
            if stop_requested and not self._stop_hold_active:
                # Capture the hold target once on entering a stop so the outer
                # feedback controller can hold the measured position instead of
                # tracking slow gravity-induced drift.
                self._hold_q = q_actual.copy()
                self._stop_hold_active = True
            if self._active_goal_id is not None:
                # Safety stop overrides any active goal.
                metrics = self._last_metrics
                if metrics is not None:
                    metrics.finalize(
                        self._last_desired, q_actual, now_sim_s, self._active_start_sim
                    )
                is_estop = self._estop_stop_requested
                outcome = ArmGoalOutcome(
                    goal_id=self._active_goal_id,
                    status="ESTOP" if is_estop else "SAFETY_STOP",
                    error_code=ERROR_INVALID_GOAL,
                    error_string=(
                        "emergency stop interrupted trajectory execution"
                        if is_estop
                        else f"safety stop interrupted trajectory execution: "
                        f"{self._safety_stop_reason or 'safety fault'}"
                    ),
                    metrics=metrics,
                    sim_time_s=now_sim_s,
                    wall_time_s=time.time(),
                    detail={"safety_stop_reason": self._safety_stop_reason},
                )
                self._record_outcome(outcome)
                self._active_goal_id = None
                self._active_trajectory = None
                self._cancel_requested = False
                self._state = "HOLD"
            desired = self._hold_q.copy()
            desired_velocity = np.zeros(7)
            ctrl = self._outer_control(desired, q_actual, dt_s, use_integral=False)
            self._last_desired = desired
            self._last_desired_velocity = desired_velocity
            return ArmControlOutput(
                arm_ctrl=ctrl,
                desired_positions=desired,
                desired_velocities=desired_velocity,
                active_goal_id=None,
                state=self._state,
                outcome=outcome,
                feedback_due=False,
            )

        assert self._active_goal_id is not None
        assert self._active_trajectory is not None
        goal_id = self._active_goal_id
        metrics = self._last_metrics
        assert metrics is not None

        if self._cancel_requested:
            self._hold_q = q_actual.copy()
            metrics.finalize(self._last_desired, q_actual, now_sim_s, self._active_start_sim)
            outcome = ArmGoalOutcome(
                goal_id=goal_id,
                status="CANCELED",
                error_code=ERROR_SUCCESSFUL,
                error_string="trajectory canceled by client",
                metrics=metrics,
                sim_time_s=now_sim_s,
                wall_time_s=time.time(),
            )
            self._record_outcome(outcome)
            self._active_goal_id = None
            self._active_trajectory = None
            self._cancel_requested = False
            self._state = "HOLD"
            desired = self._hold_q.copy()
            desired_velocity = np.zeros(7)
            ctrl = self._outer_control(desired, q_actual, dt_s, use_integral=False)
            self._last_desired = desired
            self._last_desired_velocity = desired_velocity
            return ArmControlOutput(
                arm_ctrl=ctrl,
                desired_positions=desired,
                desired_velocities=desired_velocity,
                active_goal_id=None,
                state=self._state,
                outcome=outcome,
                feedback_due=False,
            )

        elapsed = now_sim_s - self._active_start_sim
        desired, desired_velocity = self._active_trajectory.sample(elapsed)
        error = np.abs(desired - q_actual)
        path_violation = error > self._path_tolerance + 1e-9
        if np.any(path_violation):
            joint = int(np.argmax(error - self._path_tolerance))
            metrics.update(desired, q_actual)
            metrics.finalize(desired, q_actual, now_sim_s, self._active_start_sim)
            self._hold_q = q_actual.copy()
            outcome = ArmGoalOutcome(
                goal_id=goal_id,
                status="PATH_TOLERANCE_VIOLATED",
                error_code=ERROR_PATH_TOLERANCE_VIOLATED,
                error_string=(
                    f"path tolerance violated on {self.cfg.ros_joint_names[joint]}: "
                    f"error {error[joint]:.4f} > {self._path_tolerance[joint]:.4f} rad"
                ),
                metrics=metrics,
                sim_time_s=now_sim_s,
                wall_time_s=time.time(),
                detail={"joint": self.cfg.ros_joint_names[joint], "error_rad": float(error[joint])},
            )
            self._record_outcome(outcome)
            self._active_goal_id = None
            self._active_trajectory = None
            self._state = "HOLD"
            ctrl = self._outer_control(self._hold_q, q_actual, dt_s, use_integral=False)
            self._last_desired = self._hold_q.copy()
            self._last_desired_velocity = np.zeros(7)
            return ArmControlOutput(
                arm_ctrl=ctrl,
                desired_positions=self._hold_q.copy(),
                desired_velocities=np.zeros(7),
                active_goal_id=None,
                state=self._state,
                outcome=outcome,
                feedback_due=False,
            )

        metrics.update(desired, q_actual)
        trajectory_ended = elapsed >= self._active_trajectory.duration_s - 1e-9
        if trajectory_ended:
            final_q = self._active_trajectory.final_positions
            final_error = np.abs(final_q - q_actual)
            goal_satisfied = bool(np.all(final_error <= self._goal_tolerance + 1e-9))
            if goal_satisfied:
                metrics.finalize(final_q, q_actual, now_sim_s, self._active_start_sim)
                outcome = ArmGoalOutcome(
                    goal_id=goal_id,
                    status="SUCCEEDED",
                    error_code=ERROR_SUCCESSFUL,
                    error_string="trajectory completed within goal tolerance",
                    metrics=metrics,
                    sim_time_s=now_sim_s,
                    wall_time_s=time.time(),
                )
                self._record_outcome(outcome)
                self._hold_q = final_q.copy()
                self._active_goal_id = None
                self._active_trajectory = None
                self._state = "HOLD"
                desired = self._hold_q.copy()
                ctrl = self._outer_control(desired, q_actual, dt_s, use_integral=False)
                self._last_desired = desired
                self._last_desired_velocity = np.zeros(7)
                return ArmControlOutput(
                    arm_ctrl=ctrl,
                    desired_positions=desired,
                    desired_velocities=np.zeros(7),
                    active_goal_id=None,
                    state=self._state,
                    outcome=outcome,
                    feedback_due=False,
                )
            goal_deadline = (
                self._active_start_sim
                + self._active_trajectory.duration_s
                + self._goal_time_tolerance
            )
            execution_deadline = self._active_start_sim + self._execution_timeout
            if now_sim_s >= goal_deadline or now_sim_s >= execution_deadline:
                joint = int(np.argmax(final_error - self._goal_tolerance))
                metrics.finalize(final_q, q_actual, now_sim_s, self._active_start_sim)
                reason = (
                    "execution timeout exceeded"
                    if now_sim_s >= execution_deadline and now_sim_s < goal_deadline
                    else "goal tolerance not reached within goal time tolerance"
                )
                self._hold_q = q_actual.copy()
                outcome = ArmGoalOutcome(
                    goal_id=goal_id,
                    status="GOAL_TOLERANCE_VIOLATED",
                    error_code=ERROR_GOAL_TOLERANCE_VIOLATED,
                    error_string=(
                        f"{reason}: {self.cfg.ros_joint_names[joint]} final error "
                        f"{final_error[joint]:.4f} > {self._goal_tolerance[joint]:.4f} rad"
                    ),
                    metrics=metrics,
                    sim_time_s=now_sim_s,
                    wall_time_s=time.time(),
                    detail={
                        "joint": self.cfg.ros_joint_names[joint],
                        "final_error_rad": float(final_error[joint]),
                    },
                )
                self._record_outcome(outcome)
                self._active_goal_id = None
                self._active_trajectory = None
                self._state = "HOLD"
                ctrl = self._outer_control(self._hold_q, q_actual, dt_s, use_integral=False)
                self._last_desired = self._hold_q.copy()
                self._last_desired_velocity = np.zeros(7)
                return ArmControlOutput(
                    arm_ctrl=ctrl,
                    desired_positions=self._hold_q.copy(),
                    desired_velocities=np.zeros(7),
                    active_goal_id=None,
                    state=self._state,
                    outcome=outcome,
                    feedback_due=False,
                )
            desired = final_q.copy()
            desired_velocity = np.zeros(7)

        ctrl = self._outer_control(desired, q_actual, dt_s, use_integral=True)
        self._last_desired = desired.copy()
        self._last_desired_velocity = desired_velocity.copy()
        if now_sim_s - self._last_feedback_time >= self.cfg.feedback_publish_period_s - 1e-9:
            feedback_due = True
            self._last_feedback_time = now_sim_s
        return ArmControlOutput(
            arm_ctrl=ctrl,
            desired_positions=desired,
            desired_velocities=desired_velocity,
            active_goal_id=goal_id,
            state=self._state,
            outcome=outcome,
            feedback_due=feedback_due,
        )
