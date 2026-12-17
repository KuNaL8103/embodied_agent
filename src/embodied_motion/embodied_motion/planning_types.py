"""Typed data structures shared across the ROS-independent motion library."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from embodied_sim.transforms import (
    matrix_to_quat_xyzw,
    normalize_quat_xyzw,
    quat_wxyz_to_matrix,
    quat_xyzw_to_wxyz,
)


class FailureReason(StrEnum):
    NONE = "NONE"
    INVALID_POSE = "INVALID_POSE"
    INVALID_FRAME = "INVALID_FRAME"
    INVALID_SEED = "INVALID_SEED"
    INVALID_START = "INVALID_START"
    INVALID_GOAL = "INVALID_GOAL"
    START_IN_COLLISION = "START_IN_COLLISION"
    GOAL_IN_COLLISION = "GOAL_IN_COLLISION"
    JOINT_LIMIT_VIOLATION = "JOINT_LIMIT_VIOLATION"
    JOINT_DISCONTINUITY = "JOINT_DISCONTINUITY"
    UNREACHABLE = "UNREACHABLE"
    SOLVER_FAILURE = "SOLVER_FAILURE"
    ITERATION_EXHAUSTED = "ITERATION_EXHAUSTED"
    CONVERGENCE_FAILED = "CONVERGENCE_FAILED"
    TIMEOUT = "TIMEOUT"
    COLLISION_INVALID = "COLLISION_INVALID"
    COLLISION_DETECTED = "COLLISION_DETECTED"
    IK_FAILED = "IK_FAILED"
    NO_PATH = "NO_PATH"
    SCENE_CHANGED = "SCENE_CHANGED"
    STALE_START = "STALE_START"
    RESET = "RESET"
    INVALID_PATH = "INVALID_PATH"
    INVALID_TRAJECTORY = "INVALID_TRAJECTORY"
    INVALID_TIMING = "INVALID_TIMING"
    INFEASIBLE_TIMING = "INFEASIBLE_TIMING"
    DURATION_LIMIT = "DURATION_LIMIT"
    NONFINITE = "NONFINITE"
    DEGENERATE_PATH = "DEGENERATE_PATH"
    NON_MONOTONIC_TIMESTAMP = "NON_MONOTONIC_TIMESTAMP"
    VELOCITY_LIMIT_VIOLATION = "VELOCITY_LIMIT_VIOLATION"
    ACCELERATION_LIMIT_VIOLATION = "ACCELERATION_LIMIT_VIOLATION"
    BACKEND_ERROR = "BACKEND_ERROR"
    PLANNER_BUSY = "PLANNER_BUSY"
    INVALID_GEOMETRY = "INVALID_GEOMETRY"
    INVALID_PROVENANCE = "INVALID_PROVENANCE"
    UNSUPPORTED_FRAME = "UNSUPPORTED_FRAME"
    OBJECT_EXISTS = "OBJECT_EXISTS"
    OBJECT_NOT_FOUND = "OBJECT_NOT_FOUND"
    INVALID_SCENE = "INVALID_SCENE"
    INVALID_INPUT = "INVALID_INPUT"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class GeometryType(StrEnum):
    BOX = "box"
    OBB = "obb"
    SPHERE = "sphere"
    CYLINDER = "cylinder"


class Provenance(StrEnum):
    STATIC_CONFIG = "static_config"
    CONTROLLED_FIXTURE = "controlled_fixture"
    PERCEPTION_ESTIMATE = "perception_estimate"
    CARRIED_ESTIMATE = "carried_estimate"


class ExecutionStatus(StrEnum):
    SUCCEEDED = "SUCCEEDED"
    GOAL_REJECTED = "GOAL_REJECTED"
    INVALID_TRAJECTORY = "INVALID_TRAJECTORY"
    STALE_START = "STALE_START"
    SCENE_CHANGED = "SCENE_CHANGED"
    TRACKING_ERROR = "TRACKING_ERROR"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"
    ESTOPPED = "ESTOPPED"
    COLLISION = "COLLISION"
    RESET = "RESET"
    SERVER_UNAVAILABLE = "SERVER_UNAVAILABLE"
    STATE_STALE = "STATE_STALE"


@dataclass(frozen=True)
class Pose:
    """Rigid pose: position in meters and normalized ROS-order quaternion (x, y, z, w)."""

    position_m: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        if len(self.position_m) != 3:
            raise ValueError("pose position must have three components")
        values = tuple(float(v) for v in self.position_m)
        if any(not math.isfinite(v) for v in values):
            raise ValueError("pose position must be finite")
        if len(self.orientation_xyzw) != 4:
            raise ValueError("pose quaternion must have four components")
        raw_quat = tuple(float(v) for v in self.orientation_xyzw)
        if any(not math.isfinite(v) for v in raw_quat):
            raise ValueError("pose quaternion must be finite")
        if sum(v * v for v in raw_quat) <= 1e-12:
            raise ValueError("pose quaternion must be non-zero")
        normalized = normalize_quat_xyzw(raw_quat)
        object.__setattr__(self, "position_m", values)
        object.__setattr__(self, "orientation_xyzw", normalized)

    @classmethod
    def from_matrix(cls, position_m: Any, rotation_matrix: Any) -> Pose:
        position = np.asarray(position_m, dtype=float).reshape(3)
        rotation = np.asarray(rotation_matrix, dtype=float).reshape(3, 3)
        if not np.isfinite(position).all() or not np.isfinite(rotation).all():
            raise ValueError("pose components must be finite")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
            raise ValueError("rotation matrix is not orthonormal")
        if np.linalg.det(rotation) < 0.0:
            raise ValueError("rotation matrix must be right-handed")
        quat = matrix_to_quat_xyzw(rotation)
        return cls(
            tuple(float(v) for v in position),  # type: ignore[arg-type]
            quat,
        )

    @property
    def position(self) -> np.ndarray:
        return np.asarray(self.position_m, dtype=float)

    @property
    def quaternion_xyzw(self) -> np.ndarray:
        return np.asarray(self.orientation_xyzw, dtype=float)

    def rotation_matrix(self) -> np.ndarray:
        return quat_wxyz_to_matrix(quat_xyzw_to_wxyz(self.orientation_xyzw))

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_m": [float(v) for v in self.position_m],
            "orientation_xyzw": [float(v) for v in self.orientation_xyzw],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Pose:
        if not isinstance(payload, dict):
            raise ValueError("pose must be a mapping")
        position = payload.get("position_m", payload.get("position"))
        orientation = payload.get(
            "orientation_xyzw", payload.get("orientation", (0.0, 0.0, 0.0, 1.0))
        )
        if not isinstance(position, (list, tuple)) or not isinstance(orientation, (list, tuple)):
            raise ValueError("pose requires position_m and orientation_xyzw sequences")
        return cls(tuple(float(v) for v in position), tuple(float(v) for v in orientation))  # type: ignore[arg-type]


def compose_pose(first: Pose, second: Pose) -> Pose:
    """Return first ∘ second (second expressed in first's local frame)."""
    r1 = first.rotation_matrix()
    r2 = second.rotation_matrix()
    position = first.position + r1 @ second.position
    rotation = r1 @ r2
    return Pose.from_matrix(position, rotation)


def inverse_pose(pose: Pose) -> Pose:
    rotation = pose.rotation_matrix()
    position = -(rotation.T @ pose.position)
    return Pose.from_matrix(position, rotation.T)


def orientation_error_rad(current_rotation: np.ndarray, target_rotation: np.ndarray) -> float:
    """Geodesic rotation error in radians (robust near zero and pi)."""
    relative = np.asarray(current_rotation, dtype=float).T @ np.asarray(
        target_rotation, dtype=float
    )
    sine = 0.5 * float(
        np.linalg.norm(
            [
                relative[2, 1] - relative[1, 2],
                relative[0, 2] - relative[2, 0],
                relative[1, 0] - relative[0, 1],
            ]
        )
    )
    cosine = 0.5 * float(np.trace(relative) - 1.0)
    return float(math.atan2(sine, max(-1.0, min(1.0, cosine))))


@dataclass(frozen=True)
class CollisionCheckResult:
    valid: bool
    min_clearance_m: float
    self_clearance_m: float
    environment_clearance_m: float
    carried_clearance_m: float | None
    violating_category: str | None = None
    violating_pair: str | None = None
    required_clearances_m: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "min_clearance_m": self.min_clearance_m,
            "self_clearance_m": self.self_clearance_m,
            "environment_clearance_m": self.environment_clearance_m,
            "carried_clearance_m": self.carried_clearance_m,
            "violating_category": self.violating_category,
            "violating_pair": self.violating_pair,
        }


@dataclass(frozen=True)
class PathValidationResult:
    valid: bool
    min_clearance_m: float
    checked_states: int
    failed_segment_index: int | None = None
    failed_interpolation_index: int | None = None
    failed_state: np.ndarray | None = None
    collision: CollisionCheckResult | None = None
    intermediate_collision: bool = False
    message: str = ""


@dataclass(frozen=True)
class IkCandidate:
    joint_positions: np.ndarray
    position_error_m: float
    orientation_error_rad: float
    iterations: int
    runtime_s: float
    restart_index: int
    collision_valid: bool
    within_tolerance: bool
    collision_clearance_m: float | None = None
    score: float = float("inf")

    def as_dict(self) -> dict[str, Any]:
        return {
            "joint_positions": [float(v) for v in self.joint_positions],
            "position_error_m": float(self.position_error_m),
            "orientation_error_rad": float(self.orientation_error_rad),
            "iterations": int(self.iterations),
            "runtime_s": float(self.runtime_s),
            "restart_index": int(self.restart_index),
            "collision_valid": bool(self.collision_valid),
            "within_tolerance": bool(self.within_tolerance),
            "collision_clearance_m": self.collision_clearance_m,
            "score": float(self.score),
        }


@dataclass(frozen=True)
class IkResult:
    success: bool
    solution: np.ndarray | None
    position_error_m: float
    orientation_error_rad: float
    iterations: int
    runtime_s: float
    restarts_used: int
    failure_reason: FailureReason
    message: str
    candidates: tuple[IkCandidate, ...] = ()
    collision_valid: bool = False
    collision_clearance_m: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "solution": ([float(v) for v in self.solution] if self.solution is not None else None),
            "position_error_m": float(self.position_error_m),
            "orientation_error_rad": float(self.orientation_error_rad),
            "iterations": int(self.iterations),
            "runtime_s": float(self.runtime_s),
            "restarts_used": int(self.restarts_used),
            "failure_reason": self.failure_reason.value,
            "message": self.message,
            "collision_valid": bool(self.collision_valid),
            "collision_clearance_m": self.collision_clearance_m,
            "candidates": [candidate.as_dict() for candidate in self.candidates],
        }


@dataclass(frozen=True)
class CartesianPathResult:
    success: bool
    complete: bool
    executable: bool
    waypoints: tuple[np.ndarray, ...]
    completed_waypoints: int
    total_waypoints: int
    completion_fraction: float
    max_position_deviation_m: float
    max_orientation_deviation_rad: float
    max_joint_step_rad: float
    failure_reason: FailureReason
    message: str
    planning_time_s: float
    scene_version: int
    min_clearance_m: float
    failed_waypoint_index: int | None = None

    def as_geometric_path(self) -> list[np.ndarray]:
        if not (self.success and self.complete and self.executable):
            raise ValueError(
                "incomplete or failed Cartesian path cannot be executed as a full path"
            )
        return [np.asarray(q, dtype=float) for q in self.waypoints]

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "complete": bool(self.complete),
            "executable": bool(self.executable),
            "waypoints": [[float(v) for v in q] for q in self.waypoints],
            "completed_waypoints": int(self.completed_waypoints),
            "total_waypoints": int(self.total_waypoints),
            "completion_fraction": float(self.completion_fraction),
            "max_position_deviation_m": float(self.max_position_deviation_m),
            "max_orientation_deviation_rad": float(self.max_orientation_deviation_rad),
            "max_joint_step_rad": float(self.max_joint_step_rad),
            "failure_reason": self.failure_reason.value,
            "message": self.message,
            "planning_time_s": float(self.planning_time_s),
            "scene_version": int(self.scene_version),
            "min_clearance_m": float(self.min_clearance_m),
            "failed_waypoint_index": self.failed_waypoint_index,
        }


@dataclass(frozen=True)
class PlanningResult:
    success: bool
    backend: str
    start_configuration: np.ndarray
    goal_configuration: np.ndarray | None
    geometric_path: tuple[np.ndarray, ...]
    scene_version: int
    reset_generation: int
    planning_time_s: float
    path_length: float
    waypoint_count: int
    validity_check_count: int
    min_sampled_clearance_m: float
    failure_reason: FailureReason
    message: str
    ik_candidates: tuple[IkCandidate, ...] = ()
    simplified: bool = False
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "backend": self.backend,
            "start_configuration": [float(v) for v in self.start_configuration],
            "goal_configuration": (
                [float(v) for v in self.goal_configuration]
                if self.goal_configuration is not None
                else None
            ),
            "geometric_path": [[float(v) for v in q] for q in self.geometric_path],
            "scene_version": int(self.scene_version),
            "reset_generation": int(self.reset_generation),
            "planning_time_s": float(self.planning_time_s),
            "path_length": float(self.path_length),
            "waypoint_count": int(self.waypoint_count),
            "validity_check_count": int(self.validity_check_count),
            "min_sampled_clearance_m": float(self.min_sampled_clearance_m),
            "failure_reason": self.failure_reason.value,
            "message": self.message,
            "ik_candidates": [candidate.as_dict() for candidate in self.ik_candidates],
            "simplified": bool(self.simplified),
            "detail": self.detail,
        }


@dataclass
class TimedTrajectory:
    joint_names: tuple[str, ...]
    times_s: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray | None
    duration_s: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.times_s = np.asarray(self.times_s, dtype=float)
        self.positions = np.asarray(self.positions, dtype=float)
        self.velocities = np.asarray(self.velocities, dtype=float)
        if self.accelerations is not None:
            self.accelerations = np.asarray(self.accelerations, dtype=float)
        self.joint_names = tuple(str(v) for v in self.joint_names)
        self.duration_s = float(self.duration_s)


@dataclass(frozen=True)
class TrajectoryValidationResult:
    valid: bool
    failure_reason: FailureReason
    message: str
    checks: dict[str, bool]
    metrics: dict[str, float]
    errors: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "failure_reason": self.failure_reason.value,
            "message": self.message,
            "checks": dict(self.checks),
            "metrics": dict(self.metrics),
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class TimingResult:
    success: bool
    trajectory: TimedTrajectory | None
    failure_reason: FailureReason
    message: str
    timing_time_s: float
    duration_s: float
    max_velocity_rad_s: np.ndarray | None = None
    max_acceleration_rad_s2: np.ndarray | None = None
    max_spline_deviation_rad: float = 0.0
    validation: TrajectoryValidationResult | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "failure_reason": self.failure_reason.value,
            "message": self.message,
            "timing_time_s": float(self.timing_time_s),
            "duration_s": float(self.duration_s),
            "max_velocity_rad_s": (
                [float(v) for v in self.max_velocity_rad_s]
                if self.max_velocity_rad_s is not None
                else None
            ),
            "max_acceleration_rad_s2": (
                [float(v) for v in self.max_acceleration_rad_s2]
                if self.max_acceleration_rad_s2 is not None
                else None
            ),
            "max_spline_deviation_rad": float(self.max_spline_deviation_rad),
            "validation": self.validation.as_dict() if self.validation else None,
        }


@dataclass(frozen=True)
class ExecutionResult:
    outcome: ExecutionStatus
    success: bool
    message: str
    action_status: int | None
    action_error_code: int | None
    action_error_string: str
    feedback_count: int
    metrics: dict[str, float] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.value,
            "success": bool(self.success),
            "message": self.message,
            "action_status": self.action_status,
            "action_error_code": self.action_error_code,
            "action_error_string": self.action_error_string,
            "feedback_count": int(self.feedback_count),
            "metrics": dict(self.metrics),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class SafetyMonitorEvaluation:
    state: str
    estop_required: bool
    estop_reason: str
    sim_estop_engaged: bool
    active_faults: tuple[str, ...]
    warnings: tuple[str, ...]
    active_conditions: tuple[str, ...]
    timestamp_wall_s: float
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def estop_engaged(self) -> bool:
        return bool(self.sim_estop_engaged or self.estop_required)
