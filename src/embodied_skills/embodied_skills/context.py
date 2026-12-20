"""ROS-independent skill context primitives, cancellation and typed interfaces."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from embodied_motion.planning_types import ExecutionResult, Pose, TimedTrajectory

from .types import HoldingState


class CancelToken:
    """Cooperative cancellation token usable from ROS callbacks and cores."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._reason = ""

    def cancel(self, reason: str = "cancelled") -> None:
        if not self._event.is_set():
            self._reason = str(reason)
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return bool(self._event.is_set())

    @property
    def reason(self) -> str:
        return self._reason

    @property
    def event(self) -> threading.Event:
        return self._event

    def wait(self, timeout_s: float) -> bool:
        return bool(self._event.wait(max(0.0, float(timeout_s))))


class Deadline:
    """Monotonic wall-clock deadline with cooperative timeout support."""

    def __init__(self, timeout_s: float) -> None:
        self.timeout_s = max(0.0, float(timeout_s))
        self.expires_monotonic = time.monotonic() + self.timeout_s

    def remaining_s(self) -> float:
        return self.expires_monotonic - time.monotonic()

    def expired(self) -> bool:
        return self.remaining_s() <= 0.0

    def capped(self, limit_s: float | None) -> float:
        remaining = max(0.0, self.remaining_s())
        if limit_s is None:
            return remaining
        return min(remaining, max(0.0, float(limit_s)))


@dataclass(frozen=True)
class RobotSnapshot:
    arm_q: tuple[float, ...]
    gripper_width_m: float
    timestamp_s: float | None = None
    reset_generation: int = 0
    valid: bool = True
    message: str = ""

    @property
    def arm_array(self) -> np.ndarray:
        return np.asarray(self.arm_q, dtype=float)


@dataclass(frozen=True)
class SafetyState:
    state: str = "UNKNOWN"
    estop_engaged: bool = False
    active_faults: tuple[str, ...] = ()
    message: str = ""
    timestamp_monotonic_s: float = 0.0

    @property
    def permits_motion(self) -> bool:
        return self.state == "NOMINAL" and not self.estop_engaged and len(self.active_faults) == 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "estop_engaged": bool(self.estop_engaged),
            "active_faults": list(self.active_faults),
            "message": self.message,
        }


@dataclass(frozen=True)
class GripperFeedback:
    accepted: bool
    status: str
    position_m: float
    effort_n: float = 0.0
    reached_goal: bool = False
    stalled: bool = False
    contact_evidence: bool = False
    error_string: str = ""
    action_status: int | None = None
    cancelled: bool = False
    timed_out: bool = False
    estopped: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "accepted": bool(self.accepted),
            "status": self.status,
            "position_m": float(self.position_m),
            "effort_n": float(self.effort_n),
            "reached_goal": bool(self.reached_goal),
            "stalled": bool(self.stalled),
            "contact_evidence": bool(self.contact_evidence),
            "error_string": self.error_string,
            "action_status": self.action_status,
            "cancelled": bool(self.cancelled),
            "timed_out": bool(self.timed_out),
            "estopped": bool(self.estopped),
        }


@dataclass
class SceneRefreshOutcome:
    success: bool
    completion_status: str = "FAILED"
    failure_code: str = ""
    message: str = ""
    graph: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    collision_payload: dict[str, Any] | None = None
    cancelled: bool = False
    timed_out: bool = False


class SceneAccess(Protocol):
    """ROS adapter interface for live scene graph access and on-demand refresh."""

    def latest_graph(self) -> Any | None: ...

    def refresh(
        self,
        *,
        reason: str,
        mode: str | None = None,
        queries: Sequence[str] = (),
        manipulation_hint_json: str = "",
        cancel: CancelToken | None = None,
        timeout_s: float | None = None,
    ) -> SceneRefreshOutcome: ...


class MotionTransport(Protocol):
    """Execution/state transport; ROS implementation talks only to existing actions."""

    def robot_snapshot(self) -> RobotSnapshot: ...

    def safety_state(self) -> SafetyState: ...

    def execute_joint_trajectory(
        self,
        trajectory: TimedTrajectory,
        *,
        gripper_width_m: float,
        expected_scene_version: int,
        expected_reset_generation: int,
        cancel: CancelToken,
        timeout_s: float | None = None,
        scene: Any | None = None,
    ) -> ExecutionResult: ...

    def gripper_command(
        self,
        position_m: float,
        max_effort_n: float,
        *,
        cancel: CancelToken,
        timeout_s: float | None = None,
    ) -> GripperFeedback: ...

    def sleep_sim(self, duration_s: float, *, cancel: CancelToken) -> bool: ...

    def close(self) -> None: ...


@dataclass
class SkillContext:
    """Injected dependencies shared by ROS-independent skills."""

    config: Any
    scene: Any
    motion: Any
    transport: Any
    kinematics: Any
    robot_cfg: Any
    holding: Any
    trace: Any | None = None
    progress_callback: Any | None = None

    def emit_progress(
        self,
        phase: str,
        progress: float,
        target_object_id: str = "",
        status: str = "RUNNING",
        failure_information: str = "",
    ) -> None:
        if self.progress_callback is None:
            return
        try:
            self.progress_callback(
                {
                    "phase": str(phase),
                    "progress": float(max(0.0, min(1.0, progress))),
                    "target_object_id": str(target_object_id or ""),
                    "status": str(status),
                    "failure_information": str(failure_information or ""),
                }
            )
        except Exception:  # noqa: BLE001
            pass

    def robot_snapshot(self) -> RobotSnapshot:
        snapshot = self.transport.robot_snapshot()
        if not snapshot.valid and "joint state stream missing or stale" in str(snapshot.message):
            # Under CPU contention a single stale snapshot edge can occur while
            # the worker thread is planning; a bounded wait (releasing the GIL)
            # lets the monitor callback deliver the next stream sample before
            # failing the skill.
            deadline = time.monotonic() + 0.75
            while time.monotonic() < deadline:
                time.sleep(0.02)
                snapshot = self.transport.robot_snapshot()
                if snapshot.valid:
                    break
        if not snapshot.valid:
            return snapshot
        width = float(snapshot.gripper_width_m)
        try:
            max_width = float(self.config.gripper.max_width_m)
        except Exception:  # noqa: BLE001
            return snapshot
        if not math.isfinite(width):
            width = 0.0
        clamped = min(max(width, 0.0), max_width)
        if clamped == width:
            return snapshot
        return RobotSnapshot(
            arm_q=snapshot.arm_q,
            gripper_width_m=float(clamped),
            timestamp_s=snapshot.timestamp_s,
            reset_generation=snapshot.reset_generation,
            valid=snapshot.valid,
            message=snapshot.message,
        )

    def safety_state(self) -> SafetyState:
        return self.transport.safety_state()

    def tcp_pose(self) -> Pose | None:
        snapshot = self.robot_snapshot()
        if not snapshot.valid or len(snapshot.arm_q) != 7:
            return None
        try:
            return self.kinematics.forward_kinematics(
                np.asarray(snapshot.arm_q, dtype=float),
                gripper_width_m=float(snapshot.gripper_width_m),
            )
        except Exception:  # noqa: BLE001
            return None


def holding_state_name(state: HoldingState | str) -> str:
    return state.value if isinstance(state, HoldingState) else str(state)
