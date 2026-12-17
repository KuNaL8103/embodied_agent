"""ROS-independent parallel-jaw gripper controller and width mapping."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .configuration import RobotConfig

# Result/status codes local to the gripper controller (not ROS action state).
GRIPPER_IDLE = "IDLE"
GRIPPER_ACTIVE = "ACTIVE"
GRIPPER_HOLD = "HOLD"

STATUS_OPEN = "open"
STATUS_CLOSED = "closed"
STATUS_REACHED = "reached"
STATUS_STALLED = "stalled"
STATUS_TIMEOUT = "timeout"
STATUS_CANCELED = "canceled"
STATUS_ESTOP = "estop"


@dataclass
class GripperCommandRequest:
    goal_id: str
    position_m: float
    max_effort_n: float
    timeout_s: float
    received_wall_time: float = field(default_factory=time.time)


@dataclass
class GripperGoalOutcome:
    goal_id: str
    status: str
    reached_goal: bool
    stalled: bool
    position_m: float
    effort_n: float
    error_string: str
    sim_time_s: float
    wall_time_s: float
    duration_sim_s: float
    contact_evidence: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "status": self.status,
            "reached_goal": bool(self.reached_goal),
            "stalled": bool(self.stalled),
            "position_m": round(float(self.position_m), 6),
            "effort_n": round(float(self.effort_n), 6),
            "error_string": self.error_string,
            "sim_time_s": round(float(self.sim_time_s), 6),
            "wall_time_s": round(float(self.wall_time_s), 6),
            "duration_sim_s": round(float(self.duration_sim_s), 6),
            "contact_evidence": bool(self.contact_evidence),
        }


@dataclass
class GripperControlOutput:
    gripper_ctrl: float
    width_m: float
    effort_n: float
    state: str
    active_goal_id: str | None
    outcome: GripperGoalOutcome | None


def width_to_normalized(width_m: float, robot_cfg: RobotConfig) -> float:
    span = robot_cfg.gripper_max_width - robot_cfg.gripper_min_width
    if span <= 0.0:
        raise ValueError("invalid gripper width range")
    clamped = min(max(float(width_m), robot_cfg.gripper_min_width), robot_cfg.gripper_max_width)
    return (clamped - robot_cfg.gripper_min_width) / span


def width_to_ctrl(width_m: float, robot_cfg: RobotConfig) -> float:
    normalized = width_to_normalized(width_m, robot_cfg)
    low, high = robot_cfg.gripper_ctrl_range
    return low + normalized * (high - low)


def ctrl_to_width(ctrl: float, robot_cfg: RobotConfig) -> float:
    low, high = robot_cfg.gripper_ctrl_range
    normalized = (float(ctrl) - low) / (high - low)
    return robot_cfg.gripper_min_width + normalized * (
        robot_cfg.gripper_max_width - robot_cfg.gripper_min_width
    )


class GripperController:
    """Parallel-jaw gripper position controller with stall/timeout handling.

    Public gripper position is the total finger displacement
    ``finger_joint1 + finger_joint2`` in meters (range 0.0 to 0.08 m). The
    physical inner fingertip pad gap equals position plus the documented
    0.003 m closed pad gap.
    """

    def __init__(
        self,
        robot_cfg: RobotConfig,
        *,
        actuator_stiffness_n_per_m: float = 100.0,
        actuator_damping_n_s_per_m: float = 10.0,
        actuator_gain: float = 0.01568627451,
        position_tolerance_m: float | None = None,
        stall_velocity_m_s: float | None = None,
        stall_window_s: float | None = None,
        default_timeout_s: float | None = None,
    ) -> None:
        self.cfg = robot_cfg
        self.stiffness = float(actuator_stiffness_n_per_m)
        self.damping = float(actuator_damping_n_s_per_m)
        self.gain = float(actuator_gain)
        self.position_tolerance = float(
            robot_cfg.gripper_position_tolerance
            if position_tolerance_m is None
            else position_tolerance_m
        )
        self.stall_velocity = float(
            robot_cfg.gripper_stall_velocity if stall_velocity_m_s is None else stall_velocity_m_s
        )
        self.stall_window = float(
            robot_cfg.gripper_stall_window if stall_window_s is None else stall_window_s
        )
        self.default_timeout = float(
            robot_cfg.gripper_default_timeout if default_timeout_s is None else default_timeout_s
        )
        self._state = GRIPPER_IDLE
        self._ctrl = width_to_ctrl(
            robot_cfg.home_gripper_qpos[0] + robot_cfg.home_gripper_qpos[1], robot_cfg
        )
        self._active_goal_id: str | None = None
        self._target_width = 0.0
        self._max_effort = 0.0
        self._start_sim = 0.0
        self._timeout = self.default_timeout
        self._cancel_requested = False
        self._estop_stop_requested = False
        self._last_width = robot_cfg.home_gripper_qpos[0] + robot_cfg.home_gripper_qpos[1]
        self._stall_start_sim: float | None = None
        self._outcomes: dict[str, GripperGoalOutcome] = {}
        self._outcome_history: list[GripperGoalOutcome] = []
        self._events: list[dict[str, Any]] = []
        self._last_effort = 0.0
        self._last_contact_evidence = False
        self._last_width = robot_cfg.home_gripper_qpos[0] + robot_cfg.home_gripper_qpos[1]

    @property
    def state(self) -> str:
        return self._state

    @property
    def active_goal_id(self) -> str | None:
        return self._active_goal_id

    @property
    def last_outcome(self) -> GripperGoalOutcome | None:
        return self._outcome_history[-1] if self._outcome_history else None

    @property
    def last_ctrl(self) -> float:
        return float(self._ctrl)

    def events(self) -> list[dict[str, Any]]:
        return list(self._events)

    def active_outcome(self, goal_id: str) -> GripperGoalOutcome | None:
        return self._outcomes.get(goal_id)

    def reset(self, sim_time_s: float, finger_positions: np.ndarray) -> None:
        if self._active_goal_id is not None:
            self._record_outcome(
                GripperGoalOutcome(
                    goal_id=self._active_goal_id,
                    status=STATUS_CANCELED,
                    reached_goal=False,
                    stalled=False,
                    position_m=float(np.sum(finger_positions)),
                    effort_n=self._last_effort,
                    error_string="canceled by scenario reset",
                    sim_time_s=sim_time_s,
                    wall_time_s=time.time(),
                    duration_sim_s=max(0.0, sim_time_s - self._start_sim),
                )
            )
        self._active_goal_id = None
        self._cancel_requested = False
        self._estop_stop_requested = False
        self._state = GRIPPER_IDLE
        self._ctrl = width_to_ctrl(robot_cfg=self.cfg, width_m=float(np.sum(finger_positions)))
        self._last_width = float(np.sum(finger_positions))
        self._stall_start_sim = None

    def start_goal(
        self,
        request: GripperCommandRequest,
        now_sim_s: float,
        current_width_m: float,
    ) -> None:
        if self._active_goal_id is not None:
            raise RuntimeError("a gripper goal is already active")
        self._active_goal_id = request.goal_id
        self._target_width = float(request.position_m)
        self._max_effort = float(request.max_effort_n)
        self._timeout = float(request.timeout_s)
        self._start_sim = float(now_sim_s)
        self._cancel_requested = False
        self._estop_stop_requested = False
        self._last_width = float(current_width_m)
        self._stall_start_sim = None
        self._state = GRIPPER_ACTIVE
        self._outcomes.pop(request.goal_id, None)
        self._events.append(
            {
                "event": "gripper_goal_started",
                "goal_id": request.goal_id,
                "sim_time_s": float(now_sim_s),
                "wall_time_s": time.time(),
                "target_width_m": self._target_width,
                "max_effort_n": self._max_effort,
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

    def release_estop_stop(self) -> None:
        self._estop_stop_requested = False

    def _record_outcome(self, outcome: GripperGoalOutcome) -> None:
        self._outcomes[outcome.goal_id] = outcome
        self._outcome_history.append(outcome)
        if len(self._outcome_history) > 200:
            self._outcome_history = self._outcome_history[-200:]
        self._events.append(
            {
                "event": "gripper_goal_finished",
                "goal_id": outcome.goal_id,
                "status": outcome.status,
                "sim_time_s": outcome.sim_time_s,
                "wall_time_s": outcome.wall_time_s,
                "position_m": outcome.position_m,
                "stalled": outcome.stalled,
                "reached_goal": outcome.reached_goal,
            }
        )

    def _finish(
        self,
        status: str,
        *,
        reached_goal: bool,
        stalled: bool,
        error_string: str,
        now_sim_s: float,
        width_m: float,
        effort_n: float,
        contact_evidence: bool = False,
    ) -> GripperGoalOutcome:
        assert self._active_goal_id is not None
        outcome = GripperGoalOutcome(
            goal_id=self._active_goal_id,
            status=status,
            reached_goal=reached_goal,
            stalled=stalled,
            position_m=float(width_m),
            effort_n=float(effort_n),
            error_string=error_string,
            sim_time_s=float(now_sim_s),
            wall_time_s=time.time(),
            duration_sim_s=max(0.0, float(now_sim_s - self._start_sim)),
            contact_evidence=bool(contact_evidence),
        )
        self._record_outcome(outcome)
        self._active_goal_id = None
        self._state = GRIPPER_HOLD
        self._stall_start_sim = None
        return outcome

    def _compute_ctrl(
        self,
        *,
        width_m: float,
        width_velocity_m_s: float,
        effort_limit_n: float,
    ) -> float:
        nominal_ctrl = width_to_ctrl(self._target_width, self.cfg)
        if effort_limit_n <= 0.0:
            return nominal_ctrl
        tendon_length = 0.5 * width_m
        target_tendon_length = 0.5 * self._target_width
        tendon_velocity = 0.5 * width_velocity_m_s
        desired_delta = target_tendon_length - tendon_length
        # Actuator force law in the pinned model:
        # F = gain * ctrl - stiffness * L - damping * Ldot.
        # Choose a ctrl whose force stays within +/- effort_limit_n.
        allowed_delta = effort_limit_n / self.stiffness
        damping_compensation = (self.damping / self.stiffness) * tendon_velocity
        limited_delta = max(
            -allowed_delta, min(allowed_delta, desired_delta + damping_compensation)
        )
        limited_delta -= damping_compensation
        limited_length_target = tendon_length + limited_delta
        ctrl = self.stiffness * limited_length_target / self.gain
        low, high = self.cfg.gripper_ctrl_range
        return float(min(max(ctrl, low), high))

    def control_step(
        self,
        now_sim_s: float,
        dt_s: float,
        finger_positions: np.ndarray,
        finger_velocities: np.ndarray,
        actuator_force_n: float,
        *,
        gripper_contact: bool = False,
    ) -> GripperControlOutput:
        fingers = np.asarray(finger_positions, dtype=float)
        velocities = np.asarray(finger_velocities, dtype=float)
        width = float(fingers[0] + fingers[1])
        width_velocity = float(velocities[0] + velocities[1])
        effort = abs(float(actuator_force_n))
        self._last_width = width
        self._last_effort = effort
        self._last_contact_evidence = bool(gripper_contact)
        low, high = self.cfg.gripper_ctrl_range

        if self._estop_stop_requested:
            if self._active_goal_id is not None:
                outcome = self._finish(
                    STATUS_ESTOP,
                    reached_goal=False,
                    stalled=False,
                    error_string="emergency stop interrupted gripper goal; holding current command",
                    now_sim_s=now_sim_s,
                    width_m=width,
                    effort_n=effort,
                    contact_evidence=gripper_contact,
                )
                return GripperControlOutput(
                    gripper_ctrl=float(min(max(self._ctrl, low), high)),
                    width_m=width,
                    effort_n=effort,
                    state=self._state,
                    active_goal_id=None,
                    outcome=outcome,
                )
            self._state = GRIPPER_HOLD
            return GripperControlOutput(
                gripper_ctrl=float(min(max(self._ctrl, low), high)),
                width_m=width,
                effort_n=effort,
                state=self._state,
                active_goal_id=None,
                outcome=None,
            )

        if self._active_goal_id is None:
            # Idle or holding: keep the last commanded opening.
            return GripperControlOutput(
                gripper_ctrl=float(min(max(self._ctrl, low), high)),
                width_m=width,
                effort_n=effort,
                state=self._state,
                active_goal_id=None,
                outcome=None,
            )

        if self._cancel_requested:
            outcome = self._finish(
                STATUS_CANCELED,
                reached_goal=False,
                stalled=False,
                error_string="gripper goal canceled by client; holding current command",
                now_sim_s=now_sim_s,
                width_m=width,
                effort_n=effort,
                contact_evidence=gripper_contact,
            )
            return GripperControlOutput(
                gripper_ctrl=float(min(max(self._ctrl, low), high)),
                width_m=width,
                effort_n=effort,
                state=self._state,
                active_goal_id=None,
                outcome=outcome,
            )

        target = self._target_width
        position_error = abs(width - target)
        if position_error <= self.position_tolerance:
            self._ctrl = width_to_ctrl(target, self.cfg)
            outcome = self._finish(
                STATUS_REACHED,
                reached_goal=True,
                stalled=False,
                error_string="gripper reached target position",
                now_sim_s=now_sim_s,
                width_m=width,
                effort_n=effort,
                contact_evidence=gripper_contact,
            )
            return GripperControlOutput(
                gripper_ctrl=float(min(max(self._ctrl, low), high)),
                width_m=width,
                effort_n=effort,
                state=self._state,
                active_goal_id=None,
                outcome=outcome,
            )

        moving = abs(width_velocity) >= self.stall_velocity
        if moving or self._stall_start_sim is None:
            self._stall_start_sim = now_sim_s if not moving else None
        stalled = (
            self._stall_start_sim is not None
            and now_sim_s - self._stall_start_sim >= self.stall_window
        )
        if stalled and (gripper_contact or effort > 0.05):
            outcome = self._finish(
                STATUS_STALLED,
                reached_goal=False,
                stalled=True,
                error_string=(
                    "gripper stalled before reaching target position "
                    f"(width={width:.5f} m, target={target:.5f} m)"
                ),
                now_sim_s=now_sim_s,
                width_m=width,
                effort_n=effort,
                contact_evidence=gripper_contact,
            )
            return GripperControlOutput(
                gripper_ctrl=float(min(max(self._ctrl, low), high)),
                width_m=width,
                effort_n=effort,
                state=self._state,
                active_goal_id=None,
                outcome=outcome,
            )

        if now_sim_s - self._start_sim >= self._timeout:
            outcome = self._finish(
                STATUS_TIMEOUT,
                reached_goal=False,
                stalled=False,
                error_string=(
                    f"gripper command timed out after {self._timeout:.3f} s "
                    f"(width={width:.5f} m, target={target:.5f} m)"
                ),
                now_sim_s=now_sim_s,
                width_m=width,
                effort_n=effort,
                contact_evidence=gripper_contact,
            )
            return GripperControlOutput(
                gripper_ctrl=float(min(max(self._ctrl, low), high)),
                width_m=width,
                effort_n=effort,
                state=self._state,
                active_goal_id=None,
                outcome=outcome,
            )

        self._ctrl = self._compute_ctrl(
            width_m=width,
            width_velocity_m_s=width_velocity,
            effort_limit_n=self._max_effort,
        )
        return GripperControlOutput(
            gripper_ctrl=float(min(max(self._ctrl, low), high)),
            width_m=width,
            effort_n=effort,
            state=self._state,
            active_goal_id=self._active_goal_id,
            outcome=None,
        )
