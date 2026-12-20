"""ROS-independent independent safety-monitor logic with hysteresis and latching."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from embodied_sim.configuration import RobotConfig, load_robot_config

from .configuration import SafetyConfig, load_safety_config
from .kinematics import KinematicsError, RobotKinematics
from .planning_types import SafetyMonitorEvaluation


class SafetyMonitorCore:
    """Evaluate legitimate robot/safety observations and decide when to request e-stop."""

    def __init__(
        self,
        robot_cfg: RobotConfig | None = None,
        safety_config: SafetyConfig | None = None,
        *,
        config_dir: Any = None,
        kinematics: RobotKinematics | None = None,
    ) -> None:
        self.robot_cfg = robot_cfg or load_robot_config(config_dir)
        self.cfg = safety_config or load_safety_config(config_dir)
        self.kinematics = kinematics or RobotKinematics(self.robot_cfg, config_dir=config_dir)
        self.canonical_names = tuple(self.robot_cfg.ros_joint_names)
        self.limits_low = np.array(
            [pair[0] for pair in self.robot_cfg.joint_position_limits], dtype=float
        )
        self.limits_high = np.array(
            [pair[1] for pair in self.robot_cfg.joint_position_limits], dtype=float
        )
        self.velocity_limits = np.asarray(self.robot_cfg.joint_velocity_limits, dtype=float)
        self._first_wall_s: float | None = None
        self._reset_grace_until_wall_s = -math.inf
        self._reset_in_progress_until_wall_s = -math.inf
        self._reset_generation: int | None = None

        self._sim_estop = False
        self._sim_state = "UNKNOWN"
        self._sim_faults: tuple[str, ...] = ()
        self._sim_message = ""
        self._safety_received_wall_s: float | None = None
        self._sim_estop_previous = False

        self._clock_seen = False
        self._clock_sim_time_s = 0.0
        self._last_clock_advance_wall_s: float | None = None

        self._joint_received_wall_s: float | None = None
        self._joint_stamp_sim_s: float | None = None
        self._joint_q: np.ndarray | None = None
        self._joint_qdot: np.ndarray | None = None
        self._joint_invalid_reason: str | None = None

        self._diagnostics_received_wall_s: float | None = None
        self._physics_loop_error = ""
        self._controller_states: dict[str, str] = {}
        self._diagnostics_safety_state: str | None = None
        self._sustained_onset: dict[str, float] = {}
        self._monitor_latch = False
        self._monitor_latch_reason = ""
        self._fault_first_observed_wall_s: float | None = None
        self._last_evaluation: SafetyMonitorEvaluation | None = None
        self._safety_reset_count: int | None = None
        self._cleared_safety_reset_count: int | None = None
        self._safety_reset_generation: int | None = None
        self._latch_safety_reset_count: int | None = None
        self._latch_reset_generation: int | None = None
        self._joint_stamp_ignored_count = 0
        self._safety_stamp_sim_s: float | None = None
        self._diagnostics_stamp_sim_s: float | None = None
        self._safety_stamp_ignored_count = 0
        self._diagnostics_ignored_count = 0
        self._reset_counter_nonmonotonic_count = 0

    @property
    def safety_reset_count(self) -> int | None:
        return self._safety_reset_count

    # ---------------------------------------------------------------- inputs
    def _ensure_started(self, wall_time_s: float) -> None:
        if self._first_wall_s is None:
            self._first_wall_s = float(wall_time_s)

    def on_clock(self, sim_time_s: float, wall_time_s: float) -> None:
        self._ensure_started(wall_time_s)
        if not isinstance(sim_time_s, (int, float)) or not math.isfinite(float(sim_time_s)):
            return
        value = float(sim_time_s)
        if not self._clock_seen:
            self._clock_seen = True
            self._clock_sim_time_s = value
            self._last_clock_advance_wall_s = float(wall_time_s)
            return
        if value > self._clock_sim_time_s + 1e-9:
            self._last_clock_advance_wall_s = float(wall_time_s)
        if value >= self._clock_sim_time_s:
            self._clock_sim_time_s = value

    def on_joint_state(
        self,
        names: list[str] | tuple[str, ...],
        positions: list[float] | tuple[float, ...] | np.ndarray,
        velocities: list[float] | tuple[float, ...] | np.ndarray,
        *,
        stamp_sim_s: float | None,
        wall_time_s: float,
    ) -> None:
        self._ensure_started(wall_time_s)
        stamp: float | None = None
        if stamp_sim_s is not None:
            try:
                candidate = float(stamp_sim_s)
            except (TypeError, ValueError):
                candidate = None
            if candidate is not None and math.isfinite(candidate) and candidate >= 0.0:
                stamp = candidate
        if stamp is None:
            # Unstamped/queued stale messages cannot refresh liveness or
            # overwrite the latest validated joint sample.
            self._joint_stamp_ignored_count += 1
            return
        if self._joint_stamp_sim_s is not None:
            if stamp < self._joint_stamp_sim_s - 1e-9:
                self._joint_stamp_ignored_count += 1
                return
            if abs(stamp - self._joint_stamp_sim_s) <= 1e-9:
                # Duplicate delivery of an already-observed timestamp must not
                # refresh wall-clock freshness.
                self._joint_stamp_ignored_count += 1
                return
        self._joint_received_wall_s = float(wall_time_s)
        self._joint_stamp_sim_s = stamp
        name_to_index = {str(name): index for index, name in enumerate(names)}
        missing = [name for name in self.canonical_names if name not in name_to_index]
        if missing:
            self._joint_q = None
            self._joint_qdot = None
            self._joint_invalid_reason = f"missing joints: {', '.join(missing)}"
            return
        try:
            q = np.array(
                [float(positions[name_to_index[name]]) for name in self.canonical_names],
                dtype=float,
            )
            qdot = np.array(
                [float(velocities[name_to_index[name]]) for name in self.canonical_names],
                dtype=float,
            )
        except (IndexError, TypeError, ValueError) as exc:
            self._joint_q = None
            self._joint_qdot = None
            self._joint_invalid_reason = f"malformed joint state: {exc}"
            return
        if q.shape != (7,) or qdot.shape != (7,):
            self._joint_q = None
            self._joint_qdot = None
            self._joint_invalid_reason = "wrong joint state dimensions"
            return
        if not np.isfinite(q).all() or not np.isfinite(qdot).all():
            self._joint_q = None
            self._joint_qdot = None
            self._joint_invalid_reason = "non-finite joint state"
            return
        self._joint_invalid_reason = None
        self._joint_q = q
        self._joint_qdot = qdot

    def on_safety_status(
        self,
        state: str,
        estop_engaged: bool,
        active_faults: list[str] | tuple[str, ...],
        *,
        message: str = "",
        wall_time_s: float,
        stamp_sim_s: float | None = None,
    ) -> None:
        self._ensure_started(wall_time_s)
        stamp_valid = False
        stamp_value: float | None = None
        if stamp_sim_s is not None:
            try:
                candidate = float(stamp_sim_s)
            except (TypeError, ValueError):
                candidate = None
            if candidate is not None and math.isfinite(candidate) and candidate > 0.0:
                stamp_value = candidate
                stamp_valid = True
        if stamp_valid and stamp_value is not None:
            if (
                self._safety_stamp_sim_s is not None
                and stamp_value < self._safety_stamp_sim_s - 1e-9
            ):
                self._safety_stamp_ignored_count += 1
                return
            self._safety_stamp_sim_s = stamp_value
        self._sim_state = str(state)
        self._sim_estop = bool(estop_engaged) or self._sim_state == "ESTOP"
        self._sim_faults = tuple(str(v) for v in active_faults if str(v))
        self._sim_message = str(message)
        self._safety_received_wall_s = float(wall_time_s)
        if self._sim_estop_previous and not self._sim_estop and self._sim_state == "NOMINAL":
            # Simulator authoritative latch was explicitly reset.
            self._monitor_latch = False
            self._monitor_latch_reason = ""
            self._fault_first_observed_wall_s = None
            self._latch_safety_reset_count = None
            self._latch_reset_generation = None
        self._sim_estop_previous = self._sim_estop
        self._maybe_clear_monitor_latch_on_authoritative_reset()

    def on_diagnostics(
        self,
        values_by_status: dict[str, dict[str, str]],
        *,
        wall_time_s: float,
        stamp_sim_s: float | None = None,
    ) -> None:
        self._ensure_started(wall_time_s)
        stamp_valid = False
        stamp_value: float | None = None
        if stamp_sim_s is not None:
            try:
                candidate = float(stamp_sim_s)
            except (TypeError, ValueError):
                candidate = None
            if candidate is not None and math.isfinite(candidate) and candidate > 0.0:
                stamp_value = candidate
                stamp_valid = True
        if stamp_valid and stamp_value is not None:
            if (
                self._diagnostics_stamp_sim_s is not None
                and stamp_value < self._diagnostics_stamp_sim_s - 1e-9
            ):
                self._diagnostics_ignored_count += 1
                return
            self._diagnostics_stamp_sim_s = stamp_value
        simulation = values_by_status.get("simulation", {})
        simulation_errors = values_by_status.get("simulation_timing", {})
        controllers = values_by_status.get("controllers", {})
        generation_stale = False
        generation: int | None = None
        if "reset_generation" in simulation:
            try:
                generation = int(float(simulation["reset_generation"]))
            except (TypeError, ValueError):
                generation = None
            if generation is not None:
                if self._reset_generation is not None and generation < self._reset_generation:
                    generation_stale = True
                elif self._reset_generation is not None and generation > self._reset_generation:
                    self._reset_grace_until_wall_s = (
                        float(wall_time_s) + self.cfg.reset_grace_wall_s
                    )
                    for key in list(self._sustained_onset):
                        if key in (
                            "joint_state_stale",
                            "clock_stall",
                            "tcp_workspace_bounds",
                        ):
                            self._sustained_onset.pop(key, None)
                    self._reset_generation = generation
                else:
                    self._reset_generation = generation
        if generation_stale:
            # Out-of-order/old diagnostics cannot grant reset grace or change
            # reset counters/controller state.
            self._diagnostics_ignored_count += 1
            return
        self._physics_loop_error = str(simulation_errors.get("physics_loop_error", "") or "")
        self._controller_states = {
            "arm": str(controllers.get("arm_controller_state", "") or ""),
            "gripper": str(controllers.get("gripper_controller_state", "") or ""),
        }
        self._diagnostics_safety_state = values_by_status.get("safety", {}).get("safety_state")
        reset_in_progress = simulation.get("reset_in_progress")
        if reset_in_progress is not None:
            if str(reset_in_progress).strip().lower() == "true":
                self._reset_in_progress_until_wall_s = float(wall_time_s) + max(
                    self.cfg.reset_grace_wall_s, 2.0
                )
            else:
                self._reset_in_progress_until_wall_s = -math.inf
        safety_values = values_by_status.get("safety", {})
        raw_reset_count = safety_values.get("safety_reset_count")
        if raw_reset_count not in (None, ""):
            try:
                reset_count = int(float(raw_reset_count))
            except (TypeError, ValueError):
                reset_count = None
            if reset_count is not None and reset_count >= 0:
                if self._safety_reset_count is None:
                    self._safety_reset_count = reset_count
                    self._cleared_safety_reset_count = reset_count
                    self._safety_reset_generation = self._reset_generation
                elif reset_count > self._safety_reset_count:
                    self._safety_reset_count = reset_count
                    self._safety_reset_generation = self._reset_generation
                elif reset_count < self._safety_reset_count:
                    self._reset_counter_nonmonotonic_count += 1
                    # Non-monotonic/stale reset counter must never clear a latch.
        self._diagnostics_received_wall_s = float(wall_time_s)
        self._maybe_clear_monitor_latch_on_authoritative_reset()

    # ---------------------------------------------------------------- evaluation
    def _in_grace(self, wall_time_s: float) -> bool:
        if self._first_wall_s is None:
            return True
        if wall_time_s < self._first_wall_s + self.cfg.startup_grace_wall_s:
            return True
        if wall_time_s < self._reset_in_progress_until_wall_s:
            return True
        return wall_time_s < self._reset_grace_until_wall_s

    def _sustained_fault(
        self,
        key: str,
        condition: bool,
        wall_time_s: float,
        faults: list[str],
        reasons: list[str],
        warnings: list[str],
    ) -> None:
        if not condition:
            self._sustained_onset.pop(key, None)
            return
        onset = self._sustained_onset.setdefault(key, wall_time_s)
        elapsed = wall_time_s - onset
        if elapsed >= self.cfg.sustained_violation_s:
            faults.append(key)
            reasons.append(f"{key} sustained for {elapsed:.3f} s")
        else:
            warnings.append(f"{key} pending ({elapsed:.3f} s)")

    def _maybe_clear_monitor_latch_on_authoritative_reset(self) -> None:
        """Clear a monitor latch only after an explicit simulator safety reset.

        The simulator advertises a monotonically increasing successful
        ``/safety/reset`` counter (including no-op resets) and monotonic reset
        generation in diagnostics.  A latch can only be cleared by a reset
        counter increase observed *after* that latch was established, in a
        generation at least as new as the latch generation, while the
        simulator reports NOMINAL.  Stale/out-of-order diagnostics, counter
        decreases, or ordinary NOMINAL status never clear a latch.
        """
        if self._safety_reset_count is None:
            return
        if not self._monitor_latch:
            self._cleared_safety_reset_count = self._safety_reset_count
            return
        baseline = self._latch_safety_reset_count
        if baseline is None:
            # No reset counter was observed before the latch.  Establish a
            # baseline from this first post-latch observation so only a later
            # strict increase (provably after the latch) can clear it.
            self._latch_safety_reset_count = self._safety_reset_count
            self._latch_reset_generation = self._safety_reset_generation
            return
        if self._safety_reset_count <= baseline:
            return
        if (
            self._safety_reset_generation is not None
            and self._latch_reset_generation is not None
            and self._safety_reset_generation < self._latch_reset_generation
        ):
            return
        if (
            self._safety_reset_generation is not None
            and self._reset_generation is not None
            and self._safety_reset_generation > self._reset_generation
        ):
            return
        if not self._sim_estop and self._sim_state == "NOMINAL":
            self._monitor_latch = False
            self._monitor_latch_reason = ""
            self._fault_first_observed_wall_s = None
            self._cleared_safety_reset_count = self._safety_reset_count
            self._latch_safety_reset_count = None
            self._latch_reset_generation = None

    def evaluate(
        self,
        now_wall_s: float | None = None,
        *,
        scheduling_gap_s: float = 0.0,
    ) -> SafetyMonitorEvaluation:
        now = time.monotonic() if now_wall_s is None else float(now_wall_s)
        self._ensure_started(now)
        # A monitor scheduling gap is diagnostic information only: it must not
        # convert stale data into fresh data, reset stale-onset timing, or
        # extend the time before a genuine stale stream can latch.  Existing
        # timestamps and sustained-fault onsets are evaluated unchanged.
        try:
            scheduling_gap = max(0.0, float(scheduling_gap_s))
        except (TypeError, ValueError):
            scheduling_gap = 0.0
        scheduling_threshold_s = max(0.25, 5.0 * float(self.cfg.evaluation_period_s))
        scheduling_gap_observed = scheduling_gap > scheduling_threshold_s
        in_grace = self._in_grace(now)
        immediate_faults: list[str] = []
        reasons: list[str] = []
        warnings: list[str] = []
        active_conditions: list[str] = []

        # Joint-state validity, position, and velocity limits.
        if self._joint_invalid_reason is not None:
            immediate_faults.append("joint_state_invalid")
            reasons.append(self._joint_invalid_reason)
            active_conditions.append("joint_state_invalid")
        elif self._joint_q is not None and self._joint_qdot is not None:
            low_violation = self._joint_q < self.limits_low - self.cfg.joint_position_tolerance_rad
            high_violation = (
                self._joint_q > self.limits_high + self.cfg.joint_position_tolerance_rad
            )
            if np.any(low_violation) or np.any(high_violation):
                index = int(np.argmax(low_violation | high_violation))
                immediate_faults.append("joint_position_limit")
                reasons.append(
                    f"joint {index + 1} position {self._joint_q[index]:.5f} rad outside limits "
                    f"[{self.limits_low[index]:.4f}, {self.limits_high[index]:.4f}]"
                )
                active_conditions.append("joint_position_limit")
            else:
                margin = self.cfg.joint_limit_warning_margin_rad
                if np.any(self._joint_q < self.limits_low + margin) or np.any(
                    self._joint_q > self.limits_high - margin
                ):
                    warnings.append("near_joint_limit")
            velocity_threshold = (
                self.velocity_limits * self.cfg.joint_velocity_limit_scale
                + self.cfg.joint_velocity_tolerance_rad_s
            )
            if np.any(np.abs(self._joint_qdot) > velocity_threshold):
                index = int(np.argmax(np.abs(self._joint_qdot) - velocity_threshold))
                immediate_faults.append("joint_velocity_limit")
                reasons.append(
                    f"joint {index + 1} velocity {abs(self._joint_qdot[index]):.4f} rad/s "
                    f"exceeds limit {self.velocity_limits[index]:.4f} rad/s"
                )
                active_conditions.append("joint_velocity_limit")

        # Unexpected contact/safety status faults from the simulator.
        if self._sim_estop:
            if self._safety_received_wall_s is None:
                warnings.append("safety_status_stale")
        else:
            if self._sim_faults:
                immediate_faults.append("unexpected_contact_or_safety_fault")
                reasons.append("simulator safety faults: " + ", ".join(sorted(self._sim_faults)))
                active_conditions.append("unexpected_contact_or_safety_fault")
            elif self._sim_state == "DEGRADED":
                immediate_faults.append("safety_state_degraded")
                reasons.append("simulator safety state DEGRADED")
                active_conditions.append("safety_state_degraded")
            elif self._sim_state == "FAULT":
                immediate_faults.append("safety_state_fault")
                reasons.append("simulator safety state FAULT")
                active_conditions.append("safety_state_fault")
        if self._physics_loop_error:
            immediate_faults.append("physics_loop_error")
            reasons.append(f"simulation physics loop error: {self._physics_loop_error}")
            active_conditions.append("physics_loop_error")
        for controller_name, controller_state in self._controller_states.items():
            if controller_state.upper() in ("FAULT", "ERROR", "FAILED"):
                immediate_faults.append(f"{controller_name}_controller_fault")
                reasons.append(
                    f"{controller_name} controller reported fault state {controller_state!r}"
                )
                active_conditions.append(f"{controller_name}_controller_fault")

        # Workspace bounds (sustained) and near-bound warnings.
        if (
            self._joint_q is not None
            and self._joint_invalid_reason is None
            and not np.any(self._joint_q < self.limits_low)
            and not np.any(self._joint_q > self.limits_high)
        ):
            try:
                tcp = self.kinematics.forward_kinematics(self._joint_q, check_limits=False).position
            except KinematicsError:
                tcp = None
            if tcp is not None:
                bounds = self.cfg.workspace_bounds_m
                outside = any(
                    tcp[axis_index] < bounds[axis][0] or tcp[axis_index] > bounds[axis][1]
                    for axis_index, axis in enumerate(("x", "y", "z"))
                )
                self._sustained_fault(
                    "tcp_workspace_bounds",
                    bool(outside),
                    now,
                    immediate_faults,
                    reasons,
                    warnings,
                )
                if outside:
                    active_conditions.append("tcp_workspace_bounds")
                else:
                    margin = self.cfg.workspace_warning_margin_m
                    if any(
                        tcp[axis_index] < bounds[axis][0] + margin
                        or tcp[axis_index] > bounds[axis][1] - margin
                        for axis_index, axis in enumerate(("x", "y", "z"))
                    ):
                        warnings.append("near_workspace_bound")

        # Stale or missing joint-state observations (sustained, grace-aware).
        if in_grace:
            for key in ("joint_state_stale", "clock_stall"):
                self._sustained_onset.pop(key, None)
        else:
            stale = False
            stale_detail = ""
            if self._joint_received_wall_s is None:
                if (
                    self._first_wall_s is not None
                    and now - self._first_wall_s
                    > self.cfg.startup_grace_wall_s + self.cfg.stale_joint_state_timeout_wall_s
                ):
                    stale = True
                    stale_detail = "no joint-state observations received"
            else:
                age_wall = max(0.0, now - self._joint_received_wall_s)
                if age_wall > self.cfg.stale_joint_state_timeout_wall_s:
                    stale = True
                    stale_detail = f"joint state age {age_wall:.3f} s wall"
                elif (
                    self._clock_seen
                    and self._joint_stamp_sim_s is not None
                    and self._clock_sim_time_s - self._joint_stamp_sim_s
                    > self.cfg.stale_joint_state_timeout_sim_s
                ):
                    age_sim = self._clock_sim_time_s - self._joint_stamp_sim_s
                    stale = True
                    stale_detail = f"joint state stamp age {age_sim:.3f} s sim"
            if stale:
                active_conditions.append("joint_state_stale")
                previous_count = len(immediate_faults)
                self._sustained_fault(
                    "joint_state_stale",
                    True,
                    now,
                    immediate_faults,
                    reasons,
                    warnings,
                )
                if len(immediate_faults) > previous_count:
                    reasons[-1] = f"joint_state_stale: {stale_detail}"
            else:
                self._sustained_fault(
                    "joint_state_stale", False, now, immediate_faults, reasons, warnings
                )

            clock_stalled = False
            clock_detail = ""
            if not self._clock_seen:
                if (
                    self._first_wall_s is not None
                    and now - self._first_wall_s
                    > self.cfg.startup_grace_wall_s + self.cfg.clock_stall_timeout_wall_s
                ):
                    clock_stalled = True
                    clock_detail = "no simulation clock observations received"
            elif (
                self._last_clock_advance_wall_s is not None
                and now - self._last_clock_advance_wall_s > self.cfg.clock_stall_timeout_wall_s
            ):
                clock_stalled = True
                clock_detail = (
                    f"clock has not advanced for {now - self._last_clock_advance_wall_s:.3f} s"
                )
            if clock_stalled:
                active_conditions.append("clock_stall")
                previous_count = len(immediate_faults)
                self._sustained_fault("clock_stall", True, now, immediate_faults, reasons, warnings)
                if len(immediate_faults) > previous_count:
                    reasons[-1] = f"clock_stall: {clock_detail}"
            else:
                self._sustained_fault(
                    "clock_stall", False, now, immediate_faults, reasons, warnings
                )

        # Latch monitor stop requests until the authoritative simulator latch is
        # explicitly observed reset.
        if immediate_faults:
            if self._fault_first_observed_wall_s is None:
                self._fault_first_observed_wall_s = now
            if not self._monitor_latch:
                self._monitor_latch = True
                self._monitor_latch_reason = reasons[0] if reasons else immediate_faults[0]
                self._latch_safety_reset_count = self._safety_reset_count
                self._latch_reset_generation = self._reset_generation
        if self._monitor_latch and not self._sim_estop:
            estop_required = True
            estop_reason = self._monitor_latch_reason
        else:
            estop_required = False
            estop_reason = self._monitor_latch_reason if self._monitor_latch else ""
        if self._sim_estop:
            state = "ESTOP"
            active_faults_list = list(self._sim_faults)
            if self._monitor_latch and not active_faults_list:
                active_faults_list.append("monitor_estop_request")
        elif self._monitor_latch or immediate_faults:
            state = "FAULT"
            active_faults_list = list(dict.fromkeys(immediate_faults))
            if self._monitor_latch and not active_faults_list:
                active_faults_list.append("monitor_estop_request_latched")
        elif warnings:
            state = "WARNING"
            active_faults_list = []
        else:
            state = "NOMINAL"
            active_faults_list = []
        metrics: dict[str, float] = {}
        if self._joint_q is not None:
            try:
                tcp_pose = self.kinematics.forward_kinematics(self._joint_q, check_limits=False)
                metrics["tcp_x_m"] = float(tcp_pose.position[0])
                metrics["tcp_y_m"] = float(tcp_pose.position[1])
                metrics["tcp_z_m"] = float(tcp_pose.position[2])
            except KinematicsError:
                pass
        if self._joint_stamp_sim_s is not None and self._clock_seen:
            metrics["joint_state_stamp_age_sim_s"] = float(
                max(0.0, self._clock_sim_time_s - self._joint_stamp_sim_s)
            )
        if scheduling_gap_observed:
            metrics["monitor_scheduling_gap_s"] = float(scheduling_gap)
        evaluation = SafetyMonitorEvaluation(
            state=state,
            estop_required=bool(estop_required),
            estop_reason=str(estop_reason),
            sim_estop_engaged=bool(self._sim_estop),
            active_faults=tuple(active_faults_list),
            warnings=tuple(dict.fromkeys(warnings)),
            active_conditions=tuple(dict.fromkeys(active_conditions)),
            timestamp_wall_s=float(now),
            metrics=metrics,
        )
        self._last_evaluation = evaluation
        return evaluation

    @property
    def last_evaluation(self) -> SafetyMonitorEvaluation | None:
        return self._last_evaluation

    @property
    def fault_first_observed_wall_s(self) -> float | None:
        return self._fault_first_observed_wall_s

    @property
    def reset_generation(self) -> int | None:
        return self._reset_generation

    @property
    def first_wall_s(self) -> float | None:
        return self._first_wall_s

    def reset_latch_for_explicit_reset(self) -> None:
        """Only for use by tests/administrative explicit reset observers."""
        self._monitor_latch = False
        self._monitor_latch_reason = ""
        self._fault_first_observed_wall_s = None
