"""ROS 2 FollowJointTrajectory client with validation, monitoring, and cancellation."""

from __future__ import annotations

import math
import threading
import time
import uuid
from typing import Any

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTolerance
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from embodied_interfaces.msg import SafetyStatus
from embodied_sim.configuration import RobotConfig, load_robot_config

from .collision_checker import CollisionChecker
from .configuration import MotionConfig, load_motion_config
from .planning_scene import PlanningScene
from .planning_types import (
    ExecutionResult,
    ExecutionStatus,
    FailureReason,
    TimedTrajectory,
)
from .trajectory_validation import TrajectoryValidator


def _duration_from_seconds(seconds: float) -> Duration:
    value = max(0.0, float(seconds))
    sec = int(math.floor(value))
    nanosec = int(round((value - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return Duration(sec=sec, nanosec=nanosec)


def _stamp_seconds(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


# Conservatively dilate command timing on ROS execution without changing the
# geometric path or validation limits. The discrete feedback controller has
# finite tracking bandwidth; a 25% timing margin keeps reference-tracking
# error comfortably inside the unchanged configured limit across CPU-only hosts.
_EXECUTION_TIMING_MARGIN = 1.25


def _time_dilate_trajectory(trajectory: TimedTrajectory, factor: float) -> TimedTrajectory:
    scale = float(factor)
    if not np.isfinite(scale) or scale <= 1.0:
        return trajectory
    return TimedTrajectory(
        joint_names=trajectory.joint_names,
        times_s=np.asarray(trajectory.times_s, dtype=float) * scale,
        positions=np.asarray(trajectory.positions, dtype=float).copy(),
        velocities=np.asarray(trajectory.velocities, dtype=float) / scale,
        accelerations=(
            np.asarray(trajectory.accelerations, dtype=float) / (scale * scale)
            if trajectory.accelerations is not None
            else None
        ),
        duration_s=float(trajectory.duration_s) * scale,
        metadata={
            **dict(trajectory.metadata),
            "execution_timing_margin": scale,
        },
    )


class TrajectoryExecutor:
    """Reusable asynchronous ROS action client for planned joint trajectories."""

    def __init__(
        self,
        *,
        config_dir: Any = None,
        robot_cfg: RobotConfig | None = None,
        motion_cfg: MotionConfig | None = None,
        node_name: str | None = None,
        action_name: str = "/arm_controller/follow_joint_trajectory",
        joint_states_topic: str = "/joint_states",
        clock_topic: str = "/clock",
        safety_topic: str = "/safety/status",
        diagnostics_topic: str = "/diagnostics",
        node: Any = None,
        subscribe: bool = True,
    ) -> None:
        self.robot_cfg = robot_cfg or load_robot_config(config_dir)
        self.motion_cfg = motion_cfg or load_motion_config(config_dir)
        self.cfg = self.motion_cfg.executor
        self.validator = TrajectoryValidator(self.robot_cfg, self.motion_cfg)
        self._owns_rclpy_context = False
        self._owns_node = node is None
        if node is None and not rclpy.ok():
            rclpy.init()
            self._owns_rclpy_context = True
        unique = uuid.uuid4().hex[:8]
        self._node = Node(node_name or f"trajectory_executor_{unique}") if node is None else node
        self._callback_group = ReentrantCallbackGroup()
        self._lock = threading.Lock()
        self._action_client = ActionClient(
            self._node,
            FollowJointTrajectory,
            action_name,
            callback_group=self._callback_group,
        )
        self._clock_sim_s: float | None = None
        self._clock_wall_s: float | None = None
        self._joint_states: dict[str, float] = {}
        self._joint_stamp_sim_s: float | None = None
        self._joint_wall_s: float | None = None
        self._safety_state = "UNKNOWN"
        self._estop_engaged = False
        self._safety_faults: tuple[str, ...] = ()
        self._safety_message = ""
        self._safety_wall_s: float | None = None
        self._reset_in_progress = False
        self._estop_event = threading.Event()
        self._last_estop_wall_s: float | None = None
        self._reset_generation: int | None = None
        self._diagnostics: dict[str, dict[str, str]] = {}
        self._diagnostics_wall_s: float | None = None
        self._active_cancel_event: threading.Event | None = None
        self._active_goal_handle: Any = None
        self._active_feedback: dict[str, Any] = {}
        self._feedback_lock = threading.Lock()
        self._last_feedback_samples: list[dict[str, Any]] = []

        qos_sensor = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        qos_latched = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        if subscribe:
            self._node.create_subscription(
                Clock, clock_topic, self._on_clock, qos_sensor, callback_group=self._callback_group
            )
            self._node.create_subscription(
                JointState,
                joint_states_topic,
                self._on_joint_state,
                qos_sensor,
                callback_group=self._callback_group,
            )
            self._node.create_subscription(
                SafetyStatus,
                safety_topic,
                self._on_safety,
                qos_latched,
                callback_group=self._callback_group,
            )
            self._node.create_subscription(
                DiagnosticArray,
                diagnostics_topic,
                self._on_diagnostics,
                QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
                callback_group=self._callback_group,
            )
        self._executor: Any = None
        self._spin_stop = False
        self._spin_thread: threading.Thread | None = None
        if self._owns_node:
            self._executor = MultiThreadedExecutor(num_threads=2)
            self._executor.add_node(self._node)
            self._spin_thread = threading.Thread(
                target=self._spin_loop, name="trajectory_executor_spin", daemon=True
            )
            self._spin_thread.start()

    def _spin_loop(self) -> None:
        try:
            self._executor.spin()
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        if not self._owns_node:
            return
        self._spin_stop = True
        if self._executor is not None:
            try:
                self._executor.shutdown(timeout_sec=1.0)
            except Exception:  # noqa: BLE001
                pass
        thread = self._spin_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        try:
            self._node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if self._owns_rclpy_context and rclpy.ok():
            rclpy.shutdown()

    def __enter__(self) -> TrajectoryExecutor:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # --------------------------------------------------------------- callbacks
    # Public ingestion hooks allow one shared set of ROS subscriptions when an
    # owning node (for example the skill server) supplies the monitored topics.
    def ingest_clock(self, msg: Clock) -> None:
        self._on_clock(msg)

    def ingest_joint_state(self, msg: JointState) -> None:
        self._on_joint_state(msg)

    def ingest_safety(self, msg: SafetyStatus) -> None:
        self._on_safety(msg)

    def ingest_diagnostics(self, msg: DiagnosticArray) -> None:
        self._on_diagnostics(msg)

    def _on_clock(self, msg: Clock) -> None:
        with self._lock:
            self._clock_sim_s = _stamp_seconds(msg.clock)
            self._clock_wall_s = time.monotonic()

    def _on_joint_state(self, msg: JointState) -> None:
        names = {
            str(name): float(value) for name, value in zip(msg.name, msg.position, strict=False)
        }
        stamp = _stamp_seconds(msg.header.stamp)
        with self._lock:
            self._joint_states = names
            self._joint_stamp_sim_s = stamp if stamp > 0.0 else None
            self._joint_wall_s = time.monotonic()

    def _on_safety(self, msg: SafetyStatus) -> None:
        wall = time.monotonic()
        with self._lock:
            self._safety_state = str(msg.state)
            self._estop_engaged = bool(msg.estop_engaged) or self._safety_state == "ESTOP"
            self._safety_faults = tuple(str(v) for v in msg.active_faults)
            self._safety_message = str(msg.message)
            self._safety_wall_s = wall
            if self._estop_engaged:
                if not self._estop_event.is_set():
                    self._last_estop_wall_s = wall
                self._estop_event.set()
            elif self._safety_state == "NOMINAL":
                self._estop_event.clear()

    def _on_diagnostics(self, msg: DiagnosticArray) -> None:
        parsed: dict[str, dict[str, str]] = {}
        for status in msg.status:
            parsed[str(status.name)] = {str(kv.key): str(kv.value) for kv in status.values}
        wall = time.monotonic()
        with self._lock:
            self._diagnostics = parsed
            self._diagnostics_wall_s = wall
            simulation = parsed.get("simulation", {})
            if "reset_generation" in simulation:
                try:
                    self._reset_generation = int(float(simulation["reset_generation"]))
                except (TypeError, ValueError):
                    pass
            if "reset_in_progress" in simulation:
                self._reset_in_progress = (
                    str(simulation["reset_in_progress"]).strip().lower() == "true"
                )

    # ---------------------------------------------------------------- helpers
    def wait_for_server(self, timeout_s: float | None = None) -> bool:
        timeout = self.cfg.server_wait_timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < deadline:
            if self._action_client.server_is_ready():
                return True
            time.sleep(0.02)
        return self._action_client.server_is_ready()

    def _current_arm_positions(self) -> np.ndarray | None:
        with self._lock:
            values = dict(self._joint_states)
        names = self.robot_cfg.ros_joint_names
        if any(name not in values for name in names):
            return None
        array = np.array([values[name] for name in names], dtype=float)
        if not np.isfinite(array).all():
            return None
        return array

    def _joint_state_fresh(self, now_wall: float) -> bool:
        with self._lock:
            wall = self._joint_wall_s
            stamp = self._joint_stamp_sim_s
            clock = self._clock_sim_s
        if wall is None:
            return False
        if now_wall - wall > self.cfg.state_stale_wall_s:
            return False
        if stamp is not None and clock is not None:
            if clock - stamp > max(0.5, self.cfg.state_stale_wall_s):
                return False
        return True

    def _safety_status_fresh(self, now_wall: float) -> bool:
        with self._lock:
            wall = self._safety_wall_s
        return wall is not None and (now_wall - wall) <= float(self.cfg.state_stale_wall_s)

    def _reset_current_safety(self) -> tuple[str, bool, tuple[str, ...], str]:
        with self._lock:
            return (
                self._safety_state,
                self._estop_engaged,
                self._safety_faults,
                self._safety_message,
            )

    def _reset_current_generation(self, scene: PlanningScene | None) -> int | None:
        with self._lock:
            value = self._reset_generation
        if value is not None:
            return value
        if scene is not None:
            return scene.reset_generation
        return None

    def _clock_value(self) -> float | None:
        with self._lock:
            return self._clock_sim_s

    def request_cancel(self) -> None:
        event = self._active_cancel_event
        if event is not None:
            event.set()

    @property
    def last_feedback_samples(self) -> list[dict[str, Any]]:
        with self._feedback_lock:
            return [dict(sample) for sample in self._last_feedback_samples]

    def _build_goal(self, trajectory: TimedTrajectory) -> FollowJointTrajectory.Goal:
        goal = FollowJointTrajectory.Goal()
        message = JointTrajectory()
        message.joint_names = list(self.robot_cfg.ros_joint_names)
        canonical_names = list(self.robot_cfg.ros_joint_names)
        if list(trajectory.joint_names) == canonical_names:
            reorder = list(range(7))
        else:
            names = list(trajectory.joint_names)
            if sorted(names) != sorted(canonical_names):
                raise ValueError("trajectory joint names do not match robot joint names")
            reorder = [names.index(name) for name in canonical_names]
        for index in range(len(trajectory.times_s)):
            point = JointTrajectoryPoint()
            point.positions = [float(trajectory.positions[index, column]) for column in reorder]
            point.velocities = [float(trajectory.velocities[index, column]) for column in reorder]
            if trajectory.accelerations is not None:
                point.accelerations = [
                    float(trajectory.accelerations[index, column]) for column in reorder
                ]
            point.time_from_start = _duration_from_seconds(float(trajectory.times_s[index]))
            message.points.append(point)
        goal.trajectory = message
        # Request a tighter settling tolerance than the executor's independent
        # final verification threshold (which matches the default controller
        # tolerance), leaving margin for measurement timing near completion.
        tight_goal_tolerance = min(
            self.cfg.goal_tolerance_rad * 0.5,
            float(self.robot_cfg.default_goal_tolerance),
        )
        tight_goal_tolerance = max(tight_goal_tolerance, 0.005)
        for name in canonical_names:
            tolerance = JointTolerance()
            tolerance.name = name
            tolerance.position = float(tight_goal_tolerance)
            goal.goal_tolerance.append(tolerance)
        return goal

    def _result(
        self,
        outcome: ExecutionStatus,
        message: str,
        *,
        action_status: int | None = None,
        error_code: int | None = None,
        error_string: str = "",
        metrics: dict[str, float] | None = None,
        detail: dict[str, Any] | None = None,
    ) -> ExecutionResult:
        with self._feedback_lock:
            feedback_count = int(self._active_feedback.get("count", 0))
        return ExecutionResult(
            outcome=outcome,
            success=outcome is ExecutionStatus.SUCCEEDED,
            message=message,
            action_status=action_status,
            action_error_code=error_code,
            action_error_string=error_string,
            feedback_count=feedback_count,
            metrics=dict(metrics or {}),
            detail=dict(detail or {}),
        )

    # --------------------------------------------------------------- execution
    def execute(
        self,
        trajectory: TimedTrajectory,
        *,
        checker: CollisionChecker | None = None,
        scene: PlanningScene | None = None,
        expected_scene_version: int | None = None,
        expected_reset_generation: int | None = None,
        validate_before_execution: bool = True,
        tracking_error_limit_rad: float | None = None,
        goal_tolerance_rad: float | None = None,
        wall_timeout_s: float | None = None,
        cancel_event: threading.Event | None = None,
        gripper_width_m: float = 0.08,
    ) -> ExecutionResult:
        started_wall = time.monotonic()
        trajectory = _time_dilate_trajectory(trajectory, _EXECUTION_TIMING_MARGIN)
        self._active_cancel_event = cancel_event or threading.Event()
        self._active_goal_handle = None
        with self._feedback_lock:
            self._active_feedback = {
                "count": 0,
                "errors": [],
                "max_error": 0.0,
            }
            self._last_feedback_samples = []
        tracking_limit = (
            self.cfg.tracking_error_limit_rad
            if tracking_error_limit_rad is None
            else float(tracking_error_limit_rad)
        )
        goal_tolerance = (
            self.cfg.goal_tolerance_rad if goal_tolerance_rad is None else float(goal_tolerance_rad)
        )
        validation_detail: dict[str, Any] = {}
        if not self.wait_for_server(self.cfg.server_wait_timeout_s):
            return self._result(
                ExecutionStatus.SERVER_UNAVAILABLE,
                "follow_joint_trajectory action server unavailable",
            )
        state_deadline = time.monotonic() + max(0.5, self.cfg.state_stale_wall_s)
        while time.monotonic() < state_deadline:
            now = time.monotonic()
            if (
                self._joint_state_fresh(now)
                and self._safety_status_fresh(now)
                and self._current_arm_positions() is not None
            ):
                break
            time.sleep(0.01)
        if not self._joint_state_fresh(time.monotonic()):
            return self._result(
                ExecutionStatus.STATE_STALE,
                "no fresh joint state available for pre-execution validation",
            )
        if not self._safety_status_fresh(time.monotonic()):
            return self._result(
                ExecutionStatus.STATE_STALE,
                "no fresh safety status available for pre-execution validation",
            )
        actual_start = self._current_arm_positions()
        if actual_start is None:
            return self._result(
                ExecutionStatus.STATE_STALE, "joint state stream is missing arm positions"
            )
        safety_state, estop, faults, safety_message = self._reset_current_safety()
        if safety_state != "NOMINAL" and not estop:
            return self._result(
                ExecutionStatus.STATE_STALE,
                f"motion rejected while safety state is {safety_state}: {safety_message}",
                metrics={"duration_wall_s": time.monotonic() - started_wall},
                detail={"safety_state": safety_state, "active_faults": list(faults)},
            )
        if estop:
            return self._result(
                ExecutionStatus.ESTOPPED,
                f"simulator safety is latched ESTOP: {safety_message}",
                metrics={"duration_wall_s": time.monotonic() - started_wall},
                detail={"safety_state": safety_state, "active_faults": list(faults)},
            )
        if faults or safety_state in ("DEGRADED", "FAULT"):
            return self._result(
                ExecutionStatus.COLLISION,
                f"motion rejected while safety state is {safety_state}: "
                f"{', '.join(faults) or safety_message}",
                metrics={"duration_wall_s": time.monotonic() - started_wall},
                detail={"safety_state": safety_state, "active_faults": list(faults)},
            )
        current_generation = self._reset_current_generation(scene)
        if (
            expected_reset_generation is not None
            and current_generation is not None
            and int(current_generation) != int(expected_reset_generation)
        ):
            return self._result(
                ExecutionStatus.RESET,
                f"simulation reset generation changed: planned {expected_reset_generation}, "
                f"current {current_generation}",
                metrics={"duration_wall_s": time.monotonic() - started_wall},
            )
        if expected_scene_version is not None:
            current_scene_version: int | None = None
            if scene is not None:
                current_scene_version = scene.version
            elif checker is not None:
                current_scene_version = checker.scene_version
            if current_scene_version is None or int(current_scene_version) != int(
                expected_scene_version
            ):
                return self._result(
                    ExecutionStatus.SCENE_CHANGED,
                    f"planning scene changed: planned version {expected_scene_version}, "
                    f"current {current_scene_version}",
                    metrics={"duration_wall_s": time.monotonic() - started_wall},
                )
        if validate_before_execution:
            if checker is None and scene is not None:
                snapshot = scene.snapshot()
                checker = snapshot.create_checker(self.robot_cfg, self.motion_cfg)
            if checker is None:
                return self._result(
                    ExecutionStatus.INVALID_TRAJECTORY,
                    "trajectory validation requires a planning scene or collision checker",
                )
            validation = self.validator.validate(
                trajectory,
                checker=checker,
                expected_scene_version=expected_scene_version,
                current_scene_version=checker.scene_version,
                expected_reset_generation=expected_reset_generation,
                current_reset_generation=current_generation,
                actual_joint_positions=actual_start,
                validate_collision=True,
                gripper_width_m=gripper_width_m,
            )
            validation_detail = validation.as_dict()
            if not validation.valid:
                mapping = {
                    FailureReason.STALE_START: ExecutionStatus.STALE_START,
                    FailureReason.SCENE_CHANGED: ExecutionStatus.SCENE_CHANGED,
                    FailureReason.RESET: ExecutionStatus.RESET,
                    FailureReason.COLLISION_DETECTED: ExecutionStatus.COLLISION,
                }
                outcome = mapping.get(validation.failure_reason, ExecutionStatus.INVALID_TRAJECTORY)
                return self._result(
                    outcome,
                    validation.message,
                    metrics={"duration_wall_s": time.monotonic() - started_wall},
                    detail={"validation": validation_detail},
                )
        try:
            goal = self._build_goal(trajectory)
        except ValueError as exc:
            return self._result(ExecutionStatus.INVALID_TRAJECTORY, str(exc))

        def on_feedback(message: Any) -> None:
            feedback = message.feedback
            error_positions = list(feedback.error.positions)
            if not error_positions and feedback.desired.positions and feedback.actual.positions:
                error_positions = [
                    float(d) - float(a)
                    for d, a in zip(
                        feedback.desired.positions, feedback.actual.positions, strict=False
                    )
                ]
            if not error_positions:
                return
            error_array = np.asarray(error_positions, dtype=float)
            if not np.isfinite(error_array).all():
                return
            max_error = float(np.max(np.abs(error_array)))
            stamp = feedback.header.stamp
            sim_time = (
                float(stamp.sec) + float(stamp.nanosec) * 1e-9
                if (int(stamp.sec) != 0 or int(stamp.nanosec) != 0)
                else None
            )
            with self._feedback_lock:
                self._active_feedback["count"] += 1
                self._active_feedback["errors"].append(error_array.copy())
                self._active_feedback["max_error"] = max(
                    float(self._active_feedback["max_error"]), max_error
                )
                if len(self._last_feedback_samples) < 5000:
                    self._last_feedback_samples.append(
                        {
                            "sim_time_s": sim_time,
                            "desired_positions": [float(v) for v in feedback.desired.positions],
                            "actual_positions": [float(v) for v in feedback.actual.positions],
                            "error_positions": [float(v) for v in error_array],
                        }
                    )

        goal_sent_wall = time.monotonic()
        send_future = self._action_client.send_goal_async(goal, feedback_callback=on_feedback)
        deadline_accept = goal_sent_wall + self.cfg.goal_response_timeout_s
        while not send_future.done():
            if time.monotonic() > deadline_accept:
                return self._result(
                    ExecutionStatus.TIMEOUT,
                    "timed out waiting for action goal acceptance",
                    metrics={"duration_wall_s": time.monotonic() - started_wall},
                )
            if self._active_cancel_event.is_set():
                break
            time.sleep(0.005)
        if not send_future.done():
            return self._result(
                ExecutionStatus.CANCELLED,
                "cancelled while waiting for goal acceptance",
                metrics={"duration_wall_s": time.monotonic() - started_wall},
            )
        goal_handle = send_future.result()
        if not goal_handle.accepted:
            return self._result(
                ExecutionStatus.GOAL_REJECTED,
                "simulator rejected the trajectory goal",
                metrics={"duration_wall_s": time.monotonic() - started_wall},
            )
        self._active_goal_handle = goal_handle
        result_future = goal_handle.get_result_async()
        sim_start = self._clock_value()
        baseline_generation = self._reset_current_generation(scene)
        max_allowed_wall = (
            float(wall_timeout_s)
            if wall_timeout_s is not None
            else self.cfg.wall_timeout_margin_s
            + self.cfg.wall_timeout_scale * max(0.5, float(trajectory.duration_s))
        )
        sim_timeout_limit = (
            float(trajectory.duration_s)
            + max(2.0, float(self.robot_cfg.goal_time_tolerance_s))
            + 0.5
        )
        cancel_requested_wall: float | None = None
        estop_observed_wall: float | None = None
        reset_observed = False
        reset_wait_deadline: float | None = None
        tracking_violation = False
        cancel_sent = False
        tracking_cancel_sent = False
        safety_unavailable = False
        timeout_reason = ""
        timeout_deadline: float | None = None
        wait_result_until: float | None = None
        while not result_future.done():
            now = time.monotonic()
            with self._lock:
                generation = self._reset_generation
                reset_in_progress = bool(self._reset_in_progress)
            if reset_in_progress or (
                baseline_generation is not None
                and generation is not None
                and generation != baseline_generation
            ):
                reset_observed = True
            if reset_observed:
                # A simulator reset cancels the active goal and blocks physics
                # publication while rebuilding/swapping state.  Cancel now and
                # wait boundedly for the server's reset result; do not mislabel
                # the expected safety-stream pause as a separate motion fault.
                if reset_wait_deadline is None:
                    reset_wait_deadline = now + max(
                        10.0, float(self.cfg.cancel_response_timeout_s) + 2.0
                    )
                if not cancel_sent:
                    cancel_sent = True
                    cancel_requested_wall = now
                    try:
                        goal_handle.cancel_goal_async()
                    except Exception:  # noqa: BLE001
                        pass
                if now > reset_wait_deadline:
                    timeout_reason = "simulation reset result timeout"
                    timeout_deadline = now
                    break
            if timeout_reason:
                if timeout_deadline is not None and now > timeout_deadline:
                    break
                time.sleep(0.005)
                continue
            if cancel_sent and cancel_requested_wall is not None and not reset_observed:
                if now - cancel_requested_wall > self.cfg.cancel_response_timeout_s:
                    timeout_reason = "cancellation response timeout"
                    timeout_deadline = now
                    break
            elif tracking_cancel_sent and tracking_violation:
                if wait_result_until is not None and now > wait_result_until:
                    timeout_reason = "tracking-error cancellation response timeout"
                    break
            if self._active_cancel_event.is_set() and not cancel_sent:
                cancel_sent = True
                cancel_requested_wall = now
                try:
                    goal_handle.cancel_goal_async()
                except Exception:  # noqa: BLE001
                    pass
            if self._estop_event.is_set() and estop_observed_wall is None:
                with self._lock:
                    estop_observed_wall = self._last_estop_wall_s or now
            if (
                estop_observed_wall is None
                and not reset_observed
                and not self._safety_status_fresh(now)
            ):
                safety_unavailable = True
                if not timeout_reason:
                    timeout_reason = "safety status unavailable (stale or missing)"
                    timeout_deadline = now + self.cfg.cancel_response_timeout_s
                if not cancel_sent:
                    cancel_sent = True
                    cancel_requested_wall = now
                    try:
                        goal_handle.cancel_goal_async()
                    except Exception:  # noqa: BLE001
                        pass
            with self._feedback_lock:
                max_error = float(self._active_feedback.get("max_error", 0.0))
            if max_error > tracking_limit and not tracking_violation and not cancel_sent:
                tracking_violation = True
                tracking_cancel_sent = True
                wait_result_until = now + self.cfg.cancel_response_timeout_s
                try:
                    goal_handle.cancel_goal_async()
                except Exception:  # noqa: BLE001
                    pass
            if now - goal_sent_wall > max_allowed_wall:
                timeout_reason = "execution wall-clock watchdog timeout"
                timeout_deadline = now + 0.5
                try:
                    goal_handle.cancel_goal_async()
                except Exception:  # noqa: BLE001
                    pass
                if not cancel_sent:
                    cancel_sent = True
                    cancel_requested_wall = now
            sim_now = self._clock_value()
            if sim_start is not None and sim_now is not None:
                if sim_now - sim_start > sim_timeout_limit:
                    timeout_reason = "simulation-time execution timeout"
                    timeout_deadline = now + 0.5
                    try:
                        goal_handle.cancel_goal_async()
                    except Exception:  # noqa: BLE001
                        pass
            time.sleep(0.005)
        result_wall = time.monotonic()
        action_status: int | None = None
        error_code: int | None = None
        error_string = ""
        if result_future.done():
            try:
                response = result_future.result()
                action_status = int(response.status)
                error_code = int(response.result.error_code)
                error_string = str(response.result.error_string)
            except Exception as exc:  # noqa: BLE001
                error_string = f"failed to read action result: {type(exc).__name__}: {exc}"
        if result_future.done():
            # Brief wait for joint state to reflect final measured pose.
            time.sleep(0.02)
        with self._feedback_lock:
            errors = list(self._active_feedback["errors"])
            feedback_count = int(self._active_feedback["count"])
            max_feedback_error = float(self._active_feedback["max_error"])
        final_actual = self._current_arm_positions()
        final_target = (
            np.asarray(trajectory.positions[-1], dtype=float)
            if len(trajectory.positions) > 0
            else None
        )
        if final_actual is not None and final_target is not None:
            final_error = float(np.max(np.abs(final_actual - final_target)))
        elif errors:
            final_error = float(np.max(np.abs(errors[-1])))
        else:
            final_error = -1.0
        rmse = 0.0
        if errors:
            stacked = np.vstack(errors)
            rmse = float(np.sqrt(np.mean(stacked**2)))
        sim_end = self._clock_value()
        duration_wall = result_wall - goal_sent_wall
        duration_sim = (
            float(sim_end - sim_start) if sim_start is not None and sim_end is not None else -1.0
        )
        metrics = {
            "duration_wall_s": float(duration_wall),
            "duration_sim_s": float(duration_sim),
            "tracking_rmse_rad": float(rmse),
            "max_tracking_error_rad": float(max_feedback_error),
            "final_error_rad": float(final_error),
        }
        if cancel_requested_wall is not None:
            metrics["cancellation_latency_s"] = float(result_wall - cancel_requested_wall)
        if estop_observed_wall is not None:
            metrics["estop_client_result_latency_s"] = float(
                max(0.0, result_wall - estop_observed_wall)
            )
        detail = {
            "validation": validation_detail,
            "feedback_count": feedback_count,
            "cancel_requested": cancel_requested_wall is not None,
            "tracking_violation": tracking_violation,
            "safety_unavailable": safety_unavailable,
            "estop_observed": estop_observed_wall is not None or self._estop_event.is_set(),
            "reset_observed": reset_observed,
            "timeout_reason": timeout_reason,
            "action_status": action_status,
            "action_error_code": error_code,
            "action_error_string": error_string,
        }
        # Outcome precedence: a simulator reset explicitly reported by the
        # action server is the trajectory's terminating event, even if the
        # same blocking reset window also made safety status temporarily
        # unavailable or the independent monitor raced an e-stop.  Safety
        # remains stopped either way; the reset classification avoids
        # misreporting reset cancellation as an operator e-stop.
        if reset_observed or "scenario reset" in error_string.lower():
            return self._result(
                ExecutionStatus.RESET,
                f"trajectory interrupted by simulation reset: {error_string}",
                action_status=action_status,
                error_code=error_code,
                error_string=error_string,
                metrics=metrics,
                detail=detail,
            )
        if estop_observed_wall is not None or self._estop_event.is_set():
            return self._result(
                ExecutionStatus.ESTOPPED,
                f"emergency stop interrupted trajectory execution: {error_string}",
                action_status=action_status,
                error_code=error_code,
                error_string=error_string,
                metrics=metrics,
                detail=detail,
            )
        if safety_unavailable:
            return self._result(
                ExecutionStatus.STATE_STALE,
                "trajectory interrupted: safety status unavailable (stale or missing)",
                action_status=action_status,
                error_code=error_code,
                error_string=error_string,
                metrics=metrics,
                detail=detail,
            )
        if tracking_violation:
            return self._result(
                ExecutionStatus.TRACKING_ERROR,
                f"tracking error {max_feedback_error:.4f} rad exceeded limit "
                f"{tracking_limit:.4f} rad; goal cancelled",
                action_status=action_status,
                error_code=error_code,
                error_string=error_string,
                metrics=metrics,
                detail=detail,
            )
        if (
            cancel_requested_wall is not None
            and not timeout_reason
            and (action_status in (None, 5) or self._active_cancel_event.is_set())
        ):
            return self._result(
                ExecutionStatus.CANCELLED,
                "trajectory canceled by client",
                action_status=action_status,
                error_code=error_code,
                error_string=error_string,
                metrics=metrics,
                detail=detail,
            )
        if timeout_reason:
            return self._result(
                ExecutionStatus.TIMEOUT,
                timeout_reason,
                action_status=action_status,
                error_code=error_code,
                error_string=error_string,
                metrics=metrics,
                detail=detail,
            )
        if action_status == 4 and error_code == 0:
            if final_error >= 0.0 and final_error > goal_tolerance + 1e-6:
                return self._result(
                    ExecutionStatus.TRACKING_ERROR,
                    f"goal result succeeded but measured final error {final_error:.4f} rad "
                    f"exceeds {goal_tolerance:.4f} rad",
                    action_status=action_status,
                    error_code=error_code,
                    error_string=error_string,
                    metrics=metrics,
                    detail=detail,
                )
            return self._result(
                ExecutionStatus.SUCCEEDED,
                "trajectory execution succeeded within goal tolerance",
                action_status=action_status,
                error_code=error_code,
                error_string=error_string,
                metrics=metrics,
                detail=detail,
            )
        if action_status == 5:
            return self._result(
                ExecutionStatus.CANCELLED,
                "trajectory goal canceled",
                action_status=action_status,
                error_code=error_code,
                error_string=error_string,
                metrics=metrics,
                detail=detail,
            )
        lowered = error_string.lower()
        if "emergency stop" in lowered:
            outcome = ExecutionStatus.ESTOPPED
        elif "scenario reset" in lowered:
            outcome = ExecutionStatus.RESET
        elif "safety stop" in lowered or "contact fault" in lowered:
            outcome = ExecutionStatus.COLLISION
        elif "execution timeout" in lowered:
            outcome = ExecutionStatus.TIMEOUT
        elif "path tolerance" in lowered or "goal tolerance" in lowered:
            outcome = ExecutionStatus.TRACKING_ERROR
        else:
            outcome = ExecutionStatus.GOAL_REJECTED
        return self._result(
            outcome,
            f"trajectory action ended with status {action_status}: {error_string}",
            action_status=action_status,
            error_code=error_code,
            error_string=error_string,
            metrics=metrics,
            detail=detail,
        )
