"""ROS 2 skill-server node exposing the catalogued manipulation skills."""

from __future__ import annotations

import json
import math
import queue
import signal
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .configuration import load_skills_config
from .context import CancelToken, GripperFeedback, RobotSnapshot, SafetyState, SceneRefreshOutcome
from .holding import HoldingStateManager
from .motion_backend import LocalMotionBackend
from .scene_state import SkillSceneSession
from .skill_base import SkillGuards
from .trace import SkillTraceWriter
from .types import (
    OutcomeCode,
    SkillResultModel,
)


def _json_safe(value: Any) -> Any:
    """Recursively replace non-finite floats and models with JSON-safe values."""

    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump(mode="json"))
    if hasattr(value, "as_dict"):
        return _json_safe(value.as_dict())
    return value


def _json_dumps(value: Any) -> str:
    return json.dumps(_json_safe(value), sort_keys=True, default=str, allow_nan=False)


def _ros_pose_to_dict(message: Any) -> dict[str, Any]:
    position = message.position
    orientation = message.orientation
    return {
        "position_m": [float(position.x), float(position.y), float(position.z)],
        "orientation_xyzw": [
            float(orientation.x),
            float(orientation.y),
            float(orientation.z),
            float(orientation.w),
        ],
    }


class RosSkillTransport:
    """ROS action/topic adapter implementing the execution transport protocol."""

    def __init__(self, node: Any, config_dir: Path | None = None) -> None:
        from control_msgs.action import GripperCommand
        from diagnostic_msgs.msg import DiagnosticArray
        from rclpy.action import ActionClient
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import JointState

        from embodied_interfaces.msg import SafetyStatus
        from embodied_motion.trajectory_executor import TrajectoryExecutor
        from embodied_sim.configuration import load_robot_config

        self.node = node
        self.robot_cfg = load_robot_config(config_dir)
        self.group = ReentrantCallbackGroup()
        # Keep high-rate state subscriptions on a lightweight dedicated node so
        # the skill action server's wait set is not rebuilt on every telemetry
        # message; this substantially reduces CPU/GIL contention during
        # planning and trajectory execution.
        self._monitor_node = Node(f"skill_state_monitor_{uuid.uuid4().hex[:8]}")
        self._lock = threading.RLock()
        self._arm_names = list(self.robot_cfg.ros_joint_names)
        self._finger_names = list(self.robot_cfg.ros_gripper_joints)
        self._joints: dict[str, float] = {}
        self._joint_stamp_s = 0.0
        self._joint_wall_s: float | None = None
        self._gripper_width_m = 0.04
        self._clock_sim_s = 0.0
        self._clock_wall_s: float | None = None
        self._safety_state = "UNKNOWN"
        self._estop_engaged = False
        self._safety_faults: tuple[str, ...] = ()
        self._safety_message = ""
        self._safety_wall_s: float | None = None
        self._diagnostics: dict[str, dict[str, str]] = {}
        self._diagnostics_wall_s: float | None = None
        self._reset_generation = 0
        qos_sensor = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=50,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        qos_reliable = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        qos_latched = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._monitor_executor = SingleThreadedExecutor()
        self._monitor_node.create_subscription(
            JointState, "/joint_states", self._on_joint_state, qos_sensor
        )
        self._monitor_node.create_subscription(Clock, "/clock", self._on_clock, qos_reliable)
        self._monitor_node.create_subscription(
            SafetyStatus, "/safety/status", self._on_safety, qos_latched
        )
        self._monitor_node.create_subscription(
            DiagnosticArray, "/diagnostics", self._on_diagnostics, qos_reliable
        )
        self._monitor_executor.add_node(self._monitor_node)
        self._monitor_stop = threading.Event()
        self._monitor_thread = threading.Thread(
            target=self._spin_monitor, name="skill_state_monitor_spin", daemon=True
        )
        self._monitor_thread.start()
        self._gripper_client = ActionClient(
            node,
            GripperCommand,
            "/gripper_controller/gripper_cmd",
            callback_group=self.group,
        )
        self._GripperCommand = GripperCommand
        self.executor = TrajectoryExecutor(config_dir=config_dir, node=node, subscribe=False)

    def _spin_monitor(self) -> None:
        try:
            self._monitor_executor.spin()
        except Exception:  # noqa: BLE001
            pass

    def _on_joint_state(self, message: Any) -> None:
        with self._lock:
            for name, position, _velocity in zip(
                message.name, message.position, message.velocity, strict=False
            ):
                self._joints[str(name)] = float(position)
            stamp = float(message.header.stamp.sec) + float(message.header.stamp.nanosec) * 1e-9
            self._joint_stamp_s = stamp
            self._joint_wall_s = time.monotonic()
            if all(name in self._joints for name in self._finger_names):
                self._gripper_width_m = float(
                    sum(self._joints[name] for name in self._finger_names)
                )
        executor = getattr(self, "executor", None)
        if executor is not None:
            executor.ingest_joint_state(message)

    def _on_clock(self, message: Any) -> None:
        with self._lock:
            self._clock_sim_s = float(message.clock.sec) + float(message.clock.nanosec) * 1e-9
            self._clock_wall_s = time.monotonic()
        executor = getattr(self, "executor", None)
        if executor is not None:
            executor.ingest_clock(message)

    def _on_safety(self, message: Any) -> None:
        with self._lock:
            self._safety_state = str(message.state)
            self._estop_engaged = bool(message.estop_engaged) or self._safety_state == "ESTOP"
            self._safety_faults = tuple(str(v) for v in message.active_faults)
            self._safety_message = str(message.message)
            self._safety_wall_s = time.monotonic()
        executor = getattr(self, "executor", None)
        if executor is not None:
            executor.ingest_safety(message)

    def _on_diagnostics(self, message: Any) -> None:
        with self._lock:
            parsed: dict[str, dict[str, str]] = {}
            for status in message.status:
                values = {str(kv.key): str(kv.value) for kv in status.values}
                parsed[str(status.name)] = values
            self._diagnostics = parsed
            self._diagnostics_wall_s = time.monotonic()
            simulation = parsed.get("simulation", {})
            raw_generation = simulation.get("reset_generation")
            if raw_generation is not None:
                try:
                    self._reset_generation = int(float(raw_generation))
                except ValueError:
                    pass
        executor = getattr(self, "executor", None)
        if executor is not None:
            executor.ingest_diagnostics(message)

    def robot_snapshot(self) -> RobotSnapshot:
        with self._lock:
            joints = dict(self._joints)
            stamp = float(self._joint_stamp_s)
            wall = self._joint_wall_s
            generation = int(self._reset_generation)
            width = float(self._gripper_width_m)
        if wall is None or time.monotonic() - wall > 1.5:
            return RobotSnapshot(
                arm_q=(),
                gripper_width_m=width,
                timestamp_s=stamp,
                reset_generation=generation,
                valid=False,
                message="joint state stream missing or stale (>1.5 s wall)",
            )
        missing = [name for name in self._arm_names if name not in joints]
        if missing:
            return RobotSnapshot(
                arm_q=(),
                gripper_width_m=width,
                timestamp_s=stamp,
                reset_generation=generation,
                valid=False,
                message=f"joint state missing arm joints: {', '.join(missing)}",
            )
        arm_q = tuple(float(joints[name]) for name in self._arm_names)
        if not all(math.isfinite(v) for v in arm_q) or not math.isfinite(width):
            return RobotSnapshot(
                arm_q=(),
                gripper_width_m=width,
                timestamp_s=stamp,
                reset_generation=generation,
                valid=False,
                message="joint state contains non-finite values",
            )
        return RobotSnapshot(
            arm_q=arm_q,
            gripper_width_m=width,
            timestamp_s=stamp,
            reset_generation=generation,
            valid=True,
            message="ok",
        )

    def safety_state(self) -> SafetyState:
        with self._lock:
            return SafetyState(
                state=self._safety_state,
                estop_engaged=bool(self._estop_engaged),
                active_faults=tuple(self._safety_faults),
                message=self._safety_message,
                timestamp_monotonic_s=float(self._safety_wall_s or 0.0),
            )

    def execute_joint_trajectory(
        self,
        trajectory: Any,
        *,
        gripper_width_m: float,
        expected_scene_version: int,
        expected_reset_generation: int,
        cancel: CancelToken,
        timeout_s: float | None = None,
        scene: Any | None = None,
    ) -> Any:
        result = self.executor.execute(
            trajectory,
            scene=scene,
            expected_scene_version=int(expected_scene_version),
            expected_reset_generation=int(expected_reset_generation),
            validate_before_execution=True,
            wall_timeout_s=timeout_s,
            cancel_event=cancel.event,
            gripper_width_m=float(gripper_width_m),
        )
        return result

    def gripper_command(
        self,
        position_m: float,
        max_effort_n: float,
        *,
        cancel: CancelToken,
        timeout_s: float | None = None,
    ) -> GripperFeedback:
        started = time.monotonic()
        wall_timeout = max(3.0, float(timeout_s or 8.0))
        if cancel.is_cancelled:
            return GripperFeedback(
                accepted=False,
                status="cancelled",
                position_m=float(self.robot_snapshot().gripper_width_m),
                cancelled=True,
                error_string=f"cancelled before command: {cancel.reason}",
            )
        if not self._gripper_client.wait_for_server(timeout_sec=2.0):
            return GripperFeedback(
                accepted=False,
                status="unavailable",
                position_m=float(self.robot_snapshot().gripper_width_m),
                error_string="gripper action server unavailable",
            )
        goal = self._GripperCommand.Goal()
        goal.command.position = float(position_m)
        goal.command.max_effort = float(max_effort_n)
        send_future = self._gripper_client.send_goal_async(goal)
        deadline = started + wall_timeout
        while not send_future.done():
            if cancel.is_cancelled or time.monotonic() > deadline + 2.0:
                return GripperFeedback(
                    accepted=False,
                    status="cancelled" if cancel.is_cancelled else "timeout",
                    position_m=float(self.robot_snapshot().gripper_width_m),
                    cancelled=cancel.is_cancelled,
                    timed_out=not cancel.is_cancelled,
                    error_string="cancelled/timeout waiting for gripper goal acceptance",
                )
            time.sleep(0.005)
        handle = send_future.result()
        if handle is None or not handle.accepted:
            return GripperFeedback(
                accepted=False,
                status="rejected",
                position_m=float(self.robot_snapshot().gripper_width_m),
                error_string="gripper goal rejected",
            )
        result_future = handle.get_result_async()
        cancel_sent = False
        while not result_future.done():
            now = time.monotonic()
            if cancel.is_cancelled and not cancel_sent:
                cancel_sent = True
                try:
                    handle.cancel_goal_async()
                except Exception:  # noqa: BLE001
                    pass
            if now > deadline:
                try:
                    handle.cancel_goal_async()
                except Exception:  # noqa: BLE001
                    pass
                # Wait briefly for the action server to report cancellation.
                grace = time.monotonic() + 1.5
                while not result_future.done() and time.monotonic() < grace:
                    time.sleep(0.005)
                if not result_future.done():
                    return GripperFeedback(
                        accepted=True,
                        status="timeout",
                        position_m=float(self.robot_snapshot().gripper_width_m),
                        timed_out=True,
                        error_string="gripper command wall timeout",
                    )
                break
            time.sleep(0.005)
        wrapped = result_future.result()
        result = wrapped.result if hasattr(wrapped, "result") else wrapped
        status_code = int(getattr(wrapped, "status", 0))
        position = float(getattr(result, "position", float(self.robot_snapshot().gripper_width_m)))
        effort = float(getattr(result, "effort", 0.0))
        reached = bool(getattr(result, "reached_goal", False))
        stalled = bool(getattr(result, "stalled", False))
        safety = self.safety_state()
        if cancel.is_cancelled:
            status = "cancelled"
        elif safety.estop_engaged or safety.state == "ESTOP":
            status = "estop"
        elif status_code == 4 and reached:
            status = "reached"
        elif status_code == 4 and stalled:
            status = "stalled"
        elif status_code == 4:
            status = "completed_no_contact"
        elif status_code == 5:
            status = "cancelled"
        else:
            status = "aborted"
        return GripperFeedback(
            accepted=True,
            status=status,
            position_m=position,
            effort_n=effort,
            reached_goal=reached,
            stalled=stalled,
            contact_evidence=bool(stalled or effort > 0.05),
            error_string="" if status in ("reached", "stalled") else status,
            action_status=status_code,
            cancelled=status == "cancelled" and cancel.is_cancelled,
            timed_out=status == "timeout",
            estopped=status == "estop",
        )

    def sleep_sim(self, duration_s: float, *, cancel: CancelToken) -> bool:
        duration = max(0.0, float(duration_s))
        if duration <= 0.0:
            return True
        with self._lock:
            start_sim = self._clock_sim_s
            clock_wall = self._clock_wall_s
        # Wait briefly for a clock sample if none has arrived yet.
        wait_clock_until = time.monotonic() + 1.0
        while clock_wall is None and time.monotonic() < wait_clock_until:
            if cancel.is_cancelled:
                return False
            time.sleep(0.01)
            with self._lock:
                clock_wall = self._clock_wall_s
                start_sim = self._clock_sim_s
        if clock_wall is None:
            # No clock available: bounded wall sleep is only a fallback for
            # ROS-less test fixtures; live simulator always publishes /clock.
            deadline = time.monotonic() + min(duration, 5.0)
            while time.monotonic() < deadline:
                if cancel.is_cancelled:
                    return False
                time.sleep(0.01)
            return True
        target = start_sim + duration
        wall_deadline = time.monotonic() + max(3.0, duration * 3.0 + 3.0)
        while time.monotonic() < wall_deadline:
            if cancel.is_cancelled:
                return False
            with self._lock:
                now_sim = self._clock_sim_s
            if now_sim >= target - 1e-6:
                return True
            time.sleep(0.01)
        return False

    def close(self) -> None:
        self._monitor_stop.set()
        try:
            self._monitor_executor.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._monitor_thread.join(timeout=1.5)
        except Exception:  # noqa: BLE001
            pass
        try:
            self._monitor_node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.executor.close()
        except Exception:  # noqa: BLE001
            pass


class RosSceneAccess:
    """ROS scene service/action adapter for the manipulation scene session."""

    def __init__(
        self,
        node: Any,
        *,
        get_graph_service: str = "/scene/get_graph",
        update_action: str = "/scene/update",
    ) -> None:
        from rclpy.action import ActionClient
        from rclpy.callback_groups import ReentrantCallbackGroup

        from embodied_interfaces.action import UpdateScene
        from embodied_interfaces.srv import GetSceneGraph

        self.node = node
        self.group = ReentrantCallbackGroup()
        self.get_graph_client = node.create_client(
            GetSceneGraph, get_graph_service, callback_group=self.group
        )
        self.update_client = ActionClient(
            node, UpdateScene, update_action, callback_group=self.group
        )
        self._UpdateScene = UpdateScene
        self._latest_graph: Any | None = None

    def latest_graph(self) -> Any | None:
        return self._latest_graph

    def fetch_current_graph(self, *, timeout_s: float = 5.0) -> Any | None:
        from embodied_interfaces.srv import GetSceneGraph
        from embodied_scene.graph import SceneGraphModel

        if not self.get_graph_client.wait_for_service(timeout_sec=max(0.1, timeout_s)):
            return None
        request = GetSceneGraph.Request()
        request.request_id = f"skill-{uuid.uuid4().hex[:10]}"
        request.require_planning_usable = False
        future = self.get_graph_client.call_async(request)
        deadline = time.monotonic() + max(0.2, timeout_s)
        while not future.done():
            if time.monotonic() > deadline:
                return None
            time.sleep(0.005)
        try:
            response = future.result()
        except Exception:  # noqa: BLE001
            return None
        if not bool(response.available) or not str(response.graph_json):
            return None
        try:
            graph = SceneGraphModel.from_json(str(response.graph_json))
        except Exception:  # noqa: BLE001
            return None
        self._latest_graph = graph
        return graph

    def refresh(
        self,
        *,
        reason: str,
        mode: str | None = None,
        queries: Any = (),
        manipulation_hint_json: str = "",
        cancel: CancelToken | None = None,
        timeout_s: float | None = None,
    ) -> SceneRefreshOutcome:
        from embodied_scene.graph import SceneGraphModel

        timeout = max(0.5, float(timeout_s or 60.0))
        deadline = time.monotonic() + timeout
        if cancel is not None and cancel.is_cancelled:
            return SceneRefreshOutcome(
                success=False,
                failure_code="CANCELLED",
                message=f"scene refresh cancelled: {cancel.reason}",
                cancelled=True,
            )
        if not self.update_client.wait_for_server(timeout_sec=min(3.0, timeout)):
            return SceneRefreshOutcome(
                success=False,
                failure_code="SCENE_UPDATE_UNAVAILABLE",
                message="/scene/update action server unavailable",
            )
        goal = self._UpdateScene.Goal()
        goal.reason = str(reason)
        goal.force_refresh = True
        goal.mode = str(mode or "")
        goal.queries = [str(q) for q in (queries or [])]
        goal.manipulation_hint_json = str(manipulation_hint_json or "")
        send_future = self.update_client.send_goal_async(goal)
        while not send_future.done():
            if cancel is not None and cancel.is_cancelled:
                return SceneRefreshOutcome(
                    success=False,
                    failure_code="CANCELLED",
                    message=f"scene refresh cancelled before goal acceptance: {cancel.reason}",
                    cancelled=True,
                )
            if time.monotonic() > deadline:
                return SceneRefreshOutcome(
                    success=False,
                    failure_code="TIMEOUT",
                    message="timed out sending /scene/update goal",
                    timed_out=True,
                )
            time.sleep(0.01)
        handle = send_future.result()
        if handle is None or not handle.accepted:
            return SceneRefreshOutcome(
                success=False,
                failure_code="SCENE_UPDATE_REJECTED",
                message="/scene/update goal rejected",
            )
        result_future = handle.get_result_async()
        cancel_sent = False
        while not result_future.done():
            if cancel is not None and cancel.is_cancelled and not cancel_sent:
                cancel_sent = True
                try:
                    handle.cancel_goal_async()
                except Exception:  # noqa: BLE001
                    pass
            if time.monotonic() > deadline:
                try:
                    handle.cancel_goal_async()
                except Exception:  # noqa: BLE001
                    pass
                grace = time.monotonic() + 1.0
                while not result_future.done() and time.monotonic() < grace:
                    time.sleep(0.01)
                if not result_future.done():
                    return SceneRefreshOutcome(
                        success=False,
                        failure_code="TIMEOUT",
                        message=f"scene refresh timed out after {timeout:.1f} s",
                        timed_out=True,
                    )
                break
            time.sleep(0.01)
        wrapped = result_future.result()
        result = wrapped.result if hasattr(wrapped, "result") else wrapped
        metadata: dict[str, Any] = {}
        raw_metadata = str(getattr(result, "metadata_json", "") or "")
        if raw_metadata:
            try:
                parsed = json.loads(raw_metadata)
                if isinstance(parsed, dict):
                    metadata = parsed
            except json.JSONDecodeError:
                metadata = {}
        graph = None
        raw_graph = str(getattr(result, "graph_json", "") or "")
        if raw_graph:
            try:
                graph = SceneGraphModel.from_json(raw_graph)
            except Exception:  # noqa: BLE001
                graph = None
        if graph is not None:
            self._latest_graph = graph
        success = bool(getattr(result, "success", False))
        completion = str(getattr(result, "completion_status", "FAILED") or "FAILED")
        failure_code = str(getattr(result, "failure_code", "") or "")
        error_message = str(getattr(result, "error_message", "") or "")
        if cancel is not None and cancel.is_cancelled:
            return SceneRefreshOutcome(
                success=False,
                completion_status="CANCELLED",
                failure_code="CANCELLED",
                message=f"scene refresh cancelled: {cancel.reason}",
                graph=graph,
                metadata=metadata,
                cancelled=True,
            )
        return SceneRefreshOutcome(
            success=success and graph is not None,
            completion_status=completion,
            failure_code=failure_code,
            message=error_message
            or ("scene refresh succeeded" if success else "scene refresh failed"),
            graph=graph,
            metadata=metadata,
        )


class SkillServerNode:
    """ROS 2 node providing /skills/execute with one active skill at a time."""

    def __init__(self, parameter_overrides: dict[str, Any] | None = None) -> None:
        from rclpy.action import ActionServer
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.node import Node
        from rclpy.parameter import Parameter

        from embodied_interfaces.action import ExecuteSkill
        from embodied_interfaces.srv import GetSkillState

        overrides = [
            Parameter(str(name), value=value)
            for name, value in sorted((parameter_overrides or {}).items())
        ]
        self.node = Node("skill_server_node", parameter_overrides=overrides)
        self.node.declare_parameter("config_dir", "")
        self.node.declare_parameter("skills_config", "")
        self.node.declare_parameter("action_name", "")
        self.node.declare_parameter("state_service_name", "")
        self.node.declare_parameter("enable_trace", True)
        config_dir_raw = str(self.node.get_parameter("config_dir").value or "")
        self.config_dir = Path(config_dir_raw) if config_dir_raw else None
        skills_config_file = str(self.node.get_parameter("skills_config").value or "") or None
        self.config = load_skills_config(self.config_dir, config_file=skills_config_file)
        from embodied_scene.configuration import load_scene_config
        from embodied_sim.configuration import load_robot_config

        self.scene_config = load_scene_config(self.config_dir)
        self.robot_cfg = load_robot_config(self.config_dir)
        self.log = self.node.get_logger()
        self.group = ReentrantCallbackGroup()
        self.transport = RosSkillTransport(self.node, config_dir=self.config_dir)
        self.scene_access = RosSceneAccess(self.node)
        self.session = SkillSceneSession(self.config, self.scene_config)
        self.session.access = self.scene_access
        self.holding = HoldingStateManager(self.config)
        self.motion = LocalMotionBackend(
            config_dir=self.config_dir,
            robot_cfg=self.robot_cfg,
            scene_cfg=self.scene_config,
            skills_config=self.config,
            transport=self.transport,
        )
        self._skill_lock = threading.Lock()
        self._active_cancel: CancelToken | None = None
        self._active_skill_name = ""
        action_name = (
            str(self.node.get_parameter("action_name").value or "")
            or self.config.interface.action_name
        )
        self.action_name = action_name
        self._ExecuteSkill = ExecuteSkill
        self.action_server = ActionServer(
            self.node,
            ExecuteSkill,
            action_name,
            execute_callback=self._execute_skill,
            cancel_callback=self._cancel_callback,
            callback_group=self.group,
        )
        self.state_service_name = (
            str(self.node.get_parameter("state_service_name").value or "") or "/skills/get_state"
        )
        self._GetSkillState = GetSkillState
        self.state_service = self.node.create_service(
            GetSkillState,
            self.state_service_name,
            self._handle_get_state,
            callback_group=self.group,
        )
        self.log.info(
            f"skill_server_node ready: action={action_name} "
            f"state_service={self.state_service_name} "
            f"config_hash={self.config.config_hash[:12]} skills={', '.join(sorted(__import__('embodied_skills.registry', fromlist=['SKILLS']).SKILLS))}"
        )

    def _handle_get_state(self, request: Any, response: Any) -> Any:
        busy = self._skill_lock.locked()
        active = self._active_skill_name if busy else ""
        response.available = True
        response.holding_state_json = _json_dumps(self.holding.as_dict())
        response.scene_version = int(self.session.scene_version)
        response.reset_generation = int(self.session.reset_generation)
        response.busy = bool(busy)
        response.active_skill = str(active)
        response.message = (
            f"holding={self.holding.state.value} scene_version={self.session.scene_version} "
            f"reset_generation={self.session.reset_generation} active={active or 'none'}"
        )
        return response

    def _cancel_callback(self, _goal_handle: Any) -> Any:
        from rclpy.action import CancelResponse

        token = self._active_cancel
        if token is not None:
            token.cancel("ROS action cancellation requested")
        return CancelResponse.ACCEPT

    def _result_message(
        self,
        *,
        skill_name: str,
        outcome: OutcomeCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> Any:
        result = self._ExecuteSkill.Result()
        result.success = outcome is OutcomeCode.SUCCESS
        result.skill_name = str(skill_name)
        result.message = str(message)
        result.outcome = outcome.value
        result.details_json = _json_dumps(details or {})
        result.holding_state_json = _json_dumps(self.holding.as_dict())
        result.scene_version = int(self.session.scene_version)
        result.reset_generation = int(self.session.reset_generation)
        result.effects_json = json.dumps({"verified": [], "declared": []}, sort_keys=True)
        result.trace_id = ""
        result.trace_path = ""
        result.stage_timings_json = "{}"
        result.final_observation_id = str(self.session.observation_id)
        return result

    def _build_payload(
        self,
        skill_name: str,
        request: Any,
    ) -> tuple[dict[str, Any] | None, SkillGuards, str]:
        from .registry import SKILLS

        skill = SKILLS.get(skill_name)
        if skill is None:
            return None, SkillGuards(), f"unknown skill {skill_name!r}"
        fields = dict(skill.parameters_model.model_fields)
        raw = str(getattr(request, "parameters_json", "") or "").strip()
        if raw:
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                return None, SkillGuards(), f"invalid parameters_json: {exc}"
            if not isinstance(payload, dict):
                return None, SkillGuards(), "parameters_json must encode a JSON object"
        else:
            payload = {}
        payload = dict(payload)
        target_id = str(getattr(request, "target_object_id", "") or "").strip()
        reference_id = str(getattr(request, "reference_object_id", "") or "").strip()
        relation = str(getattr(request, "placement_relation", "") or "").strip()
        if target_id:
            if "target_object_id" in fields and not payload.get("target_object_id"):
                payload["target_object_id"] = target_id
            if "held_object_id" in fields and not payload.get("held_object_id"):
                payload["held_object_id"] = target_id
            if "object_id" in fields and not payload.get("object_id"):
                payload["object_id"] = target_id
        if reference_id:
            if "reference_object_id" in fields and not payload.get("reference_object_id"):
                payload["reference_object_id"] = reference_id
            if "support_object_id" in fields and not payload.get("support_object_id"):
                payload["support_object_id"] = reference_id
        if skill_name == "place" and "destination" not in payload:
            if reference_id and relation:
                if relation in ("left_of", "right_of", "in_front_of", "behind", "near"):
                    payload["destination"] = {
                        "kind": "relative_object",
                        "reference_object_id": reference_id,
                        "relation": relation,
                    }
                elif relation == "inside":
                    payload["destination"] = {
                        "kind": "container",
                        "container_object_id": reference_id,
                    }
                elif relation in ("on_top_of", "supported_by"):
                    payload["destination"] = {
                        "kind": "support_object",
                        "support_object_id": reference_id,
                    }
            elif bool(getattr(request, "use_target_pose", False)):
                pose_dict = _ros_pose_to_dict(request.target_pose)
                payload["destination"] = {
                    "kind": "table_pose",
                    "pose": {
                        **pose_dict,
                        "frame_id": str(payload.get("frame_id", "world") or "world"),
                    },
                }
        if skill_name == "reach" and "target_pose" not in payload:
            if bool(getattr(request, "use_target_pose", False)):
                pose_dict = _ros_pose_to_dict(request.target_pose)
                payload["target_pose"] = {
                    **pose_dict,
                    "frame_id": str(payload.get("frame_id", "world") or "world"),
                }
        candidate_index = int(getattr(request, "grasp_candidate_index", -1))
        if candidate_index >= 0 and "candidate_index" in fields:
            payload["candidate_index"] = candidate_index
        guards = SkillGuards(
            expected_scene_version=int(getattr(request, "expected_scene_version", 0) or 0),
            require_reset_generation=bool(getattr(request, "require_reset_generation", False)),
            expected_reset_generation=int(getattr(request, "expected_reset_generation", 0) or 0),
            grasp_candidate_index=candidate_index,
        )
        return payload, guards, ""

    def _ensure_scene_session(
        self,
        *,
        allow_refresh: bool,
        cancel: CancelToken,
        remaining_s: float,
    ) -> tuple[bool, OutcomeCode, str]:
        graph = None
        try:
            graph = self.scene_access.fetch_current_graph(timeout_s=min(5.0, max(0.5, remaining_s)))
        except Exception:  # noqa: BLE001
            graph = None
        if graph is not None:
            metadata = graph.metadata
            generation = int(metadata.reset_generation)
            if self.session.initialized and generation != int(self.session.reset_generation):
                self.holding.handle_reset_generation(generation)
            if (
                not self.session.initialized
                or generation != int(self.session.reset_generation)
                or (
                    int(metadata.scene_version) > int(self.session.scene_version)
                    and not self.holding.attachment_active
                )
            ):
                if generation != int(self.session.reset_generation) and self.session.initialized:
                    self.holding.handle_reset_generation(generation)
                ok, outcome, message = self.session.install_initial_graph(graph)
                self.holding.handle_reset_generation(int(self.session.reset_generation))
                if ok:
                    return True, OutcomeCode.SUCCESS, ""
                last_message = message
            else:
                if (
                    self.session.has_graph
                    and self.session.planning_usable
                    and self.session.freshness in self.config.scene.allowed_freshness
                ):
                    return True, OutcomeCode.SUCCESS, ""
                last_message = "existing scene session is stale or not planning usable"
        else:
            last_message = "no scene graph available from /scene/get_graph"
        if not allow_refresh:
            return False, OutcomeCode.SCENE_NOT_USABLE, last_message
        if remaining_s <= 1.0:
            return False, OutcomeCode.TIMEOUT, "no time remaining for initial scene refresh"
        refresh = self.session.refresh(
            reason="skill_initial_scene_refresh",
            mode="INVENTORY",
            cancel=cancel,
            timeout_s=min(
                float(self.config.timeouts.scene_refresh_timeout_s),
                max(1.0, remaining_s - 1.0),
            ),
            expected_manipulated_ids=[],
        )
        if not refresh.success:
            return False, refresh.outcome, refresh.message
        self.holding.handle_reset_generation(int(self.session.reset_generation))
        return True, OutcomeCode.SUCCESS, ""

    def _execute_skill(self, goal_handle: Any) -> Any:
        request = goal_handle.request
        skill_name = str(request.skill_name or "").strip().lower()
        from .registry import SKILLS

        skill = SKILLS.get(skill_name)
        if skill is None:
            result = self._result_message(
                skill_name=skill_name,
                outcome=OutcomeCode.UNKNOWN_SKILL,
                message=f"unknown or unsupported skill {request.skill_name!r}",
                details={"supported_skills": sorted(SKILLS)},
            )
            goal_handle.abort()
            return result
        if not self._skill_lock.acquire(blocking=False):
            result = self._result_message(
                skill_name=skill_name,
                outcome=OutcomeCode.BUSY,
                message=f"another skill is active ({self._active_skill_name}); concurrent requests are rejected",
            )
            goal_handle.abort()
            return result
        result = None
        token = CancelToken()
        try:
            self._active_cancel = token
            self._active_skill_name = skill_name
            payload, guards, parse_error = self._build_payload(skill_name, request)
            if payload is None or parse_error:
                result = self._result_message(
                    skill_name=skill_name,
                    outcome=OutcomeCode.INVALID_PARAMETERS,
                    message=parse_error or "invalid skill parameters",
                )
                goal_handle.abort()
                return result
            effective_timeout = float(request.timeout_s)
            if effective_timeout <= 0.0:
                effective_timeout = float(self.config.interface.default_timeout_s)
            effective_timeout = min(
                effective_timeout, float(self.config.timeouts.max_skill_timeout_s)
            )
            overall_deadline = time.monotonic() + effective_timeout
            if goal_handle.is_cancel_requested:
                token.cancel("cancellation requested before execution")
            ok_scene, scene_outcome, scene_message = self._ensure_scene_session(
                allow_refresh=bool(request.allow_scene_refresh),
                cancel=token,
                remaining_s=max(0.0, overall_deadline - time.monotonic()),
            )
            if not ok_scene:
                result = self._result_message(
                    skill_name=skill_name,
                    outcome=scene_outcome,
                    message=scene_message,
                    details={"stage": "initial_scene_validation"},
                )
                if token.is_cancelled or goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                else:
                    goal_handle.abort()
                return result
            if goal_handle.is_cancel_requested and not token.is_cancelled:
                token.cancel("ROS action cancellation requested")
            if token.is_cancelled:
                result = self._result_message(
                    skill_name=skill_name,
                    outcome=OutcomeCode.CANCELLED,
                    message=f"cancelled: {token.reason}",
                    details={"stage": "initial_scene_validation"},
                )
                goal_handle.canceled()
                return result
            enable_trace = bool(self.node.get_parameter("enable_trace").value)
            trace = SkillTraceWriter(
                self.config,
                metadata={
                    "skill": skill_name,
                    "target_object_id": str(request.target_object_id or ""),
                    "expected_scene_version": int(request.expected_scene_version or 0),
                    "timeout_s": float(effective_timeout),
                    "trace_enabled": enable_trace,
                },
            )
            if not enable_trace:
                # Keep trace objects valid for result serialization while
                # honoring the explicit runtime override.
                trace.enabled = False
                try:
                    if trace._handle is not None:
                        trace._handle.close()
                except Exception:  # noqa: BLE001
                    pass
                trace._handle = None
            feedback_queue: queue.Queue[dict[str, Any]] = queue.Queue()

            def emit_feedback(feedback: dict[str, Any]) -> None:
                feedback_queue.put(feedback)

            context = __import__("embodied_skills.context", fromlist=["SkillContext"]).SkillContext(
                config=self.config,
                scene=self.session,
                motion=self.motion,
                transport=self.transport,
                kinematics=self.motion.kinematics,
                robot_cfg=self.robot_cfg,
                holding=self.holding,
                trace=trace,
                progress_callback=emit_feedback,
            )
            holder: dict[str, Any] = {}

            def worker() -> None:
                try:
                    holder["result"] = skill.run(
                        payload,
                        context,
                        guards=guards,
                        cancel=token,
                        timeout_s=effective_timeout,
                    )
                except Exception as exc:  # noqa: BLE001
                    holder["error"] = f"{type(exc).__name__}: {exc}"

            thread = threading.Thread(target=worker, name=f"skill_{skill_name}", daemon=True)
            thread.start()
            while thread.is_alive():
                if goal_handle.is_cancel_requested and not token.is_cancelled:
                    token.cancel("ROS action cancellation requested")
                if time.monotonic() > overall_deadline + 5.0 and not token.is_cancelled:
                    token.cancel("outer action timeout safety bound reached")
                try:
                    while True:
                        feedback = feedback_queue.get_nowait()
                        message = self._ExecuteSkill.Feedback()
                        message.phase = str(feedback.get("phase", ""))
                        message.progress = float(feedback.get("progress", 0.0))
                        message.target_object_id = str(feedback.get("target_object_id", ""))
                        message.status = str(feedback.get("status", "RUNNING"))
                        message.failure_information = str(feedback.get("failure_information", ""))
                        goal_handle.publish_feedback(message)
                except queue.Empty:
                    pass
                time.sleep(0.01)
            thread.join(timeout=1.0)
            # Drain any final feedback.
            try:
                while True:
                    feedback = feedback_queue.get_nowait()
                    message = self._ExecuteSkill.Feedback()
                    message.phase = str(feedback.get("phase", ""))
                    message.progress = float(feedback.get("progress", 0.0))
                    message.target_object_id = str(feedback.get("target_object_id", ""))
                    message.status = str(feedback.get("status", "RUNNING"))
                    message.failure_information = str(feedback.get("failure_information", ""))
                    goal_handle.publish_feedback(message)
            except queue.Empty:
                pass
            if "result" in holder and isinstance(holder["result"], SkillResultModel):
                skill_result: SkillResultModel = holder["result"]
            else:
                skill_result = SkillResultModel(
                    skill_name=skill_name,
                    outcome=OutcomeCode.EXECUTION_FAILED,
                    success=False,
                    message=f"skill execution failed: {holder.get('error', 'no result')}",
                    holding_state=self.holding.as_dict(),
                    scene_version=self.session.scene_version,
                    reset_generation=self.session.reset_generation,
                    trace_id=trace.trace_id,
                    trace_path=trace.path_string,
                )
            result = self._ExecuteSkill.Result()
            result.success = bool(
                skill_result.success and skill_result.outcome is OutcomeCode.SUCCESS
            )
            result.skill_name = skill_name
            result.message = skill_result.message
            result.outcome = skill_result.outcome.value
            result.details_json = _json_dumps(skill_result.details)
            result.holding_state_json = _json_dumps(skill_result.holding_state)
            result.scene_version = int(skill_result.scene_version)
            result.reset_generation = int(skill_result.reset_generation)
            result.effects_json = _json_dumps(skill_result.effects)
            result.trace_id = skill_result.trace_id
            result.trace_path = skill_result.trace_path
            result.stage_timings_json = _json_dumps(skill_result.stage_timings_s)
            result.final_observation_id = skill_result.final_observation_id
            if skill_result.outcome is OutcomeCode.CANCELLED and goal_handle.is_cancel_requested:
                goal_handle.canceled()
            elif result.success:
                goal_handle.succeed()
            else:
                goal_handle.abort()
            return result
        finally:
            self._active_cancel = None
            self._active_skill_name = ""
            try:
                self._skill_lock.release()
            except RuntimeError:
                pass

    def shutdown(self) -> None:
        try:
            self.transport.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.action_server.destroy()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.destroy_service(self.state_service)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass


def main(args: list[str] | None = None) -> None:
    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    stop_event = threading.Event()

    def _request_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    rclpy.init(args=args)
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    server: SkillServerNode | None = None
    executor: MultiThreadedExecutor | None = None
    try:
        server = SkillServerNode()
        executor = MultiThreadedExecutor(num_threads=8)
        executor.add_node(server.node)

        def _spin() -> None:
            try:
                executor.spin()
            except Exception:  # noqa: BLE001
                pass

        spin_thread = threading.Thread(target=_spin, name="skill_server_spin", daemon=True)
        spin_thread.start()
        while rclpy.ok() and not stop_event.wait(0.05):
            pass
        try:
            executor.shutdown(timeout_sec=2.0)
        except Exception:  # noqa: BLE001
            pass
        spin_thread.join(timeout=2.0)
    except KeyboardInterrupt:
        pass
    finally:
        # Launch may deliver SIGINT both to the process group and by
        # forwarding from the parent; ignore duplicate SIGINT during cleanup.
        try:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except Exception:  # noqa: BLE001
            pass
        if executor is not None:
            try:
                executor.shutdown(timeout_sec=2.0)
            except Exception:  # noqa: BLE001
                pass
        if server is not None:
            try:
                server.shutdown()
            except Exception:  # noqa: BLE001
                pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
