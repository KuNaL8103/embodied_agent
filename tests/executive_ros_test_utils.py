"""Mock ROS 2 harness launching the executive_node subprocess for integration tests."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

os.environ.setdefault("ROS_DOMAIN_ID", "76")

import rclpy  # noqa: E402
from rclpy.action import ActionClient, ActionServer, CancelResponse  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import (  # noqa: E402
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from planning_test_utils import make_container, make_graph, make_node, rel  # noqa: E402

INSTRUCTION = "Pick up the red cube and place it inside the blue container."
HOLDING_VERIFIED = {
    "state": "VERIFIED_HELD",
    "object_id": "r1",
    "attachment_active": True,
    "visual_confirmation": True,
    "proprioceptive_confirmation": True,
    "verification_mode": "visual_and_proprioceptive",
}
HOLDING_EMPTY = {"state": "EMPTY", "object_id": "", "attachment_active": False}


def make_scene_graph(
    *,
    version: int = 1,
    generation: int = 0,
    r1_position: tuple[float, float, float] = (0.35, -0.10, 0.28),
    relations: list[Any] | None = None,
    observation_id: str | None = None,
    freshness: str = "CURRENT",
    planning_usable: bool = True,
) -> Any:
    graph = make_graph(
        [
            make_container("c1", color="blue", position=(0.55, 0.30, 0.30)),
            make_node(
                "r1",
                label="cube",
                color="red",
                position=r1_position,
                size=(0.04, 0.04, 0.04),
            ),
        ],
        relations=list(relations or []),
        version=version,
        generation=generation,
        freshness=freshness,
        planning_usable=planning_usable,
        source_mode="live_ros",
    )
    graph.metadata.observation_id = observation_id or f"obs-v{version}-g{generation}"
    graph.metadata.observation_timestamp_s = float(version)
    graph.metadata.completion_timestamp_s = float(version)
    for node in graph.objects:
        node.source_observation_id = graph.metadata.observation_id
        node.timestamp_s = float(version)
        node.last_seen_timestamp_s = float(version)
        node.highest_measurement_timestamp_s = float(version)
    return graph


def plan_public(*, version: int = 1, generation: int = 0) -> dict[str, Any]:
    return {
        "status": "PLAN",
        "objective": "Place the red cube inside the blue container.",
        "ambiguities": [],
        "steps": [
            {"skill": "pick", "parameters": {"target_object_id": "r1"}},
            {
                "skill": "place",
                "parameters": {"destination": {"kind": "container", "container_object_id": "c1"}},
            },
        ],
        "goal_predicates": [
            {
                "predicate": "inside",
                "subject_ids": ["r1"],
                "object_id": "c1",
                "relation": None,
                "order": None,
                "arrangement": None,
            }
        ],
        "constraints": [{"kind": "place_in_container", "object_ids": ["r1"], "object_id": "c1"}],
        "reasons": ["pick the red cube then place it inside the blue container"],
        "perception_queries": [],
        "scene_version": version,
        "reset_generation": generation,
    }


def extract_payload(*, queries: list[str] | None = None, requires: bool = False) -> dict[str, Any]:
    return {
        "status": "EXTRACTED",
        "intent_family": "pick_place_container",
        "requires_perception": requires,
        "resolution_status": "PLAN",
        "references": [],
        "resolved_references": [],
        "perception_queries": list(queries or []),
        "constraints": [],
        "reasons": ["extracted"],
    }


class ExecutiveRosHarness:
    _counter = 0

    def __init__(
        self,
        *,
        graph: Any | None = None,
        trace_enabled: bool = False,
        node_parameters: dict[str, Any] | None = None,
    ) -> None:
        ExecutiveRosHarness._counter += 1
        self.suffix = f"{os.getpid()}_{ExecutiveRosHarness._counter}_{uuid.uuid4().hex[:4]}"
        self.action_name = f"/exec_test_{self.suffix}/execute_instruction"
        self.planner_action = f"/exec_test_{self.suffix}/planner/plan_task"
        self.scene_update_action = f"/exec_test_{self.suffix}/scene/update"
        self.scene_graph_topic = f"/exec_test_{self.suffix}/scene/graph"
        self.get_graph_service_name = f"/exec_test_{self.suffix}/scene/get_graph"
        self.skill_action = f"/exec_test_{self.suffix}/skills/execute"
        self.skill_state_service = f"/exec_test_{self.suffix}/skills/get_state"
        self.safety_topic = f"/exec_test_{self.suffix}/safety/status"
        self.monitor_topic = f"/exec_test_{self.suffix}/safety/monitor_status"
        self.diagnostics_topic = f"/exec_test_{self.suffix}/diagnostics"
        self.status_topic = f"/exec_test_{self.suffix}/executive/status"
        self.snapshot_service = f"/exec_test_{self.suffix}/bt/snapshot"
        self.trace_enabled = bool(trace_enabled)
        self.initialized_rclpy = False
        self._lock = threading.RLock()
        self.latest_graph = graph if graph is not None else make_scene_graph()
        self.holding_state = json.loads(json.dumps(HOLDING_EMPTY))
        self.reset_generation = int(self.latest_graph.metadata.reset_generation)
        self.sim_time_s = 0.0
        self.safety_state = "NOMINAL"
        self.safety_estop = False
        self.monitor_state = "NOMINAL"
        self.safety_faults: list[str] = []
        self.planner_queue: list[Any] = []
        self.extract_queue: list[Any] = []
        self.repair_queue: list[Any] = []
        self.scene_update_queue: list[Any] = []
        self.skill_queue: list[Any] = []
        self.planner_requests: list[Any] = []
        self.scene_update_requests: list[Any] = []
        self.skill_requests: list[Any] = []
        self.feedback: list[Any] = []
        self.status_messages: list[Any] = []
        self._process: subprocess.Popen[str] | None = None
        self._log_handle: Any = None
        log_dir = ROOT / "artifacts/executive/ros_tests"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"executive_node_{self.suffix}.log"
        self._executor_thread: threading.Thread | None = None
        self.node_parameters = dict(node_parameters or {})

    # ------------------------------------------------------------- lifecycle
    def start(self, timeout_s: float = 40.0) -> None:
        if not rclpy.ok():
            rclpy.init()
            self.initialized_rclpy = True
        from embodied_interfaces.action import (
            ExecuteInstruction,
            ExecuteSkill,
            PlanTask,
            UpdateScene,
        )
        from embodied_interfaces.msg import SafetyStatus, SceneGraph, TaskStatus
        from embodied_interfaces.srv import (
            GetBehaviorTreeSnapshot,
            GetSceneGraph,
            GetSkillState,
        )

        self._ExecuteInstruction = ExecuteInstruction
        self._ExecuteSkill = ExecuteSkill
        self._PlanTask = PlanTask
        self._UpdateScene = UpdateScene
        self._GetBehaviorTreeSnapshot = GetBehaviorTreeSnapshot
        self._GetSceneGraph = GetSceneGraph
        self._GetSkillState = GetSkillState
        self._SceneGraph = SceneGraph
        self._SafetyStatus = SafetyStatus
        self._TaskStatus = TaskStatus
        self.node = Node(f"executive_test_harness_{self.suffix}")
        self.group = ReentrantCallbackGroup()
        self.exec_client = ActionClient(
            self.node, ExecuteInstruction, self.action_name, callback_group=self.group
        )
        self.snapshot_client = self.node.create_client(
            GetBehaviorTreeSnapshot, self.snapshot_service, callback_group=self.group
        )
        self.node.create_subscription(
            TaskStatus,
            self.status_topic,
            self._on_status,
            QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE),
            callback_group=self.group,
        )
        # Mock servers.
        self.planner_server = ActionServer(
            self.node,
            PlanTask,
            self.planner_action,
            execute_callback=self._execute_plan_task,
            cancel_callback=self._cancel_callback,
            callback_group=self.group,
        )
        self.scene_server = ActionServer(
            self.node,
            UpdateScene,
            self.scene_update_action,
            execute_callback=self._execute_update_scene,
            cancel_callback=self._cancel_callback,
            callback_group=self.group,
        )
        self.skill_server = ActionServer(
            self.node,
            ExecuteSkill,
            self.skill_action,
            execute_callback=self._execute_skill,
            cancel_callback=self._cancel_callback,
            callback_group=self.group,
        )
        self.get_graph_srv = self.node.create_service(
            GetSceneGraph,
            self.get_graph_service_name,
            self._handle_get_graph,
            callback_group=self.group,
        )
        self.skill_state_srv = self.node.create_service(
            GetSkillState,
            self.skill_state_service,
            self._handle_skill_state,
            callback_group=self.group,
        )
        qos_latched = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        graph_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.scene_graph_pub = self.node.create_publisher(
            SceneGraph, self.scene_graph_topic, graph_qos
        )
        self.safety_pub = self.node.create_publisher(SafetyStatus, self.safety_topic, qos_latched)
        self.monitor_pub = self.node.create_publisher(SafetyStatus, self.monitor_topic, qos_latched)
        from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue

        self.diagnostics_pub = self.node.create_publisher(
            DiagnosticArray,
            self.diagnostics_topic,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
        )
        self._diagnostic_classes = (DiagnosticArray, DiagnosticStatus, KeyValue)
        self._state_timer = self.node.create_timer(
            0.03, self._publish_state, callback_group=self.group
        )
        self.executor = MultiThreadedExecutor(num_threads=8)
        self.executor.add_node(self.node)
        self._spin_stop = threading.Event()
        self._executor_thread = threading.Thread(
            target=self._spin_loop, name=f"exec_harness_spin_{self.suffix}", daemon=True
        )
        self._executor_thread.start()
        # Launch executive_node subprocess.
        parameters = {
            "config_dir": str(ROOT / "config"),
            "action_name": self.action_name,
            "status_topic": self.status_topic,
            "bt_snapshot_service": self.snapshot_service,
            "task_planner_action": self.planner_action,
            "scene_update_action": self.scene_update_action,
            "scene_graph_topic": self.scene_graph_topic,
            "scene_get_graph_service": self.get_graph_service_name,
            "skill_action": self.skill_action,
            "skill_state_service": self.skill_state_service,
            "safety_status_topic": self.safety_topic,
            "safety_monitor_status_topic": self.monitor_topic,
            "diagnostics_topic": self.diagnostics_topic,
            "tick_period_s": 0.005,
            "status_publish_period_s": 0.05,
            "trace_enabled": self.trace_enabled,
        }
        parameters.update(self.node_parameters)
        args = " ".join(
            f"-p {key}:={json.dumps(value) if isinstance(value, str) else value}"
            for key, value in parameters.items()
        )
        command = (
            "source scripts/env.sh && exec ros2 run embodied_executive executive_node "
            f"--ros-args {args}"
        )
        self._log_handle = self.log_path.open("w", encoding="utf-8")
        self._process = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(ROOT),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self.wait_until(
            lambda: self.exec_client.server_is_ready() and self.snapshot_client.service_is_ready(),
            timeout_s,
            "executive action/service ready",
        )
        self.wait_until(
            lambda: (
                self.node.count_publishers(self.safety_topic) >= 1
                and self.node.count_publishers(self.diagnostics_topic) >= 1
            ),
            timeout_s,
            "safety state publishers",
        )
        time.sleep(0.15)

    def _spin_loop(self) -> None:
        while not self._spin_stop.is_set():
            try:
                self.executor.spin_once(timeout_sec=0.01)
            except Exception:  # noqa: BLE001
                if self._spin_stop.is_set():
                    break
                time.sleep(0.005)

    def _on_status(self, message: Any) -> None:
        with self._lock:
            self.status_messages.append(message)

    def _publish_state(self) -> None:
        try:
            safety = self._SafetyStatus()
            safety.stamp = self.node.get_clock().now().to_msg()
            safety.state = str(self.safety_state)
            safety.estop_engaged = bool(self.safety_estop or self.safety_state == "ESTOP")
            safety.active_faults = list(self.safety_faults)
            safety.message = "mock safety state"
            self.safety_pub.publish(safety)
            monitor = self._SafetyStatus()
            monitor.stamp = safety.stamp
            monitor.state = str(self.monitor_state)
            monitor.estop_engaged = bool(self.monitor_state == "ESTOP")
            monitor.active_faults = []
            monitor.message = "mock independent monitor"
            self.monitor_pub.publish(monitor)
            DiagnosticArray, DiagnosticStatus, KeyValue = self._diagnostic_classes
            array = DiagnosticArray()
            array.header.stamp = safety.stamp
            status = DiagnosticStatus()
            status.name = "simulation"
            status.message = "mock simulation"
            values = {
                "sim_time_s": str(self.sim_time_s),
                "reset_generation": str(self.reset_generation),
            }
            status.values = [KeyValue(key=k, value=v) for k, v in values.items()]
            array.status = [status]
            self.diagnostics_pub.publish(array)
        except Exception:  # noqa: BLE001
            pass

    def _publish_graph(self, graph: Any) -> None:
        try:
            from embodied_scene.ros_conversions import scene_graph_to_ros_message

            message = scene_graph_to_ros_message(graph)
            self.scene_graph_pub.publish(message)
        except Exception:  # noqa: BLE001
            pass

    def _cancel_callback(self, _goal_handle: Any) -> Any:
        return CancelResponse.ACCEPT

    # ---------------------------------------------------------- mock services
    def _handle_get_graph(self, request: Any, response: Any) -> Any:
        with self._lock:
            graph = self.latest_graph
        response.available = True
        response.graph_json = graph.canonical_json(compact=True)
        response.graph = __import__(
            "embodied_scene.ros_conversions", fromlist=["scene_graph_to_ros_message"]
        ).scene_graph_to_ros_message(graph)
        response.planning_usable = bool(graph.metadata.planning_usable)
        response.freshness_state = str(graph.metadata.scene_freshness)
        response.scene_version = int(graph.metadata.scene_version)
        response.reset_generation = int(graph.metadata.reset_generation)
        response.message = f"mock graph {graph.scene_id} v{graph.metadata.scene_version}"
        return response

    def _handle_skill_state(self, request: Any, response: Any) -> Any:
        with self._lock:
            graph = self.latest_graph
            holding = json.loads(json.dumps(self.holding_state))
            scene_version = int(graph.metadata.scene_version)
            reset_generation = int(graph.metadata.reset_generation)
        response.available = True
        response.holding_state_json = json.dumps(holding, sort_keys=True)
        response.scene_version = scene_version
        response.reset_generation = reset_generation
        response.busy = False
        response.active_skill = ""
        response.message = "mock skill state"
        return response

    def _result_from_plan_handler(self, request: Any) -> Any:
        result = self._PlanTask.Result()
        mode = str(request.mode or "PLAN").upper()
        item = None
        with self._lock:
            if mode == "EXTRACT_QUERIES":
                queue = self.extract_queue
            elif mode == "REPAIR":
                queue = self.repair_queue
            else:
                queue = self.planner_queue
            if queue:
                item = queue.pop(0)
        if callable(item):
            item = item(request)
        if item is None:
            if mode == "EXTRACT_QUERIES":
                payload = extract_payload()
                result.success = True
                result.mode = "EXTRACT_QUERIES"
                result.outcome = "EXTRACTED"
                result.result_json = json.dumps(
                    {**payload, "generation": {"llm_called": True, "repair_count": 0}}
                )
                result.queries_json = "[]"
                result.clarification_json = "{}"
                result.validation_report_json = json.dumps({"valid": True})
                result.error_code = ""
                result.error_message = ""
                result.repair_count = 0
                result.model_id = "fake-extract-model@digest"
                result.timing_json = json.dumps({"node_wall_s": 0.001})
                result.trace_id = f"plan-fake-{uuid.uuid4().hex[:6]}"
                result.request_id = str(request.request_id)
                return result
            try:
                graph = json.loads(str(request.scene_graph_json))
                version = int(graph.get("metadata", {}).get("scene_version", 1))
                generation = int(graph.get("metadata", {}).get("reset_generation", 0))
            except Exception:  # noqa: BLE001
                version, generation = 1, 0
            public = plan_public(version=version, generation=generation)
            result.success = True
            result.mode = mode
            result.outcome = "PLAN"
            result.plan_json = json.dumps(public, sort_keys=True)
            payload = {
                "status": "PLAN",
                **public,
                "generation": {"llm_called": True, "repair_count": 0},
            }
            result.result_json = json.dumps(payload, sort_keys=True)
            result.queries_json = "[]"
            result.clarification_json = "{}"
            result.validation_report_json = json.dumps({"valid": True})
            result.error_code = ""
            result.error_message = ""
            result.repair_count = 0
            result.model_id = "fake-model@digest"
            result.timing_json = json.dumps({"node_wall_s": 0.001, "repair_latency_s": 0.0})
            result.trace_id = f"plan-fake-{uuid.uuid4().hex[:6]}"
            result.request_id = str(request.request_id)
            return result
        # Dict/simple result description.
        if isinstance(item, dict):
            return self._plan_result_from_dict(item, request)
        return item

    def _plan_result_from_dict(self, item: dict[str, Any], request: Any) -> Any:
        result = self._PlanTask.Result()
        mode = str(request.mode or "PLAN")
        result.mode = mode
        result.request_id = str(request.request_id)
        result.trace_id = str(item.get("trace_id", "plan-fake"))
        result.success = bool(item.get("success", True))
        result.outcome = str(item.get("outcome", "PLAN"))
        result.error_code = str(item.get("error_code", ""))
        result.error_message = str(item.get("error_message", ""))
        result.repair_count = int(item.get("repair_count", 0))
        result.model_id = str(item.get("model_id", "fake-model@digest"))
        result.result_json = json.dumps(item.get("result_payload", {}))
        result.plan_json = (
            json.dumps(item["plan_public"]) if item.get("plan_public") is not None else ""
        )
        result.queries_json = json.dumps(list(item.get("queries", [])))
        result.clarification_json = json.dumps(item.get("clarification", {}))
        result.validation_report_json = json.dumps(item.get("validation_report", {"valid": True}))
        result.timing_json = json.dumps(item.get("timing", {"node_wall_s": 0.001}))
        return result

    def _execute_plan_task(self, goal_handle: Any) -> Any:
        request = goal_handle.request
        with self._lock:
            self.planner_requests.append(
                {
                    "mode": str(request.mode),
                    "instruction": str(request.instruction),
                    "scene_graph_json": str(request.scene_graph_json),
                    "holding_state_json": str(request.holding_state_json),
                    "previous_plan_json": str(request.previous_plan_json),
                    "failure_context": str(request.failure_context),
                    "expected_scene_version": int(request.expected_scene_version),
                    "expected_reset_generation": int(request.expected_reset_generation),
                    "require_reset_generation": bool(request.require_reset_generation),
                    "allow_clarification": bool(request.allow_clarification_request),
                }
            )
        result = self._result_from_plan_handler(request)
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
        elif result.success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result

    def _execute_update_scene(self, goal_handle: Any) -> Any:
        request = goal_handle.request
        with self._lock:
            self.scene_update_requests.append(
                {
                    "reason": str(request.reason),
                    "mode": str(request.mode),
                    "queries": [str(v) for v in request.queries],
                    "force_refresh": bool(request.force_refresh),
                    "manipulation_hint_json": str(request.manipulation_hint_json),
                }
            )
            item = self.scene_update_queue.pop(0) if self.scene_update_queue else None
        if callable(item):
            item = item(request, goal_handle)
        if item is not None and not isinstance(item, dict) and not hasattr(item, "success"):
            # SceneGraphModel provided directly.
            with self._lock:
                self.latest_graph = item
                graph = item
            self._publish_graph(graph)
            item = {"success": True}
        result = self._UpdateScene.Result()
        if isinstance(item, dict):
            if item.get("block_until_cancel"):
                deadline = time.monotonic() + float(item.get("max_wait_s", 15.0))
                while time.monotonic() < deadline and not goal_handle.is_cancel_requested:
                    time.sleep(0.01)
                if goal_handle.is_cancel_requested:
                    result.success = False
                    result.completion_status = "CANCELLED"
                    result.failure_code = "CANCELLED"
                    result.error_message = "cancelled"
                    goal_handle.canceled()
                    return result
            if "delay_s" in item:
                deadline = time.monotonic() + float(item["delay_s"])
                while time.monotonic() < deadline and not goal_handle.is_cancel_requested:
                    time.sleep(0.01)
                if goal_handle.is_cancel_requested:
                    result.success = False
                    result.completion_status = "CANCELLED"
                    result.failure_code = "CANCELLED"
                    result.error_message = "cancelled"
                    goal_handle.canceled()
                    return result
            graph = item.get("graph")
            if graph is not None:
                with self._lock:
                    self.latest_graph = graph
                self._publish_graph(graph)
            else:
                with self._lock:
                    graph = self.latest_graph
            success = bool(item.get("success", True))
            result.success = success
            result.completion_status = str(
                item.get("completion_status", "SUCCESS" if success else "FAILED")
            )
            result.failure_code = str(item.get("failure_code", ""))
            result.error_message = str(item.get("error_message", ""))
            result.graph_json = graph.canonical_json(compact=True)
            result.graph = __import__(
                "embodied_scene.ros_conversions", fromlist=["scene_graph_to_ros_message"]
            ).scene_graph_to_ros_message(graph)
            result.metadata_json = json.dumps(item.get("metadata", {}))
        else:
            with self._lock:
                graph = self.latest_graph
            result.success = True
            result.completion_status = "SUCCESS"
            result.failure_code = ""
            result.error_message = ""
            result.graph_json = graph.canonical_json(compact=True)
            result.graph = __import__(
                "embodied_scene.ros_conversions", fromlist=["scene_graph_to_ros_message"]
            ).scene_graph_to_ros_message(graph)
            result.metadata_json = "{}"
            self._publish_graph(graph)
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
        elif result.success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result

    def _skill_result_from_spec(self, request: Any, item: Any) -> Any:
        if isinstance(item, dict):
            outcome_name = str(item.get("outcome", "SUCCESS"))
            success = bool(item.get("success", outcome_name == "SUCCESS"))
            message = str(item.get("message", outcome_name.lower()))
            details = dict(item.get("details", {}))
            holding = dict(item.get("holding_state", self.holding_state))
            scene_version = int(item.get("scene_version", self.latest_graph.metadata.scene_version))
            reset_generation = int(
                item.get("reset_generation", self.latest_graph.metadata.reset_generation)
            )
            action_id = str(item.get("action_id", uuid.uuid4().hex))
        else:
            raise TypeError(f"unsupported mock skill result {item!r}")
        with self._lock:
            self.holding_state = json.loads(json.dumps(holding))
        result = self._ExecuteSkill.Result()
        result.success = bool(success)
        result.skill_name = str(request.skill_name)
        result.message = message
        result.outcome = outcome_name
        result.details_json = json.dumps(details, sort_keys=True)
        result.holding_state_json = json.dumps(holding, sort_keys=True)
        result.scene_version = scene_version
        result.reset_generation = reset_generation
        result.effects_json = json.dumps({"verified": [], "declared": []})
        result.trace_id = f"skill-fake-{uuid.uuid4().hex[:6]}"
        result.trace_path = ""
        result.stage_timings_json = "{}"
        result.final_observation_id = (
            str(item.get("final_observation_id", "")) if isinstance(item, dict) else ""
        )
        _ = action_id
        return result

    def _default_skill_result(self, request: Any) -> Any:
        skill = str(request.skill_name)
        with self._lock:
            graph = self.latest_graph
            holding = dict(self.holding_state)
        if skill == "pick":
            new_version = int(graph.metadata.scene_version) + 1
            new_graph = make_scene_graph(
                version=new_version,
                generation=int(graph.metadata.reset_generation),
                r1_position=(0.35, -0.10, 0.42),
            )
            with self._lock:
                self.latest_graph = new_graph
                self.holding_state = json.loads(json.dumps(HOLDING_VERIFIED))
            self._publish_graph(new_graph)
            return {
                "success": True,
                "outcome": "SUCCESS",
                "message": "pick verified",
                "details": {
                    "selected_candidate_index": 0,
                    "selected_candidate_id": "cand-0",
                    "verification_mode": "visual_and_proprioceptive",
                    "visual_confirmation": True,
                    "proprioceptive_confirmation": True,
                },
                "holding_state": HOLDING_VERIFIED,
                "scene_version": new_version,
                "reset_generation": int(new_graph.metadata.reset_generation),
                "final_observation_id": str(new_graph.metadata.observation_id),
            }
        if skill == "place":
            new_version = int(graph.metadata.scene_version) + 1
            new_graph = make_scene_graph(
                version=new_version,
                generation=int(graph.metadata.reset_generation),
                r1_position=(0.55, 0.30, 0.30),
                relations=[rel("r1", "inside", "c1")],
            )
            release = {
                "state": "RELEASED",
                "object_id": "r1",
                "attachment_active": False,
                "visual_confirmation": True,
                "proprioceptive_confirmation": True,
            }
            with self._lock:
                self.latest_graph = new_graph
                self.holding_state = json.loads(json.dumps(release))
            self._publish_graph(new_graph)
            return {
                "success": True,
                "outcome": "SUCCESS",
                "message": "placement verified",
                "details": {"verification": {"container_verified": True}},
                "holding_state": release,
                "scene_version": new_version,
                "reset_generation": int(new_graph.metadata.reset_generation),
                "final_observation_id": str(new_graph.metadata.observation_id),
            }
        if skill == "retreat":
            return {
                "success": True,
                "outcome": "SUCCESS",
                "message": "retreat completed",
                "holding_state": holding,
                "scene_version": int(graph.metadata.scene_version),
                "reset_generation": int(graph.metadata.reset_generation),
            }
        return {
            "success": True,
            "outcome": "SUCCESS",
            "message": f"{skill} completed",
            "holding_state": holding,
            "scene_version": int(graph.metadata.scene_version),
            "reset_generation": int(graph.metadata.reset_generation),
        }

    def _execute_skill(self, goal_handle: Any) -> Any:
        request = goal_handle.request
        with self._lock:
            self.skill_requests.append(
                {
                    "skill_name": str(request.skill_name),
                    "target_object_id": str(request.target_object_id),
                    "reference_object_id": str(request.reference_object_id),
                    "placement_relation": str(request.placement_relation),
                    "parameters_json": str(request.parameters_json),
                    "expected_scene_version": int(request.expected_scene_version),
                    "expected_reset_generation": int(request.expected_reset_generation),
                    "require_reset_generation": bool(request.require_reset_generation),
                    "timeout_s": float(request.timeout_s),
                    "grasp_candidate_index": int(request.grasp_candidate_index),
                    "allow_scene_refresh": bool(request.allow_scene_refresh),
                }
            )
            item = self.skill_queue.pop(0) if self.skill_queue else None
        if callable(item):
            item = item(request, goal_handle)
        if item is not None and hasattr(item, "success") and hasattr(item, "outcome"):
            # Pre-built ExecuteSkill.Result.
            result = item
        elif item is not None and hasattr(item, "success") and hasattr(item, "skill_name"):
            # SkillCallOutcome-like object from executive models.
            result = self._skill_result_from_spec(
                request,
                {
                    "success": bool(item.success),
                    "outcome": str(item.outcome),
                    "message": str(item.message),
                    "details": dict(getattr(item, "details", {}) or {}),
                    "holding_state": dict(getattr(item, "holding_state", {}) or {}),
                    "scene_version": int(getattr(item, "scene_version", 0) or 0),
                    "reset_generation": int(getattr(item, "reset_generation", 0) or 0),
                    "final_observation_id": str(getattr(item, "final_observation_id", "") or ""),
                },
            )
        else:
            spec = item if item is not None else self._default_skill_result(request)
            if isinstance(spec, dict) and spec.get("delay_s"):
                deadline = time.monotonic() + float(spec["delay_s"])
                while time.monotonic() < deadline and not goal_handle.is_cancel_requested:
                    time.sleep(0.01)
            if isinstance(spec, dict) and spec.get("block_until_cancel"):
                deadline = time.monotonic() + float(spec.get("max_wait_s", 15.0))
                while time.monotonic() < deadline and not goal_handle.is_cancel_requested:
                    time.sleep(0.01)
                if goal_handle.is_cancel_requested:
                    result = self._skill_result_from_spec(
                        request,
                        {
                            "success": False,
                            "outcome": "CANCELLED",
                            "message": "cancelled by client",
                            "holding_state": self.holding_state,
                        },
                    )
                    goal_handle.canceled()
                    return result
            result = self._skill_result_from_spec(request, spec)
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
        elif result.success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result

    # -------------------------------------------------------------- helpers
    def wait_until(self, predicate: Any, timeout_s: float, description: str) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if predicate():
                return
            if self._process is not None and self._process.poll() is not None:
                raise RuntimeError(
                    f"executive_node exited early ({self._process.returncode}); "
                    f"log={self.log_path}\n{self.log_tail()}"
                )
            time.sleep(0.005)
        raise TimeoutError(f"timed out waiting for {description}; node log:\n{self.log_tail()}")

    def log_tail(self, chars: int = 3000) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8")[-chars:]
        except OSError:
            return ""

    def make_goal(
        self,
        *,
        instruction: str = INSTRUCTION,
        instruction_id: str = "",
        allow_clarification_request: bool = True,
        resource_profile: str = "",
        execution_options_json: str = "",
        timeout_s: float = 0.0,
    ) -> Any:
        goal = self._ExecuteInstruction.Goal()
        goal.instruction = instruction
        goal.instruction_id = instruction_id
        goal.allow_clarification_request = allow_clarification_request
        goal.resource_profile = resource_profile
        goal.execution_options_json = execution_options_json
        goal.timeout_s = float(timeout_s)
        return goal

    def start_instruction(
        self,
        goal: Any | None = None,
        *,
        feedback: list[Any] | None = None,
    ) -> tuple[Any, Any]:
        goal = goal or self.make_goal()
        target_feedback = self.feedback if feedback is None else feedback
        future = self.exec_client.send_goal_async(goal, feedback_callback=target_feedback.append)
        self.wait_until(lambda: future.done(), 15.0, "ExecuteInstruction goal acceptance")
        handle = future.result()
        if handle is None or not handle.accepted:
            return None, None
        return handle, handle.get_result_async()

    def wait_result(self, result_future: Any, *, timeout_s: float = 30.0) -> Any:
        self.wait_until(lambda: result_future.done(), timeout_s, "ExecuteInstruction result")
        return result_future.result().result

    def run_instruction(
        self,
        goal: Any | None = None,
        *,
        feedback: list[Any] | None = None,
        timeout_s: float = 30.0,
    ) -> Any:
        handle, future = self.start_instruction(goal, feedback=feedback)
        if handle is None or future is None:
            return None
        return self.wait_result(future, timeout_s=timeout_s)

    def call_snapshot(self, task_id: str = "", timeout_s: float = 5.0) -> Any:
        request = self._GetBehaviorTreeSnapshot.Request()
        request.task_id = task_id
        future = self.snapshot_client.call_async(request)
        self.wait_until(lambda: future.done(), timeout_s, "behavior tree snapshot response")
        return future.result()

    def set_safety(
        self,
        *,
        state: str = "NOMINAL",
        estop: bool = False,
        monitor: str | None = None,
        faults: list[str] | None = None,
    ) -> None:
        with self._lock:
            self.safety_state = state
            self.safety_estop = bool(estop)
            self.safety_faults = list(faults or [])
            self.monitor_state = monitor if monitor is not None else state
        time.sleep(0.08)

    def close(self) -> None:
        self._spin_stop.set()
        if self._executor_thread is not None and self._executor_thread.is_alive():
            try:
                self._executor_thread.join(timeout=1.5)
            except Exception:  # noqa: BLE001
                pass
        try:
            self.executor.shutdown(timeout_sec=1.0)
        except Exception:  # noqa: BLE001
            pass
        if self._process is not None and self._process.poll() is None:
            try:
                os.killpg(os.getpgid(self._process.pid), signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                self._process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self._process.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self._process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(self._process.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        self._process.wait(timeout=2.0)
                    except Exception:  # noqa: BLE001
                        pass
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            for server in (self.planner_server, self.scene_server, self.skill_server):
                server.destroy()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        # Keep the shared rclpy context alive across harness lifetime cycles in
        # one pytest process; repeated init/shutdown cycles caused intermittent
        # Fast DDS response-endpoint matching timeouts. Nodes, servers and
        # subprocesses are still destroyed here; the process exit releases the
        # context.
        self.initialized_rclpy = False


__all__ = [
    "ExecutiveRosHarness",
    "HOLDING_EMPTY",
    "HOLDING_VERIFIED",
    "INSTRUCTION",
    "extract_payload",
    "make_scene_graph",
    "plan_public",
]
