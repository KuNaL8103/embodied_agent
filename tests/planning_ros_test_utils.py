"""ROS 2 harness and local mock Ollama server for task-planner integration tests."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

os.environ.setdefault("ROS_DOMAIN_ID", "77")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from planning_test_utils import make_container, make_graph, make_node  # noqa: E402

DEFAULT_MODEL = "qwen2.5:1.5b-instruct"
DEFAULT_DIGEST = "65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b"


def default_scene_graph_json(*, version: int = 1, generation: int = 0) -> str:
    graph = make_graph(
        [
            make_container("c1", color="blue", position=(0.55, 0.30, 0.30)),
            make_node(
                "r1",
                label="cube",
                color="red",
                position=(0.35, -0.10, 0.28),
                size=(0.04, 0.04, 0.04),
            ),
        ],
        version=version,
        generation=generation,
    )
    return graph.canonical_json(compact=True)


def pick_place_plan_payload() -> dict[str, Any]:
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
        "scene_version": 1,
        "reset_generation": 0,
    }


def extraction_payload() -> dict[str, Any]:
    return {
        "status": "EXTRACTED",
        "intent_family": "pick_place_container",
        "references": [
            {
                "role": "target",
                "phrase": "the red cube",
                "category": "cube",
                "color": "red",
                "quantifier": "unique",
            },
            {
                "role": "destination",
                "phrase": "the blue container",
                "category": "container",
                "color": "blue",
                "quantifier": "unique",
                "destination_kind": "container",
            },
        ],
        "constraints": [
            {
                "kind": "place_in_container",
                "object_phrases": ["the red cube"],
                "destination_phrase": "the blue container",
            }
        ],
        "reasons": ["extracted"],
    }


class MockOllamaServer:
    """Deterministic local HTTP imitation of the Ollama API (tests only)."""

    def __init__(
        self,
        *,
        responses: list[Any] | None = None,
        delay_s: float = 0.0,
        models: list[dict[str, Any]] | None = None,
        digest: str = DEFAULT_DIGEST,
        model_name: str = DEFAULT_MODEL,
    ) -> None:
        self.responses = list(responses or [])
        self.delay_s = float(delay_s)
        self.digest = digest
        self.model_name = model_name
        self.models = (
            list(models)
            if models is not None
            else [
                {
                    "name": model_name,
                    "model": model_name,
                    "size": 986061892,
                    "digest": digest,
                    "details": {
                        "parent_model": "",
                        "format": "gguf",
                        "family": "qwen2",
                        "parameter_size": "1.5B",
                        "quantization_level": "Q4_K_M",
                        "context_length": 40960,
                    },
                    "capabilities": ["completion", "tools"],
                }
            ]
        )
        self.chat_calls: list[dict[str, Any]] = []
        self.tags_calls = 0
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port = 0

    def start(self) -> str:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _format: str, *args: Any) -> None:
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/tags":
                    with owner._lock:
                        owner.tags_calls += 1
                        models = list(owner.models)
                    self._send_json(200, {"models": models})
                    return
                if self.path == "/api/version":
                    self._send_json(200, {"version": "0.40.22-test"})
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                try:
                    payload = json.loads(raw or "{}")
                except json.JSONDecodeError:
                    self._send_json(400, {"error": "invalid json"})
                    return
                model = str(payload.get("model", ""))
                with owner._lock:
                    names = {str(item.get("name")) for item in owner.models}
                    owner.chat_calls.append(payload)
                    delay = owner.delay_s
                if self.path == "/api/generate":
                    self._send_json(200, {"done": True})
                    return
                if self.path != "/api/chat":
                    self._send_json(404, {"error": "not found"})
                    return
                if model not in names:
                    self._send_json(
                        404,
                        {"error": f"model '{model}' not found, try pulling it first"},
                    )
                    return
                deadline = time.monotonic() + delay
                while time.monotonic() < deadline:
                    time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
                with owner._lock:
                    item = owner.responses.pop(0) if owner.responses else {"status": "PLAN"}
                if isinstance(item, dict) and item.get("__http_error__"):
                    self._send_json(
                        int(item.get("status", 500)),
                        {"error": str(item.get("error", "mock failure"))},
                    )
                    return
                content = item if isinstance(item, str) else json.dumps(item, sort_keys=True)
                self._send_json(
                    200,
                    {
                        "model": model,
                        "created_at": "2026-12-22T00:00:00Z",
                        "message": {"role": "assistant", "content": content},
                        "done": True,
                        "done_reason": "stop",
                        "total_duration": 1_000_000,
                        "load_duration": 500_000,
                        "prompt_eval_count": 120,
                        "eval_count": 60,
                        "eval_duration": 400_000,
                    },
                )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="mock_ollama", daemon=True
        )
        self._thread.start()
        return str(self.endpoint)

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:  # noqa: BLE001
                pass
            try:
                self._server.server_close()
            except Exception:  # noqa: BLE001
                pass
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


def unused_local_endpoint() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return f"http://127.0.0.1:{port}"


class PlannerRosHarness:
    _counter = 0

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        model: str = DEFAULT_MODEL,
        responses: list[Any] | None = None,
        delay_s: float = 0.0,
        timeout_s: float = 10.0,
        serve_scene_service: bool = False,
        server_models: list[dict[str, Any]] | None = None,
        node_parameters: dict[str, Any] | None = None,
    ) -> None:
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

        from embodied_interfaces.action import PlanTask
        from embodied_interfaces.msg import SceneGraph
        from embodied_interfaces.srv import GetSceneGraph

        PlannerRosHarness._counter += 1
        self._counter_value = PlannerRosHarness._counter
        self.suffix = f"{os.getpid()}_{self._counter_value}"
        self.action_name = f"/planner_test_{self.suffix}/plan_task"
        self.scene_topic = f"/planner_test_{self.suffix}/scene/graph"
        self.get_graph_service = f"/planner_test_{self.suffix}/scene/get_graph"
        self.initialized_rclpy = False
        if not rclpy.ok():
            rclpy.init()
            self.initialized_rclpy = True
        self.server: MockOllamaServer | None = None
        if endpoint is None:
            self.server = MockOllamaServer(
                responses=responses,
                delay_s=delay_s,
                models=server_models,
            )
            endpoint = self.server.start()
        self.endpoint = endpoint
        self.model = model
        self.timeout_s = float(timeout_s)
        self._PlanTask = PlanTask
        self._SceneGraph = SceneGraph
        self.client = Node(f"planner_test_client_{self.suffix}")
        self.action_client = ActionClient(self.client, PlanTask, self.action_name)
        graph_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.scene_pub = self.client.create_publisher(SceneGraph, self.scene_topic, graph_qos)
        self.graph_messages: list[Any] = []
        self.scene_service_calls = 0
        self.scene_service_graph_json = default_scene_graph_json()
        self._lock = threading.Lock()
        if serve_scene_service:
            self._service = self.client.create_service(
                GetSceneGraph, self.get_graph_service, self._handle_get_graph
            )
        else:
            self._service = None
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.client)
        self._spin_stop = threading.Event()
        self._client_thread = threading.Thread(
            target=self._spin_loop, name="planner_test_client_spin", daemon=True
        )
        self._client_thread.start()
        self.log_dir = ROOT / "artifacts/task_planning/ros_tests"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"planner_node_{self.suffix}.log"
        parameters = {
            "config_dir": str(ROOT / "config"),
            "action_name": self.action_name,
            "scene_graph_topic": self.scene_topic,
            "get_graph_service": self.get_graph_service,
            "ollama_endpoint": self.endpoint,
            "model": self.model,
            "timeout_s": self.timeout_s,
            "num_thread": 1,
            "trace_enabled": False,
        }
        parameters.update(node_parameters or {})
        args = " ".join(
            f"-p {key}:={json.dumps(value) if isinstance(value, str) else value}"
            for key, value in parameters.items()
        )
        command = (
            "source scripts/env.sh && exec ros2 run embodied_task_planning task_planner_node "
            f"--ros-args {args}"
        )
        self._log_handle = self.log_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(ROOT),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self.wait_until(
            lambda: self.action_client.server_is_ready(), 30.0, "task planner action server"
        )

    def _handle_get_graph(self, request: Any, response: Any) -> Any:
        from embodied_scene.graph import SceneGraphModel

        with self._lock:
            self.scene_service_calls += 1
            graph_json = self.scene_service_graph_json
        graph = SceneGraphModel.from_json(graph_json)
        response.available = True
        response.graph_json = graph_json
        response.planning_usable = bool(graph.metadata.planning_usable)
        response.freshness_state = str(graph.metadata.scene_freshness)
        response.scene_version = int(graph.metadata.scene_version)
        response.reset_generation = int(graph.metadata.reset_generation)
        response.message = f"{request.request_id} synthetic graph served"
        return response

    def _spin_loop(self) -> None:
        while not self._spin_stop.is_set():
            try:
                self.executor.spin_once(timeout_sec=0.02)
            except Exception:  # noqa: BLE001
                if self._spin_stop.is_set():
                    break
                time.sleep(0.01)

    def wait_until(self, predicate: Any, timeout_s: float, description: str) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if predicate():
                return
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"task_planner_node exited early ({self.process.returncode}); "
                    f"log={self.log_path}\n{self.log_tail()}"
                )
            time.sleep(0.01)
        detail = self.log_tail(2000)
        raise TimeoutError(
            f"timed out waiting for {description}"
            + (f"; node_log_tail:\n{detail}" if detail else "")
        )

    def log_tail(self, chars: int = 3000) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8")[-chars:]
        except OSError:
            return ""

    def make_goal(
        self,
        *,
        mode: str = "PLAN",
        instruction: str = "Pick up the red cube and place it inside the blue container.",
        scene_graph_json: str | None = None,
        holding_state_json: str = '{"state":"EMPTY"}',
        previous_plan_json: str = "",
        failure_context: str = "",
        scene_reference: str = "",
        request_id: str = "",
        expected_scene_version: int = 0,
        expected_reset_generation: int = 0,
        require_reset_generation: bool = False,
        allow_clarification_request: bool = True,
        timeout_s: float = 0.0,
    ) -> Any:
        goal = self._PlanTask.Goal()
        goal.mode = mode
        goal.instruction = instruction
        goal.scene_graph_json = (
            default_scene_graph_json() if scene_graph_json is None else scene_graph_json
        )
        goal.previous_plan_json = previous_plan_json
        goal.failure_context = failure_context
        goal.holding_state_json = holding_state_json
        goal.scene_reference = scene_reference
        goal.request_id = request_id
        goal.expected_scene_version = int(expected_scene_version)
        goal.expected_reset_generation = int(expected_reset_generation)
        goal.require_reset_generation = bool(require_reset_generation)
        goal.allow_clarification_request = bool(allow_clarification_request)
        goal.timeout_s = float(timeout_s)
        return goal

    def start_goal(self, goal: Any, *, feedback: list[Any] | None = None) -> tuple[Any, Any]:
        future = self.action_client.send_goal_async(
            goal,
            feedback_callback=feedback.append if feedback is not None else None,
        )
        self.wait_until(lambda: future.done(), 30.0, "goal acceptance")
        handle = future.result()
        if handle is None or not handle.accepted:
            return None, None
        return handle, handle.get_result_async()

    def wait_result(self, result_future: Any, *, timeout_s: float = 30.0) -> Any:
        self.wait_until(lambda: result_future.done(), timeout_s, "action result")
        return result_future.result().result

    def send_goal(
        self,
        goal: Any,
        *,
        feedback: list[Any] | None = None,
        timeout_s: float = 30.0,
    ) -> Any:
        handle, future = self.start_goal(goal, feedback=feedback)
        assert handle is not None and future is not None
        return self.wait_result(future, timeout_s=timeout_s)

    def publish_scene_graph(
        self, *, version: int = 1, generation: int = 0, freshness: str = "CURRENT"
    ) -> None:
        from embodied_scene.graph import SceneGraphModel
        from embodied_scene.ros_conversions import scene_graph_to_ros_message

        graph = SceneGraphModel.from_json(
            default_scene_graph_json(version=version, generation=generation)
        )
        graph.metadata.scene_freshness = freshness
        message = scene_graph_to_ros_message(graph)
        self.scene_pub.publish(message)

    def close(self) -> None:
        self._spin_stop.set()
        if self._client_thread.is_alive():
            self._client_thread.join(timeout=1.5)
        try:
            self.executor.shutdown(timeout_sec=1.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.action_client.destroy()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._service.destroy() if self._service is not None else None
        except Exception:  # noqa: BLE001
            pass
        try:
            self.client.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if self.process.poll() is None:
            try:
                os.killpg(os.getpgid(self.process.pid), signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=6.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self.process.wait(timeout=2.0)
        try:
            self._log_handle.close()
        except Exception:  # noqa: BLE001
            pass
        if self.server is not None:
            self.server.stop()
            self.server = None
        # Keep the shared rclpy context alive across harness lifetime cycles in
        # one pytest process; repeated init/shutdown cycles caused intermittent
        # Fast DDS response-endpoint matching timeouts. Nodes, servers and
        # subprocesses are still destroyed here; the process exit releases the
        # context.
        self.initialized_rclpy = False
