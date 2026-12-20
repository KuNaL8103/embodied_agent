"""In-process ROS 2 harness for skill-server integration tests."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("ROS_DOMAIN_ID", "78")

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts/manipulation_skills/ros_integration"
HOME = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]


def synthetic_scene_graph_json(*, scene_version: int = 1, reset_generation: int = 0) -> str:
    """Build a valid planning-usable scene graph with no dynamic objects."""

    from embodied_scene.graph import SceneGraphModel

    payload = {
        "schema_version": "1.0",
        "scene_id": f"skills-test-scene-v{scene_version}-g{reset_generation}",
        "metadata": {
            "schema_version": "1.0",
            "scene_id": f"skills-test-scene-v{scene_version}-g{reset_generation}",
            "scene_version": int(scene_version),
            "reset_generation": int(reset_generation),
            "observation_id": f"skills-test-obs-g{reset_generation}-t1",
            "observation_timestamp_s": 1.0,
            "completion_timestamp_s": 1.0,
            "observation_age_sim_s": 0.0,
            "observation_age_wall_s": 0.0,
            "frame_id": "world",
            "robot_base_frame": "panda_link0",
            "scene_freshness": "CURRENT",
            "planning_usable": True,
            "scene_quality": "NOMINAL",
            "processing_status": "OK",
            "source_mode": "live_ros",
            "observation_identity_verified": True,
            "calibration_verified": True,
            "transform_provenance": "unit_test_synthetic_scene_service",
            "table_plane": {
                "valid": True,
                "status": "VALID",
                "normal_world": [0.0, 0.0, 1.0],
                "point_world": [0.5, 0.0, 0.26],
                "offset_m": 0.26,
                "table_top_z_m": 0.26,
                "inlier_count": 1000,
                "candidate_count": 1200,
                "inlier_ratio": 0.9,
                "rms_residual_m": 0.0002,
                "p90_residual_m": 0.0003,
                "confidence": 0.99,
                "source": "unit_test_table_plane",
                "prior_consistent": True,
            },
            "warnings": [],
            "known_limitations": [],
            "metadata": {"unit_test_harness": True},
        },
        "objects": [],
        "relations": [],
        "abstentions": [],
    }
    model = SceneGraphModel.model_validate(payload)
    return model.canonical_json(compact=True)


class SkillsRosHarness:
    """Launch sim_node plus skill_server_node with a fake scene-graph service."""

    _counter = 0

    def __init__(
        self,
        *,
        scenario: str = "basic_pick_place",
        seed: int = 1001,
        config_dir: Path | str | None = None,
        scene_delay_s: float = 0.0,
        enable_trace: bool = False,
        log_name: str = "skills_ros",
    ) -> None:
        SkillsRosHarness._counter += 1
        self.scenario = scenario
        self.seed = int(seed)
        self.config_dir = Path(config_dir) if config_dir is not None else ROOT / "config"
        self.scene_delay_s = float(scene_delay_s)
        self.enable_trace = bool(enable_trace)
        slug = f"{log_name}_{os.getpid()}_{SkillsRosHarness._counter}"
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        self.log_paths = {
            "sim": ARTIFACT_DIR / f"{slug}_sim.log",
            "skills": ARTIFACT_DIR / f"{slug}_skills.log",
        }
        self.processes: list[tuple[str, subprocess.Popen[str], Any]] = []
        self.initialized_rclpy = False
        self.node: Node | None = None
        self.executor: MultiThreadedExecutor | None = None
        self._spin_stop = threading.Event()
        self._spin_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.scene_service_calls = 0
        self.scene_service_entered = threading.Event()
        self.graph_json = synthetic_scene_graph_json()
        self.final_arm_rad = [float(v) for v in HOME]
        self.action_client: Any = None
        self._ExecuteSkill: Any = None
        self._service: Any = None
        self._latest_safety: Any = None
        self._joint_names_seen: set[str] = set()

    def _spawn(self, name: str, command: str, log_path: Path) -> subprocess.Popen[str]:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self.processes.append((name, process, handle))
        return process

    def _handle_get_graph(self, request: Any, response: Any) -> Any:
        from embodied_scene.graph import SceneGraphModel

        with self._lock:
            self.scene_service_calls += 1
            delay = float(self.scene_delay_s)
        self.scene_service_entered.set()
        if delay > 0.0:
            time.sleep(delay)
        graph = SceneGraphModel.from_json(self.graph_json)
        response.available = True
        response.graph_json = self.graph_json
        response.planning_usable = bool(graph.metadata.planning_usable)
        response.freshness_state = str(graph.metadata.scene_freshness)
        response.scene_version = int(graph.metadata.scene_version)
        response.reset_generation = int(graph.metadata.reset_generation)
        response.message = f"{request.request_id} synthetic scene graph served"
        return response

    def start(self, timeout_s: float = 60.0) -> None:
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState

        from embodied_interfaces.action import ExecuteSkill
        from embodied_interfaces.msg import SafetyStatus
        from embodied_interfaces.srv import GetSceneGraph

        if not rclpy.ok():
            rclpy.init()
            self.initialized_rclpy = True
        self._ExecuteSkill = ExecuteSkill
        self.node = Node(f"skills_ros_test_client_{os.getpid()}_{SkillsRosHarness._counter}")
        self._service = self.node.create_service(
            GetSceneGraph, "/scene/get_graph", self._handle_get_graph
        )
        self.action_client = __import__("rclpy.action", fromlist=["ActionClient"]).ActionClient(
            self.node, ExecuteSkill, "/skills/execute"
        )
        qos_safety = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        qos_sensor = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )

        def on_safety(msg: Any) -> None:
            self._latest_safety = msg

        def on_joints(msg: Any) -> None:
            self._joint_names_seen.update(str(name) for name in msg.name)

        self.node.create_subscription(SafetyStatus, "/safety/status", on_safety, qos_safety)
        self.node.create_subscription(JointState, "/joint_states", on_joints, qos_sensor)
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self._spin_thread = threading.Thread(
            target=self._spin_loop, name="skills_test_client_spin", daemon=True
        )
        self._spin_thread.start()

        sim_command = (
            "source scripts/env.sh && exec ros2 launch embodied_bringup sim.launch.py "
            f"scenario:={self.scenario} seed:={self.seed} headless:=true viewer:=false "
            "eval_mode:=false rtf:=2.0 camera_rate:=0.0 camera_width:=64 camera_height:=64"
        )
        self._spawn("sim", sim_command, self.log_paths["sim"])
        skills_command = (
            "source scripts/env.sh && exec ros2 run embodied_skills skill_server_node --ros-args "
            f"-p config_dir:={self.config_dir} "
            f"-p enable_trace:={'true' if self.enable_trace else 'false'}"
        )
        self._spawn("skills", skills_command, self.log_paths["skills"])
        self.wait_until(
            lambda: self.action_client.server_is_ready(), timeout_s, "skill action server"
        )
        self.wait_until(
            lambda: self.scene_service_calls >= 0 and self._service is not None,
            timeout_s,
            "scene service ready",
        )
        # Wait for the simulator and skill node shared-state subscriptions to
        # expose a nominal safety status and fresh joint state before requests.
        self.wait_until(
            lambda: (
                self._latest_safety is not None
                and str(self._latest_safety.state) == "NOMINAL"
                and len(self._joint_names_seen) >= 9
            ),
            timeout_s,
            "simulation safety and joint states",
        )
        time.sleep(0.6)

    def _spin_loop(self) -> None:
        while not self._spin_stop.is_set() and rclpy.ok():
            try:
                if self.executor is None:
                    break
                self.executor.spin_once(timeout_sec=0.02)
            except Exception:  # noqa: BLE001
                if self._spin_stop.is_set() or not rclpy.ok():
                    break
                time.sleep(0.01)

    def wait_until(self, predicate: Any, timeout_s: float, description: str) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if predicate():
                return
            for name, process, _handle in self.processes:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"{name} process exited early ({process.returncode}); log={self.log_paths.get(name.split('_')[0])}"
                    )
            time.sleep(0.01)
        raise TimeoutError(f"timed out waiting for {description}")

    def set_scene_delay(self, delay_s: float) -> None:
        with self._lock:
            self.scene_delay_s = float(delay_s)
            self.scene_service_entered.clear()

    def make_goal(
        self,
        skill_name: str,
        *,
        parameters: dict[str, Any] | None = None,
        parameters_json: str | None = None,
        target_object_id: str = "",
        reference_object_id: str = "",
        placement_relation: str = "",
        expected_scene_version: int = 0,
        timeout_s: float = 60.0,
        allow_scene_refresh: bool = False,
    ) -> Any:
        goal = self._ExecuteSkill.Goal()
        goal.skill_name = skill_name
        goal.target_object_id = target_object_id
        goal.reference_object_id = reference_object_id
        goal.placement_relation = placement_relation
        goal.parameters_json = (
            parameters_json if parameters_json is not None else json.dumps(parameters or {})
        )
        goal.expected_scene_version = int(expected_scene_version)
        goal.timeout_s = float(timeout_s)
        goal.allow_scene_refresh = bool(allow_scene_refresh)
        return goal

    def start_goal(self, goal: Any, *, feedback: list[Any] | None = None) -> tuple[Any, Any]:
        send_future = self.action_client.send_goal_async(
            goal, feedback_callback=feedback.append if feedback is not None else None
        )
        self.wait_until(lambda: send_future.done(), 10.0, "skill goal acceptance")
        handle = send_future.result()
        if handle is None or not handle.accepted:
            return None, None
        result_future = handle.get_result_async()
        return handle, result_future

    def wait_result(self, result_future: Any, *, timeout_s: float = 60.0) -> Any:
        self.wait_until(lambda: result_future.done(), timeout_s, "skill action result")
        wrapped = result_future.result()
        return wrapped.result

    def execute(
        self,
        goal: Any,
        *,
        feedback: list[Any] | None = None,
        timeout_s: float = 60.0,
    ) -> tuple[Any, Any]:
        handle, result_future = self.start_goal(goal, feedback=feedback)
        if handle is None or result_future is None:
            return None, None
        return self.wait_result(result_future, timeout_s=timeout_s), handle

    def log_tail(self, name: str, chars: int = 3000) -> str:
        path = self.log_paths.get(name)
        if path is None or not path.is_file():
            return ""
        return path.read_text(encoding="utf-8")[-chars:]

    def stop(self) -> None:
        self._spin_stop.set()
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=1.5)
            self._spin_thread = None
        if self.executor is not None:
            try:
                self.executor.shutdown()
            except Exception:  # noqa: BLE001
                pass
            self.executor = None
        if self.node is not None:
            try:
                self.node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
            self.node = None
        if self.initialized_rclpy and rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:  # noqa: BLE001
                pass
        for _name, process, handle in self.processes:
            if process.poll() is None:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=6.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=2.0)
            try:
                handle.close()
            except Exception:  # noqa: BLE001
                pass
        self.processes = []
