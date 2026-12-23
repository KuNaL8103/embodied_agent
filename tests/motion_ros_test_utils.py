"""Shared ROS 2 harness utilities for motion-planning integration tests."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("ROS_DOMAIN_ID", "77")

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts/motion_planning/ros_integration"
HOME = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]


def _duration_to_seconds(duration: Any) -> float:
    return float(duration.sec) + float(duration.nanosec) * 1e-9


def timed_trajectory_from_ros_message(message: Any, robot_cfg: Any) -> Any:
    from embodied_motion.planning_types import TimedTrajectory

    times = []
    positions = []
    velocities = []
    accelerations = []
    has_accelerations = True
    for point in message.points:
        times.append(_duration_to_seconds(point.time_from_start))
        positions.append([float(v) for v in point.positions])
        velocities.append(
            [float(v) for v in point.velocities]
            if point.velocities
            else [0.0] * len(message.joint_names)
        )
        if point.accelerations:
            accelerations.append([float(v) for v in point.accelerations])
        else:
            has_accelerations = False
            accelerations.append([0.0] * len(message.joint_names))
    times_array = np.asarray(times, dtype=float)
    return TimedTrajectory(
        joint_names=tuple(str(name) for name in message.joint_names),
        times_s=times_array,
        positions=np.asarray(positions, dtype=float),
        velocities=np.asarray(velocities, dtype=float),
        accelerations=np.asarray(accelerations, dtype=float) if has_accelerations else None,
        duration_s=float(times_array[-1]) if times_array.size else 0.0,
        metadata={"source": "ros_service_response"},
    )


class MotionStackHarness:
    """Launch sim_node, motion_service_node, and optionally safety_monitor_node."""

    _counter = 0

    def __init__(
        self,
        *,
        scenario: str = "basic_pick_place",
        seed: int = 1001,
        eval_mode: bool = False,
        camera_rate: float = 0.0,
        camera_width: int = 640,
        camera_height: int = 480,
        rtf: float = 1.0,
        use_motion_launch: bool = True,
        start_safety_monitor: bool = False,
        monitor_joint_states_topic: str = "/joint_states",
        log_name: str = "motion_stack",
    ) -> None:
        MotionStackHarness._counter += 1
        slug = f"{log_name}_{os.getpid()}_{MotionStackHarness._counter}"
        self.scenario = scenario
        self.seed = seed
        self.eval_mode = eval_mode
        self.camera_rate = camera_rate
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.rtf = rtf
        self.use_motion_launch = use_motion_launch
        self.start_safety_monitor = start_safety_monitor
        self.monitor_joint_states_topic = monitor_joint_states_topic
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        self.log_paths = {
            "stack": ARTIFACT_DIR / f"{slug}.log",
            "safety_monitor": ARTIFACT_DIR / f"{slug}_safety_monitor.log",
        }
        self.processes: list[tuple[str, subprocess.Popen[str], Any]] = []
        self.initialized_rclpy = False
        self.node: Node | None = None
        self.clients: dict[str, Any] = {}
        self.last_reset_generation: int | None = None
        self._executor: Any = None
        self._spin_thread: threading.Thread | None = None
        self._spin_stop = threading.Event()
        self.latest: dict[str, Any] = {
            "clock_s": 0.0,
            "joints": {},
            "joint_stamp_s": 0.0,
            "safety": None,
            "safety_wall_s": 0.0,
            "diagnostics": {},
            "diagnostics_wall_s": 0.0,
            "monitor_status": None,
            "monitor_status_wall_s": 0.0,
        }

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

    def start(self, timeout_s: float = 30.0) -> None:
        from diagnostic_msgs.msg import DiagnosticArray
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import JointState

        from embodied_interfaces.msg import SafetyStatus
        from embodied_interfaces.srv import (
            PlanJointPath,
            ResetSafety,
            ResetScenario,
            SolveIK,
            TriggerEstop,
            UpdatePlanningScene,
        )

        if not rclpy.ok():
            rclpy.init()
            self.initialized_rclpy = True
        self.node = Node(f"motion_test_client_{os.getpid()}_{MotionStackHarness._counter}")
        self.clients = {
            "ik": self.node.create_client(SolveIK, "/motion/solve_ik"),
            "plan": self.node.create_client(PlanJointPath, "/motion/plan_joint_path"),
            "scene": self.node.create_client(UpdatePlanningScene, "/motion/update_planning_scene"),
            "reset": self.node.create_client(ResetScenario, "/sim/reset_scenario"),
            "estop": self.node.create_client(TriggerEstop, "/safety/trigger_estop"),
            "reset_safety": self.node.create_client(ResetSafety, "/safety/reset"),
        }
        qos_sensor = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        qos_latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        def on_clock(msg: Any) -> None:
            self.latest["clock_s"] = _duration_to_seconds(msg.clock)

        def on_joint(msg: Any) -> None:
            names = {str(n): float(p) for n, p in zip(msg.name, msg.position, strict=False)}
            self.latest["joints"] = names
            self.latest["joint_stamp_s"] = _duration_to_seconds(msg.header.stamp)

        def on_safety(msg: Any) -> None:
            self.latest["safety"] = msg
            self.latest["safety_wall_s"] = time.monotonic()

        def on_diag(msg: Any) -> None:
            parsed = {
                str(status.name): {str(kv.key): str(kv.value) for kv in status.values}
                for status in msg.status
            }
            self.latest["diagnostics"] = parsed
            self.latest["diagnostics_wall_s"] = time.monotonic()

        def on_monitor(msg: Any) -> None:
            self.latest["monitor_status"] = msg
            self.latest["monitor_status_wall_s"] = time.monotonic()

        self.node.create_subscription(Clock, "/clock", on_clock, qos_sensor)
        self.node.create_subscription(JointState, "/joint_states", on_joint, qos_sensor)
        self.node.create_subscription(SafetyStatus, "/safety/status", on_safety, qos_latched)
        self.node.create_subscription(DiagnosticArray, "/diagnostics", on_diag, 10)
        self.node.create_subscription(
            SafetyStatus, "/safety/monitor_status", on_monitor, qos_latched
        )
        from rclpy.executors import SingleThreadedExecutor

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._spin_thread = threading.Thread(
            target=self._spin_loop, name="motion_test_harness_spin", daemon=True
        )
        self._spin_thread.start()

        if self.use_motion_launch:
            command = (
                "source scripts/env.sh && exec ros2 launch embodied_bringup "
                "motion.launch.py "
                f"scenario:={self.scenario} seed:={self.seed} headless:=true viewer:=false "
                f"eval_mode:={'true' if self.eval_mode else 'false'} rtf:={self.rtf} "
                f"camera_rate:={self.camera_rate} camera_width:={self.camera_width} "
                f"camera_height:={self.camera_height}"
            )
            self._spawn("stack", command, self.log_paths["stack"])
        else:
            sim_command = (
                "source scripts/env.sh && exec ros2 launch embodied_bringup sim.launch.py "
                f"scenario:={self.scenario} seed:={self.seed} headless:=true viewer:=false "
                f"eval_mode:={'true' if self.eval_mode else 'false'} rtf:={self.rtf} "
                f"camera_rate:={self.camera_rate} camera_width:={self.camera_width} "
                f"camera_height:={self.camera_height}"
            )
            self._spawn("sim", sim_command, self.log_paths["stack"])
            if self.start_safety_monitor:
                monitor_command = (
                    "source scripts/env.sh && exec ros2 run embodied_motion "
                    "safety_monitor_node --ros-args "
                    f"-p joint_states_topic:={self.monitor_joint_states_topic}"
                )
                self._spawn(
                    "safety_monitor",
                    monitor_command,
                    self.log_paths["safety_monitor"],
                )
        self.wait_until(self._services_ready, timeout_s, "motion stack services")
        self.wait_until(
            lambda: (
                self.latest["clock_s"] > 0.2
                and len(self.latest["joints"]) >= 7
                and self.latest["safety"] is not None
            ),
            timeout_s,
            "simulation clock/joints/safety",
        )

    def _spin_loop(self) -> None:
        try:
            if self._executor is not None:
                self._executor.spin()
        except Exception:  # noqa: BLE001
            pass

    def _services_ready(self) -> bool:
        if self.node is None:
            return False
        ready = all(client.service_is_ready() for client in self.clients.values())
        if not self.use_motion_launch:
            # Non-launch mode starts sim_node and optionally safety_monitor_node;
            # only reset/estop/reset_safety services are required.
            required = ("reset", "estop", "reset_safety")
            ready = all(self.clients[key].service_is_ready() for key in required)
        return ready or (not self.use_motion_launch and self.latest["safety"] is not None)

    def spin_for(self, seconds: float) -> None:
        time.sleep(max(0.0, float(seconds)))

    def wait_until(self, predicate: Any, timeout_s: float, description: str) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        raise TimeoutError(f"timed out waiting for {description}")

    def call_service(self, key: str, request: Any, timeout_s: float = 15.0) -> Any:
        client = self.clients[key]
        if not client.service_is_ready():
            self.wait_until(client.service_is_ready, 5.0, f"service {client.srv_name}")
        future = client.call_async(request)
        self.wait_until(future.done, timeout_s, f"service {client.srv_name}")
        return future.result()

    def reset_scenario(self, scenario: str | None = None, seed: int | None = None) -> Any:
        import re

        from embodied_interfaces.srv import ResetScenario

        request = ResetScenario.Request()
        request.scenario_id = scenario or self.scenario
        request.seed = self.seed if seed is None else int(seed)
        request.enable_eval_mode = self.eval_mode
        response = self.call_service("reset", request, timeout_s=20.0)
        if bool(response.success):
            match = re.search(r"generation (\d+)->(\d+)", str(response.message))
            if match:
                expected = match.group(2)
                # Wait for the diagnostics reset generation to propagate to
                # this client, then synchronously confirm that the motion
                # service's planning scene has observed the same generation.
                # A fixed sleep races under host scheduling stalls: the motion
                # service can still stamp the next plan with the previous
                # generation, which the executor then reject as RESET instead
                # of evaluating the intended precondition (e.g. STALE_START).
                self.wait_until(
                    lambda exp=expected: (
                        str(
                            self.latest.get("diagnostics", {})
                            .get("simulation", {})
                            .get("reset_generation", "")
                        )
                        == exp
                    ),
                    5.0,
                    "diagnostics reset generation",
                )
                self.sync_motion_service_reset_generation(int(expected))
                self.last_reset_generation = int(expected)
        return response

    def sync_motion_service_reset_generation(self, expected: int, timeout_s: float = 5.0) -> None:
        """Wait until motion_service_node's planning scene observes ``expected``."""
        from embodied_interfaces.srv import PlanJointPath

        robot_cfg = self._robot_cfg()
        home = [float(v) for v in robot_cfg.home_arm_qpos]
        deadline = time.monotonic() + float(timeout_s)
        last_generation: int | None = None
        last_message = ""
        while time.monotonic() < deadline:
            request = PlanJointPath.Request()
            request.start_joint_positions = home
            request.goal_joint_positions = home
            request.timeout_sec = 2.0
            request.planning_backend = "direct_interpolation"
            try:
                response = self.call_service("plan", request, timeout_s=3.0)
            except TimeoutError as exc:
                last_message = str(exc)
                time.sleep(0.05)
                continue
            last_generation = int(response.reset_generation)
            last_message = str(response.message)
            if last_generation == int(expected):
                return
            time.sleep(0.05)
        raise TimeoutError(
            "motion service reset generation did not reach "
            f"{expected}: last_generation={last_generation} last_message={last_message!r}"
        )

    def trigger_estop(self, reason: str = "test") -> Any:
        from embodied_interfaces.srv import TriggerEstop

        request = TriggerEstop.Request()
        request.reason = reason
        return self.call_service("estop", request)

    def reset_safety(self, reason: str = "test reset") -> Any:
        from embodied_interfaces.srv import ResetSafety

        request = ResetSafety.Request()
        request.reason = reason
        return self.call_service("reset_safety", request)

    def _robot_cfg(self) -> Any:
        cached = getattr(self, "_robot_cfg_cache", None)
        if cached is None:
            from embodied_sim.configuration import load_robot_config

            cached = load_robot_config(ROOT / "config")
            self._robot_cfg_cache = cached
        return cached

    def wait_nominal_home(self, timeout_s: float = 15.0) -> None:
        tolerance = 0.06
        robot_cfg = self._robot_cfg()
        names = list(robot_cfg.ros_joint_names)
        home = np.asarray(robot_cfg.home_arm_qpos, dtype=float)

        def is_home_and_nominal() -> bool:
            joints = self.latest["joints"]
            safety = self.latest["safety"]
            if safety is None or str(safety.state) != "NOMINAL" or bool(safety.estop_engaged):
                return False
            if any(name not in joints for name in names):
                return False
            q = np.array([joints[name] for name in names], dtype=float)
            return bool(np.max(np.abs(q - home)) <= tolerance)

        try:
            self.wait_until(is_home_and_nominal, timeout_s, "nominal home robot state")
        except TimeoutError as exc:
            safety = self.latest["safety"]
            joints = self.latest["joints"]
            q = np.array([float(joints.get(name, float("nan"))) for name in names], dtype=float)
            raise TimeoutError(
                f"{exc}; safety={None if safety is None else (safety.state, safety.estop_engaged, list(safety.active_faults), safety.message)}; "
                f"joints={q.tolist()}; max_home_err={float(np.nanmax(np.abs(q - home)))}; "
                f"clock={self.latest['clock_s']}; joint_stamp={self.latest['joint_stamp_s']}"
            ) from exc

    def current_arm_positions(self) -> list[float]:
        robot_cfg = self._robot_cfg()
        joints = self.latest["joints"]
        return [float(joints.get(name, 0.0)) for name in robot_cfg.ros_joint_names]

    def wait_fresh_state(self, timeout_s: float = 5.0) -> None:
        self.wait_until(
            lambda: (
                self.latest["joint_stamp_s"] > 0.0
                and self.latest["clock_s"] - self.latest["joint_stamp_s"] < 0.5
                and len(self.latest["joints"]) >= 9
            ),
            timeout_s,
            "fresh joint state",
        )

    def log_text(self, key: str = "stack") -> str:
        path = self.log_paths[key]
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def stop(self) -> None:
        self._spin_stop.set()
        if self._executor is not None:
            try:
                self._executor.shutdown(timeout_sec=1.0)
            except Exception:  # noqa: BLE001
                pass
            self._executor = None
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=1.5)
            self._spin_thread = None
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
                    process.wait(timeout=8.0)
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
                        process.wait(timeout=3.0)
            try:
                handle.close()
            except Exception:  # noqa: BLE001
                pass
        self.processes = []


class SyntheticJointStatePublisher:
    """Publish synthetic joint states on a test topic for monitor failure injection."""

    def __init__(self, topic: str = "/test_joint_states", clock_getter: Any = None) -> None:
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import JointState

        self._rclpy_was_ok = rclpy.ok()
        if not self._rclpy_was_ok:
            rclpy.init()
        self.node = Node(f"synthetic_joint_publisher_{os.getpid()}")
        self._JointState = JointState
        self._publisher = self.node.create_publisher(JointState, topic, 10)
        self._clock_s = 0.0
        self._clock_getter = clock_getter
        self._lock = threading.Lock()
        self._bad = False
        self._position = np.array(HOME, dtype=float)
        self._stop = threading.Event()
        self._spin_stop = threading.Event()
        self._executor: Any = None
        self._threads: list[threading.Thread] = [
            threading.Thread(target=self._publish_loop, daemon=True)
        ]
        if clock_getter is None:

            def on_clock(msg: Any) -> None:
                with self._lock:
                    self._clock_s = _duration_to_seconds(msg.clock)

            self.node.create_subscription(Clock, "/clock", on_clock, 10)
            from rclpy.executors import SingleThreadedExecutor

            self._executor = SingleThreadedExecutor()
            self._executor.add_node(self.node)
            self._threads.append(threading.Thread(target=self._spin_loop, daemon=True))

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def _spin_loop(self) -> None:
        while not self._spin_stop.is_set() and rclpy.ok():
            try:
                self._executor.spin_once(timeout_sec=0.02)
            except Exception:  # noqa: BLE001
                if self._spin_stop.is_set():
                    break
                time.sleep(0.01)

    def _publish_loop(self) -> None:
        from embodied_sim.configuration import load_robot_config

        robot_cfg = load_robot_config(ROOT / "config")
        names = list(robot_cfg.ros_joint_names) + list(robot_cfg.ros_gripper_joints)
        while not self._stop.is_set():
            msg = self._JointState()
            msg.name = names
            with self._lock:
                q = self._position.copy()
                if self._bad:
                    q[3] = 3.5
                stamp = (
                    float(self._clock_getter()) if self._clock_getter is not None else self._clock_s
                )
            msg.position = [float(v) for v in q] + [0.04, 0.02]
            msg.velocity = [0.0] * 9
            msg.header.stamp.sec = int(stamp)
            msg.header.stamp.nanosec = int((stamp - int(stamp)) * 1e9)
            self._publisher.publish(msg)
            self._stop.wait(0.01)

    def inject_limit_violation(self) -> None:
        with self._lock:
            self._bad = True

    def clear_fault(self) -> None:
        with self._lock:
            self._bad = False

    def stop(self) -> None:
        self._stop.set()
        self._spin_stop.set()
        for thread in self._threads:
            thread.join(timeout=1.5)
        if self._executor is not None:
            try:
                self._executor.shutdown()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if not self._rclpy_was_ok and rclpy.ok():
            rclpy.shutdown()


def parse_diagnostics(values: dict[str, str]) -> dict[str, str]:
    return dict(values)


def parse_reset_generation_from_message(message: str) -> int | None:
    match = re.search(r"generation \d+->(\d+)", message)
    return int(match.group(1)) if match else None
