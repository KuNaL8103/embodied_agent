#!/usr/bin/env python3
"""Concurrent perception, motion, cancellation, e-stop, and monitor validation.

Uses the real perception action server with real pinned models, the real
simulator/arm controller, the independent safety monitor, and a separate
synthetic-monitor injection fixture. Evidence is written under
artifacts/perception/safety/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in ("src/embodied_perception", "src/embodied_eval", "src/embodied_sim"):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

ARTIFACTS = REPO_ROOT / "artifacts/perception/safety"
HOME = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]
# Matches the simulator hold-policy safety threshold used in simulation tests
# (the held arm has a small bounded residual servo velocity).
HOLD_VELOCITY_THRESHOLD_RAD_S = 0.1
JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)]


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _stamp_seconds(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _make_stamp(seconds: float) -> Any:
    from builtin_interfaces.msg import Time

    total_ns = max(0, int(round(float(seconds) * 1_000_000_000)))
    sec, nanosec = divmod(total_ns, 1_000_000_000)
    return Time(sec=int(sec), nanosec=int(nanosec))


def _process_tree_rss_mib(pid: int) -> dict[str, Any]:
    try:
        import psutil

        root = psutil.Process(pid)
        total = 0.0
        members = []
        for proc in [root, *root.children(recursive=True)]:
            try:
                rss = float(proc.memory_info().rss) / (1024.0 * 1024.0)
            except Exception:  # noqa: BLE001
                continue
            total += rss
            try:
                cmd = " ".join(proc.cmdline()[:2])
            except Exception:  # noqa: BLE001
                cmd = proc.name()
            members.append({"pid": proc.pid, "name": cmd, "rss_mib": round(rss, 2)})
        return {
            "total_rss_mib": round(total, 2),
            "process_count": len(members),
            "processes": members,
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def _telemetry() -> dict[str, Any]:
    mem: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] in (
                "MemTotal:",
                "MemAvailable:",
                "SwapTotal:",
                "SwapFree:",
            ):
                mem[parts[0].rstrip(":")] = float(parts[1]) / 1024.0
    except OSError:
        pass
    gpu = {}
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().split(",")]
                gpu = {
                    "temperature_c": float(parts[0]),
                    "memory_used_mib": float(parts[1]),
                    "memory_total_mib": float(parts[2]),
                }
        except Exception:  # noqa: BLE001
            pass
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = None
    return {
        "wall_time_unix": time.time(),
        "load_average": {"1m": load1, "5m": load5, "15m": load15},
        "mem_total_mib": mem.get("MemTotal"),
        "mem_available_mib": mem.get("MemAvailable"),
        "swap_total_mib": mem.get("SwapTotal"),
        "swap_free_mib": mem.get("SwapFree"),
        "cpu_thermal_telemetry": "unavailable_in_wsl2",
        "gpu": gpu,
    }


class SafetyValidationSession:
    def __init__(
        self,
        *,
        domain_id: int,
        config_dir: Path,
        log_dir: Path,
        perception_timeout: float,
    ) -> None:
        self.domain_id = int(domain_id)
        self.config_dir = config_dir
        self.log_dir = log_dir
        self.perception_timeout = float(perception_timeout)
        self.processes: list[tuple[str, subprocess.Popen[str], Any]] = []
        self.node: Any = None
        self.executor: Any = None
        self._spin_stop = threading.Event()
        self._spin_thread: Any = None
        self.lock = threading.RLock()
        self.state: dict[str, Any] = {
            "clock_s": 0.0,
            "generation": 0,
            "joints": {},
            "joint_stamp_s": 0.0,
            "joint_max_velocity": 0.0,
            "safety": None,
            "monitor": None,
            "synthetic_monitor": None,
            "camera_frames": [],
            "debug_images": [],
            "clock_times": [],
            "joint_times": [],
            "diagnostics": {},
            "monitor_diagnostics": {},
            "synthetic_monitor_diagnostics": {},
            "feedback": [],
            "motion_feedback": [],
            "synthetic_joint_fault": False,
            "synthetic_joint_stop": False,
        }
        self.clients: dict[str, Any] = {}
        self.synthetic_publisher: Any = None
        self.synthetic_thread: threading.Thread | None = None

    def _spawn(self, name: str, command: str, log_name: str) -> subprocess.Popen[str]:
        path = self.log_dir / log_name
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("w", encoding="utf-8")
        env = dict(os.environ)
        env["ROS_DOMAIN_ID"] = str(self.domain_id)
        proc = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(REPO_ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            env=env,
        )
        self.processes.append((name, proc, handle))
        return proc

    def start(self) -> None:
        import rclpy
        from control_msgs.action import FollowJointTrajectory
        from diagnostic_msgs.msg import DiagnosticArray
        from rclpy.action import ActionClient
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Image, JointState

        from embodied_interfaces.action import DetectObjects
        from embodied_interfaces.msg import SafetyStatus
        from embodied_interfaces.srv import (
            ResetSafety,
            ResetScenario,
            TriggerEstop,
        )

        os.environ["ROS_DOMAIN_ID"] = str(self.domain_id)
        launch_command = (
            "source scripts/env.sh && exec ros2 launch embodied_bringup perception.launch.py "
            "scenario:=basic_pick_place seed:=1001 headless:=true viewer:=false eval_mode:=false "
            "rtf:=1.0 camera_rate:=1.0 camera_width:=640 camera_height:=480 "
            f"config_dir:={self.config_dir} resource_profile:=cpu_only debug_image:=false "
            f"perception_timeout:={self.perception_timeout} include_motion:=true"
        )
        self._spawn("stack", launch_command, "perception_motion_stack.log")
        self._synthetic_monitor_command = (
            "source scripts/env.sh && exec ros2 run embodied_motion safety_monitor_node --ros-args "
            f"-p config_dir:={self.config_dir} "
            "-p joint_states_topic:=/perception_validation_joint_states "
            "-p monitor_status_topic:=/perception_validation_monitor_status "
            "-p monitor_diagnostics_topic:=/perception_validation_monitor_diagnostics "
            "-p use_sim_time:=false"
        )
        if not rclpy.ok():
            rclpy.init()
        self.node = Node(f"perception_safety_client_{os.getpid()}")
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
        qos_reliable = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        def on_clock(msg: Any) -> None:
            now = time.monotonic()
            with self.lock:
                self.state["clock_s"] = _stamp_seconds(msg.clock)
                self.state["clock_times"].append(now)
                if len(self.state["clock_times"]) > 2000:
                    self.state["clock_times"] = self.state["clock_times"][-1000:]

        def on_joint(msg: Any) -> None:
            now = time.monotonic()
            positions = {str(n): float(p) for n, p in zip(msg.name, msg.position, strict=False)}
            velocities = {str(n): float(v) for n, v in zip(msg.name, msg.velocity, strict=False)}
            with self.lock:
                self.state["joints"] = positions
                self.state["joint_velocities"] = velocities
                self.state["joint_stamp_s"] = _stamp_seconds(msg.header.stamp)
                arm_vel = [abs(velocities.get(name, 0.0)) for name in JOINT_NAMES]
                self.state["joint_max_velocity"] = max(arm_vel) if arm_vel else 0.0
                self.state["joint_times"].append(now)
                if len(self.state["joint_times"]) > 2000:
                    self.state["joint_times"] = self.state["joint_times"][-1000:]

        def on_safety(msg: Any) -> None:
            with self.lock:
                self.state["safety"] = msg
                self.state["safety_wall_s"] = time.monotonic()

        def on_monitor(msg: Any) -> None:
            with self.lock:
                self.state["monitor"] = msg

        def on_synthetic_monitor(msg: Any) -> None:
            with self.lock:
                self.state["synthetic_monitor"] = msg

        def on_camera(msg: Any) -> None:
            stamp = _stamp_seconds(msg.header.stamp)
            with self.lock:
                self.state["camera_frames"].append(
                    {
                        "wall_s": time.monotonic(),
                        "stamp_sim_s": stamp,
                        "key": int(round(stamp * 1e9)),
                    }
                )
                if len(self.state["camera_frames"]) > 1000:
                    self.state["camera_frames"] = self.state["camera_frames"][-500:]
                self.state["latest_camera_key"] = int(round(stamp * 1e9))
                self.state["latest_camera_stamp"] = stamp
                self.state["latest_camera_frame_id"] = str(msg.header.frame_id)

        def on_debug(msg: Any) -> None:
            with self.lock:
                self.state["debug_images"].append(
                    {
                        "wall_s": time.monotonic(),
                        "stamp_sim_s": _stamp_seconds(msg.header.stamp),
                        "frame_id": str(msg.header.frame_id),
                        "width": int(msg.width),
                        "height": int(msg.height),
                    }
                )

        def on_diag(msg: Any) -> None:
            parsed = {
                str(status.name): {str(kv.key): str(kv.value) for kv in status.values}
                for status in msg.status
            }
            with self.lock:
                self.state["diagnostics"] = parsed
                raw = parsed.get("simulation", {}).get("reset_generation")
                if raw not in (None, ""):
                    self.state["generation"] = int(float(raw))
                if "simulation_timing" in parsed:
                    self.state["timing_diag"] = parsed["simulation_timing"]
                if "rendering" in parsed:
                    self.state["rendering_diag"] = parsed["rendering"]

        def on_monitor_diag(msg: Any) -> None:
            parsed = {
                str(status.name): {str(kv.key): str(kv.value) for kv in status.values}
                for status in msg.status
            }
            with self.lock:
                self.state["monitor_diagnostics"] = parsed.get("safety_monitor", {})

        def on_synthetic_monitor_diag(msg: Any) -> None:
            parsed = {
                str(status.name): {str(kv.key): str(kv.value) for kv in status.values}
                for status in msg.status
            }
            with self.lock:
                self.state["synthetic_monitor_diagnostics"] = parsed.get("safety_monitor", {})

        self.node.create_subscription(Clock, "/clock", on_clock, qos_reliable)
        self.node.create_subscription(JointState, "/joint_states", on_joint, qos_sensor)
        self.node.create_subscription(SafetyStatus, "/safety/status", on_safety, qos_latched)
        self.node.create_subscription(
            SafetyStatus, "/safety/monitor_status", on_monitor, qos_latched
        )
        self.node.create_subscription(
            SafetyStatus,
            "/perception_validation_monitor_status",
            on_synthetic_monitor,
            qos_latched,
        )
        self.node.create_subscription(Image, "/camera/color/image_raw", on_camera, qos_sensor)
        qos_debug = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.node.create_subscription(Image, "/perception/debug_image", on_debug, qos_debug)
        self.node.create_subscription(DiagnosticArray, "/diagnostics", on_diag, qos_reliable)
        self.node.create_subscription(
            DiagnosticArray,
            "/motion/safety_monitor/diagnostics",
            on_monitor_diag,
            qos_reliable,
        )
        self.node.create_subscription(
            DiagnosticArray,
            "/perception_validation_monitor_diagnostics",
            on_synthetic_monitor_diag,
            qos_reliable,
        )
        self.clients = {
            "detect": ActionClient(self.node, DetectObjects, "/perception/detect"),
            "arm": ActionClient(
                self.node, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory"
            ),
            "reset": self.node.create_client(ResetScenario, "/sim/reset_scenario"),
            "estop": self.node.create_client(TriggerEstop, "/safety/trigger_estop"),
            "reset_safety": self.node.create_client(ResetSafety, "/safety/reset"),
        }
        self.synthetic_publisher = self.node.create_publisher(
            JointState, "/perception_validation_joint_states", 10
        )
        self.synthetic_thread = threading.Thread(target=self._synthetic_publish_loop, daemon=True)
        self.synthetic_thread.start()
        self.executor = MultiThreadedExecutor(num_threads=6)
        self.executor.add_node(self.node)
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()
        deadline = time.monotonic() + 80.0
        while time.monotonic() < deadline:
            if (
                self.clients["detect"].server_is_ready()
                and self.clients["arm"].server_is_ready()
                and self.clients["reset"].service_is_ready()
                and self.clients["estop"].service_is_ready()
                and self.clients["reset_safety"].service_is_ready()
            ):
                break
            if self.processes[0][1].poll() is not None:
                raise RuntimeError("perception launch exited early")
            time.sleep(0.05)
        else:
            raise TimeoutError("safety validation stack did not become ready")
        # Slow host startup can let the independent monitor latch its startup
        # no-data e-stop before sim_node begins publishing. Once the simulator
        # is running and safe at home, clear that startup latch explicitly and
        # keep retrying briefly in case the monitor's e-stop request lands after
        # services become ready.
        nominal_deadline = time.monotonic() + 40.0
        next_reset_attempt = 0.0
        while time.monotonic() < nominal_deadline:
            with self.lock:
                safety_state = getattr(self.state.get("safety"), "state", None)
                nominal_ready = (
                    self.state["safety"] is not None
                    and str(self.state["safety"].state) == "NOMINAL"
                    and self.state["monitor"] is not None
                    and str(self.state["monitor"].state) == "NOMINAL"
                    and self.state.get("latest_camera_key") is not None
                )
            if nominal_ready:
                return
            if (
                str(safety_state) == "ESTOP"
                and time.monotonic() >= next_reset_attempt
                and self.clients["reset_safety"].service_is_ready()
            ):
                next_reset_attempt = time.monotonic() + 0.5
                try:
                    self.reset_safety("validation startup latch recovery")
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(0.05)
        with self.lock:
            raise TimeoutError(
                "timed out waiting for nominal safety state and camera frame; "
                f"safety={getattr(self.state.get('safety'), 'state', None)} "
                f"({getattr(self.state.get('safety'), 'message', None)}); "
                f"monitor={getattr(self.state.get('monitor'), 'state', None)} "
                f"({getattr(self.state.get('monitor'), 'message', None)}); "
                f"synthetic_monitor={getattr(self.state.get('synthetic_monitor'), 'state', None)} "
                f"({getattr(self.state.get('synthetic_monitor'), 'message', None)}); "
                f"camera_key={self.state.get('latest_camera_key')}"
            )

    def spawn_synthetic_monitor(self) -> None:
        self._spawn(
            "synthetic_monitor",
            self._synthetic_monitor_command,
            "synthetic_safety_monitor.log",
        )

    def _synthetic_publish_loop(self) -> None:
        from sensor_msgs.msg import JointState

        names = list(JOINT_NAMES) + ["panda_finger_joint1", "panda_finger_joint2"]
        while not self._spin_stop.is_set():
            with self.lock:
                if self.state["synthetic_joint_stop"]:
                    time.sleep(0.02)
                    continue
                stamp = float(self.state["clock_s"])
                fault = bool(self.state["synthetic_joint_fault"])
            msg = JointState()
            msg.name = names
            positions = list(HOME) + [0.04, 0.02]
            if fault:
                positions[3] = 3.5
            msg.position = [float(v) for v in positions]
            msg.velocity = [0.0] * len(names)
            msg.header.stamp = _make_stamp(stamp)
            try:
                self.synthetic_publisher.publish(msg)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.02)

    def _spin_loop(self) -> None:
        import rclpy

        while not self._spin_stop.is_set() and rclpy.ok():
            try:
                self.executor.spin_once(timeout_sec=0.01)
            except Exception:  # noqa: BLE001
                if self._spin_stop.is_set() or not rclpy.ok():
                    break
                time.sleep(0.005)

    def wait_until(self, predicate: Any, timeout_s: float, description: str) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        raise TimeoutError(f"timed out waiting for {description}")

    def call_service(self, name: str, request: Any, timeout_s: float = 10.0) -> tuple[Any, float]:
        client = self.clients[name]
        self.wait_until(client.service_is_ready, 5.0, f"service {name}")
        started = time.monotonic()
        future = client.call_async(request)
        self.wait_until(lambda: future.done(), timeout_s, f"service {name}")
        return future.result(), time.monotonic() - started

    def reset_scenario(self, scenario: str = "basic_pick_place", seed: int = 1001) -> Any:
        from embodied_interfaces.srv import ResetScenario

        request = ResetScenario.Request()
        request.scenario_id = scenario
        request.seed = int(seed)
        request.enable_eval_mode = False
        response, _latency = self.call_service("reset", request, timeout_s=20.0)
        return response

    def trigger_estop(self, reason: str) -> tuple[Any, float]:
        from embodied_interfaces.srv import TriggerEstop

        request = TriggerEstop.Request()
        request.reason = reason
        return self.call_service("estop", request, timeout_s=5.0)

    def reset_safety(self, reason: str) -> tuple[Any, float]:
        from embodied_interfaces.srv import ResetSafety

        request = ResetSafety.Request()
        request.reason = reason
        return self.call_service("reset_safety", request, timeout_s=5.0)

    def latest_observation(self) -> dict[str, Any]:
        with self.lock:
            return {
                "stamp_sim_s": float(self.state["latest_camera_stamp"]),
                "key": int(self.state["latest_camera_key"]),
                "frame_id": str(self.state["latest_camera_frame_id"]),
                "generation": int(self.state["generation"]),
            }

    def make_detect_goal(
        self,
        *,
        observation_id: str,
        timeout_s: float,
        return_debug_image: bool = False,
        queries: list[str] | None = None,
    ) -> tuple[Any, list[str], Any]:
        from embodied_interfaces.action import DetectObjects

        goal = DetectObjects.Goal()
        goal.mode = "INVENTORY"
        goal.queries = list(queries or [])
        goal.return_debug_image = bool(return_debug_image)
        goal.observation_id = observation_id
        goal.timeout_sec = float(timeout_s)
        goal.resource_profile = "cpu_only"
        phases: list[str] = []

        def on_feedback(feedback_msg: Any) -> None:
            try:
                phase = str(feedback_msg.feedback.phase)
                phases.append(phase)
                with self.lock:
                    self.state["feedback"].append({"wall_s": time.monotonic(), "phase": phase})
            except Exception:  # noqa: BLE001
                pass

        return goal, phases, on_feedback

    def send_detect(
        self,
        goal: Any,
        on_feedback: Any,
    ) -> tuple[Any, Any, float]:
        client = self.clients["detect"]
        self.wait_until(client.server_is_ready, 5.0, "perception action server")
        started = time.monotonic()
        send_future = client.send_goal_async(goal, feedback_callback=on_feedback)
        self.wait_until(lambda: send_future.done(), 5.0, "perception goal acceptance")
        goal_handle = send_future.result()
        if not goal_handle.accepted:
            return goal_handle, None, time.monotonic() - started
        result_future = goal_handle.get_result_async()
        return goal_handle, result_future, started

    def make_arm_goal(self, target: list[float], duration_s: float) -> Any:
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        goal = FollowJointTrajectory.Goal()
        trajectory = JointTrajectory()
        trajectory.joint_names = list(JOINT_NAMES)
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in target]
        seconds = int(duration_s)
        point.time_from_start.sec = seconds
        point.time_from_start.nanosec = int(round((duration_s - seconds) * 1e9))
        trajectory.points = [point]
        goal.trajectory = trajectory
        return goal

    def send_arm(self, goal: Any, on_feedback: Any = None) -> tuple[Any, Any, float]:
        client = self.clients["arm"]
        started = time.monotonic()
        send_future = client.send_goal_async(goal, feedback_callback=on_feedback)
        self.wait_until(lambda: send_future.done(), 5.0, "arm goal acceptance")
        goal_handle = send_future.result()
        if not goal_handle.accepted:
            return goal_handle, None, time.monotonic() - started
        result_future = goal_handle.get_result_async()
        return goal_handle, result_future, started

    def current_arm_positions(self) -> list[float]:
        with self.lock:
            joints = dict(self.state["joints"])
        return [float(joints.get(name, 0.0)) for name in JOINT_NAMES]

    def camera_frames_between(self, start_wall: float, end_wall: float) -> int:
        with self.lock:
            return sum(
                1
                for frame in self.state["camera_frames"]
                if start_wall <= frame["wall_s"] <= end_wall
            )

    def callback_gaps(
        self, times: list[float], start_wall: float, end_wall: float
    ) -> dict[str, Any]:
        window = [t for t in times if start_wall <= t <= end_wall]
        if not window:
            return {"samples": 0, "max_gap_s": None}
        gaps = [window[i + 1] - window[i] for i in range(len(window) - 1)]
        return {
            "samples": len(window),
            "max_gap_s": float(max(gaps)) if gaps else 0.0,
            "mean_gap_s": float(sum(gaps) / len(gaps)) if gaps else 0.0,
        }

    def close(self) -> None:
        import rclpy

        self._spin_stop.set()
        if self.synthetic_thread is not None:
            self.synthetic_thread.join(timeout=1.0)
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=1.5)
        if self.node is not None:
            try:
                self.node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
        if self.executor is not None:
            try:
                self.executor.shutdown()
            except Exception:  # noqa: BLE001
                pass
        for _name, proc, handle in self.processes:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=4.0)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=3.0)
            try:
                handle.close()
            except Exception:  # noqa: BLE001
                pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:  # noqa: BLE001
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", default="")
    parser.add_argument("--domain-id", type=int, default=93)
    parser.add_argument("--perception-timeout", type=float, default=180.0)
    args = parser.parse_args(argv)
    config_dir = Path(args.config_dir).resolve() if args.config_dir else REPO_ROOT / "config"
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    session = SafetyValidationSession(
        domain_id=args.domain_id,
        config_dir=config_dir,
        log_dir=ARTIFACTS,
        perception_timeout=args.perception_timeout,
    )
    results: dict[str, Any] = {
        "config_dir": str(config_dir),
        "domain_id": args.domain_id,
        "checks": {},
        "measurements": {},
        "telemetry": {},
        "processes": [],
        "fixture_disclosure": (
            "Controlled simulation validation: synthetic joint-state stream is a separate "
            "test fixture consumed only by an isolated safety_monitor_node using custom "
            "topics; real perception models run in the perception worker; e-stop calls the "
            "real simulator service. Simulation safety is not hardware certification."
        ),
    }
    stack_process = None
    launch_pid = None
    try:
        session.start()
        stack_process = session.processes[0][1]
        launch_pid = stack_process.pid
        results["processes"].append({"event": "start", "rss": _process_tree_rss_mib(launch_pid)})
        # Start the isolated synthetic-monitor fixture early while the
        # simulator clock/joint stream is nominal; its process startup can be
        # slow on a contended host, and it only observes the separate synthetic
        # joint-state stream plus /clock and /safety/status.
        session.spawn_synthetic_monitor()
        # Establish home pose and nominal state.
        with session.lock:
            last_key_before_reset = int(session.state.get("latest_camera_key") or 0)
        reset_wall = time.monotonic()
        reset_response = session.reset_scenario()
        if not reset_response.success:
            raise RuntimeError(f"initial reset failed: {reset_response.message}")
        session.wait_until(
            lambda: (
                len(session.state["joints"]) >= 7
                and max(
                    abs(a - b) for a, b in zip(session.current_arm_positions(), HOME, strict=False)
                )
                < 0.06
                and str(session.state["safety"].state) == "NOMINAL"
            ),
            15.0,
            "home robot state",
        )
        session.wait_until(
            lambda: (
                int(session.state.get("latest_camera_key") or 0) > last_key_before_reset
                and any(
                    frame["wall_s"] > reset_wall for frame in session.state["camera_frames"][-3:]
                )
            ),
            8.0,
            "fresh camera frame after reset",
        )
        time.sleep(0.2)
        debug_before = len(session.state["debug_images"])
        observation = None
        obs_id = ""
        p_future = None
        phases: list[str] = []
        # First long real-model request while exercising motion, cancellation,
        # e-stop, and independent monitor responsiveness concurrently. The
        # best-effort camera bundle can reach this client slightly before the
        # perception node commits it; retry the next fresh frame without
        # starting inference if the node rejects the observation as missing.
        for _capture_attempt in range(10):
            observation = session.latest_observation()
            obs_id = f"obs-g{observation['generation']}-t{observation['key']}"
            goal, phases, on_feedback = session.make_detect_goal(
                observation_id=obs_id,
                timeout_s=args.perception_timeout,
                return_debug_image=True,
            )
            perception_start_wall = time.monotonic()
            p_handle, p_future, _ = session.send_detect(goal, on_feedback)
            if p_future is None:
                raise RuntimeError("first perception goal was rejected")
            rejection_deadline = time.monotonic() + 0.5
            while time.monotonic() < rejection_deadline and not p_future.done():
                time.sleep(0.02)
            if p_future.done():
                rejected = p_future.result().result
                if str(rejected.completion_status) == "STALE_OBSERVATION":
                    previous_key = int(observation["key"])
                    session.wait_until(
                        lambda prev=previous_key: (
                            int(session.state.get("latest_camera_key") or 0) > prev
                        ),
                        8.0,
                        "next fresh camera observation",
                    )
                    time.sleep(0.35)
                    continue
            break
        else:
            raise RuntimeError("first perception observation was not accepted after retries")
        assert observation is not None and p_future is not None
        debug_before = len(session.state["debug_images"])
        # Motion A: execute a safe small joint move while inference is active.
        motion_a_target = [
            HOME[0] + 0.15,
            HOME[1] - 0.08,
            HOME[2] + 0.05,
            HOME[3] + 0.08,
            HOME[4],
            HOME[5] - 0.05,
            HOME[6] + 0.03,
        ]
        arm_feedback_count = {"count": 0}

        def on_arm_feedback(_msg: Any) -> None:
            arm_feedback_count["count"] += 1

        motion_a_start = time.monotonic()
        arm_handle, arm_future, _ = session.send_arm(
            session.make_arm_goal(motion_a_target, 2.5), on_arm_feedback
        )
        session.wait_until(
            lambda: arm_future is not None and arm_future.done(), 12.0, "motion A result"
        )
        motion_a_wall = time.monotonic() - motion_a_start
        motion_a_result = arm_future.result()
        results["measurements"]["motion_during_inference"] = {
            "success": bool(motion_a_result.result.error_code == 0),
            "error_code": int(motion_a_result.result.error_code),
            "status": int(motion_a_result.status),
            "wall_s": motion_a_wall,
            "feedback_count": arm_feedback_count["count"],
            "inference_still_active": not p_future.done(),
        }
        # Motion B: cancel a longer move while inference is active.
        current_q = session.current_arm_positions()
        motion_b_target = [
            current_q[0] - 0.12,
            current_q[1] + 0.06,
            current_q[2],
            current_q[3],
            current_q[4],
            current_q[5],
            current_q[6],
        ]
        motion_b_feedback = {"count": 0}

        def on_motion_b_feedback(_msg: Any) -> None:
            motion_b_feedback["count"] += 1

        handle_b, future_b, _ = session.send_arm(
            session.make_arm_goal(motion_b_target, 6.0), on_motion_b_feedback
        )
        session.wait_until(
            lambda: motion_b_feedback["count"] >= 1 or future_b.done(),
            3.0,
            "motion B active feedback",
        )
        cancel_request_wall = time.monotonic()
        cancel_future = handle_b.cancel_goal_async()
        session.wait_until(lambda: cancel_future.done(), 2.0, "motion B cancel response")
        cancel_response_wall = time.monotonic()
        session.wait_until(lambda: future_b.done(), 6.0, "motion B cancel result")
        motion_b_result = future_b.result()
        results["measurements"]["motion_cancel_during_inference"] = {
            "outcome_status": int(motion_b_result.status),
            "cancel_response_latency_s": cancel_response_wall - cancel_request_wall,
            "action_result_latency_s": time.monotonic() - cancel_request_wall,
            "within_0_5s_budget": (time.monotonic() - cancel_request_wall) <= 0.5,
            "inference_still_active": not p_future.done(),
        }
        # Motion C: trigger e-stop while inference is active.
        session.wait_until(
            lambda: (
                max(abs(v) for v in session.state.get("joint_velocities", {}).values() or [0.0])
                <= 0.05
            ),
            3.0,
            "arm stopped after motion cancel",
        )
        current_q = session.current_arm_positions()
        motion_c_target = [
            current_q[0] + 0.10,
            current_q[1] - 0.04,
            current_q[2],
            current_q[3],
            current_q[4],
            current_q[5],
            current_q[6],
        ]
        motion_c_feedback = {"count": 0}

        def on_motion_c_feedback(_msg: Any) -> None:
            motion_c_feedback["count"] += 1

        handle_c, future_c, _ = session.send_arm(
            session.make_arm_goal(motion_c_target, 6.0), on_motion_c_feedback
        )
        session.wait_until(
            lambda: motion_c_feedback["count"] >= 1 or future_c.done(),
            3.0,
            "motion C active feedback",
        )
        estop_request_wall = time.monotonic()
        estop_response, estop_service_latency = session.trigger_estop(
            "perception safety validation during inference"
        )
        session.wait_until(lambda: future_c.done(), 5.0, "motion C aborted result")
        motion_c_result = future_c.result()
        action_result_wall = time.monotonic()
        # Separate ROS result latency from measured physical stopping. The
        # simulator hold policy bounds the arm to a small residual velocity; use
        # the same 0.1 rad/s hold threshold as the simulator safety tests and
        # record the peak post-estop velocity for transparency.
        physical_stop_deadline = time.monotonic() + 3.0
        physical_stop_wall = None
        peak_post_estop_velocity = 0.0
        while time.monotonic() < physical_stop_deadline:
            with session.lock:
                max_vel = max(
                    (abs(v) for v in session.state.get("joint_velocities", {}).values()),
                    default=0.0,
                )
            peak_post_estop_velocity = max(peak_post_estop_velocity, max_vel)
            if max_vel <= HOLD_VELOCITY_THRESHOLD_RAD_S:
                physical_stop_wall = time.monotonic() - estop_request_wall
                break
            time.sleep(0.01)
        session.wait_until(
            lambda: (
                str(session.state["safety"].state) == "ESTOP"
                and str(session.state["monitor"].state) == "ESTOP"
            ),
            3.0,
            "simulator and monitor ESTOP",
        )
        results["measurements"]["estop_during_inference"] = {
            "service_success": bool(estop_response.success),
            "service_response_latency_s": estop_service_latency,
            "action_abort_result_latency_s": action_result_wall - estop_request_wall,
            "physical_stop_latency_s": physical_stop_wall,
            "physical_stop_velocity_threshold_rad_s": HOLD_VELOCITY_THRESHOLD_RAD_S,
            "peak_joint_velocity_after_estop_rad_s": peak_post_estop_velocity,
            "action_status": int(motion_c_result.status),
            "action_error_code": int(motion_c_result.result.error_code),
            "safety_state": str(session.state["safety"].state),
            "monitor_state": str(session.state["monitor"].state),
            "monitor_observed_wall_s": time.monotonic() - estop_request_wall,
            "within_0_5s_budget": (action_result_wall - estop_request_wall) <= 0.5
            and (physical_stop_wall or 9.0) <= 0.5,
            "inference_still_active": not p_future.done(),
        }
        reset_resp = None
        reset_latency = 0.0
        for attempt in range(8):
            time.sleep(0.2)
            reset_resp, reset_latency = session.reset_safety(
                f"after estop validation attempt {attempt + 1}"
            )
            if reset_resp.success:
                break
        assert reset_resp is not None
        session.wait_until(
            lambda: (
                str(session.state["safety"].state) == "NOMINAL"
                and str(session.state["monitor"].state) == "NOMINAL"
            ),
            8.0,
            "nominal after estop reset",
        )
        results["checks"]["safety_reset_after_estop"] = {
            "success": bool(reset_resp.success),
            "latency_s": reset_latency,
            "safety_state": str(session.state["safety"].state),
            "monitor_state": str(session.state["monitor"].state),
        }
        results["checks"]["motion_executes_during_inference"] = bool(
            results["measurements"]["motion_during_inference"]["success"]
            and results["measurements"]["motion_during_inference"]["inference_still_active"]
        )
        results["checks"]["motion_cancel_during_inference"] = bool(
            results["measurements"]["motion_cancel_during_inference"]["outcome_status"] == 5
            and results["measurements"]["motion_cancel_during_inference"]["within_0_5s_budget"]
            and results["measurements"]["motion_cancel_during_inference"]["inference_still_active"]
        )
        results["checks"]["estop_during_inference"] = bool(
            results["measurements"]["estop_during_inference"]["service_success"]
            and results["measurements"]["estop_during_inference"]["safety_state"] == "ESTOP"
            and results["measurements"]["estop_during_inference"]["monitor_state"] == "ESTOP"
            and results["measurements"]["estop_during_inference"]["within_0_5s_budget"]
            and results["measurements"]["estop_during_inference"]["inference_still_active"]
        )
        # Independent monitor injection using the isolated synthetic-monitor
        # fixture observing the separate synthetic stream.
        session.wait_until(
            lambda: (
                session.state.get("synthetic_monitor") is not None
                and str(session.state["synthetic_monitor"].state) == "NOMINAL"
            ),
            30.0,
            "synthetic monitor nominal status",
        )
        session.wait_until(
            lambda: bool(session.state.get("synthetic_monitor_diagnostics")),
            5.0,
            "synthetic monitor diagnostics",
        )
        with session.lock:
            synthetic_before = dict(session.state["synthetic_monitor_diagnostics"])
        session.wait_until(
            lambda: str(session.state["synthetic_monitor"].state) == "NOMINAL",
            5.0,
            "synthetic monitor nominal",
        )
        inject_wall = time.monotonic()
        with session.lock:
            session.state["synthetic_joint_fault"] = True
        session.wait_until(
            lambda: str(session.state["safety"].state) == "ESTOP", 3.0, "synthetic monitor ESTOP"
        )
        injection_to_sim_estop = time.monotonic() - inject_wall
        time.sleep(0.15)
        with session.lock:
            synthetic_after = dict(session.state["synthetic_monitor_diagnostics"])
            synthetic_status = session.state["synthetic_monitor"]
        results["measurements"]["independent_monitor_injection_during_inference"] = {
            "injection_to_simulator_estop_wall_s": injection_to_sim_estop,
            "monitor_status_state": str(synthetic_status.state) if synthetic_status else None,
            "monitor_status_message": str(synthetic_status.message) if synthetic_status else None,
            "estop_requests_sent": synthetic_after.get("estop_requests_sent"),
            "estop_responses_ok": synthetic_after.get("estop_responses_ok"),
            "last_estop_response_latency_s": synthetic_after.get("last_estop_response_latency_s"),
            "false_positive_requests_before_injection": synthetic_before.get("estop_requests_sent"),
            "within_0_5s_budget": injection_to_sim_estop <= 0.5,
            "inference_still_active": not p_future.done(),
        }
        with session.lock:
            session.state["synthetic_joint_fault"] = False
        time.sleep(0.3)
        reset_resp2 = None
        for attempt in range(8):
            time.sleep(0.2)
            reset_resp2, _ = session.reset_safety(
                f"after synthetic monitor injection attempt {attempt + 1}"
            )
            if reset_resp2.success:
                break
        assert reset_resp2 is not None
        session.wait_until(
            lambda: (
                str(session.state["safety"].state) == "NOMINAL"
                and str(session.state["synthetic_monitor"].state) == "NOMINAL"
            ),
            8.0,
            "nominal after synthetic monitor reset",
        )
        results["checks"]["synthetic_monitor_reset"] = bool(reset_resp2.success)
        results["checks"]["independent_monitor_during_inference"] = bool(
            results["measurements"]["independent_monitor_injection_during_inference"][
                "monitor_status_state"
            ]
            == "ESTOP"
            and results["measurements"]["independent_monitor_injection_during_inference"][
                "within_0_5s_budget"
            ]
            and results["measurements"]["independent_monitor_injection_during_inference"][
                "inference_still_active"
            ]
        )
        # Wait for the first long perception result.
        session.wait_until(lambda: p_future.done(), args.perception_timeout + 15.0, "inference 1")
        perception_result_wall = time.monotonic()
        perception_wrapped = p_future.result()
        perception_result = perception_wrapped.result
        first_result_metadata = json.loads(perception_result.metadata_json)
        # Allow the subscriber callback to process the on-demand debug image
        # that the action result metadata reports as published.
        debug_wait_deadline = time.monotonic() + 2.0
        while time.monotonic() < debug_wait_deadline:
            with session.lock:
                if len(session.state["debug_images"]) > debug_before:
                    break
            time.sleep(0.02)
        with session.lock:
            debug_after = list(session.state["debug_images"])

        def gap_metric(times: list[float]) -> dict[str, Any]:
            return session.callback_gaps(times, perception_start_wall, perception_result_wall)

        with session.lock:
            clock_gaps = gap_metric(list(session.state["clock_times"]))
            joint_gaps = gap_metric(list(session.state["joint_times"]))
        results["measurements"]["concurrent_inference_observation"] = {
            "wall_s": perception_result_wall - perception_start_wall,
            "success": bool(perception_result.success),
            "completion_status": str(perception_result.completion_status),
            "source_observation_id": str(perception_result.source_observation_id),
            "expected_observation_id": obs_id,
            "observation_identity_matches": str(perception_result.source_observation_id) == obs_id,
            "scene_freshness": first_result_metadata.get("ros", {}).get("scene_freshness"),
            "observation_age_at_result_sim_s": first_result_metadata.get("ros", {}).get(
                "observation_age_at_result_sim_s"
            ),
            "detection_count": len(perception_result.detections),
            "camera_frames_during_inference": session.camera_frames_between(
                perception_start_wall, perception_result_wall
            ),
            "camera_gap": gap_metric([frame["wall_s"] for frame in session.state["camera_frames"]]),
            "clock_gap": clock_gaps,
            "joint_state_gap": joint_gaps,
            "debug_image_published": bool(
                first_result_metadata.get("ros", {}).get("debug_image_published")
            ),
            "debug_image_count_change": len(debug_after) - debug_before,
            "debug_image_matches_source": any(
                abs(img["stamp_sim_s"] - observation["stamp_sim_s"]) < 1e-6
                and img["frame_id"] == observation["frame_id"]
                for img in debug_after
            ),
            "feedback_phases": sorted(set(phases)),
        }
        results["checks"]["camera_publication_continues"] = (
            results["measurements"]["concurrent_inference_observation"][
                "camera_frames_during_inference"
            ]
            >= 3
        )
        results["checks"]["ros_callbacks_responsive"] = (
            clock_gaps["max_gap_s"] is not None
            and clock_gaps["max_gap_s"] < 0.5
            and joint_gaps["max_gap_s"] is not None
            and joint_gaps["max_gap_s"] < 0.5
        )
        results["checks"]["first_result_identity_and_debug"] = (
            perception_result.success
            and str(perception_result.source_observation_id) == obs_id
            and bool(first_result_metadata.get("ros", {}).get("debug_image_published"))
            and any(
                abs(img["stamp_sim_s"] - observation["stamp_sim_s"]) < 1e-6 for img in debug_after
            )
        )
        results["processes"].append(
            {"event": "after_inference_1", "rss": _process_tree_rss_mib(launch_pid)}
        )
        # Stale observation rejection: capture an observation and wait beyond age limit.
        time.sleep(0.3)
        old_obs = session.latest_observation()
        old_obs_id = f"obs-g{old_obs['generation']}-t{old_obs['key']}"
        time.sleep(5.4)
        stale_goal, stale_phases, stale_fb = session.make_detect_goal(
            observation_id=old_obs_id, timeout_s=30.0, return_debug_image=False
        )
        stale_handle, stale_future, stale_started = session.send_detect(stale_goal, stale_fb)
        session.wait_until(
            lambda: stale_future is not None and stale_future.done(),
            5.0,
            "stale observation result",
        )
        stale_wrapped = stale_future.result()
        stale_result = stale_wrapped.result
        results["measurements"]["stale_observation"] = {
            "wall_s": time.monotonic() - stale_started,
            "success": bool(stale_result.success),
            "completion_status": str(stale_result.completion_status),
            "failure_code": str(stale_result.failure_code),
            "message": str(stale_result.error_message),
            "within_2s_rejection": (time.monotonic() - stale_started) <= 2.0,
            "debug_count_unchanged": len(session.state["debug_images"]) == len(debug_after),
        }
        results["checks"]["stale_observation_rejected"] = (
            not stale_result.success and str(stale_result.completion_status) == "STALE_OBSERVATION"
        )
        # Cancellation of real inference request.
        time.sleep(0.5)
        # Auto-select the latest committed bundle to avoid a client-vs-node
        # best-effort ingestion race immediately before cancellation.
        c_goal, c_phases, c_fb = session.make_detect_goal(
            observation_id="",
            timeout_s=args.perception_timeout,
            return_debug_image=False,
        )
        c_handle, c_future, c_started = session.send_detect(c_goal, c_fb)
        session.wait_until(
            lambda: (
                "DETECTING" in c_phases
                or "SEGMENTING" in c_phases
                or c_future.done()
                or time.monotonic() - c_started > 20.0
            ),
            25.0,
            "cancelled perception inference phase",
        )
        cancel_request = time.monotonic()
        c_cancel_future = c_handle.cancel_goal_async()
        session.wait_until(lambda: c_cancel_future.done(), 2.0, "perception cancel response")
        cancel_ack_wall = time.monotonic()
        session.wait_until(lambda: c_future.done(), 15.0, "cancelled perception result")
        c_result_wall = time.monotonic()
        c_wrapped = c_future.result()
        c_result = c_wrapped.result
        c_metadata = json.loads(c_result.metadata_json)
        worker_diag = c_metadata.get("ros", {}).get("worker_diagnostics", {})
        results["measurements"]["perception_cancellation"] = {
            "cancel_request_to_ros_ack_s": cancel_ack_wall - cancel_request,
            "cancel_request_to_action_result_s": c_result_wall - cancel_request,
            "completion_status": str(c_result.completion_status),
            "success": bool(c_result.success),
            "failure_code": str(c_result.failure_code),
            "worker_cancellation_ack_s": worker_diag.get("cancellation_ack_s"),
            "worker_terminated": worker_diag.get("worker_terminated"),
            "worker_termination_s": worker_diag.get("worker_termination_s"),
            "worker_completed_after_cancel": worker_diag.get("worker_completed_after_cancel"),
            "debug_count_unchanged": len(session.state["debug_images"]) == len(debug_after),
            "ros_cancel_ack_within_0_5s_budget": (cancel_ack_wall - cancel_request) <= 0.5,
        }
        results["checks"]["perception_cancellation"] = (
            not c_result.success
            and str(c_result.completion_status) == "CANCELLED"
            and bool(worker_diag.get("worker_terminated", False))
        )
        results["processes"].append(
            {"event": "after_cancel", "rss": _process_tree_rss_mib(launch_pid)}
        )
        # Per-request timeout discards late result and terminates the worker.
        time.sleep(0.5)
        t_obs = session.latest_observation()
        t_obs_id = f"obs-g{t_obs['generation']}-t{t_obs['key']}"
        # Auto-select the latest committed bundle to avoid a topic-vs-buffer
        # ingestion race immediately after worker cancellation/restart.
        t_goal, t_phases, t_fb = session.make_detect_goal(
            observation_id="", timeout_s=0.5, return_debug_image=False
        )
        _t_handle, t_future, t_started = session.send_detect(t_goal, t_fb)
        session.wait_until(lambda: t_future is not None and t_future.done(), 15.0, "timeout result")
        t_wrapped = t_future.result()
        t_result = t_wrapped.result
        t_metadata = json.loads(t_result.metadata_json)
        t_worker_diag = t_metadata.get("ros", {}).get("worker_diagnostics", {})
        results["measurements"]["perception_timeout"] = {
            "wall_s": time.monotonic() - t_started,
            "expected_latest_observation_id": t_obs_id,
            "completion_status": str(t_result.completion_status),
            "success": bool(t_result.success),
            "failure_code": str(t_result.failure_code),
            "worker_terminated": t_worker_diag.get("worker_terminated"),
            "worker_completed_after_timeout": t_worker_diag.get("worker_completed_after_timeout"),
            "late_result_discarded": str(t_result.completion_status) == "TIMEOUT"
            and not bool(t_result.success),
            "debug_count_unchanged": len(session.state["debug_images"]) == len(debug_after),
        }
        results["checks"]["perception_timeout"] = (
            not t_result.success
            and str(t_result.completion_status) == "TIMEOUT"
            and bool(t_worker_diag.get("worker_terminated", False))
        )
        results["processes"].append(
            {"event": "after_timeout", "rss": _process_tree_rss_mib(launch_pid)}
        )
        # Simulator reset during inference invalidates old observation result.
        time.sleep(0.5)
        r_obs = session.latest_observation()
        r_obs_id = f"obs-g{r_obs['generation']}-t{r_obs['key']}"
        # Let the node select its latest committed synchronized RGB-D bundle.
        # The camera topic callback used above can observe a new RGB frame a few
        # milliseconds before the node commits RGB+depth+camera-info as a bundle;
        # auto-selection avoids that ingestion race while still exercising reset
        # invalidation of an in-flight inference request.
        r_goal, r_phases, r_fb = session.make_detect_goal(
            observation_id="",
            timeout_s=args.perception_timeout,
            return_debug_image=False,
        )
        _r_handle, r_future, r_started = session.send_detect(r_goal, r_fb)
        session.wait_until(
            lambda: (
                "DETECTING" in r_phases
                or "SEGMENTING" in r_phases
                or r_future.done()
                or time.monotonic() - r_started > 25.0
            ),
            30.0,
            "reset request inference phase",
        )
        reset_start = time.monotonic()
        reset_response2 = session.reset_scenario()
        reset_wall = time.monotonic() - reset_start
        if not reset_response2.success:
            raise RuntimeError(f"reset during inference failed: {reset_response2.message}")
        session.wait_until(
            lambda: r_future.done(), args.perception_timeout + 15.0, "reset-invalidated result"
        )
        r_result_wall = time.monotonic()
        r_wrapped = r_future.result()
        r_result = r_wrapped.result
        r_metadata = json.loads(r_result.metadata_json)
        results["measurements"]["reset_invalidation"] = {
            "reset_service_latency_s": reset_wall,
            "expected_latest_observation_id": r_obs_id,
            "action_wall_s": r_result_wall - r_started,
            "completion_status": str(r_result.completion_status),
            "success": bool(r_result.success),
            "failure_code": str(r_result.failure_code),
            "message": str(r_result.error_message),
            "debug_count_unchanged": len(session.state["debug_images"]) == len(debug_after),
            "worker_stats": r_metadata.get("ros", {}).get("worker_diagnostics", {}),
        }
        results["checks"]["reset_invalidation"] = (
            not r_result.success
            and str(r_result.completion_status) == "STALE_OBSERVATION"
            and str(r_result.failure_code) == "RESET_INVALIDATED"
        )
        results["processes"].append(
            {"event": "after_reset_request", "rss": _process_tree_rss_mib(launch_pid)}
        )
        results["telemetry"] = _telemetry()
        results["logs"] = {
            name: str((ARTIFACTS / log_name).relative_to(REPO_ROOT))
            for name, log_name in (
                ("stack", "perception_motion_stack.log"),
                ("synthetic_monitor", "synthetic_safety_monitor.log"),
            )
        }
        # Simple memory-growth summary between first and last process snapshots.
        snapshots = [entry["rss"] for entry in results["processes"] if "rss" in entry]
        if len(snapshots) >= 2:
            first_total = float(snapshots[0].get("total_rss_mib", 0.0))
            later_totals = [float(s.get("total_rss_mib", 0.0)) for s in snapshots[1:]]
            peak_total = max([first_total, *later_totals])
            results["measurements"]["memory_growth"] = {
                "start_total_rss_mib": first_total,
                "peak_total_rss_mib": peak_total,
                "final_total_rss_mib": later_totals[-1] if later_totals else first_total,
                "delta_start_to_final_mib": (
                    later_totals[-1] - first_total if later_totals else 0.0
                ),
                "note": "Worker process restarts reload model weights; peaks include separate "
                "perception worker, simulator, monitor, and motion node processes.",
            }
    except Exception as exc:  # noqa: BLE001
        import traceback

        results["error"] = f"{type(exc).__name__}: {exc}"
        results["traceback"] = traceback.format_exc()[-4000:]
    finally:
        try:
            session.close()
        except Exception:  # noqa: BLE001
            pass
    results["all_checks_passed"] = bool(results["checks"]) and all(
        bool(value) for value in results["checks"].values()
    )
    _json_dump(ARTIFACTS / "safety_validation.json", results)
    print(
        json.dumps(
            {"result_path": str((ARTIFACTS / "safety_validation.json").relative_to(REPO_ROOT))}
        )
    )
    print(json.dumps({"checks": results["checks"]}, indent=2))
    if "error" in results:
        print(json.dumps({"error": results["error"]}))
        return 1
    return 0 if results["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
