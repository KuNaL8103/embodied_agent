#!/usr/bin/env python3
"""Resumable live ROS 2 validation for scene understanding and motion integration.

Launches the real simulation, pinned local perception models, scene_node, motion
services, and safety monitor (eval_mode=false) and evaluates fresh live
observations on 20 development scenes. Supports bounded batches, per-case
resumption, preserved failed attempts, genuine tracking sequences, and resource
measurements.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "scripts/validation",
    "src/embodied_scene",
    "src/embodied_perception",
    "src/embodied_eval",
    "src/embodied_sim",
    "src/embodied_motion",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("ROS_DOMAIN_ID", "82")

ARTIFACTS = REPO_ROOT / "artifacts/scene_understanding"
LIVE_DIR = ARTIFACTS / "live"
TRACKING_DIR = ARTIFACTS / "tracking"
LIVE_SEEDS = [
    1011,
    1015,
    1019,  # basic_pick_place
    1012,
    1016,
    1020,  # sorting
    1013,
    1017,
    1022,  # cluttered_scene
    1014,
    1018,
    1023,  # object_library_showcase
    1049,
    1056,  # spatial_placement
    1050,
    1058,  # stacking
    1052,
    1059,  # pushing
    1054,
    1060,  # obstacle_scene
]
HOLD_OUT_MIN = 9001
HOLD_OUT_MAX = 9100
MOTION_GOAL_DELTAS = [
    [0.25, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-0.25, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.15, -0.10, 0.10, -0.05, 0.0, 0.10, 0.10],
    [0.20, 0.0, 0.0, 0.10, 0.10, 0.0, 0.0],
    [-0.20, 0.10, 0.10, 0.0, 0.0, 0.10, -0.10],
    [0.10, -0.10, 0.0, 0.0, 0.10, 0.0, 0.0],
    [0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
]


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical_hash(payload: Any) -> str:
    import hashlib

    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _telemetry() -> dict[str, Any]:
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = None
    mem_available = None
    mem_total = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "MemAvailable:":
                mem_available = float(parts[1]) / 1024.0
            elif len(parts) >= 2 and parts[0] == "MemTotal:":
                mem_total = float(parts[1]) / 1024.0
    except OSError:
        pass
    gpu_temp = None
    gpu_used = None
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                gpu_temp = float(parts[0])
                gpu_used = float(parts[1])
        except Exception:  # noqa: BLE001
            pass
    rss_mib = None
    try:
        import psutil

        rss_mib = float(psutil.Process().memory_info().rss / (1024.0 * 1024.0))
    except Exception:  # noqa: BLE001
        pass
    return {
        "wall_time_unix": time.time(),
        "load_average": {"1m": load1, "5m": load5, "15m": load15},
        "mem_total_mib": mem_total,
        "mem_available_mib": mem_available,
        "gpu_temp_c": gpu_temp,
        "gpu_memory_used_mib": gpu_used,
        "cpu_thermal_telemetry": "unavailable_in_wsl2",
        "runner_rss_mib": rss_mib,
    }


def build_live_manifest() -> dict[str, Any]:
    perception_manifest = _json_load(
        REPO_ROOT / "artifacts/perception/manifest/final_manifest.json"
    )
    scenario_for_seed = {
        int(case["seed"]): str(case["scenario"]) for case in perception_manifest["cases"]
    }
    cases = []
    for seed in LIVE_SEEDS:
        if not (1001 <= seed <= 1060):
            raise RuntimeError(f"live seed {seed} is not a development seed")
        if HOLD_OUT_MIN <= seed <= HOLD_OUT_MAX:
            raise RuntimeError(f"held-out seed {seed} must not be used")
        if seed not in scenario_for_seed:
            raise RuntimeError(f"seed {seed} missing from frozen development manifest")
        cases.append(
            {
                "scene_index": len(cases),
                "seed": int(seed),
                "scenario": scenario_for_seed[seed],
                "split": "live_development",
            }
        )
    payload = {
        "protocol_version": 1,
        "split": "live_development",
        "held_out_seeds_excluded": True,
        "held_out_range": [HOLD_OUT_MIN, HOLD_OUT_MAX],
        "seed_count": len(cases),
        "seeds": [case["seed"] for case in cases],
        "cases": cases,
        "execution_policy": {
            "eval_mode": False,
            "camera_rate_hz": 1.0,
            "resolution": [640, 480],
            "resource_profile": "cpu_only",
            "fresh_observation_per_case": True,
            "recorded_observation_reuse_in_live": False,
            "motion_goal_deltas_rad": MOTION_GOAL_DELTAS,
        },
    }
    payload["manifest_hash"] = _canonical_hash(payload)
    return payload


def _summarize_latency(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None, "min": None}
    array = np.asarray(values, dtype=float)
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
        "min": float(array.min()),
    }


class StackProcess:
    def __init__(
        self,
        *,
        scenario: str,
        seed: int,
        log_path: Path,
    ) -> None:
        self.scenario = scenario
        self.seed = int(seed)
        self.log_path = log_path
        self.process: subprocess.Popen[str] | None = None
        self.log_handle: Any = None
        self._peak_tree_rss_mib = 0.0

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = self.log_path.open("w", encoding="utf-8")
        command = (
            "source scripts/env.sh && exec ros2 launch embodied_bringup scene.launch.py "
            f"scenario:={self.scenario} seed:={self.seed} headless:=true viewer:=false "
            "eval_mode:=false rtf:=1.0 camera_rate:=1.0 camera_width:=640 camera_height:=480 "
            "resource_profile:=cpu_only debug_image:=false perception_timeout:=300.0 "
            "scene_timeout:=300.0 observation_wait_timeout:=25.0 "
            "include_motion:=true include_scene:=true rviz:=false"
        )
        env = dict(os.environ)
        env["ROS_DOMAIN_ID"] = os.environ.get("ROS_DOMAIN_ID", "82")
        self.process = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

    def sample_tree_rss_mib(self) -> float:
        if self.process is None:
            return 0.0
        try:
            import psutil

            parent = psutil.Process(self.process.pid)
            rss = parent.memory_info().rss
            for child in parent.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except Exception:  # noqa: BLE001
                    pass
            value = float(rss / (1024.0 * 1024.0))
            self._peak_tree_rss_mib = max(self._peak_tree_rss_mib, value)
            return value
        except Exception:  # noqa: BLE001
            return 0.0

    @property
    def peak_tree_rss_mib(self) -> float:
        return float(self._peak_tree_rss_mib)

    def stop(self) -> int | None:
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(os.getpgid(self.process.pid), signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self.process.wait(timeout=3.0)
        return_code = self.process.returncode if self.process is not None else None
        if self.log_handle is not None:
            self.log_handle.close()
        return return_code


class LiveValidationClient:
    """Synchronous ROS 2 client with callback counters for one live stack."""

    def __init__(self, stack: StackProcess) -> None:
        import rclpy
        from rclpy.node import Node

        self.stack = stack
        if not rclpy.ok():
            rclpy.init()
            self._initialized = True
        else:
            self._initialized = False
        self._counter = int(time.time() * 1000) % 100000
        self.node = Node(f"scene_live_validation_client_{self._counter}")
        self._safety_event_log: list[dict[str, Any]] = []
        self._safety_log_last_signature: tuple[Any, ...] | None = None
        self._monitor_log_last_signature: tuple[Any, ...] | None = None
        self._setup()
        self._stage_active = False
        self._stage_last: dict[str, float] = {}
        self._stage_counts: dict[str, int] = {}
        self._stage_max_gaps: dict[str, float] = {}
        self._last_joint_positions: list[float] | None = None
        self._last_joint_stamp_s = 0.0
        self._last_clock_s = 0.0
        self._diag_values: dict[str, str] = {}
        self._diag_status_values: dict[str, dict[str, str]] = {}
        self._safety_state = ""
        self._monitor_state = ""
        self._reset_generation_diag: int | None = None
        self._camera_frame_count = 0
        self._safety_status_messages = 0
        self._monitor_status_messages = 0

    def _setup(self) -> None:
        from diagnostic_msgs.msg import DiagnosticArray
        from rclpy.action import ActionClient
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Image, JointState

        from embodied_interfaces.action import UpdateScene
        from embodied_interfaces.msg import SafetyStatus
        from embodied_interfaces.srv import (
            PlanJointPath,
            ResetSafety,
            ResetScenario,
            TriggerEstop,
            UpdatePlanningScene,
        )

        self._UpdateScene = UpdateScene
        self._ResetScenario = ResetScenario
        self._UpdatePlanningScene = UpdatePlanningScene
        self._PlanJointPath = PlanJointPath
        self._TriggerEstop = TriggerEstop
        self._ResetSafety = ResetSafety
        from control_msgs.action import FollowJointTrajectory

        self._FollowJointTrajectory = FollowJointTrajectory
        self._services = {
            "reset_scenario": self.node.create_client(ResetScenario, "/sim/reset_scenario"),
            "update_scene": self.node.create_client(
                UpdatePlanningScene, "/motion/update_planning_scene"
            ),
            "plan_path": self.node.create_client(PlanJointPath, "/motion/plan_joint_path"),
            "trigger_estop": self.node.create_client(TriggerEstop, "/safety/trigger_estop"),
            "reset_safety": self.node.create_client(ResetSafety, "/safety/reset"),
        }
        self.scene_update_client = ActionClient(self.node, UpdateScene, "/scene/update")
        self.arm_client = ActionClient(
            self.node, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory"
        )
        joint_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=50,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        camera_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        reliable_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.node.create_subscription(JointState, "/joint_states", self._on_joint, joint_qos)
        self.node.create_subscription(Clock, "/clock", self._on_clock, reliable_qos)
        self.node.create_subscription(
            DiagnosticArray, "/diagnostics", self._on_diagnostics, reliable_qos
        )
        self.node.create_subscription(Image, "/camera/color/image_raw", self._on_image, camera_qos)
        safety_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.node.create_subscription(
            SafetyStatus, "/safety/status", self._on_safety_status, safety_qos
        )
        self.node.create_subscription(
            SafetyStatus, "/safety/monitor_status", self._on_monitor_status, safety_qos
        )
        self._monitor_diag_values: dict[str, str] = {}
        self.node.create_subscription(
            DiagnosticArray,
            "/motion/safety_monitor/diagnostics",
            self._on_monitor_diagnostics,
            reliable_qos,
        )

    # ------------------------------------------------------------- callbacks
    def _mark(self, stream: str) -> None:
        now = time.monotonic()
        if self._stage_active:
            self._stage_counts[stream] = self._stage_counts.get(stream, 0) + 1
            if stream in self._stage_last:
                gap = now - self._stage_last[stream]
                self._stage_max_gaps[stream] = max(self._stage_max_gaps.get(stream, 0.0), gap)
            self._stage_last[stream] = now

    def start_stage_monitor(self) -> None:
        now = time.monotonic()
        self._stage_active = True
        self._stage_last = {
            stream: now for stream in ("clock", "joint", "camera", "diagnostics", "safety")
        }
        self._stage_counts = {
            stream: 0 for stream in ("clock", "joint", "camera", "diagnostics", "safety")
        }
        self._stage_max_gaps = {
            stream: 0.0 for stream in ("clock", "joint", "camera", "diagnostics", "safety")
        }

    def stop_stage_monitor(self) -> dict[str, Any]:
        self._stage_active = False
        return {
            "message_counts": dict(self._stage_counts),
            "max_inter_message_gap_s": dict(self._stage_max_gaps),
        }

    def _on_joint(self, message: Any) -> None:
        self._mark("joint")
        names = {
            str(name): float(value)
            for name, value in zip(message.name, message.position, strict=False)
        }
        arm_names = [f"panda_joint{i}" for i in range(1, 8)]
        if all(name in names for name in arm_names):
            self._last_joint_positions = [names[name] for name in arm_names]
            self._last_joint_stamp_s = (
                float(message.header.stamp.sec) + float(message.header.stamp.nanosec) * 1e-9
            )

    def _on_clock(self, message: Any) -> None:
        self._mark("clock")
        self._last_clock_s = float(message.clock.sec) + float(message.clock.nanosec) * 1e-9

    def _on_image(self, _message: Any) -> None:
        self._mark("camera")
        self._camera_frame_count += 1

    def _on_diagnostics(self, message: Any) -> None:
        self._mark("diagnostics")
        for status in message.status:
            name = str(status.name)
            values = {str(kv.key): str(kv.value) for kv in status.values}
            self._diag_status_values[name] = values
            self._diag_values.update(values)
            if name == "simulation":
                raw = values.get("reset_generation")
                if raw is not None and raw != "":
                    try:
                        self._reset_generation_diag = int(float(raw))
                    except ValueError:
                        pass

    def _on_safety_status(self, message: Any) -> None:
        self._mark("safety")
        self._safety_status_messages += 1
        state = str(message.state)
        signature = (
            state,
            bool(message.estop_engaged),
            tuple(str(v) for v in message.active_faults),
            str(message.message),
        )
        if signature != self._safety_log_last_signature:
            self._safety_log_last_signature = signature
            if len(self._safety_event_log) < 200:
                self._safety_event_log.append(
                    {
                        "source": "sim_safety_status",
                        "monotonic_s": time.monotonic(),
                        "state": state,
                        "estop_engaged": bool(message.estop_engaged),
                        "active_faults": list(signature[2]),
                        "message": signature[3],
                    }
                )
        self._safety_state = state

    def _on_monitor_status(self, message: Any) -> None:
        self._mark("safety")
        self._monitor_status_messages += 1
        state = str(message.state)
        signature = (
            state,
            bool(message.estop_engaged),
            tuple(str(v) for v in message.active_faults),
            str(message.message),
        )
        if signature != self._monitor_log_last_signature:
            self._monitor_log_last_signature = signature
            if len(self._safety_event_log) < 200:
                self._safety_event_log.append(
                    {
                        "source": "safety_monitor_status",
                        "monotonic_s": time.monotonic(),
                        "state": state,
                        "estop_engaged": bool(message.estop_engaged),
                        "active_faults": list(signature[2]),
                        "message": signature[3],
                    }
                )
        self._monitor_state = state

    def _on_monitor_diagnostics(self, message: Any) -> None:
        for status in message.status:
            if str(status.name) == "safety_monitor":
                self._monitor_diag_values = {str(kv.key): str(kv.value) for kv in status.values}

    # ------------------------------------------------------------- utilities
    def spin_once(self, timeout_s: float = 0.02) -> None:
        import rclpy

        rclpy.spin_once(self.node, timeout_sec=timeout_s)

    def wait_until(self, predicate: Any, timeout_s: float, description: str) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            self.spin_once(0.01)
            if predicate():
                return
            if self.stack.process is not None and self.stack.process.poll() is not None:
                raise RuntimeError(
                    f"stack exited early ({self.stack.process.returncode}); see {self.stack.log_path}"
                )
        raise TimeoutError(f"timed out waiting for {description}")

    def wait_ready(self, timeout_s: float = 90.0) -> None:
        self.wait_until(
            lambda: (
                self.scene_update_client.server_is_ready()
                and self.arm_client.server_is_ready()
                and all(client.service_is_ready() for client in self._services.values())
                and self._last_joint_positions is not None
                and self._camera_frame_count >= 1
                and self._reset_generation_diag is not None
            ),
            timeout_s,
            "live scene/motion/simulation stack readiness",
        )

    def call_service(self, name: str, request: Any, timeout_s: float = 20.0) -> Any:
        client = self._services[name]
        future = client.call_async(request)
        self.wait_until(lambda: future.done(), timeout_s, f"service {name}")
        return future.result()

    def wait_action_result(self, result_future: Any, timeout_s: float) -> Any:
        self.wait_until(lambda: result_future.done(), timeout_s, "action result")
        return result_future.result()

    def latest_arm_joints(self) -> list[float]:
        if self._last_joint_positions is None:
            raise RuntimeError("no joint state received")
        return list(self._last_joint_positions)

    def diag_snapshot(self) -> dict[str, Any]:
        return {
            "reset_generation": self._reset_generation_diag,
            "simulation": dict(self._diag_status_values.get("simulation", {})),
            "safety": dict(self._diag_status_values.get("safety", {})),
            "controllers": dict(self._diag_status_values.get("controllers", {})),
            "rendering": dict(self._diag_status_values.get("rendering", {})),
            "safety_status_state": self._safety_state,
            "monitor_status_state": self._monitor_state,
            "monitor_diagnostics": dict(self._monitor_diag_values),
            "safety_status_messages": int(self._safety_status_messages),
            "monitor_status_messages": int(self._monitor_status_messages),
        }

    def destroy(self) -> None:
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if self._initialized:
            import rclpy

            if rclpy.ok():
                rclpy.shutdown()


def _unintended_contacts(diag: dict[str, Any]) -> tuple[int, dict[str, int]]:
    raw_counts = str(diag.get("safety", {}).get("contact_counts", "{}"))
    try:
        counts = ast.literal_eval(raw_counts)
        if not isinstance(counts, dict):
            counts = {}
    except Exception:  # noqa: BLE001
        counts = {}
    parsed = {str(k): int(v) for k, v in counts.items()}
    unintended_keys = (
        "robot_object_contact",
        "robot_table_contact",
        "robot_static_environment_contact",
        "robot_self_contact",
    )
    unintended = sum(parsed.get(key, 0) for key in unintended_keys)
    faults = str(diag.get("safety", {}).get("contact_faults", "")).strip()
    if faults and faults not in ("set()", "[]", "", "None"):
        unintended += 1
    return int(unintended), parsed


def _reset_scenario(client: LiveValidationClient, scenario: str, seed: int) -> dict[str, Any]:
    previous_generation = client._reset_generation_diag
    previous_frames = client._camera_frame_count
    request = client._ResetScenario.Request()
    request.scenario_id = scenario
    request.seed = int(seed)
    request.enable_eval_mode = False
    started = time.monotonic()
    response = client.call_service("reset_scenario", request, timeout_s=25.0)
    latency = time.monotonic() - started
    if not response.success:
        raise RuntimeError(f"scenario reset failed: {response.message}")
    if previous_generation is None:
        client.wait_until(
            lambda: client._reset_generation_diag is not None,
            5.0,
            "reset generation diagnostics",
        )
    else:
        client.wait_until(
            lambda: (
                client._reset_generation_diag is not None
                and client._reset_generation_diag > previous_generation
            ),
            10.0,
            "reset generation increment diagnostics",
        )
    client.wait_until(
        lambda: client._camera_frame_count > previous_frames,
        10.0,
        "post-reset camera frame",
    )
    time.sleep(0.15)
    safety_recovery = _ensure_safety_nominal(client, reason=f"scenario_reset_{scenario}_{seed}")
    return {
        "success": True,
        "message": str(response.message),
        "latency_s": float(latency),
        "generation": int(client._reset_generation_diag or 0),
        "scenario_safety_state_at_reset": (
            str(response.message).split("safety_state=")[-1].strip()
            if "safety_state=" in str(response.message)
            else None
        ),
        "safety_recovery": safety_recovery,
    }


def _safety_state_snapshot(client: LiveValidationClient) -> dict[str, Any]:
    for _ in range(10):
        client.spin_once(0.01)
    simulation = client._diag_status_values.get("simulation", {})
    safety = client._diag_status_values.get("safety", {})
    return {
        "safety_state": str(safety.get("safety_state", "") or client._safety_state),
        "estop_engaged": str(safety.get("estop_engaged", "")).lower() == "true",
        "active_faults": str(safety.get("active_faults", "")),
        "safety_status_state": str(client._safety_state),
        "monitor_status_state": str(client._monitor_state),
        "monitor_diagnostics": dict(client._monitor_diag_values),
        "simulation_state": str(simulation.get("simulation_state", "")),
        "reset_generation": client._reset_generation_diag,
    }


def _ensure_safety_nominal(
    client: LiveValidationClient, *, reason: str, require_stopped: bool = True
) -> dict[str, Any]:
    """Reset an intentionally latched e-stop between independent test stages.

    The independent monitor may legitimately e-stop when long CPU-only model
    inference starves simulator wall-clock streams. Live validation records the
    event and explicitly clears the simulator latch before executing a motion
    case, just as an operator would after verifying the robot is stopped.
    """

    before = _safety_state_snapshot(client)
    needs_reset = (
        before["safety_state"] in ("ESTOP", "FAULT", "DEGRADED")
        or before["estop_engaged"]
        or before["safety_status_state"] == "ESTOP"
        or before["monitor_status_state"] in ("ESTOP", "FAULT")
    )
    record: dict[str, Any] = {
        "reason": reason,
        "before": before,
        "reset_attempted": False,
        "reset_success": False,
        "attempts": 0,
        "messages": [],
        "latency_s": 0.0,
    }
    if not needs_reset:
        record["after"] = before
        return record
    started = time.monotonic()
    attempts = 0
    while time.monotonic() - started < 12.0:
        attempts += 1
        current = _safety_state_snapshot(client)
        if (
            current["safety_state"] == "NOMINAL"
            and current["safety_status_state"] == "NOMINAL"
            and current["monitor_status_state"] in ("NOMINAL", "WARNING")
        ):
            record["reset_success"] = True
            break
        if current["safety_state"] in ("ESTOP", "FAULT", "DEGRADED") or current["estop_engaged"]:
            if require_stopped:
                # Let the simulator settle after an e-stop stop before reset.
                for _ in range(5):
                    client.spin_once(0.02)
            request = client._ResetSafety.Request()
            request.reason = f"live validation stage recovery ({reason})"
            try:
                response = client.call_service("reset_safety", request, timeout_s=5.0)
                record["reset_attempted"] = True
                record["messages"].append(
                    {"success": bool(response.success), "message": str(response.message)}
                )
            except Exception as exc:  # noqa: BLE001
                record["messages"].append(
                    {"success": False, "message": f"{type(exc).__name__}: {exc}"}
                )
            # Give the monitor time to observe the authoritative NOMINAL state
            # and release its own latch before checking again.
            settle_deadline = time.monotonic() + 1.0
            while time.monotonic() < settle_deadline:
                client.spin_once(0.02)
                if client._safety_state == "NOMINAL" and client._monitor_state in (
                    "NOMINAL",
                    "WARNING",
                ):
                    break
        else:
            for _ in range(5):
                client.spin_once(0.02)
    record["attempts"] = attempts
    record["latency_s"] = float(time.monotonic() - started)
    after = _safety_state_snapshot(client)
    record["after"] = after
    if after["safety_state"] != "NOMINAL" or after["safety_status_state"] == "ESTOP":
        record["reset_success"] = False
        raise RuntimeError(
            f"safety recovery failed for {reason}: "
            f"before={before['safety_state']}/{before['monitor_status_state']} "
            f"after={after['safety_state']}/{after['safety_status_state']}/"
            f"{after['monitor_status_state']} monitor={after['monitor_diagnostics']}"
        )
    record["reset_success"] = bool(record["reset_attempted"])
    return record


def _run_live_case(
    client: LiveValidationClient,
    case: dict[str, Any],
    *,
    attempt_index: int,
    robot_joint_limits: np.ndarray,
) -> dict[str, Any]:
    seed = int(case["seed"])
    scenario = str(case["scenario"])
    record: dict[str, Any] = {
        "status": "failed",
        "seed": seed,
        "scenario": scenario,
        "mode": "live_ros",
        "attempt": attempt_index,
        "started_unix": time.time(),
        "stages": {},
        "resources": {},
        "telemetry_start": _telemetry(),
    }
    stage_start = time.monotonic()
    try:
        record["stages"]["reset"] = _reset_scenario(client, scenario, seed)
        record["runtime_boundary"] = {
            "privileged_services_present": sorted(
                name
                for name, _ in client.node.get_service_names_and_types()
                if "/sim_eval" in name or "/eval/" in name
            ),
            "privileged_topics_present": sorted(
                name
                for name, _ in client.node.get_topic_names_and_types()
                if "/sim_eval" in name or "/eval/" in name
            ),
        }
        # -------------------------------------------------------- scene update
        client.start_stage_monitor()
        goal = client._UpdateScene.Goal()
        goal.reason = f"live_validation_seed_{seed}"
        goal.force_refresh = True
        send_future = client.scene_update_client.send_goal_async(goal)
        client.wait_until(
            lambda send_future=send_future: send_future.done(), 10.0, "scene goal acceptance"
        )
        handle = send_future.result()
        if handle is None or not handle.accepted:
            raise RuntimeError("scene update goal rejected")
        result_future = handle.get_result_async()
        scene_started = time.monotonic()
        wrapped = client.wait_action_result(result_future, timeout_s=420.0)
        scene_wall = time.monotonic() - scene_started
        responsiveness = client.stop_stage_monitor()
        result = wrapped.result
        metadata = {}
        try:
            metadata = json.loads(result.metadata_json) if result.metadata_json else {}
        except json.JSONDecodeError:
            metadata = {}
        graph_payload: dict[str, Any] = {}
        if result.graph_json:
            try:
                graph_payload = json.loads(result.graph_json)
            except json.JSONDecodeError:
                graph_payload = {}
        graph_metadata = graph_payload.get("metadata", {})
        record["stages"]["scene_update"] = {
            "success": bool(result.success),
            "completion_status": str(result.completion_status),
            "failure_code": str(result.failure_code),
            "error_message": str(result.error_message),
            "wall_latency_s": float(scene_wall),
            "observation_id": graph_metadata.get("observation_id", ""),
            "observation_timestamp_s": graph_metadata.get("observation_timestamp_s"),
            "observation_age_sim_s": graph_metadata.get("observation_age_sim_s"),
            "observation_age_wall_s": graph_metadata.get("observation_age_wall_s"),
            "freshness_state": graph_metadata.get("scene_freshness"),
            "planning_usable": bool(graph_metadata.get("planning_usable", False)),
            "scene_quality": graph_metadata.get("scene_quality"),
            "processing_status": graph_metadata.get("processing_status"),
            "source_mode": graph_metadata.get("source_mode"),
            "scene_version": graph_metadata.get("scene_version"),
            "reset_generation": graph_metadata.get("reset_generation"),
            "object_count": len(graph_payload.get("objects", [])),
            "semantic_object_count": sum(
                1
                for node in graph_payload.get("objects", [])
                if node.get("node_kind") == "semantic_object"
            ),
            "unknown_obstacle_count": sum(
                1
                for node in graph_payload.get("objects", [])
                if node.get("node_kind") == "unknown_obstacle"
            ),
            "relation_count": len(graph_payload.get("relations", [])),
            "stage_timings_s": graph_metadata.get("stage_timings_s", {}),
            "warnings": graph_metadata.get("warnings", []),
            "request_metadata": metadata,
            "responsiveness": responsiveness,
        }
        record["graph_json"] = result.graph_json
        record["stages"]["get_graph"] = {}
        try:
            from embodied_interfaces.srv import GetSceneGraph

            graph_client = client.node.create_client(GetSceneGraph, "/scene/get_graph")
            client.wait_until(lambda: graph_client.service_is_ready(), 5.0, "get_graph service")
            request = GetSceneGraph.Request()
            request.request_id = f"live-{seed}-{attempt_index}"
            request.require_planning_usable = True
            future = graph_client.call_async(request)
            client.wait_until(lambda: future.done(), 5.0, "get_graph response")
            response = future.result()
            record["stages"]["get_graph"] = {
                "available": bool(response.available),
                "planning_usable": bool(response.planning_usable),
                "freshness_state": str(response.freshness_state),
                "scene_version": int(response.scene_version),
                "reset_generation": int(response.reset_generation),
                "message": str(response.message),
            }
            client.node.destroy_client(graph_client)
        except Exception as exc:  # noqa: BLE001
            record["stages"]["get_graph"] = {"error": f"{type(exc).__name__}: {exc}"}
        if not result.success or not graph_metadata.get("planning_usable", False):
            record["failure_stage"] = "scene_update"
            record["status"] = "failed"
            return record
        if not result.collision_scene_json:
            record["failure_stage"] = "scene_update"
            record["error"] = "scene update returned no collision scene payload"
            return record
        # Long CPU inference can legitimately trip the independent monitor's
        # wall-clock stale-stream safety latch; recover explicitly and record it
        # before moving the arm, while keeping the scene freshness result intact.
        record["stages"]["pre_motion_safety_recovery"] = _ensure_safety_nominal(
            client, reason=f"pre_motion_seed_{seed}"
        )
        # ------------------------------------------------ motion planning scene
        update_request = client._UpdatePlanningScene.Request()
        update_request.scene_graph_json = str(result.collision_scene_json)
        update_request.remove_missing = True
        update_started = time.monotonic()
        update_response = client.call_service("update_scene", update_request, timeout_s=20.0)
        record["stages"]["motion_scene_update"] = {
            "success": bool(update_response.success),
            "message": str(update_response.message),
            "scene_version": int(update_response.scene_version),
            "latency_s": float(time.monotonic() - update_started),
        }
        if not update_response.success:
            record["failure_stage"] = "motion_scene_update"
            return record
        # ------------------------------------------------------------- planning
        start_joints = client.latest_arm_joints()
        plan_attempts: list[dict[str, Any]] = []
        plan_response = None
        chosen_goal = None
        plan_latency = 0.0
        for delta in MOTION_GOAL_DELTAS:
            goal_joints = np.clip(
                np.asarray(start_joints, dtype=float) + np.asarray(delta, dtype=float),
                robot_joint_limits[:, 0] + 0.02,
                robot_joint_limits[:, 1] - 0.02,
            )
            request = client._PlanJointPath.Request()
            request.start_joint_positions = [float(v) for v in start_joints]
            request.goal_joint_positions = [float(v) for v in goal_joints]
            request.timeout_sec = 8.0
            request.frame_id = "world"
            request.use_pose_goal = False
            request.planning_backend = "rrt_connect"
            request.expected_scene_version = int(update_response.scene_version)
            started = time.monotonic()
            response = client.call_service("plan_path", request, timeout_s=20.0)
            latency = time.monotonic() - started
            plan_attempts.append(
                {
                    "delta_rad": [float(v) for v in delta],
                    "success": bool(response.success),
                    "failure_reason": str(response.failure_reason),
                    "message": str(response.message),
                    "latency_s": float(latency),
                }
            )
            if (
                response.success
                and response.timed_trajectory
                and len(response.trajectory.points) >= 2
            ):
                plan_response = response
                chosen_goal = [float(v) for v in goal_joints]
                plan_latency = latency
                break
        record["stages"]["planning"] = {
            "success": plan_response is not None,
            "chosen_goal_joint_positions": chosen_goal,
            "attempts": plan_attempts,
            "latency_s": float(plan_latency),
            "scene_version": int(plan_response.scene_version) if plan_response else None,
            "reset_generation": int(plan_response.reset_generation) if plan_response else None,
            "waypoint_count": int(plan_response.waypoint_count) if plan_response else 0,
            "path_length": float(plan_response.path_length) if plan_response else None,
            "min_sampled_clearance_m": (
                float(plan_response.min_sampled_clearance_m) if plan_response else None
            ),
            "timed_trajectory": bool(plan_response.timed_trajectory) if plan_response else False,
        }
        if plan_response is None or chosen_goal is None:
            record["failure_stage"] = "planning"
            return record
        # Stale expected_scene_version rejection.
        stale_request = client._PlanJointPath.Request()
        stale_request.start_joint_positions = [float(v) for v in start_joints]
        stale_request.goal_joint_positions = chosen_goal
        stale_request.timeout_sec = 3.0
        stale_request.frame_id = "world"
        stale_request.use_pose_goal = False
        stale_request.planning_backend = "rrt_connect"
        stale_version = (
            int(update_response.scene_version) - 1
            if int(update_response.scene_version) > 1
            else 999999
        )
        stale_request.expected_scene_version = stale_version
        stale_response = client.call_service("plan_path", stale_request, timeout_s=10.0)
        record["stages"]["stale_scene_version_rejection"] = {
            "requested_expected_scene_version": stale_version,
            "current_scene_version": int(update_response.scene_version),
            "success": bool(stale_response.success),
            "failure_reason": str(stale_response.failure_reason),
            "rejected": bool(
                not stale_response.success and stale_response.failure_reason == "SCENE_CHANGED"
            ),
        }
        # ------------------------------------------------------------ execution
        client.start_stage_monitor()
        arm_goal = client._FollowJointTrajectory.Goal()
        arm_goal.trajectory = plan_response.trajectory
        arm_goal.goal_time_tolerance.sec = 2
        arm_goal.goal_time_tolerance.nanosec = 0
        send_arm = client.arm_client.send_goal_async(arm_goal)
        client.wait_until(lambda: send_arm.done(), 5.0, "arm goal acceptance")
        arm_handle = send_arm.result()
        exec_success = False
        exec_error_code = None
        exec_error_string = ""
        exec_wall = 0.0
        if arm_handle is not None and arm_handle.accepted:
            exec_started = time.monotonic()
            try:
                wrapped_arm = client.wait_action_result(
                    arm_handle.get_result_async(), timeout_s=35.0
                )
                exec_wall = time.monotonic() - exec_started
                exec_result = wrapped_arm.result
                exec_error_code = int(exec_result.error_code)
                exec_error_string = str(exec_result.error_string)
                exec_success = exec_error_code == 0
            except Exception as exc:  # noqa: BLE001
                exec_error_string = f"{type(exc).__name__}: {exc}"
                exec_wall = time.monotonic() - exec_started
        else:
            exec_error_string = "arm goal rejected"
        time.sleep(0.4)
        for _ in range(5):
            client.spin_once(0.02)
        exec_responsiveness = client.stop_stage_monitor()
        diag_after = client.diag_snapshot()
        unintended, contact_counts = _unintended_contacts(diag_after)
        safety_state = str(diag_after.get("simulation", {}).get("safety_state", ""))
        if not safety_state:
            safety_state = str(diag_after.get("safety", {}).get("safety_state", ""))
        estop_engaged = (
            str(diag_after.get("simulation", {}).get("estop_engaged", "")).lower() == "true"
        )
        record["stages"]["execution"] = {
            "success": bool(exec_success),
            "error_code": exec_error_code,
            "error_string": exec_error_string,
            "wall_latency_s": float(exec_wall),
            "safety_state": safety_state,
            "estop_engaged": bool(estop_engaged),
            "intended_contacts_allowed": "gripper-object contact is intentional; no gripper action requested",
            "unintended_contact_count": int(unintended),
            "contact_counts": contact_counts,
            "contact_faults": str(diag_after.get("safety", {}).get("contact_faults", "")),
            "responsiveness": exec_responsiveness,
            "safety_status_state": str(diag_after.get("safety_status_state", "")),
            "monitor_status_state": str(diag_after.get("monitor_status_state", "")),
            "monitor_diagnostics": dict(diag_after.get("monitor_diagnostics", {})),
        }
        # Scene update invalidates obsolete plan (planning scene version bump).
        second_update = client.call_service("update_scene", update_request, timeout_s=20.0)
        obsolete_request = client._PlanJointPath.Request()
        obsolete_request.start_joint_positions = [float(v) for v in start_joints]
        obsolete_request.goal_joint_positions = chosen_goal
        obsolete_request.timeout_sec = 3.0
        obsolete_request.frame_id = "world"
        obsolete_request.use_pose_goal = False
        obsolete_request.planning_backend = "rrt_connect"
        obsolete_request.expected_scene_version = int(update_response.scene_version)
        obsolete_response = client.call_service("plan_path", obsolete_request, timeout_s=10.0)
        record["stages"]["scene_update_invalidates_plan"] = {
            "second_scene_update_success": bool(second_update.success),
            "prior_scene_version": int(update_response.scene_version),
            "new_scene_version": int(second_update.scene_version),
            "obsolete_plan_rejected": bool(
                not obsolete_response.success
                and obsolete_response.failure_reason == "SCENE_CHANGED"
            ),
            "obsolete_plan_failure_reason": str(obsolete_response.failure_reason),
        }
        motion_success = bool(
            exec_success and safety_state == "NOMINAL" and not estop_engaged and unintended == 0
        )
        record["stages"]["motion_run_success"] = motion_success
        record["status"] = (
            "success"
            if (
                motion_success
                and record["stages"]["stale_scene_version_rejection"]["rejected"]
                and record["stages"]["scene_update_invalidates_plan"]["obsolete_plan_rejected"]
                and record["stages"]["get_graph"].get("planning_usable", False)
                and record["runtime_boundary"]["privileged_services_present"] == []
                and record["runtime_boundary"]["privileged_topics_present"] == []
            )
            else "failed"
        )
        if record["status"] != "success":
            record["failure_stage"] = "motion_or_validation_check"
        return record
    except Exception as exc:  # noqa: BLE001
        import traceback

        record["status"] = "failed"
        record["failure_stage"] = record.get("failure_stage", "exception")
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-4000:]
        return record
    finally:
        record["case_wall_s"] = float(time.monotonic() - stage_start)
        record["telemetry_end"] = _telemetry()
        try:
            record["resources"]["stack_tree_rss_mib"] = float(client.stack.sample_tree_rss_mib())
            record["resources"]["stack_peak_tree_rss_mib"] = float(client.stack.peak_tree_rss_mib)
        except Exception:  # noqa: BLE001
            pass
        record["safety_event_log"] = list(client._safety_event_log[-80:])


def _summarize_live(manifest: dict[str, Any]) -> dict[str, Any]:
    cases_dir = LIVE_DIR / "cases"
    attempts_dir = LIVE_DIR / "attempts"
    records: list[dict[str, Any]] = []
    missing: list[int] = []
    for case in manifest["cases"]:
        path = cases_dir / f"seed_{case['seed']}.json"
        if path.is_file():
            records.append(_json_load(path))
        else:
            missing.append(int(case["seed"]))
    attempts = list(attempts_dir.glob("seed_*_attempt_*.json")) if attempts_dir.is_dir() else []
    successful = [record for record in records if record.get("status") == "success"]
    reconstruction_ok = [
        record
        for record in records
        if record.get("stages", {}).get("scene_update", {}).get("success")
        and record.get("stages", {}).get("scene_update", {}).get("planning_usable")
    ]
    motion_attempted = [
        record for record in records if "motion_scene_update" in record.get("stages", {})
    ]
    motion_success = [
        record for record in records if record.get("stages", {}).get("motion_run_success")
    ]
    scene_latencies = [
        float(record["stages"]["scene_update"]["wall_latency_s"])
        for record in records
        if "wall_latency_s" in record.get("stages", {}).get("scene_update", {})
    ]
    plan_latencies = [
        float(record["stages"]["planning"]["latency_s"])
        for record in records
        if record.get("stages", {}).get("planning", {}).get("latency_s") is not None
    ]
    exec_latencies = [
        float(record["stages"]["execution"]["wall_latency_s"])
        for record in records
        if "wall_latency_s" in record.get("stages", {}).get("execution", {})
    ]
    downstream_values: dict[str, list[float]] = {}
    for record in records:
        timings = record.get("stages", {}).get("scene_update", {}).get("stage_timings_s", {})
        for key, value in timings.items():
            downstream_values.setdefault(str(key), []).append(float(value))
    responsiveness_all = [
        record.get("stages", {}).get("scene_update", {}).get("responsiveness", {})
        for record in records
    ]
    clock_gaps = [
        float(item.get("max_inter_message_gap_s", {}).get("clock", 0.0))
        for item in responsiveness_all
    ]
    joint_gaps = [
        float(item.get("max_inter_message_gap_s", {}).get("joint", 0.0))
        for item in responsiveness_all
    ]
    camera_counts = [
        int(item.get("message_counts", {}).get("camera", 0)) for item in responsiveness_all
    ]
    return {
        "split": "live_development",
        "mode": "live_ros",
        "manifest_scene_count": manifest["seed_count"],
        "manifest_hash": manifest["manifest_hash"],
        "completed_case_count": len(records),
        "missing_case_seeds": missing,
        "successful_case_count": len(successful),
        "failed_case_count": len(records) - len(successful),
        "case_success_rate": float(len(successful) / max(1, len(records))),
        "reconstruction_success_count": len(reconstruction_ok),
        "motion_attempted_count": len(motion_attempted),
        "motion_success_count": len(motion_success),
        "motion_success_rate_among_completed": float(len(motion_success) / max(1, len(records))),
        "total_attempt_files": len(attempts),
        "scene_update_wall_latency_s": _summarize_latency(scene_latencies),
        "planning_latency_s": _summarize_latency(plan_latencies),
        "execution_wall_latency_s": _summarize_latency(exec_latencies),
        "downstream_stage_timings_s": {
            key: _summarize_latency(values) for key, values in sorted(downstream_values.items())
        },
        "responsiveness": {
            "max_clock_gap_s": _summarize_latency(clock_gaps),
            "max_joint_gap_s": _summarize_latency(joint_gaps),
            "camera_frames_per_scene_update": _summarize_latency([float(v) for v in camera_counts]),
        },
        "reused_recorded_observations": 0,
        "newly_executed_foundation_model_requests": len(
            [record for record in records if "scene_update" in record.get("stages", {})]
        ),
        "per_case": [
            {
                "seed": record["seed"],
                "scenario": record["scenario"],
                "status": record.get("status"),
                "attempt": record.get("attempt"),
                "failure_stage": record.get("failure_stage"),
                "error": record.get("error"),
                "scene_success": record.get("stages", {}).get("scene_update", {}).get("success"),
                "scene_failure_code": record.get("stages", {})
                .get("scene_update", {})
                .get("failure_code"),
                "freshness": record.get("stages", {})
                .get("scene_update", {})
                .get("freshness_state"),
                "object_count": record.get("stages", {})
                .get("scene_update", {})
                .get("object_count"),
                "unknown_count": record.get("stages", {})
                .get("scene_update", {})
                .get("unknown_obstacle_count"),
                "scene_wall_s": record.get("stages", {})
                .get("scene_update", {})
                .get("wall_latency_s"),
                "planning_success": record.get("stages", {}).get("planning", {}).get("success"),
                "execution_success": record.get("stages", {}).get("execution", {}).get("success"),
                "unintended_contacts": record.get("stages", {})
                .get("execution", {})
                .get("unintended_contact_count"),
                "motion_run_success": record.get("stages", {}).get("motion_run_success"),
                "stack_peak_tree_rss_mib": record.get("resources", {}).get(
                    "stack_peak_tree_rss_mib"
                ),
            }
            for record in sorted(records, key=lambda item: item["seed"])
        ],
    }


def _write_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    summary = _summarize_live(manifest)
    summary["generated_unix"] = time.time()
    summary["stack_peak_tree_rss_mib"] = None
    live_records = []
    for case in manifest["cases"]:
        path = LIVE_DIR / "cases" / f"seed_{case['seed']}.json"
        if path.is_file():
            live_records.append(_json_load(path))
    if live_records:
        summary["stack_peak_tree_rss_mib"] = max(
            float(record.get("resources", {}).get("stack_peak_tree_rss_mib", 0.0))
            for record in live_records
        )
    _json_dump(LIVE_DIR / "summary.json", summary)
    return summary


def _run_cases(args: argparse.Namespace, manifest: dict[str, Any]) -> int:
    from embodied_bringup.config_validation import load_yaml

    robot_cfg = load_yaml(REPO_ROOT / "config/robot.yaml")
    limits_raw = robot_cfg["robot"]["physical_limits"]["joint_position_limits_rad"]
    robot_joint_limits = np.asarray(limits_raw, dtype=float)
    cases_dir = LIVE_DIR / "cases"
    attempts_dir = LIVE_DIR / "attempts"
    logs_dir = LIVE_DIR / "logs"
    for path in (cases_dir, attempts_dir, logs_dir):
        path.mkdir(parents=True, exist_ok=True)
    pending = []
    for case in manifest["cases"]:
        seed = int(case["seed"])
        if args.case_seeds:
            wanted = {int(v) for v in args.case_seeds.split(",") if v.strip()}
            if seed not in wanted:
                continue
        record_path = cases_dir / f"seed_{seed}.json"
        if record_path.is_file() and not args.force:
            existing = _json_load(record_path)
            if existing.get("status") == "success":
                continue
            if not args.retry_failed:
                continue
        pending.append(case)
    if args.max_cases:
        pending = pending[: int(args.max_cases)]
    if not pending:
        print(json.dumps({"event": "no_pending_cases"}))
        summary = _write_summary(manifest)
        print(
            json.dumps(
                {
                    "event": "summary",
                    **{
                        k: summary[k]
                        for k in (
                            "completed_case_count",
                            "successful_case_count",
                            "failed_case_count",
                            "missing_case_seeds",
                        )
                    },
                }
            )
        )
        return 0
    first = pending[0]
    log_path = logs_dir / f"session_{int(time.time())}.log"
    stack = StackProcess(scenario=first["scenario"], seed=int(first["seed"]), log_path=log_path)
    stack.start()
    client = LiveValidationClient(stack)
    try:
        client.wait_ready(timeout_s=120.0)
        for case in pending:
            seed = int(case["seed"])
            attempt_index = 1
            while (attempts_dir / f"seed_{seed}_attempt_{attempt_index}.json").exists():
                attempt_index += 1
            print(
                json.dumps(
                    {
                        "event": "live_case_start",
                        "seed": seed,
                        "scenario": case["scenario"],
                        "attempt": attempt_index,
                    }
                ),
                flush=True,
            )
            record = _run_live_case(
                client,
                case,
                attempt_index=attempt_index,
                robot_joint_limits=robot_joint_limits,
            )
            record["manifest_hash"] = manifest["manifest_hash"]
            _json_dump(attempts_dir / f"seed_{seed}_attempt_{attempt_index}.json", record)
            _json_dump(cases_dir / f"seed_{seed}.json", record)
            print(
                json.dumps(
                    {
                        "event": "live_case_complete",
                        "seed": seed,
                        "status": record.get("status"),
                        "failure_stage": record.get("failure_stage"),
                        "scene_success": record.get("stages", {})
                        .get("scene_update", {})
                        .get("success"),
                        "freshness": record.get("stages", {})
                        .get("scene_update", {})
                        .get("freshness_state"),
                        "motion_run_success": record.get("stages", {}).get("motion_run_success"),
                        "wall_s": round(float(record.get("case_wall_s", 0.0)), 2),
                    }
                ),
                flush=True,
            )
        summary = _write_summary(manifest)
        print(
            json.dumps(
                {
                    "event": "batch_summary",
                    "completed": summary["completed_case_count"],
                    "successful": summary["successful_case_count"],
                    "failed": summary["failed_case_count"],
                    "motion_success": summary["motion_success_count"],
                    "scene_latency_mean_s": summary["scene_update_wall_latency_s"]["mean"],
                }
            )
        )
    finally:
        client.destroy()
        stack.stop()
    return 0


def _run_tracking_sequence(args: argparse.Namespace) -> int:
    TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    logs_dir = LIVE_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    scenario = "basic_pick_place"
    seed = int(args.tracking_seed)
    log_path = logs_dir / f"tracking_session_{int(time.time())}.log"
    stack = StackProcess(scenario=scenario, seed=seed, log_path=log_path)
    stack.start()
    client = LiveValidationClient(stack)
    result_payload: dict[str, Any] = {
        "mode": "genuine_live_observation_sequence",
        "scenario": scenario,
        "seed": seed,
        "eval_mode": False,
        "updates": [],
    }
    try:
        client.wait_ready(timeout_s=120.0)
        reset_info = _reset_scenario(client, scenario, seed)
        result_payload["reset"] = reset_info
        result_payload["runtime_boundary"] = {
            "privileged_services_present": sorted(
                name
                for name, _ in client.node.get_service_names_and_types()
                if "/sim_eval" in name or "/eval/" in name
            ),
            "privileged_topics_present": sorted(
                name
                for name, _ in client.node.get_topic_names_and_types()
                if "/sim_eval" in name or "/eval/" in name
            ),
        }
        safety_concurrency: dict[str, Any] = {}
        for update_index in range(3):
            client.start_stage_monitor()
            goal = client._UpdateScene.Goal()
            goal.reason = f"tracking_sequence_update_{update_index}"
            goal.force_refresh = True
            send_future = client.scene_update_client.send_goal_async(goal)
            client.wait_until(
                lambda send_future=send_future: send_future.done(), 10.0, "scene goal acceptance"
            )
            handle = send_future.result()
            future = handle.get_result_async()
            if update_index == 0:
                # Verify independent safety service responsiveness while the
                # scene perception request is in flight.
                client.wait_until(
                    lambda: (
                        len(
                            [
                                name
                                for name, _ in client.node.get_service_names_and_types()
                                if "/sim_eval" in name
                            ]
                        )
                        == 0
                    ),
                    1.0,
                    "boundary sanity",
                )
                time.sleep(2.0)
                estop_request = client._TriggerEstop.Request()
                estop_request.reason = "live_scene_safety_concurrency_check"
                started = time.monotonic()
                try:
                    estop_response = client.call_service(
                        "trigger_estop", estop_request, timeout_s=5.0
                    )
                    estop_latency = time.monotonic() - started
                    client.wait_until(
                        lambda: client._safety_state == "ESTOP", 2.0, "safety ESTOP status"
                    )
                    reset_request = client._ResetSafety.Request()
                    reset_request.reason = "clear concurrency check"
                    reset_response = client.call_service(
                        "reset_safety", reset_request, timeout_s=5.0
                    )
                    client.wait_until(
                        lambda: (
                            client._safety_state == "NOMINAL"
                            and client._monitor_state in ("NOMINAL", "WARNING")
                        ),
                        5.0,
                        "safety reset nominal after concurrency check",
                    )
                    safety_concurrency = {
                        "estop_service_success": bool(estop_response.success),
                        "estop_latency_s": float(estop_latency),
                        "safety_status_estop_observed": True,
                        "monitor_status_state": client._monitor_state,
                        "reset_service_success": bool(reset_response.success),
                        "reset_message": str(reset_response.message),
                        "scene_update_in_progress": True,
                    }
                except Exception as exc:  # noqa: BLE001
                    safety_concurrency = {
                        "error": f"{type(exc).__name__}: {exc}",
                        "scene_update_in_progress": True,
                    }
            started = time.monotonic()
            wrapped = client.wait_action_result(future, timeout_s=420.0)
            wall = time.monotonic() - started
            responsiveness = client.stop_stage_monitor()
            result = wrapped.result
            graph_payload = {}
            if result.graph_json:
                try:
                    graph_payload = json.loads(result.graph_json)
                except json.JSONDecodeError:
                    graph_payload = {}
            graph_metadata = graph_payload.get("metadata", {})
            update_record = {
                "update_index": update_index,
                "success": bool(result.success),
                "completion_status": str(result.completion_status),
                "failure_code": str(result.failure_code),
                "error_message": str(result.error_message),
                "wall_latency_s": float(wall),
                "observation_id": graph_metadata.get("observation_id"),
                "observation_timestamp_s": graph_metadata.get("observation_timestamp_s"),
                "freshness_state": graph_metadata.get("scene_freshness"),
                "planning_usable": bool(graph_metadata.get("planning_usable", False)),
                "object_count": len(graph_payload.get("objects", [])),
                "semantic_object_count": sum(
                    1
                    for node in graph_payload.get("objects", [])
                    if node.get("node_kind") == "semantic_object"
                ),
                "unknown_obstacle_count": sum(
                    1
                    for node in graph_payload.get("objects", [])
                    if node.get("node_kind") == "unknown_obstacle"
                ),
                "tracking_summary": graph_metadata.get("tracking_summary", {}),
                "objects": [
                    {
                        "object_id": node.get("object_id"),
                        "label": node.get("label"),
                        "aliases": node.get("aliases", []),
                        "position_m": node.get("position_m"),
                        "visibility_state": node.get("visibility_state"),
                        "tracking_state": node.get("tracking_state"),
                        "frame_local_detection_ids": node.get("frame_local_detection_ids", []),
                    }
                    for node in graph_payload.get("objects", [])
                ],
                "responsiveness": responsiveness,
            }
            result_payload["updates"].append(update_record)
            if not result.success:
                # Preserve the attempted sequence and stop if a fresh live update fails.
                break
            if update_index == 0:
                result_payload["safety_concurrency_check"] = safety_concurrency
        # Evaluate persistent ID stability across successful updates.
        updates = [item for item in result_payload["updates"] if item.get("success")]
        metrics: dict[str, Any] = {"successful_update_count": len(updates)}
        if len(updates) >= 2:
            first_objects = [
                obj for obj in updates[0]["objects"] if obj["label"] != "marked_region"
            ]
            stable_checks = []
            for later in updates[1:]:
                later_objects = [obj for obj in later["objects"] if obj["label"] != "marked_region"]
                for first_obj in first_objects:
                    candidates = [
                        obj
                        for obj in later_objects
                        if (
                            obj["object_id"] == first_obj["object_id"]
                            or set(obj["aliases"] or []) & set(first_obj["aliases"] or [])
                            or obj["label"] == first_obj["label"]
                        )
                    ]
                    best = None
                    for candidate in candidates:
                        distance = float(
                            np.linalg.norm(
                                np.asarray(candidate["position_m"])
                                - np.asarray(first_obj["position_m"])
                            )
                        )
                        if best is None or distance < best[0]:
                            best = (distance, candidate)
                    stable_checks.append(
                        {
                            "first_id": first_obj["object_id"],
                            "later_id": best[1]["object_id"] if best else None,
                            "position_distance_m": best[0] if best else None,
                            "same_id": bool(
                                best is not None and best[1]["object_id"] == first_obj["object_id"]
                            ),
                        }
                    )
            metrics["persistent_id_checks"] = stable_checks
            metrics["id_stability_rate"] = float(
                sum(1 for item in stable_checks if item["same_id"]) / max(1, len(stable_checks))
            )
            duplicate_counts = []
            for update in updates:
                objects = update["objects"]
                duplicates = 0
                for i in range(len(objects)):
                    for j in range(i + 1, len(objects)):
                        if objects[i]["label"] != objects[j]["label"]:
                            continue
                        distance = float(
                            np.linalg.norm(
                                np.asarray(objects[i]["position_m"])
                                - np.asarray(objects[j]["position_m"])
                            )
                        )
                        if distance < 0.03:
                            duplicates += 1
                duplicate_counts.append(duplicates)
            metrics["duplicate_track_counts"] = duplicate_counts
            metrics["duplicate_tracks_created"] = bool(any(duplicate_counts))
            metrics["confirmed_visible_counts"] = [
                sum(
                    1
                    for obj in update["objects"]
                    if obj["tracking_state"] == "CONFIRMED"
                    and obj["visibility_state"] == "VISIBLE"
                    and obj["label"] != "marked_region"
                )
                for update in updates
            ]
            metrics["merged_duplicate_counts"] = [
                int(update["tracking_summary"].get("merged_duplicate_count", 0))
                for update in updates
            ]
        result_payload["metrics"] = metrics
        _json_dump(TRACKING_DIR / "genuine_sequence.json", result_payload)
        print(
            json.dumps(
                {
                    "event": "tracking_sequence_complete",
                    "successful_updates": len(updates),
                    "id_stability_rate": metrics.get("id_stability_rate"),
                    "duplicate_tracks_created": metrics.get("duplicate_tracks_created"),
                    "safety_check": result_payload.get("safety_concurrency_check"),
                }
            )
        )
    finally:
        client.destroy()
        stack.stop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--case-seeds", default="")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--tracking-sequence", action="store_true")
    parser.add_argument("--tracking-seed", type=int, default=1011)
    args = parser.parse_args()
    import scene_validation

    frozen = scene_validation.verify_frozen(require_frozen=True)
    manifest = build_live_manifest()
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    manifest["config"] = {
        "scene_config_hash": frozen["config"]["scene_config_hash"],
        "frozen_hash": frozen["frozen_hash"],
        "perception_config_hash": frozen["config"]["perception_config_hash"],
    }
    manifest["manifest_hash"] = _canonical_hash(
        {k: v for k, v in manifest.items() if k != "manifest_hash"}
    )
    _json_dump(LIVE_DIR / "manifest.json", manifest)
    if args.manifest_only:
        _json_dump(
            TRACKING_DIR / "live_manifest_note.json", {"manifest_hash": manifest["manifest_hash"]}
        )
        print(
            json.dumps(
                {"manifest_hash": manifest["manifest_hash"], "cases": manifest["seed_count"]}
            )
        )
        return 0
    if args.tracking_sequence:
        return _run_tracking_sequence(args)
    return _run_cases(args, manifest)


if __name__ == "__main__":
    raise SystemExit(main())
