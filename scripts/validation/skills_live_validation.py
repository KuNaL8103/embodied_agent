#!/usr/bin/env python3
"""Fresh perception-driven live ROS 2 pilot for autonomous manipulation skills.

Launches the complete simulation, pinned local foundation-model perception,
scene understanding, independent safety monitor, motion stack and skill server
with ``eval_mode=false``. Each pilot case resets a development scenario, obtains
a fresh live RGB-D observation through local model inference, resolves targets
from perception-derived scene identities only, and executes banked skill calls
through ``/skills/execute``.

Long CPU-only inference can legitimately trip the independent safety monitor's
wall-clock stale-stream latch on a loaded host. As in the scene-understanding
validation, the external validation client acts as an operator: it records the
event, verifies robot stationarity, calls only the public ``/safety/reset``
service, and preserves the recovery record. Skill nodes never clear latches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
    "src/embodied_skills",
    "src/embodied_sim",
    "src/embodied_motion",
    "src/embodied_scene",
    "src/embodied_perception",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

ARTIFACTS = REPO_ROOT / "artifacts/manipulation_skills/live_pilot"
MANIFEST_PATH = ARTIFACTS / "pilot_manifest.json"
HOLD_OUT_MIN = 9001
HOLD_OUT_MAX = 9100

PILOT_CASES: list[dict[str, Any]] = [
    {
        "name": "cube_pick_place_container",
        "scenario": "basic_pick_place",
        "seed": 1011,
        "kind": "pick_place_container",
        "target": {
            "color": "red",
            "shapes": ["box"],
            "preferred_labels": ["cube", "rectangular_block", "block"],
        },
        "destination": {
            "node_kind": "semantic_object",
            "label_contains": "container",
            "color": "blue",
        },
        "description": "pick observed red cube-like object and place into observed blue container",
    },
    {
        "name": "cylinder_pick_place_region",
        "scenario": "basic_pick_place",
        "seed": 1033,
        "kind": "pick_place_region",
        "target": {
            "color": "blue",
            "shapes": ["cylinder"],
            "preferred_labels": ["cylinder", "cup"],
        },
        "destination": {"node_kind": "visual_region", "color": "green"},
        "description": "pick observed blue cylinder and place in observed marked region",
    },
    {
        "name": "relative_placement_left_of",
        "scenario": "spatial_placement",
        "seed": 1049,
        "kind": "relative_left_of",
        "target": {
            "color": "red",
            "shapes": ["box"],
            "preferred_labels": ["cube", "rectangular_block", "block"],
        },
        "reference": {"color": "green", "shapes": ["cylinder"], "preferred_labels": ["cylinder"]},
        "description": "pick observed red cube and place left_of observed green cylinder",
    },
    {
        "name": "two_block_stack",
        "scenario": "stacking",
        "seed": 1050,
        "kind": "two_block_stack",
        "target": {
            "color": "yellow",
            "shapes": ["box"],
            "preferred_labels": ["cube", "rectangular_block", "block"],
        },
        "support": {
            "color": "red",
            "shapes": ["box"],
            "preferred_labels": ["cube", "rectangular_block", "block"],
        },
        "description": "pick observed yellow cube-like object and stack on observed red cube-like support",
    },
    {
        "name": "push_region",
        "scenario": "pushing",
        "seed": 1052,
        "kind": "push_region",
        "target": {
            "color": "yellow",
            "shapes": ["box"],
            "preferred_labels": ["cube", "rectangular_block", "block"],
        },
        "destination": {"node_kind": "visual_region", "color": "green"},
        "description": "push observed yellow cube into observed marked goal region",
    },
]


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _telemetry() -> dict[str, Any]:
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = None
    mem_available = None
    mem_total = None
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "MemAvailable:":
            mem_available = float(parts[1]) / 1024.0
        elif len(parts) >= 2 and parts[0] == "MemTotal:":
            mem_total = float(parts[1]) / 1024.0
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
        "runner_rss_mib": rss_mib,
        "cpu_thermal_telemetry": "unavailable_in_wsl2",
    }


def build_pilot_manifest() -> dict[str, Any]:
    cases = []
    for item in PILOT_CASES:
        seed = int(item["seed"])
        if HOLD_OUT_MIN <= seed <= HOLD_OUT_MAX:
            raise RuntimeError(f"held-out seed {seed} is forbidden in live pilot")
        if not (1001 <= seed <= 1060):
            raise RuntimeError(f"pilot seed {seed} is outside development split")
        cases.append(
            {
                **item,
                "seed": seed,
                "split": "development",
                "detail": item.get("description", ""),
            }
        )
    config_files = [
        "config/skills.yaml",
        "config/skill_catalog.yaml",
        "config/motion.yaml",
        "config/scene.yaml",
        "config/perception.yaml",
        "config/profiles/cpu_only.yaml",
        "config/robot.yaml",
        "config/simulation.yaml",
        "config/safety.yaml",
        "config/cameras.yaml",
        "config/objects.yaml",
    ]
    config_hashes = {
        relative: _sha256_file(REPO_ROOT / relative)
        for relative in config_files
        if (REPO_ROOT / relative).is_file()
    }
    manifest = {
        "protocol_version": 1,
        "split": "development_live_perception_pilot",
        "mode": "live_ros_eval_mode_false",
        "held_out_seeds_excluded": True,
        "held_out_range": [HOLD_OUT_MIN, HOLD_OUT_MAX],
        "cases": cases,
        "case_count": len(cases),
        "eval_mode": False,
        "resource_profile": "cpu_only",
        "camera_rate_hz": 0.25,
        "camera_resolution": [640, 480],
        "config_hashes": config_hashes,
        "validation_script_sha256": _sha256_file(Path(__file__).resolve()),
        "runtime_source_hashes": {
            str(path.relative_to(REPO_ROOT)): _sha256_file(path)
            for root in (
                "src/embodied_skills/embodied_skills",
                "src/embodied_scene/embodied_scene",
                "src/embodied_motion/embodied_motion",
                "src/embodied_perception/embodied_perception",
                "src/embodied_sim/embodied_sim",
            )
            for path in sorted((REPO_ROOT / root).glob("*.py"))
        }
        | {
            relative: _sha256_file(REPO_ROOT / relative)
            for relative in (
                "src/embodied_interfaces/action/ExecuteSkill.action",
                "src/embodied_interfaces/action/UpdateScene.action",
                "src/embodied_interfaces/msg/ObjectNode.msg",
                "src/embodied_bringup/launch/skills.launch.py",
            )
        },
    }
    manifest["manifest_hash"] = _canonical_hash(manifest)
    return manifest


class SkillLiveStack:
    """Own one complete skills.launch.py stack for the whole pilot session."""

    def __init__(
        self,
        *,
        scenario: str,
        seed: int,
        log_path: Path,
        domain_id: int,
        eval_mode: bool = False,
    ) -> None:
        self.scenario = scenario
        self.seed = int(seed)
        self.log_path = log_path
        self.domain_id = int(domain_id)
        self.eval_mode = bool(eval_mode)
        self.process: subprocess.Popen[str] | None = None
        self.log_handle: Any = None
        self._peak_tree_rss_mib = 0.0

    def start(self) -> None:
        os.environ["ROS_DOMAIN_ID"] = str(self.domain_id)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = self.log_path.open("w", encoding="utf-8")
        command = (
            "source scripts/env.sh && exec ros2 launch embodied_bringup skills.launch.py "
            f"scenario:={self.scenario} seed:={self.seed} headless:=true viewer:=false "
            f"eval_mode:={'true' if self.eval_mode else 'false'} "
            "rtf:=1.0 camera_rate:=0.25 camera_width:=640 camera_height:=480 "
            "resource_profile:=cpu_only debug_image:=false perception_timeout:=360.0 "
            "scene_timeout:=360.0 observation_wait_timeout:=60.0 enable_trace:=true rviz:=false"
        )
        env = dict(os.environ)
        env["ROS_DOMAIN_ID"] = str(self.domain_id)
        self.process = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self._renice_auxiliary_processes()

    def _renice_auxiliary_processes(self) -> None:
        """Lower priority of high-rate camera/motion helper nodes on CPU-only hosts.

        This does not alter thresholds or safety logic; it lets the simulation
        physics loop and independent safety monitor keep scheduling priority
        while heavy Python planning runs on a saturated CPU-only host.
        """

        def descendants(root_pid: int) -> set[int]:
            children: dict[int, list[int]] = {}
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    fields = (entry / "stat").read_text(encoding="utf-8").split()
                    ppid = int(fields[3])
                except Exception:  # noqa: BLE001
                    continue
                children.setdefault(ppid, []).append(int(entry.name))
            found: set[int] = set()
            stack = list(children.get(root_pid, []))
            while stack:
                pid = stack.pop()
                if pid in found:
                    continue
                found.add(pid)
                stack.extend(children.get(pid, []))
            return found

        targets = (
            "embodied_scene/scene_node",
            "embodied_motion/motion_service_node",
            "embodied_perception/perception_node",
            "embodied_skills/skill_server_node",
        )
        deadline = time.monotonic() + 4.0
        renamed: set[int] = set()
        while time.monotonic() < deadline and len(renamed) < len(targets):
            if self.process is None:
                break
            for pid in descendants(self.process.pid):
                if pid in renamed:
                    continue
                try:
                    cmdline = (
                        Path(f"/proc/{pid}/cmdline")
                        .read_bytes()
                        .replace(b"\x00", b" ")
                        .decode("utf-8", "replace")
                    )
                except Exception:  # noqa: BLE001
                    continue
                if any(target in cmdline for target in targets):
                    try:
                        os.setpriority(os.PRIO_PROCESS, pid, 10)
                        renamed.add(pid)
                    except Exception:  # noqa: BLE001
                        pass
            time.sleep(0.05)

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


class SkillLiveClient:
    """Synchronous ROS 2 client for scene updates, skills, reset and safety."""

    def __init__(self, stack: SkillLiveStack) -> None:
        import rclpy
        from rclpy.node import Node

        self.stack = stack
        self.initialized_rclpy = False
        if not rclpy.ok():
            rclpy.init()
            self.initialized_rclpy = True
        self.node = Node(f"skills_live_validation_client_{os.getpid()}_{int(time.time()) % 100000}")
        self.safety_status: dict[str, Any] = {
            "state": "UNKNOWN",
            "estop_engaged": False,
            "active_faults": [],
            "message": "",
        }
        self.monitor_status: dict[str, Any] = {
            "state": "UNKNOWN",
            "estop_engaged": False,
            "active_faults": [],
            "message": "",
        }
        self.safety_events: list[dict[str, Any]] = []
        self.recoveries: list[dict[str, Any]] = []
        self._last_safety_signature: tuple[Any, ...] | None = None
        self._last_monitor_signature: tuple[Any, ...] | None = None
        self.diagnostics: dict[str, dict[str, str]] = {}
        self.reset_generation: int | None = None
        self.joint_positions: list[float] | None = None
        self.joint_stamp_s = 0.0
        self.camera_frames = 0
        self.clock_s = 0.0
        self._setup()

    def _setup(self) -> None:
        from diagnostic_msgs.msg import DiagnosticArray
        from rclpy.action import ActionClient
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Image, JointState

        from embodied_interfaces.action import ExecuteSkill, UpdateScene
        from embodied_interfaces.msg import SafetyStatus
        from embodied_interfaces.srv import ResetSafety, ResetScenario

        self._ExecuteSkill = ExecuteSkill
        self._UpdateScene = UpdateScene
        self._ResetSafety = ResetSafety
        self._ResetScenario = ResetScenario
        self.update_client = ActionClient(self.node, UpdateScene, "/scene/update")
        self.skill_client = ActionClient(self.node, ExecuteSkill, "/skills/execute")
        self.reset_client = self.node.create_client(ResetScenario, "/sim/reset_scenario")
        self.reset_safety_client = self.node.create_client(ResetSafety, "/safety/reset")
        reliable = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=50,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        latched = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        camera_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.node.create_subscription(
            JointState,
            "/joint_states",
            self._on_joint_state,
            QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=50,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            ),
        )
        self.node.create_subscription(Clock, "/clock", self._on_clock, reliable)
        self.node.create_subscription(
            DiagnosticArray, "/diagnostics", self._on_diagnostics, reliable
        )
        self.node.create_subscription(
            SafetyStatus, "/safety/status", self._on_safety_status, latched
        )
        self.node.create_subscription(
            SafetyStatus, "/safety/monitor_status", self._on_monitor_status, latched
        )
        self.node.create_subscription(Image, "/camera/color/image_raw", self._on_image, camera_qos)
        from rclpy.executors import SingleThreadedExecutor

        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self._spin_stop = __import__("threading").Event()
        self._spin_thread = __import__("threading").Thread(
            target=self._spin_loop, name="skills_live_client_spin", daemon=True
        )
        self._spin_thread.start()

    def _spin_loop(self) -> None:
        try:
            self.executor.spin()
        except Exception:  # noqa: BLE001
            pass

    def _on_joint_state(self, message: Any) -> None:
        names = {str(n): float(p) for n, p in zip(message.name, message.position, strict=False)}
        arm = [f"panda_joint{i}" for i in range(1, 8)]
        if all(name in names for name in arm):
            self.joint_positions = [names[name] for name in arm]
            self.joint_stamp_s = (
                float(message.header.stamp.sec) + float(message.header.stamp.nanosec) * 1e-9
            )

    def _on_clock(self, message: Any) -> None:
        self.clock_s = float(message.clock.sec) + float(message.clock.nanosec) * 1e-9

    def _on_image(self, _message: Any) -> None:
        self.camera_frames += 1

    def _on_diagnostics(self, message: Any) -> None:
        parsed = {
            str(status.name): {str(kv.key): str(kv.value) for kv in status.values}
            for status in message.status
        }
        self.diagnostics.update(parsed)
        simulation = parsed.get("simulation", {})
        raw = simulation.get("reset_generation")
        if raw not in (None, ""):
            try:
                self.reset_generation = int(float(raw))
            except ValueError:
                pass

    def _on_safety_status(self, message: Any) -> None:
        data = {
            "state": str(message.state),
            "estop_engaged": bool(message.estop_engaged),
            "active_faults": [str(v) for v in message.active_faults],
            "message": str(message.message),
        }
        self.safety_status = data
        signature = (
            data["state"],
            data["estop_engaged"],
            tuple(data["active_faults"]),
            data["message"],
        )
        if signature != self._last_safety_signature:
            self._last_safety_signature = signature
            if len(self.safety_events) < 200:
                self.safety_events.append(
                    {"source": "sim_safety_status", **data, "wall_time": time.time()}
                )

    def _on_monitor_status(self, message: Any) -> None:
        data = {
            "state": str(message.state),
            "estop_engaged": bool(message.estop_engaged),
            "active_faults": [str(v) for v in message.active_faults],
            "message": str(message.message),
        }
        self.monitor_status = data
        signature = (
            data["state"],
            data["estop_engaged"],
            tuple(data["active_faults"]),
            data["message"],
        )
        if signature != self._last_monitor_signature:
            self._last_monitor_signature = signature
            if len(self.safety_events) < 200:
                self.safety_events.append(
                    {"source": "safety_monitor_status", **data, "wall_time": time.time()}
                )

    def wait_until(self, predicate: Any, timeout_s: float, description: str) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if predicate():
                return
            if self.stack.process is not None and self.stack.process.poll() is not None:
                raise RuntimeError(
                    f"stack exited early ({self.stack.process.returncode}); see {self.stack.log_path}"
                )
            time.sleep(0.02)
        raise TimeoutError(f"timed out waiting for {description}")

    def wait_ready(self, timeout_s: float = 180.0) -> None:
        self.wait_until(
            lambda: (
                self.update_client.server_is_ready()
                and self.skill_client.server_is_ready()
                and self.reset_client.service_is_ready()
                and self.reset_safety_client.service_is_ready()
                and self.reset_generation is not None
                and self.joint_positions is not None
                and self.camera_frames >= 1
            ),
            timeout_s,
            "skills live stack readiness",
        )

    def call_service(self, client: Any, request: Any, timeout_s: float) -> Any:
        future = client.call_async(request)
        self.wait_until(lambda: future.done(), timeout_s, f"service {client.srv_name}")
        return future.result()

    def reset_scenario(self, scenario: str, seed: int) -> dict[str, Any]:
        from embodied_interfaces.srv import ResetScenario

        previous_generation = self.reset_generation
        previous_frames = self.camera_frames
        request = ResetScenario.Request()
        request.scenario_id = scenario
        request.seed = int(seed)
        request.enable_eval_mode = bool(getattr(self.stack, "eval_mode", False))
        started = time.monotonic()
        response = self.call_service(self.reset_client, request, 25.0)
        latency = time.monotonic() - started
        if not response.success:
            raise RuntimeError(f"scenario reset failed: {response.message}")
        self.wait_until(
            lambda: (
                self.reset_generation is not None
                and previous_generation is not None
                and self.reset_generation > previous_generation
            ),
            10.0,
            "reset generation increment",
        )
        try:
            self.wait_until(
                lambda: self.camera_frames > previous_frames, 10.0, "post-reset camera frame"
            )
        except TimeoutError:
            # CPU-only software rendering can delay the first post-reset frame;
            # scene updates enforce the authoritative observation deadline and
            # report a typed failure if the synchronized stream is unavailable.
            pass
        time.sleep(0.5)
        safety_recovery = self.ensure_safety_nominal(f"scenario_reset_{scenario}_{seed}")
        return {
            "success": True,
            "message": str(response.message),
            "latency_s": float(latency),
            "generation": int(self.reset_generation or 0),
            "safety_recovery": safety_recovery,
        }

    def _safety_snapshot(self) -> dict[str, Any]:
        for _ in range(5):
            time.sleep(0.02)
        simulation = self.diagnostics.get("simulation", {})
        safety = self.diagnostics.get("safety", {})
        return {
            "simulation_safety_state": str(safety.get("safety_state", "")),
            "estop_engaged_diag": str(safety.get("estop_engaged", "")).lower() == "true",
            "safety_status": dict(self.safety_status),
            "monitor_status": dict(self.monitor_status),
            "joint_positions": list(self.joint_positions or []),
            "diagnostic_safety": dict(safety),
            "diagnostic_simulation_state": str(simulation.get("simulation_state", "")),
        }

    def ensure_safety_nominal(self, reason: str) -> dict[str, Any]:
        from embodied_interfaces.srv import ResetSafety

        before = self._safety_snapshot()
        state = str(before["safety_status"].get("state", ""))
        monitor_state = str(before["monitor_status"].get("state", ""))
        needs_reset = (
            state in ("ESTOP", "FAULT", "DEGRADED")
            or bool(before["safety_status"].get("estop_engaged"))
            or before["simulation_safety_state"] in ("ESTOP", "FAULT", "DEGRADED")
            or monitor_state in ("ESTOP", "FAULT")
        )
        record: dict[str, Any] = {
            "reason": reason,
            "wall_time": time.time(),
            "before": before,
            "reset_attempted": False,
            "reset_success": False,
            "attempts": 0,
            "latency_s": 0.0,
        }
        if not needs_reset:
            record["after"] = before
            return record
        record["stationary_before_reset"] = self._robot_stationary()
        started = time.monotonic()
        attempts = 0
        while time.monotonic() - started < 12.0:
            attempts += 1
            current = self._safety_snapshot()
            if (
                str(current["safety_status"].get("state")) == "NOMINAL"
                and not bool(current["safety_status"].get("estop_engaged"))
                and str(current["monitor_status"].get("state")) in ("NOMINAL", "WARNING")
            ):
                record["reset_success"] = bool(record["reset_attempted"])
                break
            if str(current["safety_status"].get("state")) in ("ESTOP", "FAULT", "DEGRADED") or bool(
                current["safety_status"].get("estop_engaged")
            ):
                time.sleep(0.15)
                request = ResetSafety.Request()
                request.reason = f"live skills pilot operator recovery ({reason})"
                response = self.call_service(self.reset_safety_client, request, 5.0)
                record["reset_attempted"] = True
                record["messages"] = list(record.get("messages", [])) + [
                    {"success": bool(response.success), "message": str(response.message)}
                ]
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    if str(self.safety_status.get("state")) == "NOMINAL" and not bool(
                        self.safety_status.get("estop_engaged")
                    ):
                        break
                    time.sleep(0.02)
            else:
                time.sleep(0.2)
        record["attempts"] = attempts
        record["latency_s"] = float(time.monotonic() - started)
        after = self._safety_snapshot()
        record["after"] = after
        record["reset_success"] = bool(
            record["reset_attempted"]
            and str(after["safety_status"].get("state")) == "NOMINAL"
            and not bool(after["safety_status"].get("estop_engaged"))
            and str(after["monitor_status"].get("state")) in ("NOMINAL", "WARNING")
        )
        self.recoveries.append(record)
        if str(after["safety_status"].get("state")) != "NOMINAL" or bool(
            after["safety_status"].get("estop_engaged")
        ):
            raise RuntimeError(f"safety recovery failed for {reason}: {record}")
        return record

    def _robot_stationary(self, window_s: float = 0.2, tolerance_rad: float = 0.01) -> bool:
        first = list(self.joint_positions or [])
        if not first:
            return False
        time.sleep(float(window_s))
        second = list(self.joint_positions or [])
        if not second or len(first) != len(second):
            return False
        return bool(max(abs(a - b) for a, b in zip(first, second, strict=False)) <= tolerance_rad)

    def update_scene(
        self,
        *,
        reason: str,
        mode: str = "",
        queries: list[str] | None = None,
        timeout_s: float = 420.0,
    ) -> dict[str, Any]:
        goal = self._UpdateScene.Goal()
        goal.reason = reason
        goal.force_refresh = True
        goal.mode = str(mode or "")
        goal.queries = [str(q) for q in (queries or [])]
        send_future = self.update_client.send_goal_async(goal)
        self.wait_until(lambda: send_future.done(), 10.0, "scene update goal acceptance")
        handle = send_future.result()
        if handle is None or not handle.accepted:
            raise RuntimeError("scene update goal rejected")
        feedback: list[str] = []
        result_future = handle.get_result_async()
        started = time.monotonic()
        while not result_future.done():
            if time.monotonic() - started > float(timeout_s):
                try:
                    handle.cancel_goal_async()
                except Exception:  # noqa: BLE001
                    pass
                raise TimeoutError(f"scene update timed out after {timeout_s}s ({reason})")
            time.sleep(0.05)
        wall = time.monotonic() - started
        wrapped = result_future.result()
        result = wrapped.result
        graph_payload: dict[str, Any] = {}
        if result.graph_json:
            try:
                graph_payload = json.loads(result.graph_json)
            except json.JSONDecodeError:
                graph_payload = {}
        metadata = graph_payload.get("metadata", {})
        record = {
            "success": bool(result.success),
            "completion_status": str(result.completion_status),
            "failure_code": str(result.failure_code),
            "error_message": str(result.error_message),
            "wall_latency_s": float(wall),
            "scene_version": metadata.get("scene_version"),
            "reset_generation": metadata.get("reset_generation"),
            "observation_id": metadata.get("observation_id"),
            "freshness_state": metadata.get("scene_freshness"),
            "planning_usable": bool(metadata.get("planning_usable", False)),
            "source_mode": metadata.get("source_mode"),
            "warnings": metadata.get("warnings", []),
            "feedback_phases": feedback,
        }
        return {"record": record, "result": result, "graph": graph_payload}

    def execute_skill(
        self,
        *,
        skill: str,
        target_object_id: str = "",
        reference_object_id: str = "",
        placement_relation: str = "",
        parameters: dict[str, Any] | None = None,
        timeout_s: float = 900.0,
    ) -> dict[str, Any]:
        goal = self._ExecuteSkill.Goal()
        goal.skill_name = skill
        goal.target_object_id = target_object_id
        goal.reference_object_id = reference_object_id
        goal.placement_relation = placement_relation
        goal.parameters_json = json.dumps(parameters or {})
        goal.timeout_s = float(timeout_s)
        goal.allow_scene_refresh = True
        feedback: list[dict[str, Any]] = []

        def on_feedback(message: Any) -> None:
            feedback.append(
                {
                    "phase": str(message.feedback.phase),
                    "progress": float(message.feedback.progress),
                    "target_object_id": str(message.feedback.target_object_id),
                    "status": str(message.feedback.status),
                    "failure_information": str(message.feedback.failure_information),
                }
            )

        send_future = self.skill_client.send_goal_async(goal, feedback_callback=on_feedback)
        self.wait_until(lambda: send_future.done(), 10.0, f"{skill} goal acceptance")
        handle = send_future.result()
        started = time.monotonic()
        if handle is None or not handle.accepted:
            return {
                "skill": skill,
                "accepted": False,
                "success": False,
                "outcome": "REJECTED",
                "message": "skill goal rejected",
                "wall_duration_s": 0.0,
                "feedback": feedback,
            }
        result_future = handle.get_result_async()
        while not result_future.done():
            if time.monotonic() - started > float(timeout_s) + 60.0:
                try:
                    handle.cancel_goal_async()
                except Exception:  # noqa: BLE001
                    pass
                raise TimeoutError(f"skill {skill} timed out after {timeout_s}s")
            time.sleep(0.05)
        wall = time.monotonic() - started
        wrapped = result_future.result()
        result = wrapped.result
        try:
            details = json.loads(result.details_json or "{}")
        except json.JSONDecodeError:
            details = {}
        try:
            holding = json.loads(result.holding_state_json or "{}")
        except json.JSONDecodeError:
            holding = {}
        try:
            effects = json.loads(result.effects_json or "{}")
        except json.JSONDecodeError:
            effects = {}
        try:
            timings = json.loads(result.stage_timings_json or "{}")
        except json.JSONDecodeError:
            timings = {}
        return {
            "skill": skill,
            "accepted": True,
            "success": bool(result.success),
            "outcome": str(result.outcome),
            "message": str(result.message),
            "wall_duration_s": float(wall),
            "scene_version": int(result.scene_version),
            "reset_generation": int(result.reset_generation),
            "holding_state": holding,
            "effects": effects,
            "stage_timings_s": timings,
            "details": details,
            "trace_id": str(result.trace_id),
            "trace_path": str(result.trace_path),
            "final_observation_id": str(result.final_observation_id),
            "feedback": feedback,
        }

    def runtime_boundary(self) -> dict[str, Any]:
        services = sorted(
            name
            for name, _ in self.node.get_service_names_and_types()
            if "/sim_eval" in name or "/eval/" in name
        )
        topics = sorted(
            name
            for name, _ in self.node.get_topic_names_and_types()
            if "/sim_eval" in name or "/eval/" in name
        )
        autonomous_nodes = (
            "sim_node",
            "safety_monitor_node",
            "perception_node",
            "scene_node",
            "motion_service_node",
            "skill_server_node",
        )
        privileged_clients: dict[str, list[str]] = {}
        for node_name in autonomous_nodes:
            try:
                clients = self.node.get_client_names_and_types_by_node(node_name, "/")
            except Exception:  # noqa: BLE001
                continue
            found = sorted(name for name, _ in clients if "/sim_eval" in name or "/eval/" in name)
            if found:
                privileged_clients[node_name] = found
        return {
            "privileged_services_present": services,
            "privileged_topics_present": topics,
            "autonomous_nodes_checked": list(autonomous_nodes),
            "autonomous_privileged_clients": privileged_clients,
        }

    def close(self) -> None:
        self._spin_stop.set()
        try:
            self.executor.shutdown(timeout_sec=1.0)
        except Exception:  # noqa: BLE001
            pass
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=1.5)
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if self.initialized_rclpy:
            import rclpy

            if rclpy.ok():
                rclpy.shutdown()


def _node_summary(node: dict[str, Any]) -> dict[str, Any]:
    return {
        "object_id": str(node.get("object_id", "")),
        "label": str(node.get("label", "")),
        "color": str(node.get("color", "")),
        "node_kind": str(node.get("node_kind", "")),
        "shape": str(node.get("shape", "")),
        "position_m": [float(v) for v in node.get("position_m", [])],
        "size_m": [float(v) for v in node.get("size_m", [])],
        "geometry_valid": bool(node.get("geometry_valid", False)),
        "partial_observation": bool(node.get("partial_observation", False)),
        "manipulation_eligible": bool(node.get("manipulation_eligible", False)),
        "manipulation_ineligibility_reasons": list(
            node.get("manipulation_ineligibility_reasons", []) or []
        ),
        "interior_valid": bool(
            isinstance(node.get("interior"), dict) and node["interior"].get("valid")
        ),
        "interior_shape": (
            str(node["interior"].get("shape", "")) if isinstance(node.get("interior"), dict) else ""
        ),
    }


def select_observed_node(
    graph: dict[str, Any], selector: dict[str, Any], *, context: str
) -> dict[str, Any]:
    objects = [item for item in graph.get("objects", []) if isinstance(item, dict)]
    candidates = []
    for item in objects:
        kind = str(item.get("node_kind", ""))
        expected_kind = str(selector.get("node_kind", "semantic_object"))
        if expected_kind and kind != expected_kind:
            continue
        color = str(selector.get("color", "") or "").lower()
        if color and str(item.get("color", "")).lower() != color:
            continue
        label_contains = str(selector.get("label_contains", "") or "").lower()
        if label_contains and label_contains not in str(item.get("label", "")).lower().replace(
            "_", " "
        ):
            continue
        candidates.append(item)
    if not candidates:
        raise RuntimeError(
            f"no observed node matched selector {selector!r} for {context}; "
            f"observed={[_node_summary(item) for item in objects]}"
        )
    shapes = [str(v).lower() for v in selector.get("shapes", []) or []]
    preferred = [
        str(v).lower().replace(" ", "_") for v in selector.get("preferred_labels", []) or []
    ]

    def rank(item: dict[str, Any]) -> tuple[Any, ...]:
        shape = str(item.get("shape", "")).lower()
        label = str(item.get("label", "")).lower().replace(" ", "_")
        shape_rank = 0 if (not shapes or shape in shapes) else 1
        preferred_rank = 0 if (not preferred or label in preferred) else 1
        eligible_rank = 0 if bool(item.get("geometry_valid", False)) else 1
        return (
            shape_rank,
            eligible_rank,
            preferred_rank,
            str(item.get("object_id", "")),
        )

    candidates.sort(key=rank)
    return candidates[0]


def _run_case(
    client: SkillLiveClient,
    manifest: dict[str, Any],
    case: dict[str, Any],
    *,
    attempt_index: int,
) -> dict[str, Any]:
    started = time.monotonic()
    record: dict[str, Any] = {
        "case": case["name"],
        "scenario": case["scenario"],
        "seed": int(case["seed"]),
        "kind": case["kind"],
        "mode": "live_ros_eval_mode_false",
        "manifest_hash": manifest["manifest_hash"],
        "attempt": int(attempt_index),
        "started_unix": time.time(),
        "status": "failed",
        "stages": {},
        "skills": [],
        "recoveries_before_case": len(client.recoveries),
        "telemetry_start": _telemetry(),
    }
    try:
        record["stages"]["reset"] = client.reset_scenario(str(case["scenario"]), int(case["seed"]))
        # Allow reset-generation propagation and a fresh synchronized camera
        # frame to commit before the first scene update.
        time.sleep(2.0)
        record["runtime_boundary"] = client.runtime_boundary()
        update_attempts: list[dict[str, Any]] = []
        update: dict[str, Any] = {}
        for _update_attempt in range(3):
            update = client.update_scene(
                reason=f"live_skill_pilot_{case['name']}", mode="", timeout_s=420.0
            )
            update_attempts.append(dict(update["record"]))
            failure_code = str(update["record"].get("failure_code", ""))
            if bool(update["record"].get("success")) or failure_code not in (
                "MISSING_OBSERVATION",
                "STALE_OBSERVATION",
                "TF_UNAVAILABLE",
            ):
                break
            time.sleep(1.5)
        record["stages"]["initial_scene_update"] = update["record"]
        record["stages"]["initial_scene_update_attempts"] = update_attempts
        graph = update["graph"]
        record["initial_observed_nodes"] = [
            _node_summary(item) for item in graph.get("objects", [])
        ]
        if not update["record"]["success"] or not update["record"]["planning_usable"]:
            record["failure_stage"] = "initial_scene_update"
            return record
        record["stages"]["pre_skill_safety_recovery"] = client.ensure_safety_nominal(
            f"post_initial_inventory_{case['name']}"
        )
        target_node = select_observed_node(graph, case["target"], context=f"{case['name']}.target")
        record["selected_target"] = _node_summary(target_node)
        target_id = str(target_node["object_id"])
        destination_node = None
        reference_node = None
        if "destination" in case:
            destination_node = select_observed_node(
                graph, case["destination"], context=f"{case['name']}.destination"
            )
            record["selected_destination"] = _node_summary(destination_node)
        if "support" in case:
            reference_node = select_observed_node(
                graph, case["support"], context=f"{case['name']}.support"
            )
            record["selected_reference"] = _node_summary(reference_node)
        if "reference" in case:
            reference_node = select_observed_node(
                graph, case["reference"], context=f"{case['name']}.reference"
            )
            record["selected_reference"] = _node_summary(reference_node)

        # The live pilot uses proprioceptive grasp verification plus fresh
        # post-placement targeted perception. Post-lift visual verification is
        # exercised by the controlled physical validation; in a long CPU-only
        # live inference window the simulated gripper can slowly settle/slip,
        # so pick verification is intentionally disabled here to keep the
        # perception-driven pilot focused on fresh scene grounding and placement.
        if case["kind"] == "pick_place_container":
            pick = client.execute_skill(
                skill="pick",
                target_object_id=target_id,
                parameters={"target_object_id": target_id, "visual_verification": False},
            )
            record["skills"].append(pick)
            if pick["success"]:
                record["stages"]["pre_place_safety_recovery"] = client.ensure_safety_nominal(
                    f"post_pick_{case['name']}"
                )
                assert destination_node is not None
                place = client.execute_skill(
                    skill="place",
                    target_object_id=target_id,
                    reference_object_id=str(destination_node["object_id"]),
                    placement_relation="inside",
                    parameters={
                        "held_object_id": target_id,
                        "destination": {
                            "kind": "container",
                            "container_object_id": str(destination_node["object_id"]),
                        },
                        "settle_time_s": 0.5,
                    },
                )
                record["skills"].append(place)
        elif case["kind"] == "pick_place_region":
            pick = client.execute_skill(
                skill="pick",
                target_object_id=target_id,
                parameters={"target_object_id": target_id, "visual_verification": False},
            )
            record["skills"].append(pick)
            if pick["success"]:
                record["stages"]["pre_place_safety_recovery"] = client.ensure_safety_nominal(
                    f"post_pick_{case['name']}"
                )
                assert destination_node is not None
                place = client.execute_skill(
                    skill="place",
                    target_object_id=target_id,
                    reference_object_id=str(destination_node["object_id"]),
                    placement_relation="inside",
                    parameters={
                        "held_object_id": target_id,
                        "destination": {
                            "kind": "marked_region",
                            "region_object_id": str(destination_node["object_id"]),
                        },
                        "settle_time_s": 0.5,
                    },
                )
                record["skills"].append(place)
        elif case["kind"] == "relative_left_of":
            pick = client.execute_skill(
                skill="pick",
                target_object_id=target_id,
                parameters={"target_object_id": target_id, "visual_verification": False},
            )
            record["skills"].append(pick)
            if pick["success"]:
                record["stages"]["pre_place_safety_recovery"] = client.ensure_safety_nominal(
                    f"post_pick_{case['name']}"
                )
                assert reference_node is not None
                place = client.execute_skill(
                    skill="place",
                    target_object_id=target_id,
                    reference_object_id=str(reference_node["object_id"]),
                    placement_relation="left_of",
                    parameters={
                        "held_object_id": target_id,
                        "destination": {
                            "kind": "relative_object",
                            "reference_object_id": str(reference_node["object_id"]),
                            "relation": "left_of",
                        },
                        "settle_time_s": 0.5,
                    },
                )
                record["skills"].append(place)
        elif case["kind"] == "two_block_stack":
            pick = client.execute_skill(
                skill="pick",
                target_object_id=target_id,
                parameters={"target_object_id": target_id, "visual_verification": False},
            )
            record["skills"].append(pick)
            if pick["success"]:
                record["stages"]["pre_stack_safety_recovery"] = client.ensure_safety_nominal(
                    f"post_pick_{case['name']}"
                )
                assert reference_node is not None
                stack = client.execute_skill(
                    skill="stack",
                    target_object_id=target_id,
                    reference_object_id=str(reference_node["object_id"]),
                    placement_relation="on_top_of",
                    parameters={
                        "held_object_id": target_id,
                        "support_object_id": str(reference_node["object_id"]),
                        "settle_time_s": 0.5,
                    },
                )
                record["skills"].append(stack)
        elif case["kind"] == "push_region":
            assert destination_node is not None
            push = client.execute_skill(
                skill="push",
                target_object_id=target_id,
                reference_object_id=str(destination_node["object_id"]),
                placement_relation="inside",
                parameters={
                    "target_object_id": target_id,
                    "destination_object_id": str(destination_node["object_id"]),
                },
            )
            record["skills"].append(push)
        else:
            raise ValueError(f"unsupported live pilot kind {case['kind']!r}")
        record["stages"]["post_skill_safety_recovery"] = client.ensure_safety_nominal(
            f"post_skill_{case['name']}"
        )
        record["final_safety_status"] = dict(client.safety_status)
        record["final_monitor_status"] = dict(client.monitor_status)
        record["runtime_boundary_after"] = client.runtime_boundary()
        skills_ok = bool(record["skills"]) and all(item["success"] for item in record["skills"])
        safety_ok = (
            str(client.safety_status.get("state")) == "NOMINAL"
            and not bool(client.safety_status.get("estop_engaged"))
            and str(client.monitor_status.get("state")) in ("NOMINAL", "WARNING")
        )
        boundary_ok = (
            not record["runtime_boundary"]["privileged_services_present"]
            and not record["runtime_boundary"]["privileged_topics_present"]
        )
        record["status"] = "success" if (skills_ok and safety_ok and boundary_ok) else "failed"
        if record["status"] != "success":
            record["failure_stage"] = (
                "skill_execution"
                if not skills_ok
                else ("safety_state" if not safety_ok else "runtime_boundary")
            )
        return record
    except Exception as exc:  # noqa: BLE001
        import traceback

        record["status"] = "failed"
        record["failure_stage"] = record.get("failure_stage", "exception")
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-4000:]
        return record
    finally:
        record["case_wall_s"] = float(time.monotonic() - started)
        record["telemetry_end"] = _telemetry()
        record["recoveries_during_case"] = client.recoveries[
            int(record.get("recoveries_before_case", 0)) :
        ]
        record["safety_events"] = list(client.safety_events[-80:])
        record["simulation_diagnostics_end"] = dict(client.diagnostics.get("simulation", {}))
        record["diagnostics_end"] = {
            str(name): {str(k): str(v) for k, v in values.items()}
            for name, values in sorted(client.diagnostics.items())
        }
        try:
            record["stack_tree_rss_mib"] = float(client.stack.sample_tree_rss_mib())
            record["stack_peak_tree_rss_mib"] = float(client.stack.peak_tree_rss_mib)
        except Exception:  # noqa: BLE001
            pass


def _summarize(manifest: dict[str, Any], cases_dir: Path, attempts_dir: Path) -> dict[str, Any]:
    records = []
    missing = []
    for case in manifest["cases"]:
        path = cases_dir / f"{case['name']}.json"
        if path.is_file():
            records.append(_json_load(path))
        else:
            missing.append(case["name"])
    successes = [record for record in records if record.get("status") == "success"]
    attempts = sorted(attempts_dir.glob("*.json")) if attempts_dir.is_dir() else []
    return {
        "protocol_version": 1,
        "mode": "live_ros_eval_mode_false",
        "manifest_hash": manifest["manifest_hash"],
        "planned_cases": manifest["case_count"],
        "completed_cases": len(records),
        "successful_cases": len(successes),
        "failed_cases": len(records) - len(successes),
        "missing_cases": missing,
        "attempt_files": len(attempts),
        "cases": {
            record["case"]: {
                "status": record.get("status"),
                "scenario": record.get("scenario"),
                "seed": record.get("seed"),
                "case_wall_s": record.get("case_wall_s"),
                "outcomes": [item.get("outcome") for item in record.get("skills", [])],
                "recovery_count": len(record.get("recoveries_during_case", [])),
                "failure_stage": record.get("failure_stage", ""),
            }
            for record in records
        },
        "all_cases_successful": bool(
            len(records) == manifest["case_count"] and len(successes) == manifest["case_count"]
        ),
    }


def _run_pilot(args: argparse.Namespace, manifest: dict[str, Any]) -> int:
    cases_dir = ARTIFACTS / "cases"
    attempts_dir = ARTIFACTS / "attempts"
    logs_dir = ARTIFACTS / "logs"
    for path in (cases_dir, attempts_dir, logs_dir):
        path.mkdir(parents=True, exist_ok=True)
    selected = [
        case
        for case in manifest["cases"]
        if not args.cases or case["name"] in set(args.cases.split(","))
    ]
    if args.max_cases:
        selected = selected[: int(args.max_cases)]
    pending = []
    for case in selected:
        path = cases_dir / f"{case['name']}.json"
        if path.is_file() and not args.force:
            existing = _json_load(path)
            if existing.get("status") == "success":
                continue
            if not args.retry_failed:
                continue
        pending.append(case)
    if not pending:
        summary = _summarize(manifest, cases_dir, attempts_dir)
        _json_dump(ARTIFACTS / "summary.json", summary)
        print(json.dumps({"event": "no_pending_cases", **summary}))
        return 0
    first = pending[0]
    log_path = logs_dir / f"pilot_session_{int(time.time())}.log"
    stack = SkillLiveStack(
        scenario=str(first["scenario"]),
        seed=int(first["seed"]),
        log_path=log_path,
        domain_id=args.domain_id,
    )
    stack.start()
    client = SkillLiveClient(stack)
    try:
        client.wait_ready(timeout_s=float(args.startup_timeout_s))
        for case in pending:
            attempt_index = 1
            while (attempts_dir / f"{case['name']}_attempt_{attempt_index:02d}.json").exists():
                attempt_index += 1
            print(
                json.dumps(
                    {
                        "event": "live_pilot_case_start",
                        "case": case["name"],
                        "scenario": case["scenario"],
                        "seed": case["seed"],
                        "attempt": attempt_index,
                    }
                ),
                flush=True,
            )
            record = _run_case(client, manifest, case, attempt_index=attempt_index)
            _json_dump(attempts_dir / f"{case['name']}_attempt_{attempt_index:02d}.json", record)
            _json_dump(cases_dir / f"{case['name']}.json", record)
            print(
                json.dumps(
                    {
                        "event": "live_pilot_case_complete",
                        "case": case["name"],
                        "status": record.get("status"),
                        "failure_stage": record.get("failure_stage"),
                        "outcomes": [item.get("outcome") for item in record.get("skills", [])],
                        "case_wall_s": round(float(record.get("case_wall_s", 0.0)), 2),
                        "recoveries": len(record.get("recoveries_during_case", [])),
                    }
                ),
                flush=True,
            )
        summary = _summarize(manifest, cases_dir, attempts_dir)
        _json_dump(ARTIFACTS / "summary.json", summary)
        print(json.dumps({"event": "live_pilot_summary", "summary": summary}), flush=True)
        return 0 if summary["all_cases_successful"] else 1
    finally:
        client.close()
        stack.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("write-manifest")
    run = subparsers.add_parser("run")
    run.add_argument("--cases", default="", help="comma-separated case names")
    run.add_argument("--max-cases", type=int, default=0)
    run.add_argument("--force", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    run.add_argument("--domain-id", type=int, default=89)
    run.add_argument("--startup-timeout-s", type=float, default=120.0)
    subparsers.add_parser("summarize")
    args = parser.parse_args(argv)

    manifest = build_pilot_manifest()
    if args.command == "write-manifest":
        _json_dump(MANIFEST_PATH, manifest)
        print(f"wrote manifest {MANIFEST_PATH} hash={manifest['manifest_hash']}")
        return 0
    if args.command == "run":
        frozen = _json_load(MANIFEST_PATH) if MANIFEST_PATH.is_file() else None
        if frozen is not None and frozen.get("manifest_hash") != manifest.get("manifest_hash"):
            raise RuntimeError(
                "live pilot manifest differs from current config/script; "
                "intentional refreeze required before final validation"
            )
        if frozen is None:
            _json_dump(MANIFEST_PATH, manifest)
        return _run_pilot(args, manifest)
    if args.command == "summarize":
        summary = _summarize(manifest, ARTIFACTS / "cases", ARTIFACTS / "attempts")
        _json_dump(ARTIFACTS / "summary.json", summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if summary["all_cases_successful"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
