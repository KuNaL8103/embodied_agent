"""ROS 2 simulation node: single live MuJoCo actuator owner and interface bridge."""

from __future__ import annotations

import json
import math
import queue
import signal
import threading
import time
from collections import deque
from typing import Any

import rclpy
from control_msgs.action import FollowJointTrajectory, GripperCommand
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, JointState
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from embodied_interfaces.msg import SafetyStatus

from .rendering import FrameBundle, ProcessRenderingWorker
from .ros_conversions import (
    duration_to_seconds,
    make_camera_info_msg,
    make_image_msg,
    make_joint_state_msg,
    make_safety_status_msg,
    make_stamp,
    stamp_to_seconds,
    transform_record_to_msg,
)
from .sim_world import SimWorld
from .trajectory_controller import (
    ERROR_GOAL_TOLERANCE_VIOLATED,
    ERROR_INVALID_GOAL,
    TrajectoryError,
    TrajectoryPoint,
)


class SimNode(Node):
    """ROS 2 wrapper around the ROS-free SimWorld core."""

    def __init__(self) -> None:
        super().__init__("sim_node")
        self.declare_parameter("scenario", "")
        self.declare_parameter("seed", -1)
        self.declare_parameter("eval_mode", False)
        self.declare_parameter("rtf", 1.0)
        self.declare_parameter("camera_rate", -1.0)
        self.declare_parameter("camera_width", 0)
        self.declare_parameter("camera_height", 0)
        self.declare_parameter("camera_profile", "")
        self.declare_parameter("viewer", False)
        self.declare_parameter("headless", True)
        self.declare_parameter("config_dir", "")

        config_dir = str(self.get_parameter("config_dir").value or "") or None
        scenario_param = str(self.get_parameter("scenario").value or "")
        seed_param = int(self.get_parameter("seed").value)
        self.eval_mode = bool(self.get_parameter("eval_mode").value)
        rtf = float(self.get_parameter("rtf").value)
        camera_rate_param = float(self.get_parameter("camera_rate").value)
        camera_width = int(self.get_parameter("camera_width").value)
        camera_height = int(self.get_parameter("camera_height").value)
        viewer = bool(self.get_parameter("viewer").value)
        headless = bool(self.get_parameter("headless").value)
        if not math.isfinite(rtf) or rtf <= 0.0 or rtf > 50.0:
            raise ValueError(f"rtf must be finite and in (0, 50], got {rtf}")
        self.rtf = rtf
        if viewer or not headless:
            self.get_logger().warning(
                "interactive MuJoCo viewer is unavailable in the validated headless environment; "
                "continuing with headless EGL rendering"
            )

        # Resolve defaults from installed/source configuration.
        from .configuration import load_camera_config, load_simulation_config

        sim_cfg_probe = load_simulation_config(config_dir)
        camera_probe = load_camera_config(config_dir, sim_cfg_probe.camera_name)
        if scenario_param:
            scenario_name = scenario_param
        else:
            scenario_name = sim_cfg_probe.default_scenario
        seed = sim_cfg_probe.default_seed if seed_param < 0 else seed_param
        if camera_rate_param >= 0.0:
            camera_rate = camera_rate_param
        else:
            camera_rate = camera_probe.rate_hz
        width = camera_width if camera_width > 0 else camera_probe.width
        height = camera_height if camera_height > 0 else camera_probe.height
        self.camera_rate_hz = float(camera_rate)

        self.world = SimWorld(
            config_dir=config_dir,
            scenario_name=scenario_name,
            seed=seed,
            camera_rate_hz=camera_rate,
            camera_resolution=(width, height),
            preserve_clock=True,
        )
        self.get_logger().info(
            f"simulation initialized: scenario={self.world.scenario_name} seed={self.world.seed} "
            f"scenario_hash={self.world.scenario_hash[:12]} eval_mode={self.eval_mode}"
        )

        self._action_group = ReentrantCallbackGroup()
        self._service_group = ReentrantCallbackGroup()
        self._render_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._reset_mutex = threading.Lock()
        self._stop_event = threading.Event()
        self._physics_thread: threading.Thread | None = None
        self._tf_publish_queue: queue.Queue[Any] = queue.Queue()
        self._tf_publish_stop = threading.Event()
        self._tf_publish_thread: threading.Thread | None = None
        self._next_camera_time_sim: float | None = None
        self._last_safety_publish_sim = -1e9
        self._last_diag_publish_wall = 0.0
        self._last_safety_signature: tuple[Any, ...] | None = None
        self._renderer: ProcessRenderingWorker | None = None
        self._goal_counter = 0
        self._goal_counter_lock = threading.Lock()
        self._reset_in_progress = False
        self._eval_snapshot_lock = threading.Lock()
        self._eval_frame_snapshots: deque[tuple[int, int, Any]] = deque(maxlen=16)

        # Timing / statistics.
        self._wall_start = time.monotonic()
        self._sim_start = self.world.sim_time_s
        self._tick_intervals: deque[float] = deque(maxlen=200)
        self._wall_tick_intervals: deque[float] = deque(maxlen=200)
        self._jitter_samples: deque[float] = deque(maxlen=400)
        self._last_tick_sim = self.world.sim_time_s
        self._last_tick_wall: float | None = None
        self._last_pub_sim = -1e9
        self._last_pub_wall: float | None = None
        self._camera_publish_times: deque[float] = deque(maxlen=50)
        self._camera_frames_published = 0
        self._camera_frames_dropped_generation = 0
        self._camera_frames_dropped_scenario = 0
        self._camera_last_obs_age_sim = 0.0
        self._camera_last_obs_age_wall = 0.0
        self._camera_last_publish_wall = 0.0
        self._physics_loop_error = ""
        self._shutdown_complete = False

        # QoS profiles.
        self._clock_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            # Buffer up to 10 s of clock samples so a transiently busy
            # subscriber cannot backpressure synchronous DDS publish and stall
            # the physics/safety loop.
            depth=1000,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._joint_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._camera_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=max(1, min(2, self.world.sim_cfg.camera_queued_frames)),
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._diagnostic_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=60,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._safety_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=100,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.clock_pub = self.create_publisher(
            Clock, self.world.sim_cfg.clock_topic, self._clock_qos
        )
        self.joint_pub = self.create_publisher(
            JointState, self.world.sim_cfg.joint_states_topic, self._joint_qos
        )
        self.tf_broadcaster = TransformBroadcaster(
            self,
            qos=QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1000,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            ),
        )
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)
        self.color_pub = self.create_publisher(
            Image, self.world.sim_cfg.color_topic, self._camera_qos
        )
        self.depth_pub = self.create_publisher(
            Image, self.world.sim_cfg.depth_topic, self._camera_qos
        )
        self.color_info_pub = self.create_publisher(
            CameraInfo, self.world.sim_cfg.color_info_topic, self._camera_qos
        )
        self.depth_info_pub = self.create_publisher(
            CameraInfo, self.world.sim_cfg.depth_info_topic, self._camera_qos
        )
        self.diag_pub = self.create_publisher(
            DiagnosticArray, self.world.sim_cfg.diagnostics_topic, self._diagnostic_qos
        )
        self.safety_pub = self.create_publisher(
            SafetyStatus, self.world.sim_cfg.safety_status_topic, self._safety_qos
        )

        # Broadcast genuinely static transforms once (latched).
        snapshot = self.world.tf_snapshot()
        static_msgs = [
            transform_record_to_msg(record, snapshot["stamp_sim_s"])
            for record in snapshot["static"]
        ]
        self.static_tf_broadcaster.sendTransform(static_msgs)
        self._log_tf_frames(snapshot)

        # Services.
        from embodied_interfaces.srv import ResetSafety, ResetScenario, TriggerEstop

        self.reset_scenario_srv = self.create_service(
            ResetScenario,
            self.world.sim_cfg.reset_scenario_service,
            self._handle_reset_scenario,
            callback_group=self._service_group,
        )
        self.trigger_estop_srv = self.create_service(
            TriggerEstop,
            self.world.sim_cfg.trigger_estop_service,
            self._handle_trigger_estop,
            callback_group=self._service_group,
        )
        self.reset_safety_srv = self.create_service(
            ResetSafety,
            self.world.sim_cfg.reset_safety_service,
            self._handle_reset_safety,
            callback_group=self._service_group,
        )
        self.ground_truth_srv = None
        self._ground_truth_provider = None
        self.inject_fault_srv = None
        if self.eval_mode:
            from embodied_interfaces.srv import GetGroundTruth, InjectSimFault
            from embodied_sim.privileged import GroundTruthProvider

            self._ground_truth_provider = GroundTruthProvider(
                self.world, snapshot_getter=self._eval_snapshot_for
            )
            self.ground_truth_srv = self.create_service(
                GetGroundTruth,
                self.world.sim_cfg.get_ground_truth_service,
                self._handle_get_ground_truth,
                callback_group=self._service_group,
            )
            self.inject_fault_srv = self.create_service(
                InjectSimFault,
                self.world.sim_cfg.inject_fault_service,
                self._handle_inject_sim_fault,
                callback_group=self._service_group,
            )
            self.get_logger().info(
                "evaluation mode enabled: "
                f"{self.world.sim_cfg.get_ground_truth_service} and "
                f"{self.world.sim_cfg.inject_fault_service} available"
            )
        else:
            self.get_logger().info(
                "evaluation mode disabled: privileged ground-truth service not created"
            )

        # Actions.
        self.arm_server = ActionServer(
            self,
            FollowJointTrajectory,
            self.world.sim_cfg.arm_action_name,
            execute_callback=self._execute_arm_trajectory,
            cancel_callback=self._cancel_callback,
            callback_group=self._action_group,
        )
        self.gripper_server = ActionServer(
            self,
            GripperCommand,
            self.world.sim_cfg.gripper_action_name,
            execute_callback=self._execute_gripper_command,
            cancel_callback=self._cancel_callback,
            callback_group=self._action_group,
        )

        # Rendering worker (dedicated thread, separate mirror data and GL context).
        self._start_renderer()
        self._publish_safety(force=True)
        self._publish_diagnostics(force=True)

        self._tf_publish_stop.clear()
        self._tf_publish_thread = threading.Thread(
            target=self._tf_publish_loop, name="embodied_sim_tf_publisher", daemon=True
        )
        self._tf_publish_thread.start()
        self._physics_thread = threading.Thread(
            target=self._physics_loop, name="embodied_sim_physics", daemon=True
        )
        self._physics_thread.start()
        self.get_logger().info("sim_node running")

    # --------------------------------------------------------------- helpers
    def _log_tf_frames(self, snapshot: dict[str, Any]) -> None:
        static_children = {r["child_frame_id"] for r in snapshot["static"]}
        dynamic_children = {r["child_frame_id"] for r in snapshot["dynamic"]}
        all_children = static_children | dynamic_children
        parent_frames = {r["parent_frame_id"] for r in snapshot["static"] + snapshot["dynamic"]}
        roots = parent_frames - all_children
        self.get_logger().info(
            f"TF hierarchy: {len(static_children)} static frames, {len(dynamic_children)} dynamic "
            f"frames, roots={sorted(roots)}"
        )

    def _next_goal_id(self) -> str:
        with self._goal_counter_lock:
            self._goal_counter += 1
            generation = self.world.reset_generation
            return f"g{generation}-{self._goal_counter}"

    def _start_renderer(self) -> None:
        with self._render_lock:
            if not self.world.sim_cfg.rendering_worker or self.camera_rate_hz <= 0.0:
                return
            from .runtime_affinity import render_process_cpus

            if str(self.world.sim_cfg.renderer_backend) != "process":
                raise RuntimeError(
                    "validated headless rendering requires process-isolated backend, "
                    f"got {self.world.sim_cfg.renderer_backend!r}"
                )
            worker = ProcessRenderingWorker(
                None,  # live simulator model is intentionally never shared
                self.world.camera_cfg,
                self.world.calibration,
                on_frame=self._on_frame,
                camera_id=self.world.robot_map.camera_id,
                current_generation_getter=lambda: self.world.reset_generation,
                xml_text=self.world.xml_text,
                scenario_name=self.world.scenario_name,
                scenario_hash=self.world.scenario_hash,
                render_cpus=render_process_cpus(),
                startup_timeout_s=self.world.sim_cfg.renderer_startup_timeout_s,
                shutdown_timeout_s=self.world.sim_cfg.renderer_shutdown_timeout_s,
                start_method="spawn",
            )
            worker.start()
            self._renderer = worker
            self._next_camera_time_sim = self.world.sim_time_s
            self.get_logger().info(
                f"renderer: backend=process pid={worker.pid} cpus={render_process_cpus()}"
            )

    def _on_frame(self, frame: FrameBundle) -> None:
        frame_started = time.perf_counter()
        if self._reset_in_progress:
            with self._stats_lock:
                self._camera_frames_dropped_generation += 1
            return
        if frame.generation != self.world.reset_generation:
            with self._stats_lock:
                self._camera_frames_dropped_generation += 1
            return
        if frame.scenario_hash and frame.scenario_hash != self.world.scenario_hash:
            with self._stats_lock:
                self._camera_frames_dropped_scenario += 1
            return
        stamp_sim = frame.stamp_sim_s
        color_msg = make_image_msg(
            frame.rgb,
            "rgb8",
            stamp_sim_s=stamp_sim,
            frame_id=self.world.calibration.optical_frame_id,
        )
        depth_msg = make_image_msg(
            frame.depth,
            "32FC1",
            stamp_sim_s=stamp_sim,
            frame_id=self.world.calibration.optical_frame_id,
        )
        color_info = make_camera_info_msg(
            frame.calibration,
            stamp_sim_s=stamp_sim,
            frame_id=self.world.calibration.optical_frame_id,
        )
        depth_info = make_camera_info_msg(
            frame.calibration,
            stamp_sim_s=stamp_sim,
            frame_id=self.world.calibration.optical_frame_id,
        )
        if self.eval_mode and frame.snapshot_qpos is not None:
            self._store_eval_frame_snapshot(frame)
        self.color_pub.publish(color_msg)
        self.depth_pub.publish(depth_msg)
        self.color_info_pub.publish(color_info)
        self.depth_info_pub.publish(depth_info)
        now_wall = time.monotonic()
        sim_now = self.world.sim_time_s
        with self._stats_lock:
            self._camera_frames_published += 1
            self._camera_publish_times.append(now_wall)
            self._camera_last_obs_age_sim = max(0.0, sim_now - frame.stamp_sim_s)
            self._camera_last_obs_age_wall = max(0.0, now_wall - frame.submitted_monotonic_s)
            self._camera_last_publish_wall = now_wall
        self._warn_slow("camera_frame_publish", frame_started)

    def _cancel_callback(self, _goal_handle: Any) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _store_eval_frame_snapshot(self, frame: FrameBundle) -> None:
        stamp_ns = int(round(float(frame.stamp_sim_s) * 1_000_000_000.0))
        with self._eval_snapshot_lock:
            self._eval_frame_snapshots.append(
                (stamp_ns, int(frame.generation), frame.snapshot_qpos.copy())
            )

    def _eval_snapshot_for(self, stamp_sim_s: float, reset_generation: int) -> Any:
        target_ns = int(round(float(stamp_sim_s) * 1_000_000_000.0))
        with self._eval_snapshot_lock:
            for stamp_ns, generation, qpos in reversed(self._eval_frame_snapshots):
                if int(generation) != int(reset_generation):
                    continue
                if abs(int(stamp_ns) - target_ns) <= 2:
                    return qpos.copy()
        return None

    # ------------------------------------------------------------- publishing
    def _tf_publish_loop(self) -> None:
        """Publish dynamic TF off the physics thread so DDS backpressure cannot
        delay clock/joint-state safety publications and physics stepping."""
        while not self._tf_publish_stop.is_set():
            try:
                snapshot = self._tf_publish_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if snapshot is None:
                continue
            try:
                dynamic_msgs = [
                    transform_record_to_msg(record, snapshot["stamp_sim_s"])
                    for record in snapshot["dynamic"]
                ]
                if dynamic_msgs:
                    tf_started = time.perf_counter()
                    self.tf_broadcaster.sendTransform(dynamic_msgs)
                    self._warn_slow("tf_publish", tf_started)
            except Exception as exc:  # noqa: BLE001
                try:
                    self.get_logger().warning(
                        f"dynamic TF publish failed: {type(exc).__name__}: {exc}"
                    )
                except Exception:  # noqa: BLE001
                    pass

    def _publish_state(self, sim_time_s: float) -> None:
        phase_started = time.perf_counter()
        stamp = make_stamp(sim_time_s)
        self.clock_pub.publish(Clock(clock=stamp))
        self._warn_slow("clock_publish", phase_started)
        phase_started = time.perf_counter()
        robot_state = self.world.robot_state_snapshot()
        self.joint_pub.publish(make_joint_state_msg(robot_state, stamp_sim_s=sim_time_s))
        self._warn_slow("joint_state_publish", phase_started)
        phase_started = time.perf_counter()
        tf_snapshot = self.world.tf_snapshot()
        if tf_snapshot["dynamic"]:
            self._tf_publish_queue.put(tf_snapshot)
        self._warn_slow("tf_queue", phase_started)
        now_wall = time.monotonic()
        with self._stats_lock:
            if self._last_pub_wall is not None:
                self._tick_intervals.append(sim_time_s - self._last_pub_sim)
                self._wall_tick_intervals.append(now_wall - self._last_pub_wall)
            self._last_pub_sim = sim_time_s
            self._last_pub_wall = now_wall

    def _publish_safety(self, *, force: bool = False) -> None:
        snapshot = self.world.safety.snapshot()
        signature = (
            snapshot.state,
            snapshot.estop_engaged,
            snapshot.active_faults,
            snapshot.message,
        )
        sim_time = self.world.sim_time_s
        period = 1.0 / max(self.world.sim_cfg.safety_status_rate_hz, 0.1)
        due = sim_time - self._last_safety_publish_sim >= period
        if force or due or signature != self._last_safety_signature:
            self.safety_pub.publish(make_safety_status_msg(snapshot, stamp_sim_s=sim_time))
            self._last_safety_publish_sim = sim_time
            self._last_safety_signature = signature

    def _render_worker_stats(self) -> Any:
        with self._render_lock:
            worker = self._renderer
        if worker is None:
            return None
        return worker.stats()

    def _warn_slow(self, label: str, started_monotonic: float) -> None:
        elapsed = time.perf_counter() - float(started_monotonic)
        if elapsed >= 0.50:
            try:
                self.get_logger().warning(f"slow ROS/sim phase {label}: {elapsed:.3f} s")
            except Exception:  # noqa: BLE001
                pass

    def _timing_values(self) -> dict[str, Any]:
        now_wall = time.monotonic()
        sim_now = self.world.sim_time_s
        world_elapsed = max(1e-9, now_wall - self._wall_start)
        sim_elapsed = max(0.0, sim_now - self._sim_start)
        with self._stats_lock:
            wall_intervals = list(self._wall_tick_intervals)
            jitter = list(self._jitter_samples)
            pub_time = self._last_pub_wall
            camera_times = list(self._camera_publish_times)
            frames = self._camera_frames_published
            dropped_gen = self._camera_frames_dropped_generation
            dropped_scenario = self._camera_frames_dropped_scenario
            obs_age_sim = self._camera_last_obs_age_sim
            obs_age_wall = self._camera_last_obs_age_wall
        control_wall_hz = (
            (len(wall_intervals) - 1) / max(1e-9, sum(wall_intervals))
            if len(wall_intervals) > 1
            else 0.0
        )
        camera_rate = 0.0
        if len(camera_times) >= 2:
            span = camera_times[-1] - camera_times[0]
            if span > 1e-9:
                camera_rate = (len(camera_times) - 1) / span
        return {
            "wall_elapsed_s": world_elapsed,
            "sim_elapsed_s": sim_elapsed,
            "rtf_achieved": sim_elapsed / world_elapsed if world_elapsed > 0 else 0.0,
            "physics_steps_per_wall_second": (
                self.world.metrics.physics_steps / world_elapsed if world_elapsed > 0 else 0.0
            ),
            "control_frequency_sim_hz": 1.0 / self.world.control_period_s,
            "control_frequency_wall_hz": control_wall_hz,
            "jitter_mean_ms": (1000.0 * sum(jitter) / len(jitter) if jitter else 0.0),
            "jitter_max_ms": 1000.0 * max(jitter) if jitter else 0.0,
            "camera_rate_achieved_hz": camera_rate,
            "camera_frames_published": frames,
            "camera_frames_dropped_generation": dropped_gen,
            "camera_frames_dropped_scenario": dropped_scenario,
            "observation_age_sim_s": obs_age_sim,
            "observation_age_wall_s": obs_age_wall,
            "last_pub_wall": pub_time,
        }

    def _publish_diagnostics(self, *, force: bool = False) -> None:
        now_wall = time.monotonic()
        period_wall = 1.0 / max(self.world.sim_cfg.diagnostics_rate_hz, 0.1)
        if not force and now_wall - self._last_diag_publish_wall < period_wall:
            return
        self._last_diag_publish_wall = now_wall
        diag = self.world.diagnostics()
        timing = self._timing_values()
        worker_stats = self._render_worker_stats()
        safety_state = diag["safety"]["state"]
        sim_time = diag["sim_time_s"]
        array = DiagnosticArray()
        array.header.stamp = make_stamp(sim_time)

        def status(name: str, message: str, values: dict[str, Any], level: int = 0) -> None:
            item = DiagnosticStatus()
            item.level = bytes([int(level) & 0xFF])
            item.name = name
            item.hardware_id = "simulation"
            item.message = message
            item.values = [KeyValue(key=str(k), value=str(v)) for k, v in sorted(values.items())]
            array.status.append(item)

        if safety_state == "NOMINAL":
            sim_level = 0
        elif safety_state == "DEGRADED":
            sim_level = 1
        else:
            sim_level = 2
        status(
            "simulation",
            f"state=RUNNING scenario={diag['scenario']} safety={safety_state}",
            {
                "simulation_state": diag["simulation_state"],
                "scenario": diag["scenario"],
                "seed": diag["seed"],
                "scenario_hash": diag["scenario_hash"],
                "config_hash": diag["config_hash"],
                "sim_time_s": diag["sim_time_s"],
                "reset_generation": diag["reset_generation"],
                "model_version": diag["model_version"],
                "eval_mode": self.eval_mode,
                "reset_in_progress": self._reset_in_progress,
            },
            sim_level,
        )
        status(
            "simulation_timing",
            f"rtf_target={self.rtf:.3f} rtf_achieved={timing['rtf_achieved']:.3f}",
            {
                "physics_timestep_s": diag["timestep_s"],
                "physics_steps": diag["physics_steps"],
                "physics_steps_per_wall_second": round(timing["physics_steps_per_wall_second"], 3),
                "control_steps": diag["control_steps"],
                "control_period_sim_s": self.world.control_period_s,
                "control_frequency_sim_hz": timing["control_frequency_sim_hz"],
                "control_frequency_wall_hz": round(timing["control_frequency_wall_hz"], 3),
                "rtf_target": self.rtf,
                "rtf_achieved": round(timing["rtf_achieved"], 4),
                "control_jitter_mean_ms": round(timing["jitter_mean_ms"], 4),
                "control_jitter_max_ms": round(timing["jitter_max_ms"], 4),
                "wall_elapsed_s": round(timing["wall_elapsed_s"], 4),
                "sim_elapsed_s": round(timing["sim_elapsed_s"], 4),
                "physics_loop_error": self._physics_loop_error,
            },
        )
        status(
            "controllers",
            f"arm={diag['arm_controller_state']} gripper={diag['gripper_controller_state']}",
            {
                "arm_controller_state": diag["arm_controller_state"],
                "active_arm_goal_id": diag["active_arm_goal_id"] or "",
                "gripper_controller_state": diag["gripper_controller_state"],
                "active_gripper_goal_id": diag["active_gripper_goal_id"] or "",
                "gripper_width_m": round(diag["gripper_width_m"], 5),
                "gripper_effort_n": round(diag["gripper_effort_n"], 4),
                "last_arm_metrics": (
                    str(diag["last_arm_metrics"]) if diag["last_arm_metrics"] else ""
                ),
            },
        )
        status(
            "safety",
            f"state={safety_state} estop={diag['safety']['estop_engaged']}",
            {
                "safety_state": safety_state,
                "estop_engaged": diag["safety"]["estop_engaged"],
                "safety_reset_count": int(self.world.safety.reset_count),
                "active_faults": ",".join(diag["safety"]["active_faults"]),
                "estop_latency_s": diag["estop_latency_s"],
                "max_estop_latency_s": diag["max_estop_latency_s"],
                "last_cancel_latency_s": diag["last_cancel_latency_s"],
                "max_cancel_latency_s": diag["max_cancel_latency_s"],
                "contact_counts": str(diag["contacts"]["counts"]),
                "contact_faults": ",".join(sorted(diag["contacts"]["faults"])),
                "contact_max_force_n": diag["contacts"]["max_force_n"],
                "gripper_object_contact_count": diag["contacts"]["gripper_object_contact_count"],
                "gripper_object_contact_force_sum_n": diag["contacts"][
                    "gripper_object_contact_force_sum_n"
                ],
                "gripper_object_contact_force_max_n": diag["contacts"][
                    "gripper_object_contact_force_max_n"
                ],
            },
            sim_level,
        )
        render_values: dict[str, Any] = {
            "camera_rate_target_hz": self.camera_rate_hz,
            "camera_frames_published": timing["camera_frames_published"],
            "camera_frames_dropped_generation": timing["camera_frames_dropped_generation"],
            "camera_frames_dropped_scenario": timing["camera_frames_dropped_scenario"],
            "camera_publish_rate_hz": round(timing["camera_rate_achieved_hz"], 4),
            "observation_age_sim_s": round(timing["observation_age_sim_s"], 4),
            "observation_age_wall_s": round(timing["observation_age_wall_s"], 4),
        }
        if worker_stats is not None:
            render_values.update(
                {
                    "render_backend": worker_stats.backend,
                    "render_process_id": (
                        int(worker_stats.process_id) if worker_stats.process_id is not None else ""
                    ),
                    "render_worker_alive": worker_stats.worker_alive,
                    "render_worker_ready": worker_stats.worker_ready,
                    "render_startup_failed": worker_stats.startup_failed,
                    "render_startup_s": (
                        round(float(worker_stats.startup_s), 3)
                        if worker_stats.startup_s is not None
                        else ""
                    ),
                    "render_startup_error": worker_stats.startup_error,
                    "render_reload_count": worker_stats.reload_count,
                    "render_last_reload_s": (
                        round(float(worker_stats.last_reload_s), 3)
                        if worker_stats.last_reload_s is not None
                        else ""
                    ),
                    "render_worker_affinity": ",".join(str(cpu) for cpu in worker_stats.affinity),
                    "render_busy": worker_stats.busy,
                    "render_pending": worker_stats.pending,
                    "render_queue_depth": worker_stats.queue_depth,
                    "render_requests_received": worker_stats.requests_received,
                    "render_frames_rendered": worker_stats.frames_rendered,
                    "render_frames_published": worker_stats.frames_published,
                    "render_frames_dropped_superseded": worker_stats.frames_dropped_superseded,
                    "render_frames_dropped_stale_generation": (
                        worker_stats.frames_dropped_stale_generation
                    ),
                    "render_failures": worker_stats.render_failures,
                    "render_last_error": worker_stats.last_error,
                    "render_last_exit_code": (
                        int(worker_stats.last_exit_code)
                        if worker_stats.last_exit_code is not None
                        else ""
                    ),
                    "rgb_latency_ms": round(worker_stats.last_rgb_latency_ms, 3),
                    "depth_latency_ms": round(worker_stats.last_depth_latency_ms, 3),
                    "render_total_latency_ms": round(worker_stats.last_total_latency_ms, 3),
                }
            )
        else:
            render_values["render_worker_alive"] = False
        status(
            "rendering",
            f"camera_rate_target={self.camera_rate_hz:.2f} Hz frames={timing['camera_frames_published']}",
            render_values,
        )
        self.diag_pub.publish(array)

    # ---------------------------------------------------------- physics loop
    def _physics_loop(self) -> None:
        target_wall_dt = self.world.control_period_s / max(self.rtf, 1e-6)
        next_wall = time.monotonic()
        while not self._stop_event.is_set():
            try:
                iter_wall = time.monotonic()
                phase_started = time.perf_counter()
                self.world.control_step()
                self._warn_slow("physics_control_step", phase_started)
                sim_time = self.world.sim_time_s
                phase_started = time.perf_counter()
                self._publish_state(sim_time)
                self._warn_slow("publish_state_total", phase_started)
                phase_started = time.perf_counter()
                self._publish_safety()
                self._warn_slow("publish_safety_total", phase_started)
                phase_started = time.perf_counter()
                self._maybe_schedule_camera(sim_time)
                self._warn_slow("schedule_camera_total", phase_started)
                phase_started = time.perf_counter()
                self._publish_diagnostics()
                self._warn_slow("publish_diagnostics_total", phase_started)
                if self._last_tick_wall is not None:
                    interval = iter_wall - self._last_tick_wall
                    with self._stats_lock:
                        self._jitter_samples.append(abs(interval - target_wall_dt))
                self._last_tick_sim = sim_time
                self._last_tick_wall = iter_wall
                next_wall += target_wall_dt
                sleep = next_wall - time.monotonic()
                if sleep > 0.0:
                    self._stop_event.wait(sleep)
                else:
                    next_wall = time.monotonic()
            except Exception as exc:  # noqa: BLE001
                if self._stop_event.is_set():
                    break
                self._physics_loop_error = f"{type(exc).__name__}: {exc}"
                self.get_logger().error(f"physics loop error: {self._physics_loop_error}")
                time.sleep(0.05)

    def _maybe_schedule_camera(self, sim_time_s: float) -> None:
        if self.camera_rate_hz <= 0.0:
            return
        period = 1.0 / self.camera_rate_hz
        with self._render_lock:
            if self._reset_in_progress:
                return
            worker = self._renderer
            if worker is None:
                return
            if self._next_camera_time_sim is None:
                self._next_camera_time_sim = sim_time_s
            if sim_time_s + 1e-9 < self._next_camera_time_sim:
                return
            if self._next_camera_time_sim is not None:
                while self._next_camera_time_sim <= sim_time_s + 1e-9:
                    self._next_camera_time_sim += period
            snapshot = self.world.create_render_snapshot()
            snapshot.submitted_monotonic_s = time.monotonic()
            worker.submit(snapshot)

    # --------------------------------------------------------------- services
    def _handle_trigger_estop(self, request: Any, response: Any) -> Any:
        expected_count = (
            int(getattr(request, "expected_safety_reset_count", 0))
            if bool(getattr(request, "enforce_safety_reset_count", False))
            else None
        )
        ok, message, snapshot = self.world.trigger_estop_guarded(
            str(request.reason) or "unspecified", expected_count
        )
        self._publish_safety(force=True)
        response.success = bool(ok)
        response.message = f"safety state {snapshot.state}: {snapshot.message}" if ok else message
        return response

    def _handle_reset_safety(self, request: Any, response: Any) -> Any:
        ok, message = self.world.reset_safety(str(request.reason) or "unspecified")
        self._publish_safety(force=True)
        self._publish_diagnostics(force=True)
        response.success = bool(ok)
        response.message = message
        return response

    def _handle_reset_scenario(self, request: Any, response: Any) -> Any:
        if bool(request.enable_eval_mode) != self.eval_mode:
            response.success = False
            response.message = (
                "eval_mode is fixed at node startup; restart sim_node with matching eval_mode"
            )
            return response
        scenario_name = str(request.scenario_id) or None
        with self._reset_mutex:
            old_worker = None
            worker_to_reload = None
            # Notify observers before the potentially blocking model rebuild so
            # the independent safety monitor grants reset grace instead of
            # interpreting the service's model-swap pause as a stale stream.
            self._reset_in_progress = True
            self._publish_diagnostics(force=True)
            try:
                with self._render_lock:
                    report = self.world.reset(
                        scenario_name=scenario_name,
                        seed=int(request.seed),
                        preserve_clock=self.world.sim_cfg.preserve_monotonic_clock,
                    )
                    worker = self._renderer
                    self._next_camera_time_sim = None
                    if worker is not None and getattr(worker, "supports_model_reload", False):
                        worker_to_reload = worker
                    else:
                        old_worker = worker
                        self._renderer = None
                with self._stats_lock:
                    self._last_tick_sim = self.world.sim_time_s
                    self._tick_intervals.clear()
                    self._wall_tick_intervals.clear()
                    self._jitter_samples.clear()
                    self._camera_publish_times.clear()
                    self._wall_start = time.monotonic()
                    self._sim_start = self.world.sim_time_s
                if worker_to_reload is not None:
                    worker_to_reload.set_generation(int(self.world.reset_generation))
                    reloaded = worker_to_reload.reload_model(
                        self.world.xml_text,
                        camera_cfg=self.world.camera_cfg,
                        calibration=self.world.calibration,
                        camera_id=self.world.robot_map.camera_id,
                        scenario_name=self.world.scenario_name,
                        scenario_hash=self.world.scenario_hash,
                        enable_depth=True,
                    )
                    if not reloaded:
                        with self._render_lock:
                            self._renderer = None
                        try:
                            worker_to_reload.close(timeout_s=1.0)
                        except Exception:  # noqa: BLE001
                            pass
                        self._start_renderer()
                else:
                    if old_worker is not None:
                        old_worker.close(timeout_s=3.0)
                    self._start_renderer()
                self._reset_in_progress = False
                self._publish_safety(force=True)
                self._publish_diagnostics(force=True)
            except Exception as exc:  # noqa: BLE001
                self._reset_in_progress = False
                with self._render_lock:
                    if self._renderer is None:
                        try:
                            self._start_renderer()
                        except Exception:  # noqa: BLE001
                            pass
                try:
                    self._publish_diagnostics(force=True)
                except Exception:  # noqa: BLE001
                    pass
                response.success = False
                response.message = f"scenario reset failed: {type(exc).__name__}: {exc}"
                return response
        response.success = True
        response.message = (
            f"{report['message']}; scenario_hash={report['scenario_hash']} "
            f"config_hash={report['config_hash']} sim_time_s={report['sim_time_s']:.6f} "
            f"safety_state={report['safety_state']}"
        )
        return response

    def _handle_inject_sim_fault(self, request: Any, response: Any) -> Any:
        if not self.eval_mode:
            response.success = False
            response.message = "evaluation fault injection interface is disabled"
            return response
        fault_type = str(request.fault_type or "").strip().lower()
        try:
            if fault_type == "displace_object":
                orientation = (
                    [float(v) for v in request.orientation_xyzw]
                    if len(request.orientation_xyzw) in (0, 4)
                    and len(request.orientation_xyzw) != 0
                    else None
                )
                if len(request.orientation_xyzw) not in (0, 4):
                    raise ValueError("orientation_xyzw must be empty or have 4 values")
                details = self.world.eval_displace_object(
                    str(request.object_id),
                    [float(v) for v in request.position_m],
                    orientation,
                )
            elif fault_type == "set_object_velocity":
                linear = (
                    [float(v) for v in request.linear_velocity_m_s]
                    if request.linear_velocity_m_s
                    else None
                )
                angular = (
                    [float(v) for v in request.angular_velocity_rad_s]
                    if request.angular_velocity_rad_s
                    else None
                )
                if linear is not None and len(linear) != 3:
                    raise ValueError("linear_velocity_m_s must have 3 values")
                if angular is not None and len(angular) != 3:
                    raise ValueError("angular_velocity_rad_s must have 3 values")
                details = self.world.eval_set_object_velocity(
                    str(request.object_id),
                    linear_velocity_m_s=linear,
                    angular_velocity_rad_s=angular,
                )
            elif fault_type == "open_gripper":
                duration = float(request.duration_s) if float(request.duration_s) > 0.0 else 0.6
                details = self.world.eval_request_gripper_release(duration_s=duration)
            else:
                raise ValueError(f"unsupported evaluation fault_type {request.fault_type!r}")
        except Exception as exc:  # noqa: BLE001
            response.success = False
            response.message = f"evaluation fault injection failed: {type(exc).__name__}: {exc}"
            response.reset_generation = int(self.world.reset_generation)
            response.sim_time_s = float(self.world.sim_time_s)
            response.details_json = "{}"
            return response
        response.success = True
        response.message = (
            f"evaluation fault {fault_type!r} applied: reason={str(request.reason)[:160]!r}"
        )
        response.reset_generation = int(self.world.reset_generation)
        response.sim_time_s = float(self.world.sim_time_s)
        response.details_json = json.dumps(details, sort_keys=True, default=str)
        return response

    def _handle_get_ground_truth(self, request: Any, response: Any) -> Any:
        if not self.eval_mode or self._ground_truth_provider is None:
            response.success = False
            response.message = "privileged evaluation interface is disabled"
            return response
        from geometry_msgs.msg import Pose

        requested = [str(v) for v in request.object_ids]
        stamp_msg = request.image_stamp
        stamp_present = int(stamp_msg.sec) != 0 or int(stamp_msg.nanosec) != 0
        include_masks = bool(request.include_instance_masks)
        if include_masks or stamp_present:
            try:
                mask_snapshot = self._ground_truth_provider.get_ground_truth_masks(
                    requested or None,
                    image_stamp_s=(stamp_to_seconds(stamp_msg) if stamp_present else None),
                    reset_generation=(int(request.reset_generation) if stamp_present else None),
                    include_regions=True,
                )
            except Exception as exc:  # noqa: BLE001
                response.success = False
                response.message = f"mask snapshot unavailable: {type(exc).__name__}: {exc}"
                return response
            mask_objects = mask_snapshot["objects"]
            if requested:
                found = {obj["object_id"] for obj in mask_objects}
                missing = [oid for oid in requested if oid not in found]
                if missing:
                    response.success = False
                    response.message = f"unknown object ids: {', '.join(sorted(missing))}"
                    return response
            response.success = True
            response.object_ids = []
            response.labels = []
            response.poses = []
            response.categories = []
            response.colors = []
            response.visibility_groups = []
            response.visible_fraction = []
            response.border_truncated = []
            response.mask_rle_offsets = []
            flat_counts: list[int] = []
            for obj in mask_objects:
                response.object_ids.append(obj["object_id"])
                response.labels.append(obj["label"])
                response.categories.append(obj["category"])
                response.colors.append(obj["color"])
                response.visibility_groups.append(obj["visibility_group"])
                response.visible_fraction.append(float(obj["visible_fraction"]))
                response.border_truncated.append(bool(obj["border_truncated"]))
                response.mask_rle_offsets.append(len(flat_counts))
                flat_counts.extend(int(v) for v in obj["mask_rle_counts"])
                pose = Pose()
                position = obj["position_m"]
                orientation = obj["orientation_xyzw"]
                pose.position.x = float(position[0])
                pose.position.y = float(position[1])
                pose.position.z = float(position[2])
                pose.orientation.x = float(orientation[0])
                pose.orientation.y = float(orientation[1])
                pose.orientation.z = float(orientation[2])
                pose.orientation.w = float(orientation[3])
                response.poses.append(pose)
            response.mask_rle_offsets.append(len(flat_counts))
            response.mask_rle_counts = flat_counts
            response.mask_width = int(mask_snapshot["width"])
            response.mask_height = int(mask_snapshot["height"])
            response.stamp = make_stamp(float(mask_snapshot["sim_time_s"]))
            response.frame_id = str(mask_snapshot["frame_id"])
            response.reset_generation = int(mask_snapshot["reset_generation"])
            response.object_metadata_json = [
                json.dumps(
                    {
                        "static": bool(obj.get("static", False)),
                        "geometry": dict(obj.get("geometry", {})),
                        "velocity": dict(obj.get("velocity", {})),
                    },
                    sort_keys=True,
                )
                for obj in mask_objects
            ]
            response.target_regions_json = [
                json.dumps(dict(region), sort_keys=True)
                for region in (mask_snapshot.get("target_regions", []) or [])
            ]
            response.message = str(mask_snapshot["message"])
            return response
        snapshot = self._ground_truth_provider.get_ground_truth(requested or None)
        objects = snapshot["objects"]
        if requested:
            found = {obj["object_id"] for obj in objects}
            missing = [oid for oid in requested if oid not in found]
            if missing:
                response.success = False
                response.message = f"unknown object ids: {', '.join(sorted(missing))}"
                return response
        response.success = True
        response.object_ids = []
        response.labels = []
        response.poses = []
        response.categories = []
        response.colors = []
        for obj in objects:
            response.object_ids.append(obj["object_id"])
            response.labels.append(obj["label"])
            response.categories.append(str(obj.get("category", "") or ""))
            response.colors.append(str(obj.get("color", "") or ""))
            pose = Pose()
            position = obj["pose"]["position_m"]
            orientation = obj["pose"]["orientation_xyzw"]
            pose.position.x = float(position[0])
            pose.position.y = float(position[1])
            pose.position.z = float(position[2])
            pose.orientation.x = float(orientation[0])
            pose.orientation.y = float(orientation[1])
            pose.orientation.z = float(orientation[2])
            pose.orientation.w = float(orientation[3])
            response.poses.append(pose)
        response.stamp = make_stamp(float(snapshot["sim_time_s"]))
        response.frame_id = self.world.sim_cfg.world_frame
        response.reset_generation = int(snapshot["reset_generation"])
        response.object_metadata_json = [
            json.dumps(
                {
                    "static": bool(obj.get("static", False)),
                    "geometry": dict(obj.get("geometry", {})),
                    "velocity": dict(obj.get("velocity", {})),
                },
                sort_keys=True,
            )
            for obj in objects
        ]
        response.target_regions_json = [
            json.dumps(dict(region), sort_keys=True)
            for region in (snapshot.get("target_regions", []) or [])
        ]
        response.message = (
            f"sim_time_s={snapshot['sim_time_s']:.6f} "
            f"reset_generation={snapshot['reset_generation']} "
            f"scenario_id={snapshot['scenario_id']}"
        )
        return response

    # ---------------------------------------------------------------- actions
    def _execute_arm_trajectory(self, goal_handle: Any) -> FollowJointTrajectory.Result:
        result = FollowJointTrajectory.Result()
        request = goal_handle.request
        trajectory = request.trajectory
        goal_id = self._next_goal_id()
        try:
            if request.component_path_tolerance or request.component_goal_tolerance:
                raise TrajectoryError(ERROR_INVALID_GOAL, "component tolerances are not supported")
            points: list[TrajectoryPoint] = []
            for point in trajectory.points:
                positions = tuple(float(v) for v in point.positions)
                point_velocities = tuple(float(v) for v in point.velocities)
                point_accelerations = tuple(float(v) for v in point.accelerations)
                points.append(
                    TrajectoryPoint(
                        positions=positions,
                        time_from_start_s=duration_to_seconds(point.time_from_start),
                        velocities=point_velocities or None,
                        accelerations=point_accelerations or None,
                    )
                )
            stamp = trajectory.header.stamp
            header_time = (
                stamp_to_seconds(stamp)
                if (int(stamp.sec) != 0 or int(stamp.nanosec) != 0)
                else None
            )
            path_tolerances = [
                (str(tol.name), float(tol.position)) for tol in request.path_tolerance
            ]
            goal_tolerances = [
                (str(tol.name), float(tol.position)) for tol in request.goal_tolerance
            ]
            goal_time = duration_to_seconds(request.goal_time_tolerance)
            self.world.submit_arm_goal(
                goal_id,
                list(trajectory.joint_names),
                points,
                header_timestamp_s=header_time,
                path_tolerances=path_tolerances,
                goal_tolerances=goal_tolerances,
                goal_time_tolerance_s=goal_time,
            )
        except TrajectoryError as exc:
            result.error_code = int(exc.code)
            result.error_string = exc.message
            goal_handle.abort()
            return result
        except Exception as exc:  # noqa: BLE001
            result.error_code = ERROR_INVALID_GOAL
            result.error_string = f"goal validation failed: {type(exc).__name__}: {exc}"
            goal_handle.abort()
            return result

        last_feedback_sim = -1e9
        wall_deadline = time.monotonic() + max(
            10.0,
            (self.world.robot_cfg.max_execution_timeout_s + 10.0) / max(self.rtf, 0.05),
        )
        outcome = None
        cancel_sent = False
        while outcome is None:
            if goal_handle.is_cancel_requested and not cancel_sent:
                self.world.cancel_arm_goal(goal_id)
                cancel_sent = True
            outcome = self.world.wait_arm_outcome(goal_id, timeout_wall_s=0.01)
            if outcome is not None:
                break
            if time.monotonic() > wall_deadline:
                self.world.cancel_arm_goal(goal_id)
                outcome = self.world.wait_arm_outcome(goal_id, timeout_wall_s=1.0)
                if outcome is None:
                    result.error_code = ERROR_GOAL_TOLERANCE_VIOLATED
                    result.error_string = "action watchdog timeout waiting for physics loop"
                    goal_handle.abort()
                    return result
                break
            snapshot = self.world.arm_feedback_snapshot()
            if snapshot is not None and snapshot["goal_id"] == goal_id:
                feedback_sim = snapshot["sim_time_s"]
                if (
                    feedback_sim - last_feedback_sim
                    >= self.world.robot_cfg.feedback_publish_period_s - 1e-9
                ):
                    last_feedback_sim = feedback_sim
                    feedback = FollowJointTrajectory.Feedback()
                    feedback.header.stamp = make_stamp(feedback_sim)
                    feedback.joint_names = list(snapshot["joint_names"])
                    feedback.desired.positions = [float(v) for v in snapshot["desired_positions"]]
                    feedback.desired.velocities = [float(v) for v in snapshot["desired_velocities"]]
                    feedback.actual.positions = [float(v) for v in snapshot["actual_positions"]]
                    feedback.actual.velocities = [float(v) for v in snapshot["actual_velocities"]]
                    feedback.error.positions = [float(v) for v in snapshot["error_positions"]]
                    try:
                        goal_handle.publish_feedback(feedback)
                    except Exception:  # noqa: BLE001
                        pass
        result.error_code = int(outcome.error_code)
        result.error_string = str(outcome.error_string)
        if outcome.status == "SUCCEEDED":
            goal_handle.succeed()
        elif outcome.status == "CANCELED":
            goal_handle.canceled()
        else:
            if outcome.status == "CANCELLED_BY_RESET":
                result.error_code = ERROR_INVALID_GOAL
                result.error_string = "trajectory canceled by scenario reset"
            goal_handle.abort()
        return result

    def _execute_gripper_command(self, goal_handle: Any) -> GripperCommand.Result:
        result = GripperCommand.Result()
        request = goal_handle.request
        goal_id = self._next_goal_id()
        current_width = self.world.gripper_width_m()
        try:
            self.world.submit_gripper_goal(
                goal_id,
                float(request.command.position),
                float(request.command.max_effort),
            )
        except TrajectoryError:
            result.position = float(current_width)
            result.effort = 0.0
            result.stalled = False
            result.reached_goal = False
            goal_handle.abort()
            self.get_logger().warning(f"gripper goal {goal_id} rejected: invalid command")
            return result
        except Exception:  # noqa: BLE001
            result.position = float(current_width)
            result.effort = 0.0
            result.stalled = False
            result.reached_goal = False
            goal_handle.abort()
            return result
        wall_timeout = max(5.0, 2.0 * self.world.robot_cfg.gripper_default_timeout + 5.0)
        outcome = None
        cancel_sent = False
        while outcome is None:
            if goal_handle.is_cancel_requested and not cancel_sent:
                self.world.cancel_gripper_goal(goal_id)
                cancel_sent = True
            outcome = self.world.wait_gripper_outcome(goal_id, timeout_wall_s=0.01)
            if outcome is not None:
                break
            wall_timeout -= 0.01
            if wall_timeout <= 0.0:
                self.world.cancel_gripper_goal(goal_id)
                outcome = self.world.wait_gripper_outcome(goal_id, timeout_wall_s=1.0)
                if outcome is None:
                    result.position = float(self.world.gripper_width_m())
                    result.effort = 0.0
                    result.stalled = False
                    result.reached_goal = False
                    goal_handle.abort()
                    return result
                break
        result.position = float(outcome.position_m)
        result.effort = float(outcome.effort_n)
        result.stalled = bool(outcome.stalled)
        result.reached_goal = bool(outcome.reached_goal)
        if outcome.status in ("reached", "stalled"):
            goal_handle.succeed()
        elif outcome.status in ("canceled", "canceled_by_reset"):
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result

    # --------------------------------------------------------------- shutdown
    def shutdown(self) -> None:
        if self._shutdown_complete:
            return
        self._shutdown_complete = True
        # Request cancellation of any active goal and let the physics thread
        # publish final outcomes before stopping publications.
        try:
            self.world.cancel_arm_goal()
            self.world.cancel_gripper_goal()
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.03)
        self._stop_event.set()
        thread = self._physics_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        self._tf_publish_stop.set()
        tf_thread = self._tf_publish_thread
        if tf_thread is not None and tf_thread.is_alive():
            tf_thread.join(timeout=1.5)
        with self._render_lock:
            worker = self._renderer
            self._renderer = None
        if worker is not None:
            try:
                worker.close(timeout_s=self.world.sim_cfg.renderer_shutdown_timeout_s)
            except Exception:  # noqa: BLE001
                pass
        try:
            self.arm_server.destroy()
            self.gripper_server.destroy()
        except Exception:  # noqa: BLE001
            pass
        self.get_logger().info("sim_node shut down")


def main(args: list[str] | None = None) -> None:
    from .runtime_affinity import configure_safety_core_affinity

    stop_event = threading.Event()

    def _request_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    affinity_report = configure_safety_core_affinity()
    rclpy.init(args=args)
    # Install shutdown handlers after rclpy initialization so publications remain
    # valid while the physics and rendering threads stop cleanly.
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    node: SimNode | None = None
    executor: MultiThreadedExecutor | None = None
    spin_thread: threading.Thread | None = None
    try:
        node = SimNode()
        if affinity_report.get("enabled"):
            node.get_logger().info(
                "safety-core placement: sim_node physics/state on CPU "
                f"{affinity_report['safety_cpu']}, rendering on CPUs "
                f"{affinity_report['render_cpus']}"
            )
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)

        def _spin_executor() -> None:
            try:
                executor.spin()
            except Exception:  # noqa: BLE001
                pass

        spin_thread = threading.Thread(target=_spin_executor, name="sim_node_ros_spin", daemon=True)
        spin_thread.start()
        try:
            while rclpy.ok() and not stop_event.wait(0.1):
                pass
        finally:
            executor.shutdown(timeout_sec=2.0)
            spin_thread.join(timeout=2.0)
            node.shutdown()
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        if node is not None:
            try:
                node.get_logger().fatal(f"sim_node failed: {type(exc).__name__}: {exc}")
            except Exception:  # noqa: BLE001
                pass
        else:
            print(f"sim_node failed to start: {type(exc).__name__}: {exc}")
        raise
    finally:
        # Launch may deliver SIGINT both to the process group and by
        # forwarding from the parent; ignore duplicate SIGINT during cleanup.
        try:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except Exception:  # noqa: BLE001
            pass
        if node is not None:
            try:
                node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
