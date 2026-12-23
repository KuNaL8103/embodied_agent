"""ROS 2 event-driven RGB-D scene understanding node.

Exposes ``/scene/update`` (UpdateScene action), ``/scene/graph``, ``/scene/markers``,
``/scene/diagnostics`` and ``/scene/get_graph``. Requests open-vocabulary
perception through the existing ``/perception/detect`` action and consumes only
synchronized camera-derived observations, timestamp-correct TF transforms, and
legitimate robot joint state. It never queries privileged simulator state.
"""

from __future__ import annotations

import json
import math
import os
import signal
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .collision import collision_payload_json
from .configuration import SceneConfig, SceneConfigError, load_scene_config
from .geometry import RigidTransform
from .graph import (
    FRESHNESS_CURRENT,
    FRESHNESS_RESET_INVALIDATED,
    FRESHNESS_STABLE_AGED,
    FRESHNESS_STALE,
    FRESHNESS_TF_UNAVAILABLE,
    SceneGraphModel,
)
from .obstacles import RobotExclusionModel, build_robot_exclusion_model
from .pipeline import SceneObservationInput, SceneUnderstandingPipeline, SceneUpdateOutcome
from .ros_conversions import (
    empty_marker_array_delete_all,
    parse_perception_result_message,
    scene_graph_to_marker_array,
    scene_graph_to_ros_message,
)
from .ros_transforms import (
    TfLookupError,
    TransformStore,
    link_poses_dict,
    transform_motion,
)


@dataclass
class _JointSample:
    stamp_sim_s: float
    positions: tuple[float, ...]
    gripper_width_m: float | None


@dataclass
class _ObservationContext:
    bundle: Any
    observation_id: str
    stamp_sim_s: float
    reset_generation: int
    optical_frame_id: str
    camera_info: dict[str, Any]
    transform_world_optical: RigidTransform
    transform_base_from_world: RigidTransform
    camera_link_world: RigidTransform
    robot_exclusion_model: RobotExclusionModel
    robot_link_poses_world: dict[str, Any]
    joint_sample: _JointSample
    capture_wall_monotonic_s: float
    received_wall_s: float


class _UpdateError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        completion_status: str = "FAILED",
        graph: SceneGraphModel | None = None,
        warnings: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.completion_status = str(completion_status)
        self.graph = graph
        self.warnings = list(warnings or [])
        self.metadata = dict(metadata or {})


class SceneNode:
    """Thin ROS 2 action/service wrapper around the ROS-independent scene pipeline."""

    def __init__(self, parameter_overrides: dict[str, Any] | None = None) -> None:
        import yaml
        from diagnostic_msgs.msg import DiagnosticArray
        from rclpy.action import ActionClient, ActionServer
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import CameraInfo, Image, JointState
        from tf2_msgs.msg import TFMessage

        from embodied_interfaces.action import DetectObjects, UpdateScene
        from embodied_interfaces.srv import GetSceneGraph
        from embodied_perception.configuration import load_perception_config
        from embodied_perception.observation_buffer import ObservationBuffer

        overrides = [
            Parameter(name, value=value)
            for name, value in sorted((parameter_overrides or {}).items())
        ]
        self.node = Node("scene_node", parameter_overrides=overrides)
        # High-rate observation/state callbacks run on a dedicated lightweight
        # single-threaded executor.  Keeping them off the action executor avoids
        # Python MultiThreadedExecutor busy-spinning on ready subscriptions
        # while the long scene-update callback is in flight.
        self.io_node = Node(f"scene_node_io_{os.getpid()}_{id(self)}")
        self._io_executor = SingleThreadedExecutor()
        self._io_executor.add_node(self.io_node)
        for name, default in (
            ("config_dir", ""),
            ("scene_config", ""),
            ("perception_config", ""),
            ("resource_profile", ""),
            ("detect_action", ""),
            ("graph_topic", ""),
            ("markers_topic", ""),
            ("diagnostics_topic", ""),
            ("get_graph_service", ""),
            ("update_action", ""),
            ("observation_wait_timeout_s", -1.0),
            ("perception_timeout_s", -1.0),
            ("joint_state_max_time_offset_s", 0.05),
            ("action_result_timeout_margin_s", -1.0),
            ("collect_point_clouds", False),
            ("color_topic", ""),
            ("depth_topic", ""),
            ("color_info_topic", ""),
            ("depth_info_topic", ""),
            ("clock_topic", ""),
            ("sim_diagnostics_topic", ""),
            ("joint_states_topic", ""),
            ("tf_topic", ""),
            ("tf_static_topic", ""),
        ):
            self.node.declare_parameter(name, default)
        config_dir_raw = str(self.node.get_parameter("config_dir").value or "")
        scene_config_file = str(self.node.get_parameter("scene_config").value or "") or None
        perception_config_file = (
            str(self.node.get_parameter("perception_config").value or "") or None
        )
        config_dir = Path(config_dir_raw) if config_dir_raw else None
        self.config: SceneConfig = load_scene_config(config_dir, config_file=scene_config_file)
        self.config_dir = str(config_dir or self.config.config_path.rsplit("/", 1)[0])
        try:
            p_cfg_dir = Path(config_dir) if config_dir is not None else Path(self.config_dir)
            self.perception_config = load_perception_config(
                p_cfg_dir, config_file=perception_config_file
            )
        except Exception as exc:  # noqa: BLE001
            raise SceneConfigError(f"failed to load perception configuration: {exc}") from exc
        profile_param = str(self.node.get_parameter("resource_profile").value or "")
        self.resource_profile = profile_param or self.config.perception_interface.resource_profile
        self.detect_action = (
            str(self.node.get_parameter("detect_action").value or "")
            or self.config.perception_interface.detect_action
        )
        self.graph_topic = (
            str(self.node.get_parameter("graph_topic").value or "")
            or self.config.outputs["graph_topic"]
        )
        self.markers_topic = (
            str(self.node.get_parameter("markers_topic").value or "")
            or self.config.outputs["markers_topic"]
        )
        self.diagnostics_topic = (
            str(self.node.get_parameter("diagnostics_topic").value or "")
            or self.config.outputs["diagnostics_topic"]
        )
        self.get_graph_service_name = (
            str(self.node.get_parameter("get_graph_service").value or "")
            or self.config.outputs["get_graph_service"]
        )
        self.update_action_name = (
            str(self.node.get_parameter("update_action").value or "")
            or self.config.outputs["update_action"]
        )
        wait_override = float(self.node.get_parameter("observation_wait_timeout_s").value)
        self.observation_wait_timeout_s = (
            wait_override
            if wait_override >= 0.0
            else float(self.config.perception_interface.observation_wait_timeout_s)
        )
        timeout_override = float(self.node.get_parameter("perception_timeout_s").value)
        if timeout_override >= 0.0:
            if timeout_override <= 0.0 or timeout_override > float(
                self.config.perception_interface.max_timeout_s
            ):
                raise SceneConfigError("perception_timeout_s must be in (0, max_timeout_s]")
            self.perception_timeout_s = timeout_override
        else:
            self.perception_timeout_s = float(self.config.perception_interface.default_timeout_s)
        self.joint_state_max_time_offset_s = float(
            self.node.get_parameter("joint_state_max_time_offset_s").value
        )
        margin_override = float(self.node.get_parameter("action_result_timeout_margin_s").value)
        self.action_result_timeout_margin_s = (
            max(0.0, margin_override)
            if margin_override >= 0.0
            else float(self.config.perception_interface.action_result_timeout_margin_s)
        )
        self.collect_point_clouds = bool(self.node.get_parameter("collect_point_clouds").value)
        self.color_topic = (
            str(self.node.get_parameter("color_topic").value or "") or self.config.rgbd.color_topic
        )
        self.depth_topic = (
            str(self.node.get_parameter("depth_topic").value or "") or self.config.rgbd.depth_topic
        )
        self.color_info_topic = (
            str(self.node.get_parameter("color_info_topic").value or "")
            or self.config.rgbd.color_info_topic
        )
        self.depth_info_topic = (
            str(self.node.get_parameter("depth_info_topic").value or "")
            or self.config.rgbd.depth_info_topic
        )
        self.clock_topic = (
            str(self.node.get_parameter("clock_topic").value or "") or self.config.rgbd.clock_topic
        )
        self.raw_diagnostics_topic = (
            str(self.node.get_parameter("sim_diagnostics_topic").value or "")
            or self.config.rgbd.diagnostics_topic
        )
        self.joint_states_topic = (
            str(self.node.get_parameter("joint_states_topic").value or "")
            or self.config.rgbd.joint_states_topic
        )
        self.tf_topic = (
            str(self.node.get_parameter("tf_topic").value or "") or self.config.rgbd.tf_topic
        )
        self.tf_static_topic = (
            str(self.node.get_parameter("tf_static_topic").value or "")
            or self.config.rgbd.tf_static_topic
        )
        raw_robot = yaml.safe_load(
            (Path(self.config_dir) / "robot.yaml").read_text(encoding="utf-8")
        )
        self.arm_joint_names = [str(v) for v in raw_robot["robot"]["ros_joint_names"]]
        self.gripper_joint_names = [str(v) for v in raw_robot["robot"]["ros_gripper_joints"]]
        self.log = self.node.get_logger()

        self.buffer = ObservationBuffer(self.perception_config.rgbd)
        self.tf_store = TransformStore(
            root_frame=self.config.coordinates.scene_frame,
            max_time_offset_s=float(self.config.freshness.tf_max_time_offset_s),
            # 100 Hz state publication x 20 s covers long CPU-only perception
            # and observation-buffer stalls without losing capture-time TF.
            dynamic_history_per_frame=2000,
        )
        self.pipeline = SceneUnderstandingPipeline(self.config)
        self._callback_group = ReentrantCallbackGroup()
        self._state_lock = threading.RLock()
        self._update_lock = threading.Lock()
        self._active_update_id: str | None = None
        self._shutdown_event = threading.Event()
        self._request_counter = 0
        self._joint_history: deque[_JointSample] = deque(maxlen=4000)
        self._latest_graph: SceneGraphModel | None = None
        self._latest_graph_message: Any = None
        self._latest_outcome: SceneUpdateOutcome | None = None
        self._latest_update_monotonic_s: float | None = None
        self._latest_update_wall_latency_s: float | None = None
        self._latest_failure_code: str = ""
        self._latest_stage_timings_s: dict[str, float] = {}
        self._latest_object_count = 0
        self._latest_unknown_count = 0
        self._latest_relation_count = 0
        self._latest_rejected_count = 0
        self._latest_observation_age_sim_s: float | None = None
        self._latest_observation_age_wall_s: float | None = None
        self._latest_tf_provenance = ""
        self._reset_generation: int = 0
        self._reset_generation_known = False
        self._last_failure_count = 0

        # Subscriptions.
        camera_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        info_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        reliable_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        tf_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=100,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        tf_static_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=100,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        joint_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._subscriptions = [
            self.io_node.create_subscription(
                Image,
                self.color_topic,
                self._on_color_image,
                camera_qos,
            ),
            self.io_node.create_subscription(
                Image,
                self.depth_topic,
                self._on_depth_image,
                camera_qos,
            ),
            self.io_node.create_subscription(
                CameraInfo,
                self.color_info_topic,
                self._on_color_info,
                info_qos,
            ),
            self.io_node.create_subscription(
                CameraInfo,
                self.depth_info_topic,
                self._on_depth_info,
                info_qos,
            ),
            self.io_node.create_subscription(
                Clock,
                self.clock_topic,
                self._on_clock,
                reliable_qos,
            ),
            self.io_node.create_subscription(
                DiagnosticArray,
                self.raw_diagnostics_topic,
                self._on_diagnostics,
                reliable_qos,
            ),
            self.io_node.create_subscription(
                JointState,
                self.joint_states_topic,
                self._on_joint_state,
                joint_qos,
            ),
            self.io_node.create_subscription(
                TFMessage,
                self.tf_topic,
                self._on_tf,
                tf_qos,
            ),
            self.io_node.create_subscription(
                TFMessage,
                self.tf_static_topic,
                self._on_tf_static,
                tf_static_qos,
            ),
        ]

        self._io_thread = threading.Thread(
            target=self._spin_io_executor, name="scene_node_io_spin", daemon=True
        )
        self._io_thread.start()

        graph_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        marker_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        diag_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        from embodied_interfaces.msg import SceneGraph

        self.graph_pub = self.node.create_publisher(SceneGraph, self.graph_topic, graph_qos)
        from visualization_msgs.msg import MarkerArray

        self.markers_pub = self.node.create_publisher(MarkerArray, self.markers_topic, marker_qos)
        self.diagnostics_pub = self.node.create_publisher(
            DiagnosticArray, self.diagnostics_topic, diag_qos
        )
        self.detect_client = ActionClient(
            self.node,
            DetectObjects,
            self.detect_action,
            callback_group=self._callback_group,
        )
        self.update_server = ActionServer(
            self.node,
            UpdateScene,
            self.update_action_name,
            execute_callback=self._execute_update,
            cancel_callback=self._cancel_callback,
            callback_group=self._callback_group,
        )
        self.get_graph_srv = self.node.create_service(
            GetSceneGraph,
            self.get_graph_service_name,
            self._handle_get_graph,
            callback_group=self._callback_group,
        )
        self._last_diag_publish_wall = 0.0
        self._diag_timer = self.node.create_timer(
            max(0.2, float(self.config.node.diagnostics_publish_period_s)),
            self._on_diag_timer,
            callback_group=self._callback_group,
        )
        self.log.info(
            f"scene_node ready: action={self.update_action_name} graph={self.graph_topic} "
            f"markers={self.markers_topic} get_graph={self.get_graph_service_name} "
            f"perception_action={self.detect_action} profile={self.resource_profile} "
            f"frame={self.config.coordinates.scene_frame}"
        )

    # ------------------------------------------------------------- callbacks
    def _on_color_image(self, message: Any) -> None:
        from embodied_perception.ros_conversions import parse_rgb_image_message
        from embodied_perception.types import PerceptionError

        try:
            rgb, meta = parse_rgb_image_message(message)
            self.buffer.ingest_color_image(
                rgb,
                stamp_sim_s=meta["stamp_sim_s"],
                frame_id=meta["frame_id"],
                width=meta["width"],
                height=meta["height"],
            )
        except PerceptionError as exc:
            self.log.warning(f"color observation rejected: {exc.code}: {exc.message}")
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"color observation parse failed: {type(exc).__name__}: {exc}")

    def _on_depth_image(self, message: Any) -> None:
        from embodied_perception.ros_conversions import parse_depth_image_message
        from embodied_perception.types import PerceptionError

        try:
            depth, meta = parse_depth_image_message(message)
            self.buffer.ingest_depth_image(
                depth,
                stamp_sim_s=meta["stamp_sim_s"],
                frame_id=meta["frame_id"],
                width=meta["width"],
                height=meta["height"],
            )
        except PerceptionError as exc:
            self.log.warning(f"depth observation rejected: {exc.code}: {exc.message}")
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"depth observation parse failed: {type(exc).__name__}: {exc}")

    def _on_color_info(self, message: Any) -> None:
        from embodied_perception.ros_conversions import parse_camera_info_message
        from embodied_perception.types import PerceptionError

        try:
            info = parse_camera_info_message(message)
            self.buffer.ingest_color_camera_info(
                info, stamp_sim_s=info["stamp_sim_s"], frame_id=info["frame_id"]
            )
        except PerceptionError as exc:
            self.log.warning(f"color camera info rejected: {exc.code}: {exc.message}")
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"color camera info parse failed: {type(exc).__name__}: {exc}")

    def _on_depth_info(self, message: Any) -> None:
        from embodied_perception.ros_conversions import parse_camera_info_message
        from embodied_perception.types import PerceptionError

        try:
            info = parse_camera_info_message(message)
            self.buffer.ingest_depth_camera_info(
                info, stamp_sim_s=info["stamp_sim_s"], frame_id=info["frame_id"]
            )
        except PerceptionError as exc:
            self.log.warning(f"depth camera info rejected: {exc.code}: {exc.message}")
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"depth camera info parse failed: {type(exc).__name__}: {exc}")

    def _on_clock(self, message: Any) -> None:
        from embodied_perception.ros_conversions import stamp_to_seconds

        try:
            self.buffer.update_sim_time(stamp_to_seconds(message.clock))
        except Exception:  # noqa: BLE001
            pass

    def _on_diagnostics(self, message: Any) -> None:
        try:
            for status in message.status:
                if str(status.name) != "simulation":
                    continue
                values = {str(kv.key): str(kv.value) for kv in status.values}
                raw = values.get("reset_generation")
                if raw is not None and raw != "":
                    generation = int(float(raw))
                    self._handle_reset_generation(generation)
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"diagnostics parse failed: {type(exc).__name__}: {exc}")

    def _handle_reset_generation(self, generation: int) -> None:
        generation = int(generation)
        if generation < 0:
            return
        self.buffer.set_reset_generation(generation)
        invalidated_graph: SceneGraphModel | None = None
        changed = False
        with self._state_lock:
            history_generation_changed = (
                not self._reset_generation_known or generation != self._reset_generation
            )
            if self._reset_generation_known and generation != self._reset_generation:
                changed = True
            previous = self._reset_generation
            self._reset_generation = generation
            self._reset_generation_known = True
            if history_generation_changed:
                # Clear joint samples only when the generation actually changes;
                # repeated diagnostics with the same generation must retain history.
                self._joint_history.clear()
            if changed:
                invalidated_graph = self.pipeline.invalidate_current_graph(
                    reset_generation=generation,
                    reason=f"simulator reset generation changed {previous} -> {generation}",
                )
                if invalidated_graph is not None:
                    self._latest_graph = invalidated_graph
                    self._latest_graph_message = scene_graph_to_ros_message(invalidated_graph)
        if changed:
            self.log.info(f"scene graph invalidated by reset generation change -> {generation}")
            if invalidated_graph is not None:
                self._publish_graph_and_markers(invalidated_graph)
            else:
                try:
                    self.markers_pub.publish(empty_marker_array_delete_all())
                except Exception:  # noqa: BLE001
                    pass
            self._publish_diagnostics(force=True)

    def _on_joint_state(self, message: Any) -> None:
        try:
            from embodied_perception.ros_conversions import stamp_to_seconds

            stamp = stamp_to_seconds(message.header.stamp)
            positions = {
                str(name): float(value)
                for name, value in zip(message.name, message.position, strict=False)
            }
            if not all(name in positions for name in self.arm_joint_names):
                return
            arm = tuple(float(positions[name]) for name in self.arm_joint_names)
            if not all(math.isfinite(v) for v in arm):
                return
            width = None
            if all(name in positions for name in self.gripper_joint_names):
                candidate = float(sum(positions[name] for name in self.gripper_joint_names))
                if math.isfinite(candidate) and 0.0 <= candidate <= 0.08 + 1e-6:
                    width = min(max(candidate, 0.0), 0.08)
            sample = _JointSample(float(stamp), arm, width)
            with self._state_lock:
                if self._joint_history and stamp < self._joint_history[-1].stamp_sim_s - 1e-6:
                    ordered = list(self._joint_history)
                    ordered.append(sample)
                    ordered.sort(key=lambda item: item.stamp_sim_s)
                    self._joint_history = deque(ordered[-4000:], maxlen=4000)
                else:
                    self._joint_history.append(sample)
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"joint state parse failed: {type(exc).__name__}: {exc}")

    def _on_tf(self, message: Any) -> None:
        try:
            self.tf_store.add_tf_message(message, static=False)
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"tf parse failed: {type(exc).__name__}: {exc}")

    def _on_tf_static(self, message: Any) -> None:
        try:
            self.tf_store.add_tf_message(message, static=True)
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"static tf parse failed: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------- utilities
    def _cancel_callback(self, _goal_handle: Any) -> Any:
        from rclpy.action import CancelResponse

        return CancelResponse.ACCEPT

    def _next_request_id(self) -> str:
        with self._state_lock:
            self._request_counter += 1
            return f"scene-{self._request_counter:06d}-{uuid.uuid4().hex[:6]}"

    def _publish_feedback(self, goal_handle: Any, phase: str) -> None:
        from embodied_interfaces.action import UpdateScene

        feedback = UpdateScene.Feedback()
        feedback.phase = str(phase)
        feedback.progress = 0.0
        try:
            goal_handle.publish_feedback(feedback)
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _finish_goal(goal_handle: Any, status: str) -> None:
        try:
            if status == "SUCCESS":
                goal_handle.succeed()
            elif status == "CANCELED":
                goal_handle.canceled()
            else:
                goal_handle.abort()
        except Exception:  # noqa: BLE001
            pass

    def _current_joint_sample(self) -> _JointSample | None:
        with self._state_lock:
            return self._joint_history[-1] if self._joint_history else None

    def _nearest_joint_sample(self, stamp_sim_s: float) -> _JointSample | None:
        with self._state_lock:
            if not self._joint_history:
                return None
            candidates = list(self._joint_history)
        tolerance = max(0.0, self.joint_state_max_time_offset_s)
        best = min(candidates, key=lambda item: abs(item.stamp_sim_s - stamp_sim_s))
        if abs(best.stamp_sim_s - stamp_sim_s) > tolerance + 1e-9:
            return None
        return best

    def _lookup_world_from(self, frame_id: str, stamp_sim_s: float) -> RigidTransform:
        scene_frame = self.config.coordinates.scene_frame
        try:
            return self.tf_store.lookup(frame_id, scene_frame, stamp_sim_s)
        except TfLookupError as exc:
            raise _UpdateError(exc.code, exc.message) from exc

    def _capture_observation_context(self, bundle: Any) -> _ObservationContext:
        cfg = self.config
        stamp = float(bundle.info.stamp_sim_s)
        generation = int(bundle.info.reset_generation)
        image_frame = str(bundle.info.frame_id)
        optical_frame = str(bundle.info.optical_frame_id or cfg.rgbd.optical_frame)
        if image_frame != optical_frame:
            raise _UpdateError(
                "INVALID_OBSERVATION",
                f"image frame {image_frame!r} does not match optical frame {optical_frame!r}",
            )
        if optical_frame != cfg.coordinates.camera_optical_frame:
            raise _UpdateError(
                "FRAME_MISMATCH",
                f"optical frame {optical_frame!r} does not match configured "
                f"{cfg.coordinates.camera_optical_frame!r}",
            )
        camera_info = dict(bundle.info.color_camera_info)
        camera_info["frame_id"] = optical_frame
        transform_world_optical = self._lookup_world_from(optical_frame, stamp)
        transform_world_base = self._lookup_world_from(cfg.coordinates.robot_base_frame, stamp)
        transform_base_from_world = transform_world_base.inverse()
        robot_cfg = cfg.obstacles.robot_exclusion
        if robot_cfg.enabled:
            link_transforms: dict[str, RigidTransform] = {}
            for frame in robot_cfg.frame_ids:
                link_transforms[frame] = self._lookup_world_from(frame, stamp)
            try:
                robot_exclusion_model = build_robot_exclusion_model(
                    link_poses_dict(link_transforms),
                    robot_cfg,
                    timestamp_s=stamp,
                )
            except ValueError as exc:
                raise _UpdateError("TF_UNAVAILABLE", str(exc)) from exc
            link_poses = link_poses_dict(link_transforms)
        else:
            robot_exclusion_model = None
            link_poses = {}
        joint_sample = self._nearest_joint_sample(stamp)
        if joint_sample is None:
            raise _UpdateError(
                "JOINT_STATE_UNAVAILABLE",
                f"no /joint_states sample within tolerance of observation timestamp {stamp:.6f}",
            )
        camera_link_frame = "camera_link"
        try:
            camera_link_world = self.tf_store.lookup(
                camera_link_frame, cfg.coordinates.scene_frame, stamp
            )
        except TfLookupError:
            camera_link_world = transform_world_optical
        return _ObservationContext(
            bundle=bundle,
            observation_id=str(bundle.info.observation_id),
            stamp_sim_s=stamp,
            reset_generation=generation,
            optical_frame_id=optical_frame,
            camera_info=camera_info,
            transform_world_optical=transform_world_optical,
            transform_base_from_world=transform_base_from_world,
            camera_link_world=camera_link_world,
            robot_exclusion_model=robot_exclusion_model,
            robot_link_poses_world=link_poses,
            joint_sample=joint_sample,
            capture_wall_monotonic_s=time.monotonic(),
            received_wall_s=float(bundle.info.received_wall_s),
        )

    def _assess_freshness(
        self, context: _ObservationContext
    ) -> tuple[str, str, list[str], dict[str, Any]]:
        """Assess post-inference usability using legitimate state signals."""

        cfg = self.config
        with self._state_lock:
            generation = self._reset_generation if self._reset_generation_known else None
        if generation is not None and generation != context.reset_generation:
            return (
                FRESHNESS_RESET_INVALIDATED,
                "RESET_INVALIDATED",
                ["simulator reset occurred during scene inference"],
                {
                    "reset_generation": {
                        "observation": context.reset_generation,
                        "current": generation,
                    }
                },
            )
        if (
            generation is None
            and self.buffer.reset_generation_known
            and (self.buffer.reset_generation != context.reset_generation)
        ):
            return (
                FRESHNESS_RESET_INVALIDATED,
                "RESET_INVALIDATED",
                ["simulator reset occurred during scene inference"],
                {
                    "reset_generation": {
                        "observation": context.reset_generation,
                        "current": self.buffer.reset_generation,
                    }
                },
            )
        now_wall = time.monotonic()
        age_wall = max(
            max(0.0, now_wall - context.capture_wall_monotonic_s),
            max(0.0, now_wall - context.received_wall_s),
        )
        current_sim_time = self.buffer.sim_time_s
        age_sim = (
            max(0.0, float(current_sim_time) - context.stamp_sim_s)
            if current_sim_time is not None
            else None
        )
        # Joint state stability check.
        current_joint = self._current_joint_sample()
        if current_joint is None:
            return (
                FRESHNESS_TF_UNAVAILABLE,
                "JOINT_STATE_UNAVAILABLE",
                ["joint state unavailable at scene completion"],
                {},
            )
        joint_drift = max(
            abs(float(a) - float(b))
            for a, b in zip(context.joint_sample.positions, current_joint.positions, strict=True)
        )
        if joint_drift > float(cfg.freshness.max_robot_joint_drift_rad):
            return (
                FRESHNESS_STALE,
                "ROBOT_MOVED_DURING_INFERENCE",
                [
                    f"robot joint drift {joint_drift:.4f} rad exceeded "
                    f"{cfg.freshness.max_robot_joint_drift_rad:.4f} rad during inference"
                ],
                {"robot_joint_drift_rad": joint_drift},
            )
        # Camera transform stability check using the latest available TF state.
        try:
            current_camera_world = self.tf_store.latest_transform(
                context.optical_frame_id, cfg.coordinates.scene_frame
            )
            translation_drift, rotation_drift = transform_motion(
                context.transform_world_optical, current_camera_world
            )
        except TfLookupError as exc:
            return (
                FRESHNESS_TF_UNAVAILABLE,
                "TF_UNAVAILABLE",
                [f"camera transform unavailable for stability verification: {exc.message}"],
                {},
            )
        if translation_drift > float(
            cfg.freshness.max_camera_translation_drift_m
        ) or rotation_drift > float(cfg.freshness.max_camera_rotation_drift_rad):
            return (
                FRESHNESS_STALE,
                "CAMERA_MOVED_DURING_INFERENCE",
                [
                    f"camera moved during inference (translation {translation_drift:.4f} m, "
                    f"rotation {rotation_drift:.4f} rad)"
                ],
                {
                    "camera_translation_drift_m": translation_drift,
                    "camera_rotation_drift_rad": rotation_drift,
                },
            )
        # Age policy: short CURRENT window; longer STABLE_AGED window only when
        # reset/robot/camera signals remained stable.
        if (
            age_sim is not None and age_sim > float(cfg.freshness.max_planning_scene_age_sim_s)
        ) or age_wall > float(cfg.freshness.max_planning_scene_age_wall_s):
            return (
                FRESHNESS_STALE,
                "STALE_OBSERVATION",
                [f"observation exceeded planning age limits (sim={age_sim}, wall={age_wall:.3f}s)"],
                {
                    "observation_age_sim_s": age_sim,
                    "observation_age_wall_s": age_wall,
                },
            )
        warnings: list[str] = []
        current_ok = (age_sim is None or age_sim <= float(cfg.freshness.fresh_max_age_sim_s)) and (
            age_wall <= float(cfg.freshness.fresh_max_age_wall_s)
        )
        if current_ok:
            state = FRESHNESS_CURRENT
        else:
            if not cfg.freshness.allow_stable_aged_scene_for_planning:
                return (
                    FRESHNESS_STALE,
                    "STALE_OBSERVATION",
                    ["observation aged and stable-aged planning use is disabled"],
                    {
                        "observation_age_sim_s": age_sim,
                        "observation_age_wall_s": age_wall,
                    },
                )
            state = FRESHNESS_STABLE_AGED
            warnings.append(
                f"observation capture aged during inference (sim={age_sim}, wall={age_wall:.2f}s); "
                "reset generation, robot joints and camera transform remained stable; "
                "scene is labeled STABLE_AGED (single-view cannot exclude unattended object motion)"
            )
        return (
            state,
            "",
            warnings,
            {
                "observation_age_sim_s": age_sim,
                "observation_age_wall_s": age_wall,
                "robot_joint_drift_rad": joint_drift,
                "camera_translation_drift_m": translation_drift,
                "camera_rotation_drift_rad": rotation_drift,
            },
        )

    def _wait_observation(
        self,
        goal_handle: Any,
        deadline: float,
        *,
        minimum_stamp_sim_s: float | None = None,
    ) -> Any:
        while time.monotonic() < deadline:
            if goal_handle.is_cancel_requested:
                raise _UpdateError(
                    "CANCELLED",
                    "request cancelled while waiting for observation",
                    completion_status="CANCELLED",
                )
            bundle = self.buffer.latest()
            with self._state_lock:
                known = self._reset_generation_known
                current_generation = self._reset_generation
            if bundle is not None:
                if known and int(bundle.info.reset_generation) != int(current_generation):
                    bundle = None
                elif not bundle.info.observation_id:
                    bundle = None
            if bundle is not None and minimum_stamp_sim_s is not None:
                # An observation captured before this request began may reflect
                # robot motion that ended just before the request (for example
                # a post-retreat verification refresh). Wait for a bundle whose
                # capture stamp is at or after the request acceptance time so
                # the arm is stationary for the full inference window.
                if float(bundle.info.stamp_sim_s) < float(minimum_stamp_sim_s) - 1e-3:
                    bundle = None
            if bundle is not None:
                # Give the perception node a brief moment to commit the same
                # observation bundle before requesting it by exact identity.
                time.sleep(0.05)
                return bundle
            time.sleep(0.01)
        raise _UpdateError(
            "MISSING_OBSERVATION",
            "no synchronized RGB-D observation was received before timeout",
            completion_status="FAILED",
        )

    @staticmethod
    def _wait_future(
        future: Any,
        *,
        deadline: float,
        goal_handle: Any,
        cancel_callback: Any | None = None,
    ) -> bool:
        while not future.done():
            if goal_handle.is_cancel_requested:
                if cancel_callback is not None:
                    cancel_callback()
                return False
            if time.monotonic() > deadline:
                if cancel_callback is not None:
                    cancel_callback()
                return False
            time.sleep(0.01)
        return True

    def _request_perception(
        self,
        context: _ObservationContext,
        goal_handle: Any,
        deadline: float,
        *,
        mode: str | None = None,
        queries: list[str] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        from embodied_interfaces.action import DetectObjects

        if not self.detect_client.wait_for_server(
            timeout_sec=min(5.0, max(0.1, deadline - time.monotonic()))
        ):
            raise _UpdateError(
                "PERCEPTION_UNAVAILABLE",
                f"perception action {self.detect_action!r} is not available",
            )
        goal = DetectObjects.Goal()
        goal.mode = str(mode or self.config.perception_interface.mode)
        goal.queries = [str(q) for q in (queries or [])]
        goal.instruction = ""
        goal.return_debug_image = False
        goal.observation_id = context.observation_id
        goal.timeout_sec = float(self.perception_timeout_s)
        goal.box_threshold_override = 0.0
        goal.text_threshold_override = 0.0
        goal.resource_profile = self.resource_profile
        self._publish_feedback(goal_handle, "WAITING_FOR_PERCEPTION")
        send_future = self.detect_client.send_goal_async(
            goal,
            feedback_callback=lambda feedback: self._publish_feedback(
                goal_handle, str(getattr(feedback, "phase", "DETECTING"))
            ),
        )
        if not self._wait_future(send_future, deadline=deadline, goal_handle=goal_handle):
            if goal_handle.is_cancel_requested:
                raise _UpdateError(
                    "CANCELLED",
                    "request cancelled while sending perception goal",
                    completion_status="CANCELLED",
                )
            raise _UpdateError(
                "PERCEPTION_TIMEOUT",
                "timed out waiting for perception goal acceptance",
                completion_status="TIMEOUT",
            )
        perception_handle = send_future.result()
        if perception_handle is None or not perception_handle.accepted:
            raise _UpdateError(
                "PERCEPTION_REJECTED",
                "perception action rejected the scene update request",
            )
        result_future = perception_handle.get_result_async()

        def cancel_perception() -> None:
            try:
                perception_handle.cancel_goal_async()
            except Exception:  # noqa: BLE001
                pass

        if not self._wait_future(
            result_future,
            deadline=deadline,
            goal_handle=goal_handle,
            cancel_callback=cancel_perception,
        ):
            if goal_handle.is_cancel_requested:
                cancel_perception()
                raise _UpdateError(
                    "CANCELLED",
                    "request cancelled during perception inference",
                    completion_status="CANCELLED",
                )
            cancel_perception()
            raise _UpdateError(
                "PERCEPTION_TIMEOUT",
                "timed out waiting for perception result",
                completion_status="TIMEOUT",
            )
        wrapped = result_future.result()
        self.log.info(
            f"perception result received observation_id={context.observation_id} "
            f"request_mode={mode or self.config.perception_interface.mode}"
        )
        result = wrapped.result if hasattr(wrapped, "result") else wrapped
        perception_input, metadata = parse_perception_result_message(
            result, perception_config_hash=self.perception_config.config_hash
        )
        return perception_input, metadata

    # ------------------------------------------------------------ diagnostics
    def _publish_diagnostics(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_diag_publish_wall < max(
            0.2, float(self.config.node.diagnostics_publish_period_s)
        ):
            return
        self._last_diag_publish_wall = now
        try:
            from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue

            from embodied_perception.ros_conversions import seconds_to_stamp

            with self._state_lock:
                graph = self._latest_graph
                metadata = graph.metadata if graph is not None else None
                values = {
                    "scene_version": str(metadata.scene_version if metadata else 0),
                    "reset_generation": str(
                        metadata.reset_generation if metadata else self._reset_generation
                    ),
                    "planning_usable": str(
                        bool(metadata.planning_usable) if metadata else False
                    ).lower(),
                    "scene_freshness": metadata.scene_freshness if metadata else "NONE",
                    "processing_status": metadata.processing_status if metadata else "NONE",
                    "scene_quality": metadata.scene_quality if metadata else "NONE",
                    "object_count": str(self._latest_object_count),
                    "unknown_obstacle_count": str(self._latest_unknown_count),
                    "relation_count": str(self._latest_relation_count),
                    "rejected_detection_count": str(self._latest_rejected_count),
                    "last_failure_code": self._latest_failure_code,
                    "stage_timings_json": json.dumps(self._latest_stage_timings_s, sort_keys=True),
                    "last_update_wall_latency_s": (
                        f"{self._latest_update_wall_latency_s:.4f}"
                        if self._latest_update_wall_latency_s is not None
                        else ""
                    ),
                    "observation_age_sim_s": (
                        f"{self._latest_observation_age_sim_s:.4f}"
                        if self._latest_observation_age_sim_s is not None
                        else ""
                    ),
                    "observation_age_wall_s": (
                        f"{self._latest_observation_age_wall_s:.4f}"
                        if self._latest_observation_age_wall_s is not None
                        else ""
                    ),
                    "transform_provenance": self._latest_tf_provenance,
                    "active_update": str(self._active_update_id or ""),
                    "tracker_json": json.dumps(self.pipeline.tracker.stats(), sort_keys=True),
                    "tf_store_json": json.dumps(self.tf_store.stats(), sort_keys=True),
                }
                try:
                    import psutil

                    values["process_rss_mib"] = (
                        f"{psutil.Process().memory_info().rss / (1024 * 1024):.2f}"
                    )
                except Exception:  # noqa: BLE001
                    pass
            level = 0
            message = "scene_node ready"
            if metadata is not None:
                level = 0 if metadata.planning_usable and metadata.processing_status == "OK" else 1
                if metadata.processing_status == "FAILED" or not metadata.planning_usable:
                    level = 2
                message = (
                    f"scene={graph.scene_id} status={metadata.processing_status} "
                    f"freshness={metadata.scene_freshness} objects={self._latest_object_count} "
                    f"unknown={self._latest_unknown_count} usable={metadata.planning_usable}"
                )
            array = DiagnosticArray()
            array.header.stamp = seconds_to_stamp(0.0)
            status = DiagnosticStatus()
            status.name = "scene_node"
            status.hardware_id = "embodied_scene"
            status.level = bytes([level & 0xFF])
            status.message = message
            status.values = [KeyValue(key=str(k), value=str(v)) for k, v in sorted(values.items())]
            array.status = [status]
            self.diagnostics_pub.publish(array)
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"scene diagnostics publish failed: {type(exc).__name__}: {exc}")

    def _on_diag_timer(self) -> None:
        try:
            self._publish_diagnostics(force=False)
        except Exception:  # noqa: BLE001
            pass

    def _publish_graph_and_markers(self, graph: SceneGraphModel) -> None:
        try:
            message = scene_graph_to_ros_message(graph)
            with self._state_lock:
                self._latest_graph_message = message
            self.graph_pub.publish(message)
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"scene graph publish failed: {type(exc).__name__}: {exc}")
        if self.config.node.marker_visualization:
            try:
                markers = scene_graph_to_marker_array(
                    graph, scale_m=float(self.config.node.marker_scale_m)
                )
                self.markers_pub.publish(markers)
            except Exception as exc:  # noqa: BLE001
                self.log.warning(f"scene markers publish failed: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------ update action
    def _execute_update(self, goal_handle: Any) -> Any:
        request = goal_handle.request
        request_id = self._next_request_id()
        accepted_wall = time.monotonic()
        if not self._update_lock.acquire(blocking=False):
            return self._fail_goal(
                goal_handle,
                _UpdateError(
                    "SCENE_BUSY",
                    f"scene update {self._active_update_id!r} is already active; "
                    "concurrent updates are rejected",
                ),
                request_id,
            )
        try:
            from embodied_scene.tracking import parse_relocation_hints

            relocation_hints = parse_relocation_hints(request.manipulation_hint_json)
        except Exception as exc:  # noqa: BLE001
            self._update_lock.release()
            return self._fail_goal(
                goal_handle,
                _UpdateError("INVALID_MANIPULATION_HINT", f"invalid manipulation hints: {exc}"),
                request_id,
            )
        mode_override = str(request.mode or "").strip().upper()
        query_override = [str(q) for q in request.queries]
        if mode_override:
            if mode_override not in ("INVENTORY", "TARGETED"):
                self._update_lock.release()
                return self._fail_goal(
                    goal_handle,
                    _UpdateError(
                        "INVALID_MODE",
                        f"mode must be INVENTORY or TARGETED, got {request.mode!r}",
                    ),
                    request_id,
                )
            if mode_override == "TARGETED" and not query_override:
                self._update_lock.release()
                return self._fail_goal(
                    goal_handle,
                    _UpdateError(
                        "INVALID_QUERY", "TARGETED mode requires at least one query phrase"
                    ),
                    request_id,
                )
        if mode_override == "INVENTORY":
            query_override = []
        self._active_update_id = request_id
        try:
            force_refresh = bool(request.force_refresh)
            reason = str(request.reason or "")
            self.log.info(
                f"scene update accepted request_id={request_id} reason={reason!r} "
                f"force_refresh={force_refresh}"
            )
            # Reuse an existing very recent graph when explicitly allowed.
            reuse_result = self._try_reuse_recent_graph(force_refresh, goal_handle)
            if reuse_result is not None:
                return reuse_result
            observation_deadline = accepted_wall + max(0.1, float(self.observation_wait_timeout_s))
            last_error: _UpdateError | None = None
            for attempt in range(4):
                self._publish_feedback(goal_handle, "CAPTURING_OBSERVATION")
                capture_floor_sim_s = self.buffer.sim_time_s
                bundle = self._wait_observation(
                    goal_handle,
                    observation_deadline,
                    minimum_stamp_sim_s=capture_floor_sim_s,
                )
                context = self._capture_observation_context(bundle)
                self._publish_feedback(goal_handle, "REQUESTING_PERCEPTION")
                perception_deadline = (
                    max(time.monotonic(), accepted_wall)
                    + float(self.perception_timeout_s)
                    + float(self.action_result_timeout_margin_s)
                )
                try:
                    perception_input, perception_metadata = self._request_perception(
                        context,
                        goal_handle,
                        perception_deadline,
                        mode=mode_override or None,
                        queries=query_override,
                    )
                except _UpdateError as exc:
                    if exc.code == "MISSING_OBSERVATION" and attempt < 3 and reason != "no_retry":
                        last_error = exc
                        # Wait for a newer observation and retry once.
                        next_deadline = time.monotonic() + max(
                            0.1, float(self.observation_wait_timeout_s)
                        )
                        while time.monotonic() < next_deadline:
                            if goal_handle.is_cancel_requested:
                                raise _UpdateError(
                                    "CANCELLED",
                                    "cancelled after observation capture retry wait",
                                    completion_status="CANCELLED",
                                ) from exc
                            latest = self.buffer.latest()
                            if (
                                latest is not None
                                and latest.info.observation_id != context.observation_id
                            ):
                                break
                            time.sleep(0.01)
                        continue
                    raise
                if not perception_input.success:
                    code = perception_input.failure_code or "PERCEPTION_FAILED"
                    completion = str(perception_input.completion_status or "FAILED")
                    if code in ("TIMEOUT", "INFERENCE_TIMEOUT") or completion == "TIMEOUT":
                        code = "PERCEPTION_TIMEOUT"
                        completion = "TIMEOUT"
                    if code in ("MISSING_OBSERVATION", "STALE_OBSERVATION") and attempt < 3:
                        # Try a newer observation once before failing.
                        last_error = _UpdateError(
                            code,
                            perception_input.failure_message
                            or "perception observation unavailable",
                            completion_status="STALE_OBSERVATION",
                        )
                        retry_deadline = time.monotonic() + max(
                            0.1, float(self.observation_wait_timeout_s)
                        )
                        while time.monotonic() < retry_deadline:
                            if goal_handle.is_cancel_requested:
                                raise _UpdateError(
                                    "CANCELLED",
                                    "cancelled after perception observation retry wait",
                                    completion_status="CANCELLED",
                                )
                            latest = self.buffer.latest()
                            if (
                                latest is not None
                                and latest.info.observation_id != context.observation_id
                            ):
                                break
                            time.sleep(0.01)
                        continue
                    raise _UpdateError(
                        code,
                        perception_input.failure_message or "perception request failed",
                        completion_status=(
                            "STALE_OBSERVATION"
                            if code in ("STALE_OBSERVATION", "RESET_INVALIDATED")
                            else completion
                        ),
                    )
                if perception_input.source_observation_id != context.observation_id:
                    raise _UpdateError(
                        "OBSERVATION_IDENTITY_MISMATCH",
                        "perception result observation identity does not match requested observation",
                    )
                # Freshness / stability assessment after inference.
                freshness_state, failure_code, freshness_warnings, freshness_metrics = (
                    self._assess_freshness(context)
                )
                if failure_code:
                    if freshness_state == FRESHNESS_RESET_INVALIDATED:
                        self._invalidate_graph_for_reset(context.reset_generation)
                    graph = self._latest_graph if failure_code == "RESET_INVALIDATED" else None
                    raise _UpdateError(
                        failure_code,
                        f"observation unusable after inference: {failure_code}",
                        completion_status=(
                            "STALE_OBSERVATION"
                            if failure_code in ("STALE_OBSERVATION", "RESET_INVALIDATED")
                            else "FAILED"
                        ),
                        graph=graph,
                        warnings=freshness_warnings,
                        metadata={"freshness_metrics": freshness_metrics},
                    )
                if goal_handle.is_cancel_requested:
                    raise _UpdateError(
                        "CANCELLED",
                        "request cancelled before 3D scene processing",
                        completion_status="CANCELLED",
                    )
                self._publish_feedback(goal_handle, "PROCESSING_GEOMETRY")
                observation = SceneObservationInput(
                    observation_id=context.observation_id,
                    stamp_sim_s=context.stamp_sim_s,
                    reset_generation=context.reset_generation,
                    scene_frame=self.config.coordinates.scene_frame,
                    optical_frame_id=context.optical_frame_id,
                    camera_info=context.camera_info,
                    depth_m=context.bundle.depth,
                    rgb=context.bundle.rgb,
                    transform_world_optical=context.transform_world_optical,
                    transform_base_from_world=context.transform_base_from_world,
                    transform_provenance=(
                        f"live_ros_tf_timestamp_matched:{context.observation_id}"
                    ),
                    robot_exclusion_model=context.robot_exclusion_model,
                    robot_link_poses_world=context.robot_link_poses_world,
                    source_mode="live_ros",
                    freshness_state=freshness_state,
                    freshness_warnings=tuple(freshness_warnings),
                    observation_age_sim_s=freshness_metrics.get("observation_age_sim_s"),
                    observation_age_wall_s=freshness_metrics.get("observation_age_wall_s"),
                    received_wall_s=context.received_wall_s,
                    perception_metadata=perception_metadata,
                )
                self._publish_feedback(goal_handle, "FINALIZING")
                outcome = self.pipeline.process(
                    observation,
                    perception_input,
                    collect_point_clouds=self.collect_point_clouds,
                    relocation_hints=relocation_hints,
                )
                if goal_handle.is_cancel_requested:
                    raise _UpdateError(
                        "CANCELLED",
                        "request cancelled before publishing scene graph",
                        completion_status="CANCELLED",
                    )
                return self._complete_update(
                    goal_handle,
                    outcome,
                    request_id=request_id,
                    reason=reason,
                    accepted_wall=accepted_wall,
                    freshness_state=freshness_state,
                    freshness_metrics=freshness_metrics,
                    context=context,
                    request_mode=mode_override or str(self.config.perception_interface.mode),
                    request_queries=query_override,
                )
            if last_error is not None:
                raise last_error
            raise _UpdateError("MISSING_OBSERVATION", "observation capture failed after retry")
        except _UpdateError as exc:
            if exc.graph is not None:
                with self._state_lock:
                    self._latest_graph = exc.graph
                self._publish_graph_and_markers(exc.graph)
            return self._fail_goal(goal_handle, exc, request_id)
        except Exception as exc:  # noqa: BLE001
            import traceback

            self.node.get_logger().error(
                f"scene update internal failure: {type(exc).__name__}: {exc}\n"
                f"{traceback.format_exc()[-2000:]}"
            )
            return self._fail_goal(
                goal_handle,
                _UpdateError("INTERNAL_ERROR", f"scene update failed: {type(exc).__name__}: {exc}"),
                request_id,
            )
        finally:
            self._active_update_id = None
            try:
                self._update_lock.release()
            except RuntimeError:
                pass

    def _try_reuse_recent_graph(self, force_refresh: bool, goal_handle: Any) -> Any | None:
        if force_refresh:
            return None
        with self._state_lock:
            graph = self._latest_graph
            if graph is None or not graph.metadata.planning_usable:
                return None
            metadata = graph.metadata
            known = self._reset_generation_known
            current_gen = self._reset_generation
        if known and int(metadata.reset_generation) != int(current_gen):
            return None
        current_sim = self.buffer.sim_time_s
        if current_sim is None:
            return None
        age = max(0.0, float(current_sim) - float(metadata.observation_timestamp_s))
        if age > float(self.config.freshness.graph_reuse_max_age_sim_s):
            return None
        latest = self.buffer.latest()
        if latest is None or latest.info.observation_id != metadata.observation_id:
            # Current camera moved on; a recent graph cannot be reused safely.
            return None
        # Freshness of a reused graph must also be re-validated against robot and
        # camera stability by the caller; by default updates request a fresh
        # perception pass so stale geometry is never silently reused.
        return None

    def _complete_update(
        self,
        goal_handle: Any,
        outcome: SceneUpdateOutcome,
        *,
        request_id: str,
        reason: str,
        accepted_wall: float,
        freshness_state: str,
        freshness_metrics: dict[str, Any],
        context: _ObservationContext,
        request_mode: str = "INVENTORY",
        request_queries: list[str] | None = None,
    ) -> Any:
        from embodied_interfaces.action import UpdateScene

        wall_latency = time.monotonic() - accepted_wall
        graph = outcome.graph
        collision_json = ""
        collision_payload = outcome.collision_payload
        if outcome.success and collision_payload is not None:
            try:
                collision_json = collision_payload_json(collision_payload)
            except Exception as exc:  # noqa: BLE001
                self.log.warning(f"collision payload serialization failed: {exc}")
        with self._state_lock:
            if graph is not None:
                self._latest_graph = graph
            self._latest_outcome = outcome
            self._latest_update_monotonic_s = time.monotonic()
            self._latest_update_wall_latency_s = wall_latency
            self._latest_failure_code = outcome.failure_code
            self._latest_stage_timings_s = dict(outcome.stage_timings_s)
            if graph is not None:
                self._latest_object_count = len(graph.objects)
                self._latest_unknown_count = sum(
                    1 for node in graph.objects if node.is_unknown_obstacle
                )
                self._latest_relation_count = len(graph.relations)
                self._latest_rejected_count = len(graph.metadata.rejected_detections)
                self._latest_observation_age_sim_s = graph.metadata.observation_age_sim_s
                self._latest_observation_age_wall_s = graph.metadata.observation_age_wall_s
                self._latest_tf_provenance = graph.metadata.transform_provenance
        if graph is not None:
            self._publish_graph_and_markers(graph)
        self._publish_diagnostics(force=True)

        result = UpdateScene.Result()
        result.success = bool(outcome.success)
        result.completion_status = str(outcome.completion_status)
        result.failure_code = str(outcome.failure_code or "")
        result.error_message = str(outcome.failure_message or "")
        if graph is not None:
            result.graph = scene_graph_to_ros_message(graph)
            result.graph_json = outcome.graph_json or graph.canonical_json(compact=True)
        result.collision_scene_json = collision_json
        result.llm_view_json = json.dumps(
            outcome.llm_view, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        result.metadata_json = json.dumps(
            {
                "request_id": request_id,
                "reason": reason,
                "request_mode": request_mode,
                "request_queries": list(request_queries or []),
                "observation_id": context.observation_id,
                "reset_generation": context.reset_generation,
                "observation_timestamp_s": context.stamp_sim_s,
                "freshness_state": freshness_state,
                "freshness_metrics": freshness_metrics,
                "wall_latency_s": wall_latency,
                "downstream_timings_s": outcome.stage_timings_s,
                "processing_status": outcome.processing_status,
                "warnings": outcome.warnings,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        self._finish_goal(goal_handle, "SUCCESS" if outcome.success else "ABORT")
        return result

    def _invalidate_graph_for_reset(self, reset_generation: int) -> None:
        with self._state_lock:
            invalidated = self.pipeline.invalidate_current_graph(
                reset_generation=int(reset_generation),
                reason="simulator reset invalidated active scene inference",
            )
            if invalidated is not None:
                self._latest_graph = invalidated
        if invalidated is not None:
            self._publish_graph_and_markers(invalidated)
            self._publish_diagnostics(force=True)

    def _fail_goal(self, goal_handle: Any, error: _UpdateError, request_id: str) -> Any:
        from embodied_interfaces.action import UpdateScene

        result = UpdateScene.Result()
        result.success = False
        result.completion_status = str(error.completion_status)
        result.failure_code = str(error.code)
        result.error_message = str(error.message)
        if error.graph is not None:
            result.graph = scene_graph_to_ros_message(error.graph)
            result.graph_json = error.graph.canonical_json(compact=True)
        result.metadata_json = json.dumps(
            {
                "request_id": request_id,
                "failure_code": error.code,
                "failure_message": error.message,
                "warnings": error.warnings,
                "metadata": error.metadata,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        with self._state_lock:
            self._latest_failure_code = str(error.code)
            self._last_failure_count += 1
        self.log.warning(
            f"scene update failed request_id={request_id} code={error.code} message={error.message}"
        )
        self._finish_goal(
            goal_handle, "CANCELED" if error.completion_status == "CANCELLED" else "ABORT"
        )
        self._publish_diagnostics(force=True)
        return result

    # ------------------------------------------------------------- get graph
    def _handle_get_graph(self, request: Any, response: Any) -> Any:
        with self._state_lock:
            graph = self._latest_graph
            known = self._reset_generation_known
            current_generation = self._reset_generation
        if (
            graph is not None
            and known
            and int(graph.metadata.reset_generation) != int(current_generation)
        ):
            invalidated = self.pipeline.invalidate_current_graph(
                reset_generation=current_generation,
                reason="reset generation changed before graph retrieval",
            )
            if invalidated is not None:
                with self._state_lock:
                    self._latest_graph = invalidated
                self._publish_graph_and_markers(invalidated)
                graph = invalidated
        if graph is None:
            response.available = False
            response.message = "no scene graph has been published yet"
            response.planning_usable = False
            response.freshness_state = "NONE"
            response.scene_version = 0
            response.reset_generation = int(current_generation)
            response.graph_json = ""
            return response
        planning_usable = bool(graph.metadata.planning_usable)
        if known and int(graph.metadata.reset_generation) != int(current_generation):
            planning_usable = False
        response.available = True
        response.graph = scene_graph_to_ros_message(graph)
        response.graph_json = graph.canonical_json(compact=True)
        response.planning_usable = planning_usable
        response.freshness_state = graph.metadata.scene_freshness
        response.scene_version = int(graph.metadata.scene_version)
        response.reset_generation = int(graph.metadata.reset_generation)
        if bool(getattr(request, "require_planning_usable", False)) and not planning_usable:
            response.message = (
                f"scene graph {graph.scene_id} is available but not planning usable: "
                f"freshness={graph.metadata.scene_freshness}, status="
                f"{graph.metadata.processing_status}"
            )
        else:
            response.message = (
                f"scene graph {graph.scene_id} version={graph.metadata.scene_version} "
                f"objects={len(graph.objects)} relations={len(graph.relations)} "
                f"freshness={graph.metadata.scene_freshness} planning_usable={planning_usable}"
            )
        return response

    # --------------------------------------------------------------- lifecycle
    def _spin_io_executor(self) -> None:
        try:
            self._io_executor.spin()
        except Exception:  # noqa: BLE001
            pass

    def shutdown(self) -> None:
        if self._shutdown_event.is_set():
            return
        self._shutdown_event.set()
        try:
            self._diag_timer.cancel()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.update_server.destroy()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.destroy_service(self.get_graph_srv)
        except Exception:  # noqa: BLE001
            pass
        try:
            self._io_executor.shutdown(timeout_sec=1.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._io_thread.is_alive():
                self._io_thread.join(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
        for sub in self._subscriptions:
            try:
                self.io_node.destroy_subscription(sub)
            except Exception:  # noqa: BLE001
                pass
        try:
            self.io_node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        self.log.info("scene_node shutting down")

    def destroy(self) -> None:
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
    node: SceneNode | None = None
    executor: MultiThreadedExecutor | None = None
    spin_thread: threading.Thread | None = None
    try:
        node = SceneNode()
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node.node)

        def _spin_executor() -> None:
            try:
                executor.spin()
            except Exception as exc:  # noqa: BLE001
                import traceback

                print(f"scene_node executor spin ended: {type(exc).__name__}: {exc}", flush=True)
                print(traceback.format_exc(), flush=True)

        spin_thread = threading.Thread(
            target=_spin_executor, name="scene_node_ros_spin", daemon=True
        )
        spin_thread.start()
        while rclpy.ok() and not stop_event.wait(0.1):
            pass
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
        if spin_thread is not None:
            spin_thread.join(timeout=2.0)
        if node is not None:
            try:
                node.shutdown()
            except Exception:  # noqa: BLE001
                pass
        if node is not None:
            try:
                node.destroy()
            except Exception:  # noqa: BLE001
                pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
