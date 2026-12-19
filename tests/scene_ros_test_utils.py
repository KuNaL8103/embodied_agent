"""In-process ROS 2 scene-node harness with synthetic calibrated observations."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("ROS_DOMAIN_ID", "79")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from scene_test_utils import (  # noqa: E402
    CAMERA_POSITION,
    CAMERA_ROTATION,
    SCENE_HEIGHT,
    SCENE_WIDTH,
    TABLE_TOP_Z,
    box_object,
    camera_info_dict,
    render_tabletop_depth,
)

from embodied_scene.geometry import matrix_to_quaternion_xyzw  # noqa: E402


class FakePerceptionServer:
    """Minimal /perception/detect action server for deterministic scene-node tests."""

    def __init__(
        self,
        *,
        name: str = "fake_perception_scene_test",
        detection_provider: Any | None = None,
        failure_code: str = "",
        delay_s: float = 0.0,
        on_goal: Any | None = None,
        action_name: str = "/perception/detect",
    ) -> None:
        from rclpy.action import ActionServer, CancelResponse
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.node import Node

        from embodied_interfaces.action import DetectObjects

        self.node = Node(name)
        self.group = ReentrantCallbackGroup()
        self.detection_provider = detection_provider
        self.failure_code = failure_code
        self.delay_s = float(delay_s)
        self.on_goal = on_goal
        self.goals: list[Any] = []
        self.cancel_events: dict[str, threading.Event] = {}
        self._DetectObjects = DetectObjects
        self._CancelResponse = CancelResponse
        self._lock = threading.Lock()
        self.server = ActionServer(
            self.node,
            DetectObjects,
            action_name,
            execute_callback=self._execute,
            cancel_callback=self._cancel,
            callback_group=self.group,
        )

    def _cancel(self, goal_handle: Any) -> Any:
        event = self.cancel_events.get(goal_handle.request.observation_id)
        if event is not None:
            event.set()
        return self._CancelResponse.ACCEPT

    def _execute(self, goal_handle: Any) -> Any:
        DetectObjects = self._DetectObjects
        goal = goal_handle.request
        with self._lock:
            self.goals.append(goal)
        cancel_event = threading.Event()
        self.cancel_events[goal.observation_id] = cancel_event
        if self.on_goal is not None:
            self.on_goal(goal)
        deadline = time.monotonic() + self.delay_s
        while time.monotonic() < deadline:
            if goal_handle.is_cancel_requested or cancel_event.is_set():
                goal_handle.canceled()
                result = DetectObjects.Result()
                result.success = False
                result.completion_status = "CANCELLED"
                result.failure_code = "CANCELLED"
                result.failure_message = "mock perception cancelled"
                result.source_observation_id = goal.observation_id
                return result
            time.sleep(0.01)
        result = DetectObjects.Result()
        if goal_handle.is_cancel_requested or cancel_event.is_set():
            goal_handle.canceled()
            result.success = False
            result.completion_status = "CANCELLED"
            result.failure_code = "CANCELLED"
            result.failure_message = "mock perception cancelled"
            result.source_observation_id = goal.observation_id
            return result
        stamp_s = 0.0
        reset_generation = 0
        try:
            ns_part = goal.observation_id.split("-t")[-1]
            stamp_s = int(ns_part) / 1e9
        except Exception:  # noqa: BLE001
            pass
        try:
            generation_part = goal.observation_id.split("-g")[-1].split("-")[0]
            reset_generation = int(generation_part)
        except Exception:  # noqa: BLE001
            pass
        from embodied_interfaces.msg import ObjectDetection
        from embodied_perception.mask_codec import encode_mask
        from embodied_perception.ros_conversions import seconds_to_stamp

        result.success = not bool(self.failure_code)
        result.completion_status = "SUCCESS" if not self.failure_code else "FAILED"
        result.failure_code = str(self.failure_code)
        result.failure_message = (
            f"injected perception failure {self.failure_code}" if self.failure_code else ""
        )
        result.source_observation_id = goal.observation_id
        result.stamp = seconds_to_stamp(stamp_s)
        result.frame_id = "camera_color_optical_frame"
        result.image_width = SCENE_WIDTH
        result.image_height = SCENE_HEIGHT
        result.reset_generation = reset_generation
        result.requested_queries = list(goal.queries)
        result.processed_queries = []
        result.detector_model_id = "IDEA-Research/grounding-dino-tiny"
        result.detector_revision = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
        result.segmenter_model_id = "facebook/sam2.1-hiera-tiny"
        result.segmenter_revision = "de431c4043854a71d8101e17995dfe596bf101a5"
        result.resource_profile = str(goal.resource_profile or "cpu_only")
        result.device = "cpu:float32"
        result.warnings = []
        result.errors = []
        result.stage_timings_json = json.dumps({"total_s": max(0.01, self.delay_s)})
        result.ambiguity_json = "[]"
        result.metadata_json = json.dumps(
            {
                "source_observation_id": goal.observation_id,
                "stamp_sim_s": stamp_s,
                "reset_generation": reset_generation,
                "stage_timings_s": {"total_s": max(0.01, self.delay_s)},
                "inference_duration_s": max(0.01, self.delay_s),
                "pipeline_stats": {"final_detection_count": 1},
            }
        )
        detections: list[Any] = []
        specs = (
            self.detection_provider(goal)
            if self.detection_provider is not None
            else default_detection_specs()
        )
        for index, spec in enumerate(specs or []):
            mask = np.asarray(spec["mask"], dtype=bool)
            rle = encode_mask(mask)
            message = ObjectDetection()
            message.detection_id = str(spec.get("detection_id", f"det_{index + 1:04d}"))
            message.label = str(spec.get("label", "cube"))
            message.matched_query = str(spec.get("matched_query", spec.get("label", "cube")))
            message.model_text_label = str(spec.get("label", "cube"))
            message.confidence = float(spec.get("confidence", 0.85))
            message.bbox_xyxy = [0.0, 0.0, float(SCENE_WIDTH), float(SCENE_HEIGHT)]
            message.bbox_area_px = float(SCENE_WIDTH * SCENE_HEIGHT)
            message.mask_valid = True
            message.mask_width = SCENE_WIDTH
            message.mask_height = SCENE_HEIGHT
            message.mask_rle_counts = [int(v) for v in rle.counts]
            message.mask_area_px = int(rle.foreground_pixels)
            message.mask_area_fraction = float(mask.mean())
            message.mask_quality = float(spec.get("mask_quality", 0.95))
            message.color = str(spec.get("color", "red"))
            message.color_confidence = float(spec.get("color_confidence", 0.9))
            message.color_unknown = bool(spec.get("color_unknown", False))
            message.color_ambiguous = False
            message.border_truncated = False
            message.flags = list(spec.get("flags", []))
            message.source = "grounding_dino"
            message.source_observation_id = goal.observation_id
            message.segmentation_failure = ""
            message.ambiguous = False
            message.ambiguity_reason = ""
            message.ambiguity_candidate_ids = []
            message.ambiguity_candidate_scores = []
            detections.append(message)
        result.detections = detections
        goal_handle.succeed()
        return result

    def destroy(self) -> None:
        try:
            self.server.destroy()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass


_DEFAULT_SCENE_CACHE: dict[str, Any] = {}


def default_scene_depth_and_masks() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    objects = [
        box_object("box", (0.50, 0.0, TABLE_TOP_Z + 0.026), (0.05, 0.05, 0.052)),
        box_object("other", (0.40, 0.15, TABLE_TOP_Z + 0.021), (0.05, 0.05, 0.042)),
    ]
    return render_tabletop_depth(objects)


def default_detection_specs() -> list[dict[str, Any]]:
    if "masks" not in _DEFAULT_SCENE_CACHE:
        _depth, masks = default_scene_depth_and_masks()
        _DEFAULT_SCENE_CACHE["masks"] = masks
    masks = _DEFAULT_SCENE_CACHE["masks"]
    return [
        {
            "label": "cube",
            "matched_query": "cube",
            "mask": masks["box"],
            "confidence": 0.85,
            "color": "red",
        }
    ]


class SceneRosHarness:
    """In-process SceneNode + fake perception server + ROS publishing client."""

    _counter = 0

    def __init__(
        self,
        *,
        parameter_overrides: dict[str, Any] | None = None,
        detection_provider: Any | None = None,
        failure_code: str = "",
        delay_s: float = 0.0,
        on_goal: Any | None = None,
        include_camera_tf: bool = True,
    ) -> None:
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node

        from embodied_scene.scene_node import SceneNode

        SceneRosHarness._counter += 1
        if not rclpy.ok():
            rclpy.init()
            self._initialized = True
        else:
            self._initialized = False
        self.suffix = f"{os.getpid()}_{SceneRosHarness._counter}"
        self.topic_prefix = f"/scene_test_{self.suffix}"
        self.detect_action = f"{self.topic_prefix}/perception/detect"
        self.update_action = f"{self.topic_prefix}/scene/update"
        self.get_graph_service = f"{self.topic_prefix}/scene/get_graph"
        self.graph_topic = f"{self.topic_prefix}/scene/graph"
        self.markers_topic = f"{self.topic_prefix}/scene/markers"
        self.scene_diag_topic = f"{self.topic_prefix}/scene/diagnostics"
        overrides = {
            "observation_wait_timeout_s": 2.0,
            "perception_timeout_s": 5.0,
            "joint_state_max_time_offset_s": 0.05,
            "detect_action": self.detect_action,
            "update_action": self.update_action,
            "get_graph_service": self.get_graph_service,
            "graph_topic": self.graph_topic,
            "markers_topic": self.markers_topic,
            "diagnostics_topic": self.scene_diag_topic,
            "color_topic": f"{self.topic_prefix}/camera/color/image_raw",
            "depth_topic": f"{self.topic_prefix}/camera/depth/image_raw",
            "color_info_topic": f"{self.topic_prefix}/camera/color/camera_info",
            "depth_info_topic": f"{self.topic_prefix}/camera/depth/camera_info",
            "clock_topic": f"{self.topic_prefix}/clock",
            "sim_diagnostics_topic": f"{self.topic_prefix}/sim_diagnostics",
            "joint_states_topic": f"{self.topic_prefix}/joint_states",
            "tf_topic": f"{self.topic_prefix}/tf",
            "tf_static_topic": f"{self.topic_prefix}/tf_static",
        }
        overrides.update(parameter_overrides or {})
        self.scene = SceneNode(parameter_overrides=overrides)
        self.fake = FakePerceptionServer(
            name=f"fake_perception_scene_{os.getpid()}_{self._counter}",
            detection_provider=detection_provider,
            failure_code=failure_code,
            delay_s=delay_s,
            on_goal=on_goal,
            action_name=self.detect_action,
        )
        self.client = Node(f"scene_ros_test_client_{os.getpid()}_{self._counter}")
        self.executor = MultiThreadedExecutor(num_threads=8)
        self.executor.add_node(self.scene.node)
        self.executor.add_node(self.fake.node)
        self.executor.add_node(self.client)
        self.graph_messages: list[Any] = []
        self.marker_messages: list[Any] = []
        self.diagnostic_messages: list[Any] = []
        self.latest_headers: dict[str, Any] = {}
        self.include_camera_tf = bool(include_camera_tf)
        self._camera_position = CAMERA_POSITION.copy()
        self._camera_rotation = CAMERA_ROTATION.copy()
        self._mask_provider = None
        self._published_static = False
        self._spin_stop = threading.Event()
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()
        self._setup_topics_and_clients()
        self._publish_static_tf()

    def _setup_topics_and_clients(self) -> None:
        from diagnostic_msgs.msg import DiagnosticArray
        from rclpy.action import ActionClient
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import CameraInfo, Image, JointState
        from tf2_msgs.msg import TFMessage

        from embodied_interfaces.action import UpdateScene
        from embodied_interfaces.msg import SceneGraph
        from embodied_interfaces.srv import GetSceneGraph

        cam_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        reliable_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.RELIABLE
        )
        tf_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=200, reliability=ReliabilityPolicy.RELIABLE
        )
        tf_static_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=100,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.color_pub = self.client.create_publisher(
            Image, f"{self.topic_prefix}/camera/color/image_raw", cam_qos
        )
        self.depth_pub = self.client.create_publisher(
            Image, f"{self.topic_prefix}/camera/depth/image_raw", cam_qos
        )
        self.color_info_pub = self.client.create_publisher(
            CameraInfo, f"{self.topic_prefix}/camera/color/camera_info", cam_qos
        )
        self.depth_info_pub = self.client.create_publisher(
            CameraInfo, f"{self.topic_prefix}/camera/depth/camera_info", cam_qos
        )
        self.clock_pub = self.client.create_publisher(
            Clock, f"{self.topic_prefix}/clock", reliable_qos
        )
        self.diag_pub = self.client.create_publisher(
            DiagnosticArray, f"{self.topic_prefix}/sim_diagnostics", reliable_qos
        )
        self.joint_pub = self.client.create_publisher(
            JointState,
            f"{self.topic_prefix}/joint_states",
            QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
                reliability=ReliabilityPolicy.BEST_EFFORT,
            ),
        )
        self.tf_pub = self.client.create_publisher(TFMessage, f"{self.topic_prefix}/tf", tf_qos)
        self.tf_static_pub = self.client.create_publisher(
            TFMessage, f"{self.topic_prefix}/tf_static", tf_static_qos
        )
        graph_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        marker_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=2, reliability=ReliabilityPolicy.RELIABLE
        )
        self.client.create_subscription(
            SceneGraph, self.graph_topic, self.graph_messages.append, graph_qos
        )
        from visualization_msgs.msg import MarkerArray

        self.client.create_subscription(
            MarkerArray, self.markers_topic, self.marker_messages.append, marker_qos
        )
        self.client.create_subscription(
            DiagnosticArray, self.scene_diag_topic, self.diagnostic_messages.append, reliable_qos
        )
        self.update_client = ActionClient(self.client, UpdateScene, self.update_action)
        self.get_graph_client = self.client.create_client(GetSceneGraph, self.get_graph_service)
        self._JointState = JointState
        self._Image = Image
        self._CameraInfo = CameraInfo
        self._DiagnosticArray = DiagnosticArray
        self._Clock = Clock
        self._TFMessage = TFMessage
        from diagnostic_msgs.msg import DiagnosticStatus, KeyValue
        from geometry_msgs.msg import TransformStamped

        self._DiagnosticStatus = DiagnosticStatus
        self._KeyValue = KeyValue
        self._TransformStamped = TransformStamped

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

    def _transform_msg(
        self,
        parent: str,
        child: str,
        stamp_s: float,
        position: np.ndarray,
        rotation: np.ndarray,
    ) -> Any:
        from embodied_perception.ros_conversions import seconds_to_stamp

        message = self._TransformStamped()
        message.header.stamp = seconds_to_stamp(stamp_s)
        message.header.frame_id = parent
        message.child_frame_id = child
        quat = matrix_to_quaternion_xyzw(rotation)
        message.transform.translation.x = float(position[0])
        message.transform.translation.y = float(position[1])
        message.transform.translation.z = float(position[2])
        message.transform.rotation.x = float(quat[0])
        message.transform.rotation.y = float(quat[1])
        message.transform.rotation.z = float(quat[2])
        message.transform.rotation.w = float(quat[3])
        return message

    def _robot_frame_names(self) -> list[str]:
        return list(self.scene.config.obstacles.robot_exclusion.frame_ids)

    def _publish_static_tf(self) -> None:
        from embodied_perception.ros_conversions import seconds_to_stamp

        transforms = []
        for frame in self._robot_frame_names():
            msg = self._transform_msg("world", frame, 0.0, np.zeros(3), np.eye(3))
            msg.header.stamp = seconds_to_stamp(0.0)
            transforms.append(msg)
        message = self._TFMessage(transforms=transforms)
        self.tf_static_pub.publish(message)
        self._published_static = True
        time.sleep(0.05)

    def publish_camera_tf(
        self,
        stamp_s: float,
        position: np.ndarray | None = None,
        rotation: np.ndarray | None = None,
    ) -> None:
        if position is not None:
            self._camera_position = np.asarray(position, dtype=float)
        if rotation is not None:
            self._camera_rotation = np.asarray(rotation, dtype=float)
        transform = self._transform_msg(
            "world",
            "camera_color_optical_frame",
            stamp_s,
            self._camera_position,
            self._camera_rotation,
        )
        self.tf_pub.publish(self._TFMessage(transforms=[transform]))

    def publish_clock(self, stamp_s: float) -> None:
        from embodied_perception.ros_conversions import seconds_to_stamp

        message = self._Clock()
        message.clock = seconds_to_stamp(stamp_s)
        self.clock_pub.publish(message)

    def publish_joint_state(self, stamp_s: float, positions: list[float] | None = None) -> None:
        from embodied_perception.ros_conversions import seconds_to_stamp

        message = self._JointState()
        message.header.stamp = seconds_to_stamp(stamp_s)
        message.name = [f"panda_joint{i}" for i in range(1, 8)] + [
            "panda_finger_joint1",
            "panda_finger_joint2",
        ]
        base = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]
        if positions is not None:
            base = [float(v) for v in positions]
        message.position = base + [0.04, 0.04]
        self.joint_pub.publish(message)

    def publish_diagnostics(self, reset_generation: int, stamp_s: float = 0.0) -> None:
        from embodied_perception.ros_conversions import seconds_to_stamp

        array = self._DiagnosticArray()
        array.header.stamp = seconds_to_stamp(stamp_s)
        status = self._DiagnosticStatus()
        status.name = "simulation"
        status.level = bytes([0])
        status.values = [self._KeyValue(key="reset_generation", value=str(int(reset_generation)))]
        array.status = [status]
        self.diag_pub.publish(array)

    def _camera_info_msg(self, stamp_s: float) -> Any:
        from embodied_perception.ros_conversions import seconds_to_stamp

        info = camera_info_dict()
        message = self._CameraInfo()
        message.header.stamp = seconds_to_stamp(stamp_s)
        message.header.frame_id = "camera_color_optical_frame"
        message.width = info["width"]
        message.height = info["height"]
        message.distortion_model = info["distortion_model"]
        message.k = info["k"]
        message.d = info["d"]
        message.r = info["r"]
        message.p = info["p"]
        return message

    def publish_observation(
        self,
        stamp_s: float = 2.0,
        *,
        reset_generation: int = 0,
        depth: np.ndarray | None = None,
        rgb: np.ndarray | None = None,
        camera_info: Any | None = None,
        publish_diagnostics: bool = True,
        publish_clock: bool = True,
        publish_joint: bool = True,
        joint_positions: list[float] | None = None,
        camera_tf: bool = True,
    ) -> str:
        from embodied_perception.ros_conversions import make_image_msg, seconds_to_stamp

        self.wait_until(
            lambda: (
                self.scene.node.count_subscribers(self.scene.color_topic) > 0
                and self.scene.node.count_subscribers(self.scene.depth_topic) > 0
                and self.scene.node.count_subscribers(self.scene.raw_diagnostics_topic) > 0
                and self.scene.node.count_subscribers(self.scene.tf_topic) > 0
            ),
            3.0,
            "scene node subscriptions",
        )
        if depth is None:
            depth, _ = default_scene_depth_and_masks()
        depth = np.asarray(depth, dtype=np.float32)
        if rgb is None:
            rgb = np.full((SCENE_HEIGHT, SCENE_WIDTH, 3), 120, dtype=np.uint8)
        if publish_diagnostics:
            self.publish_diagnostics(reset_generation, stamp_s)
            self.wait_until(
                lambda: (
                    self.scene.buffer.reset_generation_known
                    and self.scene.buffer.reset_generation == int(reset_generation)
                ),
                2.0,
                "scene buffer reset generation",
            )
        if publish_clock:
            self.publish_clock(stamp_s)
        if publish_joint:
            self.publish_joint_state(stamp_s, joint_positions)
        if camera_tf:
            self.publish_camera_tf(stamp_s)
        stamp = seconds_to_stamp(stamp_s)
        color_message = make_image_msg(
            rgb, "rgb8", stamp_sim_s=stamp_s, frame_id="camera_color_optical_frame"
        )
        depth_message = self._Image()
        depth_message.header.stamp = stamp
        depth_message.header.frame_id = "camera_color_optical_frame"
        depth_message.height = int(depth.shape[0])
        depth_message.width = int(depth.shape[1])
        depth_message.encoding = "32FC1"
        depth_message.is_bigendian = 0
        depth_message.step = int(depth.shape[1] * 4)
        depth_message.data = np.ascontiguousarray(depth, dtype="<f4").tobytes()
        info = camera_info or self._camera_info_msg(stamp_s)
        self.color_pub.publish(color_message)
        self.depth_pub.publish(depth_message)
        self.color_info_pub.publish(info)
        self.depth_info_pub.publish(info)
        stamp_ns = int(round(stamp_s * 1e9))
        observation_id = f"obs-g{int(reset_generation)}-t{stamp_ns}"
        self.wait_until(
            lambda: self.scene.buffer.get(observation_id) is not None,
            2.5,
            f"scene observation {observation_id}",
        )
        self.latest_headers[observation_id] = {
            "stamp_s": stamp_s,
            "reset_generation": reset_generation,
        }
        return observation_id

    def make_update_goal(self, *, reason: str = "test", force_refresh: bool = True) -> Any:
        from embodied_interfaces.action import UpdateScene

        goal = UpdateScene.Goal()
        goal.reason = str(reason)
        goal.force_refresh = bool(force_refresh)
        return goal

    def send_update_async(
        self, goal: Any, *, feedback_callback: Any | None = None
    ) -> tuple[Any, Any]:
        self.wait_until(
            lambda: self.update_client.server_is_ready(), 3.0, "scene update action server"
        )
        send_future = self.update_client.send_goal_async(goal, feedback_callback=feedback_callback)
        self.wait_until(lambda: send_future.done(), 3.0, "scene goal acceptance")
        handle = send_future.result()
        result_future = (
            handle.get_result_async() if handle is not None and handle.accepted else None
        )
        return handle, result_future

    def wait_result(self, result_future: Any, timeout_s: float = 5.0) -> Any:
        self.wait_until(lambda: result_future.done(), timeout_s, "scene action result")
        return result_future.result()

    def send_update(self, goal: Any, *, timeout_s: float = 5.0) -> tuple[Any, Any]:
        feedback: list[Any] = []
        handle, future = self.send_update_async(goal, feedback_callback=feedback.append)
        result = self.wait_result(future, timeout_s=timeout_s) if future is not None else None
        return result, feedback

    def call_get_graph(
        self, *, require_planning_usable: bool = False, request_id: str = "req"
    ) -> Any:
        from embodied_interfaces.srv import GetSceneGraph

        self.wait_until(
            lambda: self.get_graph_client.service_is_ready(), 3.0, "get_scene_graph service"
        )
        request = GetSceneGraph.Request()
        request.request_id = request_id
        request.require_planning_usable = bool(require_planning_usable)
        future = self.get_graph_client.call_async(request)
        self.wait_until(lambda: future.done(), 3.0, "get_scene_graph response")
        return future.result()

    def close(self) -> None:
        self._spin_stop.set()
        if self._spin_thread.is_alive():
            self._spin_thread.join(timeout=1.5)
        try:
            self.scene.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.fake.destroy()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.executor.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.scene.destroy()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.client.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if self._initialized:
            import rclpy

            if rclpy.ok():
                rclpy.shutdown()
