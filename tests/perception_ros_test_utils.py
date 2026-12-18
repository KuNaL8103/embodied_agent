"""Test helpers for ROS perception integration tests (mocked worker target)."""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

os.environ.setdefault("ROS_DOMAIN_ID", "77")

import numpy as np

from embodied_perception.types import MASK_RLE_ENCODING

MOCK_DETECTION_MASK_COUNTS = [0, 64 * 64]


def mock_worker_target(
    connection: Any,
    config_dir: str | None,
    model_root: str | None,
    profile_name: str,
    cancel_event: Any,
) -> None:
    del config_dir, model_root, profile_name
    connection.send(
        {
            "type": "ready",
            "pid": os.getpid(),
            "pipeline_error": None,
            "worker_mode": "process",
        }
    )
    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):
            break
        command = message.get("cmd")
        if command == "shutdown":
            break
        if command != "run":
            continue
        request_id = str(message.get("request_id", ""))
        options = dict(message.get("options", {}))
        observation = dict(options.get("observation") or {})
        instruction = str(options.get("instruction", "normal"))
        queries = message.get("queries") or []
        width = int(observation.get("width", 64))
        height = int(observation.get("height", 64))
        mask_counts = [0, width * height]
        payload = {
            "request_id": request_id,
            "source_observation_id": str(observation.get("observation_id", "")),
            "stamp_sim_s": float(observation.get("stamp_sim_s", 0.0)),
            "frame_id": str(observation.get("frame_id", "")),
            "image_width": width,
            "image_height": height,
            "reset_generation": int(observation.get("reset_generation", 0)),
            "requested_queries": list(queries),
            "processed_queries": [
                {
                    "original": str(q),
                    "formatted_phrase": str(q),
                    "canonical_category": "cube",
                }
                for q in queries
            ],
            "query_batches": [],
            "model_info": {
                "detector": {
                    "model_id": "IDEA-Research/grounding-dino-tiny",
                    "revision": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
                },
                "segmenter": {
                    "model_id": "facebook/sam2.1-hiera-tiny",
                    "revision": "de431c4043854a71d8101e17995dfe596bf101a5",
                },
            },
            "detections": [
                {
                    "detection_id": "det_0001",
                    "label": "cube",
                    "matched_query": str(queries[0]) if queries else "cube",
                    "model_text_label": "cube",
                    "confidence": 0.80,
                    "bbox_xyxy": [4.0, 4.0, float(width - 4), float(height - 4)],
                    "bbox_area_px": float((width - 8) * (height - 8)),
                    "mask": {
                        "encoding": MASK_RLE_ENCODING,
                        "width": width,
                        "height": height,
                        "counts": mask_counts,
                        "foreground_pixels": width * height,
                    },
                    "mask_valid": True,
                    "mask_quality": 0.95,
                    "mask_area_px": width * height,
                    "mask_area_fraction": 1.0,
                    "color": {
                        "label": "red",
                        "confidence": 0.96,
                        "unknown": False,
                        "ambiguous": False,
                        "stats": {},
                    },
                    "flags": [],
                    "border_truncated": False,
                    "ambiguity": None,
                    "source": "grounding_dino",
                    "source_observation_id": str(observation.get("observation_id", "")),
                    "segmentation_failure": None,
                    "query_index": 0,
                }
            ],
            "stage_timings_s": {
                "detector_inference_s": 0.01,
                "segmenter_total_s": 0.01,
                "total_s": 0.03,
            },
            "resource_profile": str(options.get("resource_profile", "cpu_only")),
            "device": {"device": "cpu", "precision": "float32"},
            "completion_status": "SUCCESS",
            "success": True,
            "failure_code": None,
            "failure_message": None,
            "warnings": [],
            "errors": [],
            "ambiguity_infos": [],
            "raw_candidate_count": 1,
            "thresholded_candidate_count": 1,
            "suppressed_count": 0,
            "raw_candidates": [],
            "suppression_events": [],
            "segmentation_failures": [],
            "pipeline_stats": {"final_detection_count": 1},
            "observation": observation,
            "observation_age_at_start_s": options.get("observation_age_at_start_s"),
            "observation_age_at_result_s": None,
            "inference_duration_s": 0.03,
            "scene_freshness": "CURRENT",
        }
        for phase in ("DETECTING", "SEGMENTING", "FILTERING", "FINALIZING"):
            connection.send({"type": "progress", "request_id": request_id, "phase": phase})
        if instruction == "slow_cancel":
            while not cancel_event.is_set():
                time.sleep(0.005)
            # Intentionally emit a late result after cancel to test suppression.
            time.sleep(0.02)
            connection.send({"type": "result", "request_id": request_id, "result": payload})
            continue
        if instruction == "wait_reset":
            time.sleep(0.4)
            connection.send({"type": "result", "request_id": request_id, "result": payload})
            continue
        if instruction == "timeout_ignore_cancel":
            time.sleep(3.0)
            connection.send({"type": "result", "request_id": request_id, "result": payload})
            continue
        if instruction == "crash":
            raise SystemExit(9)
        if instruction == "failure":
            payload.update(
                {
                    "success": False,
                    "completion_status": "FAILED",
                    "failure_code": "MODEL_LOAD_FAILED",
                    "failure_message": "injected model load failure",
                    "detections": [],
                }
            )
            connection.send({"type": "result", "request_id": request_id, "result": payload})
            continue
        connection.send({"type": "result", "request_id": request_id, "result": payload})


class PerceptionRosHarness:
    """In-process perception_node + real worker-client with mocked worker target."""

    _counter = 0

    def __init__(
        self,
        *,
        parameter_overrides: dict[str, Any] | None = None,
        use_real_worker_client: bool = True,
        worker_target: Any = mock_worker_target,
    ) -> None:
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node

        PerceptionRosHarness._counter += 1
        if not rclpy.ok():
            rclpy.init()
            self._initialized = True
        else:
            self._initialized = False
        from embodied_perception.inference_worker import PerceptionWorkerClient
        from embodied_perception.perception_node import PerceptionNode

        overrides = {
            "observation_wait_timeout_s": 0.25,
            "default_timeout_s": 3.0,
        }
        overrides.update(parameter_overrides or {})
        self.perception = PerceptionNode(parameter_overrides=overrides)
        if use_real_worker_client:
            self.perception.worker = PerceptionWorkerClient(
                config_dir=self.perception.config_dir,
                model_root=self.perception.model_root,
                profile_name=self.perception.profile_name,
                startup_timeout_s=3.0,
                cancel_terminate_grace_s=0.25,
                shutdown_timeout_s=1.0,
                start_method="spawn",
                worker_target=worker_target,
            )
        self.client_node = Node(f"perception_test_client_{os.getpid()}_{self._counter}")
        self.executor = MultiThreadedExecutor(num_threads=6)
        self.executor.add_node(self.perception.node)
        self.executor.add_node(self.client_node)
        self._spin_stop = threading.Event()
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()
        self._setup_client_topics()

    def _setup_client_topics(self) -> None:
        from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
        from rclpy.action import ActionClient
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image

        from embodied_interfaces.action import DetectObjects
        from embodied_perception.ros_conversions import seconds_to_stamp

        self._DiagnosticArray = DiagnosticArray
        self._DiagnosticStatus = DiagnosticStatus
        self._KeyValue = KeyValue
        self._CameraInfo = CameraInfo
        self._Image = Image
        self._seconds_to_stamp = seconds_to_stamp
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.color_pub = self.client_node.create_publisher(Image, "/camera/color/image_raw", qos)
        self.depth_pub = self.client_node.create_publisher(Image, "/camera/depth/image_raw", qos)
        self.color_info_pub = self.client_node.create_publisher(
            CameraInfo, "/camera/color/camera_info", qos
        )
        self.depth_info_pub = self.client_node.create_publisher(
            CameraInfo, "/camera/depth/camera_info", qos
        )
        self.diag_pub = self.client_node.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.action_client = ActionClient(self.client_node, DetectObjects, "/perception/detect")
        self._debug_messages: list[Any] = []
        qos_debug = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.client_node.create_subscription(
            Image, "/perception/debug_image", self._debug_messages.append, qos_debug
        )
        self._diagnostics_received = 0
        self.client_node.create_subscription(
            DiagnosticArray, "/diagnostics", self._on_diag_echo, 10
        )

    def _on_diag_echo(self, _message: Any) -> None:
        self._diagnostics_received += 1

    def _spin_loop(self) -> None:
        import rclpy

        while not self._spin_stop.is_set() and rclpy.ok():
            try:
                self.executor.spin_once(timeout_sec=0.02)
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

    def publish_observation(
        self,
        stamp_sim_s: float,
        *,
        reset_generation: int = 0,
        frame_id: str = "camera_color_optical_frame",
        width: int = 64,
        height: int = 64,
    ) -> str:
        from sensor_msgs.msg import CameraInfo, Image
        from std_msgs.msg import Header

        self.wait_until(
            lambda: (
                self.color_pub.get_subscription_count() > 0
                and self.depth_pub.get_subscription_count() > 0
                and self.diag_pub.get_subscription_count() > 0
                and self.depth_info_pub.get_subscription_count() > 0
            ),
            3.0,
            "perception subscriptions",
        )

        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        rgb[:, :] = (214, 38, 38)
        depth = np.ones((height, width), dtype=np.float32)
        stamp = self._seconds_to_stamp(stamp_sim_s)
        color_msg = Image(
            header=Header(stamp=stamp, frame_id=frame_id),
            height=height,
            width=width,
            encoding="rgb8",
            is_bigendian=0,
            step=width * 3,
            data=rgb.tobytes(),
        )
        depth_msg = Image(
            header=Header(stamp=stamp, frame_id=frame_id),
            height=height,
            width=width,
            encoding="32FC1",
            is_bigendian=0,
            step=width * 4,
            data=np.ascontiguousarray(depth, dtype="<f4").tobytes(),
        )
        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = frame_id
        info.width = width
        info.height = height
        info.distortion_model = "plumb_bob"
        info.k = [80.0, 0.0, width / 2.0, 0.0, 80.0, height / 2.0, 0.0, 0.0, 1.0]
        info.d = [0.0] * 5
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [80.0, 0.0, width / 2.0, 0.0, 0.0, 80.0, height / 2.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        array = self._DiagnosticArray()
        array.header.stamp = stamp
        status = self._DiagnosticStatus()
        status.name = "simulation"
        status.level = bytes([0])
        status.message = "running"
        status.values = [self._KeyValue(key="reset_generation", value=str(int(reset_generation)))]
        array.status = [status]
        self.diag_pub.publish(array)
        self.wait_until(
            lambda: (
                self.perception.buffer.reset_generation_known
                and self.perception.buffer.reset_generation == int(reset_generation)
            ),
            2.0,
            "observation reset generation update",
        )
        self.color_pub.publish(color_msg)
        self.depth_pub.publish(depth_msg)
        self.color_info_pub.publish(info)
        self.depth_info_pub.publish(info)
        ns = int(round(stamp_sim_s * 1_000_000_000))
        return f"obs-g{reset_generation}-t{ns}"

    def publish_reset_generation(self, generation: int, stamp_sim_s: float = 0.0) -> None:
        array = self._DiagnosticArray()
        array.header.stamp = self._seconds_to_stamp(stamp_sim_s)
        status = self._DiagnosticStatus()
        status.name = "simulation"
        status.level = bytes([0])
        status.message = "running"
        status.values = [self._KeyValue(key="reset_generation", value=str(int(generation)))]
        array.status = [status]
        self.diag_pub.publish(array)

    def wait_for_observation(self, timeout_s: float = 3.0, expected_id: str | None = None) -> None:
        if expected_id:
            self.wait_until(
                lambda: self.perception.buffer.get(expected_id) is not None,
                timeout_s,
                f"observation {expected_id}",
            )
        else:
            self.wait_until(
                lambda: self.perception.buffer.latest() is not None,
                timeout_s,
                "observation bundle",
            )

    def make_goal(
        self,
        *,
        mode: str = "INVENTORY",
        queries: list[str] | None = None,
        instruction: str = "",
        return_debug_image: bool = False,
        observation_id: str = "",
        timeout_sec: float = 0.0,
        box_threshold_override: float = 0.0,
        text_threshold_override: float = 0.0,
        resource_profile: str = "",
    ) -> Any:
        from embodied_interfaces.action import DetectObjects

        goal = DetectObjects.Goal()
        goal.mode = mode
        goal.queries = list(queries or [])
        goal.instruction = instruction
        goal.return_debug_image = bool(return_debug_image)
        goal.observation_id = observation_id
        goal.timeout_sec = float(timeout_sec)
        goal.box_threshold_override = float(box_threshold_override)
        goal.text_threshold_override = float(text_threshold_override)
        goal.resource_profile = str(resource_profile)
        return goal

    def send_goal_async(self, goal: Any, *, feedback_callback: Any = None) -> Any:
        self.wait_until(
            lambda: self.action_client.server_is_ready(),
            3.0,
            "perception action server",
        )
        send_future = self.action_client.send_goal_async(goal, feedback_callback=feedback_callback)
        self.wait_until(lambda: send_future.done(), 3.0, "goal acceptance future")
        goal_handle = send_future.result()
        result_future = goal_handle.get_result_async() if goal_handle.accepted else None
        return goal_handle, result_future

    def wait_result(self, result_future: Any, timeout_s: float = 5.0) -> Any:
        if result_future is None:
            return None
        self.wait_until(lambda: result_future.done(), timeout_s, "action result")
        return result_future.result()

    def send_goal(self, goal: Any, *, timeout_s: float = 5.0) -> tuple[Any, Any]:
        feedback: list[Any] = []
        _goal_handle, result_future = self.send_goal_async(goal, feedback_callback=feedback.append)
        result = self.wait_result(result_future, timeout_s=timeout_s)
        return result, feedback

    def parse_metadata(self, result: Any) -> dict[str, Any]:
        return json.loads(result.result.metadata_json)

    def close(self) -> None:
        self._spin_stop.set()
        if self._spin_thread.is_alive():
            self._spin_thread.join(timeout=1.5)
        try:
            self.perception.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.executor.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.perception.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.client_node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if self._initialized:
            import rclpy

            if rclpy.ok():
                rclpy.shutdown()
