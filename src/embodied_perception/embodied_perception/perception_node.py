"""ROS 2 event-driven perception node exposing /perception/detect."""

from __future__ import annotations

import json
import os
import signal
import threading
import time
import uuid
from typing import Any

import numpy as np

from .configuration import (
    ConfigError,
    PerceptionConfig,
    default_config_dir,
    load_perception_config,
)
from .debug_visualization import render_debug_image
from .inference_worker import PerceptionWorkerClient
from .observation_buffer import ObservationBuffer
from .ros_conversions import (
    failure_result_from_error,
    make_image_msg,
    parse_camera_info_message,
    parse_depth_image_message,
    parse_rgb_image_message,
    result_to_ros,
    stamp_to_seconds,
)
from .types import (
    COMPLETION_CANCELLED,
    COMPLETION_FAILED,
    COMPLETION_STALE_OBSERVATION,
    MODE_INVENTORY,
    MODE_TARGETED,
    VALID_MODES,
    PerceptionError,
    PipelineOptions,
)


class PerceptionNode:
    """Thin ROS 2 wrapper around the ROS-free pipeline in an isolated worker."""

    def __init__(self, parameter_overrides: dict[str, Any] | None = None) -> None:
        from rclpy.action import ActionServer
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image

        from embodied_interfaces.action import DetectObjects

        overrides = [
            Parameter(name, value=value)
            for name, value in sorted((parameter_overrides or {}).items())
        ]
        self.node = Node("perception_node", parameter_overrides=overrides)
        # Observation/state streams run on a dedicated single-threaded executor
        # thread so they remain live during long inference callbacks without
        # making the action executor busy-spin on ready subscriptions.
        self.io_node = Node(f"perception_node_io_{os.getpid()}_{id(self)}")
        self._io_executor = SingleThreadedExecutor()
        self._io_executor.add_node(self.io_node)
        self.node.declare_parameter("config_dir", "")
        self.node.declare_parameter("perception_config", "")
        self.node.declare_parameter("resource_profile", "")
        self.node.declare_parameter("model_root", "")
        self.node.declare_parameter("debug_image_enabled", False)
        self.node.declare_parameter("debug_image_topic", "")
        self.node.declare_parameter("worker_mode", "")
        self.node.declare_parameter("observation_wait_timeout_s", -1.0)
        self.node.declare_parameter("default_timeout_s", -1.0)

        config_dir_param = str(self.node.get_parameter("config_dir").value or "") or None
        config_file_param = str(self.node.get_parameter("perception_config").value or "") or None
        self.config: PerceptionConfig = load_perception_config(
            config_dir_param, config_file=config_file_param
        )
        self.config_dir = str(
            default_config_dir() if config_dir_param is None else config_dir_param
        )
        profile_param = str(self.node.get_parameter("resource_profile").value or "")
        self.profile_name = profile_param or self.config.default_profile
        if self.profile_name not in self.config.verified_profiles:
            raise ConfigError(
                f"resource profile {self.profile_name!r} is not verified; verified profiles: "
                f"{', '.join(self.config.verified_profiles)}"
            )
        if self.config.worker.mode != "process":
            raise ConfigError(
                "perception_node requires worker.mode='process' for isolated inference"
            )
        model_root_param = str(self.node.get_parameter("model_root").value or "") or None
        self.model_root = model_root_param
        self.debug_image_enabled = bool(
            self.node.get_parameter("debug_image_enabled").value
        ) or bool(self.config.debug_image.enabled_default)
        debug_topic = str(self.node.get_parameter("debug_image_topic").value or "")
        self.debug_image_topic = debug_topic or self.config.debug_image.topic
        observation_wait_override = float(
            self.node.get_parameter("observation_wait_timeout_s").value
        )
        self.observation_wait_timeout_s = (
            observation_wait_override
            if observation_wait_override >= 0.0
            else self.config.rgbd.observation_wait_timeout_s
        )
        default_timeout_override = float(self.node.get_parameter("default_timeout_s").value)
        if default_timeout_override >= 0.0:
            if (
                not np.isfinite(default_timeout_override)
                or default_timeout_override < 0.1
                or default_timeout_override > self.config.worker.max_timeout_s
            ):
                raise ConfigError(
                    f"default_timeout_s must be in [0.1, {self.config.worker.max_timeout_s}]"
                )
            self.default_timeout_s = float(default_timeout_override)
        else:
            self.default_timeout_s = float(self.config.worker.default_timeout_s)
        self.log = self.node.get_logger()

        self._action_group = ReentrantCallbackGroup()
        self.buffer = ObservationBuffer(self.config.rgbd)
        self._request_lock = threading.Lock()
        self._request_counter = 0
        self._active_request_id: str | None = None
        self._shutdown_complete = False

        camera_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        camera_info_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        clock_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        diagnostics_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._subs = [
            self.io_node.create_subscription(
                Image,
                self.config.rgbd.color_topic,
                self._on_color_image,
                camera_qos,
            ),
            self.io_node.create_subscription(
                Image,
                self.config.rgbd.depth_topic,
                self._on_depth_image,
                camera_qos,
            ),
            self.io_node.create_subscription(
                CameraInfo,
                self.config.rgbd.color_info_topic,
                self._on_color_info,
                camera_info_qos,
            ),
            self.io_node.create_subscription(
                CameraInfo,
                self.config.rgbd.depth_info_topic,
                self._on_depth_info,
                camera_info_qos,
            ),
        ]
        from diagnostic_msgs.msg import DiagnosticArray
        from rosgraph_msgs.msg import Clock

        self._subs.extend(
            [
                self.io_node.create_subscription(
                    Clock,
                    self.config.rgbd.clock_topic,
                    self._on_clock,
                    clock_qos,
                ),
                self.io_node.create_subscription(
                    DiagnosticArray,
                    self.config.rgbd.diagnostics_topic,
                    self._on_diagnostics,
                    diagnostics_qos,
                ),
            ]
        )
        self._io_thread = threading.Thread(
            target=self._spin_io_executor, name="perception_node_io_spin", daemon=True
        )
        self._io_thread.start()
        self.debug_pub = self.node.create_publisher(
            Image,
            self.debug_image_topic,
            QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            ),
        )
        self.worker = PerceptionWorkerClient(
            config_dir=self.config_dir,
            model_root=self.model_root,
            profile_name=self.profile_name,
            startup_timeout_s=self.config.worker.startup_timeout_s,
            cancel_terminate_grace_s=self.config.worker.cancel_terminate_grace_s,
            shutdown_timeout_s=self.config.worker.shutdown_timeout_s,
        )
        self.action_server = ActionServer(
            self.node,
            DetectObjects,
            self.config.outputs.get("detect_action", "/perception/detect"),
            execute_callback=self._execute_detect,
            cancel_callback=self._cancel_callback,
            callback_group=self._action_group,
        )
        self._debug_publish_count = 0
        self._cancel_ack_count = 0
        detect_action = self.config.outputs.get("detect_action", "/perception/detect")
        self.log.info(
            f"perception_node ready: action={detect_action} debug_topic={self.debug_image_topic} "
            f"profile={self.profile_name} models_local_only=true"
        )

    # ---------------------------------------------------------- subscriptions
    def _on_color_image(self, message: Any) -> None:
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
        try:
            info = parse_camera_info_message(message)
            self.buffer.ingest_color_camera_info(
                info,
                stamp_sim_s=info["stamp_sim_s"],
                frame_id=info["frame_id"],
            )
        except PerceptionError as exc:
            self.log.warning(f"color camera info rejected: {exc.code}: {exc.message}")
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"color camera info parse failed: {type(exc).__name__}: {exc}")

    def _on_depth_info(self, message: Any) -> None:
        try:
            info = parse_camera_info_message(message)
            self.buffer.ingest_depth_camera_info(
                info,
                stamp_sim_s=info["stamp_sim_s"],
                frame_id=info["frame_id"],
            )
        except PerceptionError as exc:
            self.log.warning(f"depth camera info rejected: {exc.code}: {exc.message}")
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"depth camera info parse failed: {type(exc).__name__}: {exc}")

    def _on_clock(self, message: Any) -> None:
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
                    self.buffer.set_reset_generation(int(float(raw)))
        except Exception:  # noqa: BLE001
            pass

    # -------------------------------------------------------------- actions
    def _cancel_callback(self, _goal_handle: Any) -> Any:
        from rclpy.action import CancelResponse

        return CancelResponse.ACCEPT

    def _next_request_id(self) -> str:
        with self._request_lock:
            self._request_counter += 1
            return f"perception-{self._request_counter:06d}-{uuid.uuid4().hex[:6]}"

    def _publish_feedback(self, goal_handle: Any, phase: str) -> None:
        from embodied_interfaces.action import DetectObjects

        feedback = DetectObjects.Feedback()
        feedback.phase = str(phase)
        feedback.progress = 0.0
        try:
            goal_handle.publish_feedback(feedback)
        except Exception:  # noqa: BLE001
            pass

    def _finish_goal(self, goal_handle: Any, status: str) -> None:
        try:
            if status == "SUCCESS":
                goal_handle.succeed()
            elif status == "CANCELED":
                goal_handle.canceled()
            else:
                goal_handle.abort()
        except Exception as exc:  # noqa: BLE001
            self.log.warning(f"goal state transition warning: {type(exc).__name__}: {exc}")

    def _abort_failure(
        self,
        goal_handle: Any,
        *,
        request_id: str,
        completion_status: str,
        code: str,
        message: str,
        stage: str,
        bundle: Any = None,
        requested_queries: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        goal_state: str = "ABORT",
    ) -> Any:
        from embodied_interfaces.action import DetectObjects

        observation = bundle.info if bundle is not None else None
        result_obj = failure_result_from_error(
            request_id=request_id,
            completion_status=completion_status,
            error_code=code,
            error_message=message,
            frame_id=observation.frame_id if observation is not None else "",
            stamp_sim_s=observation.stamp_sim_s if observation is not None else 0.0,
            source_observation_id=observation.observation_id if observation is not None else "",
            image_width=observation.width if observation is not None else 0,
            image_height=observation.height if observation is not None else 0,
            reset_generation=observation.reset_generation if observation is not None else 0,
            requested_queries=requested_queries,
            resource_profile=self.profile_name,
            stage=stage,
            metadata=metadata,
        )
        result_msg = result_to_ros(result_obj, result_message=DetectObjects.Result())
        self._finish_goal(goal_handle, goal_state)
        return result_msg

    def _validate_goal(
        self, request: Any, request_id: str, goal_handle: Any
    ) -> tuple[Any, str | None]:
        mode = str(request.mode).strip().upper()
        if mode not in VALID_MODES:
            return None, self._abort_failure(
                goal_handle,
                request_id=request_id,
                completion_status=COMPLETION_FAILED,
                code="INVALID_MODE",
                message=f"mode must be INVENTORY or TARGETED, got {request.mode!r}",
                stage="goal_validation",
                requested_queries=list(request.queries),
            )
        queries = [str(q) for q in request.queries]
        if mode == MODE_TARGETED and not queries:
            return None, self._abort_failure(
                goal_handle,
                request_id=request_id,
                completion_status=COMPLETION_FAILED,
                code="INVALID_QUERY",
                message="TARGETED mode requires at least one query phrase",
                stage="goal_validation",
            )
        if len(queries) > self.config.query.max_queries_per_request:
            return None, self._abort_failure(
                goal_handle,
                request_id=request_id,
                completion_status=COMPLETION_FAILED,
                code="INVALID_QUERY",
                message=(
                    f"query count {len(queries)} exceeds maximum "
                    f"{self.config.query.max_queries_per_request}"
                ),
                stage="goal_validation",
                requested_queries=queries,
            )
        for index, query in enumerate(queries):
            if not query.strip():
                return None, self._abort_failure(
                    goal_handle,
                    request_id=request_id,
                    completion_status=COMPLETION_FAILED,
                    code="INVALID_QUERY",
                    message=f"query {index} is empty",
                    stage="goal_validation",
                    requested_queries=queries,
                )
            if len(query.strip()) > self.config.query.max_query_chars:
                return None, self._abort_failure(
                    goal_handle,
                    request_id=request_id,
                    completion_status=COMPLETION_FAILED,
                    code="INVALID_QUERY",
                    message=f"query {index} exceeds maximum length",
                    stage="goal_validation",
                    requested_queries=queries,
                )
        timeout = float(request.timeout_sec)
        if not np.isfinite(timeout) or timeout < 0.0:
            return None, self._abort_failure(
                goal_handle,
                request_id=request_id,
                completion_status=COMPLETION_FAILED,
                code="INVALID_TIMEOUT",
                message="timeout_sec must be finite and non-negative",
                stage="goal_validation",
            )
        if timeout == 0.0:
            timeout = self.default_timeout_s
        if timeout > self.config.worker.max_timeout_s:
            return None, self._abort_failure(
                goal_handle,
                request_id=request_id,
                completion_status=COMPLETION_FAILED,
                code="INVALID_TIMEOUT",
                message=(
                    f"timeout_sec {timeout:.3f} exceeds maximum "
                    f"{self.config.worker.max_timeout_s:.3f}"
                ),
                stage="goal_validation",
            )
        overrides: dict[str, float | None] = {}
        for field_name, raw_value in (
            ("box_threshold_override", float(request.box_threshold_override)),
            ("text_threshold_override", float(request.text_threshold_override)),
        ):
            if not np.isfinite(raw_value) or raw_value < 0.0 or raw_value > 1.0:
                return None, self._abort_failure(
                    goal_handle,
                    request_id=request_id,
                    completion_status=COMPLETION_FAILED,
                    code="INVALID_THRESHOLD",
                    message=f"{field_name} must be finite and in [0, 1]",
                    stage="goal_validation",
                )
            overrides[field_name] = None if raw_value == 0.0 else raw_value
        requested_profile = str(request.resource_profile).strip()
        if requested_profile:
            if requested_profile in self.config.unverified_profiles:
                return None, self._abort_failure(
                    goal_handle,
                    request_id=request_id,
                    completion_status=COMPLETION_FAILED,
                    code="UNVERIFIED_RESOURCE_PROFILE",
                    message=(
                        f"resource profile {requested_profile!r} is unverified and not enabled"
                    ),
                    stage="goal_validation",
                )
            if requested_profile != self.profile_name:
                return None, self._abort_failure(
                    goal_handle,
                    request_id=request_id,
                    completion_status=COMPLETION_FAILED,
                    code="RESOURCE_PROFILE_MISMATCH",
                    message=(
                        f"perception_node is running profile {self.profile_name!r}; "
                        f"requested {requested_profile!r}"
                    ),
                    stage="goal_validation",
                )
        return {
            "mode": mode,
            "queries": queries,
            "instruction": str(request.instruction),
            "return_debug_image": bool(request.return_debug_image),
            "observation_id": str(request.observation_id).strip(),
            "timeout_s": float(timeout),
            "box_threshold_override": overrides["box_threshold_override"],
            "text_threshold_override": overrides["text_threshold_override"],
        }, None

    def _select_observation(
        self,
        observation_id: str,
        goal_handle: Any,
        *,
        request_id: str,
        timeout_deadline: float,
    ) -> tuple[Any, str | None]:
        if observation_id:
            bundle = self.buffer.get_current(observation_id)
            if bundle is None:
                existing = self.buffer.get(observation_id)
                code = "RESET_INVALIDATED" if existing is not None else "MISSING_OBSERVATION"
                message = (
                    "observation belongs to an older reset generation"
                    if existing is not None
                    else f"observation {observation_id!r} is not available"
                )
                return None, self._abort_failure(
                    goal_handle,
                    request_id=request_id,
                    completion_status=COMPLETION_STALE_OBSERVATION,
                    code=code,
                    message=message,
                    stage="observation_selection",
                )
        else:
            wait_timeout = min(
                self.observation_wait_timeout_s,
                max(0.0, timeout_deadline - time.monotonic()),
            )
            deadline = time.monotonic() + wait_timeout
            bundle = None
            while time.monotonic() < deadline:
                if goal_handle.is_cancel_requested:
                    self._cancel_ack_count += 1
                    return None, self._abort_failure(
                        goal_handle,
                        request_id=request_id,
                        completion_status=COMPLETION_CANCELLED,
                        code="CANCELLED",
                        message="request cancelled while waiting for observation",
                        stage="observation_selection",
                        goal_state="CANCEL",
                    )
                bundle = self.buffer.latest()
                if bundle is not None:
                    break
                time.sleep(0.02)
            if bundle is None:
                return None, self._abort_failure(
                    goal_handle,
                    request_id=request_id,
                    completion_status=COMPLETION_FAILED,
                    code="MISSING_OBSERVATION",
                    message="no synchronized RGB-D observation was received before timeout",
                    stage="observation_selection",
                )
        # Check reset generation and freshness at request acceptance.
        current_generation = (
            self.buffer.reset_generation if self.buffer.reset_generation_known else None
        )
        reason = self.buffer.stale_reason(
            bundle,
            current_sim_time_s=self.buffer.sim_time_s,
            current_generation=current_generation,
        )
        if reason is not None:
            code = (
                "RESET_INVALIDATED"
                if current_generation is not None
                and int(bundle.info.reset_generation) != int(current_generation)
                else "STALE_OBSERVATION"
            )
            return None, self._abort_failure(
                goal_handle,
                request_id=request_id,
                completion_status=COMPLETION_STALE_OBSERVATION,
                code=code,
                message=f"observation rejected as stale: {reason}",
                stage="observation_selection",
                bundle=bundle,
            )
        return bundle, None

    def _execute_detect(self, goal_handle: Any) -> Any:
        from embodied_interfaces.action import DetectObjects

        request = goal_handle.request
        request_id = self._next_request_id()
        accepted_wall = time.monotonic()
        self._publish_feedback(goal_handle, "WAITING_FOR_OBSERVATION")
        with self._request_lock:
            if self._active_request_id is not None:
                return self._abort_failure(
                    goal_handle,
                    request_id=request_id,
                    completion_status=COMPLETION_FAILED,
                    code="PERCEPTION_BUSY",
                    message=(
                        f"perception worker is busy with request {self._active_request_id!r}; "
                        "concurrent inference goals are rejected deterministically"
                    ),
                    stage="goal_validation",
                    requested_queries=list(request.queries),
                    metadata={"active_request_id": self._active_request_id},
                )
            self._active_request_id = request_id
        bundle = None
        try:
            validated, error_result = self._validate_goal(request, request_id, goal_handle)
            if error_result is not None:
                return error_result
            assert validated is not None
            timeout_s = float(validated["timeout_s"])
            timeout_deadline = accepted_wall + timeout_s
            self._publish_feedback(goal_handle, "WAITING_FOR_OBSERVATION")
            bundle, error_result = self._select_observation(
                validated["observation_id"],
                goal_handle,
                request_id=request_id,
                timeout_deadline=timeout_deadline,
            )
            if error_result is not None:
                return error_result
            assert bundle is not None
            observation_age_start_s = self.buffer.age_sim_s(bundle, self.buffer.sim_time_s)
            observation_age_start_wall = self.buffer.age_wall_s(bundle)
            options = PipelineOptions(
                mode=validated["mode"],
                instruction=validated["instruction"],
                request_id=request_id,
                box_threshold_override=validated["box_threshold_override"],
                text_threshold_override=validated["text_threshold_override"],
                resource_profile=self.profile_name,
                return_debug_image=bool(validated["return_debug_image"]),
                observation=bundle.info,
                include_raw_candidates=True,
                observation_age_at_start_s=observation_age_start_s,
                current_sim_time_s=None,
                current_reset_generation=None,
            )
            self._publish_feedback(goal_handle, "LOADING_DETECTOR")
            try:
                self.worker.ensure_started()
            except PerceptionError as exc:
                return self._abort_failure(
                    goal_handle,
                    request_id=request_id,
                    completion_status=COMPLETION_FAILED,
                    code=exc.code,
                    message=exc.message,
                    stage=exc.stage,
                    bundle=bundle,
                    requested_queries=list(
                        validated["queries"] or self.config.inventory_vocabulary
                        if validated["mode"] == MODE_INVENTORY
                        else validated["queries"]
                    ),
                )
            remaining = max(0.05, timeout_deadline - time.monotonic())
            self.log.info(
                json.dumps(
                    {
                        "event": "perception_request_start",
                        "request_id": request_id,
                        "mode": validated["mode"],
                        "observation_id": bundle.info.observation_id,
                        "stamp_sim_s": bundle.info.stamp_sim_s,
                        "reset_generation": bundle.info.reset_generation,
                        "timeout_s": timeout_s,
                        "observation_age_start_sim_s": observation_age_start_s,
                    },
                    sort_keys=True,
                )
            )
            outcome = self.worker.run_request(
                request_id=request_id,
                rgb=bundle.rgb,
                queries=validated["queries"] if validated["queries"] else None,
                options=options,
                timeout_s=remaining,
                progress_callback=lambda phase: self._publish_feedback(goal_handle, phase),
                cancel_check=lambda: bool(goal_handle.is_cancel_requested),
            )
            payload = outcome.result_payload or {}
            if "pipeline_stats" not in payload or not isinstance(
                payload.get("pipeline_stats"), dict
            ):
                payload["pipeline_stats"] = {}
            # Suppress results if cancellation arrived after the worker finished.
            if goal_handle.is_cancel_requested and outcome.status == "RESULT":
                outcome.status = "CANCELLED"
                payload = {
                    **failure_result_from_error(
                        request_id=request_id,
                        completion_status=COMPLETION_CANCELLED,
                        error_code="CANCELLED",
                        error_message="request cancelled; late worker result suppressed",
                        frame_id=bundle.info.frame_id,
                        stamp_sim_s=bundle.info.stamp_sim_s,
                        source_observation_id=bundle.info.observation_id,
                        image_width=bundle.info.width,
                        image_height=bundle.info.height,
                        reset_generation=bundle.info.reset_generation,
                        requested_queries=list(request.queries),
                        resource_profile=self.profile_name,
                        stage="worker_cancellation",
                    ).to_dict(),
                }
            extra_metadata: dict[str, Any] = {
                "worker_diagnostics": outcome.diagnostics,
                "observation_age_at_start_sim_s": observation_age_start_s,
                "observation_age_at_start_wall_s": observation_age_start_wall,
                "debug_image_published": False,
            }
            if outcome.status == "RESULT" and payload.get("success"):
                current_generation = (
                    self.buffer.reset_generation if self.buffer.reset_generation_known else None
                )
                if current_generation is not None and int(current_generation) != int(
                    bundle.info.reset_generation
                ):
                    result_msg = self._abort_failure(
                        goal_handle,
                        request_id=request_id,
                        completion_status=COMPLETION_STALE_OBSERVATION,
                        code="RESET_INVALIDATED",
                        message=(
                            "observation reset generation changed during inference; "
                            "result discarded"
                        ),
                        stage="result_freshness",
                        bundle=bundle,
                        requested_queries=list(payload.get("requested_queries", [])),
                        metadata=extra_metadata,
                    )
                    return result_msg
                sim_now = self.buffer.sim_time_s
                age_result = self.buffer.age_sim_s(bundle, sim_now)
                freshness = self.buffer.freshness_label(
                    bundle,
                    current_sim_time_s=sim_now,
                    current_generation=current_generation,
                )
                payload["observation_age_at_result_s"] = age_result
                payload["scene_freshness"] = freshness
                if freshness == "AGED":
                    payload.setdefault("warnings", []).append(
                        "source observation aged during inference; result is labeled AGED "
                        "and is not a fresh current-scene claim"
                    )
                extra_metadata.update(
                    {
                        "observation_age_at_result_sim_s": age_result,
                        "scene_freshness": freshness,
                    }
                )
                if validated["return_debug_image"] or self.debug_image_enabled:
                    try:
                        debug_rgb = render_debug_image(bundle.rgb, payload, self.config)
                        debug_msg = make_image_msg(
                            debug_rgb,
                            "rgb8",
                            stamp_sim_s=bundle.info.stamp_sim_s,
                            frame_id=bundle.info.frame_id,
                        )
                        self.debug_pub.publish(debug_msg)
                        self._debug_publish_count += 1
                        extra_metadata["debug_image_published"] = True
                        extra_metadata["debug_image_frame_id"] = bundle.info.frame_id
                        extra_metadata["debug_image_stamp_sim_s"] = bundle.info.stamp_sim_s
                    except Exception as exc:  # noqa: BLE001
                        payload.setdefault("warnings", []).append(
                            f"debug image generation failed: {type(exc).__name__}: {exc}"
                        )
                        extra_metadata["debug_image_error"] = f"{type(exc).__name__}: {exc}"
                result_msg = DetectObjects.Result()
                from .ros_conversions import payload_to_ros_result

                payload_to_ros_result(
                    payload, result_message=result_msg, extra_metadata=extra_metadata
                )
                self.log.info(
                    json.dumps(
                        {
                            "event": "perception_request_complete",
                            "request_id": request_id,
                            "completion_status": payload.get("completion_status"),
                            "success": bool(payload.get("success")),
                            "detection_count": len(payload.get("detections", [])),
                            "observation_id": bundle.info.observation_id,
                            "scene_freshness": freshness,
                            "worker_completed": outcome.diagnostics.get("worker_result_s"),
                        },
                        sort_keys=True,
                    )
                )
                self._finish_goal(goal_handle, "SUCCESS")
                return result_msg
            if outcome.status == "CANCELLED":
                self._cancel_ack_count += 1
                result_msg = DetectObjects.Result()
                from .ros_conversions import payload_to_ros_result

                payload_to_ros_result(
                    payload, result_message=result_msg, extra_metadata=extra_metadata
                )
                self.log.info(
                    json.dumps(
                        {
                            "event": "perception_request_cancelled",
                            "request_id": request_id,
                            "cancellation_ack_s": outcome.diagnostics.get("cancellation_ack_s"),
                            "worker_terminated": outcome.diagnostics.get(
                                "worker_terminated", False
                            ),
                            "worker_completed_after_cancel": outcome.diagnostics.get(
                                "worker_completed_after_cancel", False
                            ),
                        },
                        sort_keys=True,
                    )
                )
                self._finish_goal(goal_handle, "CANCELED")
                return result_msg
            if outcome.status == "TIMEOUT":
                extra_metadata["worker_diagnostics"] = outcome.diagnostics
                result_msg = DetectObjects.Result()
                from .ros_conversions import payload_to_ros_result

                payload_to_ros_result(
                    payload, result_message=result_msg, extra_metadata=extra_metadata
                )
                self.log.info(
                    json.dumps(
                        {
                            "event": "perception_request_timeout",
                            "request_id": request_id,
                            "worker_terminated": outcome.diagnostics.get(
                                "worker_terminated", False
                            ),
                            "worker_completed_after_timeout": outcome.diagnostics.get(
                                "worker_completed_after_timeout", False
                            ),
                        },
                        sort_keys=True,
                    )
                )
                self._finish_goal(goal_handle, "ABORT")
                return result_msg
            extra_metadata["worker_diagnostics"] = outcome.diagnostics
            result_msg = DetectObjects.Result()
            from .ros_conversions import payload_to_ros_result

            payload_to_ros_result(payload, result_message=result_msg, extra_metadata=extra_metadata)
            self._finish_goal(goal_handle, "ABORT")
            return result_msg
        except Exception as exc:  # noqa: BLE001
            self.log.error(f"perception action failure: {type(exc).__name__}: {exc}")
            return self._abort_failure(
                goal_handle,
                request_id=request_id,
                completion_status=COMPLETION_FAILED,
                code="PERCEPTION_INTERNAL_ERROR",
                message=f"{type(exc).__name__}: {exc}",
                stage="node",
                bundle=bundle,
            )
        finally:
            with self._request_lock:
                if self._active_request_id == request_id:
                    self._active_request_id = None

    # --------------------------------------------------------------- shutdown
    def _spin_io_executor(self) -> None:
        try:
            self._io_executor.spin()
        except Exception:  # noqa: BLE001
            pass

    def shutdown(self) -> None:
        if self._shutdown_complete:
            return
        self._shutdown_complete = True
        try:
            self.action_server.destroy()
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
        for sub in self._subs:
            try:
                self.io_node.destroy_subscription(sub)
            except Exception:  # noqa: BLE001
                pass
        try:
            self.io_node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.worker.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.get_logger().info(
                f"perception_node shut down (debug_images_published={self._debug_publish_count}, "
                f"cancellations_acknowledged={self._cancel_ack_count})"
            )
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
    perception_node: PerceptionNode | None = None
    executor: MultiThreadedExecutor | None = None
    spin_thread: threading.Thread | None = None
    try:
        perception_node = PerceptionNode()
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(perception_node.node)

        def _spin_executor() -> None:
            try:
                executor.spin()
            except Exception:  # noqa: BLE001
                pass

        spin_thread = threading.Thread(
            target=_spin_executor, name="perception_node_ros_spin", daemon=True
        )
        spin_thread.start()
        while rclpy.ok() and not stop_event.wait(0.1):
            pass
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        if perception_node is not None:
            try:
                perception_node.log.fatal(f"perception_node failed: {type(exc).__name__}: {exc}")
            except Exception:  # noqa: BLE001
                pass
        else:
            print(f"perception_node failed to start: {type(exc).__name__}: {exc}")
        raise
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
        if perception_node is not None:
            try:
                perception_node.shutdown()
            except Exception:  # noqa: BLE001
                pass
        if perception_node is not None:
            try:
                perception_node.node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
