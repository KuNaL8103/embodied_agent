"""Thin ROS 2 action node exposing the local symbolic task planner."""

from __future__ import annotations

import json
import queue
import signal
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from .configuration import PlanningConfigError, load_planning_config
from .llm_client import OllamaClient
from .planner import PlanningRequest, PlanningService
from .schemas import ExtractionResultModel, PlanResultModel, PlanStatus

_OPERATIONAL_CODES = frozenset(
    {
        "OLLAMA_UNAVAILABLE",
        "MODEL_UNAVAILABLE",
        "MODEL_DIGEST_MISMATCH",
        "REQUEST_TIMEOUT",
        "CANCELLED",
        "NETWORK_ERROR",
        "HTTP_ERROR",
        "SERVER_ERROR",
        "UNEXPECTED_API_RESPONSE",
        "INVALID_ENDPOINT",
        "REMOTE_ENDPOINT_REJECTED",
        "INVALID_REQUEST",
        "INVALID_SCENE_GRAPH",
        "SCENE_REQUIRED",
        "STALE_SCENE",
        "SCENE_NOT_USABLE",
        "SCENE_NOT_LIVE",
        "SCENE_TOO_LARGE",
        "SCENE_NOT_AVAILABLE",
        "SCENE_SERVICE_UNAVAILABLE",
        "SCENE_SERVICE_TIMEOUT",
        "SCENE_REFERENCE_MISMATCH",
        "HOLDING_STATE_INVALID",
        "INVALID_MODE",
        "BUSY",
        "INTERNAL_ERROR",
    }
)


def _json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def _plan_public_json(result: PlanResultModel) -> str:
    payload = {
        "status": result.status.value,
        "objective": result.objective,
        "ambiguities": [item.model_dump(mode="json") for item in result.ambiguities],
        "steps": [item.model_dump(mode="json") for item in result.steps],
        "goal_predicates": [item.model_dump(mode="json") for item in result.goal_predicates],
        "constraints": [item.model_dump(mode="json") for item in result.constraints],
        "reasons": list(result.reasons),
        "perception_queries": list(result.perception_queries),
        "references": list(result.references),
        "scene_id": result.scene_id,
        "scene_version": result.scene_version,
        "reset_generation": result.reset_generation,
        "scene_source_mode": result.scene_source_mode,
        "model_identity": result.model_identity.model_dump(mode="json"),
        "prompt_version": result.prompt_version,
        "catalog_hash": result.catalog_hash,
        "validation_report": result.validation_report.model_dump(mode="json"),
        "generation": result.generation.model_dump(mode="json"),
        "trace_id": result.trace_id,
    }
    return _json_dumps(payload)


class TaskPlannerNode:
    """ROS 2 action wrapper; inference runs in a worker thread outside callbacks."""

    def __init__(self, parameter_overrides: dict[str, Any] | None = None) -> None:
        from rclpy.action import ActionServer
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

        from embodied_interfaces.action import PlanTask
        from embodied_interfaces.msg import SceneGraph
        from embodied_interfaces.srv import GetSceneGraph

        overrides = [
            Parameter(name, value=value)
            for name, value in sorted((parameter_overrides or {}).items())
        ]
        self.node = Node("task_planner_node", parameter_overrides=overrides)
        for name, default in (
            ("config_dir", ""),
            ("planning_config", ""),
            ("action_name", ""),
            ("scene_graph_topic", ""),
            ("get_graph_service", ""),
            ("ollama_endpoint", ""),
            ("model", ""),
            ("expected_digest", ""),
            ("timeout_s", -1.0),
            ("num_thread", -1),
            ("keep_alive", ""),
            ("reject_recorded_scene", False),
            ("trace_enabled", True),
        ):
            self.node.declare_parameter(name, default)
        config_dir_raw = str(self.node.get_parameter("config_dir").value or "")
        planning_file = str(self.node.get_parameter("planning_config").value or "") or None
        config_dir = Path(config_dir_raw) if config_dir_raw else None
        config = load_planning_config(config_dir, config_file=planning_file)
        endpoint = (
            str(self.node.get_parameter("ollama_endpoint").value or "") or config.llm.endpoint
        )
        model = str(self.node.get_parameter("model").value or "") or config.llm.model
        digest_override = self.node.get_parameter("expected_digest").value
        expected_digest = (
            str(digest_override)
            if digest_override is not None and str(digest_override).strip()
            else config.llm.expected_digest
        )
        timeout_param = float(self.node.get_parameter("timeout_s").value)
        timeout_s = timeout_param if timeout_param > 0.0 else config.llm.timeout_s
        if timeout_s > config.node.max_timeout_s:
            timeout_s = config.node.max_timeout_s
        num_thread_param = int(self.node.get_parameter("num_thread").value)
        num_thread = num_thread_param if num_thread_param > 0 else config.llm.num_thread
        keep_alive = str(self.node.get_parameter("keep_alive").value or "") or config.llm.keep_alive
        llm_cfg = replace(
            config.llm,
            endpoint=endpoint.rstrip("/"),
            model=model,
            expected_digest=expected_digest.strip().lower(),
            timeout_s=float(timeout_s),
            num_thread=int(num_thread),
            keep_alive=keep_alive,
        )
        reject_recorded_param = bool(self.node.get_parameter("reject_recorded_scene").value)
        node_cfg = replace(
            config.node,
            action_name=str(self.node.get_parameter("action_name").value or "")
            or config.node.action_name,
            scene_graph_topic=str(self.node.get_parameter("scene_graph_topic").value or "")
            or config.node.scene_graph_topic,
            get_graph_service=str(self.node.get_parameter("get_graph_service").value or "")
            or config.node.get_graph_service,
            reject_recorded_scene=bool(reject_recorded_param or config.node.reject_recorded_scene),
        )
        self.config = replace(config, llm=llm_cfg, node=node_cfg)
        self.trace_enabled = bool(self.node.get_parameter("trace_enabled").value)
        self.client = OllamaClient(self.config.llm)
        self.service = PlanningService(
            config=self.config,
            llm_client=self.client,
            trace_enabled=self.trace_enabled,
            write_traces=self.trace_enabled,
        )
        self.log = self.node.get_logger()
        self._callback_group = ReentrantCallbackGroup()
        self._request_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._active_cancel: threading.Event | None = None
        self._active_request_id = ""
        self._request_counter = 0
        self._scene_lock = threading.Lock()
        self._scene_info: dict[str, Any] | None = None
        self._scene_counter = 0
        self._shutdown_event = threading.Event()
        self._PlanTask = PlanTask
        self._GetSceneGraph = GetSceneGraph

        graph_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._scene_sub = self.node.create_subscription(
            SceneGraph,
            self.config.node.scene_graph_topic,
            self._on_scene_graph,
            graph_qos,
            callback_group=self._callback_group,
        )
        self._get_graph_client = self.node.create_client(
            GetSceneGraph,
            self.config.node.get_graph_service,
            callback_group=self._callback_group,
        )
        self._action_server = ActionServer(
            self.node,
            PlanTask,
            self.config.node.action_name,
            execute_callback=self._execute_plan,
            cancel_callback=self._cancel_callback,
            callback_group=self._callback_group,
        )
        self.log.info(
            "task_planner_node ready: action="
            f"{self.config.node.action_name} model={self.config.llm.model} "
            f"endpoint={self.config.llm.endpoint} prompt={self.config.prompt.version} "
            f"num_thread={self.config.llm.num_thread} timeout_s={self.config.llm.timeout_s}"
        )

    # --------------------------------------------------------------- callbacks
    def _on_scene_graph(self, message: Any) -> None:
        with self._scene_lock:
            self._scene_info = {
                "scene_id": str(message.scene_id),
                "scene_version": int(message.scene_version),
                "reset_generation": int(message.reset_generation),
                "source_mode": str(message.source_mode),
                "freshness": str(message.scene_freshness).upper(),
                "planning_usable": bool(message.planning_usable),
                "received_monotonic_s": time.monotonic(),
            }
            self._scene_counter += 1

    def _scene_snapshot(self) -> dict[str, Any] | None:
        with self._scene_lock:
            return dict(self._scene_info) if self._scene_info is not None else None

    def _cancel_callback(self, _goal_handle: Any) -> Any:
        from rclpy.action import CancelResponse

        with self._state_lock:
            cancel = self._active_cancel
        if cancel is not None:
            cancel.set()
        return CancelResponse.ACCEPT

    def _next_request_id(self) -> str:
        self._request_counter += 1
        return f"planreq-{self._request_counter:06d}-{uuid.uuid4().hex[:6]}"

    def _publish_feedback(
        self,
        goal_handle: Any,
        *,
        phase: str,
        progress: float,
        instruction: str,
        allow_clarification: bool,
        request_id: str,
        status: str = "RUNNING",
    ) -> None:
        feedback = self._PlanTask.Feedback()
        feedback.phase = str(phase)
        feedback.progress = float(max(0.0, min(1.0, progress)))
        feedback.instruction = str(instruction)[:200]
        feedback.allow_clarification_request = bool(allow_clarification)
        feedback.request_id = str(request_id)
        feedback.status = str(status)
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

    # ----------------------------------------------------------- scene lookup
    def _fetch_scene_graph_via_service(
        self, goal_handle: Any, request_id: str
    ) -> tuple[str, str, str]:
        timeout = float(self.config.node.service_call_timeout_s)
        if not self._get_graph_client.wait_for_service(timeout_sec=timeout):
            return "", "SCENE_SERVICE_UNAVAILABLE", "scene graph service is unavailable"
        request = self._GetSceneGraph.Request()
        request.request_id = request_id
        request.require_planning_usable = True
        future = self._get_graph_client.call_async(request)
        done = threading.Event()
        future.add_done_callback(lambda _future: done.set())
        deadline = time.monotonic() + timeout
        while not done.wait(0.05):
            if goal_handle.is_cancel_requested:
                return "", "CANCELLED", "cancelled while waiting for scene graph service"
            if time.monotonic() >= deadline:
                return "", "SCENE_SERVICE_TIMEOUT", "scene graph service call timed out"
        try:
            response = future.result()
        except Exception as exc:  # noqa: BLE001
            return "", "SCENE_SERVICE_UNAVAILABLE", f"scene graph service failed: {exc}"
        if response is None:
            return "", "SCENE_SERVICE_UNAVAILABLE", "scene graph service returned no response"
        if not bool(response.available):
            return (
                "",
                "SCENE_NOT_AVAILABLE",
                str(response.message or "no scene graph is available"),
            )
        if not bool(response.planning_usable):
            return (
                "",
                "SCENE_NOT_USABLE",
                str(response.message or "scene graph is not planning usable"),
            )
        if not str(response.graph_json):
            return "", "INVALID_SCENE_GRAPH", "scene graph service returned empty graph JSON"
        return str(response.graph_json), "", ""

    def _scene_precheck_error(
        self, latest: dict[str, Any] | None, graph: Any
    ) -> tuple[str, str] | None:
        if latest is None:
            return None
        allowed = set(self.config.planning.allowed_scene_freshness)
        metadata = graph.metadata
        if latest["scene_id"] != str(graph.scene_id):
            return (
                "STALE_SCENE",
                "a newer or different scene graph is currently published by scene_node",
            )
        if int(latest["reset_generation"]) != int(metadata.reset_generation):
            return (
                "STALE_SCENE",
                "scene reset generation changed after the supplied graph",
            )
        if int(latest["scene_version"]) > int(metadata.scene_version):
            return (
                "STALE_SCENE",
                f"supplied graph version {metadata.scene_version} is older than published "
                f"version {latest['scene_version']}",
            )
        if int(latest["scene_version"]) == int(metadata.scene_version) and (
            not bool(latest["planning_usable"]) or str(latest["freshness"]) not in allowed
        ):
            return (
                "STALE_SCENE",
                "latest published scene graph is stale or not planning usable",
            )
        return None

    def _scene_changed_during_generation(
        self, start_latest: dict[str, Any] | None, graph: Any
    ) -> tuple[bool, str]:
        end_latest = self._scene_snapshot()
        if end_latest is None:
            return False, ""
        if start_latest is not None and all(
            end_latest.get(key) == start_latest.get(key)
            for key in (
                "scene_id",
                "scene_version",
                "reset_generation",
                "freshness",
                "planning_usable",
            )
        ):
            return False, ""
        error = self._scene_precheck_error(end_latest, graph)
        if error is None:
            return False, ""
        return True, error[1]

    # ------------------------------------------------------------- action entry
    def _execute_plan(self, goal_handle: Any) -> Any:
        request = goal_handle.request
        accepted_wall = time.monotonic()
        if not self._request_lock.acquire(blocking=False):
            return self._busy_result(goal_handle, request, accepted_wall)
        cancel_event = threading.Event()
        request_id = str(request.request_id or "").strip() or self._next_request_id()
        with self._state_lock:
            self._active_cancel = cancel_event
            self._active_request_id = request_id
        graph = None
        result_payload: PlanResultModel | ExtractionResultModel | None = None
        try:
            mode = str(request.mode or "PLAN").strip().upper()
            if mode not in ("EXTRACT_QUERIES", "PLAN", "REPAIR"):
                failure = self.service.failure_result(
                    request=PlanningRequest(
                        mode=mode, instruction=str(request.instruction), request_id=request_id
                    ),
                    error_code="INVALID_MODE",
                    error_message=(
                        f"mode must be EXTRACT_QUERIES, PLAN or REPAIR; got {request.mode!r}"
                    ),
                )
                return self._fill_and_finish(
                    goal_handle,
                    failure,
                    request=request,
                    request_id=request_id,
                    accepted_wall=accepted_wall,
                    effective_timeout=0.0,
                    mode=mode,
                )
            requested_timeout = float(request.timeout_s)
            if requested_timeout <= 0.0:
                requested_timeout = float(self.config.node.default_timeout_s)
            effective_timeout = min(
                requested_timeout,
                float(self.config.node.max_timeout_s),
                float(self.config.llm.timeout_s),
            )
            self._publish_feedback(
                goal_handle,
                phase="RESOLVING_OBJECTS",
                progress=0.02,
                instruction=str(request.instruction),
                allow_clarification=bool(request.allow_clarification_request),
                request_id=request_id,
            )
            scene_graph_json = str(request.scene_graph_json or "")
            scene_reference = str(request.scene_reference or "").strip()
            if not scene_graph_json:
                if goal_handle.is_cancel_requested:
                    raise _CancelledByClient()
                scene_graph_json, error_code, error_message = self._fetch_scene_graph_via_service(
                    goal_handle, request_id
                )
                if error_code:
                    if error_code == "CANCELLED":
                        raise _CancelledByClient()
                    failure = self.service.failure_result(
                        request=PlanningRequest(
                            mode=mode,
                            instruction=str(request.instruction),
                            request_id=request_id,
                        ),
                        error_code=error_code,
                        error_message=error_message,
                    )
                    return self._fill_and_finish(
                        goal_handle,
                        failure,
                        request=request,
                        request_id=request_id,
                        accepted_wall=accepted_wall,
                        effective_timeout=effective_timeout,
                        mode=mode,
                    )
            try:
                from embodied_scene.graph import SceneGraphModel

                graph = SceneGraphModel.from_json(scene_graph_json)
            except Exception as exc:  # noqa: BLE001
                failure = self.service.failure_result(
                    request=PlanningRequest(
                        mode=mode,
                        instruction=str(request.instruction),
                        request_id=request_id,
                    ),
                    error_code="INVALID_SCENE_GRAPH",
                    error_message=f"invalid scene graph JSON: {exc}",
                )
                return self._fill_and_finish(
                    goal_handle,
                    failure,
                    request=request,
                    request_id=request_id,
                    accepted_wall=accepted_wall,
                    effective_timeout=effective_timeout,
                    mode=mode,
                )
            if scene_reference and scene_reference.lower() != "latest":
                if str(graph.scene_id) != scene_reference:
                    failure = self.service.failure_result(
                        request=PlanningRequest(
                            mode=mode,
                            instruction=str(request.instruction),
                            request_id=request_id,
                        ),
                        graph=graph,
                        error_code="SCENE_REFERENCE_MISMATCH",
                        error_message=(
                            f"scene_reference {scene_reference!r} does not match supplied "
                            f"graph scene_id {graph.scene_id!r}"
                        ),
                    )
                    return self._fill_and_finish(
                        goal_handle,
                        failure,
                        request=request,
                        request_id=request_id,
                        accepted_wall=accepted_wall,
                        effective_timeout=effective_timeout,
                        mode=mode,
                    )
            if (
                self.config.node.reject_recorded_scene
                and str(graph.metadata.source_mode) == "offline_artifact_replay"
            ):
                failure = self.service.failure_result(
                    request=PlanningRequest(
                        mode=mode,
                        instruction=str(request.instruction),
                        request_id=request_id,
                    ),
                    graph=graph,
                    error_code="SCENE_NOT_LIVE",
                    error_message="recorded offline scene graph rejected as live planning input",
                )
                return self._fill_and_finish(
                    goal_handle,
                    failure,
                    request=request,
                    request_id=request_id,
                    accepted_wall=accepted_wall,
                    effective_timeout=effective_timeout,
                    mode=mode,
                )
            start_latest = self._scene_snapshot()
            precheck = self._scene_precheck_error(start_latest, graph)
            if precheck is not None:
                failure = self.service.failure_result(
                    request=PlanningRequest(
                        mode=mode,
                        instruction=str(request.instruction),
                        request_id=request_id,
                    ),
                    graph=graph,
                    error_code=precheck[0],
                    error_message=precheck[1],
                )
                return self._fill_and_finish(
                    goal_handle,
                    failure,
                    request=request,
                    request_id=request_id,
                    accepted_wall=accepted_wall,
                    effective_timeout=effective_timeout,
                    mode=mode,
                )
            planning_request = PlanningRequest(
                mode=mode,
                instruction=str(request.instruction),
                scene_graph=graph,
                scene_graph_json=scene_graph_json,
                holding_state_json=str(request.holding_state_json or ""),
                previous_plan_json=str(request.previous_plan_json or ""),
                failure_context=str(request.failure_context or ""),
                request_id=request_id,
                expected_scene_version=int(request.expected_scene_version),
                expected_reset_generation=int(request.expected_reset_generation),
                require_reset_generation=bool(request.require_reset_generation),
                allow_clarification_request=bool(request.allow_clarification_request),
                timeout_s=effective_timeout,
                allow_recorded_scene=not self.config.node.reject_recorded_scene,
            )
            feedback_queue: queue.Queue[tuple[str, float, str]] = queue.Queue()

            def progress_callback(phase: str, progress: float, message: str) -> None:
                feedback_queue.put((str(phase), float(progress), str(message)))

            holder: dict[str, Any] = {}

            def worker() -> None:
                try:
                    if mode == "EXTRACT_QUERIES":
                        holder["result"] = self.service.extract_queries(
                            planning_request,
                            cancel=cancel_event,
                            progress=progress_callback,
                        )
                    else:
                        holder["result"] = self.service.plan(
                            planning_request,
                            cancel=cancel_event,
                            progress=progress_callback,
                        )
                except Exception as exc:  # noqa: BLE001
                    holder["error"] = f"{type(exc).__name__}: {exc}"

            inference_thread = threading.Thread(
                target=worker, name="task_planner_inference", daemon=True
            )
            inference_thread.start()
            outer_deadline = time.monotonic() + effective_timeout + 2.0
            canceled_by_client = False
            timed_out = False
            while inference_thread.is_alive():
                if goal_handle.is_cancel_requested and not cancel_event.is_set():
                    cancel_event.set()
                    canceled_by_client = True
                if time.monotonic() > outer_deadline and not cancel_event.is_set():
                    cancel_event.set()
                    timed_out = True
                while True:
                    try:
                        phase, value, _message = feedback_queue.get_nowait()
                    except queue.Empty:
                        break
                    self._publish_feedback(
                        goal_handle,
                        phase=phase,
                        progress=value,
                        instruction=str(request.instruction),
                        allow_clarification=bool(request.allow_clarification_request),
                        request_id=request_id,
                    )
                time.sleep(0.02)
            inference_thread.join(timeout=1.0)
            while True:
                try:
                    phase, value, _message = feedback_queue.get_nowait()
                except queue.Empty:
                    break
                self._publish_feedback(
                    goal_handle,
                    phase=phase,
                    progress=value,
                    instruction=str(request.instruction),
                    allow_clarification=bool(request.allow_clarification_request),
                    request_id=request_id,
                )
            if canceled_by_client or goal_handle.is_cancel_requested or cancel_event.is_set():
                if timed_out and not (canceled_by_client or goal_handle.is_cancel_requested):
                    failure = self.service.failure_result(
                        request=planning_request,
                        graph=graph,
                        error_code="REQUEST_TIMEOUT",
                        error_message="planning request exceeded the bounded node deadline",
                    )
                    return self._fill_and_finish(
                        goal_handle,
                        failure,
                        request=request,
                        request_id=request_id,
                        accepted_wall=accepted_wall,
                        effective_timeout=effective_timeout,
                        mode=mode,
                        canceled=True,
                    )
                worker_result = holder.get("result")
                if (
                    isinstance(worker_result, (PlanResultModel, ExtractionResultModel))
                    and getattr(worker_result, "error_code", "") == "CANCELLED"
                ):
                    failure = worker_result
                else:
                    failure = self.service.failure_result(
                        request=planning_request,
                        graph=graph,
                        error_code="CANCELLED",
                        error_message=(
                            "planning request cancelled; any late model response was discarded "
                            "and never accepted as a plan"
                        ),
                    )
                return self._fill_and_finish(
                    goal_handle,
                    failure,
                    request=request,
                    request_id=request_id,
                    accepted_wall=accepted_wall,
                    effective_timeout=effective_timeout,
                    mode=mode,
                    canceled=True,
                )
            if "error" in holder:
                failure = self.service.failure_result(
                    request=planning_request,
                    graph=graph,
                    error_code="INTERNAL_ERROR",
                    error_message=f"planner worker failed: {holder['error']}",
                )
                return self._fill_and_finish(
                    goal_handle,
                    failure,
                    request=request,
                    request_id=request_id,
                    accepted_wall=accepted_wall,
                    effective_timeout=effective_timeout,
                    mode=mode,
                )
            result_payload = holder.get("result")
            if result_payload is None:
                failure = self.service.failure_result(
                    request=planning_request,
                    graph=graph,
                    error_code="INTERNAL_ERROR",
                    error_message="planner returned no result",
                )
                return self._fill_and_finish(
                    goal_handle,
                    failure,
                    request=request,
                    request_id=request_id,
                    accepted_wall=accepted_wall,
                    effective_timeout=effective_timeout,
                    mode=mode,
                )
            changed, reason = self._scene_changed_during_generation(start_latest, graph)
            if changed:
                failure = self.service.failure_result(
                    request=planning_request,
                    graph=graph,
                    error_code="SCENE_CHANGED",
                    error_message=(
                        "scene changed during inference; late planning result was rejected: "
                        + reason
                    ),
                )
                return self._fill_and_finish(
                    goal_handle,
                    failure,
                    request=request,
                    request_id=request_id,
                    accepted_wall=accepted_wall,
                    effective_timeout=effective_timeout,
                    mode=mode,
                )
            return self._fill_and_finish(
                goal_handle,
                result_payload,
                request=request,
                request_id=request_id,
                accepted_wall=accepted_wall,
                effective_timeout=effective_timeout,
                mode=mode,
            )
        except _CancelledByClient:
            failure = self.service.failure_result(
                request=PlanningRequest(
                    mode=str(request.mode or "PLAN"),
                    instruction=str(request.instruction),
                    request_id=request_id,
                ),
                graph=graph,
                error_code="CANCELLED",
                error_message="planning request cancelled by client",
            )
            return self._fill_and_finish(
                goal_handle,
                failure,
                request=request,
                request_id=request_id,
                accepted_wall=accepted_wall,
                effective_timeout=0.0,
                mode=str(request.mode or "PLAN"),
                canceled=True,
            )
        except Exception as exc:  # noqa: BLE001
            import traceback

            self.log.error(
                f"task planner internal failure: {type(exc).__name__}: {exc}\n"
                f"{traceback.format_exc()[-2000:]}"
            )
            failure = self.service.failure_result(
                request=PlanningRequest(
                    mode=str(request.mode or "PLAN"),
                    instruction=str(request.instruction),
                    request_id=request_id,
                ),
                graph=graph,
                error_code="INTERNAL_ERROR",
                error_message=f"task planner internal failure: {type(exc).__name__}: {exc}",
            )
            return self._fill_and_finish(
                goal_handle,
                failure,
                request=request,
                request_id=request_id,
                accepted_wall=accepted_wall,
                effective_timeout=0.0,
                mode=str(request.mode or "PLAN"),
            )
        finally:
            with self._state_lock:
                if self._active_cancel is cancel_event:
                    self._active_cancel = None
                self._active_request_id = ""
            try:
                self._request_lock.release()
            except RuntimeError:
                pass

    # ------------------------------------------------------------ result fill
    def _fill_and_finish(
        self,
        goal_handle: Any,
        payload: PlanResultModel | ExtractionResultModel,
        *,
        request: Any,
        request_id: str,
        accepted_wall: float,
        effective_timeout: float,
        mode: str,
        canceled: bool = False,
    ) -> Any:
        result = self._PlanTask.Result()
        result.mode = str(mode)
        result.request_id = str(request_id)
        result.trace_id = str(payload.trace_id)
        if isinstance(payload, ExtractionResultModel):
            success = (
                payload.status == "EXTRACTED"
                or (payload.status == "INFEASIBLE" and not payload.error_code)
            ) and payload.error_code not in _OPERATIONAL_CODES
            if canceled or payload.error_code == "CANCELLED":
                success = False
            result.success = bool(success)
            result.outcome = (
                "CANCELLED" if payload.error_code == "CANCELLED" else str(payload.status)
            )
            result.result_json = payload.canonical_json()
            result.plan_json = ""
            result.queries_json = _json_dumps(list(payload.perception_queries))
            result.clarification_json = _json_dumps(
                {
                    "ambiguities": [a.model_dump(mode="json") for a in payload.ambiguities],
                    "question": next((a.question for a in payload.ambiguities if a.question), ""),
                }
            )
            result.validation_report_json = _json_dumps(
                payload.validation_report.model_dump(mode="json")
            )
            result.error_code = str(payload.error_code)
            result.error_message = str(payload.error_message)
            result.repair_count = int(payload.generation.repair_count)
            result.model_id = self._model_id(
                payload.model_identity.name, payload.model_identity.digest
            )
            result.timing_json = self._timing_json(
                payload,
                accepted_wall=accepted_wall,
                effective_timeout=effective_timeout,
            )
        else:
            success = (
                payload.status != PlanStatus.PLANNING_FAILED
                and not payload.error_code
                and payload.error_code not in _OPERATIONAL_CODES
            )
            if canceled or payload.error_code == "CANCELLED":
                success = False
            result.success = bool(success)
            result.outcome = (
                "CANCELLED" if payload.error_code == "CANCELLED" else payload.status.value
            )
            result.result_json = payload.canonical_json()
            result.plan_json = (
                _plan_public_json(payload) if payload.status == PlanStatus.PLAN and success else ""
            )
            result.queries_json = _json_dumps(list(payload.perception_queries))
            clarification_question = ""
            for ambiguity in payload.ambiguities:
                if ambiguity.question:
                    clarification_question = ambiguity.question
                    break
            result.clarification_json = _json_dumps(
                {
                    "ambiguities": [
                        ambiguity.model_dump(mode="json") for ambiguity in payload.ambiguities
                    ],
                    "question": clarification_question,
                }
            )
            result.validation_report_json = _json_dumps(
                payload.validation_report.model_dump(mode="json")
            )
            result.error_code = str(payload.error_code)
            result.error_message = str(payload.error_message)
            result.repair_count = int(payload.generation.repair_count)
            result.model_id = self._model_id(
                payload.model_identity.name, payload.model_identity.digest
            )
            result.timing_json = self._timing_json(
                payload,
                accepted_wall=accepted_wall,
                effective_timeout=effective_timeout,
            )
        if canceled or result.error_code == "CANCELLED":
            self._publish_feedback(
                goal_handle,
                phase="CANCELLED",
                progress=1.0,
                instruction=str(request.instruction),
                allow_clarification=bool(request.allow_clarification_request),
                request_id=request_id,
                status="CANCELLED",
            )
            self._finish_goal(goal_handle, "CANCELED")
        elif result.success:
            self._publish_feedback(
                goal_handle,
                phase="COMPLETED",
                progress=1.0,
                instruction=str(request.instruction),
                allow_clarification=bool(request.allow_clarification_request),
                request_id=request_id,
                status="COMPLETED",
            )
            self._finish_goal(goal_handle, "SUCCESS")
        else:
            self._publish_feedback(
                goal_handle,
                phase="FAILED",
                progress=1.0,
                instruction=str(request.instruction),
                allow_clarification=bool(request.allow_clarification_request),
                request_id=request_id,
                status="FAILED",
            )
            self._finish_goal(goal_handle, "ABORT")
        return result

    @staticmethod
    def _model_id(name: str, digest: str) -> str:
        return f"{name}@{digest}" if digest else str(name)

    def _timing_json(
        self,
        payload: PlanResultModel | ExtractionResultModel,
        *,
        accepted_wall: float,
        effective_timeout: float,
    ) -> str:
        generation = payload.generation
        return _json_dumps(
            {
                "node_wall_s": round(time.monotonic() - accepted_wall, 6),
                "end_to_end_s": round(float(generation.end_to_end_latency_s), 6),
                "generation_latency_s": round(float(generation.generation_latency_s), 6),
                "repair_latency_s": round(float(generation.repair_latency_s), 6),
                "validation_latency_s": round(float(generation.validation_latency_s), 6),
                "model_load_latency_s": round(float(generation.model_load_latency_s), 6),
                "effective_timeout_s": round(float(effective_timeout), 3),
                "model": self.config.llm.model,
                "prompt_version": payload.prompt_version,
            }
        )

    def _busy_result(self, goal_handle: Any, request: Any, accepted_wall: float) -> Any:
        request_id = str(request.request_id or "").strip() or self._next_request_id()
        with self._state_lock:
            active = self._active_request_id
        failure = self.service.failure_result(
            request=PlanningRequest(
                mode=str(request.mode or "PLAN").upper(),
                instruction=str(request.instruction),
                request_id=request_id,
            ),
            error_code="BUSY",
            error_message=(
                f"task planner request {active!r} is already active; concurrent requests "
                "are rejected with BUSY"
            ),
        )
        result = self._PlanTask.Result()
        result.success = False
        result.mode = str(request.mode or "PLAN").upper()
        result.outcome = "ERROR"
        result.result_json = failure.canonical_json()
        result.plan_json = ""
        result.queries_json = "[]"
        result.clarification_json = "{}"
        result.validation_report_json = _json_dumps(
            failure.validation_report.model_dump(mode="json")
        )
        result.error_code = "BUSY"
        result.error_message = failure.error_message
        result.repair_count = 0
        result.model_id = self._model_id(failure.model_identity.name, failure.model_identity.digest)
        result.timing_json = _json_dumps(
            {
                "node_wall_s": round(time.monotonic() - accepted_wall, 6),
                "model": self.config.llm.model,
            }
        )
        result.trace_id = failure.trace_id
        result.request_id = request_id
        self._publish_feedback(
            goal_handle,
            phase="FAILED",
            progress=1.0,
            instruction=str(request.instruction),
            allow_clarification=bool(request.allow_clarification_request),
            request_id=request_id,
            status="FAILED",
        )
        self._finish_goal(goal_handle, "ABORT")
        return result

    # ------------------------------------------------------------- lifecycle
    def shutdown(self) -> None:
        if self._shutdown_event.is_set():
            return
        self._shutdown_event.set()
        with self._state_lock:
            cancel = self._active_cancel
        if cancel is not None:
            cancel.set()
        try:
            self._action_server.destroy()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.destroy_client(self._get_graph_client)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.destroy_subscription(self._scene_sub)
        except Exception:  # noqa: BLE001
            pass
        self.log.info("task_planner_node shutting down")

    def destroy(self) -> None:
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass


class _CancelledByClient(Exception):
    pass


def main(args: list[str] | None = None) -> None:
    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    stop_event = threading.Event()

    def _request_stop(_signum: Any, _frame: Any) -> None:
        stop_event.set()

    rclpy.init(args=args)
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    node: TaskPlannerNode | None = None
    executor: MultiThreadedExecutor | None = None
    spin_thread: threading.Thread | None = None
    try:
        node = TaskPlannerNode()
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node.node)

        def _spin_executor() -> None:
            try:
                executor.spin()
            except Exception:  # noqa: BLE001
                pass

        spin_thread = threading.Thread(
            target=_spin_executor, name="task_planner_ros_spin", daemon=True
        )
        spin_thread.start()
        while rclpy.ok() and not stop_event.wait(0.1):
            pass
    except KeyboardInterrupt:
        pass
    except PlanningConfigError as exc:
        print(f"task_planner_node configuration error: {exc}")
        raise
    finally:
        try:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except Exception:  # noqa: BLE001
            pass
        if executor is not None:
            try:
                executor.shutdown(timeout_sec=2.0)
            except Exception:  # noqa: BLE001
                pass
        if spin_thread is not None and spin_thread.is_alive():
            try:
                spin_thread.join(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
        if node is not None:
            try:
                node.shutdown()
            finally:
                try:
                    node.destroy()
                except Exception:  # noqa: BLE001
                    pass
        try:
            rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
