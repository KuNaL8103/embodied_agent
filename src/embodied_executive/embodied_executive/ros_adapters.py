"""Thin asynchronous ROS 2 adapters for the behavior-tree executive core."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from embodied_scene.graph import SceneGraphModel

from .adapters import BaseOperation, PlannerCallRequest, SkillCallRequest
from .models import (
    PlanCallOutcome,
    SafetySnapshot,
    SceneCallOutcome,
    SkillCallOutcome,
    SkillStateOutcome,
)


def _loads_dict(raw: Any) -> dict[str, Any]:
    text = str(raw or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def _loads_list(raw: Any) -> list[Any]:
    text = str(raw or "").strip()
    if not text:
        return []
    try:
        value = json.loads(text)
        return value if isinstance(value, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


class RosActionOperation(BaseOperation):
    """Non-blocking ROS action goal driven only through future polling."""

    def __init__(
        self,
        *,
        client: Any,
        goal: Any,
        parser: Callable[[Any, int], Any],
        timeout_s: float,
        action_id: str | None = None,
        feedback_callback: Callable[[Any], None] | None = None,
    ) -> None:
        super().__init__(action_id=action_id or f"action-{uuid.uuid4().hex[:10]}")
        self.client = client
        self.goal = goal
        self.parser = parser
        self._lock = threading.RLock()
        self._feedback_callback = feedback_callback
        self._send_future: Any = None
        self._goal_handle: Any = None
        self._result_future: Any = None
        self._cancel_future: Any = None
        self._cancel_sent = False
        self._goal_rejected = False
        self.set_deadline(timeout_s)

    def _maybe_send(self) -> None:
        with self._lock:
            if self._send_future is not None or self._done:
                return
            if self.cancel_requested:
                self._mark_done(None, cancelled=True)
                return
            if not self.client.server_is_ready():
                return
            try:
                self._send_future = self.client.send_goal_async(
                    self.goal,
                    feedback_callback=self._feedback_callback,
                )
            except Exception as exc:  # noqa: BLE001
                self._mark_done(
                    None,
                    error_code="ACTION_TRANSPORT_ERROR",
                    error_message=f"send_goal_async failed: {type(exc).__name__}: {exc}",
                )
                return
            self._send_future.add_done_callback(self._on_goal_response)

    def _on_goal_response(self, future: Any) -> None:
        try:
            handle = future.result()
        except Exception as exc:  # noqa: BLE001
            self._mark_done(
                None,
                error_code="ACTION_TRANSPORT_ERROR",
                error_message=f"goal response failed: {type(exc).__name__}: {exc}",
            )
            return
        if handle is None or not bool(getattr(handle, "accepted", False)):
            self._goal_rejected = True
            self._mark_done(
                None,
                error_code="GOAL_REJECTED",
                error_message=f"action goal rejected by server ({self.action_id})",
            )
            return
        with self._lock:
            self._goal_handle = handle
            try:
                self._result_future = handle.get_result_async()
                self._result_future.add_done_callback(self._on_result)
            except Exception as exc:  # noqa: BLE001
                self._mark_done(
                    None,
                    error_code="ACTION_TRANSPORT_ERROR",
                    error_message=f"get_result_async failed: {type(exc).__name__}: {exc}",
                )
                return
            should_cancel = self.cancel_requested and not self._cancel_sent
        if should_cancel:
            self._send_cancel()

    def _send_cancel(self) -> None:
        with self._lock:
            if self._cancel_sent or self._goal_handle is None or self._done:
                return
            self._cancel_sent = True
            handle = self._goal_handle
        try:
            cancel_future = handle.cancel_goal_async()
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            self._cancel_future = cancel_future
        cancel_future.add_done_callback(self._on_cancel_response)

    def _on_cancel_response(self, future: Any) -> None:
        try:
            future.result()
        except Exception:  # noqa: BLE001
            return
        with self._cancel_lock:
            if self._cancel_ack_s is None and self._cancel_requested_monotonic is not None:
                self._cancel_ack_s = max(0.0, time.monotonic() - self._cancel_requested_monotonic)

    def _on_result(self, future: Any) -> None:
        try:
            wrapped = future.result()
        except Exception as exc:  # noqa: BLE001
            self._mark_done(
                None,
                error_code="ACTION_TRANSPORT_ERROR",
                error_message=f"action result failed: {type(exc).__name__}: {exc}",
            )
            return
        result_msg = getattr(wrapped, "result", wrapped)
        status_code = int(getattr(wrapped, "status", 0) or 0)
        try:
            value = self.parser(result_msg, status_code)
        except Exception as exc:  # noqa: BLE001
            self._mark_done(
                None,
                error_code="RESULT_PARSE_ERROR",
                error_message=f"failed to parse action result: {type(exc).__name__}: {exc}",
            )
            return
        cancelled = self.cancel_requested or status_code == 5
        self._mark_done(value, cancelled=cancelled)

    def poll(self, now: float | None = None) -> bool:
        self._maybe_send()
        return self.done

    def cancel(self, reason: str = "cancelled") -> None:
        first, _ = self._mark_cancel_requested(reason)
        with self._lock:
            if self._done:
                return
            if self._send_future is None:
                self._mark_done(None, cancelled=True)
                return
            if self._goal_handle is None:
                return
            should_send = not self._cancel_sent
        if first or should_send:
            self._send_cancel()


class RosServiceOperation(BaseOperation):
    """Non-blocking ROS service call with lazy readiness handling."""

    def __init__(
        self,
        *,
        client: Any,
        request: Any,
        parser: Callable[[Any], Any],
        timeout_s: float,
        action_id: str | None = None,
    ) -> None:
        super().__init__(action_id=action_id or f"service-{uuid.uuid4().hex[:10]}")
        self.client = client
        self.request = request
        self.parser = parser
        self._lock = threading.RLock()
        self._future: Any = None
        self.set_deadline(timeout_s)

    def _maybe_call(self) -> None:
        with self._lock:
            if self._future is not None or self._done:
                return
            if self.cancel_requested:
                self._mark_done(None, cancelled=True)
                return
            if not self.client.service_is_ready():
                return
            try:
                self._future = self.client.call_async(self.request)
            except Exception as exc:  # noqa: BLE001
                self._mark_done(
                    None,
                    error_code="SERVICE_TRANSPORT_ERROR",
                    error_message=f"service call_async failed: {type(exc).__name__}: {exc}",
                )
                return
            self._future.add_done_callback(self._on_response)

    def _on_response(self, future: Any) -> None:
        try:
            response = future.result()
        except Exception as exc:  # noqa: BLE001
            self._mark_done(
                None,
                error_code="SERVICE_TRANSPORT_ERROR",
                error_message=f"service call failed: {type(exc).__name__}: {exc}",
            )
            return
        if response is None:
            self._mark_done(
                None,
                error_code="SERVICE_TRANSPORT_ERROR",
                error_message="service returned no response",
            )
            return
        try:
            value = self.parser(response)
        except Exception as exc:  # noqa: BLE001
            self._mark_done(
                None,
                error_code="RESULT_PARSE_ERROR",
                error_message=f"failed to parse service response: {type(exc).__name__}: {exc}",
            )
            return
        self._mark_done(value, cancelled=self.cancel_requested)

    def poll(self, now: float | None = None) -> bool:
        self._maybe_call()
        return self.done

    def cancel(self, reason: str = "cancelled") -> None:
        self._mark_cancel_requested(reason)
        with self._lock:
            if self._future is None and not self._done:
                self._mark_done(None, cancelled=True)


class RosPlannerAdapter:
    def __init__(self, io_node: Any, action_name: str) -> None:
        from rclpy.action import ActionClient

        from embodied_interfaces.action import PlanTask

        self._PlanTask = PlanTask
        self.client = ActionClient(io_node, PlanTask, action_name)

    def start(self, request: PlannerCallRequest, *, timeout_s: float) -> BaseOperation:
        goal = self._PlanTask.Goal()
        goal.mode = request.mode
        goal.instruction = request.instruction
        goal.scene_graph_json = request.scene_graph_json
        goal.previous_plan_json = request.previous_plan_json
        goal.failure_context = request.failure_context
        goal.holding_state_json = request.holding_state_json
        goal.scene_reference = request.scene_reference
        goal.request_id = request.request_id
        goal.expected_scene_version = int(request.expected_scene_version)
        goal.expected_reset_generation = int(request.expected_reset_generation)
        goal.require_reset_generation = bool(request.require_reset_generation)
        goal.allow_clarification_request = bool(request.allow_clarification_request)
        goal.timeout_s = float(request.timeout_s or timeout_s)
        started = time.monotonic()

        def parse(result: Any, _status: int) -> PlanCallOutcome:
            result_payload = _loads_dict(getattr(result, "result_json", ""))
            plan_public = _loads_dict(getattr(result, "plan_json", ""))
            queries = [str(v) for v in _loads_list(getattr(result, "queries_json", ""))]
            clarification = _loads_dict(getattr(result, "clarification_json", ""))
            validation_report = _loads_dict(getattr(result, "validation_report_json", ""))
            timing = _loads_dict(getattr(result, "timing_json", ""))
            generation = result_payload.get("generation")
            llm_called = bool(
                generation.get("llm_called", False) if isinstance(generation, dict) else False
            )
            outcome_text = str(getattr(result, "outcome", "") or "")
            if not outcome_text:
                outcome_text = str(result_payload.get("status", "") or "")
            return PlanCallOutcome(
                success=bool(getattr(result, "success", False)),
                mode=str(getattr(result, "mode", "") or request.mode),
                outcome=outcome_text,
                error_code=str(getattr(result, "error_code", "") or ""),
                error_message=str(getattr(result, "error_message", "") or ""),
                plan_json=str(getattr(result, "plan_json", "") or ""),
                result_json=str(getattr(result, "result_json", "") or ""),
                plan_public=plan_public,
                result_payload=result_payload,
                queries=tuple(queries),
                clarification=clarification,
                validation_report=validation_report,
                repair_count=int(getattr(result, "repair_count", 0) or 0),
                model_id=str(getattr(result, "model_id", "") or ""),
                timing=timing,
                trace_id=str(getattr(result, "trace_id", "") or ""),
                request_id=str(getattr(result, "request_id", "") or request.request_id),
                wall_s=max(0.0, time.monotonic() - started),
                llm_called=llm_called,
            )

        return RosActionOperation(
            client=self.client,
            goal=goal,
            parser=parse,
            timeout_s=timeout_s,
            action_id=f"plan-{request.request_id or uuid.uuid4().hex[:8]}",
        )


class RosSceneAdapter:
    def __init__(
        self,
        io_node: Any,
        *,
        update_action: str,
        graph_topic: str,
        get_graph_service: str,
    ) -> None:
        from rclpy.action import ActionClient
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

        from embodied_interfaces.action import UpdateScene
        from embodied_interfaces.msg import SceneGraph
        from embodied_interfaces.srv import GetSceneGraph

        self._UpdateScene = UpdateScene
        self._GetSceneGraph = GetSceneGraph
        self.update_client = ActionClient(io_node, UpdateScene, update_action)
        self.get_graph_client = io_node.create_client(GetSceneGraph, get_graph_service)
        self._lock = threading.RLock()
        self._latest_graph: SceneGraphModel | None = None
        self._latest_received: float | None = None
        self._latest_meta: dict[str, Any] = {}
        self._pending_fetch = False
        self._background_fetch_in_flight = False
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._subscription = io_node.create_subscription(
            SceneGraph, graph_topic, self._on_graph_message, qos
        )
        self._timer = io_node.create_timer(0.1, self._poll_background_fetch)
        self._io_node = io_node

    def _on_graph_message(self, message: Any) -> None:
        with self._lock:
            self._latest_meta = {
                "scene_id": str(message.scene_id),
                "scene_version": int(message.scene_version),
                "reset_generation": int(message.reset_generation),
                "observation_id": str(message.observation_id),
                "freshness": str(message.scene_freshness),
                "planning_usable": bool(message.planning_usable),
            }
            cached = self._latest_graph
            if (
                cached is None
                or int(message.scene_version) > int(cached.metadata.scene_version)
                or str(message.observation_id) != str(cached.metadata.observation_id)
            ):
                self._pending_fetch = True

    def _poll_background_fetch(self) -> None:
        with self._lock:
            if (
                not self._pending_fetch
                or self._background_fetch_in_flight
                or not self.get_graph_client.service_is_ready()
            ):
                return
            self._background_fetch_in_flight = True
            request = self._GetSceneGraph.Request()
            request.request_id = f"executive-cache-{uuid.uuid4().hex[:8]}"
            request.require_planning_usable = False
        try:
            future = self.get_graph_client.call_async(request)
        except Exception:  # noqa: BLE001
            with self._lock:
                self._background_fetch_in_flight = False
            return

        def on_done(done_future: Any) -> None:
            try:
                response = done_future.result()
                graph = None
                if response is not None and bool(response.available) and str(response.graph_json):
                    graph = SceneGraphModel.from_json(str(response.graph_json))
                with self._lock:
                    self._background_fetch_in_flight = False
                    self._pending_fetch = False
                    if graph is not None:
                        cached = self._latest_graph
                        if cached is None or int(graph.metadata.scene_version) >= int(
                            cached.metadata.scene_version
                        ):
                            self._latest_graph = graph
                            self._latest_received = time.monotonic()
            except Exception:  # noqa: BLE001
                with self._lock:
                    self._background_fetch_in_flight = False
                    self._pending_fetch = False

        future.add_done_callback(on_done)

    def latest_scene(self) -> tuple[Any | None, float | None]:
        with self._lock:
            return self._latest_graph, self._latest_received

    def _store_graph(self, graph: SceneGraphModel | None) -> None:
        if graph is None:
            return
        with self._lock:
            self._latest_graph = graph
            self._latest_received = time.monotonic()
            self._pending_fetch = False

    def start_fetch_graph(self, *, request_id: str = "", timeout_s: float = 5.0) -> BaseOperation:
        request = self._GetSceneGraph.Request()
        request.request_id = str(request_id or f"executive-fetch-{uuid.uuid4().hex[:8]}")
        request.require_planning_usable = False

        def parse(response: Any) -> SceneCallOutcome:
            if not bool(getattr(response, "available", False)):
                return SceneCallOutcome(
                    success=False,
                    failure_code="SCENE_NOT_AVAILABLE",
                    message=str(getattr(response, "message", "") or "no scene graph available"),
                )
            raw = str(getattr(response, "graph_json", "") or "")
            if not raw:
                return SceneCallOutcome(
                    success=False,
                    failure_code="INVALID_SCENE_GRAPH",
                    message="GetSceneGraph service returned empty graph JSON",
                )
            try:
                graph = SceneGraphModel.from_json(raw)
            except Exception as exc:  # noqa: BLE001
                return SceneCallOutcome(
                    success=False,
                    failure_code="INVALID_SCENE_GRAPH",
                    message=f"invalid scene graph JSON: {exc}",
                )
            self._store_graph(graph)
            return SceneCallOutcome(
                success=True,
                graph=graph,
                completion_status="SUCCESS",
                message=str(getattr(response, "message", "") or "scene graph fetched"),
            )

        return RosServiceOperation(
            client=self.get_graph_client,
            request=request,
            parser=parse,
            timeout_s=timeout_s,
            action_id=f"scene-fetch-{request_id or uuid.uuid4().hex[:6]}",
        )

    def start_update(
        self,
        *,
        reason: str,
        mode: str,
        queries: tuple[str, ...] = (),
        manipulation_hint_json: str = "",
        timeout_s: float = 60.0,
        request_id: str = "",
    ) -> BaseOperation:
        goal = self._UpdateScene.Goal()
        goal.reason = str(reason)
        goal.force_refresh = True
        goal.mode = str(mode)
        goal.queries = [str(q) for q in queries]
        goal.manipulation_hint_json = str(manipulation_hint_json or "")
        started = time.monotonic()

        def parse(result: Any, _status: int) -> SceneCallOutcome:
            raw_graph = str(getattr(result, "graph_json", "") or "")
            graph = None
            if raw_graph:
                try:
                    graph = SceneGraphModel.from_json(raw_graph)
                except Exception:  # noqa: BLE001
                    graph = None
            success = bool(getattr(result, "success", False)) and graph is not None
            failure_code = str(getattr(result, "failure_code", "") or "")
            completion = str(getattr(result, "completion_status", "") or "")
            if not success and not failure_code:
                failure_code = completion or "SCENE_UPDATE_FAILED"
            wall_s = max(0.0, time.monotonic() - started)
            if graph is not None:
                self._store_graph(graph)
            return SceneCallOutcome(
                success=success,
                graph=graph,
                failure_code=failure_code,
                completion_status=completion,
                message=str(
                    getattr(result, "error_message", "")
                    or ("scene update succeeded" if success else "scene update failed")
                ),
                metadata=_loads_dict(getattr(result, "metadata_json", "")),
                wall_s=wall_s,
                cancelled=completion.upper() == "CANCELLED",
                timed_out=completion.upper() == "TIMEOUT",
            )

        return RosActionOperation(
            client=self.update_client,
            goal=goal,
            parser=parse,
            timeout_s=timeout_s,
            action_id=f"scene-update-{request_id or uuid.uuid4().hex[:8]}",
        )


class RosSkillAdapter:
    def __init__(
        self,
        io_node: Any,
        *,
        skill_action: str,
        state_service: str,
    ) -> None:
        from rclpy.action import ActionClient

        from embodied_interfaces.action import ExecuteSkill
        from embodied_interfaces.srv import GetSkillState

        self._ExecuteSkill = ExecuteSkill
        self._GetSkillState = GetSkillState
        self.client = ActionClient(io_node, ExecuteSkill, skill_action)
        self.state_client = io_node.create_client(GetSkillState, state_service)

    def start_skill(self, request: SkillCallRequest, *, timeout_s: float) -> BaseOperation:
        goal = self._ExecuteSkill.Goal()
        goal.skill_name = request.skill_name
        goal.target_object_id = request.target_object_id
        goal.reference_object_id = request.reference_object_id
        goal.placement_relation = request.placement_relation
        goal.parameters_json = json.dumps(
            request.parameters, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        goal.expected_scene_version = int(request.expected_scene_version)
        goal.expected_reset_generation = int(request.expected_reset_generation)
        goal.require_reset_generation = bool(request.require_reset_generation)
        goal.timeout_s = float(request.timeout_s or timeout_s)
        goal.grasp_candidate_index = int(request.grasp_candidate_index)
        goal.allow_scene_refresh = bool(request.allow_scene_refresh)
        started = time.monotonic()
        action_id = f"skill-{request.skill_name}-{request.request_id or uuid.uuid4().hex[:8]}"

        def parse(result: Any, _status: int) -> SkillCallOutcome:
            outcome = str(getattr(result, "outcome", "") or "")
            success = bool(getattr(result, "success", False))
            return SkillCallOutcome(
                success=success,
                skill_name=str(getattr(result, "skill_name", "") or request.skill_name),
                outcome=outcome,
                message=str(getattr(result, "message", "") or ""),
                details=_loads_dict(getattr(result, "details_json", "")),
                holding_state=_loads_dict(getattr(result, "holding_state_json", "")),
                scene_version=int(getattr(result, "scene_version", 0) or 0),
                reset_generation=int(getattr(result, "reset_generation", 0) or 0),
                effects=_loads_dict(getattr(result, "effects_json", "")),
                trace_id=str(getattr(result, "trace_id", "") or ""),
                trace_path=str(getattr(result, "trace_path", "") or ""),
                stage_timings=_loads_dict(getattr(result, "stage_timings_json", "")),
                final_observation_id=str(getattr(result, "final_observation_id", "") or ""),
                action_id=action_id,
                wall_s=max(0.0, time.monotonic() - started),
            )

        return RosActionOperation(
            client=self.client,
            goal=goal,
            parser=parse,
            timeout_s=timeout_s,
            action_id=action_id,
        )

    def start_state_query(self, *, request_id: str = "", timeout_s: float = 5.0) -> BaseOperation:
        request = self._GetSkillState.Request()
        request.request_id = str(request_id or f"state-{uuid.uuid4().hex[:8]}")

        def parse(response: Any) -> SkillStateOutcome:
            raw_holding = str(getattr(response, "holding_state_json", "") or "")
            holding = _loads_dict(raw_holding) if raw_holding else {}
            return SkillStateOutcome(
                available=bool(getattr(response, "available", False)),
                holding_state=holding,
                scene_version=int(getattr(response, "scene_version", 0) or 0),
                reset_generation=int(getattr(response, "reset_generation", 0) or 0),
                busy=bool(getattr(response, "busy", False)),
                active_skill=str(getattr(response, "active_skill", "") or ""),
                message=str(getattr(response, "message", "") or ""),
            )

        return RosServiceOperation(
            client=self.state_client,
            request=request,
            parser=parse,
            timeout_s=timeout_s,
            action_id=f"skill-state-{request.request_id}",
        )


class RosSafetyAdapter:
    def __init__(
        self,
        io_node: Any,
        *,
        safety_topic: str,
        monitor_topic: str,
        diagnostics_topic: str,
        max_age_s: float,
    ) -> None:
        from diagnostic_msgs.msg import DiagnosticArray
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

        from embodied_interfaces.msg import SafetyStatus

        self.max_age_s = float(max_age_s)
        self._lock = threading.RLock()
        self._safety: dict[str, Any] | None = None
        self._safety_received: float | None = None
        self._monitor: dict[str, Any] | None = None
        self._monitor_received: float | None = None
        self._diag: dict[str, dict[str, str]] = {}
        self._diag_received: float | None = None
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

        def on_safety(msg: Any) -> None:
            with self._lock:
                self._safety = {
                    "state": str(msg.state),
                    "estop_engaged": bool(msg.estop_engaged),
                    "active_faults": [str(v) for v in msg.active_faults],
                    "message": str(msg.message),
                }
                self._safety_received = time.monotonic()

        def on_monitor(msg: Any) -> None:
            with self._lock:
                self._monitor = {
                    "state": str(msg.state),
                    "estop_engaged": bool(msg.estop_engaged),
                    "active_faults": [str(v) for v in msg.active_faults],
                    "message": str(msg.message),
                }
                self._monitor_received = time.monotonic()

        def on_diag(msg: Any) -> None:
            parsed: dict[str, dict[str, str]] = {}
            for status in msg.status:
                parsed[str(status.name)] = {str(kv.key): str(kv.value) for kv in status.values}
            with self._lock:
                self._diag = parsed
                self._diag_received = time.monotonic()

        self._subs = [
            io_node.create_subscription(SafetyStatus, safety_topic, on_safety, qos_latched),
            io_node.create_subscription(SafetyStatus, monitor_topic, on_monitor, qos_latched),
            io_node.create_subscription(DiagnosticArray, diagnostics_topic, on_diag, qos_reliable),
        ]
        self._io_node = io_node

    def snapshot(self, now: float | None = None) -> SafetySnapshot:
        current = time.monotonic() if now is None else float(now)
        with self._lock:
            safety = dict(self._safety) if self._safety is not None else None
            safety_received = self._safety_received
            monitor = dict(self._monitor) if self._monitor is not None else None
            monitor_received = self._monitor_received
            diag = {k: dict(v) for k, v in self._diag.items()}
        safety_age = None if safety_received is None else max(0.0, current - float(safety_received))
        monitor_age = (
            None if monitor_received is None else max(0.0, current - float(monitor_received))
        )
        sim_values = diag.get("simulation", {})
        reset_generation = None
        sim_time_s = None
        try:
            if "reset_generation" in sim_values:
                reset_generation = int(float(sim_values["reset_generation"]))
        except (TypeError, ValueError):
            reset_generation = None
        try:
            if "sim_time_s" in sim_values:
                sim_time_s = float(sim_values["sim_time_s"])
        except (TypeError, ValueError):
            sim_time_s = None
        safety_state = str(safety.get("state", "UNKNOWN")) if safety else "UNKNOWN"
        safety_estop = bool(safety.get("estop_engaged", False)) if safety else False
        safety_fresh = safety_age is not None and safety_age <= self.max_age_s
        monitor_state = str(monitor.get("state", "UNKNOWN")) if monitor else "UNKNOWN"
        monitor_fresh = monitor_age is not None and monitor_age <= self.max_age_s
        return SafetySnapshot(
            state=safety_state,
            estop_engaged=bool(safety_estop or safety_state == "ESTOP"),
            active_faults=tuple(safety.get("active_faults", [])) if safety else (),
            message=str(safety.get("message", "")) if safety else "no safety status received",
            age_s=safety_age,
            fresh=bool(safety_fresh),
            received_monotonic_s=safety_received,
            source="safety_status_topic",
            monitor_state=monitor_state,
            monitor_fresh=bool(monitor_fresh),
            monitor_active_faults=(tuple(monitor.get("active_faults", [])) if monitor else ()),
            monitor_age_s=monitor_age,
            reset_generation=reset_generation,
            sim_time_s=sim_time_s,
        )

    def sim_time_s(self) -> float | None:
        with self._lock:
            values = dict(self._diag.get("simulation", {}))
        try:
            return float(values["sim_time_s"]) if "sim_time_s" in values else None
        except (TypeError, ValueError):
            return None

    def latest_reset_generation(self) -> int | None:
        with self._lock:
            values = dict(self._diag.get("simulation", {}))
        try:
            return int(float(values["reset_generation"])) if "reset_generation" in values else None
        except (TypeError, ValueError):
            return None


__all__ = [
    "RosActionOperation",
    "RosPlannerAdapter",
    "RosSafetyAdapter",
    "RosSceneAdapter",
    "RosServiceOperation",
    "RosSkillAdapter",
]
