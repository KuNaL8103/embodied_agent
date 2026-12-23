"""Evaluation-only fault injection for executive qualification.

This module is exclusively for explicit evaluation configurations. Autonomous
packages must never import it or consume injected-fault metadata. Faults are
injected either at documented ROS transport boundaries (temporary perception
failure, invalid planner plan, stale scene service response) or through the
eval_mode-gated simulator fault service (physical object displacement,
velocity disturbance, controlled gripper release). The executive infers all
failures from ordinary outcomes and observations.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FAULT_TYPES: tuple[str, ...] = (
    "grasp_failure",
    "grasp_slip",
    "object_displacement",
    "temporary_perception_failure",
    "occlusion",
    "unreachable_grasp",
    "obstructed_motion",
    "unexpected_collision",
    "stale_scene",
    "invalid_llm_plan",
    "user_cancellation",
)

EXPECTED_RECOVERY_PATHS: dict[str, str] = {
    "grasp_failure": "GRASP_NO_CONTACT/GRASP_UNCERTAIN -> targeted refresh/alternative grasp",
    "grasp_slip": "GRASP_SLIP/LIFT_INSUFFICIENT -> refresh/reconcile/symbolic replan",
    "object_displacement": "OBJECT_MOVED/REVALIDATION_FAILED -> refresh and bounded replan",
    "temporary_perception_failure": "perception failure -> bounded scene refresh retry",
    "occlusion": "OBJECT_NOT_FOUND/INSUFFICIENT_GEOMETRY -> targeted re-perception",
    "unreachable_grasp": "UNREACHABLE/NO_GRASP_FEASIBLE -> alternative grasp/replan/failure",
    "obstructed_motion": "MOTION_PLAN_FAILED/UNREACHABLE -> motion replan/symbolic replan",
    "unexpected_collision": "COLLISION_EVENT/SAFETY_NOT_NOMINAL -> immediate stop, explicit reset",
    "stale_scene": "STALE_SCENE -> targeted/inventory refresh then retry",
    "invalid_llm_plan": "INVALID_PLAN -> deterministic rejection, bounded re-planning",
    "user_cancellation": "CANCELLED -> cancel active action, terminate task",
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class FaultInjectionSpec:
    injection_type: str
    trigger: str
    episode_id: str
    expected_recovery: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    enabled: bool = False
    evaluation_only: bool = True

    def __post_init__(self) -> None:
        if self.injection_type not in FAULT_TYPES:
            raise ValueError(
                f"unknown fault injection type {self.injection_type!r}; "
                f"supported: {', '.join(FAULT_TYPES)}"
            )
        if not self.episode_id.strip():
            raise ValueError("episode_id is required for fault injection metadata")
        if not self.expected_recovery:
            self.expected_recovery = EXPECTED_RECOVERY_PATHS[self.injection_type]

    def to_dict(self) -> dict[str, Any]:
        return {
            "injection_type": self.injection_type,
            "trigger": self.trigger,
            "episode_id": self.episode_id,
            "expected_recovery": self.expected_recovery,
            "parameters": dict(self.parameters),
            "enabled": bool(self.enabled),
            "evaluation_only": True,
        }


@dataclass
class FaultInjectionRecord:
    injection_type: str
    trigger_condition: str
    episode_id: str
    expected_recovery: str
    actual_outcome: str = ""
    timestamp_utc: str = field(default_factory=_utc_now)
    timestamp_unix: float = field(default_factory=time.time)
    injected: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "evaluation_only": True,
            "injection_type": self.injection_type,
            "trigger_condition": self.trigger_condition,
            "episode_id": self.episode_id,
            "expected_recovery": self.expected_recovery,
            "actual_outcome": self.actual_outcome,
            "timestamp_utc": self.timestamp_utc,
            "timestamp_unix": float(self.timestamp_unix),
            "injected": bool(self.injected),
            "details": dict(self.details),
        }


class FaultInjectionRecorder:
    """Append-only evaluator-side JSONL injection metadata recorder."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if not self.path.exists():
            self.path.write_text("", encoding="utf-8")

    def append(self, record: FaultInjectionRecord) -> dict[str, Any]:
        payload = record.to_dict()
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str) + "\n"
                )
                handle.flush()
        return payload

    def record_trigger(
        self,
        spec: FaultInjectionSpec,
        *,
        details: dict[str, Any] | None = None,
        trigger_condition: str | None = None,
    ) -> dict[str, Any]:
        return self.append(
            FaultInjectionRecord(
                injection_type=spec.injection_type,
                trigger_condition=trigger_condition or spec.trigger,
                episode_id=spec.episode_id,
                expected_recovery=spec.expected_recovery,
                actual_outcome="",
                injected=True,
                details=dict(details or {}),
            )
        )

    def record_outcome(
        self, record: dict[str, Any], outcome: str, details: dict[str, Any] | None = None
    ) -> None:
        updated = dict(record)
        updated["actual_outcome"] = str(outcome)
        updated["details"] = {**dict(record.get("details", {})), **dict(details or {})}
        # Append an outcome marker line; the trigger record is preserved.
        marker = {
            **updated,
            "event": "outcome",
        }
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(marker, sort_keys=True, separators=(",", ":"), default=str) + "\n"
                )
                handle.flush()

    @staticmethod
    def load(path: Path | str) -> list[dict[str, Any]]:
        file_path = Path(path)
        if not file_path.is_file():
            return []
        records: list[dict[str, Any]] = []
        for line in file_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return records


class RequestTrigger:
    """Deterministic request-count or trigger predicate for transport boundaries."""

    def __init__(
        self, *, trigger_at: int = 1, trigger_count: int = 1, mode_filter: str = ""
    ) -> None:
        self.trigger_at = max(1, int(trigger_at))
        self.trigger_count = max(1, int(trigger_count))
        self.mode_filter = str(mode_filter or "").upper()
        self._lock = threading.Lock()
        self.matched_requests = 0
        self.injections = 0

    def check(self, mode: str = "") -> tuple[bool, int]:
        with self._lock:
            if self.mode_filter and str(mode or "").upper() != self.mode_filter:
                return False, 0
            self.matched_requests += 1
            count = self.matched_requests
            if self.trigger_at <= count < self.trigger_at + self.trigger_count:
                self.injections += 1
                return True, count
            return False, count


def corrupt_plan_result_fields(
    *,
    corruption_kind: str,
    plan_public: dict[str, Any],
    result_payload: dict[str, Any],
) -> tuple[str, str]:
    """Return corrupted (plan_json, result_json) while preserving success claims."""

    plan = (
        json.loads(json.dumps(plan_public))
        if plan_public
        else {
            "status": "PLAN",
            "objective": "corrupted evaluation plan",
            "ambiguities": [],
            "steps": [],
            "goal_predicates": [],
            "constraints": [],
            "reasons": [],
            "perception_queries": [],
            "scene_version": 0,
            "reset_generation": 0,
        }
    )
    result_payload = json.loads(json.dumps(result_payload or plan))
    kind = str(corruption_kind or "malformed_json").lower()
    if kind == "malformed_json":
        return "{not-valid-json", "{not-valid-json"
    if kind == "unsupported_action":
        steps = plan.get("steps") or []
        if steps and isinstance(steps[0], dict):
            steps[0]["skill"] = "fly_to_moon"
        else:
            steps = [{"skill": "fly_to_moon", "parameters": {}}]
        plan["steps"] = steps
        result_steps = result_payload.get("steps") or []
        if result_steps and isinstance(result_steps[0], dict):
            result_steps[0]["skill"] = "fly_to_moon"
        else:
            result_payload["steps"] = [{"skill": "fly_to_moon", "parameters": {}}]
    elif kind == "unknown_object_id":
        steps = plan.get("steps") or []
        if steps and isinstance(steps[0], dict):
            params = steps[0].get("parameters")
            if isinstance(params, dict):
                if "target_object_id" in params:
                    params["target_object_id"] = "ghost_object_999"
                elif "destination" in params and isinstance(params["destination"], dict):
                    for key in (
                        "container_object_id",
                        "region_object_id",
                        "support_object_id",
                        "reference_object_id",
                    ):
                        if key in params["destination"]:
                            params["destination"][key] = "ghost_object_999"
                            break
                elif "support_object_id" in params:
                    params["support_object_id"] = "ghost_object_999"
                else:
                    params["target_object_id"] = "ghost_object_999"
        result_steps = result_payload.get("steps") or []
        if result_steps and isinstance(result_steps[0], dict):
            rparams = result_steps[0].get("parameters")
            if isinstance(rparams, dict):
                rparams["target_object_id"] = "ghost_object_999"
                if isinstance(rparams.get("destination"), dict):
                    for key in (
                        "container_object_id",
                        "region_object_id",
                        "support_object_id",
                        "reference_object_id",
                    ):
                        if key in rparams["destination"]:
                            rparams["destination"][key] = "ghost_object_999"
                            break
                if "support_object_id" in rparams:
                    rparams["support_object_id"] = "ghost_object_999"
    else:
        raise ValueError(f"unsupported plan corruption kind {corruption_kind!r}")
    plan["status"] = "PLAN"
    result_payload["status"] = "PLAN"
    return (
        json.dumps(plan, sort_keys=True, separators=(",", ":")),
        json.dumps(result_payload, sort_keys=True, separators=(",", ":")),
    )


def corrupt_stale_scene_graph_json(graph_json: str) -> str:
    """Mark a scene graph observation explicitly stale/not planning usable."""

    payload = json.loads(graph_json)
    metadata = payload.setdefault("metadata", {})
    metadata["scene_freshness"] = "STALE"
    metadata["planning_usable"] = False
    metadata["scene_quality"] = "INVALID"
    warnings = list(metadata.get("warnings") or [])
    warnings.append("evaluation-injected stale scene observation")
    metadata["warnings"] = warnings
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def inject_obstacle_into_scene_graph_json(
    graph_json: str,
    *,
    position_m: list[float],
    size_m: list[float],
    object_id: str = "eval_obstacle_0",
    label: str = "unknown_obstacle",
) -> str:
    """Add a synthetic evaluation obstacle node to a scene graph transport response."""

    payload = json.loads(graph_json)
    objects = list(payload.get("objects") or [])
    if any(str(item.get("object_id")) == str(object_id) for item in objects):
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))
    base = json.loads(json.dumps(objects[0])) if objects else {}
    pos = [float(v) for v in position_m]
    size = [float(v) for v in size_m]
    if len(pos) != 3 or len(size) != 3 or any(v <= 0.0 for v in size):
        raise ValueError("obstacle position_m/size_m must be 3 finite positive dimensions")
    metadata = payload.setdefault("metadata", {})
    stamp = float(metadata.get("observation_timestamp_s", 0.0) or 0.0)
    observation_id = str(metadata.get("observation_id", "") or "")
    node = dict(base)
    node.update(
        {
            "object_id": str(object_id),
            "persistent_id": str(object_id),
            "frame_local_detection_ids": [],
            "label": str(label),
            "aliases": ["unknown obstacle", "obstacle"],
            "color": "unknown",
            "color_confidence": 0.0,
            "color_unknown": True,
            "color_ambiguous": False,
            "node_kind": "unknown_obstacle",
            "is_unknown_obstacle": True,
            "position_m": pos,
            "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            "frame_id": str(base.get("frame_id", "world")),
            "yaw_rad": 0.0,
            "yaw_observable": False,
            "yaw_period_rad": 0.0,
            "size_m": size,
            "shape": "box",
            "footprint_center_xy": [pos[0], pos[1]],
            "footprint_yaw_rad": 0.0,
            "footprint_length_m": size[0],
            "footprint_width_m": size[1],
            "footprint_area_m2": size[0] * size[1],
            "volume_m3": size[0] * size[1] * size[2],
            "geometry_valid": True,
            "geometry_quality": 0.95,
            "geometry_rejection_reasons": [],
            "flags": ["evaluation_injected_obstacle"],
            "semantic_confidence": 0.0,
            "identity_confidence": 0.95,
            "position_uncertainty_m": [0.005, 0.005, 0.005],
            "dimension_uncertainty_m": [0.005, 0.005, 0.005],
            "partial_observation": False,
            "occlusion_boundary_fraction": 0.0,
            "visibility_state": "VISIBLE",
            "tracking_state": "CONFIRMED",
            "source_observation_id": observation_id,
            "timestamp_s": stamp,
            "last_seen_timestamp_s": stamp,
            "highest_measurement_timestamp_s": stamp,
            "support_surface": "table",
            "support_height_m": size[2],
            "candidate_graspable_width_m": 0.0,
            "manipulation_eligible": False,
            "manipulation_ineligibility_reasons": ["UNKNOWN_OBSTACLE"],
            "collision_relevant": True,
            "interior": None,
            "measured_quantities": {
                "top_height_above_support_m": size[2],
                "bottom_height_above_support_m": 0.0,
            },
            "inferred_quantities": {"support_surface": "table", "evaluation_injected": True},
            "point_cloud_sample_m": [],
            "point_count": 0,
            "point_cloud_summary": {},
            "metadata": {"evaluation_injected_obstacle": True},
        }
    )
    objects.append(node)
    payload["objects"] = objects
    warnings = list(metadata.get("warnings") or [])
    injected_warning = f"evaluation-injected obstacle {object_id}"
    if injected_warning not in warnings:
        warnings.append(injected_warning)
    metadata["warnings"] = warnings[-64:]
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


# ------------------------------------------------------------------ ROS tools
class SimFaultInjectionClient:
    """Evaluation-only client for the eval_mode-gated simulator fault service."""

    def __init__(self, node: Any, service_name: str = "/sim_eval/inject_fault") -> None:
        from embodied_interfaces.srv import InjectSimFault

        self._node = node
        self._InjectSimFault = InjectSimFault
        self.client = node.create_client(InjectSimFault, service_name)
        self.service_name = service_name

    def call(
        self,
        *,
        fault_type: str,
        object_id: str = "",
        position_m: list[float] | None = None,
        orientation_xyzw: list[float] | None = None,
        linear_velocity_m_s: list[float] | None = None,
        angular_velocity_rad_s: list[float] | None = None,
        duration_s: float = 0.0,
        reason: str = "",
        timeout_s: float = 5.0,
        spin: bool = True,
    ) -> dict[str, Any]:
        if not self.client.wait_for_service(timeout_sec=float(timeout_s)):
            return {
                "success": False,
                "message": f"evaluation fault service {self.service_name} unavailable",
            }
        request = self._InjectSimFault.Request()
        request.fault_type = str(fault_type)
        request.object_id = str(object_id)
        request.position_m = [float(v) for v in (position_m or [])]
        request.orientation_xyzw = [float(v) for v in (orientation_xyzw or [])]
        request.linear_velocity_m_s = [float(v) for v in (linear_velocity_m_s or [])]
        request.angular_velocity_rad_s = [float(v) for v in (angular_velocity_rad_s or [])]
        request.duration_s = float(duration_s)
        request.reason = str(reason)
        future = self.client.call_async(request)
        deadline = time.monotonic() + float(timeout_s)
        while not future.done():
            if time.monotonic() > deadline:
                return {"success": False, "message": "evaluation fault service call timed out"}
            if spin:
                import rclpy

                rclpy.spin_once(self._node, timeout_sec=0.02)
            else:
                time.sleep(0.005)
        try:
            response = future.result()
        except Exception as exc:  # noqa: BLE001
            return {"success": False, "message": f"fault service call failed: {exc}"}
        if response is None:
            return {"success": False, "message": "fault service returned no response"}
        details: dict[str, Any] = {}
        raw = str(getattr(response, "details_json", "") or "")
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    details = parsed
            except json.JSONDecodeError:
                details = {}
        return {
            "success": bool(response.success),
            "message": str(response.message),
            "reset_generation": int(response.reset_generation),
            "sim_time_s": float(response.sim_time_s),
            "details": details,
        }


def _safe_json_dict(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(str(raw or "{}"))
        return value if isinstance(value, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


class _ActionProxyBase:
    """Shared ROS action forwarding helper for evaluation-only proxy servers."""

    def __init__(self) -> None:
        self.node: Any = None
        self.group: Any = None
        self._lock = threading.RLock()
        self.triggered_records: list[dict[str, Any]] = []

    def _wait_future(self, future: Any, goal_handle: Any, deadline: float) -> bool:
        while not future.done():
            if time.monotonic() > deadline:
                return False
            if goal_handle is not None and goal_handle.is_cancel_requested:
                return False
            time.sleep(0.005)
        return True

    def _forward_goal(
        self,
        client: Any,
        goal: Any,
        goal_handle: Any,
        *,
        timeout_s: float = 30.0,
    ) -> tuple[Any | None, int, bool]:
        """Forward one ROS action goal synchronously; returns (result, status, canceled)."""

        if not client.wait_for_server(timeout_sec=min(2.0, timeout_s)):
            return None, 0, False
        send_future = client.send_goal_async(goal)
        deadline = time.monotonic() + max(1.0, float(timeout_s))
        while not send_future.done():
            if time.monotonic() > deadline:
                return None, 0, False
            if goal_handle is not None and goal_handle.is_cancel_requested:
                try:
                    # Goal may still be accepted shortly; wait briefly to cancel.
                    pass
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(0.005)
        try:
            handle = send_future.result()
        except Exception:  # noqa: BLE001
            return None, 0, False
        if handle is None or not bool(getattr(handle, "accepted", False)):
            return None, 0, False
        result_future = handle.get_result_async()
        cancel_sent = False
        while not result_future.done():
            if goal_handle is not None and goal_handle.is_cancel_requested and not cancel_sent:
                cancel_sent = True
                try:
                    handle.cancel_goal_async()
                except Exception:  # noqa: BLE001
                    pass
            if time.monotonic() > deadline:
                if not cancel_sent:
                    try:
                        handle.cancel_goal_async()
                    except Exception:  # noqa: BLE001
                        pass
                return None, 0, True
            time.sleep(0.005)
        try:
            wrapped = result_future.result()
        except Exception:  # noqa: BLE001
            return None, 0, False
        return (
            getattr(wrapped, "result", wrapped),
            int(getattr(wrapped, "status", 0) or 0),
            bool(cancel_sent or goal_handle.is_cancel_requested),
        )


class PerceptionFaultProxy(_ActionProxyBase):
    """Temporary perception failure injected at the DetectObjects action boundary."""

    def __init__(
        self,
        node: Any,
        *,
        proxy_action: str,
        target_action: str,
        trigger: RequestTrigger,
        recorder: FaultInjectionRecorder | None = None,
        spec: FaultInjectionSpec | None = None,
        failure_code: str = "PERCEPTION_UNAVAILABLE",
        completion_status: str = "FAILED",
    ) -> None:
        super().__init__()
        from rclpy.action import ActionClient, ActionServer, CancelResponse
        from rclpy.callback_groups import ReentrantCallbackGroup

        from embodied_interfaces.action import DetectObjects

        self.node = node
        self.group = ReentrantCallbackGroup()
        self._DetectObjects = DetectObjects
        self.trigger = trigger
        self.recorder = recorder
        self.spec = spec
        self.proxy_action = proxy_action
        self.failure_code = failure_code
        self.completion_status = completion_status
        self.target_client = ActionClient(
            node, DetectObjects, target_action, callback_group=self.group
        )
        self.server = ActionServer(
            node,
            DetectObjects,
            proxy_action,
            execute_callback=self._execute,
            cancel_callback=lambda _gh: CancelResponse.ACCEPT,
            callback_group=self.group,
        )

    def _execute(self, goal_handle: Any) -> Any:
        request = goal_handle.request
        inject, request_number = self.trigger.check(str(request.mode))
        if inject:
            result = self._DetectObjects.Result()
            result.success = False
            result.completion_status = self.completion_status
            result.failure_code = self.failure_code
            result.failure_message = (
                "evaluation-injected temporary perception failure "
                f"(matched request {request_number})"
            )
            result.error_message = result.failure_message
            result.errors = [result.failure_message]
            result.requested_queries = [str(q) for q in request.queries]
            if self.recorder is not None and self.spec is not None:
                record = self.recorder.record_trigger(
                    self.spec,
                    trigger_condition=f"perception_request_{request_number}",
                    details={
                        "mode": str(request.mode),
                        "queries": len(list(request.queries)),
                        "proxy_action": self.proxy_action,
                    },
                )
                self.triggered_records.append(record)
            goal_handle.abort()
            return result
        target_goal = self._DetectObjects.Goal()
        for field_name in (
            "mode",
            "queries",
            "instruction",
            "return_debug_image",
            "observation_id",
            "timeout_sec",
            "box_threshold_override",
            "text_threshold_override",
            "resource_profile",
        ):
            setattr(target_goal, field_name, getattr(request, field_name))
        result, status, canceled = self._forward_goal(
            self.target_client,
            target_goal,
            goal_handle,
            timeout_s=max(5.0, float(request.timeout_sec or 60.0) + 5.0),
        )
        if result is None:
            result = self._DetectObjects.Result()
            result.success = False
            result.completion_status = "CANCELLED" if canceled else "FAILED"
            result.failure_code = "CANCELLED" if canceled else "PERCEPTION_PROXY_UNAVAILABLE"
            result.failure_message = "perception proxy forwarding failed"
            result.error_message = result.failure_message
            if canceled:
                goal_handle.canceled()
            else:
                goal_handle.abort()
            return result
        if canceled:
            goal_handle.canceled()
        elif bool(result.success):
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result


class PlannerFaultProxy(_ActionProxyBase):
    """Invalid LLM plan injection at the PlanTask action boundary."""

    def __init__(
        self,
        node: Any,
        *,
        proxy_action: str,
        target_action: str,
        trigger: RequestTrigger,
        corruption_kind: str = "unknown_object_id",
        recorder: FaultInjectionRecorder | None = None,
        spec: FaultInjectionSpec | None = None,
    ) -> None:
        super().__init__()
        from rclpy.action import ActionClient, ActionServer, CancelResponse
        from rclpy.callback_groups import ReentrantCallbackGroup

        from embodied_interfaces.action import PlanTask

        self.node = node
        self.group = ReentrantCallbackGroup()
        self._PlanTask = PlanTask
        self.trigger = trigger
        self.corruption_kind = str(corruption_kind)
        self.recorder = recorder
        self.spec = spec
        self.target_client = ActionClient(node, PlanTask, target_action, callback_group=self.group)
        self.server = ActionServer(
            node,
            PlanTask,
            proxy_action,
            execute_callback=self._execute,
            cancel_callback=lambda _gh: CancelResponse.ACCEPT,
            callback_group=self.group,
        )

    def _execute(self, goal_handle: Any) -> Any:
        request = goal_handle.request
        inject, request_number = self.trigger.check(str(request.mode))
        target_goal = self._PlanTask.Goal()
        for field_name in (
            "mode",
            "instruction",
            "scene_graph_json",
            "previous_plan_json",
            "failure_context",
            "holding_state_json",
            "scene_reference",
            "request_id",
            "expected_scene_version",
            "expected_reset_generation",
            "require_reset_generation",
            "allow_clarification_request",
            "timeout_s",
        ):
            setattr(target_goal, field_name, getattr(request, field_name))
        result, status, canceled = self._forward_goal(
            self.target_client,
            target_goal,
            goal_handle,
            timeout_s=max(5.0, float(request.timeout_s or 60.0) + 5.0),
        )
        if result is None:
            result = self._PlanTask.Result()
            result.success = False
            result.outcome = "ERROR"
            result.error_code = "CANCELLED" if canceled else "PLANNER_PROXY_UNAVAILABLE"
            result.error_message = "planner proxy forwarding failed"
            if canceled:
                goal_handle.canceled()
            else:
                goal_handle.abort()
            return result
        if (
            inject
            and not canceled
            and bool(result.success)
            and str(result.outcome).upper() == "PLAN"
        ):
            plan_public = _safe_json_dict(result.plan_json)
            result_payload = _safe_json_dict(result.result_json)
            plan_json, result_json = corrupt_plan_result_fields(
                corruption_kind=self.corruption_kind,
                plan_public=plan_public,
                result_payload=result_payload,
            )
            result.success = True
            result.outcome = "PLAN"
            result.error_code = ""
            result.error_message = ""
            result.plan_json = plan_json
            result.result_json = result_json
            if self.recorder is not None and self.spec is not None:
                record = self.recorder.record_trigger(
                    self.spec,
                    trigger_condition=f"planner_request_{request_number}_{request.mode}",
                    details={
                        "corruption_kind": self.corruption_kind,
                        "mode": str(request.mode),
                        "outer_success_claimed": True,
                    },
                )
                self.triggered_records.append(record)
        if canceled:
            goal_handle.canceled()
        elif bool(result.success):
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result


class SceneGraphFaultProxy:
    """Stale scene response injected at the GetSceneGraph service boundary."""

    def __init__(
        self,
        node: Any,
        *,
        proxy_service: str,
        target_service: str,
        trigger: RequestTrigger,
        recorder: FaultInjectionRecorder | None = None,
        spec: FaultInjectionSpec | None = None,
        mutation: str = "stale",
        obstacle_position_m: list[float] | None = None,
        obstacle_size_m: list[float] | None = None,
        obstacle_id: str = "eval_obstacle_0",
    ) -> None:
        from rclpy.callback_groups import ReentrantCallbackGroup

        from embodied_interfaces.srv import GetSceneGraph

        self.node = node
        self._GetSceneGraph = GetSceneGraph
        self.group = ReentrantCallbackGroup()
        self.trigger = trigger
        self.recorder = recorder
        self.spec = spec
        self.mutation = str(mutation or "stale")
        self.obstacle_position_m = list(obstacle_position_m or [0.5, 0.0, 0.31])
        self.obstacle_size_m = list(obstacle_size_m or [0.12, 0.12, 0.10])
        self.obstacle_id = str(obstacle_id or "eval_obstacle_0")
        self.client = node.create_client(GetSceneGraph, target_service, callback_group=self.group)
        self.server = node.create_service(
            GetSceneGraph, proxy_service, self._handle, callback_group=self.group
        )
        self.triggered_records: list[dict[str, Any]] = []

    def _handle(self, request: Any, response: Any) -> Any:
        inject, call_number = self.trigger.check("SCENE")
        if not self.client.wait_for_service(timeout_sec=2.0):
            response.available = False
            response.message = "scene graph proxy target service unavailable"
            return response
        target_request = self._GetSceneGraph.Request()
        target_request.request_id = str(request.request_id)
        target_request.require_planning_usable = bool(request.require_planning_usable)
        future = self.client.call_async(target_request)
        deadline = time.monotonic() + 5.0
        while not future.done():
            if time.monotonic() > deadline:
                response.available = False
                response.message = "scene graph proxy call timed out"
                return response
            time.sleep(0.005)
        try:
            source = future.result()
        except Exception as exc:  # noqa: BLE001
            response.available = False
            response.message = f"scene graph proxy call failed: {exc}"
            return response
        if source is None:
            response.available = False
            response.message = "scene graph proxy got no response"
            return response
        if inject and bool(source.available) and str(source.graph_json):
            if self.mutation == "obstacle":
                try:
                    response.graph_json = inject_obstacle_into_scene_graph_json(
                        str(source.graph_json),
                        position_m=self.obstacle_position_m,
                        size_m=self.obstacle_size_m,
                        object_id=self.obstacle_id,
                    )
                except Exception:  # noqa: BLE001
                    response.graph_json = str(source.graph_json)
                response.available = True
                response.planning_usable = bool(source.planning_usable)
                response.freshness_state = str(source.freshness_state)
                response.scene_version = int(source.scene_version)
                response.reset_generation = int(source.reset_generation)
                response.message = (
                    f"evaluation-injected obstacle {self.obstacle_id} for call {call_number}"
                )
                try:
                    from embodied_scene.graph import SceneGraphModel
                    from embodied_scene.ros_conversions import scene_graph_to_ros_message

                    response.graph = scene_graph_to_ros_message(
                        SceneGraphModel.from_json(str(response.graph_json))
                    )
                except Exception:  # noqa: BLE001
                    pass
            else:
                try:
                    response.graph_json = corrupt_stale_scene_graph_json(str(source.graph_json))
                except Exception:  # noqa: BLE001
                    response.graph_json = str(source.graph_json)
                response.available = True
                response.planning_usable = False
                response.freshness_state = "STALE"
                response.scene_version = int(source.scene_version)
                response.reset_generation = int(source.reset_generation)
                response.message = (
                    f"evaluation-injected stale scene response for call {call_number}"
                )
            if self.recorder is not None and self.spec is not None:
                record = self.recorder.record_trigger(
                    self.spec,
                    trigger_condition=f"scene_graph_service_call_{call_number}",
                    details={
                        "mutation": self.mutation,
                        "source_scene_version": int(source.scene_version),
                        "source_reset_generation": int(source.reset_generation),
                    },
                )
                self.triggered_records.append(record)
            return response
        response.available = bool(source.available)
        if bool(source.available) and str(source.graph_json):
            response.graph_json = str(source.graph_json)
            try:
                from embodied_scene.graph import SceneGraphModel
                from embodied_scene.ros_conversions import scene_graph_to_ros_message

                graph = SceneGraphModel.from_json(str(source.graph_json))
                response.graph = scene_graph_to_ros_message(graph)
            except Exception:  # noqa: BLE001
                pass
        response.planning_usable = bool(source.planning_usable)
        response.freshness_state = str(source.freshness_state)
        response.scene_version = int(source.scene_version)
        response.reset_generation = int(source.reset_generation)
        response.message = str(source.message)
        return response


def _proxy_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluation-only ROS fault injection proxy")
    parser.add_argument("--mode", required=True, choices=["perception", "planner", "scene"])
    parser.add_argument("--proxy-name", required=True)
    parser.add_argument("--target-name", required=True)
    parser.add_argument("--trigger-at", type=int, default=1)
    parser.add_argument("--trigger-count", type=int, default=1)
    parser.add_argument("--mode-filter", default="")
    parser.add_argument("--corruption-kind", default="unknown_object_id")
    parser.add_argument("--record-path", default="")
    parser.add_argument("--episode-id", default="eval-episode")
    parser.add_argument("--injection-type", default="")
    parser.add_argument("--expected-recovery", default="")
    parser.add_argument("--scene-mutation", default="stale", choices=["stale", "obstacle"])
    parser.add_argument("--obstacle-position", default="0.5,0.0,0.31")
    parser.add_argument("--obstacle-size", default="0.12,0.12,0.10")
    parser.add_argument("--obstacle-id", default="eval_obstacle_0")
    parser.add_argument("--failure-code", default="PERCEPTION_UNAVAILABLE")
    parser.add_argument("--completion-status", default="FAILED")
    parser.add_argument("--ros-domain-id", type=int, default=None)
    parser.add_argument("--ready-file", default="")
    args = parser.parse_args(argv)
    if args.ros_domain_id is not None:
        os.environ["ROS_DOMAIN_ID"] = str(args.ros_domain_id)
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node

    injection_type = args.injection_type
    if not injection_type:
        injection_type = {
            "perception": "temporary_perception_failure",
            "planner": "invalid_llm_plan",
            "scene": "stale_scene",
        }[args.mode]
    recorder = FaultInjectionRecorder(args.record_path) if args.record_path else None
    spec = FaultInjectionSpec(
        injection_type=injection_type,
        trigger=(
            f"proxy {args.mode} request trigger at={args.trigger_at} "
            f"count={args.trigger_count} mode_filter={args.mode_filter!r}"
        ),
        episode_id=args.episode_id,
        expected_recovery=args.expected_recovery or "",
        parameters={
            "proxy_name": args.proxy_name,
            "target_name": args.target_name,
            "trigger_at": args.trigger_at,
            "trigger_count": args.trigger_count,
            "mode_filter": args.mode_filter,
            "corruption_kind": args.corruption_kind,
            "scene_mutation": args.scene_mutation,
        },
        enabled=True,
    )
    trigger = RequestTrigger(
        trigger_at=args.trigger_at,
        trigger_count=args.trigger_count,
        mode_filter=args.mode_filter,
    )
    if not rclpy.ok():
        rclpy.init()
    node = Node(f"eval_fault_proxy_{args.mode}_{uuid.uuid4().hex[:6]}")
    proxy: Any
    if args.mode == "perception":
        proxy = PerceptionFaultProxy(
            node,
            proxy_action=args.proxy_name,
            target_action=args.target_name,
            trigger=trigger,
            recorder=recorder,
            spec=spec,
            failure_code=args.failure_code,
            completion_status=args.completion_status,
        )
    elif args.mode == "planner":
        proxy = PlannerFaultProxy(
            node,
            proxy_action=args.proxy_name,
            target_action=args.target_name,
            trigger=trigger,
            corruption_kind=args.corruption_kind,
            recorder=recorder,
            spec=spec,
        )
    else:
        proxy = SceneGraphFaultProxy(
            node,
            proxy_service=args.proxy_name,
            target_service=args.target_name,
            trigger=trigger,
            recorder=recorder,
            spec=spec,
            mutation=args.scene_mutation,
            obstacle_position_m=[float(v) for v in args.obstacle_position.split(",")],
            obstacle_size_m=[float(v) for v in args.obstacle_size.split(",")],
            obstacle_id=args.obstacle_id,
        )
    _ = proxy
    node.get_logger().info(
        f"evaluation fault proxy ready: mode={args.mode} proxy={args.proxy_name} "
        f"target={args.target_name} trigger_at={args.trigger_at}"
    )
    if args.ready_file:
        Path(args.ready_file).write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "proxy_name": args.proxy_name,
                    "target_name": args.target_name,
                    "ready": True,
                }
            ),
            encoding="utf-8",
        )
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    stop = threading.Event()
    import signal

    def _stop(_sig: Any, _frame: Any) -> None:
        stop.set()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    try:
        while rclpy.ok() and not stop.is_set():
            executor.spin_once(timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            executor.shutdown(timeout_sec=1.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:  # noqa: BLE001
                pass
    return 0


proxy_main = _proxy_main

__all__ = [
    "EXPECTED_RECOVERY_PATHS",
    "FAULT_TYPES",
    "FaultInjectionRecord",
    "FaultInjectionRecorder",
    "FaultInjectionSpec",
    "PerceptionFaultProxy",
    "PlannerFaultProxy",
    "RequestTrigger",
    "SceneGraphFaultProxy",
    "SimFaultInjectionClient",
    "corrupt_plan_result_fields",
    "corrupt_stale_scene_graph_json",
    "inject_obstacle_into_scene_graph_json",
    "proxy_main",
]

if __name__ == "__main__":
    raise SystemExit(_proxy_main())
