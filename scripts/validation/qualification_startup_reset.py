"""Qualification-only bounded startup operator reset helper.

This helper is only instantiated by the unified qualification wrapper path
(``system_benchmark_runner.py --qualification-mode --allow-startup-operator-reset``)
during startup readiness, before any instruction has been submitted.  It
performs the explicit operator recovery permitted for a verified external
host-scheduling-pause safety latch only after confirming the robot is
stationary, the skill server is idle with an empty/released/lost holding state,
and the executive has no active task.  It never runs during an active
instruction or robot motion and is never used by ordinary benchmark runs.
"""

from __future__ import annotations

import time
import uuid
from typing import Any


class QualificationStartupReset:
    """Explicit operator ``/safety/reset`` call for startup-only recovery."""

    def __init__(self, node: Any) -> None:
        from embodied_interfaces.srv import ResetSafety

        self.node = node
        self._ResetSafety = ResetSafety
        self.client = node.create_client(ResetSafety, "/safety/reset")

    def attempt(
        self,
        client: Any,
        *,
        reason: str,
        timeout_s: float = 12.0,
    ) -> dict[str, Any]:
        started = time.monotonic()
        skill_state = client.get_skill_state()
        stationary = client.robot_stationary()
        exec_idle = client.executive_idle()
        before = client.safety_summary()
        holding = str(skill_state.get("state", "UNKNOWN") or "UNKNOWN").upper()
        safety_latched = bool(
            before.get("estop_engaged")
            or before.get("monitor_estop_engaged")
            or str(before.get("state", "")).upper() in ("ESTOP", "FAULT")
            or str(before.get("monitor_state", "")).upper() in ("ESTOP", "FAULT")
        )
        exec_reason = str(exec_idle.get("reason", "") or "")
        exec_idle_confirmed = bool(
            exec_idle.get("idle")
            and (exec_idle.get("available") or "no behavior-tree snapshot" in exec_reason)
        )
        safe_to_reset = bool(
            safety_latched
            and skill_state.get("available")
            and not skill_state.get("busy")
            and holding in ("EMPTY", "RELEASED", "LOST")
            and stationary.get("stationary")
            and exec_idle_confirmed
        )
        record: dict[str, Any] = {
            "mechanism": "operator_explicit_safety_reset_after_startup_host_pause_latch",
            "request_id": f"startup-reset-{uuid.uuid4().hex[:8]}",
            "reason": str(reason),
            "safe_to_reset": safe_to_reset,
            "safety_latched_before": safety_latched,
            "skill_state_before": skill_state,
            "robot_stationary": stationary,
            "executive_idle": exec_idle,
            "before": before,
            "success": False,
        }
        if not safe_to_reset:
            record["error"] = "startup reset preconditions not satisfied"
            record["after"] = client.safety_summary()
            record["wall_s"] = round(time.monotonic() - started, 4)
            return record
        if not self.client.wait_for_service(timeout_sec=5.0):
            record["error"] = "/safety/reset service unavailable"
            record["after"] = client.safety_summary()
            record["wall_s"] = round(time.monotonic() - started, 4)
            return record
        request = self._ResetSafety.Request()
        request.reason = str(reason)[:240]
        call_started = time.monotonic()
        future = self.client.call_async(request)
        deadline = time.monotonic() + 5.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        service_wall = time.monotonic() - call_started
        if not future.done():
            record["error"] = "/safety/reset service call timed out"
            record["after"] = client.safety_summary()
            record["service_wall_s"] = round(service_wall, 4)
            record["wall_s"] = round(time.monotonic() - started, 4)
            return record
        response = future.result()
        steady_deadline = time.monotonic() + max(1.0, float(timeout_s) - service_wall)
        after: dict[str, Any] = {}
        while time.monotonic() < steady_deadline:
            after = client.safety_summary()
            if (
                after["state"] == "NOMINAL"
                and not after["estop_engaged"]
                and after["monitor_state"] == "NOMINAL"
                and not after["monitor_estop_engaged"]
                and float(after["latest_joint_velocity_max_rad_s"]) <= 0.05
            ):
                break
            time.sleep(0.05)
        after = client.safety_summary()
        success = bool(
            response is not None
            and bool(response.success)
            and after["state"] == "NOMINAL"
            and not after["estop_engaged"]
            and after["monitor_state"] == "NOMINAL"
            and not after["monitor_estop_engaged"]
            and float(after["latest_joint_velocity_max_rad_s"]) <= 0.05
        )
        record.update(
            {
                "success": success,
                "response_success": bool(getattr(response, "success", False)),
                "response_message": str(getattr(response, "message", "") or ""),
                "after": after,
                "service_wall_s": round(service_wall, 4),
                "wall_s": round(time.monotonic() - started, 4),
                "robot_stationary_before_reset": bool(
                    float(before.get("latest_joint_velocity_max_rad_s", 0.0)) <= 0.05
                ),
            }
        )
        return record
