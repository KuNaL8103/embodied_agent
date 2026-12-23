"""Non-blocking operation handles and adapter protocols for the executive core."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from .models import OperationOutcome


class AsyncOperation(Protocol):
    """Non-blocking operation progress interface used by every behavior node."""

    token: str
    action_id: str

    def poll(self, now: float | None = None) -> bool: ...

    def outcome(self) -> OperationOutcome: ...

    def cancel(self, reason: str = "cancelled") -> None: ...

    @property
    def cancel_requested(self) -> bool: ...


class BaseOperation:
    """Thread-safe bookkeeping shared by fake and ROS operation adapters."""

    _counter = 0
    _counter_lock = threading.Lock()

    def __init__(self, *, action_id: str = "", token: str = "") -> None:
        with BaseOperation._counter_lock:
            BaseOperation._counter += 1
            sequence = BaseOperation._counter
        self.token = str(token or f"op-{sequence}")
        self.action_id = str(action_id or self.token)
        self.started_monotonic = time.monotonic()
        self._cancel_lock = threading.RLock()
        self._cancel_requested = False
        self._cancel_reason = ""
        self._cancel_requested_monotonic: float | None = None
        self._cancelled = False
        self._timed_out = False
        self._done = False
        self._value: Any = None
        self._error_code = ""
        self._error_message = ""
        self._cancel_ack_s: float | None = None
        self._cancel_result_s: float | None = None
        self._deadline_monotonic: float | None = None
        self._result_event = threading.Event()

    def set_deadline(self, timeout_s: float | None) -> None:
        if timeout_s is not None and float(timeout_s) > 0.0:
            self._deadline_monotonic = self.started_monotonic + float(timeout_s)

    @property
    def cancel_requested(self) -> bool:
        with self._cancel_lock:
            return bool(self._cancel_requested)

    @property
    def cancel_requested_monotonic(self) -> float | None:
        return self._cancel_requested_monotonic

    @property
    def cancel_reason(self) -> str:
        return self._cancel_reason

    @property
    def result_event(self) -> threading.Event:
        return self._result_event

    def _mark_cancel_requested(self, reason: str) -> tuple[bool, float | None]:
        with self._cancel_lock:
            first = not self._cancel_requested
            if first:
                self._cancel_requested = True
                self._cancel_reason = str(reason or "cancelled")
                self._cancel_requested_monotonic = time.monotonic()
            return first, self._cancel_requested_monotonic

    def _mark_done(
        self,
        value: Any,
        *,
        error_code: str = "",
        error_message: str = "",
        cancelled: bool = False,
        timed_out: bool = False,
    ) -> None:
        with self._cancel_lock:
            if self._done:
                return
            self._value = value
            self._error_code = str(error_code)
            self._error_message = str(error_message)
            self._cancelled = bool(cancelled)
            self._timed_out = bool(timed_out)
            self._done = True
            now = time.monotonic()
            if self._cancel_requested_monotonic is not None and (
                self._cancelled or self._cancel_ack_s is not None or self._timed_out
            ):
                self._cancel_result_s = max(0.0, now - self._cancel_requested_monotonic)
            self._result_event.set()

    def outcome(self) -> OperationOutcome:
        with self._cancel_lock:
            if not self._done:
                return OperationOutcome(
                    done=False, wall_s=time.monotonic() - self.started_monotonic
                )
            now = time.monotonic()
            return OperationOutcome(
                done=True,
                value=self._value,
                cancelled=bool(self._cancelled),
                timed_out=bool(self._timed_out),
                error_code=self._error_code,
                error_message=self._error_message,
                cancel_ack_s=self._cancel_ack_s,
                cancel_result_s=self._cancel_result_s,
                wall_s=max(0.0, now - self.started_monotonic),
            )

    def deadline_exceeded(self, now: float | None = None) -> bool:
        if self._deadline_monotonic is None:
            return False
        current = time.monotonic() if now is None else float(now)
        return current > self._deadline_monotonic

    @property
    def done(self) -> bool:
        with self._cancel_lock:
            return bool(self._done)

    def cancel(self, reason: str = "cancelled") -> None:
        self._mark_cancel_requested(reason)


class CompletedOperation(BaseOperation):
    """Immediate deterministic operation for unit tests and direct fakes."""

    def __init__(
        self,
        value: Any = None,
        *,
        error_code: str = "",
        error_message: str = "",
        action_id: str = "",
        token: str = "",
        wall_s: float = 0.0,
    ) -> None:
        super().__init__(action_id=action_id, token=token)
        self._declared_wall_s = float(wall_s)
        self._mark_done(value, error_code=error_code, error_message=error_message)

    def poll(self, now: float | None = None) -> bool:
        return True

    def outcome(self) -> OperationOutcome:
        base = super().outcome()
        if base.done and self._declared_wall_s:
            return OperationOutcome(
                done=True,
                value=base.value,
                cancelled=base.cancelled,
                timed_out=base.timed_out,
                error_code=base.error_code,
                error_message=base.error_message,
                cancel_ack_s=base.cancel_ack_s,
                cancel_result_s=base.cancel_result_s,
                wall_s=self._declared_wall_s,
            )
        return base


class ManualOperation(BaseOperation):
    """Test-controllable async operation; optionally never acknowledges cancel."""

    def __init__(
        self,
        *,
        action_id: str = "",
        token: str = "",
        cancel_ack_delay_s: float = 0.0,
        respond_to_cancel: bool = True,
    ) -> None:
        super().__init__(action_id=action_id, token=token)
        self.respond_to_cancel = bool(respond_to_cancel)
        self.cancel_ack_delay_s = float(cancel_ack_delay_s)
        self.cancel_called_count = 0
        self._cancel_ack_monotonic: float | None = None
        self._completed_after_cancel = False

    def complete(self, value: Any = None) -> None:
        with self._cancel_lock:
            was_cancelled = bool(self._cancel_requested)
            self._completed_after_cancel = was_cancelled
        self._mark_done(value, cancelled=was_cancelled)

    def fail(self, error_code: str = "", error_message: str = "") -> None:
        with self._cancel_lock:
            was_cancelled = bool(self._cancel_requested)
        self._mark_done(
            None, error_code=error_code, error_message=error_message, cancelled=was_cancelled
        )

    def timeout(self) -> None:
        self._mark_done(None, timed_out=True)

    def cancel(self, reason: str = "cancelled") -> None:
        self.cancel_called_count += 1
        self._mark_cancel_requested(reason)
        if self.respond_to_cancel:
            with self._cancel_lock:
                if self._cancel_ack_monotonic is None:
                    self._cancel_ack_monotonic = time.monotonic()
                    now = self._cancel_ack_monotonic
                    start = self._cancel_requested_monotonic or now
                    delay = max(0.0, self.cancel_ack_delay_s - (now - start))
            if delay > 0.0:
                time.sleep(delay)
            with self._cancel_lock:
                if self._cancel_ack_s is None:
                    self._cancel_ack_s = max(
                        0.0,
                        time.monotonic()
                        - float(self._cancel_requested_monotonic or time.monotonic()),
                    )
                if not self._done:
                    self._mark_done(None, cancelled=True)

    def poll(self, now: float | None = None) -> bool:
        with self._cancel_lock:
            if (
                not self._done
                and self.cancel_requested
                and self._cancel_ack_monotonic is not None
                and not self.respond_to_cancel
            ):
                pass
            return bool(self._done)


class HangingOperation(BaseOperation):
    """Never completes and never acknowledges cancellation (watchdog tests)."""

    def __init__(self, *, action_id: str = "", token: str = "") -> None:
        super().__init__(action_id=action_id, token=token)
        self.cancel_called_count = 0

    def poll(self, now: float | None = None) -> bool:
        return False

    def cancel(self, reason: str = "cancelled") -> None:
        self.cancel_called_count += 1
        self._mark_cancel_requested(reason)


class SlowOperation(BaseOperation):
    """Completes only after a wall-clock delay, without blocking polls."""

    def __init__(self, delay_s: float, value: Any = None, *, action_id: str = "") -> None:
        super().__init__(action_id=action_id)
        self._complete_at = self.started_monotonic + max(0.0, float(delay_s))
        self._value_to_return = value

    def poll(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else float(now)
        if self.done:
            return True
        if current >= self._complete_at:
            self._mark_done(self._value_to_return)
            return True
        return False


@dataclass(frozen=True)
class PlannerCallRequest:
    mode: str
    instruction: str
    scene_graph_json: str
    holding_state_json: str = '{"state":"EMPTY"}'
    previous_plan_json: str = ""
    failure_context: str = ""
    scene_reference: str = ""
    request_id: str = ""
    expected_scene_version: int = 0
    expected_reset_generation: int = 0
    require_reset_generation: bool = False
    allow_clarification_request: bool = True
    timeout_s: float = 0.0


@dataclass(frozen=True)
class SkillCallRequest:
    step_index: int
    skill_name: str
    parameters: dict[str, Any] = field(default_factory=dict)
    target_object_id: str = ""
    reference_object_id: str = ""
    placement_relation: str = ""
    expected_scene_version: int = 0
    expected_reset_generation: int = 0
    require_reset_generation: bool = True
    timeout_s: float = 0.0
    grasp_candidate_index: int = -1
    allow_scene_refresh: bool = False
    request_id: str = ""


class PlannerPort(Protocol):
    def start(self, request: PlannerCallRequest, *, timeout_s: float) -> BaseOperation: ...


class ScenePort(Protocol):
    def latest_scene(self) -> tuple[Any | None, float | None]: ...

    def start_fetch_graph(
        self, *, request_id: str = "", timeout_s: float = 5.0
    ) -> BaseOperation: ...

    def start_update(
        self,
        *,
        reason: str,
        mode: str,
        queries: tuple[str, ...] = (),
        manipulation_hint_json: str = "",
        timeout_s: float = 60.0,
        request_id: str = "",
    ) -> BaseOperation: ...


class SkillPort(Protocol):
    def start_skill(self, request: SkillCallRequest, *, timeout_s: float) -> BaseOperation: ...

    def start_state_query(
        self, *, request_id: str = "", timeout_s: float = 5.0
    ) -> BaseOperation: ...


class SafetyPort(Protocol):
    def snapshot(self, now: float | None = None) -> Any: ...

    def sim_time_s(self) -> float | None: ...

    def latest_reset_generation(self) -> int | None: ...


__all__ = [
    "AsyncOperation",
    "BaseOperation",
    "CompletedOperation",
    "HangingOperation",
    "ManualOperation",
    "PlannerCallRequest",
    "PlannerPort",
    "SafetyPort",
    "ScenePort",
    "SkillCallRequest",
    "SkillPort",
    "SlowOperation",
]
