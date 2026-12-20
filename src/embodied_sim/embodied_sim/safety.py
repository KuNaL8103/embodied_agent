"""Thread-safe simulation safety state and latch handling."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

NOMINAL = "NOMINAL"
DEGRADED = "DEGRADED"
ESTOP = "ESTOP"
FAULT = "FAULT"


@dataclass
class SafetyEvent:
    wall_time_s: float
    wall_monotonic_s: float
    sim_time_s: float | None
    kind: str
    detail: str


@dataclass
class SafetySnapshot:
    state: str
    estop_engaged: bool
    active_faults: tuple[str, ...]
    message: str
    events_processed: int = 0


class SafetyManager:
    """Latched emergency stop and deterministic safety-state transitions.

    The latch can only be cleared by an explicit :meth:`reset` call when the
    caller-provided safe condition holds. Contact faults are updated from the
    contact monitor; while latched, faults cannot downgrade the ESTOP state.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._estop_latched = False
        self._faults: dict[str, str] = {}
        self._message = "simulation safety nominal"
        self._events: list[SafetyEvent] = []
        self._last_reset_reason = ""
        self._reset_count = 0

    def _append_event(self, kind: str, detail: str, sim_time_s: float | None) -> None:
        self._events.append(
            SafetyEvent(
                wall_time_s=time.time(),
                wall_monotonic_s=time.monotonic(),
                sim_time_s=sim_time_s,
                kind=kind,
                detail=detail,
            )
        )

    @property
    def state(self) -> str:
        with self._lock:
            if self._estop_latched:
                return ESTOP
            if self._faults:
                return DEGRADED
            return NOMINAL

    @property
    def estop_latched(self) -> bool:
        with self._lock:
            return self._estop_latched

    @property
    def reset_count(self) -> int:
        """Number of successful explicit safety reset requests (including no-ops)."""
        with self._lock:
            return self._reset_count

    def motion_allowed(self) -> bool:
        with self._lock:
            return not self._estop_latched and not self._faults

    def trigger_estop(self, reason: str, sim_time_s: float | None = None) -> SafetySnapshot:
        with self._lock:
            if not self._estop_latched:
                self._estop_latched = True
                self._message = f"emergency stop latched: {reason or 'unspecified'}"
                self._append_event("estop_triggered", reason, sim_time_s)
            return self.snapshot()

    def update_faults(
        self,
        contact_faults: dict[str, str],
        sim_time_s: float | None = None,
    ) -> bool:
        """Replace the dynamic contact-fault set; return True if the state changed."""
        with self._lock:
            previous_state = self.state
            previous_faults = dict(self._faults)
            self._faults = dict(contact_faults)
            changed = previous_faults != self._faults
            new_state = self.state
            if new_state != previous_state:
                self._append_event(
                    "safety_state_changed",
                    f"{previous_state}->{new_state}",
                    sim_time_s,
                )
                if new_state == DEGRADED and previous_state == NOMINAL:
                    self._message = "degraded: " + ", ".join(sorted(self._faults))
                elif new_state == NOMINAL:
                    self._message = "simulation safety nominal"
            return changed or new_state != previous_state

    def on_scenario_reset(self, sim_time_s: float | None = None) -> None:
        """Clear dynamic contact faults on reset while preserving a latched estop."""
        with self._lock:
            self._faults = {}
            if self._estop_latched:
                self._message = "emergency stop latched across scenario reset"
            else:
                self._message = "simulation safety nominal after scenario reset"
            self._append_event("scenario_reset", "contact faults cleared", sim_time_s)

    def reset(
        self, reason: str, safe_condition: bool, sim_time_s: float | None = None
    ) -> tuple[bool, str]:
        with self._lock:
            if not safe_condition:
                return False, "safety reset rejected: robot is not in a safe stopped state"
            if not self._estop_latched and not self._faults:
                self._last_reset_reason = reason
                self._reset_count += 1
                self._append_event("safety_reset_noop", reason, sim_time_s)
                return True, "safety already nominal; reset acknowledged"
            self._estop_latched = False
            self._faults = {}
            self._message = "simulation safety nominal after explicit reset"
            self._last_reset_reason = reason
            self._reset_count += 1
            self._append_event("safety_reset", reason, sim_time_s)
            return True, "safety state reset to NOMINAL"

    def snapshot(self) -> SafetySnapshot:
        with self._lock:
            state = self.state
            if self._estop_latched:
                message = self._message
            elif self._faults:
                message = "degraded contacts: " + ", ".join(sorted(self._faults))
            else:
                message = "simulation safety nominal"
            return SafetySnapshot(
                state=state,
                estop_engaged=self._estop_latched,
                active_faults=tuple(sorted(self._faults)),
                message=message,
                events_processed=len(self._events),
            )

    def events(self, since_index: int = 0) -> list[SafetyEvent]:
        with self._lock:
            return list(self._events[since_index:])


@dataclass
class SafetyStats:
    estop_request_count: int = 0
    reset_request_count: int = 0
    last_estop_reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
