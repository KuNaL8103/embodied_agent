"""Versioned JSONL event tracing and behavior-tree text snapshots."""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TRACE_SCHEMA_VERSION = 1


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        if value != value:
            return "NaN"
        if value in (float("inf"), float("-inf")):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump(mode="json"))
    return value


def _dumps(payload: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        _json_safe(payload),
        sort_keys=True,
        separators=(",", ":") if indent is None else None,
        indent=indent,
        allow_nan=False,
    )


class ExecutiveTraceWriter:
    """Append-only JSONL trace writer plus plan/result/snapshot artifacts."""

    def __init__(
        self,
        *,
        enabled: bool,
        directory: str,
        snapshot_directory: str,
        root_dir: Path,
        trace_id: str,
        task_id: str,
        instruction_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.trace_id = str(trace_id)
        self.task_id = str(task_id)
        self.instruction_id = str(instruction_id)
        self.root_dir = Path(root_dir)
        self._lock = threading.RLock()
        directory_path = Path(directory)
        if not directory_path.is_absolute():
            directory_path = self.root_dir / directory_path
        snapshot_path = Path(snapshot_directory)
        if not snapshot_path.is_absolute():
            snapshot_path = self.root_dir / snapshot_path
        self.trace_dir = directory_path / self.trace_id
        self.snapshot_dir = snapshot_path / self.trace_id
        self.events_path = self.trace_dir / "events.jsonl"
        self._handle = None
        if self.enabled:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            self._handle = self.events_path.open("a", encoding="utf-8", buffering=1)
            self.write_event(
                "trace_started",
                details=dict(metadata or {}),
                stage="VALIDATING_INSTRUCTION",
            )

    @property
    def path_string(self) -> str:
        return str(self.trace_dir) if self.enabled else ""

    def write_event(
        self,
        event_type: str,
        *,
        node_path: str = "",
        bt_status: str = "",
        stage: str = "",
        skill: str = "",
        outcome: str = "",
        scene_version: int | None = None,
        reset_generation: int | None = None,
        recovery_action: str = "",
        retry_count: int | None = None,
        budget: dict[str, Any] | None = None,
        validation_errors: list[Any] | None = None,
        safety: dict[str, Any] | None = None,
        goal_verification: dict[str, Any] | None = None,
        sim_time_s: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        event = {
            "schema_version": TRACE_SCHEMA_VERSION,
            "event_type": str(event_type),
            "wall_time_unix": time.time(),
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "monotonic_s": time.monotonic(),
            "sim_time_s": sim_time_s,
            "task_id": self.task_id,
            "instruction_id": self.instruction_id,
            "trace_id": self.trace_id,
            "node_path": str(node_path),
            "bt_status": str(bt_status),
            "stage": str(stage),
            "skill": str(skill),
            "outcome": str(outcome),
            "scene_version": scene_version,
            "reset_generation": reset_generation,
            "recovery_action": str(recovery_action),
            "retry_count": retry_count,
            "budget": dict(budget or {}),
            "validation_errors": list(validation_errors or []),
            "safety": dict(safety or {}),
            "goal_verification": dict(goal_verification or {}),
            "details": dict(details or {}),
        }
        if self.enabled and self._handle is not None:
            with self._lock:
                try:
                    self._handle.write(_dumps(event) + "\n")
                    self._handle.flush()
                except Exception:  # noqa: BLE001
                    pass
        return event

    def write_json(self, name: str, payload: Any) -> str:
        if not self.enabled:
            return ""
        path = self.trace_dir / str(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(_dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        return str(path)

    def write_snapshot(self, name: str, snapshot_text: str) -> str:
        if not self.enabled:
            return ""
        safe = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in str(name))
        path = self.snapshot_dir / f"{safe}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(snapshot_text), encoding="utf-8")
        return str(path)

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                try:
                    self._handle.flush()
                    self._handle.close()
                except Exception:  # noqa: BLE001
                    pass
                self._handle = None


def load_timeline(trace_dir: Path | str) -> list[dict[str, Any]]:
    """Reconstruct an instruction timeline from persisted JSONL events."""

    path = Path(trace_dir) / "events.jsonl"
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    events.sort(key=lambda item: float(item.get("monotonic_s", 0.0)))
    return events


def summarize_timeline(events: list[dict[str, Any]]) -> dict[str, Any]:
    by_type: dict[str, int] = {}
    for event in events:
        key = str(event.get("event_type", "unknown"))
        by_type[key] = by_type.get(key, 0) + 1
    return {
        "event_count": len(events),
        "event_types": dict(sorted(by_type.items())),
        "first_wall_time_unix": events[0].get("wall_time_unix") if events else None,
        "last_wall_time_unix": events[-1].get("wall_time_unix") if events else None,
    }


__all__ = [
    "ExecutiveTraceWriter",
    "TRACE_SCHEMA_VERSION",
    "load_timeline",
    "summarize_timeline",
]
