"""Versioned JSONL trace schema and interruption-safe evidence recording."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TRACE_SCHEMA_VERSION = 1
EPISODE_SCHEMA_VERSION = 1


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def new_run_id(prefix: str = "simulation") -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:8]}"


@dataclass
class ControllerEvent:
    goal_id: str
    controller: str
    event: str
    status: str
    sim_time_s: float
    wall_time_s: float
    reset_generation: int
    error_code: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": "controller_event",
            "schema_version": TRACE_SCHEMA_VERSION,
            "goal_id": self.goal_id,
            "controller": self.controller,
            "event": self.event,
            "status": self.status,
            "sim_time_s": float(self.sim_time_s),
            "wall_time_s": float(self.wall_time_s),
            "reset_generation": int(self.reset_generation),
            "error_code": self.error_code,
            "detail": self.detail,
        }


@dataclass
class SafetyEventRecord:
    kind: str
    state: str
    estop_engaged: bool
    detail: str
    sim_time_s: float | None
    wall_time_s: float
    reset_generation: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": "safety_event",
            "schema_version": TRACE_SCHEMA_VERSION,
            "kind": self.kind,
            "state": self.state,
            "estop_engaged": bool(self.estop_engaged),
            "detail": self.detail,
            "sim_time_s": self.sim_time_s,
            "wall_time_s": float(self.wall_time_s),
            "reset_generation": int(self.reset_generation),
        }


@dataclass
class TimingInfo:
    sim_time_start_s: float
    sim_time_end_s: float
    wall_time_start_s: float
    wall_time_end_s: float
    physics_steps: int = 0
    control_steps: int = 0
    camera_frames: int = 0

    @property
    def sim_duration_s(self) -> float:
        return float(self.sim_time_end_s - self.sim_time_start_s)

    @property
    def wall_duration_s(self) -> float:
        return float(self.wall_time_end_s - self.wall_time_start_s)

    @property
    def real_time_factor(self) -> float:
        wall = self.wall_duration_s
        return self.sim_duration_s / wall if wall > 0.0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sim_time_start_s": float(self.sim_time_start_s),
            "sim_time_end_s": float(self.sim_time_end_s),
            "wall_time_start_s": float(self.wall_time_start_s),
            "wall_time_end_s": float(self.wall_time_end_s),
            "sim_duration_s": round(self.sim_duration_s, 6),
            "wall_duration_s": round(self.wall_duration_s, 6),
            "real_time_factor": round(self.real_time_factor, 6),
            "physics_steps": int(self.physics_steps),
            "control_steps": int(self.control_steps),
            "camera_frames": int(self.camera_frames),
        }


@dataclass
class EvaluationOutcome:
    success: bool
    category: str
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)
    disqualifying_collisions: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "category": self.category,
            "reason": self.reason,
            "metrics": self.metrics,
            "disqualifying_collisions": list(self.disqualifying_collisions),
            "detail": self.detail,
        }


@dataclass
class EpisodeRecord:
    episode_id: str
    run_id: str
    scenario_name: str
    seed: int
    scenario_hash: str
    config_hash: str
    reset_generation: int
    episode_index: int
    category: str
    attempt_type: str
    outcome: EvaluationOutcome
    timing: TimingInfo
    controller_events: list[dict[str, Any]] = field(default_factory=list)
    safety_events: list[dict[str, Any]] = field(default_factory=list)
    sim_time_s: float = 0.0
    recorded_at_utc: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": EPISODE_SCHEMA_VERSION,
            "episode_id": self.episode_id,
            "run_id": self.run_id,
            "scenario_name": self.scenario_name,
            "seed": int(self.seed),
            "scenario_hash": self.scenario_hash,
            "config_hash": self.config_hash,
            "reset_generation": int(self.reset_generation),
            "episode_index": int(self.episode_index),
            "category": self.category,
            "attempt_type": self.attempt_type,
            "sim_time_s": float(self.sim_time_s),
            "outcome": self.outcome.to_dict(),
            "timing": self.timing.to_dict(),
            "controller_events": self.controller_events,
            "safety_events": self.safety_events,
            "recorded_at_utc": self.recorded_at_utc,
        }


class TraceRecorder:
    """Append-only JSONL trace writer with per-record flush/fsync."""

    def __init__(
        self,
        root_dir: Path | str,
        *,
        run_id: str | None = None,
        prefix: str = "simulation",
        metadata: dict[str, Any] | None = None,
        resume: bool = False,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.run_id = run_id or new_run_id(prefix)
        self.run_dir = self.root_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        trace_exists = (self.run_dir / "trace.jsonl").exists()
        if trace_exists and not resume:
            raise FileExistsError(
                f"run directory {self.run_dir} already contains a trace; use a unique run_id"
            )
        self.trace_path = self.run_dir / "trace.jsonl"
        self.episodes_dir = self.run_dir / "episodes"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self._handle = self.trace_path.open("a", encoding="utf-8", buffering=1)
        self.metadata = {
            "trace_schema_version": TRACE_SCHEMA_VERSION,
            "run_id": self.run_id,
            "created_at_utc": utc_now_iso(),
            **(metadata or {}),
        }
        metadata_path = self.run_dir / "run_metadata.json"
        if trace_exists and metadata_path.is_file():
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        else:
            self._write_sidecar(metadata_path, self.metadata)
        if not (trace_exists and resume):
            self.record(
                {
                    "event_type": "run_started",
                    "schema_version": TRACE_SCHEMA_VERSION,
                    "run_id": self.run_id,
                    "created_at_utc": self.metadata["created_at_utc"],
                    "metadata": self.metadata,
                }
            )
        else:
            self.record(
                {
                    "event_type": "run_resumed",
                    "schema_version": TRACE_SCHEMA_VERSION,
                    "run_id": self.run_id,
                    "resumed_at_utc": utc_now_iso(),
                }
            )

    @staticmethod
    def _write_sidecar(path: Path, payload: dict[str, Any]) -> None:
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)

    def record(self, record: dict[str, Any]) -> None:
        if "schema_version" not in record:
            record = dict(record)
            record["schema_version"] = TRACE_SCHEMA_VERSION
        if "wall_time_s" not in record and record.get("event_type") not in (
            "run_started",
            "run_finished",
        ):
            record = dict(record)
            record["wall_time_s"] = time.time()
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self._handle.write(line + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def record_episode(self, episode: EpisodeRecord) -> Path:
        payload = episode.to_dict()
        path = self.episodes_dir / f"{episode.episode_id.replace(':', '_')}.json"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing episode evidence: {path}")
        self._write_sidecar(path, payload)
        self.record(
            {
                "event_type": "episode_result",
                "schema_version": TRACE_SCHEMA_VERSION,
                "run_id": self.run_id,
                "episode_id": episode.episode_id,
                "seed": int(episode.seed),
                "category": episode.category,
                "success": bool(episode.outcome.success),
                "reason": episode.outcome.reason,
                "evidence_path": str(path),
                "outcome": episode.outcome.to_dict(),
                "timing": episode.timing.to_dict(),
                "recorded_at_utc": episode.recorded_at_utc,
            }
        )
        return path

    def record_controller_event(self, event: ControllerEvent) -> None:
        self.record(event.to_dict())

    def record_safety_event(self, event: SafetyEventRecord) -> None:
        self.record(event.to_dict())

    def close(self) -> None:
        if not self._handle.closed:
            self.record(
                {
                    "event_type": "run_finished",
                    "schema_version": TRACE_SCHEMA_VERSION,
                    "run_id": self.run_id,
                    "finished_at_utc": utc_now_iso(),
                }
            )
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()

    def __enter__(self) -> TraceRecorder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def load_trace_events(trace_path: Path | str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with Path(trace_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def completed_episode_ids(recorder_root: Path | str, run_id: str) -> set[str]:
    episodes_dir = Path(recorder_root) / run_id / "episodes"
    if not episodes_dir.is_dir():
        return set()
    completed: set[str] = set()
    for path in episodes_dir.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "episode_id" in payload:
            completed.add(str(payload["episode_id"]))
    return completed
