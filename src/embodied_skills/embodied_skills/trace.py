"""Structured JSONL skill traces written under the gitignored artifacts tree."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from .configuration import find_project_root


def _json_default(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
    except Exception:  # noqa: BLE001
        pass
    if hasattr(value, "as_dict"):
        return value.as_dict()
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return str(value)


class SkillTraceWriter:
    """Append-only JSONL trace for one skill request."""

    def __init__(
        self,
        config: Any,
        *,
        root_dir: Path | str | None = None,
        trace_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.enabled = bool(config.trace.enabled)
        if root_dir is not None:
            self.root = Path(root_dir)
        else:
            configured = Path(str(config.trace.root_dir))
            if configured.is_absolute():
                self.root = configured
            else:
                try:
                    repo_root = find_project_root()
                except Exception:  # noqa: BLE001
                    repo_root = Path.cwd()
                self.root = repo_root / configured
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        self.trace_id = trace_id or f"skill-{stamp}-{uuid.uuid4().hex[:10]}"
        self.trace_dir = self.root / self.trace_id
        self.trace_path = self.trace_dir / "trace.jsonl"
        self.result_path = self.trace_dir / "result.json"
        self._handle: Any = None
        self._started = False
        self.metadata = dict(metadata or {})
        if self.enabled:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            self._handle = self.trace_path.open("a", encoding="utf-8", buffering=1)
            self._started = True
            self.write(
                {
                    "event": "skill_trace_started",
                    "trace_id": self.trace_id,
                    "metadata": self.metadata,
                    "unix_time": time.time(),
                }
            )

    def write(self, payload: dict[str, Any]) -> None:
        if not self.enabled or self._handle is None:
            return
        record = {
            "schema_version": 1,
            "trace_id": self.trace_id,
            "wall_time_unix": time.time(),
            **payload,
        }
        try:
            self._handle.write(
                json.dumps(record, sort_keys=True, default=_json_default, allow_nan=False) + "\n"
            )
            self._handle.flush()
            os.fsync(self._handle.fileno())
        except Exception:  # noqa: BLE001
            pass

    def stage(self, phase: str, status: str, **detail: Any) -> None:
        self.write({"event": "stage", "phase": phase, "status": status, **detail})

    def write_result(self, result: dict[str, Any]) -> None:
        self.write({"event": "skill_result", "result": result})
        if not self.enabled:
            return
        try:
            temporary = self.result_path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(result, indent=2, sort_keys=True, default=_json_default) + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.result_path)
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        if self._handle is not None:
            try:
                self.write({"event": "skill_trace_finished"})
                self._handle.close()
            except Exception:  # noqa: BLE001
                pass
            self._handle = None

    @property
    def path_string(self) -> str:
        return str(self.trace_path) if self.enabled else ""
