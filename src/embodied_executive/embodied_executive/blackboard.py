"""Strongly isolated namespaced py_trees blackboard context storage."""

from __future__ import annotations

import copy
import threading
from typing import Any

import py_trees
from py_trees import blackboard

ROOT_NAMESPACE = "/executive"


class TaskBlackboard:
    """Per-task namespaced view over the py_trees blackboard.

    All keys live under ``/executive/<task_id>/...`` and are removed when the
    task terminates. Execution logic reads/writes the strongly isolated
    :class:`ExecutionContext` object directly; this class mirrors a bounded
    public snapshot into py_trees blackboard storage for inspection and tests.
    """

    def __init__(self, task_id: str, instruction_id: str) -> None:
        self.task_id = str(task_id)
        self.instruction_id = str(instruction_id)
        self.namespace = f"{ROOT_NAMESPACE}/{self.task_id}"
        self._lock = threading.RLock()
        self._owned_keys: set[str] = set()
        self._cleared = False

    def _key(self, name: str) -> str:
        return f"{self.namespace}/{name}"

    def set(self, name: str, value: Any) -> None:
        key = self._key(name)
        with self._lock:
            if self._cleared:
                raise RuntimeError("task blackboard has been cleared")
            blackboard.Blackboard.set(key, copy.deepcopy(value))
            self._owned_keys.add(key)

    def get(self, name: str, default: Any = None) -> Any:
        key = self._key(name)
        with self._lock:
            if not blackboard.Blackboard.exists(key):
                return default
            return blackboard.Blackboard.get(key)

    def exists(self, name: str) -> bool:
        return bool(blackboard.Blackboard.exists(self._key(name)))

    def keys(self) -> list[str]:
        with self._lock:
            return sorted(self._owned_keys)

    def mirror_context(self, context: Any) -> None:
        """Write a bounded, JSON-friendly public execution snapshot."""

        summary = context.public_context_summary()
        with self._lock:
            if self._cleared:
                return
            self.set("instruction_id", self.instruction_id)
            self.set("task_id", self.task_id)
            self.set("instruction", context.instruction)
            self.set("scene_version", int(context.scene_version))
            self.set("reset_generation", int(context.reset_generation))
            self.set("observation_id", context.observation_id)
            self.set("current_step_index", int(context.current_step_index))
            self.set("current_skill", context.current_skill)
            self.set("holding_state", dict(context.holding_state))
            self.set("recovery_count", len(context.recovery_records))
            self.set("timings_s", dict(context.timings_s))
            self.set("counts", dict(context.counts))
            self.set("failure_code", context.failure_code)
            self.set("cancelled", bool(context.cancelled))
            self.set("context", summary)

    def clear(self) -> None:
        """Remove every key this task wrote so a later task cannot observe it."""

        with self._lock:
            for key in list(self._owned_keys):
                try:
                    if blackboard.Blackboard.exists(key):
                        blackboard.Blackboard.unset(key)
                except Exception:  # noqa: BLE001
                    pass
            self._owned_keys.clear()
            self._cleared = True

    @property
    def cleared(self) -> bool:
        return bool(self._cleared)

    def public_snapshot(self) -> dict[str, Any]:
        with self._lock:
            result: dict[str, Any] = {}
            for key in sorted(self._owned_keys):
                if blackboard.Blackboard.exists(key):
                    result[key[len(self.namespace) + 1 :]] = copy.deepcopy(
                        blackboard.Blackboard.get(key)
                    )
            return result


def clear_namespace_children(task_id: str | None = None) -> None:
    """Test/utility helper removing executive namespace keys for one or all tasks."""

    prefix = f"{ROOT_NAMESPACE}/{task_id}/" if task_id else f"{ROOT_NAMESPACE}/"
    storage = getattr(blackboard.Blackboard, "storage", {})
    for key in list(storage.keys()):
        if str(key).startswith(prefix):
            try:
                blackboard.Blackboard.unset(key)
            except Exception:  # noqa: BLE001
                pass


def py_trees_status_name(status: Any) -> str:
    return str(getattr(status, "name", status))


__all__ = [
    "ROOT_NAMESPACE",
    "TaskBlackboard",
    "clear_namespace_children",
    "py_trees",
    "py_trees_status_name",
]
