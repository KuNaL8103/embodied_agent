"""Timestamp-aware bounded transform store for the scene ROS node.

Dynamic transforms are matched to the exact observation timestamp within the
configured tolerance (never silently using an arbitrary latest transform).
Static transforms are used only for genuinely static broadcast relationships.
Updates arrive on ROS callbacks concurrently with lookups, so all mutations and
reads are protected by an internal lock.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .geometry import RigidTransform, matrix_to_quaternion_xyzw, quaternion_xyzw_to_matrix


class TfLookupError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class _EdgeRecord:
    parent_frame: str
    child_frame: str
    translation: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]
    stamp_ns: int
    is_static: bool


def _stamp_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class TransformStore:
    def __init__(
        self,
        *,
        root_frame: str = "world",
        max_time_offset_s: float = 0.015,
        dynamic_history_per_frame: int = 2000,
    ) -> None:
        self.root_frame = str(root_frame)
        self.max_time_offset_s = float(max_time_offset_s)
        self._static: dict[str, _EdgeRecord] = {}
        self._dynamic: dict[str, deque[_EdgeRecord]] = {}
        self._max_history = max(1, int(dynamic_history_per_frame))
        self._lock = threading.RLock()
        self._stats = {
            "static_transforms": 0,
            "dynamic_transforms": 0,
            "lookup_failures": 0,
            "lookup_successes": 0,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._stats,
                "static_frame_count": len(self._static),
                "dynamic_frame_count": len(self._dynamic),
            }

    def reset_dynamic(self) -> None:
        with self._lock:
            self._dynamic.clear()

    def add_tf_message(self, message: Any, *, static: bool = False) -> int:
        count = 0
        with self._lock:
            for transform in getattr(message, "transforms", []):
                parent = str(transform.header.frame_id)
                child = str(transform.child_frame_id)
                if not parent or not child:
                    continue
                translation = (
                    float(transform.transform.translation.x),
                    float(transform.transform.translation.y),
                    float(transform.transform.translation.z),
                )
                orientation = (
                    float(transform.transform.rotation.x),
                    float(transform.transform.rotation.y),
                    float(transform.transform.rotation.z),
                    float(transform.transform.rotation.w),
                )
                stamp = _stamp_ns(transform.header.stamp)
                record = _EdgeRecord(
                    parent_frame=parent,
                    child_frame=child,
                    translation=translation,
                    orientation_xyzw=orientation,
                    stamp_ns=stamp,
                    is_static=bool(static),
                )
                if static:
                    self._static[child] = record
                    self._stats["static_transforms"] += 1
                else:
                    history = self._dynamic.setdefault(child, deque(maxlen=self._max_history))
                    if history and stamp < history[-1].stamp_ns:
                        # Out-of-order message: insert sorted (bounded).
                        ordered = list(history)
                        ordered.append(record)
                        ordered.sort(key=lambda item: item.stamp_ns)
                        self._dynamic[child] = deque(
                            ordered[-self._max_history :], maxlen=self._max_history
                        )
                    else:
                        history.append(record)
                    self._stats["dynamic_transforms"] += 1
                count += 1
        return count

    def _lookup_edge(self, child_frame: str, stamp_ns: int) -> _EdgeRecord:
        if child_frame in self._static:
            return self._static[child_frame]
        history = self._dynamic.get(child_frame)
        if not history:
            self._stats["lookup_failures"] += 1
            raise TfLookupError(
                "TF_UNAVAILABLE",
                f"no transform available for child frame {child_frame!r}",
            )
        tolerance_ns = int(round(self.max_time_offset_s * 1_000_000_000))
        # Snapshot the history under the lock so decimation never sees a
        # concurrently mutated deque.
        best = min(list(history), key=lambda record: abs(record.stamp_ns - stamp_ns))
        offset_ns = abs(best.stamp_ns - stamp_ns)
        if offset_ns > tolerance_ns:
            self._stats["lookup_failures"] += 1
            raise TfLookupError(
                "TF_UNAVAILABLE",
                f"nearest transform for {child_frame!r} is offset "
                f"{offset_ns / 1e9:.6f} s from observation timestamp (limit "
                f"{self.max_time_offset_s:.6f} s)",
            )
        return best

    def _parent_of(self, child_frame: str) -> str | None:
        with self._lock:
            if child_frame in self._static:
                return self._static[child_frame].parent_frame
            history = self._dynamic.get(child_frame)
            if history:
                return history[-1].parent_frame
            return None

    def lookup(self, source_frame: str, target_frame: str, stamp_sim_s: float) -> RigidTransform:
        """Return transform mapping points from source_frame to target_frame."""

        with self._lock:
            if target_frame != self.root_frame:
                raise TfLookupError(
                    "TF_UNAVAILABLE",
                    f"transform lookup requires root frame {self.root_frame!r}, "
                    f"got {target_frame!r}",
                )
            stamp_ns = int(round(float(stamp_sim_s) * 1_000_000_000.0))
            if source_frame == self.root_frame:
                return RigidTransform.identity(self.root_frame, self.root_frame)
            chain: list[_EdgeRecord] = []
            current = source_frame
            visited: set[str] = set()
            while current != self.root_frame:
                if current in visited:
                    self._stats["lookup_failures"] += 1
                    raise TfLookupError("TF_UNAVAILABLE", f"cyclic TF chain at frame {current!r}")
                visited.add(current)
                record = self._lookup_edge(current, stamp_ns)
                chain.append(record)
                current = record.parent_frame
                if len(chain) > 64:
                    self._stats["lookup_failures"] += 1
                    raise TfLookupError("TF_UNAVAILABLE", "TF chain depth limit exceeded")
            transform = RigidTransform.identity(self.root_frame, self.root_frame)
            for record in reversed(chain):
                edge = RigidTransform(
                    translation_m=record.translation,
                    rotation=quaternion_xyzw_to_matrix(record.orientation_xyzw),
                    source_frame=record.child_frame,
                    target_frame=record.parent_frame,
                )
                transform = transform.compose(edge)
            self._stats["lookup_successes"] += 1
            return transform

    def latest_transform(self, source_frame: str, target_frame: str) -> RigidTransform:
        """Return the most recent available transform without timestamp filtering."""

        with self._lock:
            if target_frame != self.root_frame:
                raise TfLookupError(
                    "TF_UNAVAILABLE",
                    f"transform lookup requires root frame {self.root_frame!r}, "
                    f"got {target_frame!r}",
                )
            chain: list[_EdgeRecord] = []
            current = source_frame
            visited: set[str] = set()
            while current != self.root_frame:
                if current in visited:
                    raise TfLookupError("TF_UNAVAILABLE", f"cyclic TF chain at frame {current!r}")
                visited.add(current)
                record = self._static.get(current)
                if record is None:
                    history = self._dynamic.get(current)
                    if not history:
                        raise TfLookupError(
                            "TF_UNAVAILABLE",
                            f"no transform available for child frame {current!r}",
                        )
                    record = history[-1]
                chain.append(record)
                current = record.parent_frame
                if len(chain) > 64:
                    raise TfLookupError("TF_UNAVAILABLE", "TF chain depth limit exceeded")
            transform = RigidTransform.identity(self.root_frame, self.root_frame)
            for record in reversed(chain):
                edge = RigidTransform(
                    translation_m=record.translation,
                    rotation=quaternion_xyzw_to_matrix(record.orientation_xyzw),
                    source_frame=record.child_frame,
                    target_frame=record.parent_frame,
                )
                transform = transform.compose(edge)
            return transform

    def lookup_available(self, frame_ids: list[str], stamp_sim_s: float) -> tuple[bool, list[str]]:
        missing: list[str] = []
        for frame in frame_ids:
            try:
                self.lookup(frame, self.root_frame, stamp_sim_s)
            except TfLookupError:
                missing.append(frame)
        return not missing, missing


def transform_motion(first: RigidTransform, second: RigidTransform) -> tuple[float, float]:
    """Return (translation difference, rotation angle) between two world_from_* poses."""

    from .geometry import rotation_angle_between

    translation = float(
        np.linalg.norm(
            np.asarray(first.translation_m, dtype=float)
            - np.asarray(second.translation_m, dtype=float)
        )
    )
    rotation = rotation_angle_between(first.rotation, second.rotation)
    return translation, rotation


def link_poses_dict(
    transforms: dict[str, RigidTransform],
) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
    result = {}
    for frame, transform in transforms.items():
        result[frame] = (
            tuple(float(v) for v in transform.translation_m),  # type: ignore[assignment]
            matrix_to_quaternion_xyzw(transform.rotation),
        )
    return result
