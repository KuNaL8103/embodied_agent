"""Bounded synchronized RGB-D observation buffer with freshness tracking."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

from .configuration import RgbdConfig
from .image_utils import validate_camera_info
from .types import ObservationInfo, PerceptionError


def observation_id_for(stamp_sim_s: float, reset_generation: int) -> str:
    stamp_ns = int(round(float(stamp_sim_s) * 1_000_000_000.0))
    return f"obs-g{int(reset_generation)}-t{stamp_ns}"


@dataclass(frozen=True)
class ObservationBundle:
    info: ObservationInfo
    rgb: np.ndarray
    depth: np.ndarray | None

    @classmethod
    def create(
        cls,
        *,
        rgb: np.ndarray,
        depth: np.ndarray | None,
        stamp_sim_s: float,
        frame_id: str,
        optical_frame_id: str,
        reset_generation: int,
        color_camera_info: dict[str, Any],
        depth_camera_info: dict[str, Any],
        received_wall_s: float | None = None,
    ) -> ObservationBundle:
        rgb_array = np.asarray(rgb)
        if rgb_array.ndim != 3 or rgb_array.shape[2] != 3 or rgb_array.dtype != np.uint8:
            raise PerceptionError(
                "INVALID_IMAGE",
                f"observation RGB must be uint8 HxWx3, got {rgb_array.shape} {rgb_array.dtype}",
                stage="observation_buffer",
            )
        height, width = int(rgb_array.shape[0]), int(rgb_array.shape[1])
        if not np.isfinite(float(stamp_sim_s)):
            raise PerceptionError(
                "INVALID_OBSERVATION",
                "observation timestamp must be finite",
                stage="observation_buffer",
            )
        validate_camera_info(
            color_camera_info,
            width=width,
            height=height,
            frame_id=frame_id,
            context="color_camera_info",
        )
        validate_camera_info(
            depth_camera_info,
            width=width,
            height=height,
            frame_id=frame_id,
            context="depth_camera_info",
        )
        depth_valid = 0
        depth_invalid = 0
        depth_min = 0.0
        depth_max = 0.0
        depth_copy: np.ndarray | None = None
        if depth is not None:
            depth_array = np.asarray(depth)
            if depth_array.shape != (height, width):
                raise PerceptionError(
                    "INVALID_DEPTH",
                    f"depth shape {depth_array.shape} != image {(height, width)}",
                    stage="observation_buffer",
                )
            if depth_array.dtype != np.float32:
                raise PerceptionError(
                    "INVALID_DEPTH",
                    f"depth must be float32, got {depth_array.dtype}",
                    stage="observation_buffer",
                )
            depth_copy = np.ascontiguousarray(depth_array).copy()
            valid = np.isfinite(depth_copy) & (depth_copy > 0.0)
            depth_valid = int(valid.sum())
            depth_invalid = int(depth_copy.size - depth_valid)
            if depth_valid > 0:
                depth_min = float(depth_copy[valid].min())
                depth_max = float(depth_copy[valid].max())
        rgb_copy = np.ascontiguousarray(rgb_array).copy()
        rgb_copy.setflags(write=False)
        if depth_copy is not None:
            depth_copy.setflags(write=False)
        stamp = float(stamp_sim_s)
        info = ObservationInfo(
            observation_id=observation_id_for(stamp, reset_generation),
            stamp_sim_s=stamp,
            frame_id=frame_id,
            optical_frame_id=optical_frame_id,
            width=width,
            height=height,
            reset_generation=int(reset_generation),
            received_wall_s=float(
                received_wall_s if received_wall_s is not None else time.monotonic()
            ),
            color_camera_info=dict(color_camera_info),
            depth_camera_info=dict(depth_camera_info),
            depth_valid_pixels=depth_valid,
            depth_invalid_pixels=depth_invalid,
            depth_min_m=depth_min,
            depth_max_m=depth_max,
        )
        return cls(info=info, rgb=rgb_copy, depth=depth_copy)


@dataclass
class _PendingObservation:
    stamp_sim_s: float
    stamp_ns: int
    frame_id: str
    generation: int
    rgb: np.ndarray | None = None
    depth: np.ndarray | None = None
    color_info: dict[str, Any] | None = None
    depth_info: dict[str, Any] | None = None
    width: int = 0
    height: int = 0
    created_wall_s: float = 0.0


class ObservationBuffer:
    """Thread-safe bounded latest/history synchronized RGB-D observation store."""

    def __init__(self, config: RgbdConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._bundles: OrderedDict[str, ObservationBundle] = OrderedDict()
        self._latest_id: str | None = None
        self._pending: dict[int, _PendingObservation] = {}
        self._reset_generation: int = 0
        self._reset_generation_known = False
        self._generation_changes = 0
        self._sim_time_s: float | None = None
        self._stats = {
            "color_images_received": 0,
            "depth_images_received": 0,
            "color_infos_received": 0,
            "depth_infos_received": 0,
            "bundles_committed": 0,
            "bundles_rejected": 0,
            "bundles_pruned": 0,
            "generation_changes": 0,
        }

    # ------------------------------------------------------------- generation
    @property
    def reset_generation(self) -> int:
        return int(self._reset_generation)

    @property
    def reset_generation_known(self) -> bool:
        return bool(self._reset_generation_known)

    def set_reset_generation(self, generation: int) -> None:
        with self._condition:
            new_generation = int(generation)
            if new_generation < 0:
                return
            previous = self._reset_generation
            changed = self._reset_generation_known and new_generation != previous
            self._reset_generation = new_generation
            self._reset_generation_known = True
            if changed:
                self._generation_changes += 1
                self._stats["generation_changes"] = self._generation_changes
                self._pending.clear()
                self._condition.notify_all()

    def update_sim_time(self, sim_time_s: float) -> None:
        if not np.isfinite(float(sim_time_s)):
            return
        with self._condition:
            self._sim_time_s = float(sim_time_s)

    @property
    def sim_time_s(self) -> float | None:
        with self._lock:
            return self._sim_time_s

    # ---------------------------------------------------------------- ingest
    def ingest_color_image(
        self,
        rgb: np.ndarray,
        *,
        stamp_sim_s: float,
        frame_id: str,
        width: int,
        height: int,
    ) -> ObservationBundle | None:
        with self._condition:
            self._stats["color_images_received"] += 1
            self._validate_image_dimensions(rgb, width, height)
            stamp_ns = _stamp_ns(stamp_sim_s)
            pending = self._pending_for(stamp_ns, stamp_sim_s, frame_id, width=width, height=height)
            pending.rgb = np.ascontiguousarray(rgb).copy()
            pending.width = int(width)
            pending.height = int(height)
            return self._try_commit(stamp_ns, pending)

    def ingest_depth_image(
        self,
        depth: np.ndarray,
        *,
        stamp_sim_s: float,
        frame_id: str,
        width: int,
        height: int,
    ) -> ObservationBundle | None:
        with self._condition:
            self._stats["depth_images_received"] += 1
            if depth.ndim != 2 or depth.shape != (int(height), int(width)):
                raise PerceptionError(
                    "INVALID_DEPTH",
                    f"depth shape {depth.shape} does not match {(int(height), int(width))}",
                    stage="observation_buffer",
                )
            stamp_ns = _stamp_ns(stamp_sim_s)
            pending = self._pending_for(stamp_ns, stamp_sim_s, frame_id, width=width, height=height)
            if pending.rgb is not None and (
                pending.width != int(width) or pending.height != int(height)
            ):
                self._stats["bundles_rejected"] += 1
                raise PerceptionError(
                    "INCOMPATIBLE_DIMENSIONS",
                    "depth dimensions do not match RGB observation",
                    stage="observation_buffer",
                )
            pending.depth = np.ascontiguousarray(depth, dtype=np.float32).copy()
            pending.width = int(width)
            pending.height = int(height)
            return self._try_commit(stamp_ns, pending)

    def ingest_color_camera_info(
        self,
        info: dict[str, Any],
        *,
        stamp_sim_s: float,
        frame_id: str,
    ) -> ObservationBundle | None:
        with self._condition:
            self._stats["color_infos_received"] += 1
            stamp_ns = _stamp_ns(stamp_sim_s)
            pending = self._pending_for(
                stamp_ns,
                stamp_sim_s,
                frame_id,
                width=int(info.get("width", 0)),
                height=int(info.get("height", 0)),
            )
            if pending.width and (
                pending.width != int(info.get("width", -1))
                or pending.height != int(info.get("height", -1))
            ):
                raise PerceptionError(
                    "INCOMPATIBLE_DIMENSIONS",
                    "color camera info dimensions do not match image",
                    stage="observation_buffer",
                )
            pending.color_info = dict(info)
            return self._try_commit(stamp_ns, pending)

    def ingest_depth_camera_info(
        self,
        info: dict[str, Any],
        *,
        stamp_sim_s: float,
        frame_id: str,
    ) -> ObservationBundle | None:
        with self._condition:
            self._stats["depth_infos_received"] += 1
            stamp_ns = _stamp_ns(stamp_sim_s)
            pending = self._pending_for(
                stamp_ns,
                stamp_sim_s,
                frame_id,
                width=int(info.get("width", 0)),
                height=int(info.get("height", 0)),
            )
            pending.depth_info = dict(info)
            return self._try_commit(stamp_ns, pending)

    def _pending_for(
        self,
        stamp_ns: int,
        stamp_sim_s: float,
        frame_id: str,
        *,
        width: int,
        height: int,
    ) -> _PendingObservation:
        pending = self._pending.get(stamp_ns)
        if pending is None:
            pending = _PendingObservation(
                stamp_sim_s=float(stamp_sim_s),
                stamp_ns=int(stamp_ns),
                frame_id=str(frame_id),
                generation=int(self._reset_generation),
                width=int(width),
                height=int(height),
                created_wall_s=time.monotonic(),
            )
            self._pending[stamp_ns] = pending
            self._prune_pending()
        else:
            if pending.frame_id != str(frame_id):
                self._stats["bundles_rejected"] += 1
                raise PerceptionError(
                    "INCOMPATIBLE_FRAME",
                    f"frame_id {frame_id!r} differs from pending {pending.frame_id!r}",
                    stage="observation_buffer",
                )
            if (width and pending.width and width != pending.width) or (
                height and pending.height and height != pending.height
            ):
                self._stats["bundles_rejected"] += 1
                raise PerceptionError(
                    "INCOMPATIBLE_DIMENSIONS",
                    "observation dimensions do not match across RGB-D streams",
                    stage="observation_buffer",
                )
        return pending

    def _try_commit(self, stamp_ns: int, pending: _PendingObservation) -> ObservationBundle | None:
        if pending.rgb is None or pending.color_info is None:
            return None
        if pending.depth is None or pending.depth_info is None:
            if self.config.require_depth_for_bundle:
                return None
        try:
            bundle = ObservationBundle.create(
                rgb=pending.rgb,
                depth=pending.depth,
                stamp_sim_s=pending.stamp_sim_s,
                frame_id=pending.frame_id,
                optical_frame_id=self.config.optical_frame,
                reset_generation=pending.generation,
                color_camera_info=pending.color_info,
                depth_camera_info=pending.depth_info or pending.color_info,
                received_wall_s=time.monotonic(),
            )
        except PerceptionError:
            self._stats["bundles_rejected"] += 1
            self._pending.pop(stamp_ns, None)
            raise
        self._pending.pop(stamp_ns, None)
        self._bundles[bundle.info.observation_id] = bundle
        self._bundles.move_to_end(bundle.info.observation_id)
        self._latest_id = bundle.info.observation_id
        self._stats["bundles_committed"] += 1
        while len(self._bundles) > int(self.config.buffer_size):
            old_id, _old = self._bundles.popitem(last=False)
            if old_id == self._latest_id:
                self._latest_id = None
            self._stats["bundles_pruned"] += 1
        self._condition.notify_all()
        return bundle

    def _prune_pending(self) -> None:
        max_pending = max(4, int(self.config.buffer_size) * 3)
        if len(self._pending) <= max_pending:
            return
        ordered = sorted(self._pending.values(), key=lambda p: p.created_wall_s)
        for pending in ordered[: len(self._pending) - max_pending]:
            self._pending.pop(pending.stamp_ns, None)
            self._stats["bundles_rejected"] += 1

    @staticmethod
    def _validate_image_dimensions(rgb: np.ndarray, width: int, height: int) -> None:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise PerceptionError(
                "INVALID_IMAGE",
                f"RGB must be uint8 HxWx3, got {rgb.shape} {rgb.dtype}",
                stage="observation_buffer",
            )
        if rgb.shape[0] != int(height) or rgb.shape[1] != int(width):
            raise PerceptionError(
                "INCOMPATIBLE_DIMENSIONS",
                f"RGB shape {rgb.shape[:2]} does not match metadata {(height, width)}",
                stage="observation_buffer",
            )

    # --------------------------------------------------------------- queries
    def latest(self) -> ObservationBundle | None:
        with self._lock:
            if self._latest_id is None:
                return None
            return self._bundles.get(self._latest_id)

    def latest_id(self) -> str | None:
        with self._lock:
            return self._latest_id

    def get(self, observation_id: str) -> ObservationBundle | None:
        with self._lock:
            return self._bundles.get(str(observation_id))

    def get_current(self, observation_id: str) -> ObservationBundle | None:
        bundle = self.get(observation_id)
        if bundle is None:
            return None
        if self._reset_generation_known and bundle.info.reset_generation != self._reset_generation:
            return None
        return bundle

    def wait_for_observation(
        self,
        *,
        observation_id: str | None = None,
        timeout_s: float,
        require_current_generation: bool = True,
    ) -> ObservationBundle | None:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._condition:
            while True:
                if observation_id:
                    bundle = (
                        self.get_current(observation_id)
                        if require_current_generation
                        else self.get(observation_id)
                    )
                    if bundle is not None:
                        return bundle
                else:
                    bundle = self.latest()
                    if bundle is not None and (
                        not require_current_generation
                        or not self._reset_generation_known
                        or bundle.info.reset_generation == self._reset_generation
                    ):
                        return bundle
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._condition.wait(timeout=min(remaining, 0.05))

    def age_sim_s(
        self, bundle: ObservationBundle, current_sim_time_s: float | None
    ) -> float | None:
        if current_sim_time_s is None:
            return None
        return max(0.0, float(current_sim_time_s) - float(bundle.info.stamp_sim_s))

    def age_wall_s(self, bundle: ObservationBundle, now_wall_s: float | None = None) -> float:
        now = time.monotonic() if now_wall_s is None else float(now_wall_s)
        return max(0.0, now - float(bundle.info.received_wall_s))

    def stale_reason(
        self,
        bundle: ObservationBundle,
        *,
        current_sim_time_s: float | None,
        current_generation: int | None,
        now_wall_s: float | None = None,
    ) -> str | None:
        if current_generation is not None and int(bundle.info.reset_generation) != int(
            current_generation
        ):
            return (
                f"observation reset generation {bundle.info.reset_generation} != current "
                f"{current_generation}"
            )
        age_sim = self.age_sim_s(bundle, current_sim_time_s)
        if age_sim is not None and age_sim > self.config.max_observation_age_sim_s:
            return f"observation age {age_sim:.3f} s sim exceeds limit"
        age_wall = self.age_wall_s(bundle, now_wall_s)
        if age_wall > self.config.max_observation_age_wall_s:
            return f"observation age {age_wall:.3f} s wall exceeds limit"
        return None

    def freshness_label(
        self,
        bundle: ObservationBundle,
        *,
        current_sim_time_s: float | None,
        current_generation: int | None,
    ) -> str:
        if current_generation is not None and int(bundle.info.reset_generation) != int(
            current_generation
        ):
            return "RESET_INVALIDATED"
        age_sim = self.age_sim_s(bundle, current_sim_time_s)
        if age_sim is not None and age_sim > self.config.fresh_for_manipulation_max_age_sim_s:
            return "AGED"
        return "CURRENT"

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._stats,
                "buffered_observation_count": len(self._bundles),
                "pending_observation_count": len(self._pending),
                "latest_observation_id": self._latest_id,
                "reset_generation": int(self._reset_generation),
            }


def _stamp_ns(stamp_sim_s: float) -> int:
    if not np.isfinite(float(stamp_sim_s)):
        raise PerceptionError(
            "INVALID_OBSERVATION", "observation stamp must be finite", stage="observation_buffer"
        )
    return int(round(float(stamp_sim_s) * 1_000_000_000.0))
