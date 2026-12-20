"""Lightweight timestamp-aware 3D multi-object tracker.

Tracks are associated with Hungarian assignment on 3D position, label/color
compatibility, estimated dimensions and uncertainty. Persistent scene IDs are
assigned monotonically and are never reused across reset generations or
expiration. Single-view visibility changes are damped rather than being
reported as confirmed object motion.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .configuration import TrackingConfig

TENTATIVE = "TENTATIVE"
CONFIRMED = "CONFIRMED"
LOST = "LOST"
STALE = "STALE"
VISIBLE = "VISIBLE"
OCCLUDED = "OCCLUDED"
UNOBSERVED = "UNOBSERVED"

_SYNONYM_GROUPS = (
    {"cube", "rectangular_block", "block", "cuboid"},
    {"apple", "orange", "fruit", "ball"},
    {"container", "tray", "box", "bin"},
    {"cup", "mug", "bowl", "cylinder"},
)


def labels_compatible(first: str, second: str) -> bool:
    a = str(first).strip().lower()
    b = str(second).strip().lower()
    if not a or not b or a == b:
        return True
    # ``unknown_obstacle`` is a distinct depth-only role, not a wildcard label:
    # matching it to a semantic label would silently replace perceived object
    # semantics and stored interior geometry with an unidentified blob.
    if "unknown_obstacle" in (a, b) or "unknown" in (a, b):
        return False
    return any(a in group and b in group for group in _SYNONYM_GROUPS)


def colors_compatible(first: str, second: str) -> bool:
    a = str(first).strip().lower()
    b = str(second).strip().lower()
    if not a or not b or a in ("unknown", "") or b in ("unknown", ""):
        return True
    return a == b


@dataclass(frozen=True)
class TrackingRelocationHint:
    """Known manipulation relocation hint for persistent identity association."""

    persistent_id: str
    expected_center_xyz: tuple[float, float, float]
    radius_m: float = 0.16
    expected_label: str = ""
    expected_color: str = ""
    min_geometry_quality: float = 0.25

    def as_dict(self) -> dict[str, Any]:
        return {
            "persistent_id": self.persistent_id,
            "expected_center_xyz": [float(v) for v in self.expected_center_xyz],
            "radius_m": float(self.radius_m),
            "expected_label": self.expected_label,
            "expected_color": self.expected_color,
            "min_geometry_quality": float(self.min_geometry_quality),
        }


def parse_relocation_hints(payload: Any) -> list[TrackingRelocationHint]:
    """Validate JSON-compatible manipulation relocation hints."""

    if payload is None or payload == "":
        return []
    if isinstance(payload, str):
        import json

        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid manipulation hint JSON: {exc}") from exc
    if isinstance(payload, dict):
        items = payload.get("relocation_hints", [payload] if "persistent_id" in payload else [])
    elif isinstance(payload, list):
        items = payload
    else:
        raise ValueError("manipulation hints must be a list or object")
    if not isinstance(items, list):
        raise ValueError("relocation_hints must be a list")
    hints: list[TrackingRelocationHint] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"relocation hint {index} must be an object")
        persistent_id = str(item.get("persistent_id", "") or "").strip()
        if not persistent_id:
            raise ValueError(f"relocation hint {index} requires persistent_id")
        raw_center = item.get("expected_center_xyz")
        if not isinstance(raw_center, (list, tuple)) or len(raw_center) != 3:
            raise ValueError(f"relocation hint {index} requires expected_center_xyz[3]")
        center = tuple(float(v) for v in raw_center)
        if not all(math.isfinite(v) for v in center):
            raise ValueError(f"relocation hint {index} expected_center_xyz must be finite")
        radius = float(item.get("radius_m", 0.16))
        if not math.isfinite(radius) or radius <= 0.0 or radius > 1.0:
            raise ValueError(f"relocation hint {index} radius_m must be in (0, 1]")
        quality = float(item.get("min_geometry_quality", 0.25))
        if not math.isfinite(quality) or not 0.0 <= quality <= 1.0:
            raise ValueError(f"relocation hint {index} min_geometry_quality must be in [0, 1]")
        hints.append(
            TrackingRelocationHint(
                persistent_id=persistent_id,
                expected_center_xyz=center,  # type: ignore[arg-type]
                radius_m=radius,
                expected_label=str(item.get("expected_label", "") or ""),
                expected_color=str(item.get("expected_color", "") or ""),
                min_geometry_quality=quality,
            )
        )
    return hints


@dataclass
class TrackObservation:
    """Association features and payload for one scene-level observation."""

    label: str
    center_xyz: tuple[float, float, float]
    size_xyz: tuple[float, float, float]
    color: str = "unknown"
    color_confidence: float = 0.0
    color_unknown: bool = True
    aliases: tuple[str, ...] = ()
    is_unknown_obstacle: bool = False
    is_visual_region: bool = False
    geometry_valid: bool = True
    geometry_quality: float = 0.0
    semantic_confidence: float = 0.0
    identity_confidence: float = 0.0
    position_uncertainty_m: tuple[float, float, float] = (0.01, 0.01, 0.01)
    dimension_uncertainty_m: tuple[float, float, float] = (0.01, 0.01, 0.01)
    position_uncertainty_scalar_m: float = 0.01
    dimension_uncertainty_scalar_m: float = 0.01
    footprint_center_xy: tuple[float, float] = (0.0, 0.0)
    footprint_yaw_rad: float = 0.0
    footprint_length_m: float = 0.0
    footprint_width_m: float = 0.0
    yaw_rad: float = 0.0
    yaw_observable: bool = False
    yaw_period_rad: float = 0.0
    orientation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    partial_observation: bool = False
    flags: tuple[str, ...] = ()
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrackState:
    persistent_id: str
    observation: TrackObservation
    tracking_state: str
    visibility_state: str
    hits: int
    consecutive_misses: int
    first_seen_timestamp_s: float
    last_seen_timestamp_s: float
    last_update_timestamp_s: float
    measurement_count: int = 1
    reappearance_count: int = 0
    velocity_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    motion_surface_shift_flag: bool = False
    position_uncertainty_m: tuple[float, float, float] = (0.01, 0.01, 0.01)
    dimension_uncertainty_m: tuple[float, float, float] = (0.01, 0.01, 0.01)
    position_uncertainty_scalar_m: float = 0.01
    dimension_uncertainty_scalar_m: float = 0.01
    reset_generation: int = 0
    published: bool = True
    aliases: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "persistent_id": self.persistent_id,
            "tracking_state": self.tracking_state,
            "visibility_state": self.visibility_state,
            "hits": int(self.hits),
            "consecutive_misses": int(self.consecutive_misses),
            "first_seen_timestamp_s": float(self.first_seen_timestamp_s),
            "last_seen_timestamp_s": float(self.last_seen_timestamp_s),
            "last_update_timestamp_s": float(self.last_update_timestamp_s),
            "measurement_count": int(self.measurement_count),
            "reappearance_count": int(self.reappearance_count),
            "velocity_m_s": [float(v) for v in self.velocity_m_s],
            "motion_surface_shift_flag": bool(self.motion_surface_shift_flag),
            "position_uncertainty_m": [float(v) for v in self.position_uncertainty_m],
            "dimension_uncertainty_m": [float(v) for v in self.dimension_uncertainty_m],
            "position_uncertainty_scalar_m": float(self.position_uncertainty_scalar_m),
            "dimension_uncertainty_scalar_m": float(self.dimension_uncertainty_scalar_m),
            "reset_generation": int(self.reset_generation),
            "published": bool(self.published),
            "aliases": list(self.aliases),
            "label": self.observation.label,
            "center_xyz": [float(v) for v in self.observation.center_xyz],
        }


@dataclass
class TrackingUpdateResult:
    timestamp_s: float
    reset_generation: int
    accepted: bool
    tracks: list[TrackState] = field(default_factory=list)
    created_ids: list[str] = field(default_factory=list)
    updated_ids: list[str] = field(default_factory=list)
    unmatched_track_ids: list[str] = field(default_factory=list)
    merged_duplicate_count: int = 0
    ignored_stale: bool = False
    stale_track_ids: list[str] = field(default_factory=list)
    reset_performed: bool = False
    flags: list[str] = field(default_factory=list)
    timing_s: float = 0.0

    @property
    def publishable_tracks(self) -> list[TrackState]:
        return [track for track in self.tracks if track.published and track.tracking_state != STALE]

    def as_dict(self) -> dict[str, Any]:
        return {
            "timestamp_s": float(self.timestamp_s),
            "reset_generation": int(self.reset_generation),
            "accepted": bool(self.accepted),
            "created_ids": list(self.created_ids),
            "updated_ids": list(self.updated_ids),
            "unmatched_track_ids": list(self.unmatched_track_ids),
            "merged_duplicate_count": int(self.merged_duplicate_count),
            "ignored_stale": bool(self.ignored_stale),
            "stale_track_ids": list(self.stale_track_ids),
            "reset_performed": bool(self.reset_performed),
            "flags": list(self.flags),
            "timing_s": float(self.timing_s),
            "track_count": len(self.tracks),
            "publishable_count": len(self.publishable_tracks),
            "tracks": [track.as_dict() for track in self.tracks],
        }


class SceneTracker:
    """Persistent scene-level multi-object tracker with lifecycle management."""

    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self._tracks: dict[str, TrackState] = {}
        self._next_track_number = 1
        self._reset_generation = 0
        self._reset_generation_known = False
        self._last_timestamp_s: float | None = None
        self._stats = {
            "updates": 0,
            "created_tracks": 0,
            "updated_tracks": 0,
            "removed_tracks": 0,
            "merged_duplicates": 0,
            "stale_observation_rejections": 0,
            "reset_performed": 0,
            "reappearances": 0,
        }

    @property
    def reset_generation(self) -> int:
        return int(self._reset_generation)

    @property
    def next_track_number(self) -> int:
        return int(self._next_track_number)

    @property
    def tracks(self) -> list[TrackState]:
        return list(self._tracks.values())

    def stats(self) -> dict[str, Any]:
        return {
            **self._stats,
            "active_track_count": len(self._tracks),
            "reset_generation": int(self._reset_generation),
            "last_timestamp_s": self._last_timestamp_s,
        }

    def reset(self, reset_generation: int, *, timestamp_s: float | None = None) -> None:
        self._tracks.clear()
        self._reset_generation = int(reset_generation)
        self._reset_generation_known = True
        self._last_timestamp_s = None if timestamp_s is None else float(timestamp_s)
        self._stats["reset_performed"] += 1

    def invalidate(self, reset_generation: int) -> list[str]:
        """Invalidate all tracks for a reset generation; IDs are not reused."""

        invalidated = sorted(self._tracks)
        self._tracks.clear()
        self._reset_generation = int(reset_generation)
        self._reset_generation_known = True
        self._last_timestamp_s = None
        self._stats["reset_performed"] += 1
        return invalidated

    def handle_reset_generation(self, reset_generation: int) -> bool:
        generation = int(reset_generation)
        if not self._reset_generation_known:
            self._reset_generation = generation
            self._reset_generation_known = True
            return False
        if generation != self._reset_generation:
            self.invalidate(generation)
            return True
        return False

    def _new_id(self) -> str:
        track_id = f"scene_obj_{self._next_track_number:04d}"
        self._next_track_number += 1
        return track_id

    def _detect_duplicates_and_merge(self, merged_count: int) -> int:
        ids = sorted(self._tracks, key=lambda tid: (self._tracks[tid].first_seen_timestamp_s, tid))
        removed: set[str] = set()
        for i, first_id in enumerate(ids):
            if first_id in removed:
                continue
            first = self._tracks[first_id]
            for second_id in ids[i + 1 :]:
                if second_id in removed:
                    continue
                second = self._tracks[second_id]
                if first.observation.is_unknown_obstacle != second.observation.is_unknown_obstacle:
                    continue
                if not labels_compatible(first.observation.label, second.observation.label):
                    continue
                if not colors_compatible(first.observation.color, second.observation.color):
                    continue
                distance = float(
                    np.linalg.norm(
                        np.asarray(first.observation.center_xyz)
                        - np.asarray(second.observation.center_xyz)
                    )
                )
                if distance > float(self.config.duplicate_merge_distance_m) + 0.5 * (
                    first.position_uncertainty_scalar_m + second.position_uncertainty_scalar_m
                ):
                    continue
                if self._footprint_overlap_ratio(first.observation, second.observation) < float(
                    self.config.duplicate_merge_footprint_iou
                ):
                    continue
                # Merge second into first (older persistent identity).
                first.hits += second.hits
                first.aliases = tuple(
                    sorted(set(first.aliases) | set(second.aliases) | {second.observation.label})
                )
                first.reappearance_count += second.reappearance_count
                if second.observation.geometry_quality > first.observation.geometry_quality:
                    first.observation = second.observation
                    first.last_seen_timestamp_s = second.last_seen_timestamp_s
                removed.add(second_id)
                merged_count += 1
        for track_id in removed:
            self._tracks.pop(track_id, None)
        self._stats["merged_duplicates"] += merged_count
        return merged_count

    @staticmethod
    def _footprint_overlap_ratio(first: TrackObservation, second: TrackObservation) -> float:
        if (
            min(first.footprint_length_m, first.footprint_width_m) <= 0.0
            or min(second.footprint_length_m, second.footprint_width_m) <= 0.0
        ):
            return 0.0
        # Sample first footprint in its local grid and test inside second rectangle.
        grid_n = 16
        local = np.stack(
            np.meshgrid(
                np.linspace(
                    -0.5 * first.footprint_length_m, 0.5 * first.footprint_length_m, grid_n
                ),
                np.linspace(-0.5 * first.footprint_width_m, 0.5 * first.footprint_width_m, grid_n),
            ),
            axis=-1,
        ).reshape(-1, 2)
        c1, s1 = math.cos(first.footprint_yaw_rad), math.sin(first.footprint_yaw_rad)
        world = np.column_stack(
            [
                c1 * local[:, 0] - s1 * local[:, 1] + first.footprint_center_xy[0],
                s1 * local[:, 0] + c1 * local[:, 1] + first.footprint_center_xy[1],
            ]
        )
        c2, s2 = math.cos(-second.footprint_yaw_rad), math.sin(-second.footprint_yaw_rad)
        dx = world[:, 0] - second.footprint_center_xy[0]
        dy = world[:, 1] - second.footprint_center_xy[1]
        lx = c2 * dx - s2 * dy
        ly = s2 * dx + c2 * dy
        inside = (np.abs(lx) <= 0.5 * second.footprint_length_m) & (
            np.abs(ly) <= 0.5 * second.footprint_width_m
        )
        return float(inside.mean())

    def _association_cost(
        self,
        track: TrackState,
        observation: TrackObservation,
        dt_s: float,
    ) -> tuple[float | None, float]:
        if (
            track.observation.is_unknown_obstacle != observation.is_unknown_obstacle
            or track.observation.is_visual_region != observation.is_visual_region
        ):
            # Semantic, visual-region and depth-only unknown tracks are distinct
            # roles: never overwrite a perceived semantic object (and its stored
            # interior/point geometry) with an unidentified depth cluster or a
            # marked visual region.
            return None, float(
                np.linalg.norm(
                    np.asarray(track.observation.center_xyz, dtype=float)
                    - np.asarray(observation.center_xyz, dtype=float)
                )
            )
        class_penalty = 0.0
        last = np.asarray(track.observation.center_xyz, dtype=float)
        velocity = np.asarray(track.velocity_m_s, dtype=float)
        predicted = last + velocity * min(max(dt_s, 0.0), 1.0)
        distance = float(
            np.linalg.norm(predicted - np.asarray(observation.center_xyz, dtype=float))
        )
        gate = min(
            float(self.config.max_association_distance_m),
            float(self.config.association_distance_m)
            + float(self.config.association_distance_per_uncertainty)
            * (track.position_uncertainty_scalar_m + observation.position_uncertainty_scalar_m),
        )
        if gate <= 1e-9:
            return None, distance
        normalized = distance / gate
        cost = normalized + class_penalty
        if not labels_compatible(track.observation.label, observation.label):
            cost += float(self.config.label_mismatch_penalty)
        if not colors_compatible(track.observation.color, observation.color):
            cost += float(self.config.color_mismatch_penalty)
        size_a = np.asarray(track.observation.size_xyz, dtype=float)
        size_b = np.asarray(observation.size_xyz, dtype=float)
        denom = np.maximum(np.maximum(size_a, size_b), 1e-3)
        size_diff = float(np.mean(np.abs(size_a - size_b) / denom))
        cost += float(self.config.size_mismatch_penalty) * min(1.0, size_diff)
        overlap = self._footprint_overlap_ratio(track.observation, observation)
        cost -= float(self.config.geometry_overlap_bonus) * overlap
        return float(cost), distance

    def update(
        self,
        observations: list[TrackObservation],
        *,
        timestamp_s: float,
        reset_generation: int,
        relocation_hints: list[TrackingRelocationHint] | tuple[TrackingRelocationHint, ...] = (),
    ) -> TrackingUpdateResult:
        started = time.perf_counter()
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("tracking timestamp must be finite")
        generation = int(reset_generation)
        flags: list[str] = []
        reset_performed = self.handle_reset_generation(generation)
        if reset_performed:
            flags.append("reset_generation_changed")
        if self._last_timestamp_s is not None and timestamp < self._last_timestamp_s - float(
            self.config.timestamp_epsilon_s
        ):
            self._stats["stale_observation_rejections"] += 1
            return TrackingUpdateResult(
                timestamp_s=timestamp,
                reset_generation=generation,
                accepted=False,
                tracks=list(self._tracks.values()),
                ignored_stale=True,
                reset_performed=reset_performed,
                flags=["stale_out_of_order_timestamp"],
                timing_s=time.perf_counter() - started,
            )
        dt = 0.0 if self._last_timestamp_s is None else max(0.0, timestamp - self._last_timestamp_s)
        track_ids = sorted(self._tracks)
        obs_count = len(observations)
        matched_track_to_obs: dict[str, int] = {}
        matched_obs_to_track: dict[int, str] = {}
        forced_relocations: set[str] = set()
        used_tracks: set[str] = set()
        used_observations: set[int] = set()
        # Apply manipulation-informed relocation hints first. They preserve
        # persistent identity only when a single unambiguous compatible
        # observation exists inside the expected relocation neighborhood.
        hint_list = list(relocation_hints or ())
        for hint in hint_list:
            hint_id = str(getattr(hint, "persistent_id", "") or "")
            if not hint_id or hint_id not in self._tracks or hint_id in used_tracks:
                if hint_id:
                    flags.append("relocation_hint_track_missing")
                continue
            try:
                expected = np.asarray(hint.expected_center_xyz, dtype=float)
                radius = float(hint.radius_m)
            except (TypeError, ValueError):
                flags.append("relocation_hint_invalid")
                continue
            if expected.shape != (3,) or not np.isfinite(expected).all() or radius <= 0.0:
                flags.append("relocation_hint_invalid")
                continue
            expected_label = str(hint.expected_label or "").strip().lower()
            expected_color = str(hint.expected_color or "").strip().lower()
            candidates: list[tuple[float, int, float]] = []
            for col, observation in enumerate(observations):
                if col in used_observations:
                    continue
                distance = float(
                    np.linalg.norm(np.asarray(observation.center_xyz, dtype=float) - expected)
                )
                if distance > radius:
                    continue
                if float(observation.geometry_quality) < float(
                    getattr(hint, "min_geometry_quality", 0.25)
                ):
                    continue
                if (
                    observation.is_unknown_obstacle
                    != self._tracks[hint_id].observation.is_unknown_obstacle
                    or observation.is_visual_region
                    != self._tracks[hint_id].observation.is_visual_region
                ):
                    continue
                if expected_label and not labels_compatible(expected_label, observation.label):
                    continue
                if (
                    expected_color
                    and expected_color not in ("unknown", "")
                    and not observation.color_unknown
                    and not colors_compatible(expected_color, observation.color)
                ):
                    continue
                cost, _ = self._association_cost(self._tracks[hint_id], observation, max(dt, 0.0))
                # Relocation bypasses displacement gating; cost only breaks ties.
                candidates.append((distance, col, float(cost) if cost is not None else 0.0))
            if not candidates:
                flags.append("relocation_hint_unmatched")
                continue
            candidates.sort(key=lambda item: (item[0], item[1]))
            ambiguous = (
                len(candidates) > 1
                and abs(candidates[1][0] - candidates[0][0])
                <= max(0.015, 0.25 * max(candidates[0][0], 1e-9))
                and labels_compatible(
                    observations[candidates[0][1]].label,
                    observations[candidates[1][1]].label,
                )
                and colors_compatible(
                    observations[candidates[0][1]].color,
                    observations[candidates[1][1]].color,
                )
            )
            if ambiguous:
                flags.append("relocation_hint_ambiguous")
                continue
            col = int(candidates[0][1])
            matched_track_to_obs[hint_id] = col
            matched_obs_to_track[col] = hint_id
            forced_relocations.add(hint_id)
            used_tracks.add(hint_id)
            used_observations.add(col)
            flags.append("track_relocated_by_manipulation_hint")
        remaining_tracks = [tid for tid in track_ids if tid not in used_tracks]
        remaining_obs = [idx for idx in range(obs_count) if idx not in used_observations]
        if remaining_tracks and remaining_obs:
            infinity = 1e6
            cost_matrix = np.full(
                (len(remaining_tracks), len(remaining_obs)), infinity, dtype=float
            )
            for row, track_id in enumerate(remaining_tracks):
                track = self._tracks[track_id]
                for col_index, obs_index in enumerate(remaining_obs):
                    observation = observations[obs_index]
                    cost, _distance = self._association_cost(track, observation, dt)
                    if cost is not None and math.isfinite(cost):
                        cost_matrix[row, col_index] = cost
            try:
                from scipy.optimize import linear_sum_assignment

                row_ind, col_ind = linear_sum_assignment(cost_matrix)
            except Exception:  # noqa: BLE001
                row_ind = np.arange(len(remaining_tracks))
                col_ind = np.arange(min(len(remaining_tracks), len(remaining_obs)))
            for row, col_index in zip(row_ind.tolist(), col_ind.tolist(), strict=False):
                if row >= len(remaining_tracks) or col_index >= len(remaining_obs):
                    continue
                if cost_matrix[row, col_index] <= float(self.config.base_cost_gate):
                    track_id = remaining_tracks[row]
                    obs_index = remaining_obs[col_index]
                    matched_track_to_obs[track_id] = obs_index
                    matched_obs_to_track[obs_index] = track_id
        created_ids: list[str] = []
        updated_ids: list[str] = []
        unmatched_track_ids: list[str] = []
        # Update unmatched tracks first (missing observations).
        hinted_ids = {
            str(getattr(hint, "persistent_id", "") or "")
            for hint in (relocation_hints or ())
            if str(getattr(hint, "persistent_id", "") or "") in self._tracks
        }
        for track_id in track_ids:
            if track_id in matched_track_to_obs:
                continue
            track = self._tracks[track_id]
            unmatched_track_ids.append(track_id)
            if track_id in hinted_ids and track_id not in forced_relocations:
                # A manipulation hint explicitly reserves this identity across
                # a temporary occlusion. Do not publish stale geometry and do
                # not expire the reserved track before the next observation.
                track.consecutive_misses += 1
                track.last_update_timestamp_s = timestamp
                track.visibility_state = OCCLUDED
                track.published = False
                track.velocity_m_s = (0.0, 0.0, 0.0)
                track.tracking_state = (
                    CONFIRMED if track.hits >= int(self.config.confirm_hits) else TENTATIVE
                )
                flags.append("track_reserved_by_manipulation_hint")
                continue
            track.consecutive_misses += 1
            track.last_update_timestamp_s = timestamp
            age = max(0.0, timestamp - track.last_seen_timestamp_s)
            growth = min(
                float(self.config.uncertainty_growth_max_m),
                float(self.config.uncertainty_growth_m_per_s) * age,
            )
            track.position_uncertainty_m = tuple(
                float(v) + growth * 0.03 for v in track.position_uncertainty_m
            )  # type: ignore[assignment]
            track.position_uncertainty_scalar_m = float(
                track.position_uncertainty_scalar_m + growth
            )
            track.dimension_uncertainty_scalar_m = float(
                track.dimension_uncertainty_scalar_m + min(0.02, 0.25 * growth)
            )
            track.velocity_m_s = (0.0, 0.0, 0.0)
            if track.tracking_state == TENTATIVE:
                if track.consecutive_misses >= int(self.config.tentative_max_misses):
                    self._tracks.pop(track_id, None)
                    self._stats["removed_tracks"] += 1
                    flags.append("tentative_track_expired")
                else:
                    track.visibility_state = OCCLUDED
                    track.published = True
            elif age <= float(self.config.occlusion_timeout_s):
                track.tracking_state = CONFIRMED
                track.visibility_state = OCCLUDED
                track.published = True
            elif age <= float(self.config.lost_timeout_s):
                track.tracking_state = LOST
                track.visibility_state = OCCLUDED
                track.published = True
            elif age <= float(self.config.stale_timeout_s):
                track.tracking_state = STALE
                track.visibility_state = UNOBSERVED
                track.published = False
            else:
                self._tracks.pop(track_id, None)
                self._stats["removed_tracks"] += 1
                flags.append("stale_track_expired")
        # Update matched tracks and create new tracks for unmatched observations.
        for col, observation in enumerate(observations):
            if col in matched_obs_to_track:
                track_id = matched_obs_to_track[col]
                track = self._tracks[track_id]
                previous_center = np.asarray(track.observation.center_xyz, dtype=float)
                new_center = np.asarray(observation.center_xyz, dtype=float)
                displacement = float(np.linalg.norm(new_center - previous_center))
                uncertainty_sum = (
                    track.position_uncertainty_scalar_m + observation.position_uncertainty_scalar_m
                )
                significant_threshold = max(
                    float(self.config.velocity_update_min_displacement_m), 1.5 * uncertainty_sum
                )
                motion_confirmed = bool(
                    displacement >= significant_threshold
                    and observation.geometry_quality >= 0.35
                    and track.observation.geometry_quality >= 0.35
                    and not observation.partial_observation
                )
                forced_relocation = track_id in forced_relocations
                if forced_relocation:
                    updated_center = new_center
                    track.velocity_m_s = (0.0, 0.0, 0.0)
                    track.motion_surface_shift_flag = False
                elif motion_confirmed and dt > 1e-4:
                    raw_velocity = (new_center - previous_center) / dt
                    speed = float(np.linalg.norm(raw_velocity))
                    if speed > float(self.config.max_speed_m_s):
                        raw_velocity = raw_velocity * (
                            float(self.config.max_speed_m_s) / max(speed, 1e-9)
                        )
                    track.velocity_m_s = tuple(float(v) for v in raw_velocity)
                    updated_center = new_center
                else:
                    # Damp small apparent center shifts caused by changing visible surface.
                    if displacement > float(self.config.velocity_update_min_displacement_m):
                        track.motion_surface_shift_flag = True
                    track.velocity_m_s = tuple(float(0.7 * v) for v in track.velocity_m_s)
                    alpha = 0.35 if observation.partial_observation else 0.55
                    updated_center = previous_center + alpha * (new_center - previous_center)
                updated = copy.deepcopy(observation)
                updated.center_xyz = tuple(float(v) for v in updated_center)  # type: ignore[arg-type]
                # Preserve orientation convention for rotationally symmetric shapes.
                if not observation.yaw_observable:
                    updated.yaw_rad = 0.0
                    updated.yaw_period_rad = 0.0
                    updated.orientation_xyzw = (0.0, 0.0, 0.0, 1.0)
                if track.observation.color_unknown and not observation.color_unknown:
                    updated.color = observation.color
                    updated.color_confidence = observation.color_confidence
                    updated.color_unknown = False
                elif observation.color_unknown and not track.observation.color_unknown:
                    updated.color = track.observation.color
                    updated.color_confidence = track.observation.color_confidence
                    updated.color_unknown = False
                track.observation = updated
                track.hits += 1
                track.measurement_count += 1
                if track.tracking_state in (LOST, STALE) or track.consecutive_misses > 0:
                    track.reappearance_count += 1
                    self._stats["reappearances"] += 1
                    flags.append("track_reappeared")
                track.consecutive_misses = 0
                track.tracking_state = (
                    CONFIRMED if track.hits >= int(self.config.confirm_hits) else TENTATIVE
                )
                track.visibility_state = VISIBLE
                track.published = True
                if forced_relocation:
                    track.motion_surface_shift_flag = False
                    flags.append("track_relocated_by_manipulation_hint")
                track.last_seen_timestamp_s = timestamp
                track.last_update_timestamp_s = timestamp
                track.position_uncertainty_m = tuple(
                    float(v) for v in observation.position_uncertainty_m
                )  # type: ignore[assignment]
                track.dimension_uncertainty_m = tuple(
                    float(v) for v in observation.dimension_uncertainty_m
                )  # type: ignore[assignment]
                track.position_uncertainty_scalar_m = float(
                    observation.position_uncertainty_scalar_m
                )
                track.dimension_uncertainty_scalar_m = float(
                    observation.dimension_uncertainty_scalar_m
                )
                track.aliases = tuple(
                    sorted(set(track.aliases) | set(observation.aliases) | {observation.label})
                )
                updated_ids.append(track_id)
                self._stats["updated_tracks"] += 1
            else:
                if len(self._tracks) >= int(self.config.max_tracks):
                    flags.append("max_tracks_limit_reached")
                    continue
                track_id = self._new_id()
                payload = copy.deepcopy(observation)
                track = TrackState(
                    persistent_id=track_id,
                    observation=payload,
                    tracking_state=(CONFIRMED if 1 >= int(self.config.confirm_hits) else TENTATIVE),
                    visibility_state=VISIBLE,
                    hits=1,
                    consecutive_misses=0,
                    first_seen_timestamp_s=timestamp,
                    last_seen_timestamp_s=timestamp,
                    last_update_timestamp_s=timestamp,
                    measurement_count=1,
                    reappearance_count=0,
                    velocity_m_s=(0.0, 0.0, 0.0),
                    position_uncertainty_m=payload.position_uncertainty_m,
                    dimension_uncertainty_m=payload.dimension_uncertainty_m,
                    position_uncertainty_scalar_m=payload.position_uncertainty_scalar_m,
                    dimension_uncertainty_scalar_m=payload.dimension_uncertainty_scalar_m,
                    reset_generation=generation,
                    published=True,
                    aliases=tuple(sorted(set(payload.aliases) | {payload.label})),
                )
                self._tracks[track_id] = track
                created_ids.append(track_id)
                self._stats["created_tracks"] += 1
        merged_count = self._detect_duplicates_and_merge(0)
        self._last_timestamp_s = timestamp
        self._stats["updates"] += 1
        tracks = sorted(self._tracks.values(), key=lambda item: item.persistent_id)
        stale_ids = [item.persistent_id for item in tracks if item.tracking_state == STALE]
        return TrackingUpdateResult(
            timestamp_s=timestamp,
            reset_generation=generation,
            accepted=True,
            tracks=tracks,
            created_ids=created_ids,
            updated_ids=updated_ids,
            unmatched_track_ids=unmatched_track_ids,
            merged_duplicate_count=merged_count,
            ignored_stale=False,
            stale_track_ids=stale_ids,
            reset_performed=reset_performed,
            flags=sorted(set(flags)),
            timing_s=time.perf_counter() - started,
        )
