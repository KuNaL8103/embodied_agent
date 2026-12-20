"""Deterministic robot-centric spatial relation reasoning (decision D9).

Robot-base reference convention (``panda_link0``):
* ``+x`` forward/away from the robot, ``+y`` left, ``+z`` up.
* ``left_of``: subject has larger robot-base y than object.
* ``right_of``: subject has smaller robot-base y than object.
* ``in_front_of``: subject is closer to the robot (smaller robot-base x) than object.
* ``behind``: subject is farther from the robot (larger robot-base x) than object.

All relations carry a validity status (``ASSERTED`` or ``UNCERTAIN``), a
confidence derived from geometry quality and threshold margins, and explicit
geometric evidence. Ambiguous or unsupported configurations are recorded as
abstentions instead of being asserted.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .configuration import SpatialReasoningConfig
from .geometry import RigidTransform
from .objects import InteriorGeometry

ASSERTED = "ASSERTED"
UNCERTAIN = "UNCERTAIN"

RELATION_PREDICATES = (
    "left_of",
    "right_of",
    "in_front_of",
    "behind",
    "near",
    "inside",
    "on_top_of",
    "supported_by",
    "larger_than",
    "smaller_than",
    "obstructing",
)


@dataclass
class SpatialObject:
    object_id: str
    label: str
    shape: str
    center_xyz: tuple[float, float, float]
    size_xyz: tuple[float, float, float]
    footprint_center_xy: tuple[float, float]
    footprint_yaw_rad: float
    footprint_length_m: float
    footprint_width_m: float
    top_height_m: float
    bottom_height_m: float
    support_surface: str
    geometry_valid: bool
    geometry_quality: float
    partial_observation: bool
    is_unknown_obstacle: bool = False
    is_visual_region: bool = False
    collision_relevant: bool = True
    interior: InteriorGeometry | None = None
    volume_m3: float = 0.0
    support_plane_z_at_center_m: float = 0.0

    @property
    def center_world(self) -> np.ndarray:
        return np.asarray(self.center_xyz, dtype=float)

    @property
    def top_z_world(self) -> float:
        return float(self.support_plane_z_at_center_m) + float(self.top_height_m)

    @property
    def bottom_z_world(self) -> float:
        return float(self.support_plane_z_at_center_m) + float(self.bottom_height_m)


@dataclass
class SpatialRelationEdge:
    subject_id: str
    predicate: str
    object_id: str
    confidence: float
    status: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "predicate": self.predicate,
            "object_id": self.object_id,
            "confidence": float(self.confidence),
            "status": self.status,
            "evidence": dict(self.evidence),
        }


@dataclass
class SpatialReasoningResult:
    relations: list[SpatialRelationEdge] = field(default_factory=list)
    abstentions: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    timing_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "relations": [edge.as_dict() for edge in self.relations],
            "abstentions": list(self.abstentions),
            "summary": dict(self.summary),
            "timing_s": float(self.timing_s),
        }


def _footprint_boundary_points(obj: SpatialObject, samples_per_edge: int = 10) -> np.ndarray:
    hl = 0.5 * float(obj.footprint_length_m)
    hw = 0.5 * float(obj.footprint_width_m)
    t = np.linspace(-1.0, 1.0, int(samples_per_edge))
    local = np.concatenate(
        [
            np.column_stack([t * hl, np.full_like(t, hw)]),
            np.column_stack([t * hl, np.full_like(t, -hw)]),
            np.column_stack([np.full_like(t, hl), t * hw]),
            np.column_stack([np.full_like(t, -hl), t * hw]),
        ],
        axis=0,
    )
    c = math.cos(float(obj.footprint_yaw_rad))
    s = math.sin(float(obj.footprint_yaw_rad))
    world = np.column_stack(
        [
            c * local[:, 0] - s * local[:, 1] + obj.footprint_center_xy[0],
            s * local[:, 0] + c * local[:, 1] + obj.footprint_center_xy[1],
        ]
    )
    return world


def _footprint_separation_m(first: SpatialObject, second: SpatialObject) -> float:
    boundary_a = _footprint_boundary_points(first, 8)
    boundary_b = _footprint_boundary_points(second, 8)
    if _footprint_contains_samples(first, boundary_b, margin=0.0) or _footprint_contains_samples(
        second, boundary_a, margin=0.0
    ):
        return 0.0
    delta = boundary_a[:, None, :] - boundary_b[None, :, :]
    distances = np.linalg.norm(delta, axis=-1)
    return float(distances.min())


def _footprint_contains_samples(
    container: SpatialObject, points_xy: np.ndarray, *, margin: float = 0.0
) -> bool:
    return bool(np.all(_points_inside_footprint(container, points_xy, margin=margin)))


def _points_inside_footprint(
    obj: SpatialObject, points_xy: np.ndarray, *, margin: float = 0.0
) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=float)
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    c = math.cos(-float(obj.footprint_yaw_rad))
    s = math.sin(-float(obj.footprint_yaw_rad))
    dx = pts[:, 0] - obj.footprint_center_xy[0]
    dy = pts[:, 1] - obj.footprint_center_xy[1]
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return (np.abs(lx) <= 0.5 * obj.footprint_length_m + margin) & (
        np.abs(ly) <= 0.5 * obj.footprint_width_m + margin
    )


def _footprint_containment_fraction(subject: SpatialObject, container: SpatialObject) -> float:
    pts = _footprint_boundary_points(subject, 10)
    inside = _points_inside_footprint(container, pts)
    return float(inside.mean())


def _footprint_sampled_overlap_fraction(
    subject: SpatialObject, container: SpatialObject, *, grid: int = 9
) -> float:
    """Midpoint area-grid fraction of a subject footprint inside a container.

    Boundary-only containment is brittle for nearly equal object footprints:
    sub-millimetre dimension estimation differences can drop the boundary
    fraction far below the physical overlap. Midpoint sampling mirrors the
    placement geometry check and remains sensitive to genuine misalignment.
    """
    n = max(3, int(grid))
    xs = (np.arange(n, dtype=float) + 0.5) / float(n) - 0.5
    local = np.array(
        [
            [x * float(subject.footprint_length_m), y * float(subject.footprint_width_m)]
            for x in xs
            for y in xs
        ]
    )
    c = math.cos(float(subject.footprint_yaw_rad))
    s = math.sin(float(subject.footprint_yaw_rad))
    world = np.column_stack(
        [
            c * local[:, 0] - s * local[:, 1] + float(subject.footprint_center_xy[0]),
            s * local[:, 0] + c * local[:, 1] + float(subject.footprint_center_xy[1]),
        ]
    )
    inside = _points_inside_footprint(container, world)
    return float(inside.mean())


def _containment_confidence(obj: SpatialObject, base: float) -> float:
    confidence = base * max(0.0, min(1.0, obj.geometry_quality))
    if obj.partial_observation:
        confidence *= 0.75
    return max(0.05, min(1.0, confidence))


def _classify_axis_relation(
    *,
    signed_difference: float,
    minimum_separation: float,
    deadband: float,
    positive_predicate: str,
    negative_predicate: str,
    evidence_base: dict[str, Any],
) -> tuple[str, str, str, float] | None:
    """Return (predicate,status,margin,confidence_scale) for one directional axis."""

    threshold = float(minimum_separation)
    band = float(deadband)
    low = max(0.0, threshold - 0.5 * band)
    high = threshold + 0.5 * band
    magnitude = abs(float(signed_difference))
    if magnitude < low - 1e-12:
        return None
    predicate = positive_predicate if signed_difference > 0.0 else negative_predicate
    if magnitude >= high:
        margin = magnitude - threshold
        status = ASSERTED
        scale = max(0.65, min(1.0, 0.75 + margin / max(threshold * 4.0, 0.02)))
    else:
        margin = magnitude - threshold
        status = UNCERTAIN
        scale = 0.5
    del evidence_base
    return predicate, status, float(margin), float(scale)


def _edge_confidence(
    config: SpatialReasoningConfig,
    *,
    quality_first: float,
    quality_second: float,
    partial: bool,
    status: str,
    margin_scale: float,
) -> float:
    base_quality = max(
        float(config.geometry_quality_confidence_floor),
        0.5 * (quality_first + quality_second),
    )
    confidence = base_quality * margin_scale
    if partial:
        confidence *= float(config.partial_confidence_scale)
    if status == UNCERTAIN:
        confidence *= float(config.uncertain_confidence_multiplier)
    return float(max(0.0, min(1.0, confidence)))


def _corridor_intersects(
    subject: SpatialObject,
    target: SpatialObject,
    *,
    target_base_xy: np.ndarray,
    target_z_range: tuple[float, float],
    width_m: float,
    height_margin_m: float,
    start_radius_m: float,
) -> tuple[bool, dict[str, Any]]:
    distance = float(np.linalg.norm(target_base_xy))
    if distance <= max(float(start_radius_m) + 0.02, 0.05):
        return False, {"reason": "target_too_close_to_robot_base"}
    direction = target_base_xy / max(distance, 1e-9)
    perpendicular = np.array([-direction[1], direction[0]], dtype=float)
    target_radius_approx = 0.5 * max(target.footprint_length_m, target.footprint_width_m)
    corridor_start = min(float(start_radius_m), max(0.0, distance - target_radius_approx))
    corridor_end = max(corridor_start, distance - 0.5 * target_radius_approx)
    # Subject center in corridor coordinates relative to robot base.
    subject_center_2d = np.asarray(subject.center_xyz[:2], dtype=float)
    s_center = float(np.dot(subject_center_2d, direction))
    t_center = float(np.dot(subject_center_2d, perpendicular))
    # Conservative subject extent projected onto corridor axes.
    c = math.cos(float(subject.footprint_yaw_rad))
    s = math.sin(float(subject.footprint_yaw_rad))
    axes = [
        np.array([c, s]),
        np.array([-s, c]),
    ]
    half_s = 0.5 * subject.footprint_length_m * abs(
        float(np.dot(axes[0], direction))
    ) + 0.5 * subject.footprint_width_m * abs(float(np.dot(axes[1], direction)))
    half_t = 0.5 * subject.footprint_length_m * abs(
        float(np.dot(axes[0], perpendicular))
    ) + 0.5 * subject.footprint_width_m * abs(float(np.dot(axes[1], perpendicular)))
    lateral_overlap = abs(t_center) <= 0.5 * float(width_m) + half_t
    s_min = s_center - half_s
    s_max = s_center + half_s
    longitudinal_overlap = s_max >= corridor_start and s_min <= corridor_end
    subject_low = float(subject.bottom_z_world) - float(height_margin_m)
    subject_high = float(subject.top_z_world) + float(height_margin_m)
    vertical_overlap = subject_high >= target_z_range[0] and subject_low <= target_z_range[1]
    intersect = bool(lateral_overlap and longitudinal_overlap and vertical_overlap)
    return intersect, {
        "corridor_distance_m": distance,
        "corridor_start_m": corridor_start,
        "corridor_end_m": corridor_end,
        "corridor_width_m": float(width_m),
        "subject_longitudinal_interval_m": [float(s_min), float(s_max)],
        "subject_lateral_offset_m": float(t_center),
        "subject_vertical_interval_m": [float(subject_low), float(subject_high)],
        "target_vertical_interval_m": [float(target_z_range[0]), float(target_z_range[1])],
        "lateral_overlap": bool(lateral_overlap),
        "longitudinal_overlap": bool(longitudinal_overlap),
        "vertical_overlap": bool(vertical_overlap),
    }


def compute_spatial_relations(
    objects: list[SpatialObject],
    *,
    transform_base_from_world: RigidTransform,
    config: SpatialReasoningConfig,
) -> SpatialReasoningResult:
    """Compute deterministic directed spatial relations with uncertainty metadata."""

    started = time.perf_counter()
    active = [
        obj
        for obj in objects
        if obj.geometry_valid and not obj.is_visual_region and obj.footprint_length_m > 0.0
    ]
    # Convert centers into the robot-base frame (world -> base).
    base_positions: dict[str, np.ndarray] = {}
    for obj in active:
        base_positions[obj.object_id] = transform_base_from_world.apply(
            np.asarray([obj.center_xyz], dtype=float)
        )[0]
    relations: list[SpatialRelationEdge] = []
    abstentions: list[dict[str, Any]] = []
    summary_counts: dict[str, dict[str, int]] = {
        predicate: {"asserted": 0, "uncertain": 0, "abstained": 0}
        for predicate in RELATION_PREDICATES
    }
    ambiguous_axis_pairs = 0

    def add_edge(
        subject: SpatialObject,
        predicate: str,
        obj: SpatialObject,
        *,
        status: str,
        confidence: float,
        evidence: dict[str, Any],
    ) -> None:
        if confidence < float(config.min_relation_confidence):
            abstentions.append(
                {
                    "subject_id": subject.object_id,
                    "predicate": predicate,
                    "object_id": obj.object_id,
                    "status": "UNKNOWN",
                    "reason": "confidence_below_minimum",
                    "confidence": float(confidence),
                }
            )
            summary_counts[predicate]["abstained"] += 1
            return
        relations.append(
            SpatialRelationEdge(
                subject_id=subject.object_id,
                predicate=predicate,
                object_id=obj.object_id,
                confidence=float(confidence),
                status=status,
                evidence=evidence,
            )
        )
        if status == ASSERTED:
            summary_counts[predicate]["asserted"] += 1
        else:
            summary_counts[predicate]["uncertain"] += 1

    def add_abstention(
        subject: SpatialObject,
        predicate: str,
        obj: SpatialObject,
        reason: str,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        abstentions.append(
            {
                "subject_id": subject.object_id,
                "predicate": predicate,
                "object_id": obj.object_id,
                "status": "UNKNOWN",
                "reason": reason,
                "evidence": dict(evidence or {}),
            }
        )
        summary_counts[predicate]["abstained"] += 1

    for subject in active:
        for obj in active:
            if subject.object_id == obj.object_id:
                continue
            pos_sub = base_positions[subject.object_id]
            pos_obj = base_positions[obj.object_id]
            dx = float(pos_sub[0] - pos_obj[0])
            dy = float(pos_sub[1] - pos_obj[1])
            evidence_common = {
                "robot_base_position_subject_m": [float(v) for v in pos_sub],
                "robot_base_position_object_m": [float(v) for v in pos_obj],
                "robot_base_dx_m": dx,
                "robot_base_dy_m": dy,
                "frame_id": transform_base_from_world.target_frame,
            }
            # Left/right (subject relative to object, +y left).
            lateral = _classify_axis_relation(
                signed_difference=dy,
                minimum_separation=float(config.lateral_separation_min_m),
                deadband=float(config.relation_deadband_m),
                positive_predicate="left_of",
                negative_predicate="right_of",
                evidence_base=evidence_common,
            )
            if lateral is not None:
                predicate, status, margin, scale = lateral
                confidence = _edge_confidence(
                    config,
                    quality_first=subject.geometry_quality,
                    quality_second=obj.geometry_quality,
                    partial=subject.partial_observation or obj.partial_observation,
                    status=status,
                    margin_scale=scale,
                )
                add_edge(
                    subject,
                    predicate,
                    obj,
                    status=status,
                    confidence=confidence,
                    evidence={
                        **evidence_common,
                        "signed_difference_m": dy,
                        "threshold_m": float(config.lateral_separation_min_m),
                        "margin_m": margin,
                        "deadband_m": float(config.relation_deadband_m),
                        "axis": "+y_left",
                    },
                )
            elif subject.object_id < obj.object_id:
                ambiguous_axis_pairs += 1
            # Front/behind (smaller robot-base x = closer to robot = in front).
            depth = _classify_axis_relation(
                signed_difference=-dx,
                minimum_separation=float(config.depth_separation_min_m),
                deadband=float(config.relation_deadband_m),
                positive_predicate="in_front_of",
                negative_predicate="behind",
                evidence_base=evidence_common,
            )
            if depth is not None:
                predicate, status, margin, scale = depth
                confidence = _edge_confidence(
                    config,
                    quality_first=subject.geometry_quality,
                    quality_second=obj.geometry_quality,
                    partial=subject.partial_observation or obj.partial_observation,
                    status=status,
                    margin_scale=scale,
                )
                add_edge(
                    subject,
                    predicate,
                    obj,
                    status=status,
                    confidence=confidence,
                    evidence={
                        **evidence_common,
                        "signed_difference_m": -dx,
                        "threshold_m": float(config.depth_separation_min_m),
                        "margin_m": margin,
                        "deadband_m": float(config.relation_deadband_m),
                        "axis": "+x_closer_to_robot",
                    },
                )
            # Near: physically meaningful footprint separation.
            separation = _footprint_separation_m(subject, obj)
            vertical_gap = max(
                0.0,
                max(
                    subject.bottom_z_world - obj.top_z_world,
                    obj.bottom_z_world - subject.top_z_world,
                ),
            )
            separation_3d = float(math.hypot(separation, vertical_gap))
            near_threshold = float(config.near_distance_m)
            near_band = float(config.near_deadband_m)
            if separation_3d <= near_threshold + 0.5 * near_band:
                if separation_3d <= near_threshold - 0.5 * near_band:
                    status = ASSERTED
                    margin = near_threshold - separation_3d
                    scale = max(0.65, min(1.0, 0.75 + margin / max(near_threshold, 0.02)))
                else:
                    status = UNCERTAIN
                    margin = separation_3d - near_threshold
                    scale = 0.5
                confidence = _edge_confidence(
                    config,
                    quality_first=subject.geometry_quality,
                    quality_second=obj.geometry_quality,
                    partial=subject.partial_observation or obj.partial_observation,
                    status=status,
                    margin_scale=scale,
                )
                add_edge(
                    subject,
                    "near",
                    obj,
                    status=status,
                    confidence=confidence,
                    evidence={
                        "footprint_separation_m": float(separation),
                        "vertical_gap_m": float(vertical_gap),
                        "separation_3d_m": float(separation_3d),
                        "threshold_m": near_threshold,
                        "margin_m": float(margin),
                        "deadband_m": near_band,
                    },
                )
            # Inside container interior.
            if obj.interior is not None and not obj.interior.valid:
                # Only flag as abstention if subject is horizontally within the
                # container's outer footprint, where inside is plausible.
                subject_boundary = _footprint_boundary_points(subject, 6)
                outer_hit = float(
                    _points_inside_footprint(obj, subject_boundary, margin=0.0).mean()
                )
                if outer_hit >= 0.5:
                    add_abstention(
                        subject,
                        "inside",
                        obj,
                        "container_interior_geometry_unsupported",
                        {"outer_footprint_containment": outer_hit},
                    )
            elif obj.interior is not None:
                interior = obj.interior
                subject_xy = subject.center_xyz[:2]
                if interior.shape == "cylinder":
                    radial = math.hypot(
                        subject_xy[0] - interior.center_xy[0],
                        subject_xy[1] - interior.center_xy[1],
                    )
                    boundary = _footprint_boundary_points(subject, 10)
                    inside_circle = np.linalg.norm(
                        boundary - np.asarray(interior.center_xy, dtype=float), axis=1
                    ) <= max(interior.inner_radius_m - float(config.inside_xy_margin_m), 0.0)
                    xy_fraction = float(inside_circle.mean())
                    center_inside = radial <= max(
                        interior.inner_radius_m - float(config.inside_xy_margin_m), 0.0
                    )
                    interior_evidence = {
                        "interior_shape": "cylinder",
                        "inner_radius_m": float(interior.inner_radius_m),
                        "center_radial_distance_m": float(radial),
                        "xy_containment_fraction": xy_fraction,
                        "center_inside": bool(center_inside),
                    }
                else:
                    inner_container = SpatialObject(
                        object_id="inner",
                        label="interior",
                        shape="container",
                        center_xyz=(interior.center_xy[0], interior.center_xy[1], 0.0),
                        size_xyz=(
                            interior.inner_length_m,
                            interior.inner_width_m,
                            1.0,
                        ),
                        footprint_center_xy=interior.center_xy,
                        footprint_yaw_rad=interior.yaw_rad,
                        footprint_length_m=interior.inner_length_m,
                        footprint_width_m=interior.inner_width_m,
                        top_height_m=1.0,
                        bottom_height_m=0.0,
                        support_surface="container",
                        geometry_valid=True,
                        geometry_quality=1.0,
                        partial_observation=False,
                        support_plane_z_at_center_m=0.0,
                    )
                    xy_fraction = _footprint_containment_fraction(subject, inner_container)
                    center_inside = bool(
                        _points_inside_footprint(
                            inner_container,
                            np.asarray([subject_xy], dtype=float),
                            margin=-float(config.inside_xy_margin_m),
                        )[0]
                    )
                    interior_evidence = {
                        "interior_shape": "box",
                        "inner_length_m": float(interior.inner_length_m),
                        "inner_width_m": float(interior.inner_width_m),
                        "inner_yaw_rad": float(interior.yaw_rad),
                        "xy_containment_fraction": xy_fraction,
                        "center_inside": bool(center_inside),
                    }
                floor_world_z = float(obj.support_plane_z_at_center_m) + float(
                    interior.floor_height_m
                )
                rim_world_z = float(obj.support_plane_z_at_center_m) + float(interior.rim_height_m)
                subject_bottom = subject.bottom_z_world
                subject_top = subject.top_z_world
                vertical_inside = bool(
                    subject_bottom >= floor_world_z - float(config.support_contact_tolerance_m)
                    and subject_bottom <= rim_world_z - float(config.inside_below_rim_min_m)
                )
                above_rim = bool(
                    subject_bottom >= rim_world_z - float(config.inside_below_rim_min_m)
                )
                vertical_margin_rim = rim_world_z - subject_bottom
                xy_ok = bool(
                    center_inside
                    and xy_fraction >= float(config.inside_min_xy_containment_fraction)
                )
                evidence = {
                    "container_id": obj.object_id,
                    "container_floor_world_z_m": floor_world_z,
                    "container_rim_world_z_m": rim_world_z,
                    "subject_bottom_world_z_m": subject_bottom,
                    "subject_top_world_z_m": subject_top,
                    "vertical_inside": vertical_inside,
                    "above_rim": above_rim,
                    "xy_ok": xy_ok,
                    "interior_source": interior.source,
                    "interior_confidence": float(interior.confidence),
                    **interior_evidence,
                }
                if xy_ok and vertical_inside:
                    near_rim_threshold = vertical_margin_rim <= float(
                        config.inside_below_rim_min_m
                    ) + float(config.relation_deadband_m)
                    near_xy_threshold = (
                        xy_fraction < float(config.inside_min_xy_containment_fraction) + 0.05
                    )
                    status = (
                        UNCERTAIN
                        if (
                            near_rim_threshold
                            or near_xy_threshold
                            or interior.confidence < 0.6
                            or subject.partial_observation
                        )
                        else ASSERTED
                    )
                    margin_scale = 0.75 + 0.25 * float(interior.confidence)
                    confidence = _edge_confidence(
                        config,
                        quality_first=subject.geometry_quality * float(interior.confidence),
                        quality_second=obj.geometry_quality,
                        partial=subject.partial_observation or obj.partial_observation,
                        status=status,
                        margin_scale=margin_scale,
                    )
                    add_edge(
                        subject,
                        "inside",
                        obj,
                        status=status,
                        confidence=confidence,
                        evidence=evidence,
                    )
                elif above_rim and xy_ok:
                    # Object above the container is not inside; record unknown rather
                    # than asserting containment.
                    add_abstention(
                        subject,
                        "inside",
                        obj,
                        "subject_above_container_rim",
                        evidence,
                    )
                elif xy_fraction > 0.0 and not xy_ok:
                    add_abstention(
                        subject,
                        "inside",
                        obj,
                        "subject_not_fully_within_interior_footprint",
                        evidence,
                    )
            # On-top / supported-by object support relations.
            footprint_overlap = _footprint_sampled_overlap_fraction(subject, obj)
            vertical_gap_to_top = abs(subject.bottom_z_world - obj.top_z_world)
            support_tol = float(config.support_contact_tolerance_m)
            on_top_candidate = bool(
                obj.shape
                in (
                    "box",
                    "cylinder",
                    "container",
                    "tray",
                    "cup",
                    "unknown_obstacle",
                    "irregular",
                    "elongated",
                )
                and subject.bottom_z_world
                > obj.bottom_z_world + float(config.inside_vertical_clearance_min_m)
                and vertical_gap_to_top <= support_tol + 0.5 * float(config.relation_deadband_m)
                and footprint_overlap >= float(config.support_footprint_overlap_min_fraction)
            )
            if on_top_candidate:
                status = (
                    UNCERTAIN
                    if (
                        vertical_gap_to_top >= support_tol - 0.5 * float(config.relation_deadband_m)
                        or subject.partial_observation
                        or obj.partial_observation
                    )
                    else ASSERTED
                )
                confidence = _edge_confidence(
                    config,
                    quality_first=subject.geometry_quality,
                    quality_second=obj.geometry_quality,
                    partial=subject.partial_observation or obj.partial_observation,
                    status=status,
                    margin_scale=max(
                        0.65, 1.0 - vertical_gap_to_top / max(support_tol, 1e-6) * 0.35
                    ),
                )
                evidence = {
                    "subject_bottom_world_z_m": subject.bottom_z_world,
                    "object_top_world_z_m": obj.top_z_world,
                    "vertical_gap_m": float(vertical_gap_to_top),
                    "support_contact_tolerance_m": support_tol,
                    "footprint_overlap_fraction": float(footprint_overlap),
                    "footprint_overlap_min": float(config.support_footprint_overlap_min_fraction),
                }
                add_edge(
                    subject,
                    "on_top_of",
                    obj,
                    status=status,
                    confidence=confidence,
                    evidence=evidence,
                )
            # Direct top contact is itself geometric support evidence. This
            # covers carried-over supports whose persistent identity was not
            # available to the fresh observation's support attribution.
            if subject.support_surface == obj.object_id or on_top_candidate:
                inside_edge_exists = any(
                    edge.subject_id == subject.object_id
                    and edge.predicate == "inside"
                    and edge.object_id == obj.object_id
                    for edge in relations
                )
                on_top_edge_exists = any(
                    edge.subject_id == subject.object_id
                    and edge.predicate == "on_top_of"
                    and edge.object_id == obj.object_id
                    for edge in relations
                )
                support_status = (
                    UNCERTAIN
                    if (subject.partial_observation or obj.partial_observation)
                    else ASSERTED
                )
                confidence = _edge_confidence(
                    config,
                    quality_first=subject.geometry_quality,
                    quality_second=obj.geometry_quality,
                    partial=subject.partial_observation or obj.partial_observation,
                    status=support_status,
                    margin_scale=0.9,
                )
                evidence = {
                    "support_surface": subject.support_surface,
                    "supported_via": (
                        "interior_floor"
                        if inside_edge_exists
                        else ("top_surface" if on_top_edge_exists else "geometric_support")
                    ),
                    "subject_bottom_world_z_m": subject.bottom_z_world,
                    "object_top_world_z_m": obj.top_z_world,
                    "footprint_overlap_fraction": float(footprint_overlap),
                }
                add_edge(
                    subject,
                    "supported_by",
                    obj,
                    status=support_status,
                    confidence=confidence,
                    evidence=evidence,
                )
            # Relative size comparison.
            if subject.volume_m3 > 0.0 and obj.volume_m3 > 0.0:
                ratio = float(subject.volume_m3 / obj.volume_m3)
                threshold = float(config.size_ratio_threshold)
                band = float(config.size_deadband_ratio)
                if ratio >= threshold - 0.5 * band:
                    if ratio >= threshold + 0.5 * band:
                        status = ASSERTED
                        margin = ratio - threshold
                        scale = max(0.65, min(1.0, 0.75 + margin / 0.5))
                    else:
                        status = UNCERTAIN
                        margin = ratio - threshold
                        scale = 0.5
                    confidence = _edge_confidence(
                        config,
                        quality_first=subject.geometry_quality,
                        quality_second=obj.geometry_quality,
                        partial=subject.partial_observation or obj.partial_observation,
                        status=status,
                        margin_scale=scale,
                    )
                    add_edge(
                        subject,
                        "larger_than",
                        obj,
                        status=status,
                        confidence=confidence,
                        evidence={
                            "subject_volume_m3": float(subject.volume_m3),
                            "object_volume_m3": float(obj.volume_m3),
                            "volume_ratio": ratio,
                            "threshold_ratio": threshold,
                            "deadband_ratio": band,
                        },
                    )
                inverse_ratio = 1.0 / max(ratio, 1e-12)
                if inverse_ratio >= threshold - 0.5 * band:
                    if inverse_ratio >= threshold + 0.5 * band:
                        status = ASSERTED
                        margin = inverse_ratio - threshold
                        scale = max(0.65, min(1.0, 0.75 + margin / 0.5))
                    else:
                        status = UNCERTAIN
                        margin = inverse_ratio - threshold
                        scale = 0.5
                    confidence = _edge_confidence(
                        config,
                        quality_first=subject.geometry_quality,
                        quality_second=obj.geometry_quality,
                        partial=subject.partial_observation or obj.partial_observation,
                        status=status,
                        margin_scale=scale,
                    )
                    add_edge(
                        subject,
                        "smaller_than",
                        obj,
                        status=status,
                        confidence=confidence,
                        evidence={
                            "subject_volume_m3": float(subject.volume_m3),
                            "object_volume_m3": float(obj.volume_m3),
                            "volume_ratio": ratio,
                            "inverse_ratio": inverse_ratio,
                            "threshold_ratio": threshold,
                            "deadband_ratio": band,
                        },
                    )
        # Obstruction of target approach corridor from the robot base.
    if active:
        for target in active:
            if not target.collision_relevant:
                continue
            target_base = base_positions[target.object_id]
            target_z_range = (
                target.bottom_z_world,
                target.top_z_world if not target.is_unknown_obstacle else target.top_z_world,
            )
            for subject in active:
                if subject.object_id == target.object_id:
                    continue
                if subject.is_unknown_obstacle and not config.obstruction_include_unknown_obstacles:
                    continue
                if not subject.collision_relevant:
                    continue
                intersects, evidence = _corridor_intersects(
                    subject,
                    target,
                    target_base_xy=np.asarray(target_base[:2], dtype=float),
                    target_z_range=target_z_range,
                    width_m=float(config.obstruction_corridor_width_m),
                    height_margin_m=float(config.obstruction_corridor_height_margin_m),
                    start_radius_m=float(config.obstruction_start_radius_m),
                )
                if not intersects:
                    continue
                status = (
                    UNCERTAIN
                    if (subject.partial_observation or target.partial_observation)
                    else ASSERTED
                )
                confidence = _edge_confidence(
                    config,
                    quality_first=subject.geometry_quality,
                    quality_second=target.geometry_quality,
                    partial=subject.partial_observation or target.partial_observation,
                    status=status,
                    margin_scale=0.85,
                )
                add_edge(
                    subject,
                    "obstructing",
                    target,
                    status=status,
                    confidence=confidence,
                    evidence={
                        **evidence,
                        "corridor_reference": "robot_base_to_target_approach",
                        "target_id": target.object_id,
                    },
                )
    summary = {
        "object_count": len(active),
        "relation_count": len(relations),
        "edge_count_by_predicate": summary_counts,
        "abstention_count": len(abstentions),
        "ambiguous_axis_pairs": int(ambiguous_axis_pairs),
        "asserted_count": sum(1 for edge in relations if edge.status == ASSERTED),
        "uncertain_count": sum(1 for edge in relations if edge.status == UNCERTAIN),
        "reference_frame": transform_base_from_world.target_frame,
        "convention": {
            "left_of": "+y (robot base)",
            "right_of": "-y (robot base)",
            "in_front_of": "closer to robot (smaller robot-base x)",
            "behind": "farther from robot (larger robot-base x)",
        },
    }
    return SpatialReasoningResult(
        relations=relations,
        abstentions=abstentions,
        summary=summary,
        timing_s=time.perf_counter() - started,
    )
