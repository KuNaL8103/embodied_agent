"""ROS-independent RGB-D scene understanding pipeline.

Transforms synchronized RGB-D observations and 2D instance masks into filtered
3D point clouds, support/table plane estimates, localized object geometry,
semantic consistency filtering, depth-discovered unknown obstacles, persistent
tracks, spatial relations, a validated scene graph and a collision payload.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .collision import (
    SceneCollisionConversionError,
    scene_graph_collision_payload,
)
from .configuration import SceneConfig
from .eligibility import assess_manipulation_eligibility
from .geometry import (
    REASON_FLAT_GEOMETRY,
    CameraModel,
    GeometryError,
    InstancePointCloud,
    RigidTransform,
    extract_instance_point_cloud,
    sample_point_cloud_deterministic,
)
from .graph import (
    FRESHNESS_CURRENT,
    FRESHNESS_RESET_INVALIDATED,
    FRESHNESS_STABLE_AGED,
    FRESHNESS_STALE,
    FRESHNESS_TF_UNAVAILABLE,
    NODE_KIND_SEMANTIC,
    NODE_KIND_UNKNOWN_OBSTACLE,
    NODE_KIND_VISUAL_REGION,
    SCHEMA_VERSION,
    InteriorGeometryModel,
    ObjectNodeModel,
    SceneGraphModel,
    SceneMetadataModel,
    SpatialRelationModel,
    TablePlaneModel,
)
from .objects import (
    InteriorGeometry,
    ObjectGeometry,
    adjust_geometry_support,
    estimate_object_geometry,
    footprint_iou,
    support_z_at_xy,
)
from .obstacles import (
    ObstacleDiscoveryResult,
    RobotExclusionModel,
    discover_unknown_obstacles,
)
from .relations import SpatialObject, compute_spatial_relations
from .support import PlaneEstimate, estimate_table_plane
from .tracking import (
    LOST,
    OCCLUDED,
    TENTATIVE,
    VISIBLE,
    SceneTracker,
    TrackObservation,
    TrackState,
)

PIPELINE_FAILED = "FAILED"

_KNOWN_LIMITATIONS = [
    "Single-view RGB-D cannot observe fully occluded objects or prove free space behind visible surfaces.",
    "Semantic detections can miss objects; visible depth occupancy is reported separately as unknown obstacles.",
    "Single-view dimensions and hidden back faces are approximate and carry explicit uncertainty bounds.",
    "Visually identical exchanged objects cannot be re-identified with certainty; persistent IDs are association-based.",
]


@dataclass
class PerceptionDetectionInput:
    detection_id: str
    label: str
    matched_query: str = ""
    confidence: float = 0.0
    mask_valid: bool = False
    mask_width: int = 0
    mask_height: int = 0
    mask_rle_counts: tuple[int, ...] = ()
    mask_area_px: int = 0
    mask_quality: float = 0.0
    color: str = "unknown"
    color_confidence: float = 0.0
    color_unknown: bool = True
    color_ambiguous: bool = False
    border_truncated: bool = False
    flags: tuple[str, ...] = ()
    source: str = "grounding_dino"
    source_observation_id: str = ""
    segmentation_failure: str = ""
    ambiguous: bool = False
    ambiguity_reason: str = ""
    ambiguity_candidate_ids: tuple[str, ...] = ()


@dataclass
class PerceptionResultInput:
    success: bool
    completion_status: str
    source_observation_id: str
    stamp_sim_s: float
    frame_id: str
    reset_generation: int
    image_width: int
    image_height: int
    detections: list[PerceptionDetectionInput] = field(default_factory=list)
    failure_code: str = ""
    failure_message: str = ""
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metadata_json: str = "{}"


@dataclass
class SceneObservationInput:
    observation_id: str
    stamp_sim_s: float
    reset_generation: int
    scene_frame: str
    optical_frame_id: str
    camera_info: dict[str, Any]
    depth_m: np.ndarray
    rgb: np.ndarray | None
    transform_world_optical: RigidTransform
    transform_base_from_world: RigidTransform
    transform_provenance: str
    robot_exclusion_model: RobotExclusionModel | None = None
    robot_link_poses_world: dict[str, Any] | None = None
    source_mode: str = "live_ros"
    freshness_state: str = FRESHNESS_CURRENT
    freshness_warnings: tuple[str, ...] = ()
    observation_age_sim_s: float | None = None
    observation_age_wall_s: float | None = None
    received_wall_s: float | None = None
    perception_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SceneUpdateOutcome:
    success: bool
    completion_status: str
    processing_status: str
    failure_code: str = ""
    failure_message: str = ""
    graph: SceneGraphModel | None = None
    collision_payload: dict[str, Any] | None = None
    graph_json: str = ""
    llm_view: dict[str, Any] = field(default_factory=dict)
    rejected_detections: list[dict[str, Any]] = field(default_factory=list)
    stage_timings_s: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    point_cloud_summaries: dict[str, dict[str, Any]] = field(default_factory=dict)
    selected_point_clouds: dict[str, np.ndarray] = field(default_factory=dict)
    unknown_obstacle_estimate: dict[str, Any] = field(default_factory=dict)
    tracking_result: dict[str, Any] = field(default_factory=dict)
    relation_result: dict[str, Any] = field(default_factory=dict)
    table_plane: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "completion_status": self.completion_status,
            "processing_status": self.processing_status,
            "failure_code": self.failure_code,
            "failure_message": self.failure_message,
            "graph": self.graph.model_dump(mode="json") if self.graph is not None else None,
            "graph_json": self.graph_json,
            "llm_view": self.llm_view,
            "collision_payload": self.collision_payload,
            "rejected_detections": self.rejected_detections,
            "stage_timings_s": {k: float(v) for k, v in self.stage_timings_s.items()},
            "warnings": self.warnings,
            "point_cloud_summaries": self.point_cloud_summaries,
            "unknown_obstacle_estimate": self.unknown_obstacle_estimate,
            "tracking_result": self.tracking_result,
            "relation_result": self.relation_result,
            "table_plane": self.table_plane,
            "metadata": self.metadata,
        }


def detections_from_predictions_payload(payload: dict[str, Any]) -> list[PerceptionDetectionInput]:
    detections: list[PerceptionDetectionInput] = []
    for item in payload.get("detections", []):
        mask = item.get("mask") or {}
        counts = mask.get("counts", []) if isinstance(mask, dict) else []
        color = item.get("color") or {}
        ambiguity = item.get("ambiguity") or {}
        detections.append(
            PerceptionDetectionInput(
                detection_id=str(item.get("detection_id", "")),
                label=str(item.get("label", "")),
                matched_query=str(item.get("matched_query", "")),
                confidence=float(item.get("confidence", 0.0)),
                mask_valid=bool(item.get("mask_valid", False)),
                mask_width=int(mask.get("width", 0)) if isinstance(mask, dict) else 0,
                mask_height=int(mask.get("height", 0)) if isinstance(mask, dict) else 0,
                mask_rle_counts=tuple(int(v) for v in counts),
                mask_area_px=int(item.get("mask_area_px", 0)),
                mask_quality=float(item.get("mask_quality") or 0.0),
                color=str(color.get("label", "unknown")) if isinstance(color, dict) else "unknown",
                color_confidence=(
                    float(color.get("confidence", 0.0)) if isinstance(color, dict) else 0.0
                ),
                color_unknown=(
                    bool(color.get("unknown", True)) if isinstance(color, dict) else True
                ),
                color_ambiguous=(
                    bool(color.get("ambiguous", False)) if isinstance(color, dict) else False
                ),
                border_truncated=bool(item.get("border_truncated", False)),
                flags=tuple(str(v) for v in item.get("flags", [])),
                source=str(item.get("source", "")),
                source_observation_id=str(item.get("source_observation_id", "")),
                segmentation_failure=str(item.get("segmentation_failure") or ""),
                ambiguous=bool(ambiguity.get("ambiguous", False))
                if isinstance(ambiguity, dict)
                else False,
                ambiguity_reason=str(ambiguity.get("reason", ""))
                if isinstance(ambiguity, dict)
                else "",
                ambiguity_candidate_ids=tuple(
                    str(v) for v in ambiguity.get("candidate_detection_ids", [])
                )
                if isinstance(ambiguity, dict)
                else (),
            )
        )
    return detections


def perception_result_from_payload(payload: dict[str, Any]) -> PerceptionResultInput:
    return PerceptionResultInput(
        success=bool(payload.get("success", False)),
        completion_status=str(payload.get("completion_status", PIPELINE_FAILED)),
        source_observation_id=str(payload.get("source_observation_id", "")),
        stamp_sim_s=float(payload.get("stamp_sim_s", 0.0)),
        frame_id=str(payload.get("frame_id", "")),
        reset_generation=int(payload.get("reset_generation", 0)),
        image_width=int(payload.get("image_width", 0)),
        image_height=int(payload.get("image_height", 0)),
        detections=detections_from_predictions_payload(payload),
        failure_code=str(payload.get("failure_code") or ""),
        failure_message=str(payload.get("failure_message") or ""),
        warnings=[str(v) for v in payload.get("warnings", [])],
        errors=[str(v) for v in payload.get("errors", [])],
        metadata_json="{}",
    )


@dataclass
class _Candidate:
    detection_ids: list[str]
    label: str
    aliases: list[str]
    matched_queries: list[str]
    semantic_confidence: float
    color: str
    color_confidence: float
    color_unknown: bool
    color_ambiguous: bool
    geometry: ObjectGeometry
    mask: np.ndarray
    mask_area_px: int
    mask_quality: float
    points_world: np.ndarray
    masks: list[np.ndarray] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    semantic_ambiguous: bool = False
    boundary_fraction: float = 0.0
    pixel_scale_m: float = 0.0015
    support_reference_temp: str = "table"

    @property
    def temp_id(self) -> str:
        return f"candidate:{self.detection_ids[0]}"


def _decode_detection_mask(
    detection: PerceptionDetectionInput,
    *,
    width: int,
    height: int,
    max_pixels: int,
) -> np.ndarray | None:
    if not detection.mask_valid:
        return None
    if int(detection.mask_width) != int(width) or int(detection.mask_height) != int(height):
        return None
    try:
        from embodied_perception.mask_codec import decode_mask
        from embodied_perception.types import MaskRLE

        rle = MaskRLE(
            width=int(detection.mask_width),
            height=int(detection.mask_height),
            counts=tuple(int(v) for v in detection.mask_rle_counts),
        )
        decoded = decode_mask(rle, max_pixels=int(max_pixels))
    except Exception:  # noqa: BLE001
        return None
    if decoded.shape != (int(height), int(width)):
        return None
    return np.ascontiguousarray(decoded, dtype=bool)


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    if first.shape != second.shape:
        return 0.0
    intersection = int(np.logical_and(first, second).sum())
    if intersection == 0:
        return 0.0
    union = int(np.logical_or(first, second).sum())
    return float(intersection / union) if union > 0 else 0.0


def _boundary_occlusion_fractions(
    masks: dict[int, np.ndarray], depth: np.ndarray
) -> dict[int, float]:
    from scipy import ndimage

    valid_depth = np.isfinite(depth) & (depth > 0.0)
    medians = {
        key: float(np.median(depth[mask & valid_depth]))
        for key, mask in masks.items()
        if np.any(mask & valid_depth)
    }
    result: dict[int, float] = {}
    for key, mask in masks.items():
        boundary = mask & ~ndimage.binary_erosion(mask, iterations=1)
        boundary_count = int(boundary.sum())
        if boundary_count == 0:
            result[key] = 0.0
            continue
        occluded = np.zeros_like(mask, dtype=bool)
        current_depth = medians.get(key, float("inf"))
        for other_key, other_mask in masks.items():
            if other_key == key:
                continue
            other_depth = medians.get(other_key, float("inf"))
            if other_depth + 0.01 >= current_depth:
                continue
            dilated = ndimage.binary_dilation(other_mask, iterations=2)
            occluded |= boundary & dilated
        result[key] = float(occluded.sum() / boundary_count)
    return result


def points_in_table_bounds(
    center_xy: tuple[float, float], cfg: SceneConfig, margin_m: float
) -> bool:
    prior = cfg.table_plane
    return abs(float(center_xy[0]) - float(prior.center_m[0])) <= float(
        prior.half_extents_m[0]
    ) + float(margin_m) and abs(float(center_xy[1]) - float(prior.center_m[1])) <= float(
        prior.half_extents_m[1]
    ) + float(margin_m)


def _footprint_containment_fraction(inner: ObjectGeometry, outer: ObjectGeometry) -> float:
    # Sample a local grid over the inner oriented footprint.
    n = 8
    xs = np.linspace(-0.5 * inner.footprint_length_m, 0.5 * inner.footprint_length_m, n)
    ys = np.linspace(-0.5 * inner.footprint_width_m, 0.5 * inner.footprint_width_m, n)
    gx, gy = np.meshgrid(xs, ys)
    local = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    ci, si = math.cos(inner.footprint_yaw_rad), math.sin(inner.footprint_yaw_rad)
    world = np.column_stack(
        [
            ci * local[:, 0] - si * local[:, 1] + inner.footprint_center_xy[0],
            si * local[:, 0] + ci * local[:, 1] + inner.footprint_center_xy[1],
        ]
    )
    co, so = math.cos(-outer.footprint_yaw_rad), math.sin(-outer.footprint_yaw_rad)
    dx = world[:, 0] - outer.footprint_center_xy[0]
    dy = world[:, 1] - outer.footprint_center_xy[1]
    lx = co * dx - so * dy
    ly = so * dx + co * dy
    inside = (np.abs(lx) <= 0.5 * outer.footprint_length_m) & (
        np.abs(ly) <= 0.5 * outer.footprint_width_m
    )
    return float(inside.mean())


def _is_nested_pair(first: _Candidate, second: _Candidate, cfg: SceneConfig) -> bool:
    if not cfg.semantic.preserve_nested_containers:
        return False
    container_labels = {v.lower() for v in cfg.semantic.container_labels}
    for container, other in ((first, second), (second, first)):
        is_container = (
            container.label in container_labels
            or container.geometry.interior is not None
            or container.geometry.shape in ("container", "tray", "cup")
        )
        if not is_container:
            continue
        containment = _footprint_containment_fraction(other.geometry, container.geometry)
        if containment < 0.35:
            continue
        other_center_inside = _point_in_geometry_footprint(
            other.geometry.center_xyz[:2], container.geometry
        )
        if not other_center_inside:
            continue
        if other.geometry.volume_m3 >= container.geometry.volume_m3:
            continue
        container_top = container.geometry.top_height_above_support_m
        other_bottom = other.geometry.bottom_height_above_support_m
        if other_bottom <= container_top + 0.01:
            return True
    return False


def _point_in_geometry_footprint(xy: Any, geometry: ObjectGeometry) -> bool:
    c = math.cos(-geometry.footprint_yaw_rad)
    s = math.sin(-geometry.footprint_yaw_rad)
    dx = float(xy[0]) - geometry.footprint_center_xy[0]
    dy = float(xy[1]) - geometry.footprint_center_xy[1]
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return (
        abs(lx) <= 0.5 * geometry.footprint_length_m and abs(ly) <= 0.5 * geometry.footprint_width_m
    )


def _visual_label(label: str, cfg: SceneConfig) -> bool:
    return label in {v.lower() for v in cfg.semantic.visual_region_labels}


def _shape_family(shape: str) -> str:
    if shape in ("container", "tray", "cup"):
        return "container"
    if shape in ("sphere",):
        return "sphere"
    if shape in ("cylinder",):
        return "cylinder"
    if shape in ("elongated",):
        return "elongated"
    if shape in ("box",):
        return "box"
    if shape in ("irregular",):
        return "irregular"
    if shape == "visual_region":
        return "visual_region"
    return shape


def _combined_generic_geometry(
    group: list[_Candidate],
    plane: PlaneEstimate,
    cfg: SceneConfig,
    *,
    occlusion_fraction: float,
    border_truncated: bool,
    pixel_scale_m: float,
) -> ObjectGeometry | None:
    points = np.concatenate([item.points_world for item in group if len(item.points_world)], axis=0)
    if len(points) < int(cfg.point_cloud.min_points_before_filter):
        return None
    primary = max(group, key=lambda item: item.geometry.geometry_quality)
    summary = primary.geometry.point_cloud_summary
    cloud = InstancePointCloud(
        points_world=points,
        points_after_filter_before_voxel=points,
        mask_area_px=sum(item.mask_area_px for item in group),
        eroded_mask_area_px=int(summary.get("eroded_mask_area_px", len(points))),
        valid_depth_pixels=int(summary.get("valid_depth_pixels", len(points))),
        valid_depth_fraction=float(summary.get("valid_depth_fraction", 1.0)),
        raw_valid_depth_fraction=float(summary.get("raw_valid_depth_fraction", 1.0)),
        points_before_filter=int(summary.get("points_before_filter", len(points))),
        points_after_filter=len(points),
        outlier_fraction=float(summary.get("outlier_fraction", 0.0)),
        cluster_count=max(1, int(summary.get("cluster_count", 1))),
        dominant_cluster_points=len(points),
        cluster_concentration=float(summary.get("cluster_concentration", 1.0)),
        secondary_cluster_fraction=float(summary.get("secondary_cluster_fraction", 0.0)),
        voxel_size_m=float(summary.get("voxel_size_m", cfg.point_cloud.voxel_size_m)),
        erosion_relaxed=bool(summary.get("erosion_relaxed", False)),
        mean_depth_m=float(summary.get("mean_depth_m", 1.0)),
        min_depth_m=float(summary.get("min_depth_m", 0.1)),
        max_depth_m=float(summary.get("max_depth_m", 3.0)),
        valid=True,
        rejection_reasons=[],
        flags=list(summary.get("flags", [])) + ["combined_duplicate_point_cloud"],
        points_optical_filtered=np.zeros((0, 3)),
        pixel_uv_filtered=np.zeros((0, 2), dtype=np.int64),
    )
    geometry = estimate_object_geometry(
        cloud,
        label="irregular object",
        support_plane=plane,
        config=cfg,
        occlusion_boundary_fraction=occlusion_fraction,
        border_truncated=border_truncated,
        pixel_scale_m=pixel_scale_m,
    )
    if geometry.valid:
        geometry.shape = "irregular"
        geometry.flags = sorted(
            set(
                geometry.flags
                + ["merged_conflicting_shape_detections", "combined_point_cloud_geometry"]
            )
        )
    return geometry if geometry.valid else None


def _merge_duplicate_candidates(
    candidates: list[_Candidate], cfg: SceneConfig, plane: PlaneEstimate
) -> tuple[list[_Candidate], int]:
    if len(candidates) <= 1:
        for item in candidates:
            item.support_reference_temp = "table"
        return candidates, 0
    parent = list(range(len(candidates)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    merged_edges = 0
    s = cfg.semantic
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            first, second = candidates[i], candidates[j]
            if _visual_label(first.label, cfg) != _visual_label(second.label, cfg):
                continue
            if _is_nested_pair(first, second, cfg):
                continue
            mask_iou = _mask_iou(first.mask, second.mask)
            merge = False
            if mask_iou >= float(s.duplicate_mask_iou_threshold):
                merge = True
            else:
                center_distance = float(
                    np.linalg.norm(
                        np.asarray(first.geometry.center_xyz)
                        - np.asarray(second.geometry.center_xyz)
                    )
                )
                overlap = footprint_iou(first.geometry, second.geometry)
                top_min = min(
                    first.geometry.top_height_above_support_m,
                    second.geometry.top_height_above_support_m,
                )
                bottom_max = max(
                    first.geometry.bottom_height_above_support_m,
                    second.geometry.bottom_height_above_support_m,
                )
                vertical_overlap = max(0.0, top_min - bottom_max) / max(
                    min(first.geometry.height_m, second.geometry.height_m), 1e-6
                )
                if (
                    center_distance <= float(s.duplicate_center_distance_m)
                    and overlap >= float(s.duplicate_footprint_iou_threshold)
                    and vertical_overlap >= float(s.duplicate_height_overlap_min)
                ):
                    merge = True
            if merge:
                union(i, j)
                merged_edges += 1
    groups: dict[int, list[int]] = {}
    for index in range(len(candidates)):
        groups.setdefault(find(index), []).append(index)
    merged: list[_Candidate] = []
    for indices in groups.values():
        if len(indices) == 1:
            candidate = candidates[indices[0]]
            candidate.support_reference_temp = "table"
            merged.append(candidate)
            continue
        group = [candidates[index] for index in indices]
        labels = sorted({item.label for item in group})
        shape_families = sorted({_shape_family(item.geometry.shape) for item in group})
        container_candidates = [
            item
            for item in group
            if item.geometry.shape in ("container", "tray", "cup")
            and item.geometry.interior is not None
            and item.geometry.interior.valid
        ]
        if container_candidates:
            chosen = max(
                container_candidates,
                key=lambda item: (
                    round(item.geometry.geometry_quality, 6),
                    round(item.semantic_confidence, 6),
                ),
            )
        else:
            chosen = max(
                group,
                key=lambda item: (
                    round(item.geometry.geometry_quality, 6),
                    round(item.semantic_confidence, 6),
                    tuple(-ord(ch) for ch in item.detection_ids[0]),
                ),
            )
        primary = copy.deepcopy(chosen)
        primary.detection_ids = sorted({d for item in group for d in item.detection_ids})
        primary.aliases = sorted({a for item in group for a in item.aliases} | set(labels))
        primary.matched_queries = sorted({q for item in group for q in item.matched_queries if q})
        primary.semantic_confidence = max(item.semantic_confidence for item in group)
        primary.masks = [item.mask for item in group]
        primary.mask_quality = max(item.mask_quality for item in group)
        primary.mask_area_px = max(item.mask_area_px for item in group)
        primary.boundary_fraction = max(item.boundary_fraction for item in group)
        primary.flags = sorted(
            {flag for item in group for flag in item.flags} | {"merged_duplicate_detection"}
        )
        primary.semantic_ambiguous = len(labels) > 1
        if len(labels) > 1:
            primary.flags = sorted(set(primary.flags + ["semantic_label_ambiguous"]))
        known_colors = [item for item in group if not item.color_unknown and item.color]
        if known_colors:
            color_chosen = max(
                known_colors,
                key=lambda item: (round(item.color_confidence, 6), item.color),
            )
            primary.color = color_chosen.color
            primary.color_confidence = color_chosen.color_confidence
            primary.color_unknown = False
            distinct_colors = {item.color for item in known_colors}
            primary.color_ambiguous = (
                any(item.color_ambiguous for item in group) or len(distinct_colors) > 1
            )
            if len(distinct_colors) > 1:
                primary.color_ambiguous = True
                primary.flags = sorted(set(primary.flags + ["color_label_ambiguous"]))
        # Conflicting solid shape families (e.g., sphere + box detections of an
        # irregular object): estimate one conservative geometry from the union
        # of observed points instead of arbitrarily picking one partial shape.
        if (
            len(shape_families) > 1
            and not container_candidates
            and "visual_region" not in shape_families
        ):
            combined = _combined_generic_geometry(
                group,
                plane,
                cfg,
                occlusion_fraction=primary.boundary_fraction,
                border_truncated=any("mask_border_truncated" in item.flags for item in group),
                pixel_scale_m=max(item.pixel_scale_m for item in group),
            )
            if combined is not None:
                primary.geometry = combined
                primary.points_world = np.concatenate(
                    [item.points_world for item in group if len(item.points_world)], axis=0
                )
        primary.support_reference_temp = "table"
        merged.append(primary)
    return merged, merged_edges


def _resolve_object_supports(
    candidates: list[_Candidate],
    plane: PlaneEstimate,
    cfg: SceneConfig,
    warnings: list[str],
) -> None:
    visual_labels = {v.lower() for v in cfg.semantic.visual_region_labels}
    physical = [
        candidate
        for candidate in candidates
        if candidate.label not in visual_labels and candidate.geometry.valid
    ]
    for candidate in candidates:
        if candidate.label in visual_labels:
            candidate.support_reference_temp = "table"
            candidate.geometry = adjust_geometry_support(
                candidate.geometry,
                support_plane=plane,
                bottom_height_m=0.0,
                support_surface="table",
            )
    order = sorted(
        physical,
        key=lambda c: (
            c.geometry.top_height_above_support_m,
            c.geometry.center_xyz[0],
            c.geometry.center_xyz[1],
        ),
    )
    support_tol = float(cfg.geometry.support_contact_tolerance_m)
    for candidate in order:
        geometry = candidate.geometry
        best: tuple[float, float, str, float, str, list[str]] | None = None
        for supporter in physical:
            if supporter is candidate:
                continue
            sg = supporter.geometry
            if sg.top_height_above_support_m >= geometry.top_height_above_support_m - 0.5 * float(
                cfg.geometry.min_object_height_m
            ):
                continue
            overlap = _footprint_containment_fraction(geometry, sg)
            # Container interior support.
            interior = sg.interior
            if (
                interior is not None
                and interior.valid
                and _point_in_geometry_footprint(geometry.center_xyz[:2], sg)
            ):
                inner_containment = 1.0
                if interior.shape == "box":
                    inner_geom = replace(
                        sg,
                        footprint_center_xy=interior.center_xy,
                        footprint_yaw_rad=interior.yaw_rad,
                        footprint_length_m=interior.inner_length_m,
                        footprint_width_m=interior.inner_width_m,
                    )
                    inner_containment = _footprint_containment_fraction(geometry, inner_geom)
                elif interior.shape == "cylinder":
                    inner_geom = replace(
                        sg,
                        footprint_center_xy=interior.center_xy,
                        footprint_yaw_rad=0.0,
                        footprint_length_m=2.0 * interior.inner_radius_m,
                        footprint_width_m=2.0 * interior.inner_radius_m,
                    )
                    inner_containment = _footprint_containment_fraction(geometry, inner_geom)
                lowest = geometry.measured_lowest_height_m
                if inner_containment >= 0.6 and lowest <= float(interior.floor_height_m) + max(
                    support_tol, 0.02
                ):
                    score = 2.0 * inner_containment + 0.1
                    option = (
                        score,
                        float(interior.floor_height_m),
                        supporter.temp_id,
                        inner_containment,
                        "supported_by_container_interior",
                        ["supported_by_container_interior"],
                    )
                    if best is None or option[0] > best[0]:
                        best = option
                    continue
            # Object-object top support.
            if overlap >= float(cfg.spatial.support_footprint_overlap_min_fraction):
                gap = abs(geometry.measured_lowest_height_m - sg.top_height_above_support_m)
                if gap <= max(support_tol, 0.02):
                    score = overlap - 0.5 * gap / max(support_tol, 0.02)
                    option = (
                        score,
                        float(sg.top_height_above_support_m),
                        supporter.temp_id,
                        overlap,
                        "supported_by_object_top",
                        ["supported_by_object"],
                    )
                    if best is None or option[0] > best[0]:
                        best = option
        if best is not None:
            _score, bottom, reference, overlap_fraction, reason, extra_flags = best
            candidate.support_reference_temp = reference
            candidate.flags = sorted(set(candidate.flags + extra_flags))
            candidate.geometry = adjust_geometry_support(
                geometry,
                support_plane=plane,
                bottom_height_m=bottom,
                support_surface=reference,
            )
            candidate.geometry.flags = sorted(
                set(
                    candidate.geometry.flags
                    + extra_flags
                    + ["support_surface_inferred_between_objects"]
                )
            )
            continue
        # No detected supporter. Border/occlusion noise can raise the lowest
        # visible point for normal tabletop objects; only clearly elevated objects
        # with no geometric supporter are marked unknown.
        elevated = bool(
            geometry.measured_lowest_height_m
            > max(0.03, 0.45 * geometry.top_height_above_support_m)
        )
        if elevated and geometry.shape != "visual_region":
            candidate.support_reference_temp = "unknown"
            candidate.flags = sorted(set(candidate.flags + ["elevated_support_unresolved"]))
            candidate.geometry = adjust_geometry_support(
                geometry,
                support_plane=plane,
                bottom_height_m=float(geometry.measured_lowest_height_m),
                support_surface="unknown",
            )
            warnings.append(
                f"object {candidate.detection_ids[0]} has elevated unresolved support height"
            )
        else:
            candidate.support_reference_temp = "table"
            candidate.geometry = adjust_geometry_support(
                geometry,
                support_plane=plane,
                bottom_height_m=0.0,
                support_surface="table",
            )


def _interior_model(interior: InteriorGeometry | None) -> InteriorGeometryModel | None:
    if interior is None:
        return None
    return InteriorGeometryModel(
        valid=bool(interior.valid),
        shape=interior.shape,
        center_xy=[float(v) for v in interior.center_xy],
        yaw_rad=float(interior.yaw_rad),
        inner_length_m=float(interior.inner_length_m),
        inner_width_m=float(interior.inner_width_m),
        inner_radius_m=float(interior.inner_radius_m),
        floor_height_m=float(interior.floor_height_m),
        rim_height_m=float(interior.rim_height_m),
        wall_thickness_m=float(interior.wall_thickness_m),
        bottom_thickness_m=float(interior.bottom_thickness_m),
        confidence=float(interior.confidence),
        source=interior.source,
        flags=list(interior.flags),
    )


def _interior_from_node(node: ObjectNodeModel) -> InteriorGeometry | None:
    if node.interior is None:
        return None
    model = node.interior
    return InteriorGeometry(
        valid=bool(model.valid),
        shape=model.shape,
        center_xy=(float(model.center_xy[0]), float(model.center_xy[1])),
        yaw_rad=float(model.yaw_rad),
        inner_length_m=float(model.inner_length_m),
        inner_width_m=float(model.inner_width_m),
        inner_radius_m=float(model.inner_radius_m),
        floor_height_m=float(model.floor_height_m),
        rim_height_m=float(model.rim_height_m),
        wall_thickness_m=float(model.wall_thickness_m),
        bottom_thickness_m=float(model.bottom_thickness_m),
        confidence=float(model.confidence),
        source=model.source,
        flags=list(model.flags),
    )


class SceneUnderstandingPipeline:
    """Stateful scene-understanding pipeline with persistent 3D tracking."""

    def __init__(self, config: SceneConfig) -> None:
        self.config = config
        self.tracker = SceneTracker(config.tracking)
        self._scene_version = 0
        self._last_graph: SceneGraphModel | None = None
        self._stats = {
            "processed_updates": 0,
            "failed_updates": 0,
            "rejected_detections": 0,
            "unknown_obstacles_total": 0,
            "invalidation_count": 0,
        }

    @property
    def scene_version(self) -> int:
        return int(self._scene_version)

    @property
    def last_graph(self) -> SceneGraphModel | None:
        return self._last_graph

    def stats(self) -> dict[str, Any]:
        return {
            **self._stats,
            "scene_version": int(self._scene_version),
            "tracker": self.tracker.stats(),
        }

    def reset(self, reset_generation: int) -> list[str]:
        invalidated = self.tracker.invalidate(reset_generation)
        self._last_graph = None
        return invalidated

    def invalidate_current_graph(
        self,
        *,
        reset_generation: int,
        reason: str,
        timestamp_s: float | None = None,
    ) -> SceneGraphModel | None:
        if self._last_graph is None:
            self.tracker.invalidate(reset_generation)
            return None
        if (
            self._last_graph.metadata.scene_freshness == FRESHNESS_RESET_INVALIDATED
            and not self._last_graph.metadata.planning_usable
            and int(self._last_graph.metadata.reset_generation) == int(reset_generation)
        ):
            self.tracker.invalidate(reset_generation)
            return self._last_graph
        self._scene_version += 1
        self._stats["invalidation_count"] += 1
        self.tracker.invalidate(reset_generation)
        old = self._last_graph
        metadata = old.metadata.model_copy(
            update={
                "scene_version": int(self._scene_version),
                "reset_generation": int(reset_generation),
                "scene_freshness": FRESHNESS_RESET_INVALIDATED,
                "planning_usable": False,
                "processing_status": "FAILED",
                "scene_quality": "INVALID",
                "warnings": list(old.metadata.warnings) + [f"graph invalidated: {reason}"],
                "completion_timestamp_s": float(
                    timestamp_s if timestamp_s is not None else old.metadata.completion_timestamp_s
                ),
            }
        )
        graph = SceneGraphModel(
            schema_version=old.schema_version,
            scene_id=f"scene-g{int(reset_generation)}-v{int(self._scene_version):04d}-invalidated",
            metadata=metadata,
            objects=list(old.objects),
            relations=list(old.relations),
            abstentions=list(old.abstentions),
        )
        self._last_graph = graph
        return graph

    def _failure(
        self,
        code: str,
        message: str,
        *,
        timings: dict[str, float] | None = None,
        warnings: list[str] | None = None,
        graph: SceneGraphModel | None = None,
    ) -> SceneUpdateOutcome:
        self._stats["failed_updates"] += 1
        timings = {k: float(v) for k, v in (timings or {}).items()}
        return SceneUpdateOutcome(
            success=False,
            completion_status="FAILED",
            processing_status="FAILED",
            failure_code=code,
            failure_message=message,
            graph=graph,
            graph_json=graph.canonical_json(compact=True) if graph is not None else "",
            llm_view=graph.to_llm_view() if graph is not None else {},
            stage_timings_s=timings,
            warnings=list(warnings or []),
        )

    def process(
        self,
        observation: SceneObservationInput,
        perception: PerceptionResultInput,
        *,
        collect_point_clouds: bool = False,
        scene_id_override: str | None = None,
        relocation_hints: list[Any] | tuple[Any, ...] = (),
    ) -> SceneUpdateOutcome:
        timings: dict[str, float] = {}
        total_started = time.perf_counter()

        def add_timing(name: str, started: float) -> None:
            timings[name] = timings.get(name, 0.0) + float(time.perf_counter() - started)

        cfg = self.config
        # --------------------------------------------------------------- freshness
        if observation.freshness_state not in (FRESHNESS_CURRENT, FRESHNESS_STABLE_AGED):
            code = {
                FRESHNESS_RESET_INVALIDATED: "RESET_INVALIDATED",
                FRESHNESS_TF_UNAVAILABLE: "TF_UNAVAILABLE",
                FRESHNESS_STALE: "STALE_OBSERVATION",
            }.get(observation.freshness_state, "STALE_OBSERVATION")
            return self._failure(
                code,
                f"observation rejected by freshness policy: {observation.freshness_state}",
                timings={"observation_validation_s": time.perf_counter() - total_started},
                warnings=list(observation.freshness_warnings),
            )
        if (
            observation.freshness_state == FRESHNESS_STABLE_AGED
            and not cfg.freshness.allow_stable_aged_scene_for_planning
        ):
            return self._failure(
                "STALE_OBSERVATION",
                "stable-aged observations are disabled for planning by configuration",
                timings={"observation_validation_s": time.perf_counter() - total_started},
            )

        # --------------------------------------------------------------- validation
        t0 = time.perf_counter()
        if not perception.success:
            code = perception.failure_code or "PERCEPTION_FAILED"
            return self._failure(
                code,
                perception.failure_message or "perception request did not succeed",
                timings={"observation_validation_s": time.perf_counter() - t0},
                warnings=list(perception.warnings),
            )
        if perception.source_observation_id != observation.observation_id:
            return self._failure(
                "OBSERVATION_IDENTITY_MISMATCH",
                f"perception source observation {perception.source_observation_id!r} != "
                f"requested {observation.observation_id!r}",
                timings={"observation_validation_s": time.perf_counter() - t0},
            )
        if abs(float(perception.stamp_sim_s) - float(observation.stamp_sim_s)) > 1e-6:
            return self._failure(
                "OBSERVATION_IDENTITY_MISMATCH",
                "perception result timestamp does not match observation timestamp",
                timings={"observation_validation_s": time.perf_counter() - t0},
            )
        if int(perception.reset_generation) != int(observation.reset_generation):
            return self._failure(
                "RESET_INVALIDATED",
                f"perception reset generation {perception.reset_generation} != "
                f"observation generation {observation.reset_generation}",
                timings={"observation_validation_s": time.perf_counter() - t0},
            )
        depth = np.asarray(observation.depth_m)
        if (
            depth.ndim != 2
            or not np.issubdtype(depth.dtype, np.floating)
            or depth.shape[0] <= 0
            or depth.shape[1] <= 0
        ):
            return self._failure(
                "INVALID_DEPTH",
                "observation depth must be a non-empty 2D floating-point metric array",
                timings={"observation_validation_s": time.perf_counter() - t0},
            )
        height, width = int(depth.shape[0]), int(depth.shape[1])
        if int(perception.image_width) != width or int(perception.image_height) != height:
            return self._failure(
                "OBSERVATION_IDENTITY_MISMATCH",
                f"perception image {perception.image_width}x{perception.image_height} != "
                f"observation {width}x{height}",
                timings={"observation_validation_s": time.perf_counter() - t0},
            )
        try:
            camera = CameraModel.from_camera_info(
                observation.camera_info,
                expected_width=width,
                expected_height=height,
                expected_frame_id=observation.optical_frame_id,
            )
            if camera.frame_id != observation.optical_frame_id:
                raise GeometryError(
                    "CALIBRATION_FRAME_MISMATCH",
                    f"camera frame {camera.frame_id!r} != optical frame "
                    f"{observation.optical_frame_id!r}",
                )
            if observation.transform_world_optical.source_frame != camera.frame_id:
                raise GeometryError(
                    "FRAME_MISMATCH",
                    f"world<-optical transform source "
                    f"{observation.transform_world_optical.source_frame!r} != optical frame "
                    f"{camera.frame_id!r}",
                )
            if observation.transform_world_optical.target_frame != observation.scene_frame:
                raise GeometryError(
                    "FRAME_MISMATCH",
                    f"world<-optical transform target "
                    f"{observation.transform_world_optical.target_frame!r} != scene frame "
                    f"{observation.scene_frame!r}",
                )
            if observation.transform_base_from_world.source_frame != observation.scene_frame:
                raise GeometryError(
                    "FRAME_MISMATCH",
                    "base<-world transform source frame does not match scene frame",
                )
            if (
                observation.transform_base_from_world.target_frame
                != cfg.coordinates.robot_base_frame
            ):
                raise GeometryError(
                    "FRAME_MISMATCH",
                    "base<-world transform target frame does not match configured robot base frame",
                )
        except GeometryError as exc:
            return self._failure(
                exc.code,
                exc.message,
                timings={"observation_validation_s": time.perf_counter() - t0},
            )
        depth64 = depth.astype(np.float64)
        valid_depth_mask = (
            np.isfinite(depth64)
            & (depth64 >= float(cfg.rgbd.min_depth_m))
            & (depth64 <= float(cfg.rgbd.max_depth_m))
        )
        if int(valid_depth_mask.sum()) == 0:
            return self._failure(
                "INVALID_DEPTH",
                "observation contains no valid metric depth pixels in configured range",
                timings={"observation_validation_s": time.perf_counter() - t0},
            )
        timings["observation_validation_s"] = time.perf_counter() - t0
        warnings: list[str] = list(observation.freshness_warnings)
        perception_meta = dict(observation.perception_metadata or {})
        if perception_meta.get("scene_freshness") == "AGED":
            warnings.append("perception result reported observation AGED at completion")
        for warning in perception_meta.get("warnings", [])[:8]:
            warnings.append(f"perception: {warning}")
        flags: list[str] = []
        degraded_reasons: list[str] = []
        uncertainty_reasons: list[str] = []
        rejected_detections: list[dict[str, Any]] = []

        # ------------------------------------------------------ table plane estimation
        t_plane = time.perf_counter()
        plane = estimate_table_plane(
            depth,
            camera,
            observation.transform_world_optical,
            cfg.table_plane,
            depth_min_m=cfg.rgbd.min_depth_m,
            depth_max_m=cfg.rgbd.max_depth_m,
        )
        add_timing("table_plane_s", t_plane)
        if not plane.valid:
            self._scene_version += 1
            version = int(self._scene_version)
            scene_id = scene_id_override or (
                f"scene-g{int(observation.reset_generation)}-v{version:04d}"
            )
            metadata = SceneMetadataModel(
                scene_id=scene_id,
                scene_version=version,
                reset_generation=int(observation.reset_generation),
                observation_id=observation.observation_id,
                observation_timestamp_s=float(observation.stamp_sim_s),
                completion_timestamp_s=time.time(),
                observation_age_sim_s=observation.observation_age_sim_s,
                observation_age_wall_s=observation.observation_age_wall_s,
                frame_id=observation.scene_frame,
                robot_base_frame=cfg.coordinates.robot_base_frame,
                scene_freshness=observation.freshness_state,
                planning_usable=False,
                scene_quality="INVALID",
                processing_status="FAILED",
                source_mode=observation.source_mode,
                config_hash=cfg.config_hash,
                observation_identity_verified=True,
                calibration_verified=True,
                transform_provenance=observation.transform_provenance,
                table_plane=TablePlaneModel(**plane.as_dict()),
                stage_timings_s={k: float(v) for k, v in timings.items()},
                warnings=warnings + [f"table plane estimation failed: {plane.status}"],
                known_limitations=list(_KNOWN_LIMITATIONS),
            )
            graph = SceneGraphModel(
                schema_version=SCHEMA_VERSION,
                scene_id=scene_id,
                metadata=metadata,
                objects=[],
                relations=[],
                abstentions=[],
            )
            self._last_graph = graph
            self._stats["processed_updates"] += 1
            self._stats["failed_updates"] += 1
            return SceneUpdateOutcome(
                success=False,
                completion_status="FAILED",
                processing_status="FAILED",
                failure_code="TABLE_PLANE_FAILED",
                failure_message=f"table plane estimation failed: {plane.status}",
                graph=graph,
                graph_json=graph.canonical_json(compact=True),
                llm_view=graph.to_llm_view(),
                stage_timings_s={k: float(v) for k, v in timings.items()},
                warnings=metadata.warnings,
                table_plane=plane.as_dict(),
            )
        if plane.status == "FALLBACK_PRIOR":
            flags.append("table_plane_prior_fallback")
            degraded_reasons.append("table_plane_prior_fallback")
            warnings.append(
                "table plane depth estimate conflicted with static prior; explicit prior fallback used"
            )
        if plane.flags:
            flags.extend(plane.flags)

        # ----------------------------------------------- mask decode & extraction
        masks: dict[int, np.ndarray] = {}
        for index, detection in enumerate(perception.detections):
            t_mask = time.perf_counter()
            if not detection.mask_valid:
                rejected_detections.append(
                    {
                        "detection_ids": [detection.detection_id],
                        "label": detection.label,
                        "reasons": ["MASK_INVALID"],
                        "flags": list(detection.flags),
                    }
                )
                add_timing("mask_decode_s", t_mask)
                continue
            mask = _decode_detection_mask(
                detection,
                width=width,
                height=height,
                max_pixels=cfg.point_cloud.max_mask_pixels,
            )
            add_timing("mask_decode_s", t_mask)
            if mask is None:
                rejected_detections.append(
                    {
                        "detection_ids": [detection.detection_id],
                        "label": detection.label,
                        "reasons": ["INVALID_MASK"],
                        "flags": list(detection.flags),
                    }
                )
                continue
            masks[index] = mask
        boundary_fractions = _boundary_occlusion_fractions(masks, depth64)
        t_extract = time.perf_counter()
        candidates: list[_Candidate] = []
        point_cloud_summaries: dict[str, dict[str, Any]] = {}
        selected_point_clouds: dict[str, np.ndarray] = {}
        for index in sorted(masks):
            detection = perception.detections[index]
            mask = masks[index]
            try:
                cloud = extract_instance_point_cloud(
                    depth,
                    mask,
                    camera,
                    observation.transform_world_optical,
                    point_config=cfg.point_cloud,
                    depth_min_m=cfg.rgbd.min_depth_m,
                    depth_max_m=cfg.rgbd.max_depth_m,
                )
            except GeometryError as exc:
                rejected_detections.append(
                    {
                        "detection_ids": [detection.detection_id],
                        "label": detection.label,
                        "reasons": [exc.code],
                        "flags": list(detection.flags),
                    }
                )
                continue
            point_cloud_summaries[detection.detection_id] = cloud.summary_dict()
            if collect_point_clouds and cloud.valid and len(cloud.points_world) > 0:
                selected_point_clouds[f"{detection.detection_id}:{detection.label}"] = (
                    np.ascontiguousarray(cloud.points_world, dtype=float).copy()
                )
            pixel_scale = (
                float(cloud.mean_depth_m / camera.fx) if cloud.mean_depth_m > 0 else 0.0015
            )
            occlusion_fraction = boundary_fractions.get(index, 0.0)
            border_truncated = bool(detection.border_truncated)
            if not border_truncated and mask.size > 0:
                border_truncated = bool(
                    mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any()
                )
            geometry = estimate_object_geometry(
                cloud,
                label=detection.label,
                support_plane=plane,
                config=cfg,
                occlusion_boundary_fraction=occlusion_fraction,
                border_truncated=border_truncated,
                pixel_scale_m=pixel_scale,
            )
            if not geometry.valid:
                reasons = list(geometry.rejection_reasons)
                rejected_detections.append(
                    {
                        "detection_ids": [detection.detection_id],
                        "label": detection.label,
                        "reasons": sorted(set(reasons)),
                        "flags": sorted(set(geometry.flags + cloud.flags + list(detection.flags))),
                        "geometry_summary": geometry.as_dict(),
                        "point_cloud_summary": cloud.summary_dict(),
                    }
                )
                continue
            if (
                observation.robot_exclusion_model is not None
                and geometry.shape != "visual_region"
                and len(cloud.points_world) > 0
            ):
                robot_fraction = float(
                    observation.robot_exclusion_model.contains(cloud.points_world).mean()
                )
                if robot_fraction >= 0.5:
                    rejected_detections.append(
                        {
                            "detection_ids": [detection.detection_id],
                            "label": detection.label,
                            "reasons": ["ROBOT_SURFACE_DETECTION"],
                            "flags": sorted(set(geometry.flags + list(detection.flags))),
                            "robot_point_fraction": robot_fraction,
                        }
                    )
                    continue
            if geometry.shape != "visual_region":
                margin = float(cfg.table_plane.support_roi_margin_m)
                center = (geometry.footprint_center_xy[0], geometry.footprint_center_xy[1])
                if not points_in_table_bounds(center, cfg, margin):
                    rejected_detections.append(
                        {
                            "detection_ids": [detection.detection_id],
                            "label": detection.label,
                            "reasons": ["OUTSIDE_SUPPORT_REGION"],
                            "flags": sorted(set(geometry.flags + list(detection.flags))),
                        }
                    )
                    continue
            label = detection.label.strip().lower()
            aliases = sorted({label, detection.matched_query.strip().lower()} - {""})
            candidates.append(
                _Candidate(
                    detection_ids=[detection.detection_id],
                    label=label,
                    aliases=aliases,
                    matched_queries=[detection.matched_query] if detection.matched_query else [],
                    semantic_confidence=float(detection.confidence),
                    color=detection.color.strip().lower(),
                    color_confidence=float(detection.color_confidence),
                    color_unknown=bool(detection.color_unknown),
                    color_ambiguous=bool(detection.color_ambiguous),
                    geometry=geometry,
                    mask=mask,
                    mask_area_px=int(detection.mask_area_px or int(mask.sum())),
                    mask_quality=float(detection.mask_quality),
                    points_world=np.ascontiguousarray(cloud.points_world, dtype=float),
                    masks=[mask],
                    flags=list(detection.flags) + list(geometry.flags),
                    boundary_fraction=float(occlusion_fraction),
                    pixel_scale_m=float(pixel_scale),
                )
            )
        add_timing("instance_extraction_geometry_s", t_extract)
        if rejected_detections:
            warnings.append(
                f"{len(rejected_detections)} detections rejected by geometric consistency checks"
            )

        # ------------------------------------------- semantic consistency & dedup
        t_consistency = time.perf_counter()
        candidates, merged_dedup = _merge_duplicate_candidates(candidates, cfg, plane)
        if merged_dedup:
            flags.append("duplicate_detections_merged")
        visual_labels = {v.lower() for v in cfg.semantic.visual_region_labels}
        physical_candidates: list[_Candidate] = []
        for candidate in candidates:
            if candidate.label in visual_labels:
                if candidate.geometry.height_m > float(
                    cfg.semantic.flat_visual_region_max_height_m
                ):
                    rejected_detections.append(
                        {
                            "detection_ids": list(candidate.detection_ids),
                            "label": candidate.label,
                            "reasons": ["VISUAL_REGION_NOT_FLAT"],
                            "flags": list(candidate.flags),
                        }
                    )
                    continue
                candidate.flags.append("visual_region_non_physical")
                physical_candidates.append(candidate)
                continue
            if candidate.geometry.height_m < float(cfg.semantic.min_physical_height_m):
                rejected_detections.append(
                    {
                        "detection_ids": list(candidate.detection_ids),
                        "label": candidate.label,
                        "reasons": [REASON_FLAT_GEOMETRY],
                        "flags": list(candidate.flags),
                    }
                )
                continue
            if candidate.geometry.interior is not None and not candidate.geometry.interior.valid:
                candidate.flags.append("container_interior_geometry_unsupported")
                degraded_reasons.append("container_interior_geometry_unsupported")
                warnings.append(
                    f"{candidate.label} {candidate.detection_ids[0]} has unsupported interior "
                    "geometry; conservative solid collision representation will be used"
                )
            if candidate.semantic_ambiguous:
                warnings.append(
                    f"multiple semantic labels merged for physical object "
                    f"{candidate.detection_ids[0]}: {','.join(candidate.aliases)}"
                )
            physical_candidates.append(candidate)
        _resolve_object_supports(physical_candidates, plane, cfg, warnings)
        for candidate in physical_candidates:
            if "elevated_support_unresolved" in candidate.flags:
                degraded_reasons.append("elevated_support_unresolved")
        add_timing("semantic_consistency_s", t_consistency)
        self._stats["rejected_detections"] += len(rejected_detections)

        # ------------------------------------------------ unknown obstacle discovery
        t_obstacles = time.perf_counter()
        semantic_for_exclusion: list[tuple[ObjectGeometry, np.ndarray]] = [
            (candidate.geometry, candidate.points_world)
            for candidate in physical_candidates
            if candidate.label not in visual_labels and len(candidate.points_world) > 0
        ]
        obstacle_result: ObstacleDiscoveryResult = discover_unknown_obstacles(
            depth,
            camera,
            observation.transform_world_optical,
            plane,
            semantic_for_exclusion,
            config=cfg,
            robot_exclusion_model=observation.robot_exclusion_model,
            depth_min_m=cfg.rgbd.min_depth_m,
            depth_max_m=cfg.rgbd.max_depth_m,
        )
        add_timing("obstacle_discovery_s", t_obstacles)
        if not obstacle_result.valid:
            degraded_reasons.append("obstacle_discovery_failed")
            warnings.append(f"depth obstacle discovery failed: {obstacle_result.status}")
        if "robot_exclusion_unavailable" in obstacle_result.flags:
            degraded_reasons.append("robot_exclusion_unavailable")
            warnings.extend(obstacle_result.warnings)
        if obstacle_result.obstacles:
            flags.append("unknown_obstacles_present")
            self._stats["unknown_obstacles_total"] += len(obstacle_result.obstacles)
            warnings.append(
                f"{len(obstacle_result.obstacles)} unmatched depth obstacle cluster(s) kept "
                "collision-relevant without semantic labels"
            )
        if (
            obstacle_result.skipped_flat_cluster_count
            or obstacle_result.skipped_small_cluster_count
        ):
            flags.append("small_or_flat_depth_clusters_filtered")
        if obstacle_result.warnings:
            for warning in obstacle_result.warnings:
                if "single-view depth cannot observe" not in warning:
                    warnings.append(warning)

        # ------------------------------------------------------------ tracking
        t_tracking = time.perf_counter()
        track_observations: list[TrackObservation] = []
        for candidate in physical_candidates:
            geometry = candidate.geometry
            visual = candidate.label in visual_labels
            payload = {
                "detection_ids": list(candidate.detection_ids),
                "label": candidate.label,
                "aliases": list(candidate.aliases),
                "matched_queries": list(candidate.matched_queries),
                "geometry": geometry,
                "color": candidate.color,
                "color_confidence": candidate.color_confidence,
                "color_unknown": candidate.color_unknown,
                "color_ambiguous": candidate.color_ambiguous,
                "mask_area_px": int(candidate.mask_area_px),
                "mask_quality": float(candidate.mask_quality),
                "partial": bool(geometry.partial_observation),
                "observation_id": observation.observation_id,
                "timestamp_s": float(observation.stamp_sim_s),
                "candidate_flags": list(candidate.flags),
                "is_visual_region": visual,
                "support_reference_temp": candidate.support_reference_temp,
                "semantic_ambiguous": bool(candidate.semantic_ambiguous),
                "boundary_fraction": float(candidate.boundary_fraction),
                "point_cloud_sample_m": sample_point_cloud_deterministic(
                    candidate.points_world, 96
                ),
            }
            track_observations.append(
                TrackObservation(
                    label=candidate.label,
                    center_xyz=tuple(float(v) for v in geometry.center_xyz),  # type: ignore[arg-type]
                    size_xyz=tuple(float(v) for v in geometry.size_xyz),  # type: ignore[arg-type]
                    color=candidate.color,
                    color_confidence=candidate.color_confidence,
                    color_unknown=candidate.color_unknown,
                    aliases=tuple(candidate.aliases),
                    is_unknown_obstacle=False,
                    is_visual_region=visual,
                    geometry_valid=True,
                    geometry_quality=float(geometry.geometry_quality),
                    semantic_confidence=float(candidate.semantic_confidence),
                    identity_confidence=0.0,
                    position_uncertainty_m=geometry.position_uncertainty_m,
                    dimension_uncertainty_m=geometry.dimension_uncertainty_m,
                    position_uncertainty_scalar_m=float(geometry.position_uncertainty_scalar_m),
                    dimension_uncertainty_scalar_m=float(geometry.dimension_uncertainty_scalar_m),
                    footprint_center_xy=geometry.footprint_center_xy,
                    footprint_yaw_rad=float(geometry.footprint_yaw_rad),
                    footprint_length_m=float(geometry.footprint_length_m),
                    footprint_width_m=float(geometry.footprint_width_m),
                    yaw_rad=float(geometry.yaw_rad),
                    yaw_observable=bool(geometry.yaw_observable),
                    yaw_period_rad=float(geometry.yaw_period_rad),
                    orientation_xyzw=geometry.orientation_xyzw,
                    partial_observation=bool(geometry.partial_observation),
                    flags=tuple(candidate.flags),
                    payload=payload,
                )
            )
        for obstacle in obstacle_result.obstacles:
            payload = {
                "detection_ids": [],
                "label": "unknown_obstacle",
                "aliases": [],
                "matched_queries": [],
                "geometry": obstacle,
                "color": "unknown",
                "color_confidence": 0.0,
                "color_unknown": True,
                "color_ambiguous": False,
                "mask_area_px": 0,
                "mask_quality": 0.0,
                "partial": True,
                "observation_id": observation.observation_id,
                "timestamp_s": float(observation.stamp_sim_s),
                "candidate_flags": list(obstacle.flags),
                "is_visual_region": False,
                "support_reference_temp": obstacle.support_surface,
                "semantic_ambiguous": False,
                "boundary_fraction": 1.0,
            }
            track_observations.append(
                TrackObservation(
                    label="unknown_obstacle",
                    center_xyz=tuple(float(v) for v in obstacle.center_xyz),  # type: ignore[arg-type]
                    size_xyz=tuple(float(v) for v in obstacle.size_xyz),  # type: ignore[arg-type]
                    color="unknown",
                    color_confidence=0.0,
                    color_unknown=True,
                    aliases=(),
                    is_unknown_obstacle=True,
                    is_visual_region=False,
                    geometry_valid=True,
                    geometry_quality=float(obstacle.geometry_quality),
                    semantic_confidence=0.0,
                    identity_confidence=0.0,
                    position_uncertainty_m=obstacle.position_uncertainty_m,
                    dimension_uncertainty_m=obstacle.dimension_uncertainty_m,
                    position_uncertainty_scalar_m=float(obstacle.position_uncertainty_scalar_m),
                    dimension_uncertainty_scalar_m=float(obstacle.dimension_uncertainty_scalar_m),
                    footprint_center_xy=obstacle.footprint_center_xy,
                    footprint_yaw_rad=float(obstacle.footprint_yaw_rad),
                    footprint_length_m=float(obstacle.footprint_length_m),
                    footprint_width_m=float(obstacle.footprint_width_m),
                    yaw_rad=float(obstacle.yaw_rad),
                    yaw_observable=bool(obstacle.yaw_observable),
                    yaw_period_rad=float(obstacle.yaw_period_rad),
                    orientation_xyzw=obstacle.orientation_xyzw,
                    partial_observation=True,
                    flags=tuple(obstacle.flags),
                    payload=payload,
                )
            )
        tracking_update = self.tracker.update(
            track_observations,
            timestamp_s=float(observation.stamp_sim_s),
            reset_generation=int(observation.reset_generation),
            relocation_hints=relocation_hints,
        )
        add_timing("tracking_s", t_tracking)
        if not tracking_update.accepted:
            return self._failure(
                "STALE_OBSERVATION",
                "observation timestamp is older than the last tracked scene update",
                timings=timings,
                warnings=warnings,
            )
        if tracking_update.reset_performed:
            flags.append("tracker_reset_generation_changed")
        # Build detection->persistent track id mapping for support references.
        detection_to_track: dict[str, str] = {}
        for track in tracking_update.tracks:
            for detection_id in track.observation.payload.get("detection_ids", []):
                detection_to_track[str(detection_id)] = track.persistent_id
        nodes: list[ObjectNodeModel] = []
        unknown_nodes = 0
        for track in tracking_update.publishable_tracks:
            node = self._build_node(
                track=track,
                observation=observation,
                plane=plane,
                cfg=cfg,
                detection_to_track=detection_to_track,
            )
            nodes.append(node)
            if node.node_kind == NODE_KIND_UNKNOWN_OBSTACLE:
                unknown_nodes += 1
            if node.partial_observation:
                uncertainty_reasons.append("partial_object_observation")
            if "container_interior_geometry_unsupported" in node.flags:
                degraded_reasons.append("container_interior_geometry_unsupported")
            if "elevated_support_unresolved" in node.flags:
                degraded_reasons.append("elevated_support_unresolved")
            if "multiple_clusters_detected" in node.flags:
                degraded_reasons.append("merged_cluster_risk")
        if tracking_update.stale_track_ids:
            warnings.append(
                f"{len(tracking_update.stale_track_ids)} stale tracks excluded from current graph"
            )
        nodes.sort(key=lambda item: item.object_id)

        # ------------------------------------------------------- spatial relations
        t_relations = time.perf_counter()
        spatial_objects = [
            SpatialObject(
                object_id=node.object_id,
                label=node.label,
                shape=node.shape,
                center_xyz=tuple(float(v) for v in node.position_m),  # type: ignore[arg-type]
                size_xyz=tuple(float(v) for v in node.size_m),  # type: ignore[arg-type]
                footprint_center_xy=(
                    float(node.footprint_center_xy[0]),
                    float(node.footprint_center_xy[1]),
                ),
                footprint_yaw_rad=float(node.footprint_yaw_rad),
                footprint_length_m=float(node.footprint_length_m),
                footprint_width_m=float(node.footprint_width_m),
                top_height_m=float(
                    node.measured_quantities.get(
                        "top_height_above_support_m",
                        float(node.position_m[2])
                        - support_z_at_xy(plane, node.position_m[0], node.position_m[1])
                        + 0.5 * node.size_m[2],
                    )
                ),
                bottom_height_m=float(
                    node.measured_quantities.get(
                        "bottom_height_above_support_m",
                        float(node.position_m[2])
                        - support_z_at_xy(plane, node.position_m[0], node.position_m[1])
                        - 0.5 * node.size_m[2],
                    )
                ),
                support_surface=node.support_surface,
                geometry_valid=node.geometry_valid,
                geometry_quality=node.geometry_quality,
                partial_observation=node.partial_observation,
                is_unknown_obstacle=node.is_unknown_obstacle,
                is_visual_region=node.node_kind == NODE_KIND_VISUAL_REGION,
                collision_relevant=node.collision_relevant,
                interior=_interior_from_node(node),
                volume_m3=node.volume_m3,
                support_plane_z_at_center_m=support_z_at_xy(
                    plane, node.position_m[0], node.position_m[1]
                ),
            )
            for node in nodes
        ]
        relation_result = compute_spatial_relations(
            spatial_objects,
            transform_base_from_world=observation.transform_base_from_world,
            config=cfg.spatial,
        )
        relation_models = [
            SpatialRelationModel(
                subject_id=edge.subject_id,
                predicate=edge.predicate,
                object_id=edge.object_id,
                confidence=float(edge.confidence),
                status=edge.status,
                evidence=dict(edge.evidence),
            )
            for edge in relation_result.relations
        ]
        add_timing("relation_reasoning_s", t_relations)

        # -------------------------------------------------------- metadata/graph
        self._scene_version += 1
        scene_version = int(self._scene_version)
        scene_id = scene_id_override or (
            f"scene-g{int(observation.reset_generation)}-v{scene_version:04d}"
        )
        planning_core_valid = bool(
            plane.valid
            and obstacle_result.valid
            and "robot_exclusion_unavailable" not in obstacle_result.flags
        )
        unknown_obstacles_degraded = bool(obstacle_result.obstacles or unknown_nodes)
        degraded_reasons = sorted(set(degraded_reasons))
        uncertainty_reasons = sorted(
            set(
                uncertainty_reasons
                + (["unknown_obstacles_present"] if unknown_obstacles_degraded else [])
            )
        )
        if not planning_core_valid:
            processing_status = "FAILED"
            scene_quality = "INVALID"
            planning_usable = False
        elif degraded_reasons:
            processing_status = "DEGRADED"
            scene_quality = "DEGRADED"
            planning_usable = True
        elif uncertainty_reasons:
            processing_status = "OK"
            scene_quality = "UNCERTAIN"
            planning_usable = True
        else:
            processing_status = "OK"
            scene_quality = "NOMINAL"
            planning_usable = True
        if not planning_core_valid:
            warnings.append("scene geometry is insufficient for an authoritative planning scene")
        all_warnings = _deduplicate_bounded(warnings, cfg.node.max_warnings)
        metadata = SceneMetadataModel(
            scene_id=scene_id,
            scene_version=scene_version,
            reset_generation=int(observation.reset_generation),
            observation_id=observation.observation_id,
            observation_timestamp_s=float(observation.stamp_sim_s),
            completion_timestamp_s=float(
                time.time() if observation.received_wall_s is None else time.monotonic()
            ),
            observation_age_sim_s=observation.observation_age_sim_s,
            observation_age_wall_s=observation.observation_age_wall_s,
            frame_id=observation.scene_frame,
            robot_base_frame=cfg.coordinates.robot_base_frame,
            scene_freshness=observation.freshness_state,
            planning_usable=planning_usable,
            scene_quality=scene_quality,
            processing_status=processing_status,
            source_mode=observation.source_mode,
            config_hash=cfg.config_hash,
            perception_config_hash=str(
                perception_meta.get(
                    "config_hash", perception_meta.get("perception_config_hash", "")
                )
            ),
            observation_identity_verified=True,
            calibration_verified=True,
            transform_provenance=observation.transform_provenance,
            table_plane=TablePlaneModel(**plane.as_dict()),
            obstacle_discovery_summary=obstacle_result.as_dict(),
            relation_summary=dict(relation_result.summary),
            tracking_summary=tracking_update.as_dict(),
            rejected_detections=rejected_detections,
            stage_timings_s={k: float(v) for k, v in timings.items()},
            warnings=all_warnings,
            known_limitations=list(_KNOWN_LIMITATIONS),
            metadata={
                "flags": sorted(set(flags + sorted({f for node in nodes for f in node.flags}))),
                "degraded_reasons": degraded_reasons,
                "uncertainty_reasons": uncertainty_reasons,
                "unknown_obstacle_count": int(unknown_nodes),
                "rejected_detection_count": len(rejected_detections),
                "tracker_stats": self.tracker.stats(),
                "point_cloud_summaries": point_cloud_summaries,
                "detection_to_persistent_id": detection_to_track,
            },
        )
        graph = SceneGraphModel(
            schema_version=SCHEMA_VERSION,
            scene_id=scene_id,
            metadata=metadata,
            objects=nodes,
            relations=relation_models,
            abstentions=list(relation_result.abstentions),
        )
        collision_payload: dict[str, Any] | None = None
        collision_conversion_error: SceneCollisionConversionError | None = None
        if planning_usable:
            t_collision = time.perf_counter()
            try:
                collision_payload = scene_graph_collision_payload(
                    graph,
                    cfg.collision,
                    expected_scene_version=scene_version,
                    expected_reset_generation=int(observation.reset_generation),
                    expected_observation_id=observation.observation_id,
                    allow_offline_replay=observation.source_mode == "offline_artifact_replay",
                )
            except SceneCollisionConversionError as exc:
                collision_conversion_error = exc
            add_timing("collision_conversion_s", t_collision)
        if collision_conversion_error is not None:
            planning_usable = False
            processing_status = "FAILED"
            scene_quality = "INVALID"
            degraded_reasons.append("collision_conversion_failed")
            warnings.append(f"collision conversion failed: {collision_conversion_error}")
            metadata = metadata.model_copy(
                update={
                    "planning_usable": False,
                    "processing_status": "FAILED",
                    "scene_quality": "INVALID",
                    "warnings": _deduplicate_bounded(warnings, cfg.node.max_warnings),
                    "stage_timings_s": {k: float(v) for k, v in timings.items()},
                    "metadata": {
                        **dict(metadata.metadata),
                        "degraded_reasons": sorted(set(degraded_reasons)),
                        "collision_conversion_failure": str(collision_conversion_error),
                    },
                }
            )
            graph = SceneGraphModel(
                schema_version=SCHEMA_VERSION,
                scene_id=scene_id,
                metadata=metadata,
                objects=nodes,
                relations=relation_models,
                abstentions=list(relation_result.abstentions),
            )
        # Serialization timing (genuine measurement).
        t_serialize = time.perf_counter()
        graph_json = graph.canonical_json(compact=True)
        llm_view = graph.to_llm_view()
        add_timing("serialization_s", t_serialize)
        timings["total_downstream_s"] = float(time.perf_counter() - total_started)
        success = bool(planning_usable and collision_conversion_error is None)
        failure_code = ""
        failure_message = ""
        completion_status = "SUCCESS"
        if collision_conversion_error is not None:
            failure_code = "COLLISION_CONVERSION_FAILED"
            failure_message = str(collision_conversion_error)
            completion_status = "FAILED"
        elif not planning_core_valid:
            failure_code = "UNSAFE_OR_INSUFFICIENT_SCENE"
            failure_message = (
                f"scene core geometry is not planning usable: obstacle_status="
                f"{obstacle_result.status}, flags={obstacle_result.flags}"
            )
            completion_status = "FAILED"
        self._last_graph = graph
        self._stats["processed_updates"] += 1
        if not success:
            self._stats["failed_updates"] += 1
        return SceneUpdateOutcome(
            success=success,
            completion_status=completion_status,
            processing_status=processing_status,
            failure_code=failure_code,
            failure_message=failure_message,
            graph=graph,
            collision_payload=collision_payload,
            graph_json=graph_json,
            llm_view=llm_view,
            rejected_detections=rejected_detections,
            stage_timings_s={k: float(v) for k, v in timings.items()},
            warnings=list(graph.metadata.warnings),
            point_cloud_summaries=point_cloud_summaries,
            selected_point_clouds=selected_point_clouds,
            unknown_obstacle_estimate=obstacle_result.as_dict(),
            tracking_result=tracking_update.as_dict(),
            relation_result=relation_result.as_dict(),
            table_plane=plane.as_dict(),
            metadata={
                "detection_to_persistent_id": detection_to_track,
                "degraded_reasons": degraded_reasons,
                "flags": sorted(set(flags + sorted({f for node in nodes for f in node.flags}))),
            },
        )

    def _build_node(
        self,
        *,
        track: TrackState,
        observation: SceneObservationInput,
        plane: PlaneEstimate,
        cfg: SceneConfig,
        detection_to_track: dict[str, str],
    ) -> ObjectNodeModel:
        payload = track.observation.payload
        geometry: ObjectGeometry = copy.deepcopy(payload["geometry"])
        is_visual = bool(payload.get("is_visual_region", False))
        is_unknown = bool(track.observation.is_unknown_obstacle)
        node_kind = (
            NODE_KIND_VISUAL_REGION
            if is_visual
            else (NODE_KIND_UNKNOWN_OBSTACLE if is_unknown else NODE_KIND_SEMANTIC)
        )
        center = np.asarray(track.observation.center_xyz, dtype=float)
        dx = float(center[0] - geometry.center_xyz[0])
        dy = float(center[1] - geometry.center_xyz[1])
        footprint_center = (
            float(geometry.footprint_center_xy[0] + dx),
            float(geometry.footprint_center_xy[1] + dy),
        )
        footprint_yaw = float(track.observation.footprint_yaw_rad)
        footprint_length = float(track.observation.footprint_length_m)
        footprint_width = float(track.observation.footprint_width_m)
        support_reference = str(payload.get("support_reference_temp", "table"))
        if support_reference.startswith("candidate:"):
            temp_detection_id = support_reference.split(":", 1)[1]
            mapped = detection_to_track.get(temp_detection_id)
            if mapped is None or mapped == track.persistent_id:
                support_reference = "table"
            else:
                support_reference = mapped
        if track.tracking_state in (OCCLUDED, LOST) or track.visibility_state == OCCLUDED:
            support_reference = support_reference if support_reference else "unknown"
        growth = max(
            0.0,
            float(track.position_uncertainty_scalar_m)
            - float(track.observation.position_uncertainty_scalar_m),
        )
        dim_growth = max(
            0.0,
            float(track.dimension_uncertainty_scalar_m)
            - float(track.observation.dimension_uncertainty_scalar_m),
        )
        pos_unc = [float(v) + growth for v in track.observation.position_uncertainty_m]
        dim_unc = [float(v) + 0.25 * dim_growth for v in track.observation.dimension_uncertainty_m]
        partial = bool(
            geometry.partial_observation
            or track.observation.partial_observation
            or track.visibility_state != VISIBLE
        )
        flags = sorted(
            set(
                list(geometry.flags)
                + list(payload.get("candidate_flags", []))
                + list(track.observation.flags)
            )
        )
        if track.tracking_state == TENTATIVE:
            flags.append("tracking_tentative")
        if track.visibility_state == OCCLUDED:
            flags.append("temporarily_unobserved")
        if track.tracking_state == LOST:
            flags.append("track_lost_estimate")
        if track.reappearance_count > 0:
            flags.append("track_reappeared")
        if track.motion_surface_shift_flag:
            flags.append("apparent_surface_shift_damped")
        velocity = np.asarray(track.velocity_m_s, dtype=float)
        if float(np.linalg.norm(velocity)) > 1e-4:
            flags.append("object_motion_confirmed")
        else:
            flags.append("motion_stationary_or_unresolved")
        flags = sorted(set(flags))
        geometry_quality = float(geometry.geometry_quality)
        if track.visibility_state == OCCLUDED:
            geometry_quality *= 0.85
        geometry_quality = float(max(0.0, min(1.0, geometry_quality)))
        semantic_confidence = float(track.observation.semantic_confidence)
        if is_unknown:
            identity_confidence = float(
                max(0.0, min(1.0, 0.5 * geometry_quality + (0.1 if track.hits >= 2 else 0.0)))
            )
        else:
            color_component = (
                0.35
                if track.observation.color_unknown
                else 0.15 + 0.85 * float(track.observation.color_confidence) * 0.5
            )
            identity_confidence = (
                0.40 * semantic_confidence
                + 0.35 * geometry_quality
                + 0.15 * min(1.0, color_component)
                + 0.10 * min(1.0, track.hits / max(1, int(cfg.tracking.confirm_hits)))
            )
            if payload.get("semantic_ambiguous"):
                identity_confidence *= 0.75
            if partial:
                identity_confidence *= 0.85
            identity_confidence = float(max(0.0, min(1.0, identity_confidence)))
        support_z = support_z_at_xy(plane, float(center[0]), float(center[1]))
        support_surface = support_reference or "unknown"
        if support_surface.startswith("candidate:"):
            support_surface = "unknown"
        tracking_state = track.tracking_state
        visibility_state = track.visibility_state
        parity_node = ObjectNodeModel(
            object_id=track.persistent_id,
            label=track.observation.label,
            aliases=sorted(set(track.aliases) | set(payload.get("aliases", []))),
            node_kind=node_kind,
            is_unknown_obstacle=is_unknown,
            position_m=[float(v) for v in track.observation.center_xyz],
            size_m=[float(v) for v in track.observation.size_xyz],
            frame_id=observation.scene_frame,
            shape=geometry.shape,
            footprint_center_xy=[float(footprint_center[0]), float(footprint_center[1])],
            footprint_yaw_rad=float(footprint_yaw),
            footprint_length_m=float(footprint_length),
            footprint_width_m=float(footprint_width),
            geometry_valid=True,
            geometry_quality=geometry_quality,
            position_uncertainty_m=pos_unc,
            dimension_uncertainty_m=dim_unc,
            partial_observation=partial,
            occlusion_boundary_fraction=float(geometry.occlusion_boundary_fraction),
            visibility_state=visibility_state,
            tracking_state=tracking_state,
            support_surface=support_surface,
            point_count=int(geometry.point_count),
            point_cloud_summary=dict(geometry.point_cloud_summary),
        )
        manipulation_ok, eligibility_reasons = assess_manipulation_eligibility(
            parity_node,
            geometry,
            cfg,
            point_count=int(geometry.point_count),
            point_cloud_summary=dict(geometry.point_cloud_summary),
        )
        manipulation_eligible = bool(
            manipulation_ok
            and node_kind == NODE_KIND_SEMANTIC
            and not partial
            and visibility_state == "VISIBLE"
            and tracking_state in ("TENTATIVE", "CONFIRMED")
            and support_surface != "unknown"
            and geometry_quality >= float(cfg.geometry.manipulation_quality_min)
            and max(dim_unc) <= float(cfg.geometry.manipulation_uncertainty_max_m)
        )
        if (
            node_kind == NODE_KIND_SEMANTIC
            and geometry_quality >= float(cfg.geometry.manipulation_quality_min)
            and max(dim_unc) <= float(cfg.geometry.manipulation_uncertainty_max_m)
            and not partial
            and support_surface != "unknown"
            and not manipulation_eligible
            and not eligibility_reasons
        ):
            eligibility_reasons = sorted(
                set(eligibility_reasons)
                | {
                    reason
                    for reason, active in (
                        ("NOT_VISIBLE", visibility_state != "VISIBLE"),
                        (
                            "TRACKING_UNSTABLE",
                            tracking_state not in ("TENTATIVE", "CONFIRMED"),
                        ),
                    )
                    if active
                }
            )
        collision_relevant = bool(geometry.valid and node_kind != NODE_KIND_VISUAL_REGION)
        measured = dict(geometry.measured_quantities)
        measured.update(
            {
                "top_height_above_support_m": float(geometry.top_height_above_support_m),
                "bottom_height_above_support_m": float(geometry.bottom_height_above_support_m),
                "measured_lowest_height_m": float(geometry.measured_lowest_height_m),
                "occlusion_boundary_fraction": float(geometry.occlusion_boundary_fraction),
                "tracking_hits": int(track.hits),
                "reappearance_count": int(track.reappearance_count),
                "last_seen_timestamp_s": float(track.last_seen_timestamp_s),
            }
        )
        inferred = dict(geometry.inferred_quantities)
        inferred.update(
            {
                "support_surface": support_surface,
                "velocity_m_s": [float(v) for v in velocity],
                "motion_surface_shift_damped": bool(track.motion_surface_shift_flag),
            }
        )
        source_observation_id = str(payload.get("observation_id", observation.observation_id))
        timestamp_s = float(payload.get("timestamp_s", track.last_seen_timestamp_s))
        return ObjectNodeModel(
            object_id=track.persistent_id,
            frame_local_detection_ids=list(payload.get("detection_ids", [])),
            label=track.observation.label,
            aliases=sorted(set(track.aliases) | set(payload.get("aliases", []))),
            color=track.observation.color,
            color_confidence=float(track.observation.color_confidence),
            color_unknown=bool(track.observation.color_unknown),
            color_ambiguous=bool(payload.get("color_ambiguous", False)),
            node_kind=node_kind,
            is_unknown_obstacle=is_unknown,
            position_m=[float(v) for v in track.observation.center_xyz],
            orientation_xyzw=[float(v) for v in track.observation.orientation_xyzw],
            frame_id=observation.scene_frame,
            yaw_rad=float(track.observation.yaw_rad),
            yaw_observable=bool(track.observation.yaw_observable),
            yaw_period_rad=float(track.observation.yaw_period_rad),
            size_m=[float(v) for v in track.observation.size_xyz],
            shape=geometry.shape,
            footprint_center_xy=[float(footprint_center[0]), float(footprint_center[1])],
            footprint_yaw_rad=float(footprint_yaw),
            footprint_length_m=float(footprint_length),
            footprint_width_m=float(footprint_width),
            footprint_area_m2=float(geometry.footprint_area_m2),
            volume_m3=float(geometry.volume_m3),
            geometry_valid=True,
            geometry_quality=geometry_quality,
            geometry_rejection_reasons=[],
            flags=flags,
            semantic_confidence=semantic_confidence,
            identity_confidence=identity_confidence,
            position_uncertainty_m=pos_unc,
            dimension_uncertainty_m=dim_unc,
            partial_observation=partial,
            occlusion_boundary_fraction=float(geometry.occlusion_boundary_fraction),
            visibility_state=visibility_state,
            tracking_state=tracking_state,
            persistent_id=track.persistent_id,
            source_observation_id=source_observation_id,
            timestamp_s=timestamp_s,
            last_seen_timestamp_s=float(track.last_seen_timestamp_s),
            highest_measurement_timestamp_s=float(track.last_seen_timestamp_s),
            support_surface=support_surface,
            support_height_m=float(geometry.height_m),
            candidate_graspable_width_m=float(geometry.candidate_graspable_width_m),
            manipulation_eligible=manipulation_eligible,
            manipulation_ineligibility_reasons=(
                [] if manipulation_eligible else sorted(set(eligibility_reasons))
            ),
            collision_relevant=collision_relevant,
            interior=_interior_model(geometry.interior),
            measured_quantities=measured,
            inferred_quantities=inferred,
            point_cloud_sample_m=list(payload.get("point_cloud_sample_m", []) or []),
            point_count=int(geometry.point_count),
            point_cloud_summary=dict(geometry.point_cloud_summary),
            metadata={
                "support_plane_z_at_center_m": float(support_z),
                "semantic_ambiguous": bool(payload.get("semantic_ambiguous", False)),
                "matched_queries": list(payload.get("matched_queries", [])),
                "mask_area_px": int(payload.get("mask_area_px", 0)),
                "mask_quality": float(payload.get("mask_quality", 0.0)),
                "tracking_hits": int(track.hits),
                "reappearance_count": int(track.reappearance_count),
                "velocity_m_s": [float(v) for v in velocity],
                "tracking_reset_generation": int(track.reset_generation),
                "candidate_flags": list(payload.get("candidate_flags", [])),
            },
        )


def _deduplicate_bounded(warnings: list[str], limit: int) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for warning in warnings:
        text = str(warning)
        if not text or text in seen:
            continue
        seen.add(text)
        ordered.append(text)
        if len(ordered) >= int(limit):
            break
    return ordered
