"""Geometric parallel-jaw grasp synthesis, scoring and filtering."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .eligibility import eligibility_for_manipulation
from .pose_utils import (
    footprint_separation_distance,
    node_bottom_z,
    node_footprint_center,
    node_footprint_dimensions,
    node_footprint_yaw,
    node_top_z,
    pose_from_components,
    project_footprint_extent_along,
    side_rotation,
    top_down_rotation,
)
from .types import GraspCandidateModel, OutcomeCode

GRASP_RECOMMENDED_POINT_STRIDE = 1


@dataclass
class GraspGenerationResult:
    success: bool
    outcome: OutcomeCode
    message: str
    candidates: list[GraspCandidateModel] = field(default_factory=list)
    rejected_candidates: list[GraspCandidateModel] = field(default_factory=list)
    failure_reasons: list[str] = field(default_factory=list)
    stage_timings_s: dict[str, float] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    geometry_evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def feasible_candidates(self) -> list[GraspCandidateModel]:
        return [c for c in self.candidates if c.feasible]

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "outcome": self.outcome.value,
            "message": self.message,
            "candidate_count": len(self.candidates),
            "rejected_candidate_count": len(self.rejected_candidates),
            "failure_reasons": list(self.failure_reasons),
            "stage_timings_s": {k: float(v) for k, v in self.stage_timings_s.items()},
            "stats": dict(self.stats),
            "geometry_evidence": dict(self.geometry_evidence),
        }


class GraspCandidateValidator(Protocol):
    """Planning/IK/collision validator injected by the motion backend."""

    def validate_grasp_candidate(
        self,
        candidate: GraspCandidateModel,
        *,
        node: Any,
        scene_version: int,
        timeout_s: float,
    ) -> dict[str, Any]: ...


def _sample_points_from_node(node: Any, shape: str) -> tuple[np.ndarray, str]:
    raw = getattr(node, "point_cloud_sample_m", None) or []
    try:
        points = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        points = np.zeros((0, 3), dtype=float)
    if points.ndim == 2 and points.shape[1] == 3 and len(points) >= 6:
        finite = points[np.isfinite(points).all(axis=1)]
        if len(finite) >= 6:
            return finite, "perceived_instance_point_cloud_sample"
    # Deterministic geometry surface prior. This is explicitly NOT perceived
    # point-cloud evidence and is surfaced as such in candidate evidence.
    center = np.asarray([float(v) for v in node.position_m], dtype=float)
    length, width = node_footprint_dimensions(node)
    height = float(node.size_m[2])
    yaw = node_footprint_yaw(node)
    local = []
    if shape in ("cylinder", "cup", "sphere"):
        radius = 0.5 * max(length, width)
        z_half = 0.5 * height
        for angle in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
            for zf in (-0.45, 0.0, 0.45):
                local.append([radius * math.cos(angle), radius * math.sin(angle), zf * height])
        for rf in (0.0, 0.5, 0.9):
            for angle in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False):
                local.append(
                    [
                        rf * radius * math.cos(angle),
                        rf * radius * math.sin(angle),
                        z_half,
                    ]
                )
    else:
        hl, hw, hz = 0.5 * length, 0.5 * width, 0.5 * height
        for t in np.linspace(-1.0, 1.0, 6):
            for sx, sy, sz in (
                (hl, t * hw, hz),
                (-hl, t * hw, hz),
                (t * hl, hw, hz),
                (t * hl, -hw, hz),
            ):
                local.append([sx, sy, sz])
            for sx, sy in ((hl, hw), (-hl, hw), (hl, -hw), (-hl, -hw)):
                local.append([sx, sy, -t * hz])
    local_array = np.asarray(local, dtype=float)
    c, s = math.cos(yaw), math.sin(yaw)
    world = np.column_stack(
        [
            c * local_array[:, 0] - s * local_array[:, 1] + center[0],
            s * local_array[:, 0] + c * local_array[:, 1] + center[1],
            center[2] + local_array[:, 2],
        ]
    )
    return world, "geometry_surface_prior_not_point_cloud"


def _estimate_normals(points: np.ndarray, *, k: int = 8) -> np.ndarray:
    if len(points) < 4:
        return np.zeros((len(points), 3), dtype=float)
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(points)
        kk = min(max(3, k), len(points))
        _, indices = tree.query(points, k=kk)
        if indices.ndim == 1:
            indices = indices[:, None]
        normals = np.zeros((len(points), 3), dtype=float)
        for index in range(len(points)):
            neighbors = points[np.asarray(indices[index], dtype=int)]
            centered = neighbors - neighbors.mean(axis=0)
            covariance = centered.T @ centered
            values, vectors = np.linalg.eigh(covariance)
            normal = vectors[:, int(np.argmin(values))]
            norm = float(np.linalg.norm(normal))
            if norm > 1e-12:
                normals[index] = normal / norm
        return normals
    except Exception:  # noqa: BLE001
        return np.zeros((len(points), 3), dtype=float)


def _surface_alignment_evidence(
    points: np.ndarray,
    normals: np.ndarray,
    *,
    closing_axis_xy: np.ndarray,
    center_xyz: np.ndarray,
    threshold: float,
    top_down: bool,
) -> dict[str, Any]:
    if len(points) == 0 or not np.any(np.abs(normals).max(axis=1) > 1e-6):
        return {
            "score": 0.55,
            "source": "shape_prior_without_surface_normals",
            "normal_fraction": 0.0,
            "side_balance": 0.0,
        }
    axis = np.array([float(closing_axis_xy[0]), float(closing_axis_xy[1]), 0.0], dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12:
        return {
            "score": 0.0,
            "source": "invalid_axis",
            "normal_fraction": 0.0,
            "side_balance": 0.0,
        }
    axis = axis / norm
    horizontal_normals = np.abs(normals[:, 2]) <= 0.75
    if not np.any(horizontal_normals):
        return {
            "score": 0.40,
            "source": "points_lack_horizontal_surface_normals",
            "normal_fraction": 0.0,
            "side_balance": 0.0,
            "horizontal_normal_count": 0,
        }
    alignment = np.abs(normals @ axis)
    aligned = horizontal_normals & (alignment >= float(threshold))
    normal_fraction = float(aligned.sum() / max(1, int(horizontal_normals.sum())))
    projections = (points - center_xyz) @ axis
    pos = int((projections > 0.002).sum())
    neg = int((projections < -0.002).sum())
    side_balance = float(min(pos, neg) / max(1, max(pos, neg))) if max(pos, neg) > 0 else 0.0
    score = float(max(0.0, min(1.0, 0.7 * normal_fraction + 0.3 * side_balance)))
    return {
        "score": score,
        "source": "perceived_point_cloud_normals_heuristic",
        "normal_fraction": float(normal_fraction),
        "side_balance": float(side_balance),
        "aligned_normal_count": int(aligned.sum()),
        "horizontal_normal_count": int(horizontal_normals.sum()),
        "positive_side_points": pos,
        "negative_side_points": neg,
        "top_down": bool(top_down),
        "certified_force_closure": False,
    }


def _other_objects(graph: Any, exclude_id: str) -> list[Any]:
    objects = []
    for node in getattr(graph, "objects", []) or []:
        if str(node.object_id) == str(exclude_id):
            continue
        if str(getattr(node, "node_kind", "")) == "visual_region":
            continue
        try:
            if float(node.size_m[0]) <= 0.0 or float(node.size_m[1]) <= 0.0:
                continue
        except Exception:  # noqa: BLE001
            continue
        objects.append(node)
    return objects


def _clearance_to_neighbors(
    graph: Any,
    node: Any,
    *,
    grasp_xy: tuple[float, float],
    opening_m: float,
    tool_half_extent_m: float,
) -> tuple[float, str]:
    length, width = node_footprint_dimensions(node)
    yaw = node_footprint_yaw(node)
    min_clearance = float("inf")
    nearest_id = ""
    tool_half = 0.5 * float(opening_m) + float(tool_half_extent_m)
    for other in _other_objects(graph, str(node.object_id)):
        other_length, other_width = node_footprint_dimensions(other)
        other_center = node_footprint_center(other)
        other_yaw = node_footprint_yaw(other)
        # Distance between grasp tool center and neighbor footprint boundary.
        separation = footprint_separation_distance(
            grasp_xy,
            yaw,
            2.0 * tool_half,
            2.0 * tool_half,
            other_center,
            other_yaw,
            other_length,
            other_width,
        )
        clearance = float(separation)
        if clearance < min_clearance:
            min_clearance = clearance
            nearest_id = str(other.object_id)
    if not math.isfinite(min_clearance):
        min_clearance = 0.25
    return max(0.0, min_clearance), nearest_id


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, float(value))))


def _score_candidate(
    *,
    node: Any,
    config: Any,
    candidate_width_m: float,
    opening_inner_gap_m: float,
    centrality_offset_m: float,
    surface_score: float,
    approach_score: float,
    neighbor_clearance_m: float,
    support_clearance_m: float,
    validation: dict[str, Any] | None = None,
) -> tuple[float, dict[str, float]]:
    grasp_cfg = config.grasp
    gripper_cfg = config.gripper
    max_width = float(gripper_cfg.max_graspable_width_m)
    width_fit = _clamp01(
        1.0 - max(0.0, candidate_width_m - 0.65 * max_width) / max(0.35 * max_width, 1e-6)
    )
    side_clearance = 0.5 * (float(opening_inner_gap_m) - float(candidate_width_m))
    min_clearance = float(gripper_cfg.min_approach_side_clearance_m)
    opening_margin = _clamp01(
        (side_clearance - min_clearance)
        / max(float(gripper_cfg.approach_side_clearance_m) - min_clearance, 1e-6)
    )
    _, width_dim = node_footprint_dimensions(node)
    centrality = _clamp01(1.0 - float(centrality_offset_m) / max(0.25 * float(width_dim), 0.005))
    geometry_quality = float(getattr(node, "geometry_quality", 0.0) or 0.0)
    pos_unc = max(float(v) for v in getattr(node, "position_uncertainty_m", (0.0,)))
    dim_unc = max(float(v) for v in getattr(node, "dimension_uncertainty_m", (0.0,)))
    uncertainty_scale = max(
        float(grasp_cfg.max_position_uncertainty_m),
        float(grasp_cfg.max_dimension_uncertainty_m),
        1e-6,
    )
    geometry_confidence = _clamp01(
        geometry_quality * (1.0 - 0.35 * min(1.0, max(pos_unc, dim_unc) / uncertainty_scale))
    )
    pose_uncertainty = _clamp01(1.0 - max(pos_unc, dim_unc) / uncertainty_scale)
    neighbor_clearance = _clamp01(
        float(neighbor_clearance_m) / max(float(grasp_cfg.neighbor_clearance_target_m), 1e-6)
    )
    support_clearance = _clamp01(
        float(support_clearance_m) / max(3.0 * float(grasp_cfg.min_pad_support_clearance_m), 1e-6)
    )
    terms: dict[str, float] = {
        "width_fit": width_fit,
        "opening_margin": opening_margin,
        "centrality": centrality,
        "surface_alignment": _clamp01(surface_score),
        "approach": _clamp01(approach_score),
        "geometry_confidence": geometry_confidence,
        "pose_uncertainty": pose_uncertainty,
        "neighbor_clearance": neighbor_clearance,
        "support_clearance": support_clearance,
    }
    if validation is not None:
        terms["ik_reachability"] = _clamp01(float(validation.get("ik_reachability", 0.0)))
        terms["collision_feasibility"] = _clamp01(
            float(validation.get("collision_feasibility", 0.0))
        )
    weights = dict(grasp_cfg.scoring_weights)
    active_weight = sum(weights.get(name, 0.0) for name in terms)
    if active_weight <= 1e-9:
        return 0.0, terms
    score = sum(terms[name] * weights.get(name, 0.0) for name in terms) / active_weight
    return float(max(0.0, min(1.0, score))), terms


def generate_grasp_candidates(
    node: Any,
    graph: Any,
    config: Any,
    *,
    validator: GraspCandidateValidator | None = None,
    scene_version: int = 0,
    timeout_s: float | None = None,
    max_candidates: int | None = None,
) -> GraspGenerationResult:
    """Generate, score and optionally plan-filter parallel-jaw grasp candidates."""

    started = time.perf_counter()
    timings: dict[str, float] = {}
    if node is None:
        return GraspGenerationResult(
            success=False,
            outcome=OutcomeCode.OBJECT_NOT_FOUND,
            message="target object not present in the current scene graph",
            failure_reasons=["OBJECT_NOT_FOUND"],
            stage_timings_s={"total_s": time.perf_counter() - started},
        )
    eligible, eligibility_reasons = eligibility_for_manipulation(node, config)
    if not eligible:
        return GraspGenerationResult(
            success=False,
            outcome=OutcomeCode.INSUFFICIENT_GEOMETRY,
            message="object geometry is not manipulation-eligible: "
            + ", ".join(eligibility_reasons),
            failure_reasons=eligibility_reasons,
            stage_timings_s={"total_s": time.perf_counter() - started},
            geometry_evidence={
                "eligibility_reasons": eligibility_reasons,
                "point_count": int(getattr(node, "point_count", 0) or 0),
            },
        )
    shape = str(node.shape).lower()
    length, width = node_footprint_dimensions(node)
    center_xy = node_footprint_center(node)
    footprint_yaw = node_footprint_yaw(node)
    center_xy_arr = np.asarray(
        [float(node.position_m[0]), float(node.position_m[1]), float(node.position_m[2])],
        dtype=float,
    )
    height = float(node.size_m[2])
    top_z = node_top_z(node)
    bottom_z = node_bottom_z(node)
    gripper_cfg = config.gripper
    grasp_cfg = config.grasp
    max_graspable = float(gripper_cfg.max_graspable_width_m)
    closed_gap = float(gripper_cfg.closed_pad_gap_m)
    max_gap = float(gripper_cfg.max_width_m) + closed_gap
    min_side_clearance = float(gripper_cfg.min_approach_side_clearance_m)
    approach_side_clearance = float(gripper_cfg.approach_side_clearance_m)
    points, points_source = _sample_points_from_node(node, shape)
    normals = _estimate_normals(points)
    dim_unc = max(float(v) for v in getattr(node, "dimension_uncertainty_m", (0.0,)))
    geometry_evidence = {
        "shape": shape,
        "label": str(node.label),
        "footprint_length_m": float(length),
        "footprint_width_m": float(width),
        "height_m": float(height),
        "footprint_center_xy": [float(center_xy[0]), float(center_xy[1])],
        "footprint_yaw_rad": float(footprint_yaw),
        "point_sample_source": points_source,
        "point_sample_count": int(len(points)),
        "max_position_uncertainty_m": max(
            float(v) for v in getattr(node, "position_uncertainty_m", (0.0,))
        ),
        "max_dimension_uncertainty_m": float(dim_unc),
        "geometry_quality": float(node.geometry_quality),
        "yaw_observable": bool(getattr(node, "yaw_observable", False)),
        "force_closure_certified": False,
    }

    # Build candidate geometric configurations first (without IK/collision).
    specs: list[dict[str, Any]] = []
    desired_depth = min(
        float(grasp_cfg.top_down_depth_below_top_m),
        float(grasp_cfg.max_depth_fraction_of_height) * height,
    )
    # Never trade away the configured finger-pad/support clearance when
    # choosing a deeper grasp; tall objects can safely grip lower (reducing
    # gravitational slip torque) while short ones stay near the pad limit.
    max_safe_depth = max(
        0.0,
        height
        - float(gripper_cfg.finger_pad_vertical_half_extent_m)
        - float(grasp_cfg.min_pad_support_clearance_m)
        - 0.0005,
    )
    depth = min(desired_depth, max_safe_depth)
    min_grasp_z = (
        bottom_z
        + float(gripper_cfg.finger_pad_vertical_half_extent_m)
        + float(grasp_cfg.min_pad_support_clearance_m)
    )
    top_down_grasp_z = max(min_grasp_z, top_z - depth)

    def add_top_down(family: str, yaw: float, extent: float, *, note: str = "") -> None:
        specs.append(
            {
                "family": family,
                "top_down": True,
                "grasp_xy": center_xy,
                "grasp_z": top_down_grasp_z,
                "closing_yaw_rad": float(yaw),
                "extent_m": float(extent),
                "approach_dir": (0.0, 0.0, -1.0),
                "standoff_m": float(grasp_cfg.pre_grasp_standoff_m),
                "centrality_offset": 0.0,
                "note": note,
            }
        )

    if shape == "box":
        aspect = max(length, width) / max(min(length, width), 1e-9)
        if aspect >= 1.35:
            # Close across the narrower width axis (perpendicular to footprint yaw).
            for flip in (0.0, math.pi):
                add_top_down(
                    "top_down_box_width",
                    footprint_yaw + 0.5 * math.pi + flip,
                    width,
                    note="preferred narrow-axis grip",
                )
            if length <= max_graspable + 1e-9:
                for flip in (0.0, math.pi):
                    add_top_down(
                        "top_down_box_length",
                        footprint_yaw + flip,
                        length,
                        note="long-axis grip",
                    )
        else:
            for offset in grasp_cfg.top_down_yaw_offsets_rad:
                add_top_down(
                    "top_down_square",
                    footprint_yaw + float(offset),
                    max(length, width),
                    note="square-footprint symmetry-aware orientation",
                )
    elif shape in ("cylinder", "cup"):
        base_yaw = footprint_yaw if bool(getattr(node, "yaw_observable", False)) else 0.0
        for offset in grasp_cfg.symmetric_yaw_offsets_rad:
            add_top_down(
                "top_down_cylinder",
                base_yaw + float(offset),
                max(length, width),
                note="rotationally symmetric yaw alternatives",
            )
    elif shape == "sphere":
        for offset in grasp_cfg.symmetric_yaw_offsets_rad:
            add_top_down(
                "top_down_sphere",
                float(offset),
                float(node.size_m[2]),
                note="sphere symmetry yaw alternatives",
            )
    elif shape == "elongated":
        for flip in (0.0, math.pi):
            add_top_down(
                "top_down_elongated",
                footprint_yaw + 0.5 * math.pi + flip,
                width,
                note="cross-body grip across capsule width",
            )

    if grasp_cfg.side_grasp_enabled and shape in ("cylinder", "cube", "box", "cup"):
        radial_xy = np.array([float(center_xy[0]), float(center_xy[1])], dtype=float)
        radial_norm = float(np.linalg.norm(radial_xy))
        if radial_norm > 0.05 and radial_norm < 1.2:
            approach_xy = radial_xy / radial_norm
            rotation = side_rotation(approach_xy)
            closing_axis_xy = rotation[:, 1][:2]
            extent = project_footprint_extent_along(length, width, footprint_yaw, closing_axis_xy)
            side_z = bottom_z + float(grasp_cfg.side_height_fraction) * height
            pad_vertical_half = float(gripper_cfg.finger_pad_half_width_m)
            support_clearance = side_z - pad_vertical_half - bottom_z
            if (
                side_z - pad_vertical_half >= bottom_z
                and side_z + pad_vertical_half <= top_z + 0.001
                and support_clearance >= float(grasp_cfg.min_pad_support_clearance_m)
            ):
                specs.append(
                    {
                        "family": "side_cylinder" if shape in ("cylinder", "cup") else "side_box",
                        "top_down": False,
                        "grasp_xy": center_xy,
                        "grasp_z": float(side_z),
                        "closing_yaw_rad": float(
                            math.atan2(closing_axis_xy[1], closing_axis_xy[0])
                        ),
                        "extent_m": float(extent),
                        "approach_dir": (
                            float(approach_xy[0]),
                            float(approach_xy[1]),
                            0.0,
                        ),
                        "standoff_m": float(grasp_cfg.side_pre_standoff_m),
                        "centrality_offset": 0.0,
                        "note": "radial side approach; filtered by IK and collision checks",
                    }
                )
    timings["candidate_generation_s"] = time.perf_counter() - started

    scored_pre: list[tuple[GraspCandidateModel, dict[str, Any]]] = []
    rejected_pre: list[GraspCandidateModel] = []
    limit = int(max_candidates or grasp_cfg.max_candidates)
    for spec_index, spec in enumerate(specs):
        reasons: list[str] = []
        extent = float(spec["extent_m"])
        if extent > max_graspable + 1e-9:
            reasons.append("OBJECT_EXCEEDS_GRIPPER_OPENING")
        if extent < float(gripper_cfg.min_grasp_width_m):
            reasons.append("OBJECT_NARROWER_THAN_GRASP_RANGE")
        if not math.isfinite(extent) or extent <= 0.0:
            reasons.append("INVALID_GRASP_WIDTH")
        desired_inner_gap = min(max_gap, extent + 2.0 * approach_side_clearance)
        inner_gap = max(extent + closed_gap + 0.003, desired_inner_gap)
        inner_gap = min(inner_gap, max_gap)
        side_clearance = 0.5 * (inner_gap - extent)
        if side_clearance < min_side_clearance - 1e-9:
            reasons.append("INSUFFICIENT_OPENING_CLEARANCE")
        opening_command = max(
            float(gripper_cfg.close_position_m) + 0.001,
            min(float(gripper_cfg.open_width_m), inner_gap - closed_gap),
        )
        if opening_command >= max_gap - closed_gap - 1e-9 and side_clearance < min_side_clearance:
            reasons.append("OPENING_LIMIT_REACHED")
        grasp_xy = spec["grasp_xy"]
        grasp_z = float(spec["grasp_z"])
        if spec["top_down"]:
            pad_bottom = grasp_z - float(gripper_cfg.finger_pad_vertical_half_extent_m)
            support_clearance = pad_bottom - bottom_z
            if support_clearance < float(grasp_cfg.min_pad_support_clearance_m) - 1e-9:
                reasons.append("SUPPORT_SURFACE_CLEARANCE")
        else:
            pad_bottom = grasp_z - float(gripper_cfg.finger_pad_half_width_m)
            support_clearance = pad_bottom - bottom_z
            if support_clearance < float(grasp_cfg.min_pad_support_clearance_m) - 1e-9:
                reasons.append("SUPPORT_SURFACE_CLEARANCE")
        if spec["top_down"]:
            rotation_matrix = top_down_rotation(spec["closing_yaw_rad"])
            approach_dir = np.asarray(spec["approach_dir"], dtype=float)
        else:
            approach_dir = np.asarray(spec["approach_dir"], dtype=float)
        grasp_position = np.array([float(grasp_xy[0]), float(grasp_xy[1]), grasp_z], dtype=float)
        standoff = float(spec["standoff_m"])
        pregrasp_position = grasp_position - approach_dir * standoff
        retreat_distance = max(float(grasp_cfg.min_lift_clearance_m), 0.06)
        retreat_position = grasp_position - approach_dir * retreat_distance
        grasp_pose = pose_from_components(grasp_position, rotation_matrix, frame_id="world")
        pregrasp_pose = pose_from_components(pregrasp_position, rotation_matrix, frame_id="world")
        retreat_pose = pose_from_components(retreat_position, rotation_matrix, frame_id="world")
        closing_axis_xy = rotation_matrix[:, 1][:2]
        surface = _surface_alignment_evidence(
            points,
            normals,
            closing_axis_xy=closing_axis_xy,
            center_xyz=center_xy_arr,
            threshold=float(grasp_cfg.normal_alignment_threshold),
            top_down=bool(spec["top_down"]),
        )
        neighbor_clearance, nearest_neighbor = _clearance_to_neighbors(
            graph,
            node,
            grasp_xy=(float(grasp_xy[0]), float(grasp_xy[1])),
            opening_m=float(opening_command),
            tool_half_extent_m=float(gripper_cfg.finger_tool_envelope_half_extent_m),
        )
        if neighbor_clearance <= float(grasp_cfg.min_clearance_margin_m):
            reasons.append("INSUFFICIENT_NEIGHBOR_CLEARANCE")
        score, terms = _score_candidate(
            node=node,
            config=config,
            candidate_width_m=float(extent),
            opening_inner_gap_m=float(inner_gap),
            centrality_offset_m=float(spec["centrality_offset"]),
            surface_score=float(surface["score"]),
            approach_score=(
                float(grasp_cfg.top_down_preference)
                if spec["top_down"]
                else float(grasp_cfg.side_preference)
            ),
            neighbor_clearance_m=float(neighbor_clearance),
            support_clearance_m=float(support_clearance),
            validation=None,
        )
        scores = _clamp01(score)
        candidate = GraspCandidateModel(
            candidate_id=f"{shape}_{spec['family']}_{spec_index:02d}",
            family=str(spec["family"]),
            shape=shape,
            grasp_pose=grasp_pose,
            pregrasp_pose=pregrasp_pose,
            retreat_pose=retreat_pose,
            approach_direction=[float(v) for v in approach_dir],
            opening_m=float(opening_command),
            predicted_width_m=float(extent),
            score=float(scores),
            feasible=not reasons,
            rejection_reasons=sorted(set(reasons)),
            score_terms={k: round(float(v), 6) for k, v in terms.items()},
            geometry_evidence={
                "support_clearance_m": float(support_clearance),
                "neighbor_clearance_m": float(neighbor_clearance),
                "nearest_neighbor_id": nearest_neighbor,
                "side_clearance_m": float(side_clearance),
                "point_sample_source": points_source,
                "surface_alignment": surface,
                "note": str(spec.get("note", "")),
                "centrality_offset_m": float(spec["centrality_offset"]),
                "force_closure_certified": False,
            },
            planning_evidence={
                "ik_evaluated": False,
                "collision_evaluated": False,
                "approach_evaluated": False,
            },
            force_closure_certified=False,
        )
        if candidate.feasible:
            scored_pre.append((candidate, {"extent": float(extent)}))
        else:
            rejected_pre.append(candidate)

    # Deterministic ordering before planning validation.
    scored_pre.sort(key=lambda item: (-item[0].score, item[0].candidate_id))
    scored_pre = scored_pre[: max(0, limit)]
    timings["geometric_scoring_s"] = time.perf_counter() - started

    validated: list[GraspCandidateModel] = []
    validation_started = time.perf_counter()
    if validator is not None:
        validation_budget = float(timeout_s or config.timeouts.planning_timeout_s * 4.0)
        deadline = time.monotonic() + validation_budget
        for candidate, _meta in scored_pre:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                candidate = candidate.model_copy(deep=True)
                candidate.feasible = False
                candidate.rejection_reasons = sorted(
                    set(candidate.rejection_reasons) | {"VALIDATION_TIMEOUT"}
                )
                candidate.planning_evidence = {
                    **candidate.planning_evidence,
                    "ik_evaluated": False,
                    "reason": "validation budget exhausted",
                }
                rejected_pre.append(candidate)
                continue
            try:
                evidence = validator.validate_grasp_candidate(
                    candidate,
                    node=node,
                    scene_version=int(scene_version),
                    timeout_s=min(remaining, float(config.timeouts.planning_timeout_s)),
                )
            except Exception as exc:  # noqa: BLE001
                evidence = {
                    "feasible": False,
                    "rejection_reasons": ["VALIDATOR_EXCEPTION"],
                    "message": f"{type(exc).__name__}: {exc}",
                    "ik_evaluated": False,
                    "collision_evaluated": False,
                }
            revised = candidate.model_copy(deep=True)
            reasons = list(revised.rejection_reasons)
            reasons.extend(str(v) for v in evidence.get("rejection_reasons", []) or [])
            revised.rejection_reasons = sorted(set(reasons))
            revised.planning_evidence = dict(evidence)
            revised.feasible = (
                bool(evidence.get("feasible", False)) and not revised.rejection_reasons
            )
            score, terms = _score_candidate(
                node=node,
                config=config,
                candidate_width_m=float(candidate.predicted_width_m),
                opening_inner_gap_m=float(candidate.predicted_width_m)
                + 2.0
                * float(candidate.geometry_evidence.get("side_clearance_m", min_side_clearance)),
                centrality_offset_m=float(
                    candidate.geometry_evidence.get("centrality_offset_m", 0.0)
                ),
                surface_score=float(
                    candidate.geometry_evidence.get("surface_alignment", {}).get("score", 0.0)
                ),
                approach_score=(
                    float(grasp_cfg.top_down_preference)
                    if candidate.family.startswith("top_down")
                    else float(grasp_cfg.side_preference)
                ),
                neighbor_clearance_m=float(
                    candidate.geometry_evidence.get("neighbor_clearance_m", 0.0)
                ),
                support_clearance_m=float(
                    candidate.geometry_evidence.get("support_clearance_m", 0.0)
                ),
                validation=evidence,
            )
            revised.score_terms = {k: round(float(v), 6) for k, v in terms.items()}
            revised.score = float(score)
            if revised.feasible and revised.score < float(grasp_cfg.min_score):
                revised.feasible = False
                revised.rejection_reasons = sorted(
                    set(revised.rejection_reasons) | {"SCORE_BELOW_THRESHOLD"}
                )
            if revised.feasible:
                validated.append(revised)
            else:
                rejected_pre.append(revised)
    else:
        # No planner available: retain geometry-only ranking but label it
        # explicitly rather than claiming IK/collision feasibility.
        for candidate, _meta in scored_pre:
            revised = candidate.model_copy(deep=True)
            revised.planning_evidence = {
                "ik_evaluated": False,
                "collision_evaluated": False,
                "approach_evaluated": False,
                "note": "geometry-only validation; planning filters not evaluated",
            }
            revised.feasible = False
            revised.rejection_reasons = sorted(
                set(revised.rejection_reasons) | {"IK_NOT_EVALUATED"}
            )
            rejected_pre.append(revised)
    timings["planning_filtering_s"] = time.perf_counter() - validation_started
    validated.sort(key=lambda c: (-c.score, c.candidate_id))
    rejected_pre.sort(key=lambda c: (-c.score, c.candidate_id))
    timings["total_s"] = time.perf_counter() - started
    stats = {
        "generated_geometric_candidates": len(specs),
        "pre_validation_rejected": sum(
            1 for c in rejected_pre if not c.planning_evidence.get("ik_evaluated")
        ),
        "validated_candidates": len(validated),
        "rejected_candidates": len(rejected_pre),
        "points_sample_source": points_source,
    }
    if validated:
        return GraspGenerationResult(
            success=True,
            outcome=OutcomeCode.SUCCESS,
            message=f"{len(validated)} feasible grasp candidate(s) of {len(specs)} generated",
            candidates=validated,
            rejected_candidates=rejected_pre,
            stage_timings_s=timings,
            stats=stats,
            geometry_evidence=geometry_evidence,
        )
    failure_reasons = sorted(
        {reason for candidate in rejected_pre for reason in candidate.rejection_reasons}
    ) or ["NO_CANDIDATES"]
    return GraspGenerationResult(
        success=False,
        outcome=OutcomeCode.NO_GRASP_FEASIBLE,
        message="no feasible grasp candidate after geometric and planning filters",
        candidates=[],
        rejected_candidates=rejected_pre,
        failure_reasons=failure_reasons,
        stage_timings_s=timings,
        stats=stats,
        geometry_evidence=geometry_evidence,
    )
