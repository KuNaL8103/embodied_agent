"""Placement destination resolution and conservative geometric feasibility."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from embodied_motion.planning_types import Pose

from .pose_utils import (
    footprint_containment_fraction,
    footprint_separation_distance,
    node_bottom_z,
    node_footprint_center,
    node_footprint_dimensions,
    node_footprint_yaw,
    node_top_z,
    point_in_footprint,
    pose_from_components,
    project_footprint_extent_along,
    table_bounds_from_scene_config,
    table_plane_z_at,
)
from .types import (
    ContainerDestination,
    DestinationSpec,
    OutcomeCode,
    PlaceParams,
    PoseSpec,
    RegionDestination,
    RelativeDestination,
    SupportDestination,
    TableDestination,
)


@dataclass
class PlacementPlan:
    success: bool
    outcome: OutcomeCode
    message: str
    destination_kind: str = ""
    target_object_center_world: list[float] = field(default_factory=list)
    target_object_yaw_rad: float = 0.0
    target_tcp_pose: PoseSpec | None = None
    pre_place_tcp_pose: PoseSpec | None = None
    release_gap_m: float = 0.0
    support_object_id: str = ""
    container_object_id: str = ""
    region_object_id: str = ""
    reference_object_id: str = ""
    verification_object_ids: list[str] = field(default_factory=list)
    expected_relation: dict[str, Any] | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "outcome": self.outcome.value,
            "message": self.message,
            "destination_kind": self.destination_kind,
            "target_object_center_world": [float(v) for v in self.target_object_center_world],
            "target_object_yaw_rad": float(self.target_object_yaw_rad),
            "target_tcp_pose": (
                self.target_tcp_pose.model_dump(mode="json") if self.target_tcp_pose else None
            ),
            "pre_place_tcp_pose": (
                self.pre_place_tcp_pose.model_dump(mode="json") if self.pre_place_tcp_pose else None
            ),
            "release_gap_m": float(self.release_gap_m),
            "support_object_id": self.support_object_id,
            "container_object_id": self.container_object_id,
            "region_object_id": self.region_object_id,
            "reference_object_id": self.reference_object_id,
            "verification_object_ids": list(self.verification_object_ids),
            "expected_relation": self.expected_relation,
            "evidence": dict(self.evidence),
        }


def _fail(kind: str, outcome: OutcomeCode, message: str, **evidence: Any) -> PlacementPlan:
    return PlacementPlan(
        success=False,
        outcome=outcome,
        message=message,
        destination_kind=kind,
        evidence=dict(evidence),
    )


def _yaw_period_for_node(node: Any) -> float:
    period = float(getattr(node, "yaw_period_rad", 0.0) or 0.0)
    shape = str(getattr(node, "shape", "") or "").lower()
    if shape in ("cylinder", "sphere", "cup"):
        return 0.0
    if period > 0.0:
        return period
    length, width = node_footprint_dimensions(node)
    if shape == "box" and (max(length, width) / max(min(length, width), 1e-9)) < 1.35:
        return math.pi / 2.0
    if shape in ("box", "elongated"):
        return math.pi
    return 0.0


def _closest_equivalent_angle(desired: float, reference: float, period: float) -> float:
    if period <= 1e-9:
        return float(desired)
    k = round((float(reference) - float(desired)) / period)
    return float(desired) + k * period


def symmetry_orientation_offsets(node: Any) -> tuple[float, ...]:
    """World-z yaw offsets that leave the observed object footprint equivalent."""

    shape = str(getattr(node, "shape", "") or "").lower()
    if shape in ("cylinder", "sphere", "cup"):
        return (0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi)
    period = _yaw_period_for_node(node)
    if period <= 1e-9:
        return (0.0,)
    count = max(1, min(4, int(round(2.0 * math.pi / float(period)))))
    return tuple(float(k) * float(period) for k in range(count))


def _transform_point_to_world(
    position: list[float] | tuple[float, ...],
    frame_id: str,
    scene_cfg: Any,
) -> tuple[float, float, float]:
    pos = np.asarray([float(v) for v in position], dtype=float)
    coords = scene_cfg.coordinates
    if frame_id in (coords.scene_frame, "world", "panda_link0", "robot_base"):
        return (float(pos[0]), float(pos[1]), float(pos[2]))
    raise ValueError(f"unsupported destination frame {frame_id!r}")


def _base_to_world_identity(scene_cfg: Any) -> tuple[bool, tuple[float, float, float, float]]:
    coords = scene_cfg.coordinates
    t = coords.robot_base_translation_m
    q = coords.robot_base_orientation_xyzw
    return (
        max(abs(float(v)) for v in t) < 1e-9
        and abs(float(q[0])) < 1e-9
        and abs(float(q[1])) < 1e-9
        and abs(float(q[2])) < 1e-9,
        tuple(float(v) for v in t),
    )


def _maintain_table_bounds(
    center_xy: tuple[float, float],
    yaw: float,
    length: float,
    width: float,
    *,
    scene_cfg: Any,
    margin_m: float,
    uncertainty_m: float,
) -> tuple[bool, dict[str, Any]]:
    (xmin, xmax), (ymin, ymax) = table_bounds_from_scene_config(scene_cfg)
    from .pose_utils import footprint_corners

    corners = footprint_corners(center_xy, yaw, length, width)
    pad = float(margin_m) + float(uncertainty_m)
    inside = bool(
        np.all(corners[:, 0] >= xmin + pad)
        and np.all(corners[:, 0] <= xmax - pad)
        and np.all(corners[:, 1] >= ymin + pad)
        and np.all(corners[:, 1] <= ymax - pad)
    )
    return inside, {
        "bounds_x_m": [float(xmin), float(xmax)],
        "bounds_y_m": [float(ymin), float(ymax)],
        "margin_m": float(margin_m),
        "uncertainty_m": float(uncertainty_m),
        "bbox_xy": [
            float(corners[:, 0].min()),
            float(corners[:, 0].max()),
            float(corners[:, 1].min()),
            float(corners[:, 1].max()),
        ],
    }


def _overlap_with_other_objects(
    session: Any,
    held_id: str,
    *,
    center_xy: tuple[float, float],
    yaw: float,
    length: float,
    width: float,
    ignore_object_ids: set[str],
    margin_m: float,
    center_z_m: float | None = None,
    height_m: float | None = None,
) -> dict[str, Any]:
    overlaps: list[dict[str, Any]] = []
    target_bottom = (
        float(center_z_m) - 0.5 * float(height_m)
        if center_z_m is not None and height_m is not None
        else None
    )
    target_top = (
        float(center_z_m) + 0.5 * float(height_m)
        if center_z_m is not None and height_m is not None
        else None
    )
    for node in session.graph.objects if session.graph is not None else []:
        if node.object_id == held_id or node.object_id in ignore_object_ids:
            continue
        if node.object_id in session.invalidated_ids:
            continue
        if str(node.node_kind) == "visual_region":
            continue
        if target_bottom is not None and target_top is not None:
            other_top = node_top_z(node)
            other_bottom = node_bottom_z(node)
            # Vertically separated objects cannot overlap the placed volume;
            # this permits stacking onto an object that itself rests on a
            # lower observed supporter.
            if other_top <= target_bottom - 0.001 or other_bottom >= target_top + 0.001:
                continue
        other_length, other_width = node_footprint_dimensions(node)
        if other_length <= 0.0 or other_width <= 0.0:
            continue
        other_center = node_footprint_center(node)
        overlap = footprint_containment_fraction(
            center_xy,
            yaw,
            length,
            width,
            outer_center_xy=other_center,
            outer_yaw_rad=node_footprint_yaw(node),
            outer_length_m=other_length + 2.0 * margin_m,
            outer_width_m=other_width + 2.0 * margin_m,
        )
        if overlap > 0.08:
            overlaps.append(
                {
                    "object_id": node.object_id,
                    "overlap_fraction": float(overlap),
                    "node_kind": node.node_kind,
                }
            )
    return {
        "overlaps": overlaps,
        "max_overlap": max((v["overlap_fraction"] for v in overlaps), default=0.0),
    }


def compute_place_plan(
    *,
    session: Any,
    held_node: Any,
    pose_in_tcp: Pose,
    grasp_tcp_pose: Pose,
    destination: DestinationSpec,
    config: Any,
    scene_cfg: Any,
    params: PlaceParams | None = None,
    stack_mode: bool = False,
) -> PlacementPlan:
    """Resolve one typed destination and check conservative placement feasibility."""

    held_id = str(held_node.object_id)
    held_length, held_width = node_footprint_dimensions(held_node)
    held_height = float(held_node.size_m[2])
    held_dim_unc = max(float(v) for v in held_node.dimension_uncertainty_m)
    held_pos_unc = max(float(v) for v in held_node.position_uncertainty_m)
    place_cfg = config.place
    kind = str(getattr(destination, "kind", ""))
    evidence: dict[str, Any] = {
        "held_object_id": held_id,
        "held_footprint_m": [float(held_length), float(held_width)],
        "held_height_m": float(held_height),
        "held_dimension_uncertainty_m": float(held_dim_unc),
        "held_position_uncertainty_m": float(held_pos_unc),
    }
    target_center: np.ndarray | None = None
    desired_yaw = node_footprint_yaw(held_node)
    release_gap = float(place_cfg.table_release_gap_m)
    support_id = ""
    container_id = ""
    region_id = ""
    reference_id = ""
    expected_relation: dict[str, Any] | None = None
    verification_ids: list[str] = [held_id]
    collision_clearance_gap = float(place_cfg.table_release_gap_m)

    if isinstance(destination, RegionDestination) or kind == "marked_region":
        region_id = str(destination.region_object_id)
        node, outcome, message = session.get_graph_node(region_id, require_fresh=True)
        if node is None:
            return _fail(kind, outcome, message, **evidence)
        if str(node.node_kind) != "visual_region":
            return _fail(
                kind,
                OutcomeCode.INVALID_PARAMETERS,
                f"object {region_id} is not an observed visual region",
                **evidence,
            )
        r_length, r_width = node_footprint_dimensions(node)
        r_center = node_footprint_center(node)
        r_yaw = node_footprint_yaw(node)
        for k in range(4):
            candidate_yaw = r_yaw + k * 0.5 * math.pi
            containment = footprint_containment_fraction(
                r_center,
                candidate_yaw,
                held_length,
                held_width,
                outer_center_xy=r_center,
                outer_yaw_rad=r_yaw,
                outer_length_m=r_length,
                outer_width_m=r_width,
            )
            if containment >= 0.90:
                desired_yaw = candidate_yaw
                break
        containment = footprint_containment_fraction(
            r_center,
            desired_yaw,
            held_length,
            held_width,
            outer_center_xy=r_center,
            outer_yaw_rad=r_yaw,
            outer_length_m=r_length,
            outer_width_m=r_width,
        )
        if containment < 0.80:
            return _fail(
                kind,
                OutcomeCode.NO_PLACEMENT_FEASIBLE,
                "held object footprint does not fit inside the observed marked region",
                region_containment_fraction=float(containment),
                **evidence,
            )
        table_z = table_plane_z_at(session.graph, r_center)
        if table_z is None:
            return _fail(kind, OutcomeCode.SCENE_NOT_USABLE, "table plane unavailable", **evidence)
        target_center = np.array(
            [
                float(r_center[0]),
                float(r_center[1]),
                float(table_z) + release_gap + 0.5 * held_height,
            ],
            dtype=float,
        )
        verification_ids.append(region_id)
        evidence["region_containment_fraction"] = float(containment)
        ignore_ids: set[str] = set()
    elif isinstance(destination, ContainerDestination) or kind == "container":
        container_id = str(destination.container_object_id)
        node, outcome, message = session.get_graph_node(container_id, require_fresh=True)
        if node is None:
            return _fail(kind, outcome, message, **evidence)
        interior = node.interior
        if interior is None or not bool(interior.valid):
            return _fail(
                kind,
                OutcomeCode.INCOMPATIBLE_CONTAINER,
                "container interior geometry is unresolved or unsupported by depth observation",
                **evidence,
            )
        if not bool(node.geometry_valid) or bool(node.partial_observation):
            return _fail(
                kind,
                OutcomeCode.INCOMPATIBLE_CONTAINER,
                "container geometry is partial or invalid",
                **evidence,
            )
        margin = (
            float(place_cfg.container_fit_margin_m)
            + float(place_cfg.container_wall_clearance_m)
            + 0.5 * held_dim_unc
        )
        support_z = table_plane_z_at(session.graph, node_footprint_center(node))
        if support_z is None:
            support_z = node_bottom_z(node)
        floor_world = float(support_z) + float(interior.floor_height_m)
        target_yaw_base = float(interior.yaw_rad)
        if interior.shape == "cylinder":
            inner_radius = float(interior.inner_radius_m)
            outer_radius = 0.5 * math.hypot(held_length, held_width)
            radial_clearance = inner_radius - outer_radius - margin
            if radial_clearance < 0.0:
                return _fail(
                    kind,
                    OutcomeCode.INCOMPATIBLE_CONTAINER,
                    "held object does not fit inside cylindrical container interior",
                    radial_clearance_m=float(radial_clearance),
                    **evidence,
                )
            desired_yaw = node_footprint_yaw(held_node)
            target_xy = (float(interior.center_xy[0]), float(interior.center_xy[1]))
            evidence["container_fit"] = {
                "shape": "cylinder",
                "inner_radius_m": float(inner_radius),
                "required_circumscribed_radius_m": float(outer_radius),
                "radial_clearance_m": float(radial_clearance),
            }
            verification_ids.append(container_id)
            ignore_ids = {container_id}
        elif interior.shape == "box":
            inner_length = float(interior.inner_length_m)
            inner_width = float(interior.inner_width_m)
            best: tuple[float, float, dict[str, Any]] | None = None
            for extra in (0.0, 0.5 * math.pi):
                candidate_yaw = target_yaw_base + extra
                extent_u = project_footprint_extent_along(
                    held_length,
                    held_width,
                    _closest_equivalent_angle(
                        candidate_yaw,
                        node_footprint_yaw(held_node),
                        _yaw_period_for_node(held_node),
                    ),
                    np.array([math.cos(target_yaw_base), math.sin(target_yaw_base)]),
                )
                extent_v = project_footprint_extent_along(
                    held_length,
                    held_width,
                    _closest_equivalent_angle(
                        candidate_yaw,
                        node_footprint_yaw(held_node),
                        _yaw_period_for_node(held_node),
                    ),
                    np.array([-math.sin(target_yaw_base), math.cos(target_yaw_base)]),
                )
                clearance_u = inner_length - extent_u - 2.0 * margin
                clearance_v = inner_width - extent_v - 2.0 * margin
                worst = min(clearance_u, clearance_v)
                detail = {
                    "shape": "box",
                    "candidate_yaw_rad": float(candidate_yaw),
                    "inner_length_m": float(inner_length),
                    "inner_width_m": float(inner_width),
                    "held_extent_in_container_u_m": float(extent_u),
                    "held_extent_in_container_v_m": float(extent_v),
                    "wall_clearance_u_m": float(clearance_u),
                    "wall_clearance_v_m": float(clearance_v),
                }
                if best is None or worst > best[0]:
                    best = (worst, candidate_yaw, detail)
            if best is None or best[0] < 0.0:
                return _fail(
                    kind,
                    OutcomeCode.INCOMPATIBLE_CONTAINER,
                    "held object footprint plus wall clearance does not fit container interior",
                    container_fit=(best[2] if best else {}),
                    **evidence,
                )
            desired_yaw = float(best[1])
            target_xy = (float(interior.center_xy[0]), float(interior.center_xy[1]))
            evidence["container_fit"] = best[2]
            verification_ids.append(container_id)
            ignore_ids = {container_id}
        else:
            return _fail(
                kind,
                OutcomeCode.INCOMPATIBLE_CONTAINER,
                f"unsupported container interior shape {interior.shape!r}",
                **evidence,
            )
        release_gap = float(place_cfg.container_release_gap_m)
        collision_clearance_gap = release_gap
        target_center = np.array(
            [
                float(target_xy[0]),
                float(target_xy[1]),
                floor_world + release_gap + 0.5 * held_height,
            ],
            dtype=float,
        )
        evidence["interior_source"] = str(interior.source)
        evidence["interior_confidence"] = float(interior.confidence)
        evidence["floor_world_z_m"] = float(floor_world)
    elif isinstance(destination, SupportDestination) or kind == "support_object":
        support_id = str(destination.support_object_id)
        node, outcome, message = session.get_graph_node(support_id, require_fresh=True)
        if node is None:
            return _fail(kind, outcome, message, **evidence)
        if (
            str(node.node_kind) != "semantic_object"
            or not bool(node.geometry_valid)
            or bool(node.partial_observation)
            or str(node.visibility_state) != "VISIBLE"
        ):
            return _fail(
                kind,
                OutcomeCode.INSUFFICIENT_SUPPORT,
                "support object geometry is invalid, partial or not visible",
                **evidence,
            )
        support_length, support_width = node_footprint_dimensions(node)
        support_center = node_footprint_center(node)
        support_yaw = node_footprint_yaw(node)
        if isinstance(destination, SupportDestination):
            align_yaw = bool(destination.align_yaw)
        else:
            align_yaw = True
        if not align_yaw:
            return _fail(
                kind,
                OutcomeCode.INSUFFICIENT_SUPPORT,
                "unaligned stacking is not supported by conservative stability checks",
                **evidence,
            )
        # Choose the closest symmetry-equivalent yaw aligned with the support.
        node_yaw = node_footprint_yaw(held_node)
        period = _yaw_period_for_node(held_node)
        desired_yaw = _closest_equivalent_angle(support_yaw, node_yaw, period)
        overlap = footprint_containment_fraction(
            support_center,
            desired_yaw,
            held_length,
            held_width,
            outer_center_xy=support_center,
            outer_yaw_rad=support_yaw,
            outer_length_m=support_length,
            outer_width_m=support_width,
        )
        support_overlap = footprint_containment_fraction(
            support_center,
            support_yaw,
            support_length,
            support_width,
            outer_center_xy=support_center,
            outer_yaw_rad=desired_yaw,
            outer_length_m=held_length,
            outer_width_m=held_width,
        )
        required = float(
            place_cfg.stack_min_overlap_fraction
            if stack_mode
            else place_cfg.support_min_overlap_fraction
        )
        com_margin = float(place_cfg.stack_com_margin_m)
        com_inside = point_in_footprint(
            support_center,
            center_xy=support_center,
            yaw_rad=support_yaw,
            length_m=support_length,
            width_m=support_width,
            margin_m=-com_margin,
        )
        if overlap < required or not com_inside:
            return _fail(
                kind,
                OutcomeCode.INSUFFICIENT_SUPPORT,
                "support footprint overlap or center-of-mass projection is insufficient",
                support_overlap_fraction=float(overlap),
                reverse_overlap_fraction=float(support_overlap),
                required_overlap_fraction=float(required),
                com_inside_support_with_margin=bool(com_inside),
                com_margin_m=float(com_margin),
                **evidence,
            )
        support_top = node_top_z(node)
        release_gap = float(place_cfg.support_release_gap_m)
        collision_clearance_gap = release_gap
        target_center = np.array(
            [
                float(support_center[0]),
                float(support_center[1]),
                float(support_top) + float(collision_clearance_gap) + 0.5 * held_height,
            ],
            dtype=float,
        )
        expected_relation = {
            "subject_id": held_id,
            "predicate": "on_top_of",
            "object_id": support_id,
            "also": ["supported_by"],
        }
        verification_ids.append(support_id)
        evidence["support_overlap_fraction"] = float(overlap)
        evidence["support_reverse_overlap_fraction"] = float(support_overlap)
        evidence["support_required_overlap_fraction"] = float(required)
        evidence["com_inside_support_with_margin"] = bool(com_inside)
        evidence["support_top_world_z_m"] = float(support_top)
        ignore_ids = {support_id}
    elif isinstance(destination, RelativeDestination) or kind == "relative_object":
        reference_id = str(destination.reference_object_id)
        relation = str(destination.relation)
        node, outcome, message = session.get_graph_node(reference_id, require_fresh=True)
        if node is None:
            return _fail(kind, outcome, message, **evidence)
        identity, _ = _base_to_world_identity(scene_cfg)
        if not identity:
            return _fail(
                kind,
                OutcomeCode.INVALID_PARAMETERS,
                "relative placement requires robot base coincident with scene frame",
                **evidence,
            )
        ref_center = node_footprint_center(node)
        ref_yaw = node_footprint_yaw(node)
        ref_l, ref_w = node_footprint_dimensions(node)
        gap = float(
            destination.gap_m
            if getattr(destination, "gap_m", None) is not None
            else place_cfg.relative_gap_m
        )
        node_yaw = node_footprint_yaw(held_node)
        period = _yaw_period_for_node(held_node)
        desired_yaw = _closest_equivalent_angle(ref_yaw, node_yaw, period)
        subject_extent_x = project_footprint_extent_along(
            held_length,
            held_width,
            desired_yaw,
            np.array([1.0, 0.0]),
        )
        subject_extent_y = project_footprint_extent_along(
            held_length,
            held_width,
            desired_yaw,
            np.array([0.0, 1.0]),
        )
        ref_extent_x = project_footprint_extent_along(ref_l, ref_w, ref_yaw, np.array([1.0, 0.0]))
        ref_extent_y = project_footprint_extent_along(ref_l, ref_w, ref_yaw, np.array([0.0, 1.0]))
        cx, cy = float(ref_center[0]), float(ref_center[1])
        if relation == "left_of":
            base_target_xy = (cx, cy + 0.5 * (subject_extent_y + ref_extent_y) + gap)
        elif relation == "right_of":
            base_target_xy = (cx, cy - 0.5 * (subject_extent_y + ref_extent_y) - gap)
        elif relation == "in_front_of":
            base_target_xy = (cx - 0.5 * (subject_extent_x + ref_extent_x) - gap, cy)
        elif relation == "behind":
            base_target_xy = (cx + 0.5 * (subject_extent_x + ref_extent_x) + gap, cy)
        elif relation == "near":
            near_gap = min(gap, 0.5 * float(scene_cfg.spatial.near_distance_m))
            base_target_xy = (cx, cy + 0.5 * (subject_extent_y + ref_extent_y) + near_gap)
        else:
            return _fail(
                kind,
                OutcomeCode.INVALID_PARAMETERS,
                f"unsupported relative placement relation {relation!r}",
                **evidence,
            )
        # The relation constrains separation along one axis only. Search a few
        # deterministic offsets along the free axis for extra clearance from
        # other observed objects (especially the gripper envelope) while
        # staying within the table margin and the requested relation.
        offsets = (0.0, 0.03, -0.03, 0.06, -0.06)
        best_candidate: tuple[float, float, tuple[float, float], float] | None = None
        for offset in offsets:
            if relation in ("left_of", "right_of", "near"):
                candidate_xy = (base_target_xy[0] + offset, base_target_xy[1])
            else:
                candidate_xy = (base_target_xy[0], base_target_xy[1] + offset)
            bounds_ok, _ = _maintain_table_bounds(
                candidate_xy,
                desired_yaw,
                held_length,
                held_width,
                scene_cfg=scene_cfg,
                margin_m=float(place_cfg.table_edge_margin_m),
                uncertainty_m=float(held_pos_unc + held_dim_unc),
            )
            if not bounds_ok:
                continue
            min_separation = 1.0
            for other in session.graph.objects if session.graph is not None else []:
                if other.object_id in (held_id, reference_id) or other.object_id in getattr(
                    session, "invalidated_ids", set()
                ):
                    continue
                if str(other.node_kind) == "visual_region":
                    continue
                other_l, other_w = node_footprint_dimensions(other)
                if other_l <= 0.0 or other_w <= 0.0:
                    continue
                separation = footprint_separation_distance(
                    candidate_xy,
                    desired_yaw,
                    held_length,
                    held_width,
                    node_footprint_center(other),
                    node_footprint_yaw(other),
                    other_l,
                    other_w,
                )
                min_separation = min(min_separation, float(separation))
            score = min_separation - 0.5 * abs(float(offset))
            if best_candidate is None or score > best_candidate[0]:
                best_candidate = (score, float(offset), candidate_xy, min_separation)
        if best_candidate is None:
            target_xy = base_target_xy
            selected_offset = 0.0
            selected_separation = 0.0
        else:
            _, selected_offset, target_xy, selected_separation = best_candidate
        evidence["relative_free_axis_offset_m"] = float(selected_offset)
        evidence["relative_min_neighbor_separation_m"] = float(selected_separation)
        table_z = table_plane_z_at(session.graph, target_xy)
        if table_z is None:
            return _fail(kind, OutcomeCode.SCENE_NOT_USABLE, "table plane unavailable", **evidence)
        target_center = np.array(
            [
                float(target_xy[0]),
                float(target_xy[1]),
                float(table_z) + release_gap + 0.5 * held_height,
            ],
            dtype=float,
        )
        expected_relation = {
            "subject_id": held_id,
            "predicate": relation,
            "object_id": reference_id,
        }
        verification_ids.append(reference_id)
        evidence["relation_gap_m"] = float(gap)
        evidence["reference_footprint_m"] = [float(ref_l), float(ref_w)]
        ignore_ids = {reference_id}
    elif isinstance(destination, TableDestination) or kind == "table_pose":
        pose = destination.pose
        frame_id = str(pose.frame_id or "world")
        try:
            center = _transform_point_to_world(pose.position_m, frame_id, scene_cfg)
        except ValueError as exc:
            return _fail(kind, OutcomeCode.INVALID_PARAMETERS, str(exc), **evidence)
        x, y, z, w = (float(v) for v in pose.orientation_xyzw)
        desired_yaw = float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        table_z = table_plane_z_at(session.graph, (center[0], center[1]))
        if table_z is None:
            table_z = float(center[2]) - 0.5 * held_height - release_gap
        target_center = np.array(
            [float(center[0]), float(center[1]), float(table_z) + release_gap + 0.5 * held_height],
            dtype=float,
        )
        ignore_ids = set()
    else:
        return _fail(
            kind,
            OutcomeCode.INVALID_PARAMETERS,
            f"unsupported placement destination {kind!r}",
            **evidence,
        )

    assert target_center is not None
    # Table bounds and occupancy validation (except intentional support/container overlap).
    bounds_ok, bounds_evidence = _maintain_table_bounds(
        (float(target_center[0]), float(target_center[1])),
        desired_yaw,
        held_length,
        held_width,
        scene_cfg=scene_cfg,
        margin_m=float(place_cfg.table_edge_margin_m),
        uncertainty_m=float(held_pos_unc + held_dim_unc),
    )
    evidence["table_bounds"] = bounds_evidence
    if not bounds_ok and kind not in ("container",):
        return _fail(
            kind,
            OutcomeCode.NO_PLACEMENT_FEASIBLE,
            "placement footprint violates table bounds or edge margin",
            **evidence,
        )
    overlap_report = _overlap_with_other_objects(
        session,
        held_id,
        center_xy=(float(target_center[0]), float(target_center[1])),
        yaw=desired_yaw,
        length=held_length,
        width=held_width,
        ignore_object_ids=ignore_ids,
        margin_m=float(place_cfg.table_edge_margin_m),
        center_z_m=float(target_center[2]),
        height_m=float(held_height),
    )
    evidence["occupied_region_check"] = overlap_report
    if overlap_report["max_overlap"] > 0.08:
        return _fail(
            kind,
            OutcomeCode.NO_PLACEMENT_FEASIBLE,
            "destination footprint overlaps another observed object or unknown obstacle",
            **evidence,
        )
    # Convert target object center/yaw + rigid grasp relation into a desired TCP pose.
    node_yaw = node_footprint_yaw(held_node)
    period = _yaw_period_for_node(held_node)
    desired_equiv = _closest_equivalent_angle(desired_yaw, node_yaw, period)
    delta_yaw = float(desired_equiv - node_yaw)
    c, s = math.cos(delta_yaw), math.sin(delta_yaw)
    rotation_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    r_tcp_des = rotation_z @ grasp_tcp_pose.rotation_matrix()
    if float(r_tcp_des[2, 2]) > -0.80:
        return _fail(
            kind,
            OutcomeCode.NO_PLACEMENT_FEASIBLE,
            "held grasp orientation is not compatible with vertical placement approach",
            tcp_z_axis=[float(v) for v in r_tcp_des[:, 2]],
            **evidence,
        )
    p_rel = pose_in_tcp.position
    tcp_position = np.asarray(target_center, dtype=float) - r_tcp_des @ p_rel
    target_tcp = pose_from_components(
        tcp_position, r_tcp_des, frame_id=str(getattr(held_node, "frame_id", "world") or "world")
    )
    approach_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    pre_tcp_position = tcp_position + approach_axis * float(place_cfg.pre_place_standoff_m)
    pre_tcp = pose_from_components(pre_tcp_position, r_tcp_des, frame_id=target_tcp.frame_id)
    return PlacementPlan(
        success=True,
        outcome=OutcomeCode.SUCCESS,
        message=f"placement feasible for {kind} destination",
        destination_kind=kind,
        target_object_center_world=[float(v) for v in target_center],
        target_object_yaw_rad=float(desired_equiv),
        target_tcp_pose=target_tcp,
        pre_place_tcp_pose=pre_tcp,
        release_gap_m=float(release_gap),
        support_object_id=support_id,
        container_object_id=container_id,
        region_object_id=region_id,
        reference_object_id=reference_id,
        verification_object_ids=sorted(set(verification_ids)),
        expected_relation=expected_relation,
        evidence={**evidence, "collision_clearance_gap_m": float(collision_clearance_gap)},
    )
