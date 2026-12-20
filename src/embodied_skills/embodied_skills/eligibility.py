"""Skill-side manipulation eligibility and referring-phrase helpers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .pose_utils import node_footprint_dimensions, node_footprint_yaw

_SUPPORTED_SHAPES = frozenset({"box", "cylinder", "sphere", "cup", "elongated"})


def grasp_width_for_shape(node: Any) -> float:
    """Estimated object width across the preferred parallel-jaw opening."""

    shape = str(getattr(node, "shape", "") or "").lower()
    length, width = node_footprint_dimensions(node)
    if shape in ("cylinder", "cup", "sphere"):
        return float(max(node.size_m[0], node.size_m[1]))
    if shape == "elongated":
        return float(width)
    if shape == "box":
        return float(width)
    return float(width)


def eligibility_for_manipulation(node: Any, config: Any) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    def add(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    if node is None:
        return False, ["OBJECT_NOT_FOUND"]
    if str(getattr(node, "node_kind", "")) != "semantic_object":
        add("NON_SEMANTIC_NODE")
    if not bool(getattr(node, "geometry_valid", False)):
        add("INVALID_GEOMETRY")
    if bool(getattr(node, "is_unknown_obstacle", False)):
        add("UNKNOWN_OBSTACLE")
    if str(getattr(node, "visibility_state", "VISIBLE")) != "VISIBLE":
        add("NOT_VISIBLE")
    if str(getattr(node, "tracking_state", "TENTATIVE")) not in ("TENTATIVE", "CONFIRMED"):
        add("TRACKING_UNSTABLE")
    if bool(getattr(node, "partial_observation", False)):
        add("PARTIAL_OBSERVATION")
    if str(getattr(node, "support_surface", "unknown") or "unknown") in ("", "unknown"):
        add("SUPPORT_SURFACE_UNKNOWN")
    if not bool(getattr(node, "manipulation_eligible", True)):
        add("SCENE_ELIGIBILITY_REJECTED")
    for reason in getattr(node, "manipulation_ineligibility_reasons", []) or []:
        add(str(reason))
    shape = str(getattr(node, "shape", "") or "").lower()
    if shape not in _SUPPORTED_SHAPES:
        add("UNSUPPORTED_SHAPE")
    dimensions = [float(v) for v in getattr(node, "size_m", [])]
    if len(dimensions) != 3 or any((not math.isfinite(v)) or v <= 0.0 for v in dimensions):
        add("INVALID_DIMENSIONS")
    pos_unc = [float(v) for v in getattr(node, "position_uncertainty_m", [1.0])]
    dim_unc = [float(v) for v in getattr(node, "dimension_uncertainty_m", [1.0])]
    if max(pos_unc) > float(config.grasp.max_position_uncertainty_m):
        add("EXCESSIVE_POSITION_UNCERTAINTY")
    if max(dim_unc) > float(config.grasp.max_dimension_uncertainty_m):
        add("EXCESSIVE_DIMENSION_UNCERTAINTY")
    width = grasp_width_for_shape(node)
    if not math.isfinite(width) or width <= 0.0:
        add("INVALID_GRASP_WIDTH")
    elif width > float(config.gripper.max_graspable_width_m) + 1e-9:
        add("OBJECT_EXCEEDS_GRIPPER_OPENING")
    elif width < float(config.gripper.min_grasp_width_m):
        add("OBJECT_NARROWER_THAN_GRASP_RANGE")
    return len(reasons) == 0, sorted(set(reasons))


def target_query_phrase(node: Any) -> str:
    """Build a stable referring phrase from perceived color and label."""

    node_kind = str(getattr(node, "node_kind", "") or "")
    label = str(getattr(node, "label", "") or "").strip().lower().replace("_", " ")
    if node_kind == "visual_region" or label == "marked region":
        return "marked region"
    if node_kind == "unknown_obstacle" or not label:
        return ""
    color = str(getattr(node, "color", "") or "").strip().lower()
    if bool(getattr(node, "color_unknown", True)) or color in ("", "unknown"):
        return label
    if color in label.split():
        return label
    if label in ("container", "tray", "cup", "cube", "cylinder", "block", "rectangular block"):
        return f"{color} {label}"
    if label == "rectangular_block":
        return f"{color} rectangular block"
    return f"{color} {label}"


def labels_compatible(first: str, second: str) -> bool:
    from embodied_scene.tracking import labels_compatible as scene_labels_compatible

    return bool(scene_labels_compatible(first, second))


def colors_compatible(first: str, second: str) -> bool:
    from embodied_scene.tracking import colors_compatible as scene_colors_compatible

    return bool(scene_colors_compatible(first, second))


def node_identity_matches(
    node: Any,
    *,
    expected_label: str,
    expected_color: str,
) -> bool:
    if expected_label and not labels_compatible(expected_label, str(node.label)):
        return False
    if (
        expected_color
        and expected_color.lower() not in ("unknown", "")
        and not bool(getattr(node, "color_unknown", True))
        and not colors_compatible(expected_color.lower(), str(getattr(node, "color", "")).lower())
    ):
        return False
    return True


def node_center_array(node: Any) -> np.ndarray:
    return np.asarray([float(v) for v in node.position_m], dtype=float)


def footprint_overlap_centered(
    subject_node: Any,
    support_node: Any,
) -> float:
    from .pose_utils import footprint_containment_fraction, node_footprint_center

    sl, sw = node_footprint_dimensions(subject_node)
    olen, owid = node_footprint_dimensions(support_node)
    return footprint_containment_fraction(
        node_footprint_center(subject_node),
        node_footprint_yaw(subject_node),
        sl,
        sw,
        outer_center_xy=node_footprint_center(support_node),
        outer_yaw_rad=node_footprint_yaw(support_node),
        outer_length_m=olen,
        outer_width_m=owid,
    )
