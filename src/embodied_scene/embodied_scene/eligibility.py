"""Generic manipulation-eligibility checks derived from observed geometry.

These checks operate strictly on perception-derived geometry, point-cloud
support statistics, uncertainty and observability fields already present in the
scene graph. They are intentionally conservative: rejecting an uncertain or
inconsistent estimate is preferable to attempting a fabricated grasp.
"""

from __future__ import annotations

import math
from typing import Any

from .configuration import SceneConfig
from .graph import NODE_KIND_SEMANTIC
from .objects import ObjectGeometry


class ManipulationReason:
    """Stable machine-readable ineligibility reason codes."""

    INVALID_GEOMETRY = "INVALID_GEOMETRY"
    NON_SEMANTIC_NODE = "NON_SEMANTIC_OBJECT"
    NOT_VISIBLE = "NOT_VISIBLE"
    TRACK_UNSTABLE = "TRACKING_UNSTABLE"
    PARTIAL_OBSERVATION = "PARTIAL_OBSERVATION"
    OCCLUDED_BOUNDARY = "OCCLUDED_BOUNDARY"
    SUPPORT_UNKNOWN = "SUPPORT_SURFACE_UNKNOWN"
    LOW_GEOMETRY_QUALITY = "LOW_GEOMETRY_QUALITY"
    EXCESSIVE_UNCERTAINTY = "EXCESSIVE_UNCERTAINTY"
    UNSUPPORTED_SHAPE = "UNSUPPORTED_SHAPE"
    INSUFFICIENT_POINT_SUPPORT = "INSUFFICIENT_POINT_SUPPORT"
    INSUFFICIENT_DEPTH_SUPPORT = "INSUFFICIENT_DEPTH_SUPPORT"
    EXCESSIVE_OUTLIERS = "EXCESSIVE_OUTLIERS"
    MULTIPLE_POINT_CLUSTERS = "MULTIPLE_POINT_CLUSTERS"
    INCONSISTENT_SHAPE_FIT = "INCONSISTENT_SHAPE_FIT"
    FOOTPRINT_DEGENERATE = "FOOTPRINT_DEGENERATE"
    FOOTPRINT_SHAPE_MISMATCH = "FOOTPRINT_SHAPE_MISMATCH"
    FOOTPRINT_ASPECT_IMPLAUSIBLE = "FOOTPRINT_ASPECT_IMPLAUSIBLE"
    SHAPE_ASPECT_INCONSISTENT = "SHAPE_ASPECT_INCONSISTENT"
    BASE_NOT_OBSERVED = "BASE_SUPPORT_NOT_OBSERVED"
    SEMANTIC_GEOMETRY_MISMATCH = "SEMANTIC_GEOMETRY_MISMATCH"
    YAW_UNOBSERVABLE = "YAW_UNOBSERVABLE"


_MANIPULABLE_SHAPES = frozenset({"box", "cylinder", "sphere", "cup", "elongated"})
_CONFLICT_FLAGS = frozenset(
    {
        "combined_point_cloud_geometry",
        "merged_conflicting_shape_detections",
        "footprint_rectangle_failed",
        "circle_fit_failed",
    }
)


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def assess_manipulation_eligibility(
    node: Any,
    geometry: ObjectGeometry | None,
    config: SceneConfig,
    *,
    point_count: int | None = None,
    point_cloud_summary: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Return ``(eligible, rejection_reasons)`` for one semantic object node."""

    reasons: list[str] = []

    def add(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    if str(getattr(node, "node_kind", NODE_KIND_SEMANTIC)) != NODE_KIND_SEMANTIC:
        add(ManipulationReason.NON_SEMANTIC_NODE)
        return False, sorted(reasons)
    if geometry is None or not bool(getattr(geometry, "valid", False)):
        add(ManipulationReason.INVALID_GEOMETRY)
        return False, sorted(reasons)

    geom_cfg = config.geometry
    shape = str(getattr(geometry, "shape", "") or getattr(node, "shape", "") or "").lower()
    if shape not in _MANIPULABLE_SHAPES:
        add(ManipulationReason.UNSUPPORTED_SHAPE)
    if str(getattr(node, "visibility_state", "VISIBLE")) != "VISIBLE":
        add(ManipulationReason.NOT_VISIBLE)
    if str(getattr(node, "tracking_state", "TENTATIVE")) not in ("TENTATIVE", "CONFIRMED"):
        add(ManipulationReason.TRACK_UNSTABLE)
    if bool(getattr(geometry, "partial_observation", False)) or bool(
        getattr(node, "partial_observation", False)
    ):
        add(ManipulationReason.PARTIAL_OBSERVATION)
    if _finite(getattr(geometry, "occlusion_boundary_fraction", 0.0)) > float(
        geom_cfg.footprint_occlusion_boundary_fraction
    ):
        add(ManipulationReason.OCCLUDED_BOUNDARY)
    support = str(getattr(node, "support_surface", "unknown") or "unknown")
    if support in ("", "unknown"):
        add(ManipulationReason.SUPPORT_UNKNOWN)
    quality = _finite(getattr(geometry, "geometry_quality", 0.0))
    if quality < float(geom_cfg.manipulation_quality_min):
        add(ManipulationReason.LOW_GEOMETRY_QUALITY)
    dim_unc = tuple(float(v) for v in getattr(geometry, "dimension_uncertainty_m", (1.0,)))
    if max(dim_unc) > float(geom_cfg.manipulation_uncertainty_max_m):
        add(ManipulationReason.EXCESSIVE_UNCERTAINTY)

    # Point-cloud support consistency.
    summary = dict(point_cloud_summary or getattr(geometry, "point_cloud_summary", {}) or {})
    count = int(
        point_count
        if point_count is not None
        else getattr(geometry, "point_count", getattr(node, "point_count", 0))
    )
    if count < 80:
        add(ManipulationReason.INSUFFICIENT_POINT_SUPPORT)
    valid_depth = _finite(summary.get("valid_depth_fraction", 1.0), 1.0)
    if valid_depth < 0.55:
        add(ManipulationReason.INSUFFICIENT_DEPTH_SUPPORT)
    outlier_fraction = _finite(summary.get("outlier_fraction", 0.0))
    if outlier_fraction > 0.35:
        add(ManipulationReason.EXCESSIVE_OUTLIERS)
    cluster_count = int(summary.get("cluster_count", 1) or 1)
    concentration = _finite(summary.get("cluster_concentration", 1.0), 1.0)
    if cluster_count > 1 and concentration < 0.65:
        add(ManipulationReason.MULTIPLE_POINT_CLUSTERS)
    flags = set(str(v) for v in getattr(geometry, "flags", ())) | set(
        str(v) for v in summary.get("flags", ())
    )
    if flags & _CONFLICT_FLAGS:
        add(ManipulationReason.INCONSISTENT_SHAPE_FIT)

    length = _finite(getattr(geometry, "footprint_length_m", 0.0))
    width = _finite(getattr(geometry, "footprint_width_m", 0.0))
    height = _finite(getattr(geometry, "height_m", 0.0))
    min_extent = min(length, width)
    max_extent = max(length, width)
    if min_extent <= 0.0 or max_extent <= 0.0 or height <= 0.0:
        add(ManipulationReason.FOOTPRINT_DEGENERATE)
    else:
        aspect = max_extent / min_extent
        if aspect > 6.5:
            add(ManipulationReason.FOOTPRINT_DEGENERATE)
        fit_residual = _finite(getattr(geometry, "fit_residual_m", 0.0))
        if fit_residual > 0.012:
            add(ManipulationReason.INCONSISTENT_SHAPE_FIT)
        label = str(getattr(node, "label", "") or "").lower()
        measured = dict(getattr(geometry, "measured_quantities", {}) or {})
        if shape == "box":
            if "cube" in label or "cube" in {str(a).lower() for a in getattr(node, "aliases", ())}:
                cube_limit = 1.55
                # Only apply the strict cube rule when the label itself is cube;
                # merged cube/rectangular_block aliases retain the looser rule.
                if label == "cube" and aspect > cube_limit:
                    add(ManipulationReason.FOOTPRINT_SHAPE_MISMATCH)
            if aspect > 3.25:
                add(ManipulationReason.FOOTPRINT_DEGENERATE)
            if min_extent < 0.022:
                add(ManipulationReason.FOOTPRINT_DEGENERATE)
            if min_extent / max(height, 1e-6) < 0.35:
                add(ManipulationReason.FOOTPRINT_ASPECT_IMPLAUSIBLE)
            if aspect > 1.35 and not bool(getattr(geometry, "yaw_observable", False)):
                add(ManipulationReason.YAW_UNOBSERVABLE)
        elif shape in ("cylinder", "cup"):
            if aspect > 1.25:
                add(ManipulationReason.FOOTPRINT_SHAPE_MISMATCH)
            height_ratio = height / max_extent
            min_ratio = 0.95 if shape == "cylinder" else 0.85
            if height_ratio < min_ratio or height_ratio > 3.2:
                add(ManipulationReason.SHAPE_ASPECT_INCONSISTENT)
            circle_rms = _finite(measured.get("circle_fit_rms_m", 0.0))
            radius = 0.5 * max_extent
            if radius > 0.0 and circle_rms / radius > 0.25:
                add(ManipulationReason.INCONSISTENT_SHAPE_FIT)
        elif shape == "sphere":
            if aspect > 1.20 or abs(height / max_extent - 1.0) > 0.25:
                add(ManipulationReason.SHAPE_ASPECT_INCONSISTENT)
        elif shape == "elongated":
            if aspect < 1.4:
                add(ManipulationReason.FOOTPRINT_SHAPE_MISMATCH)
            if not bool(getattr(geometry, "yaw_observable", False)):
                add(ManipulationReason.YAW_UNOBSERVABLE)

        # Observed lower support contact: single-view backside/cavity gaps raise
        # the lowest visible point and should not be treated as a stable base.
        lowest = _finite(getattr(geometry, "measured_lowest_height_m", 0.0))
        base_limit = max(
            float(geom_cfg.support_contact_tolerance_m),
            0.28 * height,
        )
        if shape != "sphere" and lowest > base_limit:
            add(ManipulationReason.BASE_NOT_OBSERVED)

    label = str(getattr(node, "label", "") or "").lower()
    semantic = config.semantic
    if shape == "box" and label in {v.lower() for v in semantic.cylinder_labels}:
        add(ManipulationReason.SEMANTIC_GEOMETRY_MISMATCH)
    if shape in ("cylinder", "cup") and label in {v.lower() for v in semantic.sphere_labels}:
        add(ManipulationReason.SEMANTIC_GEOMETRY_MISMATCH)
    if shape == "sphere" and label in {v.lower() for v in semantic.box_labels} | {
        v.lower() for v in semantic.cylinder_labels
    }:
        add(ManipulationReason.SEMANTIC_GEOMETRY_MISMATCH)
    if shape in ("irregular", "unknown"):
        add(ManipulationReason.SEMANTIC_GEOMETRY_MISMATCH)

    return len(reasons) == 0, sorted(set(reasons))
