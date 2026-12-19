"""Single-view 3D object geometry estimation from filtered instance point clouds."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .configuration import GeometryConfig, SceneConfig
from .geometry import (
    REASON_FIT_FAILED,
    REASON_FLAT_GEOMETRY,
    REASON_INSUFFICIENT_POINTS,
    REASON_INVALID_FOOTPRINT,
    REASON_INVALID_HEIGHT,
    REASON_SUPPORT_PLANE_INVALID,
    InstancePointCloud,
    MinimumAreaRectangle,
    canonical_yaw,
    chamber_volume_from_size,
    fit_circle_2d,
    fit_sphere,
    matrix_to_quaternion_xyzw,
    minimum_area_rectangle_2d,
    rotation_from_yaw,
    yaw_error_modulo,
)
from .support import PlaneEstimate


@dataclass
class InteriorGeometry:
    valid: bool
    shape: str = ""
    center_xy: tuple[float, float] = (0.0, 0.0)
    yaw_rad: float = 0.0
    inner_length_m: float = 0.0
    inner_width_m: float = 0.0
    inner_radius_m: float = 0.0
    floor_height_m: float = 0.0
    rim_height_m: float = 0.0
    wall_thickness_m: float = 0.0
    bottom_thickness_m: float = 0.0
    confidence: float = 0.0
    source: str = ""
    flags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "shape": self.shape,
            "center_xy": [float(self.center_xy[0]), float(self.center_xy[1])],
            "yaw_rad": float(self.yaw_rad),
            "inner_length_m": float(self.inner_length_m),
            "inner_width_m": float(self.inner_width_m),
            "inner_radius_m": float(self.inner_radius_m),
            "floor_height_m": float(self.floor_height_m),
            "rim_height_m": float(self.rim_height_m),
            "wall_thickness_m": float(self.wall_thickness_m),
            "bottom_thickness_m": float(self.bottom_thickness_m),
            "confidence": float(self.confidence),
            "source": self.source,
            "flags": list(self.flags),
        }


@dataclass
class ObjectGeometry:
    valid: bool
    shape: str
    rejection_reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    center_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    yaw_rad: float = 0.0
    yaw_observable: bool = False
    yaw_period_rad: float = 0.0
    size_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    footprint_center_xy: tuple[float, float] = (0.0, 0.0)
    footprint_yaw_rad: float = 0.0
    footprint_length_m: float = 0.0
    footprint_width_m: float = 0.0
    footprint_area_m2: float = 0.0
    volume_m3: float = 0.0
    height_m: float = 0.0
    top_height_above_support_m: float = 0.0
    measured_lowest_height_m: float = 0.0
    bottom_height_above_support_m: float = 0.0
    support_surface: str = "unknown"
    geometry_quality: float = 0.0
    position_uncertainty_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dimension_uncertainty_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    position_uncertainty_scalar_m: float = 0.0
    dimension_uncertainty_scalar_m: float = 0.0
    partial_observation: bool = False
    occlusion_boundary_fraction: float = 0.0
    border_truncated: bool = False
    fit_residual_m: float = 0.0
    candidate_graspable_width_m: float = 0.0
    interior: InteriorGeometry | None = None
    measured_quantities: dict[str, Any] = field(default_factory=dict)
    inferred_quantities: dict[str, Any] = field(default_factory=dict)
    point_count: int = 0
    point_cloud_summary: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "shape": self.shape,
            "rejection_reasons": list(self.rejection_reasons),
            "flags": list(self.flags),
            "center_xyz": [float(v) for v in self.center_xyz],
            "orientation_xyzw": [float(v) for v in self.orientation_xyzw],
            "yaw_rad": float(self.yaw_rad),
            "yaw_observable": bool(self.yaw_observable),
            "yaw_period_rad": float(self.yaw_period_rad),
            "size_xyz": [float(v) for v in self.size_xyz],
            "footprint_center_xy": [float(v) for v in self.footprint_center_xy],
            "footprint_yaw_rad": float(self.footprint_yaw_rad),
            "footprint_length_m": float(self.footprint_length_m),
            "footprint_width_m": float(self.footprint_width_m),
            "footprint_area_m2": float(self.footprint_area_m2),
            "volume_m3": float(self.volume_m3),
            "height_m": float(self.height_m),
            "top_height_above_support_m": float(self.top_height_above_support_m),
            "measured_lowest_height_m": float(self.measured_lowest_height_m),
            "bottom_height_above_support_m": float(self.bottom_height_above_support_m),
            "support_surface": self.support_surface,
            "geometry_quality": float(self.geometry_quality),
            "position_uncertainty_m": [float(v) for v in self.position_uncertainty_m],
            "dimension_uncertainty_m": [float(v) for v in self.dimension_uncertainty_m],
            "position_uncertainty_scalar_m": float(self.position_uncertainty_scalar_m),
            "dimension_uncertainty_scalar_m": float(self.dimension_uncertainty_scalar_m),
            "partial_observation": bool(self.partial_observation),
            "occlusion_boundary_fraction": float(self.occlusion_boundary_fraction),
            "border_truncated": bool(self.border_truncated),
            "fit_residual_m": float(self.fit_residual_m),
            "candidate_graspable_width_m": float(self.candidate_graspable_width_m),
            "interior": self.interior.as_dict() if self.interior is not None else None,
            "measured_quantities": dict(self.measured_quantities),
            "inferred_quantities": dict(self.inferred_quantities),
            "point_count": int(self.point_count),
            "point_cloud_summary": dict(self.point_cloud_summary),
        }

    def with_support_bottom(
        self, bottom_height_m: float, support_surface: str, *, support_plane_z: float | None = None
    ) -> ObjectGeometry:
        """Return a copy whose height/center account for an estimated support bottom."""

        bottom = max(0.0, float(bottom_height_m))
        top = float(self.top_height_above_support_m)
        if self.shape == "visual_region":
            return dataclasses.replace(self, support_surface=support_surface)
        if self.shape == "sphere" and self.valid:
            # Sphere center is directly measured by the 3D fit.
            copy = dataclasses.replace(self, support_surface=support_surface)
            if support_plane_z is not None:
                bottom_height = max(
                    0.0,
                    float(copy.center_xyz[2])
                    - float(copy.size_xyz[2]) * 0.5
                    - float(support_plane_z),
                )
                copy.bottom_height_above_support_m = bottom_height
            return copy
        height = max(top - bottom, 1e-6)
        center_z = self.center_xyz[2]
        if support_plane_z is not None:
            center_z = float(support_plane_z) + bottom + 0.5 * height
        else:
            delta = bottom - float(self.bottom_height_above_support_m)
            center_z = (
                float(self.center_xyz[2])
                + 0.5 * (top - bottom)
                - 0.5 * (top - float(self.bottom_height_above_support_m))
            )
            del delta
        copy = dataclasses.replace(
            self,
            support_surface=support_surface,
            bottom_height_above_support_m=bottom,
            height_m=float(height),
            center_xyz=(
                float(self.center_xyz[0]),
                float(self.center_xyz[1]),
                float(center_z),
            ),
            size_xyz=(
                float(self.size_xyz[0]),
                float(self.size_xyz[1]),
                float(height),
            ),
            volume_m3=float(chamber_volume_from_size((self.size_xyz[0], self.size_xyz[1], height))),
        )
        copy.inferred_quantities["center_z_from_support"] = True
        return copy


def _support_z_at(plane: PlaneEstimate, x: float, y: float) -> float:
    nx, ny, nz = plane.normal_world
    if abs(nz) < 1e-6:
        return float(plane.table_top_z_m)
    return float((float(plane.offset_m) - nx * float(x) - ny * float(y)) / nz)


def _quality_and_uncertainty(
    *,
    cloud: InstancePointCloud,
    config: GeometryConfig,
    fit_residual_m: float,
    fit_max_rms_m: float,
    pixel_scale_m: float,
    partial: bool,
    flags: list[str],
    shape: str,
) -> tuple[float, tuple[float, float, float], tuple[float, float, float]]:
    valid_component = min(1.0, max(0.0, cloud.valid_depth_fraction / 0.60))
    outlier_component = min(1.0, max(0.0, 1.0 - cloud.outlier_fraction / 0.35))
    cluster_component = min(1.0, max(0.0, cloud.cluster_concentration))
    if "multiple_clusters_detected" in flags:
        cluster_component *= 0.65
    point_component = min(1.0, len(cloud.points_world) / 120.0)
    if fit_max_rms_m > 0.0:
        fit_component = min(1.0, max(0.0, 1.0 - fit_residual_m / max(fit_max_rms_m, 1e-9)))
    else:
        fit_component = 1.0
    quality = (
        0.22 * valid_component
        + 0.14 * outlier_component
        + 0.14 * cluster_component
        + 0.15 * point_component
        + 0.15 * fit_component
        + 0.20
    )
    if partial:
        quality *= 0.72
    if cloud.erosion_relaxed:
        quality *= 0.94
    if shape == "irregular":
        quality *= 0.85
    if shape in ("sphere", "cylinder", "cup"):
        quality *= 0.97
    quality = float(max(0.05, min(1.0, quality)))
    pos_sigma = (
        float(config.base_position_uncertainty_m)
        + 1.25 * float(pixel_scale_m)
        + (1.0 - quality) * 0.010
    )
    dim_sigma = (
        float(config.base_dimension_uncertainty_m)
        + 1.6 * float(pixel_scale_m)
        + (1.0 - quality) * 0.012
        + 0.5 * min(fit_residual_m, 0.02)
    )
    if partial:
        pos_sigma += float(config.partial_position_uncertainty_m)
        dim_sigma += float(config.partial_dimension_uncertainty_m)
    pos_sigma = float(min(pos_sigma, 0.25))
    dim_sigma = float(min(dim_sigma, 0.25))
    pos_z = max(pos_sigma * 0.8, dim_sigma * 0.5)
    return quality, (pos_sigma, pos_sigma, pos_z), (dim_sigma, dim_sigma, dim_sigma * 0.75)


def _canonical_dimensions(
    length: float, width: float, height: float
) -> tuple[tuple[float, float, float], float, float]:
    if width > length:
        length, width = width, length
    return (float(length), float(width), float(height)), float(length), float(width)


def estimate_object_geometry(
    cloud: InstancePointCloud,
    *,
    label: str,
    support_plane: PlaneEstimate,
    config: SceneConfig,
    occlusion_boundary_fraction: float = 0.0,
    border_truncated: bool = False,
    pixel_scale_m: float = 0.0015,
) -> ObjectGeometry:
    geom_cfg = config.geometry
    semantic = config.semantic
    label_l = str(label).strip().lower()
    is_visual_region = label_l in {v.lower() for v in semantic.visual_region_labels}
    summary = cloud.summary_dict()
    if not cloud.valid or len(cloud.points_world) == 0:
        return ObjectGeometry(
            valid=False,
            shape="visual_region" if is_visual_region else "unknown",
            rejection_reasons=list(cloud.rejection_reasons) or [REASON_INSUFFICIENT_POINTS],
            flags=list(cloud.flags),
            point_count=int(len(cloud.points_world)),
            point_cloud_summary=summary,
        )
    if not support_plane.valid:
        return ObjectGeometry(
            valid=False,
            shape="visual_region" if is_visual_region else "unknown",
            rejection_reasons=[REASON_SUPPORT_PLANE_INVALID],
            flags=list(cloud.flags),
            point_count=int(len(cloud.points_world)),
            point_cloud_summary=summary,
        )
    points = np.asarray(cloud.points_world, dtype=float)
    heights = support_plane.height_above_plane_m(points)
    keep_above = heights >= -float(geom_cfg.support_plane_outlier_tolerance_m)
    below_fraction = float((~keep_above).mean())
    if not keep_above.any() or int(keep_above.sum()) < int(geom_cfg.top_surface_min_points):
        return ObjectGeometry(
            valid=False,
            shape="visual_region" if is_visual_region else "unknown",
            rejection_reasons=[REASON_INVALID_HEIGHT],
            flags=list(cloud.flags) + ["below_support_plane"],
            point_count=int(len(points)),
            point_cloud_summary=summary,
        )
    points = points[keep_above]
    heights = heights[keep_above]
    flags = list(cloud.flags)
    if below_fraction > 0.05:
        flags.append("below_support_plane_points")
    top_height = float(np.percentile(heights, 99.5))
    lowest_height = float(max(0.0, np.percentile(heights, 1)))
    if top_height <= 0.0:
        return ObjectGeometry(
            valid=False,
            shape="visual_region" if is_visual_region else "unknown",
            rejection_reasons=[
                REASON_FLAT_GEOMETRY if not is_visual_region else REASON_INVALID_HEIGHT
            ],
            flags=flags,
            point_count=int(len(points)),
            point_cloud_summary=summary,
        )
    band = min(
        0.35 * top_height,
        max(float(geom_cfg.top_band_height_m), float(geom_cfg.top_band_fraction) * top_height),
    )
    band_mask = heights >= top_height - max(band, 1e-4)
    top_points = points[band_mask]
    if len(top_points) < int(geom_cfg.top_surface_min_points):
        order = np.argsort(heights)[-int(geom_cfg.top_surface_min_points) :]
        top_points = points[order]
    partial = bool(border_truncated) or bool(
        occlusion_boundary_fraction >= float(geom_cfg.footprint_occlusion_boundary_fraction)
    )
    if border_truncated:
        flags.append("mask_border_truncated")
    if occlusion_boundary_fraction >= float(geom_cfg.footprint_occlusion_boundary_fraction):
        flags.append("mask_occluded_boundary")
    if "multiple_clusters_detected" in flags:
        partial = True

    shape = "box"
    yaw_observable = True
    yaw_period = math.pi
    fit_residual = 0.0
    fit_max_rms = 0.0
    interior: InteriorGeometry | None = None
    orientation_xyzw: tuple[float, float, float, float]
    yaw_rad = 0.0
    size_xyz: tuple[float, float, float]
    footprint_center: tuple[float, float]
    footprint_yaw = 0.0
    footprint_length = 0.0
    footprint_width = 0.0
    footprint_area = 0.0
    measured_bottom = 0.0
    support_surface = "table"
    inferred: dict[str, Any] = {}
    measured: dict[str, Any] = {
        "top_height_above_support_m": top_height,
        "lowest_visible_height_above_support_m": lowest_height,
        "point_count": int(len(points)),
    }
    if is_visual_region:
        shape = "visual_region"
        try:
            rect = minimum_area_rectangle_2d(points[:, :2])
        except Exception as exc:  # noqa: BLE001
            return ObjectGeometry(
                valid=False,
                shape=shape,
                rejection_reasons=[REASON_FIT_FAILED],
                flags=flags + [str(exc)],
                point_count=int(len(points)),
                point_cloud_summary=summary,
            )
        footprint_center = rect.center_xy
        footprint_yaw = rect.yaw_rad
        footprint_length = rect.length_m
        footprint_width = rect.width_m
        footprint_area = rect.area_m2
        height = max(top_height, 0.0005)
        size_xyz = (rect.length_m, rect.width_m, height)
        center = (
            rect.center_xy[0],
            rect.center_xy[1],
            _support_z_at(support_plane, *rect.center_xy) + 0.5 * height,
        )
        yaw_rad = rect.yaw_rad
        yaw_observable = bool(
            max(rect.length_m, rect.width_m) / max(min(rect.length_m, rect.width_m), 1e-9)
            >= float(geom_cfg.yaw_observability_min_extent_ratio)
        )
        yaw_period = math.pi if yaw_observable else 0.0
        orientation = (
            matrix_to_quaternion_xyzw(rotation_from_yaw(yaw_rad if yaw_observable else 0.0))
            if yaw_observable
            else (0.0, 0.0, 0.0, 1.0)
        )
        quality, pos_unc, dim_unc = _quality_and_uncertainty(
            cloud=cloud,
            config=geom_cfg,
            fit_residual_m=0.0,
            fit_max_rms_m=0.0,
            pixel_scale_m=pixel_scale_m,
            partial=partial,
            flags=flags,
            shape=shape,
        )
        geom = ObjectGeometry(
            valid=True,
            shape=shape,
            rejection_reasons=[],
            flags=flags,
            center_xyz=tuple(float(v) for v in center),  # type: ignore[arg-type]
            orientation_xyzw=orientation,
            yaw_rad=float(yaw_rad if yaw_observable else 0.0),
            yaw_observable=yaw_observable,
            yaw_period_rad=float(yaw_period),
            size_xyz=tuple(float(v) for v in size_xyz),  # type: ignore[arg-type]
            footprint_center_xy=tuple(float(v) for v in footprint_center),  # type: ignore[arg-type]
            footprint_yaw_rad=float(footprint_yaw),
            footprint_length_m=float(footprint_length),
            footprint_width_m=float(footprint_width),
            footprint_area_m2=float(footprint_area),
            volume_m3=float(chamber_volume_from_size(size_xyz)),
            height_m=float(size_xyz[2]),
            top_height_above_support_m=float(top_height),
            measured_lowest_height_m=float(lowest_height),
            bottom_height_above_support_m=0.0,
            support_surface="table",
            geometry_quality=quality,
            position_uncertainty_m=pos_unc,
            dimension_uncertainty_m=dim_unc,
            position_uncertainty_scalar_m=max(pos_unc),
            dimension_uncertainty_scalar_m=max(dim_unc),
            partial_observation=partial,
            occlusion_boundary_fraction=float(occlusion_boundary_fraction),
            border_truncated=bool(border_truncated),
            fit_residual_m=0.0,
            candidate_graspable_width_m=0.0,
            interior=None,
            measured_quantities=measured,
            inferred_quantities=inferred,
            point_count=int(len(points)),
            point_cloud_summary=summary,
        )
        return geom

    if top_height < float(geom_cfg.min_object_height_m) or top_height > float(
        geom_cfg.max_object_height_m
    ):
        reason = (
            REASON_FLAT_GEOMETRY
            if top_height < float(geom_cfg.min_object_height_m)
            else REASON_INVALID_HEIGHT
        )
        return ObjectGeometry(
            valid=False,
            shape="unknown",
            rejection_reasons=[reason],
            flags=flags,
            point_count=int(len(points)),
            point_cloud_summary=summary,
        )

    sphere_labels = {v.lower() for v in semantic.sphere_labels}
    cylinder_labels = {v.lower() for v in semantic.cylinder_labels}
    container_labels = {v.lower() for v in semantic.container_labels}
    elongated_labels = {v.lower() for v in semantic.elongated_labels}
    irregular_labels = {v.lower() for v in semantic.irregular_labels}
    box_labels = {v.lower() for v in semantic.box_labels}
    del box_labels

    if label_l in sphere_labels:
        sphere = fit_sphere(points, max_rms_m=float(geom_cfg.sphere_fit_max_rms_m))
        if not sphere.valid:
            return ObjectGeometry(
                valid=False,
                shape="unknown",
                rejection_reasons=[REASON_FIT_FAILED],
                flags=flags + [f"sphere_fit:{sphere.reason}"],
                point_count=int(len(points)),
                point_cloud_summary=summary,
            )
        shape = "sphere"
        radius = sphere.radius_m
        center = sphere.center_xyz
        size_xyz = (2.0 * radius, 2.0 * radius, 2.0 * radius)
        fit_residual = sphere.rms_error_m
        fit_max_rms = geom_cfg.sphere_fit_max_rms_m
        yaw_observable = False
        yaw_period = 0.0
        yaw_rad = 0.0
        orientation_xyzw = (0.0, 0.0, 0.0, 1.0)
        footprint_center = (float(center[0]), float(center[1]))
        footprint_yaw = 0.0
        footprint_length = 2.0 * radius
        footprint_width = 2.0 * radius
        footprint_area = math.pi * radius * radius
        flags.append("rotationally_symmetric_yaw_unobservable")
        plane_z = _support_z_at(support_plane, footprint_center[0], footprint_center[1])
        estimated_bottom = float(center[2]) - radius - plane_z
        if estimated_bottom <= max(float(geom_cfg.support_contact_tolerance_m), 0.015):
            measured_bottom = 0.0
            support_surface = "table"
        else:
            measured_bottom = max(0.0, estimated_bottom)
            support_surface = "unknown"
            flags.append("elevated_sphere_support_unresolved")
        measured["sphere_radius_m"] = float(radius)
        measured["sphere_fit_rms_m"] = float(sphere.rms_error_m)
        inferred["center_from_sphere_fit"] = True
    elif label_l in cylinder_labels:
        # Separate solid cylinder vs hollow cup by side-wall circle fit, then test
        # whether the top/upper points form a filled disk or a hollow ring.
        height_guess = top_height
        side_mask = (heights > 0.15 * height_guess) & (heights < 0.85 * height_guess)
        side_points = points[side_mask]
        circle = fit_circle_2d(
            side_points[:, :2] if len(side_points) else np.zeros((0, 2)),
            max_rms_m=float(geom_cfg.circle_fit_max_rms_m),
            min_points=int(geom_cfg.circle_fit_min_points),
        )
        if not circle.valid:
            # Fallback: top band rectangle center and radius from upper cloud.
            try:
                rect = minimum_area_rectangle_2d(top_points[:, :2])
                radius_fallback = 0.5 * max(rect.length_m, rect.width_m)
                if radius_fallback > 0.005:
                    from .geometry import CircleFit

                    circle = CircleFit(
                        rect.center_xy,
                        radius_fallback,
                        0.01,
                        0.5,
                        True,
                        "",
                    )
                    flags.append("cylinder_circle_fit_fallback_rectangle")
                else:
                    circle = fit_circle_2d(top_points[:, :2])
            except Exception:  # noqa: BLE001
                pass
        if not circle.valid:
            return ObjectGeometry(
                valid=False,
                shape="unknown",
                rejection_reasons=[REASON_FIT_FAILED],
                flags=flags + ["circle_fit_failed"],
                point_count=int(len(points)),
                point_cloud_summary=summary,
            )
        center_xy = circle.center_xy
        outer_radius = float(circle.radius_m)
        radial_top = np.linalg.norm(top_points[:, :2] - np.asarray(center_xy), axis=1)
        is_cup_label = label_l in ("cup", "bowl")
        hollow_detected = False
        inner_radius = 0.0
        wall_thickness = 0.0
        if is_cup_label and len(radial_top) >= int(geom_cfg.circle_fit_min_points):
            inner_candidates = radial_top[radial_top < outer_radius * 0.90]
            inner_fraction = float((radial_top < outer_radius * 0.65).mean())
            if inner_candidates.size and inner_fraction < 0.20:
                inner_radius = float(np.percentile(radial_top, 3.0))
                wall = outer_radius - inner_radius
                if 0.0015 <= wall <= min(0.03, 0.4 * outer_radius):
                    hollow_detected = True
                    wall_thickness = float(wall)
            if not hollow_detected:
                flags.append("hollow_label_not_supported_by_depth")
        if hollow_detected and is_cup_label:
            shape = "cup"
            height = top_height
            size_xyz = (2.0 * outer_radius, 2.0 * outer_radius, height)
            center = (
                float(center_xy[0]),
                float(center_xy[1]),
                _support_z_at(support_plane, center_xy[0], center_xy[1]) + 0.5 * height,
            )
            fit_residual = circle.rms_error_m
            fit_max_rms = geom_cfg.circle_fit_max_rms_m
            yaw_observable = False
            yaw_period = 0.0
            yaw_rad = 0.0
            orientation_xyzw = (0.0, 0.0, 0.0, 1.0)
            footprint_center = center_xy
            footprint_length = 2.0 * outer_radius
            footprint_width = 2.0 * outer_radius
            footprint_area = math.pi * outer_radius * outer_radius
            plane_z = _support_z_at(support_plane, center_xy[0], center_xy[1])
            # Interior cavity: points inside the inner radius, below the rim.
            inner_mask = (
                np.linalg.norm(points[:, :2] - np.asarray(center_xy), axis=1)
                < max(inner_radius - 0.002, 0.5 * inner_radius)
            ) & (heights < top_height - float(config.spatial.inside_below_rim_min_m))
            inner_points = points[inner_mask]
            inner_heights = heights[inner_mask]
            interior_flags: list[str] = []
            if len(inner_points) >= int(geom_cfg.min_interior_points):
                floor_h = float(np.median(inner_heights))
                bottom_t = float(max(0.0, floor_h))
                interior_source = "observed_interior_floor"
                interior_conf = 0.85
            else:
                bottom_t = float(geom_cfg.container_bottom_thickness_m)
                floor_h = bottom_t
                interior_source = "configured_bottom_prior"
                interior_conf = 0.4
                interior_flags.append("interior_floor_inferred_from_prior")
            rim_height = top_height
            inner_r = max(0.001, outer_radius - wall_thickness)
            interior = InteriorGeometry(
                valid=True,
                shape="cylinder",
                center_xy=center_xy,
                yaw_rad=0.0,
                inner_radius_m=float(inner_r),
                floor_height_m=float(max(0.0, floor_h)),
                rim_height_m=float(rim_height),
                wall_thickness_m=float(wall_thickness),
                bottom_thickness_m=float(bottom_t),
                confidence=float(interior_conf),
                source=interior_source,
                flags=interior_flags,
            )
            flags.append("rotationally_symmetric_yaw_unobservable")
            measured["outer_radius_m"] = float(outer_radius)
            measured["wall_thickness_m"] = float(wall_thickness)
            measured["circle_fit_rms_m"] = float(circle.rms_error_m)
        else:
            shape = "cylinder"
            height = top_height
            size_xyz = (2.0 * outer_radius, 2.0 * outer_radius, height)
            center = (
                float(center_xy[0]),
                float(center_xy[1]),
                _support_z_at(support_plane, center_xy[0], center_xy[1]) + 0.5 * height,
            )
            fit_residual = circle.rms_error_m
            fit_max_rms = geom_cfg.circle_fit_max_rms_m
            yaw_observable = False
            yaw_period = 0.0
            yaw_rad = 0.0
            orientation_xyzw = (0.0, 0.0, 0.0, 1.0)
            footprint_center = center_xy
            footprint_length = 2.0 * outer_radius
            footprint_width = 2.0 * outer_radius
            footprint_area = math.pi * outer_radius * outer_radius
            flags.append("rotationally_symmetric_yaw_unobservable")
            measured["radius_m"] = float(outer_radius)
            measured["circle_fit_rms_m"] = float(circle.rms_error_m)
        measured_bottom = 0.0
        support_surface = "table"
        inferred["center_z_from_support_plane"] = True
    elif label_l in elongated_labels or label_l in irregular_labels:
        shape = "elongated" if label_l in elongated_labels else "irregular"
        if shape == "elongated":
            footprint_points = points[:, :2]
        else:
            cutoff = max(0.012, 0.15 * top_height)
            footprint_points = points[heights >= cutoff, :2]
            if len(footprint_points) < int(geom_cfg.top_surface_min_points):
                footprint_points = points[:, :2]
        try:
            rect = minimum_area_rectangle_2d(footprint_points)
        except Exception:  # noqa: BLE001
            return ObjectGeometry(
                valid=False,
                shape="unknown",
                rejection_reasons=[REASON_FIT_FAILED],
                flags=flags + ["footprint_rectangle_failed"],
                point_count=int(len(points)),
                point_cloud_summary=summary,
            )
        height = top_height
        footprint_center = rect.center_xy
        footprint_yaw = rect.yaw_rad
        footprint_length = rect.length_m
        footprint_width = rect.width_m
        footprint_area = rect.area_m2
        size_xyz = (rect.length_m, rect.width_m, height)
        center = (
            float(rect.center_xy[0]),
            float(rect.center_xy[1]),
            _support_z_at(support_plane, rect.center_xy[0], rect.center_xy[1]) + 0.5 * height,
        )
        if shape == "elongated":
            ratio = max(rect.length_m, rect.width_m) / max(min(rect.length_m, rect.width_m), 1e-9)
            yaw_observable = ratio >= float(geom_cfg.yaw_observability_min_extent_ratio)
            yaw_period = math.pi if yaw_observable else 0.0
            yaw_rad = rect.yaw_rad if yaw_observable else 0.0
            orientation_xyzw = matrix_to_quaternion_xyzw(rotation_from_yaw(yaw_rad))
        else:
            # Irregular composite orientation is kept as a conservative OBB axis but
            # explicitly reported as not a reliable semantic yaw estimate.
            yaw_observable = False
            yaw_period = 0.0
            yaw_rad = 0.0
            footprint_yaw = rect.yaw_rad
            orientation_xyzw = matrix_to_quaternion_xyzw(rotation_from_yaw(rect.yaw_rad))
            flags.append("irregular_shape_yaw_unobservable")
        measured_bottom = 0.0
        support_surface = "table"
        inferred["center_z_from_support_plane"] = True
        if shape == "elongated":
            # Capsule footprints include rounded ends; the width is the minor extent.
            measured["footprint_rectangle_length_m"] = float(rect.length_m)
            measured["footprint_rectangle_width_m"] = float(rect.width_m)
    elif label_l in container_labels:
        container_kind = "tray" if label_l == "tray" else "container"
        shape = container_kind
        try:
            rect = minimum_area_rectangle_2d(top_points[:, :2])
        except Exception:  # noqa: BLE001
            return ObjectGeometry(
                valid=False,
                shape="unknown",
                rejection_reasons=[REASON_FIT_FAILED],
                flags=flags + ["footprint_rectangle_failed"],
                point_count=int(len(points)),
                point_cloud_summary=summary,
            )
        height = top_height
        footprint_center = rect.center_xy
        footprint_yaw = rect.yaw_rad
        footprint_length = rect.length_m
        footprint_width = rect.width_m
        footprint_area = rect.area_m2
        size_xyz = (rect.length_m, rect.width_m, height)
        center = (
            float(rect.center_xy[0]),
            float(rect.center_xy[1]),
            _support_z_at(support_plane, rect.center_xy[0], rect.center_xy[1]) + 0.5 * height,
        )
        ratio = max(rect.length_m, rect.width_m) / max(min(rect.length_m, rect.width_m), 1e-9)
        yaw_observable = ratio >= float(geom_cfg.yaw_observability_min_extent_ratio)
        yaw_period = math.pi / 2.0 if not yaw_observable else math.pi
        yaw_rad = canonical_yaw(rect.yaw_rad, yaw_period)
        orientation_xyzw = matrix_to_quaternion_xyzw(rotation_from_yaw(rect.yaw_rad))
        measured_bottom = 0.0
        support_surface = "table"
        inferred["center_z_from_support_plane"] = True
        # Test for a hollow rim and estimate wall thickness from top-band inward
        # distance inside the outer footprint.
        c = math.cos(-rect.yaw_rad)
        s = math.sin(-rect.yaw_rad)

        def _inward_distances(xy: np.ndarray) -> np.ndarray:
            dx = xy[:, 0] - rect.center_xy[0]
            dy = xy[:, 1] - rect.center_xy[1]
            lx = c * dx - s * dy
            ly = s * dx + c * dy
            return np.minimum(0.5 * rect.length_m - np.abs(lx), 0.5 * rect.width_m - np.abs(ly))

        top_inward = _inward_distances(top_points[:, :2])
        wall_p98 = float(np.percentile(top_inward, 98.0)) if len(top_inward) else 0.0
        hollow_limit = min(0.03, 0.25 * min(rect.length_m, rect.width_m))
        hollow = wall_p98 <= hollow_limit and wall_p98 >= 0.0015
        if hollow:
            wall_thickness = float(
                max(
                    0.002,
                    min(wall_p98, float(geom_cfg.container_wall_thickness_tolerance_m) + 0.02),
                )
            )
            wall_thickness = float(min(wall_thickness, 0.03))
            all_inward = _inward_distances(points[:, :2])
            floor_mask = (
                (all_inward > wall_thickness + 0.003)
                & (heights > 0.0015)
                & (heights < top_height - float(config.spatial.inside_below_rim_min_m))
            )
            floor_points = points[floor_mask]
            floor_heights = heights[floor_mask]
            interior_flags: list[str] = []
            if len(floor_points) >= int(geom_cfg.min_interior_points):
                floor_h = float(np.median(floor_heights))
                bottom_t = float(max(0.0, min(floor_h, top_height * 0.5)))
                interior_source = "observed_interior_floor"
                interior_conf = 0.85
            else:
                bottom_t = float(geom_cfg.container_bottom_thickness_m)
                floor_h = bottom_t
                interior_source = "configured_bottom_prior"
                interior_conf = 0.4
                interior_flags.append("interior_floor_inferred_from_prior")
            inner_length = max(0.002, rect.length_m - 2.0 * wall_thickness)
            inner_width = max(0.002, rect.width_m - 2.0 * wall_thickness)
            interior = InteriorGeometry(
                valid=True,
                shape="box",
                center_xy=rect.center_xy,
                yaw_rad=rect.yaw_rad,
                inner_length_m=float(inner_length),
                inner_width_m=float(inner_width),
                floor_height_m=float(max(0.0, floor_h)),
                rim_height_m=float(top_height),
                wall_thickness_m=float(wall_thickness),
                bottom_thickness_m=float(bottom_t),
                confidence=float(interior_conf),
                source=interior_source,
                flags=interior_flags,
            )
            measured["wall_thickness_m"] = float(wall_thickness)
            measured["rim_inward_p98_m"] = float(wall_p98)
        else:
            flags.append("hollow_container_not_supported_by_depth")
            interior = None
            if container_kind == "container":
                # Keep the physical occupancy conservative even when the depth
                # evidence does not resolve an interior cavity.
                interior = InteriorGeometry(
                    valid=False,
                    shape="box",
                    center_xy=rect.center_xy,
                    yaw_rad=rect.yaw_rad,
                    rim_height_m=float(top_height),
                    confidence=0.0,
                    source="unsupported",
                    flags=["hollow_interior_unresolved"],
                )
    else:
        # Box-like categories (cube, rectangular_block, block, obstacle, unknown).
        shape = "box"
        try:
            rect = minimum_area_rectangle_2d(top_points[:, :2])
        except Exception:  # noqa: BLE001
            return ObjectGeometry(
                valid=False,
                shape="unknown",
                rejection_reasons=[REASON_FIT_FAILED],
                flags=flags + ["footprint_rectangle_failed"],
                point_count=int(len(points)),
                point_cloud_summary=summary,
            )
        height = top_height
        footprint_center = rect.center_xy
        footprint_yaw = rect.yaw_rad
        footprint_length = rect.length_m
        footprint_width = rect.width_m
        footprint_area = rect.area_m2
        size_xyz = (rect.length_m, rect.width_m, height)
        center = (
            float(rect.center_xy[0]),
            float(rect.center_xy[1]),
            _support_z_at(support_plane, rect.center_xy[0], rect.center_xy[1]) + 0.5 * height,
        )
        ratio = max(rect.length_m, rect.width_m) / max(min(rect.length_m, rect.width_m), 1e-9)
        if label_l == "cube":
            yaw_observable = True
            yaw_period = math.pi / 2.0
            yaw_rad = canonical_yaw(rect.yaw_rad, yaw_period)
            orientation_xyzw = matrix_to_quaternion_xyzw(rotation_from_yaw(yaw_rad))
            flags.append("square_symmetry_yaw_period_pi_over_2")
        elif ratio >= float(geom_cfg.yaw_observability_min_extent_ratio):
            yaw_observable = True
            yaw_period = math.pi
            yaw_rad = canonical_yaw(rect.yaw_rad, yaw_period)
            orientation_xyzw = matrix_to_quaternion_xyzw(rotation_from_yaw(yaw_rad))
        else:
            yaw_observable = True
            yaw_period = math.pi / 2.0
            yaw_rad = canonical_yaw(rect.yaw_rad, yaw_period)
            orientation_xyzw = matrix_to_quaternion_xyzw(rotation_from_yaw(yaw_rad))
            flags.append("near_square_footprint_yaw_period_pi_over_2")
        measured_bottom = 0.0
        support_surface = "table"
        inferred["center_z_from_support_plane"] = True
        measured["footprint_rectangle_length_m"] = float(rect.length_m)
        measured["footprint_rectangle_width_m"] = float(rect.width_m)

    if shape != "visual_region":
        min_extent = min(footprint_length, footprint_width)
        max_extent = max(footprint_length, footprint_width)
        if (
            min_extent < float(geom_cfg.min_footprint_extent_m)
            or max_extent > float(geom_cfg.max_footprint_extent_m)
            or size_xyz[2] < float(geom_cfg.min_object_height_m)
        ):
            return ObjectGeometry(
                valid=False,
                shape=shape,
                rejection_reasons=[REASON_INVALID_FOOTPRINT, REASON_INVALID_HEIGHT],
                flags=flags,
                point_count=int(len(points)),
                point_cloud_summary=summary,
            )
    quality, pos_unc, dim_unc = _quality_and_uncertainty(
        cloud=cloud,
        config=geom_cfg,
        fit_residual_m=float(fit_residual),
        fit_max_rms_m=float(fit_max_rms),
        pixel_scale_m=pixel_scale_m,
        partial=partial,
        flags=flags,
        shape=shape,
    )
    if shape in ("sphere", "cylinder", "cup", "elongated"):
        candidate_graspable_width = float(min(footprint_length, footprint_width))
    elif shape in ("box", "container", "tray"):
        candidate_graspable_width = float(min(footprint_length, footprint_width))
    else:
        candidate_graspable_width = float(min(footprint_length, footprint_width))
    volume = float(chamber_volume_from_size(size_xyz))
    if shape in ("sphere", "cylinder", "cup"):
        footprint_area = float(
            math.pi
            * 0.25
            * min(footprint_length, footprint_width)
            * max(footprint_length, footprint_width)
        )
    volume = float(
        volume if shape != "sphere" else (4.0 / 3.0) * math.pi * (size_xyz[0] * 0.5) ** 3
    )
    if shape == "cylinder" or shape == "cup":
        volume = float(math.pi * (0.5 * size_xyz[0]) ** 2 * size_xyz[2])
    orientation = orientation_xyzw
    return ObjectGeometry(
        valid=True,
        shape=shape,
        rejection_reasons=[],
        flags=flags,
        center_xyz=tuple(float(v) for v in center),  # type: ignore[arg-type]
        orientation_xyzw=tuple(float(v) for v in orientation),  # type: ignore[arg-type]
        yaw_rad=float(yaw_rad),
        yaw_observable=bool(yaw_observable),
        yaw_period_rad=float(yaw_period),
        size_xyz=tuple(float(v) for v in size_xyz),  # type: ignore[arg-type]
        footprint_center_xy=tuple(float(v) for v in footprint_center),  # type: ignore[arg-type]
        footprint_yaw_rad=float(footprint_yaw),
        footprint_length_m=float(footprint_length),
        footprint_width_m=float(footprint_width),
        footprint_area_m2=float(footprint_area),
        volume_m3=float(volume),
        height_m=float(size_xyz[2]),
        top_height_above_support_m=float(top_height),
        measured_lowest_height_m=float(lowest_height),
        bottom_height_above_support_m=float(measured_bottom),
        support_surface=support_surface,
        geometry_quality=float(quality),
        position_uncertainty_m=pos_unc,
        dimension_uncertainty_m=dim_unc,
        position_uncertainty_scalar_m=max(pos_unc),
        dimension_uncertainty_scalar_m=max(dim_unc),
        partial_observation=bool(partial),
        occlusion_boundary_fraction=float(occlusion_boundary_fraction),
        border_truncated=bool(border_truncated),
        fit_residual_m=float(fit_residual),
        candidate_graspable_width_m=float(candidate_graspable_width),
        interior=interior,
        measured_quantities=measured,
        inferred_quantities=inferred,
        point_count=int(len(points)),
        point_cloud_summary=summary,
    )


def support_z_at_xy(plane: PlaneEstimate, x: float, y: float) -> float:
    return _support_z_at(plane, float(x), float(y))


def adjust_geometry_support(
    geometry: ObjectGeometry,
    *,
    support_plane: PlaneEstimate,
    bottom_height_m: float,
    support_surface: str,
) -> ObjectGeometry:
    center_xy = geometry.center_xyz[:2]
    plane_z = _support_z_at(support_plane, center_xy[0], center_xy[1])
    return geometry.with_support_bottom(bottom_height_m, support_surface, support_plane_z=plane_z)


def footprint_iou(
    first: MinimumAreaRectangle | ObjectGeometry,
    second: MinimumAreaRectangle | ObjectGeometry,
) -> float:
    """Approximate footprint IoU via local grid sampling of both oriented rectangles."""

    def _params(
        item: MinimumAreaRectangle | ObjectGeometry,
    ) -> tuple[np.ndarray, float, float, float]:
        if isinstance(item, MinimumAreaRectangle):
            return (
                np.asarray(item.center_xy, dtype=float),
                item.yaw_rad,
                item.length_m,
                item.width_m,
            )
        return (
            np.asarray(item.footprint_center_xy, dtype=float),
            item.footprint_yaw_rad,
            item.footprint_length_m,
            item.footprint_width_m,
        )

    c1, yaw1, l1, w1 = _params(first)
    c2, yaw2, l2, w2 = _params(second)
    if min(l1, w1, l2, w2) <= 0.0:
        return 0.0
    # Sample a fixed grid over the intersection bounding box in first local frame.
    corners_world = []
    for yaw, length, width, center in ((yaw1, l1, w1, c1), (yaw2, l2, w2, c2)):
        cc = math.cos(yaw)
        ss = math.sin(yaw)
        for sx in (-0.5, 0.5):
            for sy in (-0.5, 0.5):
                corners_world.append(
                    center
                    + np.array(
                        [cc * sx * length - ss * sy * width, ss * sx * length + cc * sy * width]
                    )
                )
    corners = np.asarray(corners_world)
    minimum = corners.min(axis=0)
    maximum = corners.max(axis=0)
    extent = maximum - minimum
    if np.any(extent <= 1e-9):
        return 0.0
    grid_n = 40
    xs = np.linspace(minimum[0], maximum[0], grid_n)
    ys = np.linspace(minimum[1], maximum[1], grid_n)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    def _inside(center: np.ndarray, yaw: float, length: float, width: float) -> np.ndarray:
        dx = pts[:, 0] - center[0]
        dy = pts[:, 1] - center[1]
        cc = math.cos(-yaw)
        ss = math.sin(-yaw)
        lx = cc * dx - ss * dy
        ly = ss * dx + cc * dy
        return (np.abs(lx) <= 0.5 * length) & (np.abs(ly) <= 0.5 * width)

    inside1 = _inside(c1, yaw1, l1, w1)
    inside2 = _inside(c2, yaw2, l2, w2)
    union = int((inside1 | inside2).sum())
    if union == 0:
        return 0.0
    return float((inside1 & inside2).sum() / union)


def point_inside_object_footprint(
    xy: tuple[float, float], geometry: ObjectGeometry, *, margin_m: float = 0.0
) -> bool:
    c = math.cos(-geometry.footprint_yaw_rad)
    s = math.sin(-geometry.footprint_yaw_rad)
    dx = float(xy[0]) - geometry.footprint_center_xy[0]
    dy = float(xy[1]) - geometry.footprint_center_xy[1]
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return (
        abs(lx) <= 0.5 * geometry.footprint_length_m + margin_m
        and abs(ly) <= 0.5 * geometry.footprint_width_m + margin_m
    )


def points_in_object_volume(
    points: np.ndarray, geometry: ObjectGeometry, *, margin_m: float = 0.0
) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    c = math.cos(-geometry.footprint_yaw_rad)
    s = math.sin(-geometry.footprint_yaw_rad)
    dx = pts[:, 0] - geometry.center_xyz[0]
    dy = pts[:, 1] - geometry.center_xyz[1]
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    half_length = 0.5 * geometry.footprint_length_m + margin_m
    half_width = 0.5 * geometry.footprint_width_m + margin_m
    half_height = 0.5 * geometry.height_m + margin_m
    dz = pts[:, 2] - geometry.center_xyz[2]
    return (np.abs(lx) <= half_length) & (np.abs(ly) <= half_width) & (np.abs(dz) <= half_height)


def yaw_difference_modulo(estimated: float, reference: float, period_rad: float) -> float:
    return yaw_error_modulo(estimated, reference, period_rad)
