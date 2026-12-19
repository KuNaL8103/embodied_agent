"""Deterministic depth-derived table/support plane estimation.

The configured static table geometry is used as a bounded region-of-interest and
consistency prior, never as a silent replacement for a failed depth estimate
unless explicit configuration enables an explicitly labeled fallback.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .configuration import TablePlaneConfig
from .geometry import CameraModel, GeometryError, RigidTransform, backproject_depth_world

PLANE_VALID = "VALID"
PLANE_FALLBACK_PRIOR = "FALLBACK_PRIOR"
PLANE_NO_CANDIDATES = "NO_CANDIDATE_POINTS"
PLANE_FAILED_POINTS = "FAILED_INSUFFICIENT_POINTS"
PLANE_FAILED_INLIERS = "FAILED_INSUFFICIENT_INLIERS"
PLANE_PRIOR_CONFLICT = "STATIC_PRIOR_CONFLICT"
PLANE_FAILED_NORMAL = "FAILED_NORMAL_ORIENTATION"
PLANE_FAILED_CONFIDENCE = "FAILED_LOW_CONFIDENCE"
PLANE_FAILED_RESIDUAL = "FAILED_RESIDUAL"
PLANE_DISABLED = "DISABLED"


@dataclass
class PlaneEstimate:
    valid: bool
    status: str
    normal_world: tuple[float, float, float]
    point_world: tuple[float, float, float]
    offset_m: float
    table_top_z_m: float
    inlier_count: int
    candidate_count: int
    inlier_ratio: float
    rms_residual_m: float
    p90_residual_m: float
    confidence: float
    source: str
    prior_consistent: bool
    prior_checks: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    inlier_points_world: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    timing_s: float = 0.0

    def signed_distance_m(self, points: np.ndarray) -> np.ndarray:
        normal = np.asarray(self.normal_world, dtype=float)
        offset = float(self.offset_m)
        return np.asarray(points, dtype=float) @ normal - offset

    def height_above_plane_m(self, points: np.ndarray) -> np.ndarray:
        return self.signed_distance_m(points)

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "status": self.status,
            "normal_world": [float(v) for v in self.normal_world],
            "point_world": [float(v) for v in self.point_world],
            "offset_m": float(self.offset_m),
            "table_top_z_m": float(self.table_top_z_m),
            "inlier_count": int(self.inlier_count),
            "candidate_count": int(self.candidate_count),
            "inlier_ratio": float(self.inlier_ratio),
            "rms_residual_m": float(self.rms_residual_m),
            "p90_residual_m": float(self.p90_residual_m),
            "confidence": float(self.confidence),
            "source": self.source,
            "prior_consistent": bool(self.prior_consistent),
            "prior_checks": dict(self.prior_checks),
            "flags": list(self.flags),
            "timing_s": float(self.timing_s),
        }


def _failed_plane(
    config: TablePlaneConfig,
    status: str,
    *,
    candidate_count: int = 0,
    inlier_count: int = 0,
    timing_s: float = 0.0,
    prior_checks: dict[str, Any] | None = None,
    flags: list[str] | None = None,
    normal: tuple[float, float, float] | None = None,
    point: tuple[float, float, float] | None = None,
) -> PlaneEstimate:
    prior_normal = tuple(float(v) for v in config.normal_world)
    prior_point = (
        float(config.center_m[0]),
        float(config.center_m[1]),
        float(config.top_surface_z_m),
    )
    chosen_normal = normal or prior_normal
    chosen_point = point or prior_point
    offset = float(np.dot(np.asarray(chosen_normal), np.asarray(chosen_point)))
    return PlaneEstimate(
        valid=False,
        status=status,
        normal_world=tuple(float(v) for v in chosen_normal),  # type: ignore[arg-type]
        point_world=tuple(float(v) for v in chosen_point),  # type: ignore[arg-type]
        offset_m=offset,
        table_top_z_m=float(chosen_point[2]),
        inlier_count=int(inlier_count),
        candidate_count=int(candidate_count),
        inlier_ratio=float(inlier_count / candidate_count) if candidate_count else 0.0,
        rms_residual_m=float("inf"),
        p90_residual_m=float("inf"),
        confidence=0.0,
        source="none",
        prior_consistent=False,
        prior_checks=dict(prior_checks or {}),
        flags=list(flags or []),
        timing_s=float(timing_s),
    )


def estimate_table_plane(
    depth: np.ndarray,
    camera: CameraModel,
    transform_world_optical: RigidTransform,
    config: TablePlaneConfig,
    *,
    depth_min_m: float = 0.05,
    depth_max_m: float = 5.0,
) -> PlaneEstimate:
    started = time.perf_counter()
    if not config.enabled:
        return _failed_plane(config, PLANE_DISABLED, timing_s=time.perf_counter() - started)
    try:
        points_world, valid = backproject_depth_world(depth, camera, transform_world_optical)
    except GeometryError as exc:
        return _failed_plane(
            config,
            PLANE_FAILED_POINTS,
            flags=[exc.code],
            timing_s=time.perf_counter() - started,
        )
    depth_cube = np.asarray(depth, dtype=np.float64)
    valid_mask = valid & (depth_cube >= float(depth_min_m)) & (depth_cube <= float(depth_max_m))
    flat_points = points_world[valid_mask]
    if len(flat_points) == 0:
        return _failed_plane(config, PLANE_NO_CANDIDATES, timing_s=time.perf_counter() - started)
    center = np.asarray(config.center_m, dtype=float)
    half = np.asarray(config.half_extents_m, dtype=float) + float(config.support_roi_margin_m)
    roi = (
        (np.abs(flat_points[:, 0] - center[0]) <= half[0])
        & (np.abs(flat_points[:, 1] - center[1]) <= half[1])
        & (flat_points[:, 2] > 0.02)
        & (flat_points[:, 2] <= float(config.max_candidate_plane_z_m))
    )
    candidates = flat_points[roi]
    candidate_count = int(len(candidates))
    if candidate_count < int(config.min_inliers) or candidate_count < 20:
        return _failed_plane(
            config,
            PLANE_NO_CANDIDATES,
            candidate_count=candidate_count,
            timing_s=time.perf_counter() - started,
        )
    rng = np.random.default_rng(int(config.ransac_seed))
    sample_count = min(candidate_count, int(config.ransac_sample_limit_points))
    if sample_count < candidate_count:
        sample_indices = rng.choice(candidate_count, size=sample_count, replace=False)
        scoring_points = candidates[sample_indices]
    else:
        scoring_points = candidates
    best_normal: np.ndarray | None = None
    best_offset = 0.0
    best_score = -1
    threshold = float(config.ransac_distance_threshold_m)
    for _ in range(int(config.ransac_iterations)):
        sample = scoring_points[rng.choice(len(scoring_points), size=3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-9:
            continue
        normal = normal / norm
        offset = float(np.dot(normal, sample[0]))
        distance = np.abs(scoring_points @ normal - offset)
        count = int((distance <= threshold).sum())
        if count > best_score:
            best_score = count
            best_normal = normal
            best_offset = offset
    if best_normal is None:
        return _failed_plane(
            config,
            PLANE_FAILED_INLIERS,
            candidate_count=candidate_count,
            timing_s=time.perf_counter() - started,
        )
    # Orient upward relative to configured up normal (+z).
    prior_normal = np.asarray(config.normal_world, dtype=float)
    if float(np.dot(best_normal, prior_normal)) < 0.0:
        best_normal = -best_normal
        best_offset = -best_offset
    # Refit with SVD on all candidate inliers, iterating twice.
    inliers = np.zeros(candidate_count, dtype=bool)
    normal = best_normal
    offset = best_offset
    for _ in range(2):
        distance = np.abs(candidates @ normal - offset)
        inliers = distance <= threshold
        if int(inliers.sum()) < 3:
            break
        centroid = candidates[inliers].mean(axis=0)
        centered = candidates[inliers] - centroid
        covariance = centered.T @ centered / max(1, int(inliers.sum()))
        values, vectors = np.linalg.eigh(covariance)
        normal = vectors[:, int(np.argmin(values))]
        if float(np.dot(normal, prior_normal)) < 0.0:
            normal = -normal
        offset = float(np.dot(normal, centroid))
    inlier_count = int(inliers.sum())
    if inlier_count < int(config.min_inliers) or inlier_count < 0.5 * int(config.min_inliers):
        return _failed_plane(
            config,
            PLANE_FAILED_INLIERS,
            candidate_count=candidate_count,
            inlier_count=inlier_count,
            normal=tuple(float(v) for v in normal),  # type: ignore[arg-type]
            timing_s=time.perf_counter() - started,
        )
    inlier_points = candidates[inliers]
    residuals = np.abs(inlier_points @ normal - offset)
    rms = float(np.sqrt(np.mean(residuals**2)))
    p90 = float(np.percentile(residuals, 90))
    inlier_ratio = float(inlier_count / candidate_count)
    angle_deg = float(
        math.degrees(
            math.acos(
                max(
                    -1.0,
                    min(1.0, float(abs(np.dot(normal, prior_normal)))),
                )
            )
        )
    )
    table_top_z = (
        float(offset / normal[2]) if abs(normal[2]) > 1e-6 else float(inlier_points[:, 2].mean())
    )
    height_error = abs(table_top_z - float(config.top_surface_z_m))
    prior_checks = {
        "normal_angle_deg": angle_deg,
        "normal_angle_tolerance_deg": float(config.normal_angle_tolerance_deg),
        "table_top_z_m": table_top_z,
        "prior_top_surface_z_m": float(config.top_surface_z_m),
        "height_error_m": height_error,
        "height_tolerance_m": float(config.height_tolerance_m),
    }
    normal_ok = angle_deg <= float(config.normal_angle_tolerance_deg)
    height_ok = height_error <= float(config.height_tolerance_m)
    prior_consistent = bool(normal_ok and height_ok)
    prior_checks["normal_ok"] = bool(normal_ok)
    prior_checks["height_ok"] = bool(height_ok)
    residual_score = math.exp(-rms / max(threshold, 1e-6))
    ratio_score = min(1.0, inlier_ratio / 0.25)
    coverage_score = min(1.0, inlier_count / max(1, int(config.min_inliers)))
    confidence = float(
        max(0.0, min(1.0, 0.45 * ratio_score + 0.30 * residual_score + 0.25 * coverage_score))
    )
    if not prior_consistent:
        if config.allow_static_prior_fallback:
            prior_point = (
                float(config.center_m[0]),
                float(config.center_m[1]),
                float(config.top_surface_z_m),
            )
            prior_offset = float(np.dot(prior_normal, np.asarray(prior_point)))
            return PlaneEstimate(
                valid=True,
                status=PLANE_FALLBACK_PRIOR,
                normal_world=tuple(float(v) for v in prior_normal),  # type: ignore[arg-type]
                point_world=prior_point,
                offset_m=prior_offset,
                table_top_z_m=float(config.top_surface_z_m),
                inlier_count=inlier_count,
                candidate_count=candidate_count,
                inlier_ratio=inlier_ratio,
                rms_residual_m=rms,
                p90_residual_m=p90,
                confidence=float(confidence * 0.5),
                source="static_prior_fallback",
                prior_consistent=False,
                prior_checks=prior_checks,
                flags=["depth_plane_conflicted_with_static_prior", "explicit_prior_fallback"],
                timing_s=time.perf_counter() - started,
            )
        return PlaneEstimate(
            valid=False,
            status=PLANE_PRIOR_CONFLICT,
            normal_world=tuple(float(v) for v in normal),  # type: ignore[arg-type]
            point_world=tuple(float(v) for v in inlier_points.mean(axis=0)),  # type: ignore[arg-type]
            offset_m=offset,
            table_top_z_m=table_top_z,
            inlier_count=inlier_count,
            candidate_count=candidate_count,
            inlier_ratio=inlier_ratio,
            rms_residual_m=rms,
            p90_residual_m=p90,
            confidence=confidence,
            source="depth_ransac",
            prior_consistent=False,
            prior_checks=prior_checks,
            flags=["static_prior_conflict"],
            timing_s=time.perf_counter() - started,
        )
    flags: list[str] = []
    if rms > float(config.residual_p90_max_m):
        flags.append("high_plane_residual_rms")
    if p90 > float(config.residual_p90_max_m):
        flags.append("high_plane_residual_p90")
    if confidence < float(config.confidence_threshold):
        flags.append("low_plane_confidence")
    valid_plane = (
        confidence >= float(config.confidence_threshold)
        and p90 <= float(config.residual_p90_max_m)
        and rms <= float(config.residual_p90_max_m)
    )
    if not valid_plane:
        return PlaneEstimate(
            valid=False,
            status=(
                PLANE_FAILED_RESIDUAL
                if (
                    rms > float(config.residual_p90_max_m) or p90 > float(config.residual_p90_max_m)
                )
                else PLANE_FAILED_CONFIDENCE
            ),
            normal_world=tuple(float(v) for v in normal),  # type: ignore[arg-type]
            point_world=tuple(float(v) for v in inlier_points.mean(axis=0)),  # type: ignore[arg-type]
            offset_m=offset,
            table_top_z_m=table_top_z,
            inlier_count=inlier_count,
            candidate_count=candidate_count,
            inlier_ratio=inlier_ratio,
            rms_residual_m=rms,
            p90_residual_m=p90,
            confidence=confidence,
            source="depth_ransac",
            prior_consistent=True,
            prior_checks=prior_checks,
            flags=flags,
            timing_s=time.perf_counter() - started,
        )
    return PlaneEstimate(
        valid=True,
        status=PLANE_VALID,
        normal_world=tuple(float(v) for v in normal),  # type: ignore[arg-type]
        point_world=tuple(float(v) for v in inlier_points.mean(axis=0)),  # type: ignore[arg-type]
        offset_m=offset,
        table_top_z_m=table_top_z,
        inlier_count=inlier_count,
        candidate_count=candidate_count,
        inlier_ratio=inlier_ratio,
        rms_residual_m=rms,
        p90_residual_m=p90,
        confidence=confidence,
        source="depth_ransac",
        prior_consistent=True,
        prior_checks=prior_checks,
        flags=flags,
        inlier_points_world=np.ascontiguousarray(inlier_points, dtype=float),
        timing_s=time.perf_counter() - started,
    )
