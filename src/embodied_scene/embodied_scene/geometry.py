"""Calibrated RGB-D back-projection, instance point-cloud extraction and 3D fitting.

Conventions
-----------
* Camera intrinsics come from the synchronized ``CameraInfo`` message. Pixels use
  the documented integer pixel-center convention with ``cx = (W - 1) / 2`` for
  the configured simulator camera, but arbitrary calibrated intrinsics are used
  through ``CameraModel``.
* Optical frame follows REP-104: +x right, +y down, +z forward. Metric depth is
  z-depth along the optical +z axis in meters.
* Back-projection uses the exact formula ``X = (u - cx) * z / fx``,
  ``Y = (v - cy) * z / fy``, ``Z = z``.
* World points are obtained with an explicit timestamp-correct rigid transform
  ``p_world = R_world_optical @ p_optical + t_world_optical``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .configuration import PointCloudConfig


def sample_point_cloud_deterministic(points: np.ndarray, max_points: int = 96) -> list[list[float]]:
    """Bounded deterministic farthest-point sample for downstream grasp geometry."""

    cloud = np.asarray(points, dtype=float)
    limit = max(1, int(max_points))
    if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) == 0:
        return []
    finite = cloud[np.isfinite(cloud).all(axis=1)]
    if len(finite) == 0:
        return []
    # Deterministic ordering before sampling.
    order = np.lexsort((finite[:, 2], finite[:, 1], finite[:, 0]))
    ordered = finite[order]
    if len(ordered) <= limit:
        selected = ordered
    else:
        selected_indices = [0]
        distances = np.sum((ordered - ordered[0]) ** 2, axis=1)
        for _ in range(1, limit):
            index = int(np.argmax(distances))
            selected_indices.append(index)
            distances = np.minimum(distances, np.sum((ordered - ordered[index]) ** 2, axis=1))
        selected = ordered[np.asarray(sorted(selected_indices), dtype=int)]
    return [[round(float(v), 5) for v in row] for row in selected]


class GeometryError(ValueError):
    """Structured geometry error with a machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = str(code)
        self.message = str(message)


# Geometry rejection reason codes (also recorded in object nodes and verification).
REASON_EMPTY_MASK = "EMPTY_MASK"
REASON_INVALID_MASK = "INVALID_MASK"
REASON_MASK_TOO_SMALL = "MASK_AREA_TOO_SMALL"
REASON_NO_VALID_DEPTH = "NO_VALID_DEPTH"
REASON_INSUFFICIENT_DEPTH = "INSUFFICIENT_VALID_DEPTH"
REASON_INSUFFICIENT_POINTS = "INSUFFICIENT_POINTS"
REASON_NO_CONNECTED_CLUSTER = "NO_CONNECTED_CLUSTER"
REASON_INSUFFICIENT_CLUSTER = "INSUFFICIENT_CLUSTER_POINTS"
REASON_INVALID_HEIGHT = "INVALID_HEIGHT"
REASON_INVALID_FOOTPRINT = "INVALID_FOOTPRINT"
REASON_FLAT_GEOMETRY = "FLAT_GEOMETRY"
REASON_SUPPORT_PLANE_INVALID = "SUPPORT_PLANE_INVALID"
REASON_FIT_FAILED = "FIT_FAILED"


# --------------------------------------------------------------------- math utils
def normalize_quaternion_xyzw(quat: Any) -> tuple[float, float, float, float]:
    values = [float(v) for v in quat]
    if len(values) != 4 or any(not math.isfinite(v) for v in values):
        raise GeometryError("INVALID_QUATERNION", "quaternion must contain four finite numbers")
    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 1e-12:
        raise GeometryError("INVALID_QUATERNION", "quaternion norm is zero")
    x, y, z, w = (v / norm for v in values)
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    return (x, y, z, w)


def quaternion_xyzw_to_matrix(quat: Any) -> np.ndarray:
    x, y, z, w = normalize_quaternion_xyzw(quat)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def matrix_to_quaternion_xyzw(matrix: np.ndarray) -> tuple[float, float, float, float]:
    m = np.asarray(matrix, dtype=float)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        raise GeometryError("INVALID_ROTATION", "rotation matrix must be finite 3x3")
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return normalize_quaternion_xyzw((x, y, z, w))


def rotation_from_yaw(yaw_rad: float) -> np.ndarray:
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def yaw_from_rotation(matrix: np.ndarray) -> float:
    m = np.asarray(matrix, dtype=float)
    return float(math.atan2(m[1, 0], m[0, 0]))


def rotation_angle_between(first: np.ndarray, second: np.ndarray) -> float:
    relative = np.asarray(first, dtype=float).T @ np.asarray(second, dtype=float)
    sine = 0.5 * float(
        np.linalg.norm(
            [
                relative[2, 1] - relative[1, 2],
                relative[0, 2] - relative[2, 0],
                relative[1, 0] - relative[0, 1],
            ]
        )
    )
    cosine = 0.5 * float(np.trace(relative) - 1.0)
    return float(math.atan2(sine, max(-1.0, min(1.0, cosine))))


def canonical_yaw(yaw_rad: float, period_rad: float = math.pi) -> float:
    if period_rad <= 0.0:
        return 0.0
    half = 0.5 * period_rad
    return float((float(yaw_rad) + half) % period_rad - half)


def yaw_error_modulo(estimated: float, reference: float, period_rad: float) -> float:
    if period_rad <= 0.0:
        return 0.0
    delta = (float(estimated) - float(reference) + 0.5 * period_rad) % period_rad - 0.5 * period_rad
    return abs(float(delta))


@dataclass(frozen=True)
class RigidTransform:
    """Rigid transform ``p_target = rotation @ p_source + translation``."""

    translation_m: tuple[float, float, float]
    rotation: np.ndarray
    source_frame: str
    target_frame: str

    def __post_init__(self) -> None:
        translation = tuple(float(v) for v in self.translation_m)
        if len(translation) != 3 or any(not math.isfinite(v) for v in translation):
            raise GeometryError("INVALID_TRANSFORM", "translation must be three finite values")
        rotation = np.asarray(self.rotation, dtype=float)
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise GeometryError("INVALID_TRANSFORM", "rotation must be finite 3x3")
        if (
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or np.linalg.det(rotation) < 0.999
        ):
            raise GeometryError("INVALID_TRANSFORM", "rotation is not a proper orthonormal matrix")
        object.__setattr__(self, "translation_m", translation)  # type: ignore[arg-type]
        object.__setattr__(self, "rotation", rotation.copy())

    @classmethod
    def identity(cls, frame: str, target_frame: str | None = None) -> RigidTransform:
        return cls((0.0, 0.0, 0.0), np.eye(3), frame, target_frame or frame)

    @classmethod
    def from_pose(
        cls,
        translation_m: Any,
        orientation_xyzw: Any,
        *,
        source_frame: str,
        target_frame: str,
    ) -> RigidTransform:
        return cls(
            tuple(float(v) for v in translation_m),  # type: ignore[arg-type]
            quaternion_xyzw_to_matrix(orientation_xyzw),
            source_frame,
            target_frame,
        )

    def apply(self, points: np.ndarray) -> np.ndarray:
        array = np.asarray(points, dtype=float)
        return array @ self.rotation.T + np.asarray(self.translation_m, dtype=float)

    def inverse(self) -> RigidTransform:
        rotation = self.rotation.T
        translation = -(rotation @ np.asarray(self.translation_m, dtype=float))
        return RigidTransform(
            tuple(float(v) for v in translation),  # type: ignore[arg-type]
            rotation,
            self.target_frame,
            self.source_frame,
        )

    def compose(self, other: RigidTransform) -> RigidTransform:
        if self.source_frame != other.target_frame:
            raise GeometryError(
                "FRAME_MISMATCH",
                f"cannot compose {self.source_frame}<-{self.target_frame} with "
                f"{other.source_frame}<-{other.target_frame}",
            )
        rotation = self.rotation @ other.rotation
        translation = self.rotation @ np.asarray(other.translation_m) + np.asarray(
            self.translation_m
        )
        return RigidTransform(
            tuple(float(v) for v in translation),  # type: ignore[arg-type]
            rotation,
            other.source_frame,
            self.target_frame,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "translation_m": [float(v) for v in self.translation_m],
            "orientation_xyzw": list(matrix_to_quaternion_xyzw(self.rotation)),
            "source_frame": self.source_frame,
            "target_frame": self.target_frame,
        }


def validate_transform_between(
    transform: Any,
    *,
    source_frame: str,
    target_frame: str,
) -> RigidTransform:
    if not isinstance(transform, RigidTransform):
        raise GeometryError("INVALID_TRANSFORM", "timestamp-correct rigid transform is required")
    if transform.source_frame != source_frame or transform.target_frame != target_frame:
        raise GeometryError(
            "FRAME_MISMATCH",
            f"transform frames {transform.source_frame}->{transform.target_frame} do not match "
            f"required {source_frame}->{target_frame}",
        )
    return transform


# ------------------------------------------------------------------- calibration
@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    frame_id: str
    distortion_model: str = "plumb_bob"
    distortion: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_camera_info(
        cls,
        info: dict[str, Any],
        *,
        expected_width: int,
        expected_height: int,
        expected_frame_id: str | None = None,
    ) -> CameraModel:
        if not isinstance(info, dict):
            raise GeometryError("INVALID_CALIBRATION", "camera info must be a mapping")
        try:
            width = int(info["width"])
            height = int(info["height"])
            k = [float(v) for v in info["k"]]
            p = [float(v) for v in info.get("p", k[:6] + [0.0, 0.0, k[0] * 0 + 1.0, 0.0])]
            d = [float(v) for v in info.get("d", [0.0, 0.0, 0.0, 0.0, 0.0])]
        except (KeyError, TypeError, ValueError) as exc:
            raise GeometryError("INVALID_CALIBRATION", f"malformed camera info: {exc}") from exc
        if width != int(expected_width) or height != int(expected_height):
            raise GeometryError(
                "CALIBRATION_DIMENSION_MISMATCH",
                f"calibration {width}x{height} does not match image "
                f"{expected_width}x{expected_height}",
            )
        if len(k) != 9 or len(p) < 12:
            raise GeometryError("INVALID_CALIBRATION", "camera info K/P have invalid lengths")
        if not all(math.isfinite(v) for v in (*k, *p, *d)):
            raise GeometryError("INVALID_CALIBRATION", "camera info contains non-finite values")
        if k[0] <= 0.0 or k[4] <= 0.0 or abs(k[1]) > 1e-9 or abs(k[3]) > 1e-9:
            raise GeometryError("INVALID_CALIBRATION", "camera focal lengths/skew are invalid")
        if abs(float(k[6])) > 1e-9 or abs(float(k[7])) > 1e-9 or abs(k[8] - 1.0) > 1e-9:
            raise GeometryError("INVALID_CALIBRATION", "camera K bottom row is not [0,0,1]")
        if any(abs(v) > 1e-9 for v in d):
            raise GeometryError(
                "UNSUPPORTED_DISTORTION",
                "scene reconstruction requires undistorted/zero distortion coefficients",
            )
        distortion_model = str(info.get("distortion_model", "plumb_bob"))
        if distortion_model not in ("plumb_bob", "rational_polynomial", ""):
            raise GeometryError(
                "UNSUPPORTED_DISTORTION", f"unsupported distortion model {distortion_model!r}"
            )
        frame_id = str(info.get("frame_id", ""))
        if expected_frame_id is not None and frame_id and frame_id != expected_frame_id:
            raise GeometryError(
                "CALIBRATION_FRAME_MISMATCH",
                f"calibration frame {frame_id!r} != image frame {expected_frame_id!r}",
            )
        fx, fy, cx, cy = float(k[0]), float(k[4]), float(k[2]), float(k[5])
        if cx < 0.0 or cy < 0.0 or cx >= width or cy >= height:
            raise GeometryError("INVALID_CALIBRATION", "principal point outside image bounds")
        return cls(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            frame_id=frame_id or str(expected_frame_id or ""),
            distortion_model=distortion_model,
            distortion=tuple(d),
        )

    def backproject_pixels(self, u: np.ndarray, v: np.ndarray, z: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=float)
        v_arr = np.asarray(v, dtype=float)
        z_arr = np.asarray(z, dtype=float)
        if u_arr.shape != v_arr.shape or u_arr.shape != z_arr.shape:
            raise GeometryError("SHAPE_MISMATCH", "pixel/depth arrays must have matching shapes")
        if not (np.isfinite(u_arr).all() and np.isfinite(v_arr).all() and np.isfinite(z_arr).all()):
            raise GeometryError("NONFINITE_INPUT", "back-projection inputs must be finite")
        if np.any(z_arr <= 0.0):
            raise GeometryError("INVALID_DEPTH", "back-projection depth must be positive")
        x = (u_arr - self.cx) * z_arr / self.fx
        y = (v_arr - self.cy) * z_arr / self.fy
        return np.stack([x, y, z_arr], axis=-1)

    def project_optical(self, points_optical: np.ndarray) -> np.ndarray:
        points = np.asarray(points_optical, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise GeometryError("SHAPE_MISMATCH", "points must be Nx3")
        z = points[:, 2]
        if np.any(z <= 0.0):
            raise GeometryError("INVALID_DEPTH", "points must lie in front of camera")
        u = self.fx * points[:, 0] / z + self.cx
        v = self.fy * points[:, 1] / z + self.cy
        return np.stack([u, v], axis=-1)


def backproject_depth_world(
    depth: np.ndarray,
    camera: CameraModel,
    transform_world_optical: RigidTransform,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project every pixel into the scene frame.

    Returns ``(points_world HxWx3, valid HxW)``. Invalid/non-finite/non-positive
    depths are excluded; invalid pixels have zero world points.
    """
    depth_array = np.asarray(depth)
    if depth_array.ndim != 2 or depth_array.shape != (camera.height, camera.width):
        raise GeometryError(
            "DIMENSION_MISMATCH",
            f"depth shape {depth_array.shape} != calibration {(camera.height, camera.width)}",
        )
    if not np.issubdtype(depth_array.dtype, np.floating):
        raise GeometryError("INVALID_DEPTH", "depth must be floating point metric meters")
    validate_transform_between(
        transform_world_optical,
        source_frame=camera.frame_id,
        target_frame=transform_world_optical.target_frame,
    )
    depth_f = depth_array.astype(np.float64)
    valid = np.isfinite(depth_f) & (depth_f > 0.0)
    v_grid, u_grid = np.mgrid[0 : camera.height, 0 : camera.width]
    z = np.where(valid, depth_f, 1.0)
    x = (u_grid - camera.cx) * z / camera.fx
    y = (v_grid - camera.cy) * z / camera.fy
    points_optical = np.stack([x, y, z], axis=-1)
    world = points_optical @ transform_world_optical.rotation.T + np.asarray(
        transform_world_optical.translation_m, dtype=float
    )
    world[~valid] = 0.0
    return world, valid


# ------------------------------------------------------------------ point cloud
@dataclass
class InstancePointCloud:
    """Filtered instance point cloud plus explicit geometry-quality indicators."""

    points_world: np.ndarray
    points_after_filter_before_voxel: np.ndarray
    mask_area_px: int
    eroded_mask_area_px: int
    valid_depth_pixels: int
    valid_depth_fraction: float
    raw_valid_depth_fraction: float
    points_before_filter: int
    points_after_filter: int
    outlier_fraction: float
    cluster_count: int
    dominant_cluster_points: int
    cluster_concentration: float
    secondary_cluster_fraction: float
    voxel_size_m: float
    erosion_relaxed: bool
    mean_depth_m: float
    min_depth_m: float
    max_depth_m: float
    valid: bool
    rejection_reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    stage_timings_s: dict[str, float] = field(default_factory=dict)
    points_optical_filtered: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    pixel_uv_filtered: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int64))

    def summary_dict(self) -> dict[str, Any]:
        return {
            "mask_area_px": int(self.mask_area_px),
            "eroded_mask_area_px": int(self.eroded_mask_area_px),
            "valid_depth_pixels": int(self.valid_depth_pixels),
            "valid_depth_fraction": float(self.valid_depth_fraction),
            "raw_valid_depth_fraction": float(self.raw_valid_depth_fraction),
            "points_before_filter": int(self.points_before_filter),
            "points_after_filter": int(self.points_after_filter),
            "points_after_filter_before_voxel": int(len(self.points_after_filter_before_voxel)),
            "outlier_fraction": float(self.outlier_fraction),
            "cluster_count": int(self.cluster_count),
            "dominant_cluster_points": int(self.dominant_cluster_points),
            "cluster_concentration": float(self.cluster_concentration),
            "secondary_cluster_fraction": float(self.secondary_cluster_fraction),
            "voxel_size_m": float(self.voxel_size_m),
            "erosion_relaxed": bool(self.erosion_relaxed),
            "mean_depth_m": float(self.mean_depth_m),
            "min_depth_m": float(self.min_depth_m),
            "max_depth_m": float(self.max_depth_m),
            "valid": bool(self.valid),
            "rejection_reasons": list(self.rejection_reasons),
            "flags": list(self.flags),
            "stage_timings_s": {k: float(v) for k, v in self.stage_timings_s.items()},
        }


def _binary_erosion(mask: np.ndarray, iterations: int) -> np.ndarray:
    if iterations <= 0:
        return mask
    from scipy import ndimage

    structure = np.ones((3, 3), dtype=bool)
    return ndimage.binary_erosion(mask, structure=structure, iterations=int(iterations))


def _voxel_downsample(points: np.ndarray, voxel_size_m: float) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3)
    if not (voxel_size_m > 0.0):
        return np.asarray(points, dtype=float).copy()
    keys = np.floor(np.asarray(points, dtype=float) / float(voxel_size_m)).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 3), dtype=float)
    np.add.at(sums, inverse, points)
    return sums / counts[:, None]


def _radius_outlier_mask(points: np.ndarray, mad_scale: float) -> np.ndarray:
    n = len(points)
    if n < 8:
        return np.ones(n, dtype=bool)
    from scipy.spatial import cKDTree

    k = min(5, n)
    tree = cKDTree(points)
    distances, _ = tree.query(points, k=k)
    neighbor_distance = distances[:, 1:].mean(axis=1)
    median = float(np.median(neighbor_distance))
    mad = float(np.median(np.abs(neighbor_distance - median)))
    scale = max(1.4826 * mad, 1e-6)
    threshold = median + max(0.0, float(mad_scale)) * scale
    keep = neighbor_distance <= threshold
    if keep.sum() < max(3, int(0.5 * n)):
        # Never discard more than half the points based on a tiny-cloud estimate.
        cutoff = int(max(3, math.ceil(0.5 * n)))
        order = np.argsort(neighbor_distance)
        keep = np.zeros(n, dtype=bool)
        keep[order[:cutoff]] = True
    return keep


def extract_instance_point_cloud(
    depth: np.ndarray,
    mask: np.ndarray,
    camera: CameraModel,
    transform_world_optical: RigidTransform,
    *,
    point_config: PointCloudConfig,
    depth_min_m: float = 0.05,
    depth_max_m: float = 5.0,
) -> InstancePointCloud:
    """Extract and filter object-specific depth points for a binary instance mask."""

    import time

    timings: dict[str, float] = {}
    started = time.perf_counter()
    depth_array = np.asarray(depth)
    mask_array = np.asarray(mask)
    if depth_array.ndim != 2 or depth_array.shape != (camera.height, camera.width):
        raise GeometryError(
            "DIMENSION_MISMATCH",
            f"depth shape {depth_array.shape} != calibration {(camera.height, camera.width)}",
        )
    if mask_array.shape != depth_array.shape:
        raise GeometryError(
            "MASK_DIMENSION_MISMATCH",
            f"mask shape {mask_array.shape} != depth shape {depth_array.shape}",
        )
    if mask_array.dtype != np.bool_:
        if not np.issubdtype(mask_array.dtype, np.integer) or not np.all(
            (mask_array == 0) | (mask_array == 1)
        ):
            raise GeometryError("INVALID_MASK", "mask must be boolean or 0/1 values")
        mask_bool = mask_array.astype(bool)
    else:
        mask_bool = mask_array
    if int(mask_bool.sum()) > int(point_config.max_mask_pixels):
        raise GeometryError("MASK_TOO_LARGE", "mask exceeds configured pixel bound")
    mask_area = int(mask_bool.sum())
    if mask_area == 0:
        return InstancePointCloud(
            points_world=np.zeros((0, 3)),
            points_after_filter_before_voxel=np.zeros((0, 3)),
            mask_area_px=0,
            eroded_mask_area_px=0,
            valid_depth_pixels=0,
            valid_depth_fraction=0.0,
            raw_valid_depth_fraction=0.0,
            points_before_filter=0,
            points_after_filter=0,
            outlier_fraction=0.0,
            cluster_count=0,
            dominant_cluster_points=0,
            cluster_concentration=0.0,
            secondary_cluster_fraction=0.0,
            voxel_size_m=float(point_config.voxel_size_m),
            erosion_relaxed=False,
            mean_depth_m=0.0,
            min_depth_m=0.0,
            max_depth_m=0.0,
            valid=False,
            rejection_reasons=[REASON_EMPTY_MASK],
            stage_timings_s={"extract_total_s": time.perf_counter() - started},
        )
    if mask_area < int(point_config.min_valid_depth_pixels):
        return InstancePointCloud(
            points_world=np.zeros((0, 3)),
            points_after_filter_before_voxel=np.zeros((0, 3)),
            mask_area_px=mask_area,
            eroded_mask_area_px=0,
            valid_depth_pixels=0,
            valid_depth_fraction=0.0,
            raw_valid_depth_fraction=0.0,
            points_before_filter=0,
            points_after_filter=0,
            outlier_fraction=0.0,
            cluster_count=0,
            dominant_cluster_points=0,
            cluster_concentration=0.0,
            secondary_cluster_fraction=0.0,
            voxel_size_m=float(point_config.voxel_size_m),
            erosion_relaxed=False,
            mean_depth_m=0.0,
            min_depth_m=0.0,
            max_depth_m=0.0,
            valid=False,
            rejection_reasons=[REASON_MASK_TOO_SMALL],
            stage_timings_s={"extract_total_s": time.perf_counter() - started},
        )
    erosion = (
        int(point_config.small_mask_erosion_pixels)
        if mask_area < int(point_config.small_mask_area_px)
        else int(point_config.mask_erosion_pixels)
    )
    erosion_relaxed = False
    eroded = _binary_erosion(mask_bool, erosion)
    min_eroded = max(int(point_config.min_valid_depth_pixels), int(0.35 * mask_area))
    while erosion > 0 and int(eroded.sum()) < min_eroded:
        erosion -= 1
        erosion_relaxed = True
        eroded = _binary_erosion(mask_bool, erosion)
    if int(eroded.sum()) < int(point_config.min_valid_depth_pixels):
        eroded = mask_bool
        erosion = 0
        erosion_relaxed = True
    timings["mask_filter_s"] = time.perf_counter() - started

    depth_f = depth_array.astype(np.float64)
    valid_depth = np.isfinite(depth_f) & (depth_f > 0.0)
    if depth_min_m > 0.0:
        valid_depth &= depth_f >= float(depth_min_m)
    if depth_max_m > 0.0:
        valid_depth &= depth_f <= float(depth_max_m)
    raw_valid_pixels = int((valid_depth & mask_bool).sum())
    raw_valid_fraction = float(raw_valid_pixels / mask_area)
    eroded_pixels = int(eroded.sum())
    # Depth-discontinuity rejection using a local median depth filter.
    window = max(1, int(point_config.discontinuity_window_size))
    if window % 2 == 0:
        window += 1
    finite_fill = np.where(valid_depth, depth_f, 0.0)
    from scipy import ndimage

    local_median = ndimage.median_filter(finite_fill, size=window, mode="nearest")
    discontinuity = valid_depth & (
        np.abs(depth_f - local_median) > float(point_config.depth_discontinuity_threshold_m)
    )
    # At valid/background mask boundaries the median can be zero; those are flying
    # pixels too and are excluded.
    boundary_zero_median = valid_depth & (local_median <= 0.0)
    valid_pixels = eroded & valid_depth & ~discontinuity & ~boundary_zero_median
    if raw_valid_pixels == 0:
        return InstancePointCloud(
            points_world=np.zeros((0, 3)),
            points_after_filter_before_voxel=np.zeros((0, 3)),
            mask_area_px=mask_area,
            eroded_mask_area_px=eroded_pixels,
            valid_depth_pixels=0,
            valid_depth_fraction=0.0,
            raw_valid_depth_fraction=0.0,
            points_before_filter=0,
            points_after_filter=0,
            outlier_fraction=0.0,
            cluster_count=0,
            dominant_cluster_points=0,
            cluster_concentration=0.0,
            secondary_cluster_fraction=0.0,
            voxel_size_m=float(point_config.voxel_size_m),
            erosion_relaxed=erosion_relaxed,
            mean_depth_m=0.0,
            min_depth_m=0.0,
            max_depth_m=0.0,
            valid=False,
            rejection_reasons=[REASON_NO_VALID_DEPTH],
            stage_timings_s={"extract_total_s": time.perf_counter() - started},
        )
    valid_depth_pixels = int(valid_pixels.sum())
    valid_depth_fraction = float(valid_depth_pixels / max(1, eroded_pixels))
    timings["depth_filter_s"] = time.perf_counter() - started
    ys, xs = np.where(valid_pixels)
    depths = depth_f[ys, xs]
    points_optical = camera.backproject_pixels(xs, ys, depths)
    points_world = points_optical @ transform_world_optical.rotation.T + np.asarray(
        transform_world_optical.translation_m, dtype=float
    )
    points_before_filter = int(len(points_world))
    if (
        valid_depth_pixels < int(point_config.min_valid_depth_pixels)
        or valid_depth_fraction < float(point_config.min_valid_depth_fraction)
        or points_before_filter < int(point_config.min_points_before_filter)
    ):
        reasons = []
        if valid_depth_pixels < int(point_config.min_valid_depth_pixels):
            reasons.append(REASON_INSUFFICIENT_DEPTH)
        if valid_depth_fraction < float(point_config.min_valid_depth_fraction):
            reasons.append(REASON_INSUFFICIENT_DEPTH)
        if points_before_filter < int(point_config.min_points_before_filter):
            reasons.append(REASON_INSUFFICIENT_POINTS)
        return InstancePointCloud(
            points_world=np.zeros((0, 3)),
            points_after_filter_before_voxel=np.zeros((0, 3)),
            mask_area_px=mask_area,
            eroded_mask_area_px=eroded_pixels,
            valid_depth_pixels=valid_depth_pixels,
            valid_depth_fraction=valid_depth_fraction,
            raw_valid_depth_fraction=raw_valid_fraction,
            points_before_filter=points_before_filter,
            points_after_filter=0,
            outlier_fraction=0.0,
            cluster_count=0,
            dominant_cluster_points=0,
            cluster_concentration=0.0,
            secondary_cluster_fraction=0.0,
            voxel_size_m=float(point_config.voxel_size_m),
            erosion_relaxed=erosion_relaxed,
            mean_depth_m=float(depths.mean()) if len(depths) else 0.0,
            min_depth_m=float(depths.min()) if len(depths) else 0.0,
            max_depth_m=float(depths.max()) if len(depths) else 0.0,
            valid=False,
            rejection_reasons=sorted(set(reasons)),
            stage_timings_s={"extract_total_s": time.perf_counter() - started},
        )
    # Statistical/radius outlier filtering in world space.
    outlier_keep = _radius_outlier_mask(points_world, point_config.outlier_mad_scale)
    outlier_count = int((~outlier_keep).sum())
    outlier_fraction = float(outlier_count / max(1, points_before_filter))
    points_filtered = points_world[outlier_keep]
    optical_filtered = points_optical[outlier_keep]
    pixels_filtered = np.stack([xs[outlier_keep], ys[outlier_keep]], axis=-1)
    points_after_filter = int(len(points_filtered))
    if points_after_filter < int(point_config.min_points_before_filter):
        return InstancePointCloud(
            points_world=np.zeros((0, 3)),
            points_after_filter_before_voxel=np.zeros((0, 3)),
            mask_area_px=mask_area,
            eroded_mask_area_px=eroded_pixels,
            valid_depth_pixels=valid_depth_pixels,
            valid_depth_fraction=valid_depth_fraction,
            raw_valid_depth_fraction=raw_valid_fraction,
            points_before_filter=points_before_filter,
            points_after_filter=points_after_filter,
            outlier_fraction=outlier_fraction,
            cluster_count=0,
            dominant_cluster_points=0,
            cluster_concentration=0.0,
            secondary_cluster_fraction=0.0,
            voxel_size_m=float(point_config.voxel_size_m),
            erosion_relaxed=erosion_relaxed,
            mean_depth_m=float(depths.mean()),
            min_depth_m=float(depths.min()),
            max_depth_m=float(depths.max()),
            valid=False,
            rejection_reasons=[REASON_INSUFFICIENT_POINTS],
            stage_timings_s={"extract_total_s": time.perf_counter() - started},
        )
    timings["outlier_filter_s"] = time.perf_counter() - started
    # Bounded voxel downsampling before clustering.
    voxel_points = _voxel_downsample(points_filtered, point_config.voxel_size_m)
    if len(voxel_points) > int(point_config.max_points_per_instance):
        stride = int(math.ceil(len(voxel_points) / int(point_config.max_points_per_instance)))
        voxel_points = voxel_points[::stride]
    timings["voxel_downsample_s"] = time.perf_counter() - started
    # Deterministic connected-component clustering (Open3D DBSCAN if available,
    # with an equivalent NumPy/grid fallback for minimal environments).
    cluster_sets = _cluster_points(
        voxel_points,
        eps_m=float(point_config.cluster_eps_m),
        min_points=int(point_config.cluster_min_points),
    )
    flags: list[str] = []
    reasons: list[str] = []
    if not cluster_sets:
        dominant = voxel_points
        cluster_count = 0
        cluster_concentration = 1.0
        secondary_fraction = 0.0
        flags.append("single_cluster_fallback")
    else:
        cluster_sets.sort(
            key=lambda item: (-len(item), float(item[:, 0].mean()), float(item[:, 1].mean()))
        )
        dominant = cluster_sets[0]
        cluster_count = len(cluster_sets)
        total_clustered = sum(len(item) for item in cluster_sets)
        cluster_concentration = float(len(dominant) / max(1, len(voxel_points)))
        secondary_points = sum(len(item) for item in cluster_sets[1:])
        secondary_fraction = float(secondary_points / max(1, total_clustered))
        if secondary_fraction > float(point_config.dominant_cluster_min_ratio):
            flags.append("multiple_clusters_detected")
    if len(dominant) < int(point_config.keep_small_object_min_points):
        reasons.append(REASON_INSUFFICIENT_CLUSTER)
    if cluster_count == 0 and len(dominant) < int(point_config.keep_small_object_min_points):
        reasons.append(REASON_NO_CONNECTED_CLUSTER)
    timings["cluster_s"] = time.perf_counter() - started
    valid = not reasons
    return InstancePointCloud(
        points_world=np.ascontiguousarray(dominant if valid else np.zeros((0, 3)), dtype=float),
        points_after_filter_before_voxel=np.ascontiguousarray(points_filtered, dtype=float),
        mask_area_px=mask_area,
        eroded_mask_area_px=eroded_pixels,
        valid_depth_pixels=valid_depth_pixels,
        valid_depth_fraction=valid_depth_fraction,
        raw_valid_depth_fraction=raw_valid_fraction,
        points_before_filter=points_before_filter,
        points_after_filter=points_after_filter,
        outlier_fraction=outlier_fraction,
        cluster_count=cluster_count,
        dominant_cluster_points=int(len(dominant)) if valid else 0,
        cluster_concentration=cluster_concentration,
        secondary_cluster_fraction=secondary_fraction,
        voxel_size_m=float(point_config.voxel_size_m),
        erosion_relaxed=erosion_relaxed,
        mean_depth_m=float(depths.mean()),
        min_depth_m=float(depths.min()),
        max_depth_m=float(depths.max()),
        valid=valid,
        rejection_reasons=sorted(set(reasons)),
        flags=flags,
        stage_timings_s={"extract_total_s": time.perf_counter() - started, **timings},
        points_optical_filtered=np.ascontiguousarray(
            optical_filtered if valid else np.zeros((0, 3)), dtype=float
        ),
        pixel_uv_filtered=np.ascontiguousarray(
            pixels_filtered if valid else np.zeros((0, 2), dtype=np.int64)
        ),
    )


def _cluster_points(points: np.ndarray, *, eps_m: float, min_points: int) -> list[np.ndarray]:
    if len(points) < int(min_points):
        return []
    try:
        import open3d as o3d

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
        labels = np.asarray(
            cloud.cluster_dbscan(
                eps=float(eps_m), min_points=int(min_points), print_progress=False
            ),
            dtype=int,
        )
    except Exception:  # noqa: BLE001 - deterministic fallback
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree

        tree = cKDTree(np.asarray(points, dtype=float))
        pairs = tree.query_pairs(r=float(eps_m), output_type="ndarray")
        if len(pairs) == 0:
            return []
        import scipy.sparse as sp

        graph = sp.coo_matrix(
            (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
            shape=(len(points), len(points)),
        )
        count, labels = connected_components(graph, directed=False)
        labels = labels.astype(int)
        del count
    clusters: list[np.ndarray] = []
    for label in sorted(set(int(v) for v in labels)):
        if label < 0:
            continue
        member = np.asarray(points)[labels == label]
        if len(member) >= int(min_points):
            clusters.append(member)
    return clusters


# ------------------------------------------------------------------ shape fitting
@dataclass(frozen=True)
class MinimumAreaRectangle:
    center_xy: tuple[float, float]
    length_m: float
    width_m: float
    yaw_rad: float
    area_m2: float
    axis_u: tuple[float, float]
    axis_v: tuple[float, float]


def minimum_area_rectangle_2d(points_xy: np.ndarray) -> MinimumAreaRectangle:
    """Deterministic 2D minimum-area rectangle via convex hull + rotating calipers."""

    pts = np.asarray(points_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise GeometryError("SHAPE_MISMATCH", "points must be Nx2")
    if not np.isfinite(pts).all():
        raise GeometryError("NONFINITE_INPUT", "points must be finite")
    # Deduplicate to make convex hull robust for small/flat clouds.
    rounded = np.unique(np.round(pts, 9), axis=0)
    if len(rounded) < 2:
        raise GeometryError(REASON_FIT_FAILED, "need at least two distinct points")
    from scipy.spatial import ConvexHull, QhullError

    try:
        hull = ConvexHull(rounded)
    except QhullError:
        # Collinear points: use principal axis for a degenerate rectangle.
        center = rounded.mean(axis=0)
        delta = rounded - center
        covariance = delta.T @ delta
        values, vectors = np.linalg.eigh(covariance)
        axis = vectors[:, int(np.argmax(values))]
        axis = axis / max(np.linalg.norm(axis), 1e-12)
        projections_u = delta @ axis
        perpendicular = np.array([-axis[1], axis[0]])
        projections_v = delta @ perpendicular
        length = float(projections_u.max() - projections_u.min())
        width = float(projections_v.max() - projections_v.min())
        center_local_u = 0.5 * (projections_u.max() + projections_u.min())
        center_local_v = 0.5 * (projections_v.max() + projections_v.min())
        center = center + center_local_u * axis + center_local_v * perpendicular
        yaw = canonical_yaw(math.atan2(axis[1], axis[0]))
        return MinimumAreaRectangle(
            center_xy=(float(center[0]), float(center[1])),
            length_m=max(length, width),
            width_m=min(length, width),
            yaw_rad=yaw,
            area_m2=float(length * width),
            axis_u=(float(axis[0]), float(axis[1])),
            axis_v=(-float(axis[1]), float(axis[0])),
        )
    hull_points = rounded[hull.vertices]
    best: tuple[float, float, np.ndarray, np.ndarray] | None = None
    n = len(hull_points)
    for index in range(n):
        edge = hull_points[(index + 1) % n] - hull_points[index]
        norm = float(np.linalg.norm(edge))
        if norm <= 1e-12:
            continue
        angle = math.atan2(float(edge[1]), float(edge[0]))
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        rotation = np.array([[cos_a, sin_a], [-sin_a, cos_a]], dtype=float)
        rotated = hull_points @ rotation.T
        minimum = rotated.min(axis=0)
        maximum = rotated.max(axis=0)
        extent = maximum - minimum
        area = float(extent[0] * extent[1])
        if best is None or area < best[0] - 1e-18:
            center_local = 0.5 * (minimum + maximum)
            center = center_local @ rotation
            best = (area, angle, center, extent)
    assert best is not None
    area, angle, center, extent = best
    length = float(extent[0])
    width = float(extent[1])
    if width > length:
        angle += 0.5 * math.pi
        length, width = width, length
    yaw = canonical_yaw(angle)
    axis_u = (float(math.cos(angle)), float(math.sin(angle)))
    axis_v = (-axis_u[1], axis_u[0])
    return MinimumAreaRectangle(
        center_xy=(float(center[0]), float(center[1])),
        length_m=length,
        width_m=width,
        yaw_rad=yaw,
        area_m2=float(area),
        axis_u=axis_u,
        axis_v=axis_v,
    )


@dataclass(frozen=True)
class CircleFit:
    center_xy: tuple[float, float]
    radius_m: float
    rms_error_m: float
    inlier_fraction: float
    valid: bool
    reason: str = ""


def fit_circle_2d(
    points_xy: np.ndarray,
    *,
    max_rms_m: float = 0.006,
    min_points: int = 10,
) -> CircleFit:
    pts = np.asarray(points_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < int(min_points):
        return CircleFit((0.0, 0.0), 0.0, float("inf"), 0.0, False, REASON_INSUFFICIENT_POINTS)
    if not np.isfinite(pts).all():
        return CircleFit((0.0, 0.0), 0.0, float("inf"), 0.0, False, REASON_FIT_FAILED)
    # Algebraic (Kasa) least-squares circle fit; robustly trimmed for edge bleed.
    x = pts[:, 0]
    y = pts[:, 1]
    mean_x = float(x.mean())
    mean_y = float(y.mean())
    u = x - mean_x
    v = y - mean_y
    design = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
    rhs = u * u + v * v
    try:
        solution, _, _, _ = np.linalg.lstsq(design, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return CircleFit((0.0, 0.0), 0.0, float("inf"), 0.0, False, REASON_FIT_FAILED)
    cx_local, cy_local = float(solution[0]), float(solution[1])
    radius_sq = float(solution[2] + cx_local * cx_local + cy_local * cy_local)
    if not math.isfinite(radius_sq) or radius_sq <= 0.0:
        return CircleFit((0.0, 0.0), 0.0, float("inf"), 0.0, False, REASON_FIT_FAILED)
    radius = math.sqrt(radius_sq)
    center = (mean_x + cx_local, mean_y + cy_local)
    residuals = np.abs(np.hypot(pts[:, 0] - center[0], pts[:, 1] - center[1]) - radius)
    inliers = residuals <= max(0.002, 2.5 * max_rms_m)
    # One trimmed refit if edge outliers exist.
    if int(inliers.sum()) >= int(min_points) and int(inliers.sum()) < len(pts):
        pts_in = pts[inliers]
        return fit_circle_2d(pts_in, max_rms_m=max_rms_m, min_points=min_points)
    rms = float(np.sqrt(np.mean(residuals**2)))
    fraction = float(inliers.mean())
    valid = rms <= float(max_rms_m) and radius > 0.005 and radius < 0.5
    return CircleFit(
        center_xy=(float(center[0]), float(center[1])),
        radius_m=float(radius),
        rms_error_m=rms,
        inlier_fraction=fraction,
        valid=bool(valid),
        reason="" if valid else REASON_FIT_FAILED,
    )


@dataclass(frozen=True)
class SphereFit:
    center_xyz: tuple[float, float, float]
    radius_m: float
    rms_error_m: float
    inlier_fraction: float
    valid: bool
    reason: str = ""


def fit_sphere(points_world: np.ndarray, *, max_rms_m: float = 0.006) -> SphereFit:
    pts = np.asarray(points_world, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 12:
        return SphereFit((0.0, 0.0, 0.0), 0.0, float("inf"), 0.0, False, REASON_INSUFFICIENT_POINTS)
    if not np.isfinite(pts).all():
        return SphereFit((0.0, 0.0, 0.0), 0.0, float("inf"), 0.0, False, REASON_FIT_FAILED)
    mean = pts.mean(axis=0)
    shifted = pts - mean
    design = np.column_stack([2.0 * shifted, np.ones(len(pts))])
    rhs = np.sum(shifted * shifted, axis=1)
    try:
        solution, _, _, _ = np.linalg.lstsq(design, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return SphereFit((0.0, 0.0, 0.0), 0.0, float("inf"), 0.0, False, REASON_FIT_FAILED)
    center_local = solution[:3]
    radius_sq = float(solution[3] + np.dot(center_local, center_local))
    if not math.isfinite(radius_sq) or radius_sq <= 0.0:
        return SphereFit((0.0, 0.0, 0.0), 0.0, float("inf"), 0.0, False, REASON_FIT_FAILED)
    radius = math.sqrt(radius_sq)
    center = mean + center_local
    residuals = np.abs(np.linalg.norm(pts - center, axis=1) - radius)
    inliers = residuals <= max(0.0015, 2.5 * float(max_rms_m))
    if int(inliers.sum()) >= 12 and int(inliers.sum()) < len(pts):
        return fit_sphere(pts[inliers], max_rms_m=max_rms_m)
    rms = float(np.sqrt(np.mean(residuals**2)))
    fraction = float(inliers.mean())
    valid = rms <= float(max_rms_m) and 0.008 <= radius <= 0.25
    return SphereFit(
        center_xyz=(float(center[0]), float(center[1]), float(center[2])),
        radius_m=float(radius),
        rms_error_m=rms,
        inlier_fraction=fraction,
        valid=bool(valid),
        reason="" if valid else REASON_FIT_FAILED,
    )


def point_in_oriented_footprint(
    point_xy: np.ndarray | tuple[float, float],
    *,
    center_xy: tuple[float, float],
    yaw_rad: float,
    length_m: float,
    width_m: float,
    margin_m: float = 0.0,
) -> bool:
    px, py = float(point_xy[0]), float(point_xy[1])
    dx = px - float(center_xy[0])
    dy = py - float(center_xy[1])
    c = math.cos(-float(yaw_rad))
    s = math.sin(-float(yaw_rad))
    local_x = c * dx - s * dy
    local_y = s * dx + c * dy
    return abs(local_x) <= 0.5 * float(length_m) + float(margin_m) and abs(local_y) <= 0.5 * float(
        width_m
    ) + float(margin_m)


def oriented_box_corners_2d(
    center_xy: tuple[float, float], yaw_rad: float, length_m: float, width_m: float
) -> np.ndarray:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    hx = 0.5 * float(length_m)
    hy = 0.5 * float(width_m)
    local = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]], dtype=float)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    return local @ rotation.T + np.asarray(center_xy, dtype=float)


def points_in_box_3d(
    points_world: np.ndarray,
    *,
    center_xyz: tuple[float, float, float],
    yaw_rad: float,
    size_xyz: tuple[float, float, float],
    margin_m: float = 0.0,
) -> np.ndarray:
    pts = np.asarray(points_world, dtype=float)
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    dx = pts[:, 0] - float(center_xyz[0])
    dy = pts[:, 1] - float(center_xyz[1])
    dz = pts[:, 2] - float(center_xyz[2])
    c = math.cos(-float(yaw_rad))
    s = math.sin(-float(yaw_rad))
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    hx = 0.5 * float(size_xyz[0]) + float(margin_m)
    hy = 0.5 * float(size_xyz[1]) + float(margin_m)
    hz = 0.5 * float(size_xyz[2]) + float(margin_m)
    return (np.abs(lx) <= hx) & (np.abs(ly) <= hy) & (np.abs(dz) <= hz)


def box_corners_3d(
    center_xyz: tuple[float, float, float],
    yaw_rad: float,
    size_xyz: tuple[float, float, float],
) -> np.ndarray:
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    hx, hy, hz = (0.5 * float(v) for v in size_xyz)
    corners = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                lx, ly, lz = sx * hx, sy * hy, sz * hz
                corners.append(
                    [
                        float(center_xyz[0]) + c * lx - s * ly,
                        float(center_xyz[1]) + s * lx + c * ly,
                        float(center_xyz[2]) + lz,
                    ]
                )
    return np.asarray(corners, dtype=float)


def bounds_overlap_3d(
    first_center: tuple[float, float, float],
    first_size: tuple[float, float, float],
    second_center: tuple[float, float, float],
    second_size: tuple[float, float, float],
    *,
    margin_m: float = 0.0,
) -> bool:
    return all(
        abs(float(first_center[i]) - float(second_center[i]))
        <= 0.5 * (float(first_size[i]) + float(second_size[i])) + float(margin_m)
        for i in range(3)
    )


def chamber_volume_from_size(size_xyz: tuple[float, float, float]) -> float:
    return float(max(0.0, size_xyz[0]) * max(0.0, size_xyz[1]) * max(0.0, size_xyz[2]))


def perpendicular_distance_to_axis(
    points: np.ndarray, axis_origin: np.ndarray, axis_direction: np.ndarray
) -> np.ndarray:
    direction = np.asarray(axis_direction, dtype=float)
    direction = direction / max(np.linalg.norm(direction), 1e-12)
    delta = np.asarray(points, dtype=float) - np.asarray(axis_origin, dtype=float)
    projection = delta @ direction
    closest = projection[:, None] * direction[None, :]
    return np.linalg.norm(delta - closest, axis=1)
