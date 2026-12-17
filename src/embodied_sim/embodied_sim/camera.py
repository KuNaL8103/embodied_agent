"""Camera calibration, projection, back-projection, and depth processing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from .configuration import CameraConfig
from .transforms import (
    BODY_TO_OPTICAL_ROTATION,
    camera_link_rotation_from_mujoco_camera,
    matrix_to_quat_xyzw,
)


@dataclass(frozen=True)
class CameraCalibration:
    width: int
    height: int
    fovy_deg: float
    fx: float
    fy: float
    cx: float
    cy: float
    near_m: float
    far_m: float
    max_range_m: float
    frame_id: str
    optical_frame_id: str

    @classmethod
    def from_config(
        cls,
        cfg: CameraConfig,
        *,
        width: int | None = None,
        height: int | None = None,
        rate_hz: float | None = None,
    ) -> CameraCalibration:
        w = int(width or cfg.width)
        h = int(height or cfg.height)
        if w <= 0 or h <= 0:
            raise ValueError("camera dimensions must be positive")
        fy = 0.5 * h / math.tan(math.radians(cfg.fovy_deg) / 2.0)
        fx = fy
        # MuJoCo/OpenGL pixel indices refer to pixel centers at integer coordinates;
        # the geometric image center is therefore (W - 1) / 2, (H - 1) / 2.
        cx = 0.5 * (w - 1)
        cy = 0.5 * (h - 1)
        return cls(
            width=w,
            height=h,
            fovy_deg=cfg.fovy_deg,
            fx=float(fx),
            fy=float(fy),
            cx=float(cx),
            cy=float(cy),
            near_m=cfg.near_m,
            far_m=cfg.far_m,
            max_range_m=cfg.max_range_m,
            frame_id=cfg.frame_id,
            optical_frame_id=cfg.optical_frame_id,
        )

    def project_optical(self, point_optical: np.ndarray | list[float]) -> tuple[float, float]:
        x, y, z = (float(v) for v in point_optical)
        if z <= 0.0 or not all(math.isfinite(v) for v in (x, y, z)):
            raise ValueError(f"point is not in front of the camera: {point_optical!r}")
        u = self.fx * x / z + self.cx
        v = self.fy * y / z + self.cy
        return u, v

    def backproject_optical(self, u: float, v: float, depth_m: float) -> np.ndarray:
        if not math.isfinite(depth_m) or depth_m <= 0.0:
            raise ValueError(f"invalid depth for back-projection: {depth_m!r}")
        x = (float(u) - self.cx) * depth_m / self.fx
        y = (float(v) - self.cy) * depth_m / self.fy
        return np.array([x, y, depth_m], dtype=float)

    def camera_info(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "distortion_model": "plumb_bob",
            "d": [0.0, 0.0, 0.0, 0.0, 0.0],
            "k": [self.fx, 0.0, self.cx, 0.0, self.fy, self.cy, 0.0, 0.0, 1.0],
            "p": [self.fx, 0.0, self.cx, 0.0, 0.0, self.fy, self.cy, 0.0, 0.0, 0.0, 1.0, 0.0],
            "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "frame_id": self.optical_frame_id,
        }


@dataclass(frozen=True)
class CameraPoseWorld:
    position_world: np.ndarray
    rotation_world_from_mujoco_camera: np.ndarray
    rotation_world_from_camera_link: np.ndarray
    rotation_world_from_optical: np.ndarray
    camera_link_quat_xyzw: tuple[float, float, float, float]
    optical_quat_xyzw: tuple[float, float, float, float]
    camera_link_rotation_from_optical: np.ndarray

    def project_world(
        self, calibration: CameraCalibration, point_world: np.ndarray
    ) -> tuple[float, float]:
        point = np.asarray(point_world, dtype=float)
        point_optical = self.rotation_world_from_optical.T @ (point - self.position_world)
        return calibration.project_optical(point_optical)

    def backproject_world(
        self, calibration: CameraCalibration, u: float, v: float, depth: float
    ) -> np.ndarray:
        point_optical = calibration.backproject_optical(u, v, depth)
        return self.position_world + self.rotation_world_from_optical @ point_optical

    def depth_along_axis(self, point_world: np.ndarray) -> float:
        point = np.asarray(point_world, dtype=float)
        return float(self.rotation_world_from_optical[:, 2] @ (point - self.position_world))


def camera_pose_from_data(
    model: mujoco.MjModel, data: mujoco.MjData, camera_id: int
) -> CameraPoseWorld:
    position = np.asarray(data.cam_xpos[camera_id], dtype=float).copy()
    rotation_cam = np.asarray(data.cam_xmat[camera_id], dtype=float).reshape(3, 3).copy()
    rotation_link = camera_link_rotation_from_mujoco_camera(rotation_cam)
    rotation_optical = rotation_cam @ np.diag([1.0, -1.0, -1.0])
    return CameraPoseWorld(
        position_world=position,
        rotation_world_from_mujoco_camera=rotation_cam,
        rotation_world_from_camera_link=rotation_link,
        rotation_world_from_optical=rotation_optical,
        camera_link_quat_xyzw=matrix_to_quat_xyzw(rotation_link),
        optical_quat_xyzw=matrix_to_quat_xyzw(rotation_optical),
        camera_link_rotation_from_optical=BODY_TO_OPTICAL_ROTATION,
    )


def process_depth(
    raw_depth: np.ndarray,
    calibration: CameraCalibration,
    *,
    noise_std_m: float = 0.0,
    dropout_probability: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, int | float]]:
    """Convert MuJoCo metric z-depth into a clean float32 32FC1-ready array.

    MuJoCo already returns depth in meters along the camera viewing axis; no
    non-linear depth-buffer conversion is applied. Non-finite, non-positive, and
    out-of-range (background) pixels are mapped to 0.0 (invalid).
    """
    depth = np.asarray(raw_depth, dtype=np.float32)
    if depth.ndim != 2 or depth.shape != (calibration.height, calibration.width):
        raise ValueError(
            f"depth shape {depth.shape} does not match calibration "
            f"{(calibration.height, calibration.width)}"
        )
    processed = np.array(depth, dtype=np.float32, copy=True)
    nonfinite = ~np.isfinite(processed)
    nonpositive = processed <= 0.0
    out_of_range = processed > np.float32(calibration.max_range_m)
    if nonfinite.any() or nonpositive.any():
        processed[nonfinite | nonpositive] = 0.0
    if out_of_range.any():
        processed[out_of_range] = 0.0
    valid_before = processed > 0.0
    dropped = 0
    if dropout_probability > 0.0:
        generator = rng if rng is not None else np.random.default_rng(0)
        mask = (generator.random(processed.shape) < dropout_probability) & valid_before
        processed[mask] = 0.0
        dropped = int(mask.sum())
    if noise_std_m > 0.0:
        generator = rng if rng is not None else np.random.default_rng(1)
        valid = processed > 0.0
        if valid.any():
            noise = generator.normal(0.0, noise_std_m, size=int(valid.sum())).astype(np.float32)
            processed[valid] = np.maximum(processed[valid] + noise, np.float32(0.0))
    valid = processed > 0.0
    stats: dict[str, int | float] = {
        "total_pixels": int(processed.size),
        "valid_pixels": int(valid.sum()),
        "invalid_pixels": int((~valid).sum()),
        "dropped_pixels": dropped,
        "min_depth_m": float(processed[valid].min()) if valid.any() else 0.0,
        "max_depth_m": float(processed[valid].max()) if valid.any() else 0.0,
    }
    return processed, stats


def camera_info_fields(calibration: CameraCalibration) -> dict[str, Any]:
    return calibration.camera_info()
