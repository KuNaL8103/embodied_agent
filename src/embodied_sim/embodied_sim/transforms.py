"""Coordinate, quaternion, and camera-frame transformation helpers.

Conventions:
- MuJoCo quaternions are stored as ``(w, x, y, z)``.
- ROS geometry messages use ``(x, y, z, w)`` quaternions.
- ROS camera body frame (``camera_link``) follows REP-103: +x forward, +y left,
  +z up.
- ROS optical frame follows REP-104: +x right, +y down, +z forward.
- MuJoCo camera axes: +x right, +y up, +z backward (camera looks along -z).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def normalize_vector(vector: Sequence[float]) -> np.ndarray:
    array = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(array))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError("cannot normalize zero or non-finite vector")
    return array / norm


def quat_wxyz_to_matrix(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Convert a (possibly unnormalized) MuJoCo-style quaternion to a rotation matrix."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError(f"invalid quaternion: {quat_wxyz!r}")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def matrix_to_quat_xyzw(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to a normalized ROS-order quaternion (x, y, z, w)."""
    m = np.asarray(matrix, dtype=float)
    if m.shape != (3, 3):
        raise ValueError(f"expected 3x3 rotation matrix, got {m.shape}")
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
    return normalize_quat_xyzw((x, y, z, w))


def normalize_quat_xyzw(quat: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, z, w = (float(v) for v in quat)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError(f"invalid quaternion: {quat!r}")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    return (x, y, z, w)


def quat_wxyz_to_xyzw(quat_wxyz: Sequence[float]) -> tuple[float, float, float, float]:
    w, x, y, z = (float(v) for v in quat_wxyz)
    return normalize_quat_xyzw((x, y, z, w))


def quat_xyzw_to_wxyz(quat_xyzw: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, z, w = normalize_quat_xyzw(quat_xyzw)
    return (w, x, y, z)


def quat_mul_wxyz(
    first: Sequence[float], second: Sequence[float]
) -> tuple[float, float, float, float]:
    """Hamilton product of two (w, x, y, z) quaternions."""
    w1, x1, y1, z1 = (float(v) for v in first)
    w2, x2, y2, z2 = (float(v) for v in second)
    result = (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )
    norm = math.sqrt(sum(v * v for v in result))
    if norm <= 0.0:
        raise ValueError("quaternion product is degenerate")
    return tuple(v / norm for v in result)  # type: ignore[return-value]


def rotation_from_yaw(yaw_rad: float) -> np.ndarray:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def quat_from_yaw(yaw_rad: float) -> tuple[float, float, float, float]:
    """Return a MuJoCo-order quaternion for a rotation about world +z."""
    return (math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad))


def look_at_xyaxes(
    position: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> tuple[float, float, float, float, float, float]:
    """Compute MuJoCo camera ``xyaxes`` for a camera at position looking at target.

    MuJoCo cameras look along local -z with +x right and +y up.
    """
    pos = np.asarray(position, dtype=float)
    tgt = np.asarray(target, dtype=float)
    up_vec = normalize_vector(up)
    forward = normalize_vector(tgt - pos)
    if abs(float(np.dot(forward, up_vec))) > 0.999:
        raise ValueError("camera forward direction is parallel to up vector")
    z_axis = -forward
    x_axis = normalize_vector(np.cross(forward, up_vec))
    y_axis = normalize_vector(np.cross(z_axis, x_axis))
    return tuple(float(v) for v in np.concatenate([x_axis, y_axis]))  # type: ignore[return-value]


def rotation_world_from_mujoco_camera(
    position: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Rotation matrix whose columns are MuJoCo camera local axes in world coordinates."""
    xyaxes = np.asarray(look_at_xyaxes(position, target, up), dtype=float)
    x_axis = xyaxes[:3]
    y_axis = xyaxes[3:]
    z_axis = np.cross(x_axis, y_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


# Fixed rotation from ROS camera body frame (x forward, y left, z up) to the
# ROS optical frame (x right, y down, z forward).
BODY_TO_OPTICAL_ROTATION = np.array(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=float,
)
BODY_TO_OPTICAL_QUAT_XYZW = matrix_to_quat_xyzw(BODY_TO_OPTICAL_ROTATION)


def camera_link_rotation_from_mujoco_camera(rotation_world_from_cam: np.ndarray) -> np.ndarray:
    """Convert MuJoCo camera axes (x right, y up, z backward) to camera_link (x fwd, y left, z up)."""
    rot_cam = np.asarray(rotation_world_from_cam, dtype=float).reshape(3, 3)
    # Columns expressed in MuJoCo camera coordinates: body x=-z_cam, y=-x_cam, z=y_cam.
    cam_to_body = np.array(
        [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]],
        dtype=float,
    )
    return rot_cam @ cam_to_body


def world_from_camera_optical(
    camera_position_world: Sequence[float],
    rotation_world_from_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (position, rotation) of the ROS optical frame in world coordinates."""
    rot_optical = np.asarray(rotation_world_from_cam, dtype=float).reshape(3, 3) @ np.diag(
        [1.0, -1.0, -1.0]
    )
    return np.asarray(camera_position_world, dtype=float), rot_optical


def relative_transform(
    parent_position: Sequence[float],
    parent_rotation: np.ndarray,
    child_position: Sequence[float],
    child_rotation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute child pose expressed in the parent frame."""
    parent_rot = np.asarray(parent_rotation, dtype=float).reshape(3, 3)
    child_rot = np.asarray(child_rotation, dtype=float).reshape(3, 3)
    local_rotation = parent_rot.T @ child_rot
    local_position = parent_rot.T @ (
        np.asarray(child_position, dtype=float) - np.asarray(parent_position, dtype=float)
    )
    return local_position, local_rotation


def optical_frame_pose_world(
    camera_position_world: Sequence[float],
    rotation_world_from_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    return world_from_camera_optical(camera_position_world, rotation_world_from_cam)
