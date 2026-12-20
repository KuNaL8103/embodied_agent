"""Shared geometric pose/footprint helpers for ROS-independent skills."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from embodied_motion.planning_types import Pose, orientation_error_rad

from .types import PoseSpec

SUPPORTED_FRAMES = ("world", "panda_link0", "robot_base")


def top_down_rotation(yaw_rad: float) -> np.ndarray:
    """Hand rotation with hand +z down and finger closing axis along +y."""

    ex, ey = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    y_axis = np.array([ex, ey, 0.0], dtype=float)
    z_axis = np.array([0.0, 0.0, -1.0], dtype=float)
    x_axis = np.cross(y_axis, z_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def side_rotation(approach_direction_xy: np.ndarray | tuple[float, float]) -> np.ndarray:
    """Horizontal side-approach rotation with hand +z along approach direction."""

    direction = np.asarray(
        [float(approach_direction_xy[0]), float(approach_direction_xy[1]), 0.0], dtype=float
    )
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        raise ValueError("side approach direction must be non-zero")
    z_axis = direction / norm
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    y_axis = np.cross(up, z_axis)
    y_norm = float(np.linalg.norm(y_axis))
    if y_norm <= 1e-9:
        raise ValueError("side approach direction cannot be vertical")
    y_axis = y_axis / y_norm
    x_axis = np.cross(y_axis, z_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def pose_from_components(
    position_m: Any,
    rotation: np.ndarray,
    *,
    frame_id: str = "world",
) -> PoseSpec:
    rotation_array = np.asarray(rotation, dtype=float)
    pose = Pose.from_matrix(np.asarray(position_m, dtype=float), rotation_array)
    return PoseSpec(
        position_m=[float(v) for v in pose.position_m],
        orientation_xyzw=[float(v) for v in pose.orientation_xyzw],
        frame_id=str(frame_id),
    )


def pose_from_spec(spec: PoseSpec | dict[str, Any]) -> Pose:
    if isinstance(spec, dict):
        spec = PoseSpec.model_validate(spec)
    return Pose(
        tuple(float(v) for v in spec.position_m),
        tuple(float(v) for v in spec.orientation_xyzw),
    )


def spec_from_pose(pose: Pose, *, frame_id: str = "world") -> PoseSpec:
    return PoseSpec(
        position_m=[float(v) for v in pose.position_m],
        orientation_xyzw=[float(v) for v in pose.orientation_xyzw],
        frame_id=frame_id,
    )


def rotation_from_spec(spec: PoseSpec | dict[str, Any]) -> np.ndarray:
    return pose_from_spec(spec).rotation_matrix()


def pose_error(current: Pose, target: Pose) -> tuple[float, float]:
    position_error = float(np.linalg.norm(current.position - target.position))
    orientation_error = orientation_error_rad(current.rotation_matrix(), target.rotation_matrix())
    return position_error, orientation_error


def yaw_from_quaternion_xyzw(quat: Any) -> float:
    x, y, z, w = (float(v) for v in quat)
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def footprint_corners(
    center_xy: tuple[float, float] | list[float],
    yaw_rad: float,
    length_m: float,
    width_m: float,
) -> np.ndarray:
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    hx, hy = 0.5 * float(length_m), 0.5 * float(width_m)
    local = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]], dtype=float)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    return local @ rotation.T + np.asarray(center_xy, dtype=float)


def point_in_footprint(
    point_xy: Any,
    *,
    center_xy: tuple[float, float] | list[float],
    yaw_rad: float,
    length_m: float,
    width_m: float,
    margin_m: float = 0.0,
) -> bool:
    c, s = math.cos(-float(yaw_rad)), math.sin(-float(yaw_rad))
    dx = float(point_xy[0]) - float(center_xy[0])
    dy = float(point_xy[1]) - float(center_xy[1])
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return abs(lx) <= 0.5 * float(length_m) + float(margin_m) and abs(ly) <= 0.5 * float(
        width_m
    ) + float(margin_m)


def footprint_containment_fraction(
    inner_center_xy: tuple[float, float] | list[float],
    inner_yaw_rad: float,
    inner_length_m: float,
    inner_width_m: float,
    *,
    outer_center_xy: tuple[float, float] | list[float],
    outer_yaw_rad: float,
    outer_length_m: float,
    outer_width_m: float,
    margin_m: float = 0.0,
    grid: int = 9,
) -> float:
    """Fraction of a deterministic sample grid over the inner footprint inside outer."""

    n = max(3, int(grid))
    # Midpoint sampling estimates interior area fraction without making edge
    # samples abruptly fall outside a marginally smaller aligned footprint.
    xs = (np.arange(n, dtype=float) + 0.5) / float(n) - 0.5
    local = np.array([[x * inner_length_m, y * inner_width_m] for x in xs for y in xs])
    c, s = math.cos(float(inner_yaw_rad)), math.sin(float(inner_yaw_rad))
    world = np.column_stack(
        [
            c * local[:, 0] - s * local[:, 1] + float(inner_center_xy[0]),
            s * local[:, 0] + c * local[:, 1] + float(inner_center_xy[1]),
        ]
    )
    co, so = math.cos(-float(outer_yaw_rad)), math.sin(-float(outer_yaw_rad))
    dx = world[:, 0] - float(outer_center_xy[0])
    dy = world[:, 1] - float(outer_center_xy[1])
    lx = co * dx - so * dy
    ly = so * dx + co * dy
    inside = (np.abs(lx) <= 0.5 * float(outer_length_m) + float(margin_m)) & (
        np.abs(ly) <= 0.5 * float(outer_width_m) + float(margin_m)
    )
    return float(inside.mean())


def footprint_overlap_fraction(
    center_a: tuple[float, float],
    yaw_a: float,
    length_a: float,
    width_a: float,
    center_b: tuple[float, float],
    yaw_b: float,
    length_b: float,
    width_b: float,
    *,
    grid: int = 31,
) -> float:
    """Approximate oriented footprint intersection-over-union by grid samples."""

    corners = np.concatenate(
        [
            footprint_corners(center_a, yaw_a, length_a, width_a),
            footprint_corners(center_b, yaw_b, length_b, width_b),
        ],
        axis=0,
    )
    minimum = corners.min(axis=0)
    maximum = corners.max(axis=0)
    extent = maximum - minimum
    if np.any(extent <= 1e-9):
        return 0.0
    n = max(5, int(grid))
    gx = np.linspace(minimum[0], maximum[0], n)
    gy = np.linspace(minimum[1], maximum[1], n)
    grid_x, grid_y = np.meshgrid(gx, gy)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    inside_a = _points_inside_footprint(points, center_a, yaw_a, length_a, width_a)
    inside_b = _points_inside_footprint(points, center_b, yaw_b, length_b, width_b)
    union = int((inside_a | inside_b).sum())
    if union == 0:
        return 0.0
    return float((inside_a & inside_b).sum() / union)


def _points_inside_footprint(
    points: np.ndarray,
    center_xy: tuple[float, float],
    yaw_rad: float,
    length_m: float,
    width_m: float,
) -> np.ndarray:
    c, s = math.cos(-float(yaw_rad)), math.sin(-float(yaw_rad))
    dx = points[:, 0] - float(center_xy[0])
    dy = points[:, 1] - float(center_xy[1])
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return (np.abs(lx) <= 0.5 * float(length_m)) & (np.abs(ly) <= 0.5 * float(width_m))


def project_footprint_extent_along(
    length_m: float, width_m: float, footprint_yaw_rad: float, axis_xy: np.ndarray
) -> float:
    """Projection extent of an oriented rectangle onto a unit 2D axis."""

    axis = np.asarray(axis_xy, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12:
        return 0.0
    axis = axis / norm
    u = np.array([math.cos(footprint_yaw_rad), math.sin(footprint_yaw_rad)], dtype=float)
    v = np.array([-u[1], u[0]], dtype=float)
    return float(
        abs(float(length_m) * float(np.dot(u, axis))) + abs(float(width_m) * float(np.dot(v, axis)))
    )


def footprint_separation_distance(
    center_a_xy: tuple[float, float],
    yaw_a: float,
    length_a: float,
    width_a: float,
    center_b_xy: tuple[float, float],
    yaw_b: float,
    length_b: float,
    width_b: float,
) -> float:
    """Approximate boundary separation between two oriented rectangles (0 if overlap)."""

    # Sample boundary points of both footprints and take minimum point distance.
    boundary_a = _boundary_points(center_a_xy, yaw_a, length_a, width_a)
    boundary_b = _boundary_points(center_b_xy, yaw_b, length_b, width_b)
    if np.any(
        _points_inside_footprint(boundary_a, center_b_xy, yaw_b, length_b, width_b)
    ) or np.any(_points_inside_footprint(boundary_b, center_a_xy, yaw_a, length_a, width_a)):
        return 0.0
    delta = boundary_a[:, None, :] - boundary_b[None, :, :]
    return float(np.linalg.norm(delta, axis=-1).min())


def _boundary_points(
    center_xy: tuple[float, float], yaw_rad: float, length_m: float, width_m: float
) -> np.ndarray:
    hl, hw = 0.5 * float(length_m), 0.5 * float(width_m)
    t = np.linspace(-1.0, 1.0, 8)
    local = np.concatenate(
        [
            np.column_stack([t * hl, np.full_like(t, hw)]),
            np.column_stack([t * hl, np.full_like(t, -hw)]),
            np.column_stack([np.full_like(t, hl), t * hw]),
            np.column_stack([np.full_like(t, -hl), t * hw]),
        ],
        axis=0,
    )
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    return np.column_stack(
        [
            c * local[:, 0] - s * local[:, 1] + float(center_xy[0]),
            s * local[:, 0] + c * local[:, 1] + float(center_xy[1]),
        ]
    )


def table_plane_z_at(graph: Any, xy: tuple[float, float]) -> float | None:
    metadata = getattr(graph, "metadata", None)
    plane = getattr(metadata, "table_plane", None) if metadata is not None else None
    if plane is None or not bool(getattr(plane, "valid", False)):
        return None
    nx, ny, nz = (float(v) for v in plane.normal_world)
    if abs(nz) <= 1e-9:
        return float(plane.table_top_z_m)
    return float((float(plane.offset_m) - nx * float(xy[0]) - ny * float(xy[1])) / nz)


def table_bounds_from_scene_config(
    scene_cfg: Any,
) -> tuple[tuple[float, float], tuple[float, float]]:
    prior = scene_cfg.table_plane
    cx, cy = float(prior.center_m[0]), float(prior.center_m[1])
    hx, hy = float(prior.half_extents_m[0]), float(prior.half_extents_m[1])
    return (cx - hx, cx + hx), (cy - hy, cy + hy)


def node_top_z(node: Any) -> float:
    return float(node.position_m[2]) + 0.5 * float(node.size_m[2])


def node_bottom_z(node: Any) -> float:
    return float(node.position_m[2]) - 0.5 * float(node.size_m[2])


def node_footprint_center(node: Any) -> tuple[float, float]:
    fc = getattr(node, "footprint_center_xy", None)
    if fc is not None and len(fc) == 2 and any(abs(float(v)) > 0.0 for v in fc):
        return (float(fc[0]), float(fc[1]))
    return (float(node.position_m[0]), float(node.position_m[1]))


def node_footprint_dimensions(node: Any) -> tuple[float, float]:
    length = float(getattr(node, "footprint_length_m", 0.0) or 0.0)
    width = float(getattr(node, "footprint_width_m", 0.0) or 0.0)
    if length <= 0.0 or width <= 0.0:
        length, width = float(node.size_m[0]), float(node.size_m[1])
    if width > length:
        length, width = width, length
    return length, width


def node_footprint_yaw(node: Any) -> float:
    return float(getattr(node, "footprint_yaw_rad", 0.0) or 0.0)


def quaternion_from_yaw(yaw_rad: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(0.5 * float(yaw_rad)), math.cos(0.5 * float(yaw_rad)))
