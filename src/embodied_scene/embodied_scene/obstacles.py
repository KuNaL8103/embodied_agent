"""Depth-based unknown-obstacle discovery and robot exclusion."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .configuration import ObstacleDiscoveryConfig, RobotExclusionConfig, SceneConfig
from .geometry import (
    CameraModel,
    RigidTransform,
    backproject_depth_world,
    chamber_volume_from_size,
    matrix_to_quaternion_xyzw,
    minimum_area_rectangle_2d,
    rotation_from_yaw,
)
from .objects import ObjectGeometry
from .support import PlaneEstimate


@dataclass
class RobotExclusionModel:
    """Conservative robot occupancy built from timestamp-correct link frames."""

    segments: list[tuple[np.ndarray, np.ndarray, float]] = field(default_factory=list)
    spheres: list[tuple[np.ndarray, float]] = field(default_factory=list)
    source_frames: list[str] = field(default_factory=list)
    timestamp_s: float | None = None

    def contains(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        if len(pts) == 0:
            return np.zeros(0, dtype=bool)
        result = np.zeros(len(pts), dtype=bool)
        for center, radius in self.spheres:
            result |= np.linalg.norm(pts - np.asarray(center, dtype=float), axis=1) <= float(radius)
        for start, end, radius in self.segments:
            a = np.asarray(start, dtype=float)
            b = np.asarray(end, dtype=float)
            direction = b - a
            length_sq = float(np.dot(direction, direction))
            if length_sq <= 1e-12:
                distance = np.linalg.norm(pts - a, axis=1)
            else:
                t = np.clip(((pts - a) @ direction) / length_sq, 0.0, 1.0)
                closest = a[None, :] + t[:, None] * direction[None, :]
                distance = np.linalg.norm(pts - closest, axis=1)
            result |= distance <= float(radius)
        return result

    def as_dict(self) -> dict[str, Any]:
        return {
            "segment_count": len(self.segments),
            "sphere_count": len(self.spheres),
            "source_frames": list(self.source_frames),
            "timestamp_s": self.timestamp_s,
        }


def build_robot_exclusion_model(
    link_poses_world: dict[
        str, tuple[tuple[float, float, float], tuple[float, float, float, float]]
    ],
    config: RobotExclusionConfig,
    *,
    timestamp_s: float | None = None,
) -> RobotExclusionModel:
    """Build conservative capsules/spheres from world poses of configured robot frames."""

    if not config.enabled:
        return RobotExclusionModel(timestamp_s=timestamp_s)
    margin = float(config.margin_m)
    required = [frame for frame in config.frame_ids if frame not in link_poses_world]
    if required:
        raise ValueError(f"missing robot link poses for frames: {', '.join(required)}")
    positions = {
        frame: np.asarray(link_poses_world[frame][0], dtype=float) for frame in config.frame_ids
    }
    spheres: list[tuple[np.ndarray, float]] = []
    segments: list[tuple[np.ndarray, np.ndarray, float]] = []
    base_id = config.base_frame_id
    if base_id in positions:
        base = positions[base_id]
        up = np.array([0.0, 0.0, 1.0], dtype=float)
        segments.append(
            (
                base.copy(),
                base + up * float(config.base_height_m),
                float(config.base_radius_m) + margin,
            )
        )
    chain = [frame for frame in config.chain_frame_ids if frame in positions]
    for index, frame in enumerate(chain):
        radius = float(config.link_radius_m)
        if frame in ("panda_hand", "hand"):
            radius = float(config.hand_radius_m)
        elif "finger" in frame:
            radius = float(config.finger_radius_m)
        if frame != base_id:
            spheres.append((positions[frame].copy(), radius + margin))
        if index + 1 < len(chain):
            next_frame = chain[index + 1]
            next_radius = float(config.link_radius_m)
            if next_frame in ("panda_hand", "hand"):
                next_radius = float(config.hand_radius_m)
            elif "finger" in next_frame:
                next_radius = float(config.finger_radius_m)
            segments.append(
                (
                    positions[frame].copy(),
                    positions[next_frame].copy(),
                    max(radius, next_radius, float(config.segment_radius_m)) + margin,
                )
            )
    for frame in config.frame_ids:
        if frame in chain:
            continue
        radius = float(config.finger_radius_m) if "finger" in frame else float(config.link_radius_m)
        spheres.append((positions[frame].copy(), radius + margin))
    return RobotExclusionModel(
        segments=segments,
        spheres=spheres,
        source_frames=list(config.frame_ids),
        timestamp_s=timestamp_s,
    )


@dataclass
class ObstacleDiscoveryResult:
    valid: bool
    status: str
    obstacles: list[ObjectGeometry] = field(default_factory=list)
    raw_cluster_count: int = 0
    cluster_count_accepted: int = 0
    candidate_point_count: int = 0
    semantic_excluded_point_count: int = 0
    robot_excluded_point_count: int = 0
    skipped_flat_cluster_count: int = 0
    skipped_small_cluster_count: int = 0
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    timing_s: float = 0.0
    robot_exclusion: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "status": self.status,
            "obstacle_count": len(self.obstacles),
            "raw_cluster_count": int(self.raw_cluster_count),
            "cluster_count_accepted": int(self.cluster_count_accepted),
            "candidate_point_count": int(self.candidate_point_count),
            "semantic_excluded_point_count": int(self.semantic_excluded_point_count),
            "robot_excluded_point_count": int(self.robot_excluded_point_count),
            "skipped_flat_cluster_count": int(self.skipped_flat_cluster_count),
            "skipped_small_cluster_count": int(self.skipped_small_cluster_count),
            "flags": list(self.flags),
            "warnings": list(self.warnings),
            "timing_s": float(self.timing_s),
            "robot_exclusion": dict(self.robot_exclusion),
            "obstacles": [item.as_dict() for item in self.obstacles],
        }


def _voxel_downsample(points: np.ndarray, voxel_size_m: float) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 3)
    keys = np.floor(points / float(voxel_size_m)).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 3), dtype=float)
    np.add.at(sums, inverse, points)
    return sums / counts[:, None]


def _cluster_dbscan(points: np.ndarray, *, eps_m: float, min_points: int) -> list[np.ndarray]:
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
    except Exception:  # noqa: BLE001
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree

        pairs = cKDTree(np.asarray(points, dtype=float)).query_pairs(
            r=float(eps_m), output_type="ndarray"
        )
        if len(pairs) == 0:
            return []
        graph = sp.coo_matrix(
            (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
            shape=(len(points), len(points)),
        )
        _, labels = connected_components(graph, directed=False)
        labels = labels.astype(int)
    clusters: list[np.ndarray] = []
    for label in sorted(set(int(v) for v in labels)):
        if label < 0:
            continue
        member = np.asarray(points)[labels == label]
        if len(member) >= int(min_points):
            clusters.append(member)
    return clusters


def discover_unknown_obstacles(
    depth: np.ndarray,
    camera: CameraModel,
    transform_world_optical: RigidTransform,
    support_plane: PlaneEstimate,
    semantic_objects: list[tuple[ObjectGeometry, np.ndarray]],
    *,
    config: SceneConfig,
    robot_exclusion_model: RobotExclusionModel | None = None,
    depth_min_m: float = 0.05,
    depth_max_m: float = 5.0,
) -> ObstacleDiscoveryResult:
    """Find occupied non-table regions not explained by semantic object estimates."""

    started = time.perf_counter()
    obstacle_cfg: ObstacleDiscoveryConfig = config.obstacles
    if not obstacle_cfg.enabled:
        return ObstacleDiscoveryResult(
            valid=True,
            status="DISABLED",
            timing_s=time.perf_counter() - started,
            warnings=["obstacle discovery disabled by configuration"],
        )
    if not support_plane.valid:
        return ObstacleDiscoveryResult(
            valid=False,
            status="SUPPORT_PLANE_INVALID",
            timing_s=time.perf_counter() - started,
            warnings=["unknown obstacle discovery requires a valid support plane"],
        )
    try:
        points_world, valid = backproject_depth_world(depth, camera, transform_world_optical)
    except Exception as exc:  # noqa: BLE001
        return ObstacleDiscoveryResult(
            valid=False,
            status="INVALID_DEPTH",
            flags=[type(exc).__name__],
            timing_s=time.perf_counter() - started,
            warnings=[f"depth back-projection failed: {exc}"],
        )
    depth_cube = np.asarray(depth, dtype=np.float64)
    valid_mask = valid & (depth_cube >= float(depth_min_m)) & (depth_cube <= float(depth_max_m))
    flat = points_world[valid_mask]
    if len(flat) == 0:
        return ObstacleDiscoveryResult(
            valid=False,
            status="NO_VALID_DEPTH",
            timing_s=time.perf_counter() - started,
            warnings=["no valid depth points available for obstacle discovery"],
        )
    center = np.asarray(config.table_plane.center_m, dtype=float)
    half = np.asarray(config.table_plane.half_extents_m, dtype=float) + float(
        obstacle_cfg.workspace_margin_m
    )
    heights = support_plane.height_above_plane_m(flat)
    roi = (
        (np.abs(flat[:, 0] - center[0]) <= half[0])
        & (np.abs(flat[:, 1] - center[1]) <= half[1])
        & (heights >= float(obstacle_cfg.table_clearance_m))
        & (heights <= float(obstacle_cfg.max_height_above_table_m))
    )
    candidates = flat[roi]
    if len(candidates) == 0:
        return ObstacleDiscoveryResult(
            valid=True,
            status="NO_OCCUPANCY",
            timing_s=time.perf_counter() - started,
        )
    flags: list[str] = []
    warnings: list[str] = []
    robot_excluded = 0
    if obstacle_cfg.robot_exclusion.enabled:
        if robot_exclusion_model is None:
            flags.append("robot_exclusion_unavailable")
            warnings.append(
                "robot link exclusion geometry unavailable; robot surfaces may appear as unknown "
                "obstacles conservatively"
            )
        else:
            robot_mask = robot_exclusion_model.contains(candidates)
            robot_excluded = int(robot_mask.sum())
            candidates = candidates[~robot_mask]
            if len(candidates) == 0:
                return ObstacleDiscoveryResult(
                    valid=True,
                    status="NO_OCCUPANCY_AFTER_ROBOT_EXCLUSION",
                    candidate_point_count=0,
                    robot_excluded_point_count=robot_excluded,
                    flags=flags,
                    warnings=warnings,
                    timing_s=time.perf_counter() - started,
                    robot_exclusion=robot_exclusion_model.as_dict(),
                )
    semantic_excluded = 0
    physical_semantic = [
        (geometry, cloud)
        for geometry, cloud in semantic_objects
        if geometry.valid and geometry.shape != "visual_region" and len(cloud) > 0
    ]
    if physical_semantic:
        from scipy.spatial import cKDTree

        semantic_points = np.concatenate([cloud for _geom, cloud in physical_semantic], axis=0)
        tree = cKDTree(semantic_points)
        distances, _ = tree.query(candidates, k=1)
        semantic_mask = distances <= float(obstacle_cfg.semantic_point_assignment_margin_m)
        semantic_excluded = int(semantic_mask.sum())
        candidates = candidates[~semantic_mask]
    if len(candidates) == 0:
        return ObstacleDiscoveryResult(
            valid=True,
            status="NO_UNMATCHED_OCCUPANCY",
            candidate_point_count=0,
            semantic_excluded_point_count=semantic_excluded,
            robot_excluded_point_count=robot_excluded,
            flags=flags,
            warnings=warnings,
            timing_s=time.perf_counter() - started,
            robot_exclusion=(
                robot_exclusion_model.as_dict() if robot_exclusion_model is not None else {}
            ),
        )
    voxel = _voxel_downsample(candidates, float(obstacle_cfg.voxel_size_m))
    if len(voxel) > int(obstacle_cfg.max_points_for_clustering):
        stride = int(math.ceil(len(voxel) / int(obstacle_cfg.max_points_for_clustering)))
        voxel = voxel[::stride]
    cluster_sets = _cluster_dbscan(
        voxel,
        eps_m=float(obstacle_cfg.cluster_eps_m),
        min_points=int(obstacle_cfg.cluster_min_points),
    )
    cluster_sets.sort(
        key=lambda item: (-len(item), float(item[:, 0].mean()), float(item[:, 1].mean()))
    )
    raw_cluster_count = len(cluster_sets)
    obstacles: list[ObjectGeometry] = []
    skipped_flat = 0
    skipped_small = 0
    semantic_cloud_geoms = physical_semantic
    for cluster in cluster_sets:
        if len(obstacles) >= int(obstacle_cfg.max_clusters):
            warnings.append("unknown obstacle cluster count truncated by configuration limit")
            break
        cluster_heights = support_plane.height_above_plane_m(cluster)
        top_height = float(np.percentile(cluster_heights, 99.5))
        lowest_height = float(max(0.0, np.percentile(cluster_heights, 1.0)))
        if top_height < float(obstacle_cfg.min_height_m):
            skipped_flat += 1
            continue
        bottom_height = 0.0 if lowest_height <= 0.025 else lowest_height
        height = top_height - bottom_height
        if height < float(obstacle_cfg.min_height_m):
            skipped_flat += 1
            continue
        band_threshold = max(float(obstacle_cfg.min_height_m), 0.10 * top_height)
        footprint_points = cluster[cluster_heights >= band_threshold]
        if len(footprint_points) < 3:
            footprint_points = cluster
        try:
            rect = minimum_area_rectangle_2d(footprint_points[:, :2])
        except Exception:  # noqa: BLE001
            skipped_small += 1
            continue
        if min(rect.length_m, rect.width_m) < float(obstacle_cfg.min_footprint_extent_m) or max(
            rect.length_m, rect.width_m
        ) > float(config.geometry.max_footprint_extent_m):
            skipped_small += 1
            continue
        center_xy = rect.center_xy
        nx, ny, nz = support_plane.normal_world
        plane_z = (
            (float(support_plane.offset_m) - nx * center_xy[0] - ny * center_xy[1]) / nz
            if abs(nz) > 1e-6
            else float(support_plane.table_top_z_m)
        )
        center_z = float(plane_z) + bottom_height + 0.5 * height
        ratio = max(rect.length_m, rect.width_m) / max(min(rect.length_m, rect.width_m), 1e-9)
        yaw_observable = ratio >= float(config.geometry.yaw_observability_min_extent_ratio)
        yaw_period = math.pi if yaw_observable else 0.0
        yaw_rad = rect.yaw_rad if yaw_observable else 0.0
        orientation = matrix_to_quaternion_xyzw(rotation_from_yaw(rect.yaw_rad))
        # Cluster quality based purely on depth evidence density/coverage.
        valid_fraction = min(1.0, len(cluster) / 80.0)
        height_support = min(1.0, top_height / 0.08)
        quality = float(max(0.15, min(0.85, 0.45 * valid_fraction + 0.25 * height_support + 0.15)))
        inflation = float(obstacle_cfg.occlusion_padding_m) + float(
            obstacle_cfg.obstacle_uncertainty_m
        )
        pos_sigma = float(obstacle_cfg.obstacle_uncertainty_m) + float(
            obstacle_cfg.occlusion_padding_m
        )
        dim_sigma = float(obstacle_cfg.occlusion_padding_m) + float(
            obstacle_cfg.obstacle_uncertainty_m
        )
        support_surface = "table" if bottom_height <= 0.025 else "unknown"
        size_xyz = (rect.length_m, rect.width_m, height)
        footprint_area = rect.area_m2
        geometry = ObjectGeometry(
            valid=True,
            shape="unknown_obstacle",
            flags=[
                "depth_obstacle_unknown",
                "single_view_backside_unobserved",
                "semantic_label_absent",
            ]
            + ([] if yaw_observable else ["rotationally_symmetric_yaw_unobservable"]),
            center_xyz=(
                float(center_xy[0]),
                float(center_xy[1]),
                float(center_z),
            ),
            orientation_xyzw=tuple(float(v) for v in orientation),  # type: ignore[arg-type]
            yaw_rad=float(yaw_rad),
            yaw_observable=bool(yaw_observable),
            yaw_period_rad=float(yaw_period),
            size_xyz=tuple(float(v) for v in size_xyz),  # type: ignore[arg-type]
            footprint_center_xy=(float(center_xy[0]), float(center_xy[1])),
            footprint_yaw_rad=float(rect.yaw_rad),
            footprint_length_m=float(rect.length_m),
            footprint_width_m=float(rect.width_m),
            footprint_area_m2=float(footprint_area),
            volume_m3=float(chamber_volume_from_size(size_xyz)),
            height_m=float(height),
            top_height_above_support_m=float(top_height),
            measured_lowest_height_m=float(lowest_height),
            bottom_height_above_support_m=float(bottom_height),
            support_surface=support_surface,
            geometry_quality=quality,
            position_uncertainty_m=(pos_sigma, pos_sigma, pos_sigma),
            dimension_uncertainty_m=(dim_sigma, dim_sigma, dim_sigma),
            position_uncertainty_scalar_m=pos_sigma,
            dimension_uncertainty_scalar_m=dim_sigma,
            partial_observation=True,
            occlusion_boundary_fraction=1.0,
            border_truncated=False,
            fit_residual_m=0.0,
            candidate_graspable_width_m=0.0,
            interior=None,
            measured_quantities={
                "cluster_point_count": int(len(cluster)),
                "top_height_above_support_m": float(top_height),
                "lowest_visible_height_above_support_m": float(lowest_height),
                "footprint_rectangle_length_m": float(rect.length_m),
                "footprint_rectangle_width_m": float(rect.width_m),
                "conservative_inflation_applied_m": float(inflation),
            },
            inferred_quantities={
                "unknown_object_identity": True,
                "hidden_backside_and_occluded_regions_unobserved": True,
            },
            point_count=int(len(cluster)),
            point_cloud_summary={
                "source": "depth_unknown_occupancy",
                "voxel_size_m": float(obstacle_cfg.voxel_size_m),
            },
        )
        obstacles.append(geometry)
    # Lightweight duplicate guard against overlapping semantic geometry surfaces.
    accepted: list[ObjectGeometry] = []
    for obstacle in obstacles:
        duplicate = False
        for geometry, _cloud in semantic_cloud_geoms:
            if (
                geometry.footprint_length_m > 0.0
                and obstacle.footprint_length_m > 0.0
                and _footprint_overlap_ratio(obstacle, geometry) >= 0.75
                and abs(obstacle.center_xyz[2] - geometry.center_xyz[2])
                <= 0.5 * (obstacle.height_m + geometry.height_m)
            ):
                duplicate = True
                break
        if not duplicate:
            accepted.append(obstacle)
    return ObstacleDiscoveryResult(
        valid=True,
        status="OK" if accepted or not flags else "DEGRADED",
        obstacles=accepted,
        raw_cluster_count=raw_cluster_count,
        cluster_count_accepted=len(accepted),
        candidate_point_count=int(len(candidates)),
        semantic_excluded_point_count=semantic_excluded,
        robot_excluded_point_count=robot_excluded,
        skipped_flat_cluster_count=skipped_flat,
        skipped_small_cluster_count=skipped_small,
        flags=flags,
        warnings=warnings
        + (
            ["single-view depth cannot observe fully hidden obstacles or free space behind objects"]
            if accepted
            else []
        ),
        timing_s=time.perf_counter() - started,
        robot_exclusion=(
            robot_exclusion_model.as_dict() if robot_exclusion_model is not None else {}
        ),
    )


def _footprint_overlap_ratio(first: ObjectGeometry, second: ObjectGeometry) -> float:
    """Conservative fraction of first footprint contained in second oriented rectangle."""

    c = math.cos(-second.footprint_yaw_rad)
    s = math.sin(-second.footprint_yaw_rad)
    gyaw = first.footprint_yaw_rad
    gc = math.cos(gyaw)
    gs = math.sin(gyaw)
    # Sample a grid on the first footprint.
    grid_n = 24
    xs = np.linspace(-0.5 * first.footprint_length_m, 0.5 * first.footprint_length_m, grid_n)
    ys = np.linspace(-0.5 * first.footprint_width_m, 0.5 * first.footprint_width_m, grid_n)
    gx, gy = np.meshgrid(xs, ys)
    local = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    world_pts = local @ np.array([[gc, gs], [-gs, gc]]) + np.asarray(
        first.footprint_center_xy, dtype=float
    )
    dx = world_pts[:, 0] - second.footprint_center_xy[0]
    dy = world_pts[:, 1] - second.footprint_center_xy[1]
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    inside = (np.abs(lx) <= 0.5 * second.footprint_length_m) & (
        np.abs(ly) <= 0.5 * second.footprint_width_m
    )
    return float(inside.mean())
