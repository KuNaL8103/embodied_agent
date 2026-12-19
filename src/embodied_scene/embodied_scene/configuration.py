"""Loading and validation of RGB-D scene-understanding configuration."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class SceneConfigError(ValueError):
    """Invalid or missing scene-understanding configuration."""


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SceneConfigError(f"configuration file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SceneConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SceneConfigError(f"top-level YAML mapping expected in {path}")
    return data


def _require(mapping: Any, keys: tuple[str, ...], context: str) -> None:
    if not isinstance(mapping, dict):
        raise SceneConfigError(f"{context} must be a mapping")
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise SceneConfigError(f"{context} is missing required keys: {', '.join(missing)}")


def _finite(value: Any, context: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SceneConfigError(f"{context} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise SceneConfigError(f"{context} must be finite")
    if minimum is not None and number < minimum:
        raise SceneConfigError(f"{context} must be >= {minimum}")
    return number


def _positive_int(value: Any, context: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise SceneConfigError(f"{context} must be an integer >= {minimum}")
    return int(value)


def _triplet(value: Any, context: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise SceneConfigError(f"{context} must contain three numbers")
    return (
        _finite(value[0], f"{context}[0]"),
        _finite(value[1], f"{context}[1]"),
        _finite(value[2], f"{context}[2]"),
    )


def _string_list(value: Any, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise SceneConfigError(f"{context} must be a list of strings")
    return tuple(item for item in value if item)


def find_project_root(start: Path | None = None) -> Path:
    if start is not None:
        candidate = Path(start).resolve()
        if (candidate / "config").is_dir():
            return candidate
        for parent in candidate.parents:
            if (parent / "config").is_dir():
                return parent
    env_root = os.environ.get("EMBODIED_AGENT_ROOT")
    if env_root and (Path(env_root) / "config").is_dir():
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config").is_dir():
            return parent
    raise SceneConfigError("could not locate repository config directory")


def default_config_dir() -> Path:
    env_root = os.environ.get("EMBODIED_AGENT_ROOT")
    candidates: list[Path] = []
    if env_root:
        candidates.append(Path(env_root) / "config")
    try:
        candidates.append(find_project_root() / "config")
    except SceneConfigError:
        pass
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / "config")
        candidates.append(parent / "share" / "embodied_scene" / "config")
    for candidate in candidates:
        if (candidate / "scene.yaml").is_file():
            return candidate.resolve()
    raise SceneConfigError(
        "could not locate scene.yaml; set EMBODIED_AGENT_ROOT or pass config_dir"
    )


@dataclass(frozen=True)
class CoordinateFrameConfig:
    scene_frame: str
    robot_base_frame: str
    camera_optical_frame: str
    robot_base_translation_m: tuple[float, float, float]
    robot_base_orientation_xyzw: tuple[float, float, float, float]
    spatial_convention: dict[str, str]


@dataclass(frozen=True)
class FreshnessConfig:
    fresh_max_age_sim_s: float
    fresh_max_age_wall_s: float
    allow_stable_aged_scene_for_planning: bool
    max_planning_scene_age_sim_s: float
    max_planning_scene_age_wall_s: float
    max_robot_joint_drift_rad: float
    max_camera_translation_drift_m: float
    max_camera_rotation_drift_rad: float
    tf_max_time_offset_s: float
    graph_reuse_max_age_sim_s: float


@dataclass(frozen=True)
class RgbdConfig:
    color_topic: str
    depth_topic: str
    color_info_topic: str
    depth_info_topic: str
    clock_topic: str
    diagnostics_topic: str
    joint_states_topic: str
    tf_topic: str
    tf_static_topic: str
    optical_frame: str
    depth_encoding: str
    depth_units: str
    depth_aligned_with_color: bool
    buffer_size: int
    require_depth: bool
    min_depth_m: float
    max_depth_m: float


@dataclass(frozen=True)
class PointCloudConfig:
    mask_erosion_pixels: int
    small_mask_area_px: int
    small_mask_erosion_pixels: int
    depth_discontinuity_threshold_m: float
    discontinuity_window_size: int
    outlier_mad_scale: float
    min_valid_depth_fraction: float
    min_valid_depth_pixels: int
    min_points_before_filter: int
    voxel_size_m: float
    cluster_eps_m: float
    cluster_min_points: int
    dominant_cluster_min_ratio: float
    keep_small_object_min_points: int
    max_points_per_instance: int
    max_mask_pixels: int


@dataclass(frozen=True)
class TablePlaneConfig:
    center_m: tuple[float, float, float]
    half_extents_m: tuple[float, float, float]
    top_surface_z_m: float
    normal_world: tuple[float, float, float]
    prior_source: str
    enabled: bool
    ransac_distance_threshold_m: float
    ransac_iterations: int
    ransac_sample_limit_points: int
    ransac_seed: int
    support_roi_margin_m: float
    max_candidate_plane_z_m: float
    min_inliers: int
    min_inlier_ratio: float
    normal_angle_tolerance_deg: float
    height_tolerance_m: float
    residual_p90_max_m: float
    confidence_threshold: float
    allow_static_prior_fallback: bool


@dataclass(frozen=True)
class GeometryConfig:
    min_object_height_m: float
    max_object_height_m: float
    min_footprint_extent_m: float
    max_footprint_extent_m: float
    top_band_height_m: float
    top_band_fraction: float
    top_surface_min_points: int
    support_contact_tolerance_m: float
    support_plane_outlier_tolerance_m: float
    min_support_height_above_table_m: float
    sphere_fit_max_rms_m: float
    circle_fit_min_points: int
    circle_fit_max_rms_m: float
    roundness_tolerance_ratio: float
    yaw_observability_min_extent_ratio: float
    footprint_occlusion_boundary_fraction: float
    base_position_uncertainty_m: float
    base_dimension_uncertainty_m: float
    depth_sigma_m: float
    pixel_xy_sigma_m: float
    partial_position_uncertainty_m: float
    partial_dimension_uncertainty_m: float
    default_container_wall_thickness_m: float
    container_wall_thickness_tolerance_m: float
    container_bottom_thickness_m: float
    min_interior_points: int
    manipulation_quality_min: float
    manipulation_uncertainty_max_m: float


@dataclass(frozen=True)
class SemanticConsistencyConfig:
    duplicate_mask_iou_threshold: float
    duplicate_footprint_iou_threshold: float
    duplicate_center_distance_m: float
    duplicate_height_overlap_min: float
    preserve_nested_containers: bool
    visual_region_labels: tuple[str, ...]
    container_labels: tuple[str, ...]
    box_labels: tuple[str, ...]
    cylinder_labels: tuple[str, ...]
    sphere_labels: tuple[str, ...]
    elongated_labels: tuple[str, ...]
    irregular_labels: tuple[str, ...]
    min_physical_height_m: float
    flat_visual_region_max_height_m: float
    max_semantic_confidence_for_geometry: float


@dataclass(frozen=True)
class RobotExclusionConfig:
    enabled: bool
    frame_ids: tuple[str, ...]
    chain_frame_ids: tuple[str, ...]
    base_frame_id: str
    base_radius_m: float
    base_height_m: float
    link_radius_m: float
    hand_radius_m: float
    finger_radius_m: float
    segment_radius_m: float
    margin_m: float


@dataclass(frozen=True)
class ObstacleDiscoveryConfig:
    enabled: bool
    workspace_margin_m: float
    table_clearance_m: float
    max_height_above_table_m: float
    voxel_size_m: float
    cluster_eps_m: float
    cluster_min_points: int
    min_height_m: float
    min_footprint_extent_m: float
    semantic_membership_margin_m: float
    semantic_membership_fraction: float
    semantic_point_assignment_margin_m: float
    occlusion_padding_m: float
    obstacle_uncertainty_m: float
    max_clusters: int
    max_points_for_clustering: int
    robot_exclusion: RobotExclusionConfig


@dataclass(frozen=True)
class TrackingConfig:
    confirm_hits: int
    tentative_max_misses: int
    occlusion_timeout_s: float
    lost_timeout_s: float
    stale_timeout_s: float
    association_distance_m: float
    association_distance_per_uncertainty: float
    max_association_distance_m: float
    base_cost_gate: float
    label_mismatch_penalty: float
    color_mismatch_penalty: float
    size_mismatch_penalty: float
    geometry_overlap_bonus: float
    duplicate_merge_distance_m: float
    duplicate_merge_footprint_iou: float
    velocity_update_min_displacement_m: float
    max_speed_m_s: float
    uncertainty_growth_m_per_s: float
    uncertainty_growth_max_m: float
    max_tracks: int
    timestamp_epsilon_s: float


@dataclass(frozen=True)
class SpatialReasoningConfig:
    lateral_separation_min_m: float
    depth_separation_min_m: float
    relation_deadband_m: float
    near_distance_m: float
    near_deadband_m: float
    support_contact_tolerance_m: float
    support_footprint_overlap_min_fraction: float
    inside_xy_margin_m: float
    inside_min_xy_containment_fraction: float
    inside_vertical_clearance_min_m: float
    inside_below_rim_min_m: float
    size_ratio_threshold: float
    size_deadband_ratio: float
    obstruction_corridor_width_m: float
    obstruction_corridor_height_margin_m: float
    obstruction_start_radius_m: float
    obstruction_include_unknown_obstacles: bool
    geometry_quality_confidence_floor: float
    partial_confidence_scale: float
    uncertain_confidence_multiplier: float
    min_relation_confidence: float


@dataclass(frozen=True)
class CollisionConversionConfig:
    default_padding_m: float
    uncertainty_padding_scale: float
    min_geometry_dimension_m: float
    container_wall_thickness_m: float
    container_bottom_thickness_m: float
    include_unknown_obstacles: bool
    include_visual_regions: bool
    require_planning_usable: bool
    collision_frame_id: str


@dataclass(frozen=True)
class PerceptionInterfaceConfig:
    detect_action: str
    mode: str
    resource_profile: str
    default_timeout_s: float
    max_timeout_s: float
    observation_wait_timeout_s: float
    action_result_timeout_margin_s: float


@dataclass(frozen=True)
class NodeConfig:
    reject_concurrent_updates: bool
    max_warnings: int
    marker_visualization: bool
    marker_scale_m: float
    diagnostics_publish_period_s: float
    shutdown_timeout_s: float


@dataclass(frozen=True)
class SceneConfig:
    schema_version: int
    coordinates: CoordinateFrameConfig
    freshness: FreshnessConfig
    rgbd: RgbdConfig
    point_cloud: PointCloudConfig
    table_plane: TablePlaneConfig
    geometry: GeometryConfig
    semantic: SemanticConsistencyConfig
    obstacles: ObstacleDiscoveryConfig
    tracking: TrackingConfig
    spatial: SpatialReasoningConfig
    collision: CollisionConversionConfig
    perception_interface: PerceptionInterfaceConfig
    outputs: dict[str, str]
    node: NodeConfig
    config_path: str
    config_hash: str
    raw: dict[str, Any] = field(default_factory=dict)


def _parse_coordinates(block: dict[str, Any]) -> CoordinateFrameConfig:
    _require(
        block,
        (
            "scene_frame",
            "robot_base_frame",
            "camera_optical_frame",
            "robot_base_pose_in_world",
            "spatial_convention",
        ),
        "coordinate_frames",
    )
    pose = block["robot_base_pose_in_world"]
    _require(
        pose, ("translation_m", "orientation_xyzw"), "coordinate_frames.robot_base_pose_in_world"
    )
    orientation = pose["orientation_xyzw"]
    if not isinstance(orientation, list) or len(orientation) != 4:
        raise SceneConfigError(
            "robot_base_pose_in_world.orientation_xyzw must contain four numbers"
        )
    quat = tuple(_finite(v, f"orientation_xyzw[{i}]") for i, v in enumerate(orientation))
    norm = math.sqrt(sum(v * v for v in quat))
    if norm <= 1e-12:
        raise SceneConfigError("robot_base_pose_in_world orientation quaternion is degenerate")
    convention = block["spatial_convention"]
    _require(
        convention,
        (
            "positive_x",
            "positive_y",
            "positive_z",
            "left_of",
            "right_of",
            "in_front_of",
            "behind",
        ),
        "coordinate_frames.spatial_convention",
    )
    expected = {
        "positive_x": "forward_away_from_robot",
        "positive_y": "left",
        "positive_z": "up",
        "left_of": "positive_y",
        "right_of": "negative_y",
        "in_front_of": "closer_to_robot",
        "behind": "farther_from_robot",
    }
    for key, value in expected.items():
        if convention.get(key) != value:
            raise SceneConfigError(f"spatial_convention.{key} must be {value!r} (decision D9)")
    return CoordinateFrameConfig(
        scene_frame=str(block["scene_frame"]),
        robot_base_frame=str(block["robot_base_frame"]),
        camera_optical_frame=str(block["camera_optical_frame"]),
        robot_base_translation_m=_triplet(
            pose["translation_m"], "robot_base_pose_in_world.translation_m"
        ),
        robot_base_orientation_xyzw=(
            quat[0] / norm,
            quat[1] / norm,
            quat[2] / norm,
            quat[3] / norm,
        ),
        spatial_convention={str(k): str(v) for k, v in convention.items()},
    )


def _parse_freshness(block: dict[str, Any]) -> FreshnessConfig:
    _require(
        block,
        (
            "fresh_max_age_sim_s",
            "fresh_max_age_wall_s",
            "allow_stable_aged_scene_for_planning",
            "max_planning_scene_age_sim_s",
            "max_planning_scene_age_wall_s",
            "max_robot_joint_drift_rad",
            "max_camera_translation_drift_m",
            "max_camera_rotation_drift_rad",
            "tf_max_time_offset_s",
            "graph_reuse_max_age_sim_s",
        ),
        "observation_freshness",
    )
    return FreshnessConfig(
        fresh_max_age_sim_s=_finite(
            block["fresh_max_age_sim_s"], "fresh_max_age_sim_s", minimum=0.0
        ),
        fresh_max_age_wall_s=_finite(
            block["fresh_max_age_wall_s"], "fresh_max_age_wall_s", minimum=0.0
        ),
        allow_stable_aged_scene_for_planning=bool(block["allow_stable_aged_scene_for_planning"]),
        max_planning_scene_age_sim_s=_finite(
            block["max_planning_scene_age_sim_s"], "max_planning_scene_age_sim_s", minimum=0.0
        ),
        max_planning_scene_age_wall_s=_finite(
            block["max_planning_scene_age_wall_s"], "max_planning_scene_age_wall_s", minimum=0.0
        ),
        max_robot_joint_drift_rad=_finite(
            block["max_robot_joint_drift_rad"], "max_robot_joint_drift_rad", minimum=0.0
        ),
        max_camera_translation_drift_m=_finite(
            block["max_camera_translation_drift_m"], "max_camera_translation_drift_m", minimum=0.0
        ),
        max_camera_rotation_drift_rad=_finite(
            block["max_camera_rotation_drift_rad"], "max_camera_rotation_drift_rad", minimum=0.0
        ),
        tf_max_time_offset_s=_finite(
            block["tf_max_time_offset_s"], "tf_max_time_offset_s", minimum=0.0
        ),
        graph_reuse_max_age_sim_s=_finite(
            block["graph_reuse_max_age_sim_s"], "graph_reuse_max_age_sim_s", minimum=0.0
        ),
    )


def _parse_rgbd(block: dict[str, Any]) -> RgbdConfig:
    _require(
        block,
        (
            "color_topic",
            "depth_topic",
            "color_info_topic",
            "depth_info_topic",
            "clock_topic",
            "diagnostics_topic",
            "joint_states_topic",
            "tf_topic",
            "tf_static_topic",
            "optical_frame",
            "depth_encoding",
            "depth_units",
            "depth_aligned_with_color",
            "buffer_size",
            "require_depth",
            "min_depth_m",
            "max_depth_m",
        ),
        "rgbd",
    )
    if block["depth_encoding"] != "32FC1" or block["depth_units"] != "meters":
        raise SceneConfigError("rgbd depth must use 32FC1 encoding in meters (decision D10)")
    if block["depth_aligned_with_color"] is not True:
        raise SceneConfigError("rgbd.depth_aligned_with_color must be true")
    min_depth = _finite(block["min_depth_m"], "rgbd.min_depth_m", minimum=0.0)
    max_depth = _finite(block["max_depth_m"], "rgbd.max_depth_m", minimum=0.0)
    if min_depth <= 0.0 or max_depth <= min_depth:
        raise SceneConfigError("rgbd depth range must satisfy 0 < min_depth_m < max_depth_m")
    return RgbdConfig(
        color_topic=str(block["color_topic"]),
        depth_topic=str(block["depth_topic"]),
        color_info_topic=str(block["color_info_topic"]),
        depth_info_topic=str(block["depth_info_topic"]),
        clock_topic=str(block["clock_topic"]),
        diagnostics_topic=str(block["diagnostics_topic"]),
        joint_states_topic=str(block["joint_states_topic"]),
        tf_topic=str(block["tf_topic"]),
        tf_static_topic=str(block["tf_static_topic"]),
        optical_frame=str(block["optical_frame"]),
        depth_encoding=str(block["depth_encoding"]),
        depth_units=str(block["depth_units"]),
        depth_aligned_with_color=True,
        buffer_size=_positive_int(block["buffer_size"], "rgbd.buffer_size"),
        require_depth=bool(block["require_depth"]),
        min_depth_m=min_depth,
        max_depth_m=max_depth,
    )


def _parse_point_cloud(block: dict[str, Any]) -> PointCloudConfig:
    _require(
        block,
        (
            "mask_erosion_pixels",
            "small_mask_area_px",
            "small_mask_erosion_pixels",
            "depth_discontinuity_threshold_m",
            "discontinuity_window_size",
            "outlier_mad_scale",
            "min_valid_depth_fraction",
            "min_valid_depth_pixels",
            "min_points_before_filter",
            "voxel_size_m",
            "cluster_eps_m",
            "cluster_min_points",
            "dominant_cluster_min_ratio",
            "keep_small_object_min_points",
            "max_points_per_instance",
            "max_mask_pixels",
        ),
        "point_cloud",
    )
    return PointCloudConfig(
        mask_erosion_pixels=_positive_int(
            block["mask_erosion_pixels"], "point_cloud.mask_erosion_pixels", minimum=0
        ),
        small_mask_area_px=_positive_int(block["small_mask_area_px"], "small_mask_area_px"),
        small_mask_erosion_pixels=_positive_int(
            block["small_mask_erosion_pixels"], "small_mask_erosion_pixels", minimum=0
        ),
        depth_discontinuity_threshold_m=_finite(
            block["depth_discontinuity_threshold_m"],
            "depth_discontinuity_threshold_m",
            minimum=0.0,
        ),
        discontinuity_window_size=_positive_int(
            block["discontinuity_window_size"], "discontinuity_window_size"
        ),
        outlier_mad_scale=_finite(block["outlier_mad_scale"], "outlier_mad_scale", minimum=0.0),
        min_valid_depth_fraction=_finite(
            block["min_valid_depth_fraction"], "min_valid_depth_fraction", minimum=0.0
        ),
        min_valid_depth_pixels=_positive_int(
            block["min_valid_depth_pixels"], "min_valid_depth_pixels"
        ),
        min_points_before_filter=_positive_int(
            block["min_points_before_filter"], "min_points_before_filter"
        ),
        voxel_size_m=_finite(block["voxel_size_m"], "voxel_size_m", minimum=0.0),
        cluster_eps_m=_finite(block["cluster_eps_m"], "cluster_eps_m", minimum=0.0),
        cluster_min_points=_positive_int(block["cluster_min_points"], "cluster_min_points"),
        dominant_cluster_min_ratio=_finite(
            block["dominant_cluster_min_ratio"], "dominant_cluster_min_ratio", minimum=0.0
        ),
        keep_small_object_min_points=_positive_int(
            block["keep_small_object_min_points"], "keep_small_object_min_points"
        ),
        max_points_per_instance=_positive_int(
            block["max_points_per_instance"], "max_points_per_instance"
        ),
        max_mask_pixels=_positive_int(block["max_mask_pixels"], "max_mask_pixels"),
    )


def _parse_table(block: dict[str, Any]) -> TablePlaneConfig:
    _require(block, ("static_table_prior", "enabled"), "table_plane")
    prior = block["static_table_prior"]
    _require(
        prior,
        (
            "center_m",
            "half_extents_m",
            "top_surface_z_m",
            "normal_world",
            "prior_source",
        ),
        "table_plane.static_table_prior",
    )
    normal = _triplet(prior["normal_world"], "static_table_prior.normal_world")
    norm = math.sqrt(sum(v * v for v in normal))
    if norm <= 1e-12:
        raise SceneConfigError("table_plane.static_table_prior.normal_world is degenerate")
    if normal[2] / norm < 0.5:
        raise SceneConfigError("table_plane static prior normal must point upward")
    return TablePlaneConfig(
        center_m=_triplet(prior["center_m"], "static_table_prior.center_m"),
        half_extents_m=_triplet(prior["half_extents_m"], "static_table_prior.half_extents_m"),
        top_surface_z_m=_finite(prior["top_surface_z_m"], "static_table_prior.top_surface_z_m"),
        normal_world=(normal[0] / norm, normal[1] / norm, normal[2] / norm),
        prior_source=str(prior["prior_source"]),
        enabled=bool(block["enabled"]),
        ransac_distance_threshold_m=_finite(
            block["ransac_distance_threshold_m"], "ransac_distance_threshold_m", minimum=0.0
        ),
        ransac_iterations=_positive_int(block["ransac_iterations"], "ransac_iterations"),
        ransac_sample_limit_points=_positive_int(
            block["ransac_sample_limit_points"], "ransac_sample_limit_points"
        ),
        ransac_seed=_positive_int(block["ransac_seed"], "ransac_seed", minimum=0),
        support_roi_margin_m=_finite(
            block["support_roi_margin_m"], "support_roi_margin_m", minimum=0.0
        ),
        max_candidate_plane_z_m=_finite(
            block["max_candidate_plane_z_m"], "max_candidate_plane_z_m", minimum=0.0
        ),
        min_inliers=_positive_int(block["min_inliers"], "min_inliers"),
        min_inlier_ratio=_finite(block["min_inlier_ratio"], "min_inlier_ratio", minimum=0.0),
        normal_angle_tolerance_deg=_finite(
            block["normal_angle_tolerance_deg"], "normal_angle_tolerance_deg", minimum=0.0
        ),
        height_tolerance_m=_finite(block["height_tolerance_m"], "height_tolerance_m", minimum=0.0),
        residual_p90_max_m=_finite(block["residual_p90_max_m"], "residual_p90_max_m", minimum=0.0),
        confidence_threshold=_finite(
            block["confidence_threshold"], "confidence_threshold", minimum=0.0
        ),
        allow_static_prior_fallback=bool(block["allow_static_prior_fallback"]),
    )


def _parse_geometry(block: dict[str, Any]) -> GeometryConfig:
    keys = tuple(GeometryConfig.__dataclass_fields__.keys())
    _require(block, keys, "geometry")
    parsed = {}
    for key in keys:
        value = block[key]
        if key in ("top_surface_min_points", "circle_fit_min_points", "min_interior_points"):
            parsed[key] = _positive_int(value, f"geometry.{key}")
        else:
            parsed[key] = _finite(value, f"geometry.{key}", minimum=0.0)
    return GeometryConfig(**parsed)


def _parse_semantic(block: dict[str, Any]) -> SemanticConsistencyConfig:
    _require(
        block,
        (
            "duplicate_mask_iou_threshold",
            "duplicate_footprint_iou_threshold",
            "duplicate_center_distance_m",
            "duplicate_height_overlap_min",
            "preserve_nested_containers",
            "visual_region_labels",
            "container_labels",
            "box_labels",
            "cylinder_labels",
            "sphere_labels",
            "elongated_labels",
            "irregular_labels",
            "min_physical_height_m",
            "flat_visual_region_max_height_m",
            "max_semantic_confidence_for_geometry",
        ),
        "semantic_consistency",
    )
    return SemanticConsistencyConfig(
        duplicate_mask_iou_threshold=_finite(
            block["duplicate_mask_iou_threshold"], "duplicate_mask_iou_threshold", minimum=0.0
        ),
        duplicate_footprint_iou_threshold=_finite(
            block["duplicate_footprint_iou_threshold"],
            "duplicate_footprint_iou_threshold",
            minimum=0.0,
        ),
        duplicate_center_distance_m=_finite(
            block["duplicate_center_distance_m"], "duplicate_center_distance_m", minimum=0.0
        ),
        duplicate_height_overlap_min=_finite(
            block["duplicate_height_overlap_min"], "duplicate_height_overlap_min", minimum=0.0
        ),
        preserve_nested_containers=bool(block["preserve_nested_containers"]),
        visual_region_labels=_string_list(block["visual_region_labels"], "visual_region_labels"),
        container_labels=_string_list(block["container_labels"], "container_labels"),
        box_labels=_string_list(block["box_labels"], "box_labels"),
        cylinder_labels=_string_list(block["cylinder_labels"], "cylinder_labels"),
        sphere_labels=_string_list(block["sphere_labels"], "sphere_labels"),
        elongated_labels=_string_list(block["elongated_labels"], "elongated_labels"),
        irregular_labels=_string_list(block["irregular_labels"], "irregular_labels"),
        min_physical_height_m=_finite(
            block["min_physical_height_m"], "min_physical_height_m", minimum=0.0
        ),
        flat_visual_region_max_height_m=_finite(
            block["flat_visual_region_max_height_m"], "flat_visual_region_max_height_m", minimum=0.0
        ),
        max_semantic_confidence_for_geometry=_finite(
            block["max_semantic_confidence_for_geometry"],
            "max_semantic_confidence_for_geometry",
        ),
    )


def _parse_obstacles(block: dict[str, Any]) -> ObstacleDiscoveryConfig:
    _require(
        block,
        (
            "enabled",
            "workspace_margin_m",
            "table_clearance_m",
            "max_height_above_table_m",
            "voxel_size_m",
            "cluster_eps_m",
            "cluster_min_points",
            "min_height_m",
            "min_footprint_extent_m",
            "semantic_membership_margin_m",
            "semantic_membership_fraction",
            "semantic_point_assignment_margin_m",
            "occlusion_padding_m",
            "obstacle_uncertainty_m",
            "max_clusters",
            "max_points_for_clustering",
            "robot_exclusion",
        ),
        "obstacle_discovery",
    )
    robot = block["robot_exclusion"]
    _require(
        robot,
        (
            "enabled",
            "frame_ids",
            "chain_frame_ids",
            "base_frame_id",
            "base_radius_m",
            "base_height_m",
            "link_radius_m",
            "hand_radius_m",
            "finger_radius_m",
            "segment_radius_m",
            "margin_m",
        ),
        "obstacle_discovery.robot_exclusion",
    )
    robot_cfg = RobotExclusionConfig(
        enabled=bool(robot["enabled"]),
        frame_ids=_string_list(robot["frame_ids"], "robot_exclusion.frame_ids"),
        chain_frame_ids=_string_list(robot["chain_frame_ids"], "robot_exclusion.chain_frame_ids"),
        base_frame_id=str(robot["base_frame_id"]),
        base_radius_m=_finite(robot["base_radius_m"], "base_radius_m", minimum=0.0),
        base_height_m=_finite(robot["base_height_m"], "base_height_m", minimum=0.0),
        link_radius_m=_finite(robot["link_radius_m"], "link_radius_m", minimum=0.0),
        hand_radius_m=_finite(robot["hand_radius_m"], "hand_radius_m", minimum=0.0),
        finger_radius_m=_finite(robot["finger_radius_m"], "finger_radius_m", minimum=0.0),
        segment_radius_m=_finite(robot["segment_radius_m"], "segment_radius_m", minimum=0.0),
        margin_m=_finite(robot["margin_m"], "margin_m", minimum=0.0),
    )
    return ObstacleDiscoveryConfig(
        enabled=bool(block["enabled"]),
        workspace_margin_m=_finite(block["workspace_margin_m"], "workspace_margin_m", minimum=0.0),
        table_clearance_m=_finite(block["table_clearance_m"], "table_clearance_m", minimum=0.0),
        max_height_above_table_m=_finite(
            block["max_height_above_table_m"], "max_height_above_table_m", minimum=0.0
        ),
        voxel_size_m=_finite(block["voxel_size_m"], "voxel_size_m", minimum=0.0),
        cluster_eps_m=_finite(block["cluster_eps_m"], "cluster_eps_m", minimum=0.0),
        cluster_min_points=_positive_int(block["cluster_min_points"], "cluster_min_points"),
        min_height_m=_finite(block["min_height_m"], "min_height_m", minimum=0.0),
        min_footprint_extent_m=_finite(
            block["min_footprint_extent_m"], "min_footprint_extent_m", minimum=0.0
        ),
        semantic_membership_margin_m=_finite(
            block["semantic_membership_margin_m"], "semantic_membership_margin_m", minimum=0.0
        ),
        semantic_membership_fraction=_finite(
            block["semantic_membership_fraction"], "semantic_membership_fraction", minimum=0.0
        ),
        semantic_point_assignment_margin_m=_finite(
            block["semantic_point_assignment_margin_m"],
            "semantic_point_assignment_margin_m",
            minimum=0.0,
        ),
        occlusion_padding_m=_finite(
            block["occlusion_padding_m"], "occlusion_padding_m", minimum=0.0
        ),
        obstacle_uncertainty_m=_finite(
            block["obstacle_uncertainty_m"], "obstacle_uncertainty_m", minimum=0.0
        ),
        max_clusters=_positive_int(block["max_clusters"], "max_clusters"),
        max_points_for_clustering=_positive_int(
            block["max_points_for_clustering"], "max_points_for_clustering"
        ),
        robot_exclusion=robot_cfg,
    )


def _parse_tracking(block: dict[str, Any]) -> TrackingConfig:
    keys = tuple(TrackingConfig.__dataclass_fields__.keys())
    _require(block, keys, "tracking")
    parsed: dict[str, Any] = {}
    for key in keys:
        if key in ("confirm_hits", "tentative_max_misses", "max_tracks"):
            parsed[key] = _positive_int(block[key], f"tracking.{key}")
        else:
            parsed[key] = _finite(block[key], f"tracking.{key}", minimum=0.0)
    return TrackingConfig(**parsed)


def _parse_spatial(block: dict[str, Any]) -> SpatialReasoningConfig:
    keys = tuple(SpatialReasoningConfig.__dataclass_fields__.keys())
    _require(block, keys, "spatial_reasoning")
    parsed: dict[str, Any] = {}
    for key in keys:
        if key == "obstruction_include_unknown_obstacles":
            parsed[key] = bool(block[key])
        else:
            parsed[key] = _finite(block[key], f"spatial_reasoning.{key}", minimum=0.0)
    return SpatialReasoningConfig(**parsed)


def _parse_collision(block: dict[str, Any]) -> CollisionConversionConfig:
    keys = tuple(CollisionConversionConfig.__dataclass_fields__.keys())
    _require(block, keys, "collision_conversion")
    return CollisionConversionConfig(
        default_padding_m=_finite(block["default_padding_m"], "default_padding_m", minimum=0.0),
        uncertainty_padding_scale=_finite(
            block["uncertainty_padding_scale"], "uncertainty_padding_scale", minimum=0.0
        ),
        min_geometry_dimension_m=_finite(
            block["min_geometry_dimension_m"], "min_geometry_dimension_m", minimum=0.0
        ),
        container_wall_thickness_m=_finite(
            block["container_wall_thickness_m"], "container_wall_thickness_m", minimum=0.0
        ),
        container_bottom_thickness_m=_finite(
            block["container_bottom_thickness_m"], "container_bottom_thickness_m", minimum=0.0
        ),
        include_unknown_obstacles=bool(block["include_unknown_obstacles"]),
        include_visual_regions=bool(block["include_visual_regions"]),
        require_planning_usable=bool(block["require_planning_usable"]),
        collision_frame_id=str(block["collision_frame_id"]),
    )


def _parse_perception_interface(block: dict[str, Any]) -> PerceptionInterfaceConfig:
    _require(
        block,
        (
            "detect_action",
            "mode",
            "resource_profile",
            "default_timeout_s",
            "max_timeout_s",
            "observation_wait_timeout_s",
            "action_result_timeout_margin_s",
        ),
        "perception_interface",
    )
    default_timeout = _finite(block["default_timeout_s"], "default_timeout_s", minimum=0.0)
    max_timeout = _finite(block["max_timeout_s"], "max_timeout_s", minimum=0.0)
    if default_timeout <= 0.0 or max_timeout < default_timeout:
        raise SceneConfigError(
            "perception timeout must satisfy 0 < default_timeout_s <= max_timeout_s"
        )
    return PerceptionInterfaceConfig(
        detect_action=str(block["detect_action"]),
        mode=str(block["mode"]),
        resource_profile=str(block["resource_profile"]),
        default_timeout_s=default_timeout,
        max_timeout_s=max_timeout,
        observation_wait_timeout_s=_finite(
            block["observation_wait_timeout_s"], "observation_wait_timeout_s", minimum=0.0
        ),
        action_result_timeout_margin_s=_finite(
            block["action_result_timeout_margin_s"],
            "action_result_timeout_margin_s",
            minimum=0.0,
        ),
    )


def _parse_outputs(block: dict[str, Any]) -> dict[str, str]:
    _require(
        block,
        ("graph_topic", "markers_topic", "diagnostics_topic", "get_graph_service", "update_action"),
        "outputs",
    )
    return {str(k): str(v) for k, v in block.items()}


def _parse_node(block: dict[str, Any]) -> NodeConfig:
    _require(
        block,
        (
            "reject_concurrent_updates",
            "max_warnings",
            "marker_visualization",
            "marker_scale_m",
            "diagnostics_publish_period_s",
            "shutdown_timeout_s",
        ),
        "node",
    )
    return NodeConfig(
        reject_concurrent_updates=bool(block["reject_concurrent_updates"]),
        max_warnings=_positive_int(block["max_warnings"], "node.max_warnings"),
        marker_visualization=bool(block["marker_visualization"]),
        marker_scale_m=_finite(block["marker_scale_m"], "node.marker_scale_m", minimum=0.0),
        diagnostics_publish_period_s=_finite(
            block["diagnostics_publish_period_s"], "node.diagnostics_publish_period_s", minimum=0.0
        ),
        shutdown_timeout_s=_finite(
            block["shutdown_timeout_s"], "node.shutdown_timeout_s", minimum=0.0
        ),
    )


def load_scene_config(
    config_dir: Path | str | None = None,
    *,
    config_file: Path | str | None = None,
) -> SceneConfig:
    cfg_dir = Path(config_dir) if config_dir is not None else default_config_dir()
    path = Path(config_file) if config_file is not None else cfg_dir / "scene.yaml"
    data = _load_yaml(path)
    _require(data, ("scene_understanding",), "scene configuration")
    block = data["scene_understanding"]
    _require(
        block,
        (
            "schema_version",
            "coordinate_frames",
            "observation_freshness",
            "rgbd",
            "point_cloud",
            "table_plane",
            "geometry",
            "semantic_consistency",
            "obstacle_discovery",
            "tracking",
            "spatial_reasoning",
            "collision_conversion",
            "perception_interface",
            "outputs",
            "node",
        ),
        "scene_understanding",
    )
    schema_version = _positive_int(block["schema_version"], "schema_version")
    if schema_version != 1:
        raise SceneConfigError(f"unsupported scene schema_version {schema_version}")
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    config_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return SceneConfig(
        schema_version=schema_version,
        coordinates=_parse_coordinates(block["coordinate_frames"]),
        freshness=_parse_freshness(block["observation_freshness"]),
        rgbd=_parse_rgbd(block["rgbd"]),
        point_cloud=_parse_point_cloud(block["point_cloud"]),
        table_plane=_parse_table(block["table_plane"]),
        geometry=_parse_geometry(block["geometry"]),
        semantic=_parse_semantic(block["semantic_consistency"]),
        obstacles=_parse_obstacles(block["obstacle_discovery"]),
        tracking=_parse_tracking(block["tracking"]),
        spatial=_parse_spatial(block["spatial_reasoning"]),
        collision=_parse_collision(block["collision_conversion"]),
        perception_interface=_parse_perception_interface(block["perception_interface"]),
        outputs=_parse_outputs(block["outputs"]),
        node=_parse_node(block["node"]),
        config_path=str(path.resolve()),
        config_hash=config_hash,
        raw=data,
    )
