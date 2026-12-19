"""Synthetic fixtures and helpers for scene-understanding unit/integration tests."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SCENE_WIDTH = 640
SCENE_HEIGHT = 480
SCENE_FX = 579.4112549695428
SCENE_FY = 579.4112549695428
SCENE_CX = 319.5
SCENE_CY = 239.5
TABLE_TOP_Z = 0.26
CAMERA_POSITION = np.array([1.15, -0.48, 0.88], dtype=float)
CAMERA_TARGET = np.array([0.46, 0.0, 0.30], dtype=float)
TABLE_CENTER = np.array([0.45, 0.0, 0.24], dtype=float)
TABLE_HALF = np.array([0.35, 0.45, 0.02], dtype=float)


def _rotation_world_optical() -> np.ndarray:
    up = np.array([0.0, 0.0, 1.0])
    forward = CAMERA_TARGET - CAMERA_POSITION
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    # MuJoCo camera axes: +x right, +y up, +z backward (-forward).
    rotation_world_cam = np.column_stack([right, cam_up, -forward])
    return rotation_world_cam @ np.diag([1.0, -1.0, -1.0])


CAMERA_ROTATION = _rotation_world_optical()


def camera_info_dict() -> dict[str, Any]:
    return {
        "width": SCENE_WIDTH,
        "height": SCENE_HEIGHT,
        "frame_id": "camera_color_optical_frame",
        "distortion_model": "plumb_bob",
        "k": [SCENE_FX, 0.0, SCENE_CX, 0.0, SCENE_FY, SCENE_CY, 0.0, 0.0, 1.0],
        "d": [0.0, 0.0, 0.0, 0.0, 0.0],
        "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "p": [
            SCENE_FX,
            0.0,
            SCENE_CX,
            0.0,
            0.0,
            SCENE_FY,
            SCENE_CY,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ],
    }


def render_tabletop_depth(
    objects: list[dict[str, Any]],
    *,
    width: int = SCENE_WIDTH,
    height: int = SCENE_HEIGHT,
    camera_position: np.ndarray | None = None,
    camera_rotation: np.ndarray | None = None,
    table_top_z: float = TABLE_TOP_Z,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Analytically render metric z-depth for a table plane and box/cylinder objects.

    Each object entry requires ``id``, ``kind`` in {box, cylinder}, ``center``
    (3,), and ``size`` (box full extents) or ``radius``/``height`` (cylinder).
    """

    origin = CAMERA_POSITION if camera_position is None else np.asarray(camera_position, float)
    rotation = CAMERA_ROTATION if camera_rotation is None else np.asarray(camera_rotation, float)
    fx = SCENE_FX * (width / SCENE_WIDTH)
    fy = SCENE_FY * (height / SCENE_HEIGHT)
    cx = 0.5 * (width - 1)
    cy = 0.5 * (height - 1)
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    directions_optical = np.stack(
        [(u - cx) / fx, (v - cy) / fy, np.ones_like(u, dtype=float)], axis=-1
    )
    directions_world = directions_optical @ rotation.T
    depth = np.zeros((height, width), dtype=np.float64)
    # Table plane intersection restricted to tabletop bounds.
    with np.errstate(divide="ignore", invalid="ignore"):
        s_table = (table_top_z - origin[2]) / directions_world[..., 2]
    p_table = origin + directions_world * s_table[..., None]
    table_hit = (
        (s_table > 0.0)
        & (np.abs(p_table[..., 0] - TABLE_CENTER[0]) <= TABLE_HALF[0])
        & (np.abs(p_table[..., 1] - TABLE_CENTER[1]) <= TABLE_HALF[1])
    )
    depth = np.where(table_hit, s_table, 0.0)
    masks: dict[str, np.ndarray] = {}
    nearest_id = np.full((height, width), -1, dtype=int)
    for index, item in enumerate(objects):
        center = np.asarray(item["center"], dtype=float)
        yaw = float(item.get("yaw_rad", 0.0))
        c, s = math.cos(-yaw), math.sin(-yaw)
        # Rotate ray origin offset and directions into object local frame.
        rel_origin = origin - center
        local_origin = np.array(
            [
                c * rel_origin[0] - s * rel_origin[1],
                s * rel_origin[0] + c * rel_origin[1],
                rel_origin[2],
            ]
        )
        local_dirs = directions_world.copy()
        lx_dir = c * local_dirs[..., 0] - s * local_dirs[..., 1]
        ly_dir = s * local_dirs[..., 0] + c * local_dirs[..., 1]
        local_dirs = np.stack([lx_dir, ly_dir, local_dirs[..., 2]], axis=-1)
        if item["kind"] == "box":
            half = 0.5 * np.asarray(item["size"], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = np.where(np.abs(local_dirs) < 1e-12, 1e12, 1.0 / local_dirs)
            t1 = (-half - local_origin) * inv
            t2 = (half - local_origin) * inv
            tmin = np.minimum(t1, t2)
            tmax = np.maximum(t1, t2)
            t_enter = np.max(tmin, axis=-1)
            t_exit = np.min(tmax, axis=-1)
            hit = (t_exit >= t_enter) & (t_exit > 0.0) & (t_enter > 0.0)
            t_hit = t_enter
        elif item["kind"] == "cylinder":
            radius = float(item["radius"])
            half_height = 0.5 * float(item["height"])
            ox, oy, oz = local_origin
            dx, dy, dz = local_dirs[..., 0], local_dirs[..., 1], local_dirs[..., 2]
            a = dx * dx + dy * dy
            b = 2.0 * (ox * dx + oy * dy)
            c_term = ox * ox + oy * oy - radius * radius
            disc = b * b - 4.0 * a * c_term
            t_side = np.full(disc.shape, np.inf)
            valid_a = a > 1e-12
            sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
            t_a = np.where(valid_a, (-b - sqrt_disc) / (2.0 * np.where(valid_a, a, 1.0)), np.inf)
            t_b = np.where(valid_a, (-b + sqrt_disc) / (2.0 * np.where(valid_a, a, 1.0)), np.inf)
            for candidate in (t_a, t_b):
                z_hit = oz + candidate * dz
                ok = (disc >= 0.0) & (candidate > 0.0) & (np.abs(z_hit) <= half_height)
                t_side = np.where(ok & (candidate < t_side), candidate, t_side)
            # Top/bottom caps.
            t_cap = np.full(disc.shape, np.inf)
            with np.errstate(divide="ignore", invalid="ignore"):
                t_top = (half_height - oz) / dz
                t_bottom = (-half_height - oz) / dz
            for candidate in (t_top, t_bottom):
                x_hit = ox + candidate * dx
                y_hit = oy + candidate * dy
                ok = (
                    np.isfinite(candidate)
                    & (candidate > 0.0)
                    & (x_hit * x_hit + y_hit * y_hit <= radius * radius)
                )
                t_cap = np.where(ok & (candidate < t_cap), candidate, t_cap)
            t_hit = np.minimum(t_side, t_cap)
            hit = np.isfinite(t_hit) & (t_hit > 0.0)
        else:
            raise ValueError(f"unsupported synthetic object kind {item['kind']!r}")
        closer = hit & ((depth <= 0.0) | (t_hit < depth))
        depth = np.where(closer, t_hit, depth)
        nearest_id = np.where(closer, index, nearest_id)
    for index, item in enumerate(objects):
        masks[str(item["id"])] = nearest_id == index
    return depth.astype(np.float32), masks


def box_object(
    object_id: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    *,
    yaw_rad: float = 0.0,
) -> dict[str, Any]:
    return {
        "id": object_id,
        "kind": "box",
        "center": center,
        "size": size,
        "yaw_rad": yaw_rad,
    }


def cylinder_object(
    object_id: str,
    center: tuple[float, float, float],
    radius: float,
    height: float,
) -> dict[str, Any]:
    return {
        "id": object_id,
        "kind": "cylinder",
        "center": center,
        "radius": radius,
        "height": height,
    }


def make_detection(
    label: str,
    mask: np.ndarray,
    *,
    detection_id: str = "det_0001",
    confidence: float = 0.85,
    color: str = "red",
    color_confidence: float = 0.9,
    color_unknown: bool = False,
    observation_id: str = "obs-g0-t2000000000",
    border_truncated: bool = False,
    flags: tuple[str, ...] = (),
    matched_query: str | None = None,
) -> Any:
    from embodied_perception.mask_codec import encode_mask
    from embodied_scene.pipeline import PerceptionDetectionInput

    rle = encode_mask(np.asarray(mask, dtype=bool))
    return PerceptionDetectionInput(
        detection_id=detection_id,
        label=label,
        matched_query=matched_query or label,
        confidence=confidence,
        mask_valid=True,
        mask_width=rle.width,
        mask_height=rle.height,
        mask_rle_counts=rle.counts,
        mask_area_px=rle.foreground_pixels,
        mask_quality=0.95,
        color=color,
        color_confidence=color_confidence,
        color_unknown=color_unknown,
        color_ambiguous=False,
        border_truncated=border_truncated,
        flags=tuple(flags),
        source="grounding_dino",
        source_observation_id=observation_id,
    )


def make_observation(
    depth: np.ndarray,
    *,
    config: Any | None = None,
    observation_id: str = "obs-g0-t2000000000",
    stamp_sim_s: float = 2.0,
    reset_generation: int = 0,
    source_mode: str = "synthetic_fixture",
    freshness_state: str = "CURRENT",
    camera_info: dict[str, Any] | None = None,
    transform_world_optical: Any | None = None,
    transform_base_from_world: Any | None = None,
    robot_exclusion_model: Any | None = None,
    include_robot_frames: bool = True,
) -> Any:
    from embodied_scene.configuration import load_scene_config
    from embodied_scene.geometry import RigidTransform
    from embodied_scene.obstacles import build_robot_exclusion_model

    cfg = config or load_scene_config(ROOT / "config")
    if transform_world_optical is None:
        transform_world_optical = RigidTransform(
            tuple(float(v) for v in CAMERA_POSITION),
            CAMERA_ROTATION,
            source_frame="camera_color_optical_frame",
            target_frame="world",
        )
    if transform_base_from_world is None:
        transform_base_from_world = RigidTransform.identity("world", "panda_link0")
    info = camera_info or camera_info_dict()
    if robot_exclusion_model is None and include_robot_frames:
        frames = cfg.obstacles.robot_exclusion.frame_ids
        poses = {}
        for index, frame in enumerate(frames):
            if frame == "panda_link0":
                poses[frame] = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
            elif "finger" in frame:
                poses[frame] = ((0.20, 0.0, 0.55), (0.0, 0.0, 0.0, 1.0))
            else:
                poses[frame] = (
                    (0.0, 0.0, 0.45 + 0.02 * index),
                    (0.0, 0.0, 0.0, 1.0),
                )
        robot_exclusion_model = build_robot_exclusion_model(
            poses, cfg.obstacles.robot_exclusion, timestamp_s=stamp_sim_s
        )
    from embodied_scene.pipeline import SceneObservationInput

    return SceneObservationInput(
        observation_id=observation_id,
        stamp_sim_s=stamp_sim_s,
        reset_generation=reset_generation,
        scene_frame="world",
        optical_frame_id="camera_color_optical_frame",
        camera_info=dict(info),
        depth_m=np.asarray(depth, dtype=np.float32),
        rgb=None,
        transform_world_optical=transform_world_optical,
        transform_base_from_world=transform_base_from_world,
        transform_provenance="synthetic_test_fixture_exact_transform",
        robot_exclusion_model=robot_exclusion_model,
        source_mode=source_mode,
        freshness_state=freshness_state,
    )


def make_perception_result(observation: Any, detections: list[Any], *, success: bool = True) -> Any:
    from embodied_scene.pipeline import PerceptionResultInput

    return PerceptionResultInput(
        success=success,
        completion_status="SUCCESS" if success else "FAILED",
        source_observation_id=observation.observation_id,
        stamp_sim_s=observation.stamp_sim_s,
        frame_id=observation.optical_frame_id,
        reset_generation=observation.reset_generation,
        image_width=int(observation.depth_m.shape[1]),
        image_height=int(observation.depth_m.shape[0]),
        detections=list(detections),
        failure_code="" if success else "MODEL_UNAVAILABLE",
        failure_message="" if success else "injected perception failure",
        metadata_json="{}",
    )


def scene_config() -> Any:
    from embodied_scene.configuration import load_scene_config

    return load_scene_config(ROOT / "config")


def make_track_observation(
    label: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    *,
    color: str = "red",
    color_unknown: bool = False,
    geometry_quality: float = 0.9,
    partial: bool = False,
    unknown: bool = False,
    yaw_observable: bool = True,
    yaw_rad: float = 0.0,
    uncertainty: float = 0.01,
) -> Any:
    from embodied_scene.tracking import TrackObservation

    return TrackObservation(
        label=label,
        center_xyz=center,
        size_xyz=size,
        color=color,
        color_confidence=0.9 if not color_unknown else 0.0,
        color_unknown=color_unknown,
        aliases=(label,),
        is_unknown_obstacle=unknown,
        geometry_valid=True,
        geometry_quality=geometry_quality,
        semantic_confidence=0.8 if not unknown else 0.0,
        identity_confidence=0.5,
        position_uncertainty_m=(uncertainty, uncertainty, uncertainty),
        dimension_uncertainty_m=(uncertainty, uncertainty, uncertainty),
        position_uncertainty_scalar_m=uncertainty,
        dimension_uncertainty_scalar_m=uncertainty,
        footprint_center_xy=(center[0], center[1]),
        footprint_yaw_rad=yaw_rad,
        footprint_length_m=size[0],
        footprint_width_m=size[1],
        yaw_rad=yaw_rad,
        yaw_observable=yaw_observable,
        yaw_period_rad=math.pi if yaw_observable else 0.0,
        orientation_xyzw=(0.0, 0.0, math.sin(0.5 * yaw_rad), math.cos(0.5 * yaw_rad))
        if yaw_observable
        else (0.0, 0.0, 0.0, 1.0),
        partial_observation=partial,
        flags=(),
        payload={},
    )
