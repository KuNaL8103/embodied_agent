"""Conversion from scene graph estimates to isolated motion-planning collision objects."""

from __future__ import annotations

import math
from typing import Any

from embodied_motion.collision_objects import CollisionObject, CollisionObjectError
from embodied_motion.planning_types import Provenance

from .configuration import CollisionConversionConfig
from .geometry import matrix_to_quaternion_xyzw, rotation_from_yaw
from .graph import (
    FRESHNESS_CURRENT,
    FRESHNESS_STABLE_AGED,
    NODE_KIND_UNKNOWN_OBSTACLE,
    NODE_KIND_VISUAL_REGION,
    ObjectNodeModel,
    SceneGraphModel,
)


class SceneCollisionConversionError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = str(code)
        self.message = str(message)


def _quaternion_for_yaw(yaw_rad: float) -> tuple[float, float, float, float]:
    return matrix_to_quaternion_xyzw(rotation_from_yaw(yaw_rad))


def _object_metadata(
    node: ObjectNodeModel,
    graph: SceneGraphModel,
    *,
    collision_part: str,
    collision_representation: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "scene_id": graph.scene_id,
        "scene_version": int(graph.metadata.scene_version),
        "reset_generation": int(graph.metadata.reset_generation),
        "scene_node_id": node.object_id,
        "label": node.label,
        "shape": node.shape,
        "node_kind": node.node_kind,
        "is_unknown_obstacle": bool(node.is_unknown_obstacle),
        "partial_observation": bool(node.partial_observation),
        "geometry_quality": float(node.geometry_quality),
        "semantic_confidence": float(node.semantic_confidence),
        "identity_confidence": float(node.identity_confidence),
        "observation_id": node.source_observation_id,
        "observation_timestamp_s": float(node.timestamp_s),
        "scene_freshness": graph.metadata.scene_freshness,
        "collision_part": collision_part,
        "collision_representation": collision_representation,
        "geometry_source": "observation_derived_perception_estimate",
    }
    if extra:
        metadata.update(extra)
    return metadata


def _padding_for_node(
    node: ObjectNodeModel, config: CollisionConversionConfig
) -> tuple[float, float]:
    padding = float(config.default_padding_m)
    position_uncertainty = max(float(v) for v in node.position_uncertainty_m)
    dimension_uncertainty = max(float(v) for v in node.dimension_uncertainty_m)
    uncertainty = max(position_uncertainty, dimension_uncertainty) * float(
        config.uncertainty_padding_scale
    )
    return padding, float(uncertainty)


def _make_object(
    *,
    object_id: str,
    geometry_type: str,
    position_m: tuple[float, float, float],
    orientation_xyzw: tuple[float, float, float, float],
    padding_m: float,
    uncertainty_m: float,
    timestamp_s: float,
    metadata: dict[str, Any],
    size_m: tuple[float, float, float] | None = None,
    radius_m: float | None = None,
    height_m: float | None = None,
    frame_id: str = "world",
) -> CollisionObject:
    try:
        return CollisionObject(
            object_id=object_id,
            geometry_type=geometry_type,
            position_m=position_m,
            orientation_xyzw=orientation_xyzw,
            size_m=size_m,
            radius_m=radius_m,
            height_m=height_m,
            frame_id=frame_id,
            padding_m=float(padding_m),
            uncertainty_m=float(uncertainty_m),
            timestamp_s=float(timestamp_s),
            source=Provenance.PERCEPTION_ESTIMATE,
            metadata=metadata,
        )
    except CollisionObjectError as exc:
        raise SceneCollisionConversionError("INVALID_COLLISION_GEOMETRY", str(exc)) from exc


def _wall_box_center(
    center_xy: tuple[float, float], yaw_rad: float, local_x: float, local_y: float
) -> tuple[float, float]:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return (
        float(center_xy[0]) + c * local_x - s * local_y,
        float(center_xy[1]) + s * local_x + c * local_y,
    )


def _convert_container_parts(
    node: ObjectNodeModel,
    graph: SceneGraphModel,
    config: CollisionConversionConfig,
) -> list[CollisionObject]:
    interior = node.interior
    padding, uncertainty = _padding_for_node(node, config)
    timestamp = float(node.timestamp_s)
    frame_id = config.collision_frame_id

    def metadata(
        part: str, representation: str, extra: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return _object_metadata(
            node,
            graph,
            collision_part=part,
            collision_representation=representation,
            extra=extra,
        )

    if interior is not None and interior.valid and interior.shape == "box":
        length = max(float(node.footprint_length_m), float(config.min_geometry_dimension_m))
        width = max(float(node.footprint_width_m), float(config.min_geometry_dimension_m))
        height = max(float(node.size_m[2]), float(config.min_geometry_dimension_m))
        wall = max(
            float(interior.wall_thickness_m),
            float(config.container_wall_thickness_m) * 0.5,
            float(config.min_geometry_dimension_m),
        )
        wall = min(wall, 0.45 * min(length, width))
        bottom = max(
            float(interior.bottom_thickness_m),
            float(config.container_bottom_thickness_m),
            float(config.min_geometry_dimension_m),
        )
        bottom = min(bottom, 0.45 * height)
        center_x, center_y = float(node.position_m[0]), float(node.position_m[1])
        center_z = float(node.position_m[2])
        yaw = float(node.footprint_yaw_rad)
        orientation = _quaternion_for_yaw(yaw)
        bottom_z = center_z - 0.5 * height
        parts: list[CollisionObject] = []
        parts.append(
            _make_object(
                object_id=f"{node.object_id}_bottom",
                geometry_type="obb",
                position_m=(center_x, center_y, bottom_z + 0.5 * bottom),
                orientation_xyzw=orientation,
                size_m=(length, width, bottom),
                padding_m=padding,
                uncertainty_m=uncertainty,
                timestamp_s=timestamp,
                metadata=metadata(
                    "bottom",
                    "decomposed_hollow_container",
                    {"wall_thickness_m": wall, "bottom_thickness_m": bottom},
                ),
                frame_id=frame_id,
            )
        )
        # Four vertical wall plates leave the observed interior cavity open.
        wall_specs = [
            ("wall_px", 0.5 * length - 0.5 * wall, 0.0, (wall, width, height)),
            ("wall_nx", -(0.5 * length - 0.5 * wall), 0.0, (wall, width, height)),
            ("wall_py", 0.0, 0.5 * width - 0.5 * wall, (length, wall, height)),
            ("wall_ny", 0.0, -(0.5 * width - 0.5 * wall), (length, wall, height)),
        ]
        for part_name, local_x, local_y, size in wall_specs:
            wx, wy = _wall_box_center((center_x, center_y), yaw, local_x, local_y)
            parts.append(
                _make_object(
                    object_id=f"{node.object_id}_{part_name}",
                    geometry_type="obb",
                    position_m=(wx, wy, center_z),
                    orientation_xyzw=orientation,
                    size_m=size,
                    padding_m=padding,
                    uncertainty_m=uncertainty,
                    timestamp_s=timestamp,
                    metadata=metadata(
                        part_name,
                        "decomposed_hollow_container",
                        {"wall_thickness_m": wall, "interior_open": True},
                    ),
                    frame_id=frame_id,
                )
            )
        return parts
    if interior is not None and interior.valid and interior.shape == "cylinder":
        outer_radius = max(
            0.5 * max(float(node.footprint_length_m), float(node.footprint_width_m)),
            float(config.min_geometry_dimension_m),
        )
        height = max(float(node.size_m[2]), float(config.min_geometry_dimension_m))
        wall = max(
            float(interior.wall_thickness_m),
            float(config.container_wall_thickness_m) * 0.5,
            float(config.min_geometry_dimension_m),
        )
        wall = min(wall, 0.45 * outer_radius)
        bottom = max(
            float(interior.bottom_thickness_m),
            float(config.container_bottom_thickness_m),
            float(config.min_geometry_dimension_m),
        )
        bottom = min(bottom, 0.45 * height)
        center_x, center_y, center_z = (float(v) for v in node.position_m)
        bottom_z = center_z - 0.5 * height
        parts = [
            _make_object(
                object_id=f"{node.object_id}_bottom",
                geometry_type="cylinder",
                position_m=(center_x, center_y, bottom_z + 0.5 * bottom),
                orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
                radius_m=outer_radius,
                height_m=bottom,
                padding_m=padding,
                uncertainty_m=uncertainty,
                timestamp_s=timestamp,
                metadata=metadata(
                    "bottom",
                    "decomposed_hollow_cylinder",
                    {"wall_thickness_m": wall, "bottom_thickness_m": bottom},
                ),
                frame_id=frame_id,
            )
        ]
        n_segments = 12
        r_mid = max(outer_radius - 0.5 * wall, 0.25 * outer_radius)
        tangent_width = 2.0 * r_mid * math.tan(math.pi / n_segments) * 1.15
        for index in range(n_segments):
            theta = 2.0 * math.pi * index / n_segments
            px = center_x + r_mid * math.cos(theta)
            py = center_y + r_mid * math.sin(theta)
            parts.append(
                _make_object(
                    object_id=f"{node.object_id}_wall_{index:02d}",
                    geometry_type="obb",
                    position_m=(px, py, center_z),
                    orientation_xyzw=_quaternion_for_yaw(theta + 0.5 * math.pi),
                    size_m=(tangent_width, wall, height),
                    padding_m=padding,
                    uncertainty_m=uncertainty,
                    timestamp_s=timestamp,
                    metadata=metadata(
                        f"wall_{index:02d}",
                        "decomposed_hollow_cylinder",
                        {"wall_thickness_m": wall, "interior_open": True},
                    ),
                    frame_id=frame_id,
                )
            )
        return parts
    # Interior cavity is not supported by legitimate depth evidence: use an
    # explicitly labeled conservative solid representation.
    return [
        _solid_node_object(
            node,
            graph,
            config,
            representation="solid_conservative_interior_unsupported",
            extra_metadata={"interior_geometry_supported": False},
        )
    ]


def _solid_node_object(
    node: ObjectNodeModel,
    graph: SceneGraphModel,
    config: CollisionConversionConfig,
    *,
    representation: str,
    extra_metadata: dict[str, Any] | None = None,
) -> CollisionObject:
    padding, uncertainty = _padding_for_node(node, config)
    timestamp = float(node.timestamp_s)
    frame_id = config.collision_frame_id
    min_dim = float(config.min_geometry_dimension_m)
    shape = node.shape
    if shape == "sphere":
        radius = max(0.5 * max(float(v) for v in node.size_m), min_dim)
        return _make_object(
            object_id=node.object_id,
            geometry_type="sphere",
            position_m=tuple(float(v) for v in node.position_m),  # type: ignore[arg-type]
            orientation_xyzw=tuple(float(v) for v in node.orientation_xyzw),  # type: ignore[arg-type]
            radius_m=radius,
            padding_m=padding,
            uncertainty_m=uncertainty,
            timestamp_s=timestamp,
            metadata=_object_metadata(
                node,
                graph,
                collision_part="body",
                collision_representation=representation,
                extra=extra_metadata,
            ),
            frame_id=frame_id,
        )
    if shape in ("cylinder", "cup"):
        radius = max(
            0.5 * max(float(node.footprint_length_m), float(node.footprint_width_m)),
            min_dim,
        )
        height = max(float(node.size_m[2]), min_dim)
        return _make_object(
            object_id=node.object_id,
            geometry_type="cylinder",
            position_m=tuple(float(v) for v in node.position_m),  # type: ignore[arg-type]
            orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            radius_m=radius,
            height_m=height,
            padding_m=padding,
            uncertainty_m=uncertainty,
            timestamp_s=timestamp,
            metadata=_object_metadata(
                node,
                graph,
                collision_part="body",
                collision_representation=representation,
                extra=extra_metadata,
            ),
            frame_id=frame_id,
        )
    length = max(float(node.footprint_length_m), min_dim)
    width = max(float(node.footprint_width_m), min_dim)
    height = max(float(node.size_m[2]), min_dim)
    center_xy = node.footprint_center_xy
    position = (float(center_xy[0]), float(center_xy[1]), float(node.position_m[2]))
    return _make_object(
        object_id=node.object_id,
        geometry_type="obb",
        position_m=position,
        orientation_xyzw=_quaternion_for_yaw(float(node.footprint_yaw_rad)),
        size_m=(length, width, height),
        padding_m=padding,
        uncertainty_m=uncertainty,
        timestamp_s=timestamp,
        metadata=_object_metadata(
            node,
            graph,
            collision_part="body",
            collision_representation=representation,
            extra=extra_metadata,
        ),
        frame_id=frame_id,
    )


def validate_scene_graph_for_planning(
    graph: SceneGraphModel,
    config: CollisionConversionConfig,
    *,
    expected_scene_version: int | None = None,
    expected_reset_generation: int | None = None,
    expected_observation_id: str | None = None,
    allow_offline_replay: bool = False,
) -> None:
    metadata = graph.metadata
    if metadata.source_mode == "offline_artifact_replay" and not allow_offline_replay:
        raise SceneCollisionConversionError(
            "OFFLINE_REPLAY_NOT_AUTHORITATIVE",
            "offline artifact replay scene graphs are not authoritative live planning scenes",
        )
    if metadata.source_mode not in (
        "live_ros",
        "offline_artifact_replay",
        "synthetic_fixture",
    ):
        raise SceneCollisionConversionError(
            "INVALID_SOURCE_MODE", f"unsupported scene source_mode {metadata.source_mode!r}"
        )
    if expected_scene_version is not None and int(metadata.scene_version) != int(
        expected_scene_version
    ):
        raise SceneCollisionConversionError(
            "SCENE_VERSION_MISMATCH",
            f"scene graph version {metadata.scene_version} != expected {expected_scene_version}",
        )
    if expected_reset_generation is not None and int(metadata.reset_generation) != int(
        expected_reset_generation
    ):
        raise SceneCollisionConversionError(
            "RESET_GENERATION_MISMATCH",
            f"scene graph reset generation {metadata.reset_generation} != expected "
            f"{expected_reset_generation}",
        )
    if expected_observation_id is not None and metadata.observation_id != expected_observation_id:
        raise SceneCollisionConversionError(
            "OBSERVATION_MISMATCH",
            f"scene graph observation {metadata.observation_id!r} != expected "
            f"{expected_observation_id!r}",
        )
    if config.require_planning_usable and not metadata.planning_usable:
        raise SceneCollisionConversionError(
            "STALE_OR_UNUSABLE_SCENE_GRAPH",
            f"scene graph is not planning usable "
            f"(freshness={metadata.scene_freshness}, status={metadata.processing_status})",
        )
    if metadata.scene_freshness not in (FRESHNESS_CURRENT, FRESHNESS_STABLE_AGED):
        raise SceneCollisionConversionError(
            "STALE_OR_UNUSABLE_SCENE_GRAPH",
            f"scene graph freshness {metadata.scene_freshness!r} is not usable for planning",
        )


def scene_graph_to_collision_objects(
    graph: SceneGraphModel,
    config: CollisionConversionConfig,
    *,
    expected_scene_version: int | None = None,
    expected_reset_generation: int | None = None,
    expected_observation_id: str | None = None,
    include_unknown_obstacles: bool | None = None,
    allow_offline_replay: bool = False,
) -> list[CollisionObject]:
    validate_scene_graph_for_planning(
        graph,
        config,
        expected_scene_version=expected_scene_version,
        expected_reset_generation=expected_reset_generation,
        expected_observation_id=expected_observation_id,
        allow_offline_replay=allow_offline_replay,
    )
    include_unknown = (
        bool(config.include_unknown_obstacles)
        if include_unknown_obstacles is None
        else bool(include_unknown_obstacles)
    )
    objects: list[CollisionObject] = []
    current_frame = graph.metadata.frame_id
    target_frame = config.collision_frame_id
    if current_frame != target_frame:
        raise SceneCollisionConversionError(
            "UNSUPPORTED_FRAME",
            f"scene graph frame {current_frame!r} != collision frame {target_frame!r}; "
            "static supported frames coincide at identity in this configuration",
        )
    for node in sorted(graph.objects, key=lambda item: item.object_id):
        if node.node_kind == NODE_KIND_VISUAL_REGION and not config.include_visual_regions:
            continue
        if node.node_kind == NODE_KIND_VISUAL_REGION and config.include_visual_regions:
            metadata = {
                "scene_id": graph.scene_id,
                "scene_version": int(graph.metadata.scene_version),
                "scene_node_id": node.object_id,
                "label": node.label,
                "collision_part": "visual_region",
                "collision_representation": "visual_region",
            }
            padding, uncertainty = _padding_for_node(node, config)
            objects.append(
                _make_object(
                    object_id=node.object_id,
                    geometry_type="obb",
                    position_m=tuple(float(v) for v in node.position_m),  # type: ignore[arg-type]
                    orientation_xyzw=_quaternion_for_yaw(float(node.footprint_yaw_rad)),
                    size_m=tuple(float(v) for v in node.size_m),  # type: ignore[arg-type]
                    padding_m=padding,
                    uncertainty_m=uncertainty,
                    timestamp_s=float(node.timestamp_s),
                    metadata=metadata,
                    frame_id=target_frame,
                )
            )
            continue
        if not node.geometry_valid:
            continue
        if node.node_kind == NODE_KIND_UNKNOWN_OBSTACLE:
            if not include_unknown:
                continue
            objects.append(
                _solid_node_object(
                    node,
                    graph,
                    config,
                    representation="unknown_obstacle_conservative_obb",
                    extra_metadata={
                        "is_unknown_obstacle": True,
                        "single_view_backside_unobserved": True,
                    },
                )
            )
            continue
        if not node.collision_relevant:
            continue
        if node.shape in ("container", "tray", "cup"):
            objects.extend(_convert_container_parts(node, graph, config))
        else:
            objects.append(
                _solid_node_object(node, graph, config, representation="single_primitive")
            )
    # Verify IDs unique.
    ids = [obj.object_id for obj in objects]
    if len(ids) != len(set(ids)):
        raise SceneCollisionConversionError(
            "INVALID_COLLISION_GEOMETRY", "duplicate collision object IDs after conversion"
        )
    return objects


def scene_graph_collision_payload(
    graph: SceneGraphModel,
    config: CollisionConversionConfig,
    *,
    expected_scene_version: int | None = None,
    expected_reset_generation: int | None = None,
    expected_observation_id: str | None = None,
    include_unknown_obstacles: bool | None = None,
    allow_offline_replay: bool = False,
) -> dict[str, Any]:
    """Return a JSON-serializable payload compatible with /motion/update_planning_scene."""

    objects = scene_graph_to_collision_objects(
        graph,
        config,
        expected_scene_version=expected_scene_version,
        expected_reset_generation=expected_reset_generation,
        expected_observation_id=expected_observation_id,
        include_unknown_obstacles=include_unknown_obstacles,
        allow_offline_replay=allow_offline_replay,
    )
    return {
        "schema": "embodied_scene_collision_scene_v1",
        "scene_id": graph.scene_id,
        "scene_version": int(graph.metadata.scene_version),
        "reset_generation": int(graph.metadata.reset_generation),
        "observation_id": graph.metadata.observation_id,
        "scene_freshness": graph.metadata.scene_freshness,
        "source_mode": graph.metadata.source_mode,
        "replace": True,
        "objects": [obj.as_dict() for obj in objects],
    }


def collision_payload_json(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
