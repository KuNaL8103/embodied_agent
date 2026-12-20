"""ROS 2 message conversions for scene understanding."""

from __future__ import annotations

import json
import math
from typing import Any

from .graph import (
    NODE_KIND_UNKNOWN_OBSTACLE,
    NODE_KIND_VISUAL_REGION,
    ObjectNodeModel,
    SceneGraphModel,
)
from .pipeline import PerceptionDetectionInput, PerceptionResultInput


def _seconds_from_stamp(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _stamp_from_seconds(seconds: float) -> Any:
    from builtin_interfaces.msg import Time

    total_ns = max(0, int(round(float(seconds) * 1_000_000_000.0)))
    sec, nanosec = divmod(total_ns, 1_000_000_000)
    return Time(sec=int(sec), nanosec=int(nanosec))


def parse_perception_result_message(
    result: Any,
    *,
    perception_config_hash: str = "",
) -> tuple[PerceptionResultInput, dict[str, Any]]:
    """Convert a DetectObjects.Result ROS message into pipeline input."""

    metadata: dict[str, Any] = {}
    raw_metadata = str(getattr(result, "metadata_json", "") or "")
    if raw_metadata:
        try:
            parsed = json.loads(raw_metadata)
            if isinstance(parsed, dict):
                metadata = parsed
        except json.JSONDecodeError:
            metadata = {}
    if perception_config_hash:
        metadata["perception_config_hash"] = perception_config_hash
    detections: list[PerceptionDetectionInput] = []
    for index, item in enumerate(getattr(result, "detections", [])):
        detections.append(
            PerceptionDetectionInput(
                detection_id=str(getattr(item, "detection_id", f"det_{index}")),
                label=str(getattr(item, "label", "")),
                matched_query=str(getattr(item, "matched_query", "")),
                confidence=float(getattr(item, "confidence", 0.0)),
                mask_valid=bool(getattr(item, "mask_valid", False)),
                mask_width=int(getattr(item, "mask_width", 0)),
                mask_height=int(getattr(item, "mask_height", 0)),
                mask_rle_counts=tuple(int(v) for v in getattr(item, "mask_rle_counts", [])),
                mask_area_px=int(getattr(item, "mask_area_px", 0)),
                mask_quality=float(getattr(item, "mask_quality", 0.0)),
                color=str(getattr(item, "color", "unknown")),
                color_confidence=float(getattr(item, "color_confidence", 0.0)),
                color_unknown=bool(getattr(item, "color_unknown", True)),
                color_ambiguous=bool(getattr(item, "color_ambiguous", False)),
                border_truncated=bool(getattr(item, "border_truncated", False)),
                flags=tuple(str(v) for v in getattr(item, "flags", [])),
                source=str(getattr(item, "source", "")),
                source_observation_id=str(getattr(item, "source_observation_id", "")),
                segmentation_failure=str(getattr(item, "segmentation_failure", "")),
                ambiguous=bool(getattr(item, "ambiguous", False)),
                ambiguity_reason=str(getattr(item, "ambiguity_reason", "")),
                ambiguity_candidate_ids=tuple(
                    str(v) for v in getattr(item, "ambiguity_candidate_ids", [])
                ),
            )
        )
    payload = PerceptionResultInput(
        success=bool(getattr(result, "success", False)),
        completion_status=str(getattr(result, "completion_status", "FAILED")),
        source_observation_id=str(getattr(result, "source_observation_id", "")),
        stamp_sim_s=_seconds_from_stamp(getattr(result, "stamp", None))
        if getattr(result, "stamp", None) is not None
        else 0.0,
        frame_id=str(getattr(result, "frame_id", "")),
        reset_generation=int(getattr(result, "reset_generation", 0)),
        image_width=int(getattr(result, "image_width", 0)),
        image_height=int(getattr(result, "image_height", 0)),
        detections=detections,
        failure_code=str(getattr(result, "failure_code", "") or ""),
        failure_message=str(getattr(result, "failure_message", "") or ""),
        warnings=[str(v) for v in getattr(result, "warnings", [])],
        errors=[str(v) for v in getattr(result, "errors", [])],
        metadata_json=raw_metadata,
    )
    return payload, metadata


def _pose_message(node: ObjectNodeModel) -> Any:
    from geometry_msgs.msg import Pose

    pose = Pose()
    pose.position.x = float(node.position_m[0])
    pose.position.y = float(node.position_m[1])
    pose.position.z = float(node.position_m[2])
    x, y, z, w = (float(v) for v in node.orientation_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm > 0.0:
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
    pose.orientation.x = x
    pose.orientation.y = y
    pose.orientation.z = z
    pose.orientation.w = w
    return pose


def _vector3(x: float, y: float, z: float) -> Any:
    from geometry_msgs.msg import Vector3

    return Vector3(x=float(x), y=float(y), z=float(z))


def node_to_ros_message(node: ObjectNodeModel) -> Any:
    from embodied_interfaces.msg import ObjectNode

    message = ObjectNode()
    message.object_id = node.object_id
    message.label = node.label
    message.pose = _pose_message(node)
    message.size = _vector3(node.size_m[0], node.size_m[1], node.size_m[2])
    message.frame_id = node.frame_id
    message.confidence = float(node.identity_confidence)
    message.tracked = bool(node.tracking_state != "STALE")
    message.last_seen = _stamp_from_seconds(node.last_seen_timestamp_s)
    message.frame_local_detection_ids = list(node.frame_local_detection_ids)
    message.aliases = list(node.aliases)
    message.color = node.color
    message.color_confidence = float(node.color_confidence)
    message.color_unknown = bool(node.color_unknown)
    message.color_ambiguous = bool(node.color_ambiguous)
    message.node_kind = node.node_kind
    message.is_unknown_obstacle = bool(node.is_unknown_obstacle)
    message.shape = node.shape
    message.yaw_rad = float(node.yaw_rad)
    message.yaw_observable = bool(node.yaw_observable)
    message.yaw_period_rad = float(node.yaw_period_rad)
    message.footprint_center_xy = _vector3(
        node.footprint_center_xy[0], node.footprint_center_xy[1], 0.0
    )
    message.footprint_yaw_rad = float(node.footprint_yaw_rad)
    message.footprint_length_m = float(node.footprint_length_m)
    message.footprint_width_m = float(node.footprint_width_m)
    message.footprint_area_m2 = float(node.footprint_area_m2)
    message.volume_m3 = float(node.volume_m3)
    message.geometry_valid = bool(node.geometry_valid)
    message.geometry_quality = float(node.geometry_quality)
    message.geometry_rejection_reasons = list(node.geometry_rejection_reasons)
    message.flags = list(node.flags)
    message.semantic_confidence = float(node.semantic_confidence)
    message.identity_confidence = float(node.identity_confidence)
    message.position_uncertainty_m = _vector3(*node.position_uncertainty_m)
    message.dimension_uncertainty_m = _vector3(*node.dimension_uncertainty_m)
    message.partial_observation = bool(node.partial_observation)
    message.occlusion_boundary_fraction = float(node.occlusion_boundary_fraction)
    message.visibility_state = node.visibility_state
    message.tracking_state = node.tracking_state
    message.source_observation_id = node.source_observation_id
    message.timestamp_s = float(node.timestamp_s)
    message.support_surface = node.support_surface
    message.support_height_m = float(node.support_height_m)
    message.candidate_graspable_width_m = float(node.candidate_graspable_width_m)
    message.manipulation_eligible = bool(node.manipulation_eligible)
    message.collision_relevant = bool(node.collision_relevant)
    message.interior_json = node.interior.model_dump_json() if node.interior is not None else ""
    message.measured_quantities_json = json.dumps(
        node.measured_quantities, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    message.inferred_quantities_json = json.dumps(
        node.inferred_quantities, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    message.point_cloud_sample_json = json.dumps(
        node.point_cloud_sample_m, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    message.manipulation_ineligibility_reasons = list(node.manipulation_ineligibility_reasons)
    return message


def scene_graph_to_ros_message(graph: SceneGraphModel, message_class: Any = None) -> Any:
    from embodied_interfaces.msg import SceneGraph

    message = message_class() if message_class is not None else SceneGraph()
    metadata = graph.metadata
    message.header.stamp = _stamp_from_seconds(metadata.observation_timestamp_s)
    message.header.frame_id = metadata.frame_id
    message.scene_id = graph.scene_id
    message.objects = [node_to_ros_message(node) for node in graph.objects]
    from embodied_interfaces.msg import SpatialRelation

    relations = []
    for relation in graph.relations:
        item = SpatialRelation()
        item.subject_id = relation.subject_id
        item.predicate = relation.predicate
        item.object_id = relation.object_id
        item.confidence = float(relation.confidence)
        item.status = relation.status
        item.evidence_json = json.dumps(
            relation.evidence, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        relations.append(item)
    message.relations = relations
    message.schema_version = graph.schema_version
    message.scene_version = int(metadata.scene_version)
    message.reset_generation = int(metadata.reset_generation)
    message.observation_id = metadata.observation_id
    message.observation_timestamp_s = float(metadata.observation_timestamp_s)
    message.completion_timestamp_s = float(metadata.completion_timestamp_s)
    message.frame_id = metadata.frame_id
    message.robot_base_frame = metadata.robot_base_frame
    message.scene_freshness = metadata.scene_freshness
    message.planning_usable = bool(metadata.planning_usable)
    message.scene_quality = metadata.scene_quality
    message.processing_status = metadata.processing_status
    message.source_mode = metadata.source_mode
    message.config_hash = metadata.config_hash
    message.table_plane_json = (
        metadata.table_plane.model_dump_json() if metadata.table_plane is not None else ""
    )
    message.obstacle_summary_json = json.dumps(
        metadata.obstacle_discovery_summary,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    message.relation_summary_json = json.dumps(
        metadata.relation_summary, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    message.tracking_summary_json = json.dumps(
        metadata.tracking_summary, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    message.rejected_detections_json = json.dumps(
        metadata.rejected_detections, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    message.stage_timings_json = json.dumps(
        metadata.stage_timings_s, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    message.warnings_json = json.dumps(metadata.warnings, sort_keys=True, allow_nan=False)
    message.known_limitations_json = json.dumps(
        metadata.known_limitations, sort_keys=True, allow_nan=False
    )
    message.abstentions_json = json.dumps(
        graph.abstentions, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    message.metadata_json = json.dumps(
        metadata.metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return message


def scene_graph_to_marker_array(
    graph: SceneGraphModel,
    *,
    scale_m: float = 0.01,
) -> Any:
    from visualization_msgs.msg import Marker, MarkerArray

    markers = MarkerArray()
    stamp = _stamp_from_seconds(graph.metadata.observation_timestamp_s)
    frame_id = graph.metadata.frame_id

    def base_marker(namespace: str, marker_id: int, marker_type: int) -> Any:
        marker = Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = frame_id
        marker.ns = namespace
        marker.id = int(marker_id)
        marker.type = int(marker_type)
        marker.action = Marker.ADD
        return marker

    for index, node in enumerate(graph.objects[:120]):
        cube = base_marker("scene_objects", index, Marker.CUBE)
        cube.pose = _pose_message(node)
        cube.scale = _vector3(
            max(float(node.size_m[0]), 0.002),
            max(float(node.size_m[1]), 0.002),
            max(float(node.size_m[2]), 0.002),
        )
        if node.node_kind == NODE_KIND_UNKNOWN_OBSTACLE:
            cube.color.r, cube.color.g, cube.color.b, cube.color.a = 1.0, 0.45, 0.0, 0.45
        elif node.node_kind == NODE_KIND_VISUAL_REGION:
            cube.color.r, cube.color.g, cube.color.b, cube.color.a = 0.0, 0.8, 0.9, 0.30
        else:
            cube.color.r, cube.color.g, cube.color.b, cube.color.a = 0.1, 0.85, 0.35, 0.40
        markers.markers.append(cube)
        text = base_marker("scene_labels", index, Marker.TEXT_VIEW_FACING)
        text.pose.position.x = float(node.position_m[0])
        text.pose.position.y = float(node.position_m[1])
        text.pose.position.z = float(node.position_m[2] + 0.5 * node.size_m[2] + 0.025)
        text.pose.orientation.w = 1.0
        text.scale = _vector3(0.0, 0.0, max(float(scale_m) * 3.0, 0.025))
        text.color.r, text.color.g, text.color.b, text.color.a = 1.0, 1.0, 1.0, 0.95
        label = node.label if node.node_kind != NODE_KIND_UNKNOWN_OBSTACLE else "unknown obstacle"
        text.text = f"{node.object_id}: {label}"
        markers.markers.append(text)
    object_map = {node.object_id: node for node in graph.objects}
    line = base_marker("scene_relations", 0, Marker.LINE_LIST)
    line.pose.orientation.w = 1.0
    line.scale = _vector3(max(float(scale_m) * 0.35, 0.002), 0.0, 0.0)
    line.color.r, line.color.g, line.color.b, line.color.a = 0.2, 0.5, 1.0, 0.75
    from geometry_msgs.msg import Point

    count = 0
    for relation in graph.relations:
        if relation.predicate not in (
            "left_of",
            "right_of",
            "in_front_of",
            "behind",
            "near",
            "inside",
            "on_top_of",
            "supported_by",
        ):
            continue
        subject = object_map.get(relation.subject_id)
        obj = object_map.get(relation.object_id)
        if subject is None or obj is None:
            continue
        if count >= 200:
            break
        if relation.status == "ASSERTED":
            line.color.r, line.color.g, line.color.b, line.color.a = 0.25, 0.55, 1.0, 0.7
        else:
            line.color.r, line.color.g, line.color.b, line.color.a = 1.0, 0.75, 0.1, 0.5
        first = Point(
            x=float(subject.position_m[0]),
            y=float(subject.position_m[1]),
            z=float(subject.position_m[2]),
        )
        second = Point(
            x=float(obj.position_m[0]),
            y=float(obj.position_m[1]),
            z=float(obj.position_m[2]),
        )
        line.points.extend([first, second])
        count += 1
    if line.points:
        markers.markers.append(line)
    return markers


def empty_marker_array_delete_all() -> Any:
    from visualization_msgs.msg import Marker, MarkerArray

    array = MarkerArray()
    marker = Marker()
    marker.action = Marker.DELETEALL
    array.markers.append(marker)
    return array
