"""Independent public-scene evaluation for eval_mode=false qualification.

This module belongs to the evaluator/benchmark boundary (decision D7).  It
consumes a scene graph obtained through the public ``/scene/get_graph`` ROS
service after task completion, never privileged simulator ground truth, and
independently checks geometric task criteria without importing autonomous
execution code or reading the executive's self-reported result.  The evidence
source is explicitly labeled as a public perception-derived scene observation
so it can never be confused with evaluator-only simulator ground truth.
"""

from __future__ import annotations

import math
from typing import Any

EVIDENCE_SOURCE = "public_scene_graph_fresh_observation"
PRIVILEGED_GROUND_TRUTH_USED = False


class PublicSceneEvaluationError(ValueError):
    """Structured public-scene evaluation input error."""


def _num(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _node_text(node: dict[str, Any]) -> str:
    values = [
        str(node.get("label", "") or ""),
        str(node.get("shape", "") or ""),
        str(node.get("node_kind", "") or ""),
    ]
    values.extend(str(alias) for alias in node.get("aliases", []) or [])
    return " ".join(values).lower().replace("_", " ")


def _node_categories(node: dict[str, Any]) -> set[str]:
    text = _node_text(node)
    categories: set[str] = set()
    if any(token in text for token in ("container", "tray", "bowl", "bin")):
        categories.add("container")
    if any(token in text for token in ("cube", "cuboid", "rectangular block", "block")):
        categories.add("cube")
    if "cylinder" in text:
        categories.add("cylinder")
    if "cup" in text:
        categories.add("cup")
    label = str(node.get("label", "") or "").lower().replace(" ", "_")
    if label:
        categories.add(label)
    return categories


def _node_matches_selector(node: dict[str, Any], selector: dict[str, Any]) -> bool:
    if not isinstance(selector, dict):
        raise PublicSceneEvaluationError("selector must be a mapping")
    category = str(selector.get("category", "") or "").strip().lower()
    color = str(selector.get("color", "") or "").strip().lower()
    label_contains = str(selector.get("label_contains", "") or "").strip().lower().replace("_", " ")
    if category:
        categories = _node_categories(node)
        category_aliases = {
            "container": {"container", "tray", "bowl", "bin"},
            "cube": {"cube", "block", "rectangular block"},
            "block": {"cube", "block", "rectangular block"},
            "cylinder": {"cylinder"},
        }.get(category, {category})
        if not (categories & category_aliases):
            return False
    if color and str(node.get("color", "") or "").strip().lower() != color:
        return False
    if label_contains:
        text = (
            (
                str(node.get("label", "") or "")
                + " "
                + " ".join(str(alias) for alias in node.get("aliases", []) or [])
            )
            .lower()
            .replace("_", " ")
        )
        if label_contains not in text:
            return False
    return True


def select_scene_object(graph: dict[str, Any], selector: dict[str, Any]) -> dict[str, Any]:
    objects = [item for item in graph.get("objects", []) or [] if isinstance(item, dict)]
    candidates = [
        item
        for item in objects
        if str(item.get("node_kind", "semantic_object")) != "visual_region"
        and bool(item.get("geometry_valid", True))
        and _node_matches_selector(item, selector)
    ]
    if len(candidates) != 1:
        raise PublicSceneEvaluationError(
            f"expected exactly one scene object for selector {selector!r}, "
            f"matched {[item.get('object_id') for item in candidates]}"
        )
    return candidates[0]


def scene_graph_to_evaluation_snapshot(graph: dict[str, Any]) -> dict[str, Any]:
    """Convert a public SceneGraph JSON mapping to the evaluator snapshot shape."""

    if not isinstance(graph, dict) or not graph:
        raise PublicSceneEvaluationError("scene graph must be a non-empty mapping")
    metadata = graph.get("metadata", {}) if isinstance(graph.get("metadata"), dict) else {}
    objects: list[dict[str, Any]] = []
    target_regions: list[dict[str, Any]] = []
    for node in graph.get("objects", []) or []:
        if not isinstance(node, dict) or not node.get("object_id"):
            continue
        position = [_num(v) for v in (node.get("position_m") or [0.0, 0.0, 0.0])[:3]]
        while len(position) < 3:
            position.append(0.0)
        orientation = [_num(v) for v in (node.get("orientation_xyzw") or [0.0, 0.0, 0.0, 1.0])[:4]]
        while len(orientation) < 4:
            orientation.append(1.0 if len(orientation) == 3 else 0.0)
        size = [_num(v) for v in (node.get("size_m") or [0.0, 0.0, 0.0])[:3]]
        while len(size) < 3:
            size.append(0.0)
        shape = str(node.get("shape", "") or "").lower()
        interior = node.get("interior") if isinstance(node.get("interior"), dict) else None
        if (
            interior
            and bool(interior.get("valid", False))
            and ("container" in _node_text(node) or shape in ("container", "tray", "open_box"))
        ):
            geometry: dict[str, Any] = {
                "kind": "open_box",
                "size": size,
                "wall_thickness": _num(
                    interior.get("wall_thickness_m"), max(0.002, min(size) * 0.1)
                ),
                "inner_length_m": _num(interior.get("inner_length_m")),
                "inner_width_m": _num(interior.get("inner_width_m")),
                "inner_radius_m": _num(interior.get("inner_radius_m")),
                "floor_height_m": _num(interior.get("floor_height_m")),
                "rim_height_m": _num(interior.get("rim_height_m")),
                "interior_shape": str(interior.get("shape", "") or ""),
                "interior": dict(interior),
            }
        elif shape in ("cylinder", "hollow_cup", "cup"):
            geometry = {
                "kind": "hollow_cup" if shape == "hollow_cup" else "cylinder",
                "radius": min(size[0], size[1]) / 2.0 if size else 0.0,
                "height": size[2] if len(size) > 2 else 0.0,
            }
        elif shape == "sphere":
            geometry = {"kind": "sphere", "radius": min(size) / 2.0 if size else 0.0}
        else:
            geometry = {"kind": "box", "size": size}
        categories = sorted(_node_categories(node))
        primary_category = categories[0] if categories else shape
        velocity = (
            node.get("inferred_quantities", {})
            if isinstance(node.get("inferred_quantities"), dict)
            else {}
        )
        metadata_node = node.get("metadata", {}) if isinstance(node.get("metadata"), dict) else {}
        objects.append(
            {
                "object_id": str(node["object_id"]),
                "label": str(node.get("label", "") or ""),
                "category": primary_category,
                "color": str(node.get("color", "") or ""),
                "pose": {"position_m": position, "orientation_xyzw": orientation},
                "geometry": geometry,
                "velocity": {
                    "linear_m_s": list(
                        metadata_node.get("velocity_m_s")
                        or velocity.get("velocity_m_s")
                        or [0.0, 0.0, 0.0]
                    ),
                    "angular_rad_s": [0.0, 0.0, 0.0],
                },
                "static": bool(
                    str(node.get("support_surface", "")).lower() == "table"
                    and ("container" in _node_text(node) or shape in ("container", "tray"))
                ),
                "metadata": {
                    "source_node_kind": str(node.get("node_kind", "") or ""),
                    "shape": shape,
                    "aliases": list(node.get("aliases", []) or []),
                    "geometry_valid": bool(node.get("geometry_valid", False)),
                    "visibility_state": str(node.get("visibility_state", "") or ""),
                    "partial_observation": bool(node.get("partial_observation", False)),
                },
            }
        )
        if str(node.get("node_kind", "")) == "visual_region" or shape == "visual_region":
            target_regions.append(
                {
                    "name": str(node.get("label", "") or node["object_id"]),
                    "center_m": position,
                    "size_m": size[:2],
                    "color_name": str(node.get("color", "") or ""),
                    "object_id": str(node["object_id"]),
                }
            )
    return {
        "success": True,
        "message": "public live scene graph observation (eval_mode=false)",
        "evidence_source": EVIDENCE_SOURCE,
        "privileged_ground_truth_used": PRIVILEGED_GROUND_TRUTH_USED,
        "stamp_sim_s": _num(metadata.get("observation_timestamp_s")),
        "reset_generation": int(_num(metadata.get("reset_generation"))),
        "scene_version": int(_num(metadata.get("scene_version"))),
        "observation_id": str(metadata.get("observation_id", "") or ""),
        "scene_freshness": str(metadata.get("scene_freshness", "") or ""),
        "planning_usable": bool(metadata.get("planning_usable", False)),
        "processing_status": str(metadata.get("processing_status", "") or ""),
        "source_mode": str(metadata.get("source_mode", "") or ""),
        "frame_id": str(metadata.get("frame_id", graph.get("frame_id", "world")) or "world"),
        "objects": objects,
        "target_regions": target_regions,
    }


def _footprint_corners_from_node(node: dict[str, Any]) -> list[tuple[float, float]]:
    center = node.get("footprint_center_xy")
    if not isinstance(center, (list, tuple)) or len(center) < 2:
        position = node.get("position_m") or [0.0, 0.0, 0.0]
        center = [float(position[0]), float(position[1])]
    length = _num(node.get("footprint_length_m"), 0.0)
    width = _num(node.get("footprint_width_m"), 0.0)
    size = node.get("size_m") or [0.0, 0.0, 0.0]
    if length <= 0.0:
        length = _num(size[0]) if len(size) > 0 else 0.0
    if width <= 0.0:
        width = _num(size[1]) if len(size) > 1 else 0.0
    yaw = _num(node.get("footprint_yaw_rad"), 0.0)
    if yaw == 0.0:
        orientation = node.get("orientation_xyzw") or [0.0, 0.0, 0.0, 1.0]
        if len(orientation) >= 4:
            x, y, z, w = (_num(v) for v in orientation[:4])
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    hx, hy = length / 2.0, width / 2.0
    ca, sa = math.cos(yaw), math.sin(yaw)
    cx, cy = _num(center[0]), _num(center[1])
    return [
        (cx + sx * ca - sy * sa, cy + sx * sa + sy * ca)
        for sx, sy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
    ]


def _container_interior_dimensions(container: dict[str, Any]) -> dict[str, Any]:
    interior = container.get("interior") if isinstance(container.get("interior"), dict) else {}
    size = container.get("size_m") or [0.0, 0.0, 0.0]
    valid = bool(interior.get("valid", False))
    if interior:
        center = interior.get("center_xy")
        if not isinstance(center, (list, tuple)) or len(center) < 2:
            center = [
                _num((container.get("position_m") or [0.0, 0.0])[0]),
                _num((container.get("position_m") or [0.0, 0.0, 0.0])[1]),
            ]
        yaw = _num(interior.get("yaw_rad"), _num(container.get("footprint_yaw_rad")))
        if valid and (
            _num(interior.get("inner_length_m")) > 0.0 and _num(interior.get("inner_width_m")) > 0.0
        ):
            return {
                "source": "scene_graph_interior",
                "valid": True,
                "shape": str(interior.get("shape", "box") or "box"),
                "center_xy": [_num(center[0]), _num(center[1])],
                "yaw_rad": yaw,
                "length_m": _num(interior.get("inner_length_m")),
                "width_m": _num(interior.get("inner_width_m")),
                "radius_m": _num(interior.get("inner_radius_m")),
                "floor_height_m": _num(interior.get("floor_height_m")),
                "rim_height_m": _num(interior.get("rim_height_m")),
                "wall_thickness_m": _num(interior.get("wall_thickness_m")),
            }
    # Fallback: conservative outer footprint with a 15 mm wall margin.
    length = _num(container.get("footprint_length_m"), _num(size[0]))
    width = _num(container.get("footprint_width_m"), _num(size[1]))
    posture = container.get("position_m") or [0.0, 0.0, 0.0]
    return {
        "source": "outer_footprint_conservative",
        "valid": bool(length > 0.0 and width > 0.0),
        "shape": "box",
        "center_xy": [_num(posture[0]), _num(posture[1])],
        "yaw_rad": _num(container.get("footprint_yaw_rad")),
        "length_m": max(0.0, length - 0.03),
        "width_m": max(0.0, width - 0.03),
        "radius_m": 0.0,
        "floor_height_m": 0.008,
        "rim_height_m": _num(size[2]),
        "wall_thickness_m": 0.008,
    }


def _point_inside_box(
    point_xy: tuple[float, float], dimensions: dict[str, Any], tolerance_m: float
) -> bool:
    cx, cy = dimensions["center_xy"]
    if dimensions.get("shape") == "cylinder" and _num(dimensions.get("radius_m")) > 0.0:
        radius = _num(dimensions["radius_m"]) + tolerance_m
        return (point_xy[0] - cx) ** 2 + (point_xy[1] - cy) ** 2 <= radius * radius
    yaw = _num(dimensions.get("yaw_rad"))
    ca, sa = math.cos(-yaw), math.sin(-yaw)
    dx, dy = point_xy[0] - cx, point_xy[1] - cy
    lx = dx * ca - dy * sa
    ly = dx * sa + dy * ca
    return (
        abs(lx) <= _num(dimensions.get("length_m")) / 2.0 + tolerance_m
        and abs(ly) <= _num(dimensions.get("width_m")) / 2.0 + tolerance_m
    )


def evaluate_public_scene_goal(
    episode: dict[str, Any],
    *,
    final_graph: dict[str, Any],
    safety: dict[str, Any] | None = None,
    graph_fetch_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate container placement from a public live scene graph (eval_mode=false)."""

    criteria = episode.get("evaluation_criteria", {}) if isinstance(episode, dict) else {}
    selectors = criteria.get("selectors", {}) if isinstance(criteria.get("selectors"), dict) else {}
    tolerances = (
        criteria.get("tolerances", {}) if isinstance(criteria.get("tolerances"), dict) else {}
    )
    xy_tolerance = float(tolerances.get("container_xy_tolerance_m", 0.010))
    floor_lower = float(tolerances.get("container_floor_lower_m", 0.015))
    floor_upper = float(tolerances.get("container_floor_upper_m", 0.040))
    family = str(criteria.get("manipulation_family", "") or "")
    result: dict[str, Any] = {
        "evaluator": "embodied_eval.public_scene_metrics",
        "evidence_source": EVIDENCE_SOURCE,
        "privileged_ground_truth_used": PRIVILEGED_GROUND_TRUTH_USED,
        "family": family or "container_pick_place",
        "checks": {},
        "metrics": {},
        "failures": [],
        "success": False,
    }
    checks = result["checks"]
    failures = result["failures"]
    metadata = final_graph.get("metadata", {}) if isinstance(final_graph, dict) else {}
    graph_ok = bool(
        isinstance(final_graph, dict)
        and final_graph
        and metadata
        and str(metadata.get("processing_status", "")) == "OK"
        and bool(metadata.get("planning_usable", False))
        and str(metadata.get("scene_freshness", "")) in ("CURRENT", "STABLE_AGED")
        and str(metadata.get("source_mode", "")) == "live_ros"
    )
    checks["public_scene_graph_usable"] = graph_ok
    if not graph_ok:
        failures.append(
            "public final scene graph is unavailable or not a fresh planning-usable live graph: "
            f"freshness={metadata.get('scene_freshness')} usable={metadata.get('planning_usable')} "
            f"status={metadata.get('processing_status')} source_mode={metadata.get('source_mode')}"
        )
    if graph_fetch_record is not None:
        checks["public_graph_service_success"] = bool(graph_fetch_record.get("success", False))
        if not graph_fetch_record.get("success", False):
            failures.append(
                f"public scene graph service failed: {graph_fetch_record.get('message', '')}"
            )
    result["metrics"].update(
        {
            "scene_id": str(final_graph.get("scene_id", "") or ""),
            "scene_version": int(_num(metadata.get("scene_version"))),
            "observation_id": str(metadata.get("observation_id", "") or ""),
            "scene_freshness": str(metadata.get("scene_freshness", "") or ""),
            "planning_usable": bool(metadata.get("planning_usable", False)),
            "processing_status": str(metadata.get("processing_status", "") or ""),
            "reset_generation": int(_num(metadata.get("reset_generation"))),
            "source_mode": str(metadata.get("source_mode", "") or ""),
        }
    )
    safety_state = str((safety or {}).get("state", "UNKNOWN") or "UNKNOWN")
    safety_estop = bool((safety or {}).get("estop_engaged", False))
    monitor_state = str((safety or {}).get("monitor_state", "UNKNOWN") or "UNKNOWN")
    monitor_estop = bool((safety or {}).get("monitor_estop_engaged", False))
    safety_nominal = bool(
        safety_state == "NOMINAL"
        and not safety_estop
        and monitor_state in ("NOMINAL", "WARNING")
        and not monitor_estop
    )
    checks["final_safety_nominal"] = safety_nominal
    if not safety_nominal:
        failures.append(
            f"final safety not nominal: safety={safety_state} estop={safety_estop} "
            f"monitor={monitor_state} monitor_estop={monitor_estop}"
        )
    try:
        target = select_scene_object(final_graph, selectors.get("target", {}))
        container = select_scene_object(final_graph, selectors.get("destination", {}))
        checks["target_selected"] = True
        checks["container_selected"] = True
    except PublicSceneEvaluationError as exc:
        checks["target_selected"] = "target" in str(exc)
        checks["container_selected"] = "container" in str(exc)
        failures.append(str(exc))
        checks["target_geometry_valid"] = False
        checks["container_geometry_valid"] = False
        checks["target_inside_container_xy"] = False
        checks["target_on_container_floor"] = False
        checks["inside_relation_asserted"] = False
        return result
    checks["target_geometry_valid"] = bool(target.get("geometry_valid", False))
    checks["container_geometry_valid"] = bool(container.get("geometry_valid", False))
    if not checks["target_geometry_valid"] or not checks["container_geometry_valid"]:
        failures.append("selected target/container geometry is not marked valid in scene graph")
    interior = _container_interior_dimensions(container)
    target_corners = _footprint_corners_from_node(target)
    target_center = (
        _num((target.get("position_m") or [0.0, 0.0, 0.0])[0]),
        _num((target.get("position_m") or [0.0, 0.0, 0.0])[1]),
    )
    if interior.get("shape") == "cylinder" and interior.get("radius_m", 0.0) > 0.0:
        inside_xy = _point_inside_box(target_center, interior, xy_tolerance) and all(
            _point_inside_box(corner, interior, xy_tolerance) for corner in target_corners
        )
    else:
        inside_xy = _point_inside_box(target_center, interior, xy_tolerance) and all(
            _point_inside_box(corner, interior, xy_tolerance) for corner in target_corners
        )
    checks["target_inside_container_xy"] = bool(inside_xy)
    if not inside_xy:
        failures.append("target footprint is not fully inside the container interior footprint")
    container_pos = [_num(v) for v in (container.get("position_m") or [0.0, 0.0, 0.0])[:3]]
    container_size = [_num(v) for v in (container.get("size_m") or [0.0, 0.0, 0.0])[:3]]
    target_pos = [_num(v) for v in (target.get("position_m") or [0.0, 0.0, 0.0])[:3]]
    target_size = [_num(v) for v in (target.get("size_m") or [0.0, 0.0, 0.0])[:3]]
    container_bottom_z = container_pos[2] - container_size[2] / 2.0
    interior_floor_z = container_bottom_z + _num(interior.get("floor_height_m"))
    target_bottom_z = target_pos[2] - target_size[2] / 2.0
    on_floor = bool(
        interior_floor_z - floor_lower <= target_bottom_z <= interior_floor_z + floor_upper
    )
    checks["target_on_container_floor"] = on_floor
    if not on_floor:
        failures.append(
            f"target bottom z={target_bottom_z:.4f} m is not on container interior floor "
            f"z={interior_floor_z:.4f} m (tolerances -{floor_lower:.3f}/+{floor_upper:.3f})"
        )
    inside_relation = False
    relations = final_graph.get("relations", []) if isinstance(final_graph, dict) else []
    for relation in relations or []:
        if not isinstance(relation, dict):
            continue
        if (
            str(relation.get("subject_id", "")) == str(target["object_id"])
            and str(relation.get("predicate", "")) == "inside"
            and str(relation.get("object_id", "")) == str(container["object_id"])
            and str(relation.get("status", "")).upper() == "ASSERTED"
        ):
            inside_relation = True
            break
    checks["inside_relation_asserted"] = bool(inside_relation)
    if not inside_relation:
        failures.append("scene graph does not assert inside(target, container)")
    result["metrics"].update(
        {
            "target_object_id": str(target["object_id"]),
            "container_object_id": str(container["object_id"]),
            "target_position_m": target_pos,
            "target_size_m": target_size,
            "container_position_m": container_pos,
            "container_size_m": container_size,
            "container_id": str(container["object_id"]),
            "container_interior_source": interior.get("source"),
            "container_interior_length_m": interior.get("length_m"),
            "container_interior_width_m": interior.get("width_m"),
            "container_interior_yaw_rad": interior.get("yaw_rad"),
            "container_interior_floor_z_m": round(interior_floor_z, 6),
            "target_bottom_z_m": round(target_bottom_z, 6),
            "container_xy_tolerance_m": xy_tolerance,
            "container_floor_lower_m": floor_lower,
            "container_floor_upper_m": floor_upper,
            "target_xy_in_container_interior": inside_xy,
            "inside_relation_asserted": inside_relation,
            "target_visibility_state": str(target.get("visibility_state", "") or ""),
            "target_partial_observation": bool(target.get("partial_observation", False)),
            "target_geometry_quality": _num(target.get("geometry_quality")),
            "container_geometry_quality": _num(container.get("geometry_quality")),
        }
    )
    required_checks = (
        "public_scene_graph_usable",
        "final_safety_nominal",
        "target_selected",
        "container_selected",
        "target_geometry_valid",
        "container_geometry_valid",
        "target_inside_container_xy",
        "target_on_container_floor",
        "inside_relation_asserted",
    )
    if graph_fetch_record is not None:
        required_checks = ("public_graph_service_success", *required_checks)
    result["success"] = all(bool(checks.get(name, False)) for name in required_checks)
    return result
