"""Independent evaluator-side metrics for 3D scene understanding.

This module belongs to the isolated evaluation boundary. It consumes estimated
scene graphs, saved perception predictions, and privileged ground-truth object
poses/geometry/masks. It never feeds evaluator data into autonomous components.
All spatial relation ground truth is derived independently from GT geometry.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .perception_metrics import decode_mask_rle, mask_iou

PREDICATES = (
    "left_of",
    "right_of",
    "in_front_of",
    "behind",
    "near",
    "inside",
    "on_top_of",
    "supported_by",
    "larger_than",
    "smaller_than",
    "obstructing",
)

CONTAINER_KINDS = ("open_box", "tray", "hollow_cup")


def latency_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "max": None,
            "min": None,
        }
    array = np.asarray(values, dtype=float)
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
        "min": float(array.min()),
    }


def _quat_yaw(quat_xyzw: list[float]) -> float:
    x, y, z, w = (float(v) for v in quat_xyzw)
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _quat_matrix(quat_xyzw: list[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        return np.eye(3)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _gt_long_axis_yaw(gt: dict[str, Any]) -> float:
    rotation = _quat_matrix(gt["orientation_xyzw"])
    kind = gt["kind"]
    if kind == "capsule":
        axis = rotation @ np.array([0.0, 0.0, 1.0])
    elif float(gt["width_x"]) >= float(gt["width_y"]) - 1e-9:
        axis = rotation @ np.array([1.0, 0.0, 0.0])
    else:
        axis = rotation @ np.array([0.0, 1.0, 0.0])
    return float(math.atan2(float(axis[1]), float(axis[0])))


def _gt_dimensions(geometry: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Return (long_footprint, short_footprint, height, width_x, width_y)."""

    kind = str(geometry.get("kind", ""))
    if kind in ("box", "obstacle", "open_box", "tray"):
        sx, sy, sz = (float(v) for v in geometry["size"])
        return max(sx, sy), min(sx, sy), sz, sx, sy
    if kind in ("cylinder", "hollow_cup"):
        radius = float(geometry.get("radius", geometry.get("outer_radius", 0.0)))
        height = float(geometry["height"])
        return 2.0 * radius, 2.0 * radius, height, 2.0 * radius, 2.0 * radius
    if kind == "sphere":
        radius = float(geometry["radius"])
        return 2.0 * radius, 2.0 * radius, 2.0 * radius, 2.0 * radius, 2.0 * radius
    if kind == "capsule":
        radius = float(geometry["radius"])
        half_length = float(geometry["half_length"])
        length = 2.0 * (half_length + radius)
        width = 2.0 * radius
        return max(length, width), min(length, width), 2.0 * radius, length, width
    if kind == "composite":
        scale = float(geometry["scale"])
        sx = 1.4 * scale
        sy = 1.0 * scale
        height = 0.7 * scale + 1.35 * 0.45 * scale
        return max(sx, sy), min(sx, sy), height, sx, sy
    return 0.0, 0.0, 0.0, 0.0, 0.0


def _gt_interior(geometry: dict[str, Any]) -> dict[str, Any] | None:
    kind = str(geometry.get("kind", ""))
    if kind == "open_box":
        sx, sy, height = (float(v) for v in geometry["size"])
        wall = float(geometry["wall_thickness"])
        return {
            "shape": "box",
            "inner_length": max(0.0, sx - 2.0 * wall),
            "inner_width": max(0.0, sy - 2.0 * wall),
            "floor_height": wall,
            "rim_height": height,
            "wall_thickness": wall,
        }
    if kind == "tray":
        sx, sy, height = (float(v) for v in geometry["size"])
        wall = float(geometry["wall_thickness"])
        bottom = min(wall, 0.006)
        return {
            "shape": "box",
            "inner_length": max(0.0, sx - 2.0 * wall),
            "inner_width": max(0.0, sy - 2.0 * wall),
            "floor_height": bottom,
            "rim_height": height,
            "wall_thickness": wall,
        }
    if kind == "hollow_cup":
        radius = float(geometry["outer_radius"])
        height = float(geometry["height"])
        wall = float(geometry["wall_thickness"])
        return {
            "shape": "cylinder",
            "inner_radius": max(0.0, radius - wall),
            "floor_height": wall,
            "rim_height": height,
            "wall_thickness": wall,
        }
    return None


def _gt_oriented_footprint_contains(
    point_xy: tuple[float, float],
    *,
    center_xy: tuple[float, float],
    yaw: float,
    width_x: float,
    width_y: float,
    margin_m: float = 0.0,
) -> bool:
    dx = float(point_xy[0]) - float(center_xy[0])
    dy = float(point_xy[1]) - float(center_xy[1])
    c = math.cos(-yaw)
    s = math.sin(-yaw)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return abs(lx) <= 0.5 * width_x + margin_m and abs(ly) <= 0.5 * width_y + margin_m


def _gt_prepare_objects(
    gt_objects: dict[str, dict[str, Any]],
    *,
    table_top_z: float = 0.26,
    min_visible_px: int = 16,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for object_id, item in sorted(gt_objects.items()):
        category = str(item.get("category", "")).lower()
        if category == "marked_region" or bool(item.get("is_region", False)):
            continue
        visibility = str(item.get("visibility_group", "VISIBLE")).upper()
        if visibility not in ("VISIBLE", "PARTIALLY_OCCLUDED"):
            continue
        counts = item.get("mask_rle_counts")
        width = int(item.get("width", 640))
        height = int(item.get("height", 480))
        mask = decode_mask_rle(counts or [], width, height) if counts is not None else None
        if mask is not None and int(mask.sum()) < int(min_visible_px):
            continue
        pose = item["pose"]
        position = [float(v) for v in pose["position_m"]]
        yaw = _quat_yaw(pose["orientation_xyzw"])
        geometry = item["geometry"]
        long_f, short_f, height_m, width_x, width_y = _gt_dimensions(geometry)
        prepared.append(
            {
                "object_id": object_id,
                "category": category,
                "geometry": geometry,
                "kind": str(geometry.get("kind", "")),
                "position": np.asarray(position, dtype=float),
                "orientation_xyzw": [float(v) for v in pose["orientation_xyzw"]],
                "yaw": yaw,
                "long": long_f,
                "short": short_f,
                "height": height_m,
                "width_x": width_x,
                "width_y": width_y,
                "visibility_group": visibility,
                "mask": mask,
                "table_top_z": float(table_top_z),
                "interior": _gt_interior(geometry),
            }
        )
    # Ground-truth support surface relationships (table/container/object).
    for item in prepared:
        bottom = float(item["position"][2]) - 0.5 * float(item["height"])
        item["bottom_z"] = bottom
        item["top_z"] = float(item["position"][2]) + 0.5 * float(item["height"])
        item["support_surface"] = "table"
        if bottom <= float(table_top_z) + 0.02:
            item["support_surface"] = "table"
            continue
        supported: str | None = None
        for other in prepared:
            if other is item:
                continue
            containment = _gt_oriented_footprint_contains(
                (float(item["position"][0]), float(item["position"][1])),
                center_xy=(float(other["position"][0]), float(other["position"][1])),
                yaw=float(other["yaw"]),
                width_x=float(other["width_x"]),
                width_y=float(other["width_y"]),
                margin_m=0.004,
            )
            if not containment:
                continue
            interior = other.get("interior")
            if interior is not None:
                floor_z = float(table_top_z) + float(interior["floor_height"])
                if abs(bottom - floor_z) <= 0.02:
                    supported = str(other["object_id"])
                    break
            top = float(other["position"][2]) + 0.5 * float(other["height"])
            if abs(bottom - top) <= 0.02:
                supported = str(other["object_id"])
                break
        item["support_surface"] = supported if supported is not None else "unknown"
    return prepared


def _node_detection_masks(
    node: dict[str, Any], detection_masks: dict[str, np.ndarray]
) -> np.ndarray | None:
    masks = []
    for detection_id in node.get("frame_local_detection_ids", []):
        mask = detection_masks.get(str(detection_id))
        if mask is not None:
            masks.append(mask)
    if not masks:
        return None
    if len(masks) == 1:
        return masks[0]
    result = np.zeros_like(masks[0], dtype=bool)
    for mask in masks:
        result |= mask
    return result


def _footprint_iou_estimate(node: dict[str, Any], gt: dict[str, Any]) -> float:
    est_center = np.asarray(node.get("footprint_center_xy", node["position_m"][:2]), dtype=float)
    est_yaw = float(node.get("footprint_yaw_rad", node.get("yaw_rad", 0.0)))
    est_l = float(node.get("footprint_length_m", max(node["size_m"][:2])))
    est_w = float(node.get("footprint_width_m", min(node["size_m"][:2])))
    gt_center = np.asarray(gt["position"][:2], dtype=float)
    gt_sizes = (float(gt["width_x"]), float(gt["width_y"]))
    # Grid over union bounds in world coordinates.
    corners = []
    for yaw, length, width, center in (
        (est_yaw, est_l, est_w, est_center),
        (float(gt["yaw"]), gt_sizes[0], gt_sizes[1], gt_center),
    ):
        c, s = math.cos(yaw), math.sin(yaw)
        for sx in (-0.5, 0.5):
            for sy in (-0.5, 0.5):
                corners.append(
                    center
                    + np.array([c * sx * length - s * sy * width, s * sx * length + c * sy * width])
                )
    corners_array = np.asarray(corners)
    minimum = corners_array.min(axis=0)
    maximum = corners_array.max(axis=0)
    if np.any(maximum - minimum <= 1e-9):
        return 0.0
    n = 48
    xs = np.linspace(minimum[0], maximum[0], n)
    ys = np.linspace(minimum[1], maximum[1], n)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    def inside(center: np.ndarray, yaw: float, width_x: float, width_y: float) -> np.ndarray:
        dx = pts[:, 0] - center[0]
        dy = pts[:, 1] - center[1]
        c = math.cos(-yaw)
        s = math.sin(-yaw)
        lx = c * dx - s * dy
        ly = s * dx + c * dy
        return (np.abs(lx) <= 0.5 * width_x) & (np.abs(ly) <= 0.5 * width_y)

    best_iou = 0.0
    for swap in (False, True):
        gt_wx, gt_wy = (gt_sizes[1], gt_sizes[0]) if swap else gt_sizes
        yaw_adjust = math.pi / 2.0 if swap else 0.0
        inside_gt = inside(gt_center, float(gt["yaw"]) + yaw_adjust, gt_wx, gt_wy)
        inside_est = inside(est_center, est_yaw, est_l, est_w)
        union = int((inside_gt | inside_est).sum())
        if union > 0:
            best_iou = max(best_iou, float((inside_gt & inside_est).sum() / union))
    return best_iou


def evaluate_localization_and_geometry(
    graph: dict[str, Any],
    predictions_payload: dict[str, Any],
    gt_objects_raw: dict[str, dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
    min_visible_px: int = 16,
    table_top_z: float = 0.26,
    rejected_detections_count: int | None = None,
) -> dict[str, Any]:
    """Match reconstructed nodes to visible GT instances and measure geometry errors."""

    gt_objects = _gt_prepare_objects(
        gt_objects_raw, table_top_z=table_top_z, min_visible_px=min_visible_px
    )
    width = int(predictions_payload.get("image_width", 640))
    height = int(predictions_payload.get("image_height", 480))
    detection_masks: dict[str, np.ndarray] = {}
    for detection in predictions_payload.get("detections", []):
        mask = detection.get("mask")
        if bool(detection.get("mask_valid")) and isinstance(mask, dict):
            try:
                decoded = decode_mask_rle(
                    mask.get("counts", []),
                    int(mask.get("width", width)),
                    int(mask.get("height", height)),
                )
            except Exception:  # noqa: BLE001
                continue
            detection_masks[str(detection.get("detection_id", ""))] = decoded
    nodes = [
        node
        for node in graph.get("objects", [])
        if node.get("node_kind") == "semantic_object"
        and bool(node.get("geometry_valid", False))
        and not bool(node.get("is_unknown_obstacle", False))
    ]
    # Build IoU matrix and run one-to-one Hungarian matching independent of labels.
    pairs: list[tuple[int, int, float]] = []
    if nodes and gt_objects:
        matrix = np.zeros((len(nodes), len(gt_objects)), dtype=float)
        for i, node in enumerate(nodes):
            node_masks = [
                detection_masks[str(detection_id)]
                for detection_id in node.get("frame_local_detection_ids", [])
                if str(detection_id) in detection_masks
            ]
            if not node_masks:
                continue
            for j, gt in enumerate(gt_objects):
                if gt["mask"] is None:
                    continue
                iou = max(mask_iou(mask, gt["mask"]) for mask in node_masks)
                if iou >= float(iou_threshold):
                    matrix[i, j] = iou
        try:
            from scipy.optimize import linear_sum_assignment

            rows, cols = linear_sum_assignment(-matrix)
            for row, col in zip(rows.tolist(), cols.tolist(), strict=False):
                if matrix[row, col] >= float(iou_threshold):
                    pairs.append((row, col, float(matrix[row, col])))
        except Exception:  # noqa: BLE001
            candidates = sorted(
                (
                    (float(matrix[i, j]), i, j)
                    for i in range(len(nodes))
                    for j in range(len(gt_objects))
                    if matrix[i, j] >= float(iou_threshold)
                ),
                reverse=True,
            )
            used_i, used_j = set(), set()
            for iou, i, j in candidates:
                if i in used_i or j in used_j:
                    continue
                used_i.add(i)
                used_j.add(j)
                pairs.append((i, j, iou))
    matched_node_ids: set[str] = set()
    matched_gt_ids: set[str] = set()
    records: list[dict[str, Any]] = []
    for i, j, match_iou in pairs:
        node = nodes[i]
        gt = gt_objects[j]
        matched_node_ids.add(str(node["object_id"]))
        matched_gt_ids.add(str(gt["object_id"]))
        est_pos = np.asarray(node["position_m"], dtype=float)
        gt_pos = gt["position"]
        delta = est_pos - gt_pos
        est_long = max(float(node["size_m"][0]), float(node["size_m"][1]))
        est_short = min(float(node["size_m"][0]), float(node["size_m"][1]))
        est_height = float(node["size_m"][2])
        record = {
            "node_id": str(node["object_id"]),
            "gt_id": str(gt["object_id"]),
            "gt_category": str(gt["category"]),
            "gt_kind": str(gt["kind"]),
            "node_label": str(node.get("label", "")),
            "matched_mask_iou": float(match_iou),
            "visibility_group": str(gt["visibility_group"]),
            "partial_gt": str(gt["visibility_group"]) == "PARTIALLY_OCCLUDED",
            "node_partial_flag": bool(node.get("partial_observation", False)),
            "xy_error_m": float(math.hypot(delta[0], delta[1])),
            "z_error_m": float(delta[2]),
            "abs_z_error_m": float(abs(delta[2])),
            "position_error_m": float(np.linalg.norm(delta)),
            "height_error_m": float(est_height - gt["height"]),
            "abs_height_error_m": float(abs(est_height - gt["height"])),
            "long_dimension_error_m": float(est_long - gt["long"]),
            "abs_long_dimension_error_m": float(abs(est_long - gt["long"])),
            "short_dimension_error_m": float(est_short - gt["short"]),
            "abs_short_dimension_error_m": float(abs(est_short - gt["short"])),
            "footprint_iou": float(_footprint_iou_estimate(node, gt)),
            "geometry_quality": float(node.get("geometry_quality", 0.0)),
            "semantic_confidence": float(node.get("semantic_confidence", 0.0)),
            "identity_confidence": float(node.get("identity_confidence", 0.0)),
            "support_surface_predicted": str(node.get("support_surface", "")),
            "support_surface_gt": str(gt["support_surface"]),
            "geometry_rejection_rate_contribution": 0.0,
        }
        # Yaw evaluation only for observable, non-rotationally-symmetric kinds.
        if bool(node.get("yaw_observable", False)) and gt["kind"] in (
            "box",
            "obstacle",
            "open_box",
            "tray",
            "capsule",
        ):
            gt_ratio = gt["long"] / max(gt["short"], 1e-9)
            if gt_ratio < 1.08:
                period = math.pi / 2.0
            else:
                period = math.pi
            pred_period = float(node.get("yaw_period_rad", 0.0))
            if pred_period > 0.0:
                gt_long_yaw = _gt_long_axis_yaw(gt)
                delta_yaw = (
                    float(node.get("yaw_rad", 0.0)) - gt_long_yaw + 0.5 * period
                ) % period - 0.5 * period
                record["yaw_error_rad"] = float(abs(delta_yaw))
                record["yaw_observable"] = True
        records.append(record)
    unmatched_gt_ids = sorted(
        gt["object_id"] for gt in gt_objects if gt["object_id"] not in matched_gt_ids
    )
    rejected_count = (
        int(rejected_detections_count)
        if rejected_detections_count is not None
        else len(graph.get("metadata", {}).get("rejected_detections", []))
    )
    detections_total = len(predictions_payload.get("detections", []))
    geometry_rejection_rate = (
        float(rejected_count / max(1, detections_total)) if detections_total > 0 else 0.0
    )
    visible_count = len(gt_objects)

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"count": 0}
        yaw_values = [row["yaw_error_rad"] for row in rows if "yaw_error_rad" in row]
        return {
            "count": len(rows),
            "xy_error_m": latency_stats([row["xy_error_m"] for row in rows]),
            "z_error_m": latency_stats([row["z_error_m"] for row in rows]),
            "abs_z_error_m": latency_stats([row["abs_z_error_m"] for row in rows]),
            "position_error_m": latency_stats([row["position_error_m"] for row in rows]),
            "abs_height_error_m": latency_stats([row["abs_height_error_m"] for row in rows]),
            "abs_long_dimension_error_m": latency_stats(
                [row["abs_long_dimension_error_m"] for row in rows]
            ),
            "abs_short_dimension_error_m": latency_stats(
                [row["abs_short_dimension_error_m"] for row in rows]
            ),
            "footprint_iou": latency_stats([row["footprint_iou"] for row in rows]),
            "yaw_observable_count": len(yaw_values),
            "yaw_error_rad": latency_stats(yaw_values) if yaw_values else {"count": 0},
            "max_xy_error_m": float(max(row["xy_error_m"] for row in rows)),
        }

    visible_by_visibility = {
        group: sum(1 for gt in gt_objects if gt["visibility_group"] == group)
        for group in ("VISIBLE", "PARTIALLY_OCCLUDED")
    }
    by_visibility = {}
    for group in ("VISIBLE", "PARTIALLY_OCCLUDED"):
        group_rows = [r for r in records if r["visibility_group"] == group]
        by_visibility[group] = {
            "visible_gt": int(visible_by_visibility.get(group, 0)),
            "matched": len(group_rows),
            "coverage": float(len(group_rows) / max(1, visible_by_visibility.get(group, 0))),
            **summarize(group_rows),
        }
    categories = sorted({gt["category"] for gt in gt_objects})
    by_category: dict[str, Any] = {}
    for category in categories:
        gt_ids = [gt["object_id"] for gt in gt_objects if gt["category"] == category]
        rows = [r for r in records if r["gt_category"] == category]
        by_category[category] = {
            "visible_gt": len(gt_ids),
            "matched": len(rows),
            "coverage": float(len(rows) / max(1, len(gt_ids))),
            **summarize(rows),
        }
    # Support-surface assignment accuracy for matched nodes.
    support_correct = 0
    support_total = 0
    for record in records:
        predicted = record["support_surface_predicted"]
        gt_support = record["support_surface_gt"]
        node_map_target = None
        support_total += 1
        if gt_support == "table":
            support_correct += int(predicted == "table")
        elif gt_support == "unknown":
            support_correct += int(predicted == "unknown")
        else:
            # Predicted support may reference persistent node id; resolve below
            # by matching record node_id -> gt id map.
            node_map_target = gt_support
            matched_supporter = next(
                (
                    other
                    for other in records
                    if other["gt_id"] == node_map_target and predicted == other["node_id"]
                ),
                None,
            )
            support_correct += int(matched_supporter is not None)
    # Unknown obstacle coverage / geometry.
    unknown_nodes = [
        node
        for node in graph.get("objects", [])
        if node.get("node_kind") == "unknown_obstacle" and bool(node.get("geometry_valid", False))
    ]
    unmatched_gt = [gt for gt in gt_objects if gt["object_id"] not in matched_gt_ids]
    unknown_records: list[dict[str, Any]] = []
    covered_unmatched = 0
    for gt in unmatched_gt:
        best_distance = float("inf")
        best_node = None
        for node in unknown_nodes:
            distance = float(
                np.linalg.norm(
                    np.asarray(node["position_m"], dtype=float) - np.asarray(gt["position"])
                )
            )
            if distance < best_distance:
                best_distance = distance
                best_node = node
        coverage_tolerance = max(
            0.08,
            0.75 * max(float(gt["long"]), float(gt["short"]), float(gt["height"])),
        )
        covered = best_node is not None and best_distance <= coverage_tolerance
        if covered:
            covered_unmatched += 1
        record = {
            "gt_id": gt["object_id"],
            "gt_category": gt["category"],
            "gt_visibility": gt["visibility_group"],
            "covered_by_unknown_obstacle": bool(covered),
            "nearest_unknown_distance_m": best_distance if best_node is not None else None,
            "unknown_node_id": str(best_node["object_id"]) if best_node is not None else None,
        }
        if covered and best_node is not None:
            est_pos = np.asarray(best_node["position_m"], dtype=float)
            delta = est_pos - gt["position"]
            record["xy_error_m"] = float(math.hypot(delta[0], delta[1]))
            record["z_error_m"] = float(delta[2])
            record["position_error_m"] = float(np.linalg.norm(delta))
            record["height_error_m"] = float(float(best_node["size_m"][2]) - gt["height"])
            record["long_dimension_error_m"] = float(max(best_node["size_m"][:2]) - gt["long"])
            record["short_dimension_error_m"] = float(min(best_node["size_m"][:2]) - gt["short"])
        unknown_records.append(record)
    # Unknown obstacle false-positive count (unknown node not near any GT object).
    false_unknown = 0
    for node in unknown_nodes:
        nearest = min(
            (
                float(
                    np.linalg.norm(
                        np.asarray(node["position_m"], dtype=float) - np.asarray(gt["position"])
                    )
                )
                for gt in gt_objects
            ),
            default=float("inf"),
        )
        if nearest > 0.15:
            false_unknown += 1
    obstacle_gt = [gt for gt in gt_objects if gt["category"] == "obstacle"]
    obstacle_covered = sum(
        1
        for record in unknown_records
        if record["gt_category"] == "obstacle" and record["covered_by_unknown_obstacle"]
    )
    obstacle_semantic_matched = sum(1 for record in records if record["gt_category"] == "obstacle")
    obstacle_collision_covered = min(len(obstacle_gt), obstacle_covered + obstacle_semantic_matched)
    covered_records = [
        record for record in unknown_records if record.get("covered_by_unknown_obstacle")
    ]
    return {
        "gt_visible_physical_count": visible_count,
        "gt_visible_by_visibility": visible_by_visibility,
        "matched_count": len(records),
        "reconstruction_success_rate": float(len(records) / max(1, visible_count)),
        "geometry_rejection_rate": geometry_rejection_rate,
        "unmatched_gt_ids": unmatched_gt_ids,
        "summary": summarize(records),
        "by_visibility": by_visibility,
        "by_category": by_category,
        "support_surface": {
            "correct": int(support_correct),
            "total": int(support_total),
            "accuracy": float(support_correct / max(1, support_total)),
        },
        "unknown_obstacles": {
            "unknown_node_count": len(unknown_nodes),
            "false_unknown_node_count": int(false_unknown),
            "unmatched_gt_physical_count": len(unmatched_gt),
            "unmatched_gt_covered_count": int(covered_unmatched),
            "unmatched_gt_coverage": float(covered_unmatched / max(1, len(unmatched_gt))),
            "obstacle_gt_count": len(obstacle_gt),
            "obstacle_gt_unknown_node_covered_count": int(obstacle_covered),
            "obstacle_gt_unknown_node_coverage": float(obstacle_covered / max(1, len(obstacle_gt))),
            "obstacle_gt_semantic_matched_count": int(obstacle_semantic_matched),
            "obstacle_gt_collision_covered_count": int(obstacle_collision_covered),
            "obstacle_gt_collision_coverage": float(
                obstacle_collision_covered / max(1, len(obstacle_gt))
            ),
            "covered_geometry": {
                "count": len(covered_records),
                "xy_error_m": latency_stats(
                    [r["xy_error_m"] for r in covered_records if "xy_error_m" in r]
                ),
                "z_error_m": latency_stats(
                    [r["z_error_m"] for r in covered_records if "z_error_m" in r]
                ),
                "abs_height_error_m": latency_stats(
                    [abs(r["height_error_m"]) for r in covered_records if "height_error_m" in r]
                ),
            },
            "records": unknown_records,
        },
        "matched_records": records,
    }


# --------------------------------------------------------------- spatial eval
def _gt_footprint_boundary(gt: dict[str, Any], samples: int = 8) -> np.ndarray:
    width_x = float(gt["width_x"])
    width_y = float(gt["width_y"])
    yaw = float(gt["yaw"])
    center = np.asarray(gt["position"][:2], dtype=float)
    t = np.linspace(-1.0, 1.0, samples)
    hx, hy = 0.5 * width_x, 0.5 * width_y
    local = np.concatenate(
        [
            np.column_stack([t * hx, np.full_like(t, hy)]),
            np.column_stack([t * hx, np.full_like(t, -hy)]),
            np.column_stack([np.full_like(t, hx), t * hy]),
            np.column_stack([np.full_like(t, -hx), t * hy]),
        ],
        axis=0,
    )
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack(
        [
            c * local[:, 0] - s * local[:, 1] + center[0],
            s * local[:, 0] + c * local[:, 1] + center[1],
        ]
    )


def _gt_points_inside(gt: dict[str, Any], points: np.ndarray, margin: float = 0.0) -> np.ndarray:
    dx = points[:, 0] - float(gt["position"][0])
    dy = points[:, 1] - float(gt["position"][1])
    c = math.cos(-float(gt["yaw"]))
    s = math.sin(-float(gt["yaw"]))
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return (np.abs(lx) <= 0.5 * float(gt["width_x"]) + margin) & (
        np.abs(ly) <= 0.5 * float(gt["width_y"]) + margin
    )


def _gt_footprint_containment(subject: dict[str, Any], container: dict[str, Any]) -> float:
    if container["kind"] in ("cylinder", "hollow_cup", "sphere"):
        # Circle approximation via bounding square footprint containment grid.
        pass
    boundary = _gt_footprint_boundary(subject, 8)
    return float(_gt_points_inside(container, boundary).mean())


def _gt_separation(first: dict[str, Any], second: dict[str, Any]) -> float:
    a = _gt_footprint_boundary(first, 8)
    b = _gt_footprint_boundary(second, 8)
    if np.all(_gt_points_inside(first, b)) or np.all(_gt_points_inside(second, a)):
        horizontal = 0.0
    else:
        horizontal = float(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1).min())
    vertical_gap = max(
        0.0,
        max(
            float(first["bottom_z"]) - float(second["top_z"]),
            float(second["bottom_z"]) - float(first["top_z"]),
        ),
    )
    return float(math.hypot(horizontal, vertical_gap))


def compute_gt_relations(
    gt_objects: list[dict[str, Any]],
    *,
    spatial_config: dict[str, float],
) -> dict[str, Any]:
    """Independent ground-truth relation labels derived only from GT geometry."""

    lateral_min = float(spatial_config["lateral_separation_min_m"])
    depth_min = float(spatial_config["depth_separation_min_m"])
    deadband = float(spatial_config["relation_deadband_m"])
    near_distance = float(spatial_config["near_distance_m"])
    near_deadband = float(spatial_config["near_deadband_m"])
    support_tol = float(spatial_config["support_contact_tolerance_m"])
    support_overlap_min = float(spatial_config["support_footprint_overlap_min_fraction"])
    inside_xy_margin = float(spatial_config.get("inside_xy_margin_m", 0.004))
    inside_min_frac = float(spatial_config.get("inside_min_xy_containment_fraction", 0.8))
    inside_below_rim = float(spatial_config.get("inside_below_rim_min_m", 0.005))
    size_threshold = float(spatial_config["size_ratio_threshold"])
    size_deadband = float(spatial_config["size_deadband_ratio"])
    corridor_width = float(spatial_config["obstruction_corridor_width_m"])
    corridor_margin = float(spatial_config["obstruction_corridor_height_margin_m"])
    start_radius = float(spatial_config["obstruction_start_radius_m"])

    # Robot-base transform (identity in all validated scenes; GT poses world).
    base_pos = {gt["object_id"]: np.asarray(gt["position"], dtype=float) for gt in gt_objects}
    volumes = {
        gt["object_id"]: (max(gt["long"], 1e-6) * max(gt["short"], 1e-6) * max(gt["height"], 1e-6))
        for gt in gt_objects
    }
    relations: dict[str, set[tuple[str, str]]] = {pred: set() for pred in PREDICATES}
    near_threshold: dict[str, set[tuple[str, str]]] = {pred: set() for pred in PREDICATES}
    metrics: dict[tuple[str, str, str], float] = {}

    def add(
        pred: str, subject: dict[str, Any], obj: dict[str, Any], metric: float | None = None
    ) -> None:
        relations[pred].add((subject["object_id"], obj["object_id"]))
        if metric is not None:
            metrics[(subject["object_id"], pred, obj["object_id"])] = float(metric)

    for subject in gt_objects:
        for obj in gt_objects:
            if subject["object_id"] == obj["object_id"]:
                continue
            pos_s = base_pos[subject["object_id"]]
            pos_o = base_pos[obj["object_id"]]
            dx = float(pos_s[0] - pos_o[0])
            dy = float(pos_s[1] - pos_o[1])
            if abs(dy) >= lateral_min:
                pred = "left_of" if dy > 0 else "right_of"
                add(pred, subject, obj, abs(dy))
                metrics[(subject["object_id"], pred, obj["object_id"])] = abs(dy)
                if abs(abs(dy) - lateral_min) <= deadband:
                    near_threshold[pred].add((subject["object_id"], obj["object_id"]))
            if abs(-dx) >= depth_min:
                pred = "in_front_of" if -dx > 0 else "behind"
                add(pred, subject, obj, abs(dx))
                if abs(abs(dx) - depth_min) <= deadband:
                    near_threshold[pred].add((subject["object_id"], obj["object_id"]))
            separation = _gt_separation(subject, obj)
            if separation <= near_distance:
                add("near", subject, obj, separation)
                if abs(separation - near_distance) <= near_deadband:
                    near_threshold["near"].add((subject["object_id"], obj["object_id"]))
            # Inside container interior.
            interior = obj.get("interior")
            if interior is not None:
                containment = _gt_footprint_containment(subject, obj)
                center_inside = bool(
                    _gt_oriented_footprint_contains(
                        (float(subject["position"][0]), float(subject["position"][1])),
                        center_xy=(float(obj["position"][0]), float(obj["position"][1])),
                        yaw=float(obj["yaw"]),
                        width_x=float(obj["width_x"]) - 2.0 * float(interior["wall_thickness"]),
                        width_y=float(obj["width_y"]) - 2.0 * float(interior["wall_thickness"]),
                        margin_m=-inside_xy_margin,
                    )
                )
                floor_world = (
                    float(obj["position"][2])
                    - 0.5 * float(obj["height"])
                    + float(interior["floor_height"])
                )
                rim_world = (
                    float(obj["position"][2])
                    - 0.5 * float(obj["height"])
                    + float(interior["rim_height"])
                )
                vertical_ok = (
                    float(subject["bottom_z"]) >= floor_world - support_tol
                    and float(subject["bottom_z"]) <= rim_world - inside_below_rim
                )
                if center_inside and containment >= inside_min_frac and vertical_ok:
                    add("inside", subject, obj, containment)
                    if float(subject["bottom_z"]) >= rim_world - inside_below_rim - deadband:
                        near_threshold["inside"].add((subject["object_id"], obj["object_id"]))
            overlap = _gt_footprint_containment(subject, obj)
            gap = abs(float(subject["bottom_z"]) - float(obj["top_z"]))
            if (
                float(subject["bottom_z"]) > float(obj["bottom_z"]) + 0.005
                and gap <= support_tol
                and overlap >= support_overlap_min
            ):
                add("on_top_of", subject, obj, gap)
                if abs(gap - support_tol) <= deadband:
                    near_threshold["on_top_of"].add((subject["object_id"], obj["object_id"]))
            if subject.get("support_surface") == obj["object_id"]:
                add("supported_by", subject, obj, gap)
            if volumes[subject["object_id"]] > 0 and volumes[obj["object_id"]] > 0:
                ratio = volumes[subject["object_id"]] / volumes[obj["object_id"]]
                if ratio >= size_threshold:
                    add("larger_than", subject, obj, ratio)
                    if abs(ratio - size_threshold) <= size_deadband:
                        near_threshold["larger_than"].add((subject["object_id"], obj["object_id"]))
                inverse = 1.0 / max(ratio, 1e-12)
                if inverse >= size_threshold:
                    add("smaller_than", subject, obj, inverse)
                    if abs(inverse - size_threshold) <= size_deadband:
                        near_threshold["smaller_than"].add((subject["object_id"], obj["object_id"]))
    # Obstructing approach corridors from robot base origin.
    for target in gt_objects:
        target_xy = np.asarray(base_pos[target["object_id"]][:2], dtype=float)
        distance = float(np.linalg.norm(target_xy))
        if distance <= max(start_radius + 0.02, 0.05):
            continue
        direction = target_xy / max(distance, 1e-9)
        perpendicular = np.array([-direction[1], direction[0]])
        radius_approx = 0.5 * max(float(target["long"]), float(target["short"]))
        corridor_start = min(start_radius, max(0.0, distance - radius_approx))
        corridor_end = max(corridor_start, distance - 0.5 * radius_approx)
        for subject in gt_objects:
            if subject["object_id"] == target["object_id"]:
                continue
            center_xy = np.asarray(base_pos[subject["object_id"]][:2], dtype=float)
            s_center = float(np.dot(center_xy, direction))
            t_center = float(np.dot(center_xy, perpendicular))
            c, s = math.cos(float(subject["yaw"])), math.sin(float(subject["yaw"]))
            axes = [np.array([c, s]), np.array([-s, c])]
            half_s = 0.5 * float(subject["width_x"]) * abs(
                float(np.dot(axes[0], direction))
            ) + 0.5 * float(subject["width_y"]) * abs(float(np.dot(axes[1], direction)))
            half_t = 0.5 * float(subject["width_x"]) * abs(
                float(np.dot(axes[0], perpendicular))
            ) + 0.5 * float(subject["width_y"]) * abs(float(np.dot(axes[1], perpendicular)))
            lateral = abs(t_center) <= 0.5 * corridor_width + half_t
            longitudinal = s_center + half_s >= corridor_start and s_center - half_s <= corridor_end
            vertical = float(subject["top_z"]) + corridor_margin >= float(
                target["bottom_z"]
            ) and float(subject["bottom_z"]) - corridor_margin <= float(target["top_z"])
            if lateral and longitudinal and vertical:
                add("obstructing", subject, target)
    return {
        "relations": relations,
        "near_threshold": near_threshold,
        "metrics": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in metrics.items()},
    }


def count_contradictory_relations(graph: dict[str, Any]) -> dict[str, Any]:
    edges = {
        (str(rel["subject_id"]), str(rel["predicate"]), str(rel["object_id"]))
        for rel in graph.get("relations", [])
        if str(rel.get("status", "")) == "ASSERTED"
    }
    contradictions: list[dict[str, Any]] = []
    opposite_directional = (
        ("left_of", "right_of"),
        ("in_front_of", "behind"),
        ("larger_than", "smaller_than"),
    )
    for a, b in opposite_directional:
        for subject, predicate, obj in edges:
            if predicate == a and (subject, b, obj) in edges:
                contradictions.append(
                    {"subject_id": subject, "object_id": obj, "predicates": [a, b]}
                )
    for predicate in (
        "left_of",
        "right_of",
        "in_front_of",
        "behind",
        "larger_than",
        "smaller_than",
    ):
        for subject, pred, obj in edges:
            if pred == predicate and (obj, predicate, subject) in edges:
                contradictions.append(
                    {"subject_id": subject, "object_id": obj, "predicates": [predicate, predicate]}
                )
    # De-duplicate.
    unique = {
        (item["subject_id"], item["object_id"], tuple(item["predicates"])): item
        for item in contradictions
    }
    return {"count": len(unique), "records": list(unique.values())}


def evaluate_spatial_relations(
    graph: dict[str, Any],
    localization_report: dict[str, Any],
    gt_objects_raw: dict[str, dict[str, Any]],
    *,
    spatial_config: dict[str, float],
    table_top_z: float = 0.26,
    min_visible_px: int = 16,
) -> dict[str, Any]:
    gt_objects = _gt_prepare_objects(
        gt_objects_raw, table_top_z=table_top_z, min_visible_px=min_visible_px
    )
    gt_by_id = {gt["object_id"]: gt for gt in gt_objects}
    gt_rel = compute_gt_relations(gt_objects, spatial_config=spatial_config)
    matched_records = localization_report.get("matched_records", [])
    gt_to_node = {row["gt_id"]: row["node_id"] for row in matched_records}
    node_to_gt = {row["node_id"]: row["gt_id"] for row in matched_records}
    predicted_by_predicate: dict[str, list[dict[str, Any]]] = {p: [] for p in PREDICATES}
    predicted_unmatched_edges = 0
    for relation in graph.get("relations", []):
        predicate = str(relation.get("predicate", ""))
        if predicate not in predicted_by_predicate:
            continue
        subject_node = str(relation.get("subject_id", ""))
        object_node = str(relation.get("object_id", ""))
        if subject_node not in node_to_gt or object_node not in node_to_gt:
            predicted_unmatched_edges += 1
            continue
        predicted_by_predicate[predicate].append(
            {
                "subject_gt": node_to_gt[subject_node],
                "object_gt": node_to_gt[object_node],
                "status": str(relation.get("status", "")),
                "confidence": float(relation.get("confidence", 0.0)),
            }
        )
    abstention_counts: dict[str, int] = {p: 0 for p in PREDICATES}
    for abstention in graph.get("abstentions", []):
        predicate = str(abstention.get("predicate", ""))
        if predicate in abstention_counts:
            abstention_counts[predicate] += 1
    per_predicate: dict[str, Any] = {}
    for predicate in PREDICATES:
        gt_pairs = gt_rel["relations"][predicate]
        predicted = predicted_by_predicate[predicate]
        predicted_map = {
            (item["subject_gt"], item["object_gt"]): item["status"] for item in predicted
        }
        predicted_edges = len(predicted)
        conditional_gt = [
            pair for pair in gt_pairs if pair[0] in gt_to_node and pair[1] in gt_to_node
        ]
        tp_asserted = 0
        tp_uncertain = 0
        false_negative = 0
        for subject_id, object_id in conditional_gt:
            status = predicted_map.get((subject_id, object_id))
            if status == "ASSERTED":
                tp_asserted += 1
            elif status == "UNCERTAIN":
                tp_uncertain += 1
            else:
                false_negative += 1
        tp_predicted = 0
        fp_predicted = 0
        incorrect_predicted: list[dict[str, Any]] = []
        for item in predicted:
            key = (item["subject_gt"], item["object_gt"])
            if key in gt_pairs:
                tp_predicted += 1
            else:
                fp_predicted += 1
                incorrect_predicted.append(item)
        end_to_end_gt_count = len(gt_pairs)
        missed_unmatched = len(
            [pair for pair in gt_pairs if pair[0] not in gt_to_node or pair[1] not in gt_to_node]
        )
        detected_total = tp_asserted + tp_uncertain
        accuracy_asserted = float(tp_asserted / max(1, len(conditional_gt)))
        accuracy_including_uncertain = float(detected_total / max(1, len(conditional_gt)))
        precision = float(tp_predicted / max(1, predicted_edges))
        recall_conditional = float(detected_total / max(1, len(conditional_gt)))
        near_pairs = gt_rel["near_threshold"][predicate]
        near_conditional = [
            pair for pair in near_pairs if pair[0] in gt_to_node and pair[1] in gt_to_node
        ]
        near_asserted = sum(1 for pair in near_conditional if predicted_map.get(pair) == "ASSERTED")
        near_uncertain = sum(
            1 for pair in near_conditional if predicted_map.get(pair) == "UNCERTAIN"
        )
        near_absent = len(near_conditional) - near_asserted - near_uncertain
        # Partial occlusion / nested subset.
        subset_pairs = [
            pair
            for pair in conditional_gt
            if gt_by_id.get(pair[0], {}).get("visibility_group") == "PARTIALLY_OCCLUDED"
            or gt_by_id.get(pair[1], {}).get("visibility_group") == "PARTIALLY_OCCLUDED"
            or gt_by_id.get(pair[0], {}).get("support_surface") == pair[1]
        ]
        subset_hits = sum(
            1 for pair in subset_pairs if predicted_map.get(pair) in ("ASSERTED", "UNCERTAIN")
        )
        per_predicate[predicate] = {
            "end_to_end_gt_count": end_to_end_gt_count,
            "conditional_matched_gt_count": len(conditional_gt),
            "missed_due_to_unmatched_objects": missed_unmatched,
            "predicted_edge_count": predicted_edges,
            "predicted_edge_count_to_unmatched_objects": 0,
            "tp_asserted": tp_asserted,
            "tp_uncertain": tp_uncertain,
            "false_negative": false_negative,
            "tp_predicted": tp_predicted,
            "false_positive": fp_predicted,
            "accuracy_asserted": accuracy_asserted,
            "accuracy_including_uncertain": accuracy_including_uncertain,
            "precision": precision,
            "recall_conditional": recall_conditional,
            "abstention_count": abstention_counts[predicate],
            "incorrect_predictions": incorrect_predicted,
            "near_threshold": {
                "sample_count": len(near_conditional),
                "asserted": near_asserted,
                "uncertain": near_uncertain,
                "absent": near_absent,
            },
            "partial_or_nested": {
                "sample_count": len(subset_pairs),
                "detected_count": subset_hits,
                "accuracy": float(subset_hits / max(1, len(subset_pairs))),
            },
        }
    total_gt = sum(item["conditional_matched_gt_count"] for item in per_predicate.values())
    total_correct = sum(
        item["tp_asserted"] + item["tp_uncertain"] for item in per_predicate.values()
    )
    total_predicted = sum(item["predicted_edge_count"] for item in per_predicate.values())
    total_tp_pred = sum(item["tp_predicted"] for item in per_predicate.values())
    contradictions = count_contradictory_relations(graph)
    return {
        "per_predicate": per_predicate,
        "overall": {
            "conditional_matched_gt_relations": int(total_gt),
            "detected_relations": int(total_correct),
            "conditional_accuracy": float(total_correct / max(1, total_gt)),
            "predicted_edges_between_matched_objects": int(total_predicted),
            "precision": float(total_tp_pred / max(1, total_predicted)),
            "predicted_edges_to_unmatched_or_unknown": int(predicted_unmatched_edges),
            "contradictory_predicted_relation_count": int(contradictions["count"]),
            "abstention_count": int(sum(abstention_counts.values())),
        },
        "contradictions": contradictions,
        "gt_relation_counts": {
            predicate: len(gt_rel["relations"][predicate]) for predicate in PREDICATES
        },
    }


def _summarize_error_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    yaw_values = [row["yaw_error_rad"] for row in rows if "yaw_error_rad" in row]
    return {
        "count": len(rows),
        "xy_error_m": latency_stats([row["xy_error_m"] for row in rows]),
        "z_error_m": latency_stats([row["z_error_m"] for row in rows]),
        "abs_z_error_m": latency_stats([row["abs_z_error_m"] for row in rows]),
        "position_error_m": latency_stats([row["position_error_m"] for row in rows]),
        "abs_height_error_m": latency_stats([row["abs_height_error_m"] for row in rows]),
        "abs_long_dimension_error_m": latency_stats(
            [row["abs_long_dimension_error_m"] for row in rows]
        ),
        "abs_short_dimension_error_m": latency_stats(
            [row["abs_short_dimension_error_m"] for row in rows]
        ),
        "footprint_iou": latency_stats([row["footprint_iou"] for row in rows]),
        "yaw_observable_count": len(yaw_values),
        "yaw_error_rad": latency_stats(yaw_values) if yaw_values else {"count": 0},
        "max_xy_error_m": float(max(row["xy_error_m"] for row in rows)),
    }


def summarize_localization_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    visible_total = 0
    matched_total = 0
    support_correct = 0
    support_total = 0
    rejection_rates: list[float] = []
    unknown_nodes = 0
    false_unknown = 0
    unmatched_gt_total = 0
    unmatched_covered = 0
    obstacle_gt_total = 0
    obstacle_covered = 0
    obstacle_collision_covered = 0
    obstacle_semantic_matched = 0
    covered_unknown_rows: list[dict[str, Any]] = []
    by_category_records: dict[str, list[dict[str, Any]]] = {}
    by_category_visible: dict[str, int] = {}
    by_visibility_records: dict[str, list[dict[str, Any]]] = {}
    by_visibility_visible: dict[str, int] = {}
    per_scene: list[dict[str, Any]] = []
    for report in reports:
        if not isinstance(report, dict):
            continue
        visible_total += int(report.get("gt_visible_physical_count", 0))
        matched_total += int(report.get("matched_count", 0))
        rejection_rates.append(float(report.get("geometry_rejection_rate", 0.0)))
        support = report.get("support_surface", {})
        support_correct += int(support.get("correct", 0))
        support_total += int(support.get("total", 0))
        unknown = report.get("unknown_obstacles", {})
        unknown_nodes += int(unknown.get("unknown_node_count", 0))
        false_unknown += int(unknown.get("false_unknown_node_count", 0))
        unmatched_gt_total += int(unknown.get("unmatched_gt_physical_count", 0))
        unmatched_covered += int(unknown.get("unmatched_gt_covered_count", 0))
        obstacle_gt_total += int(unknown.get("obstacle_gt_count", 0))
        obstacle_covered += int(unknown.get("obstacle_gt_unknown_node_covered_count", 0))
        obstacle_collision_covered += int(unknown.get("obstacle_gt_collision_covered_count", 0))
        obstacle_semantic_matched += int(unknown.get("obstacle_gt_semantic_matched_count", 0))
        for row in unknown.get("records", []):
            if row.get("covered_by_unknown_obstacle"):
                covered_unknown_rows.append(row)
        for visibility, count in report.get("gt_visible_by_visibility", {}).items():
            by_visibility_visible[visibility] = by_visibility_visible.get(visibility, 0) + int(
                count
            )
        matched_rows = report.get("matched_records", [])
        rows.extend(matched_rows)
        for row in matched_rows:
            by_category_records.setdefault(str(row.get("gt_category", "")), []).append(row)
            by_visibility_records.setdefault(str(row.get("visibility_group", "")), []).append(row)
        for category, item in report.get("by_category", {}).items():
            by_category_visible[category] = by_category_visible.get(category, 0) + int(
                item.get("visible_gt", 0)
            )
        per_scene.append(
            {
                "gt_visible": int(report.get("gt_visible_physical_count", 0)),
                "matched": int(report.get("matched_count", 0)),
                "reconstruction_success_rate": float(
                    report.get("reconstruction_success_rate", 0.0)
                ),
                "summary": report.get("summary", {}),
                "unknown_obstacles": {
                    k: v for k, v in unknown.items() if k not in ("records", "covered_geometry")
                },
            }
        )
    summary_all = _summarize_error_rows(rows)
    by_visibility = {
        group: {
            "visible_gt": int(by_visibility_visible.get(group, 0)),
            "matched": len(by_visibility_records.get(group, [])),
            "coverage": float(
                len(by_visibility_records.get(group, []))
                / max(1, by_visibility_visible.get(group, 0))
            ),
            **_summarize_error_rows(by_visibility_records.get(group, [])),
        }
        for group in ("VISIBLE", "PARTIALLY_OCCLUDED")
    }
    by_category: dict[str, Any] = {}
    for category in sorted(set(by_category_visible) | set(by_category_records)):
        visible = int(by_category_visible.get(category, 0))
        cat_rows = by_category_records.get(category, [])
        by_category[category] = {
            "visible_gt": visible,
            "matched": len(cat_rows),
            "coverage": float(len(cat_rows) / max(1, visible)),
            **_summarize_error_rows(cat_rows),
        }
    covered_errors = {
        "count": len(covered_unknown_rows),
        "xy_error_m": latency_stats(
            [r["xy_error_m"] for r in covered_unknown_rows if "xy_error_m" in r]
        ),
        "z_error_m": latency_stats(
            [r["z_error_m"] for r in covered_unknown_rows if "z_error_m" in r]
        ),
        "position_error_m": latency_stats(
            [r["position_error_m"] for r in covered_unknown_rows if "position_error_m" in r]
        ),
        "abs_height_error_m": latency_stats(
            [abs(r["height_error_m"]) for r in covered_unknown_rows if "height_error_m" in r]
        ),
        "abs_long_dimension_error_m": latency_stats(
            [
                abs(r["long_dimension_error_m"])
                for r in covered_unknown_rows
                if "long_dimension_error_m" in r
            ]
        ),
        "abs_short_dimension_error_m": latency_stats(
            [
                abs(r["short_dimension_error_m"])
                for r in covered_unknown_rows
                if "short_dimension_error_m" in r
            ]
        ),
    }
    return {
        "scene_count": len(reports),
        "gt_visible_physical_count": visible_total,
        "matched_count": matched_total,
        "reconstruction_success_rate": float(matched_total / max(1, visible_total)),
        "geometry_rejection_rate_mean": float(sum(rejection_rates) / max(1, len(rejection_rates))),
        "summary": summary_all,
        "by_visibility": by_visibility,
        "by_category": by_category,
        "support_surface": {
            "correct": int(support_correct),
            "total": int(support_total),
            "accuracy": float(support_correct / max(1, support_total)),
        },
        "unknown_obstacles": {
            "unknown_node_count": int(unknown_nodes),
            "false_unknown_node_count": int(false_unknown),
            "unmatched_gt_physical_count": int(unmatched_gt_total),
            "unmatched_gt_covered_count": int(unmatched_covered),
            "unmatched_gt_coverage": float(unmatched_covered / max(1, unmatched_gt_total)),
            "obstacle_gt_count": int(obstacle_gt_total),
            "obstacle_gt_unknown_node_covered_count": int(obstacle_covered),
            "obstacle_gt_unknown_node_coverage": float(
                obstacle_covered / max(1, obstacle_gt_total)
            ),
            "obstacle_gt_semantic_matched_count": int(obstacle_semantic_matched),
            "obstacle_gt_collision_covered_count": int(obstacle_collision_covered),
            "obstacle_gt_collision_coverage": float(
                obstacle_collision_covered / max(1, obstacle_gt_total)
            ),
            "covered_geometry": covered_errors,
        },
        "per_scene": per_scene,
    }


def summarize_spatial_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    totals = {
        predicate: {
            "end_to_end_gt_count": 0,
            "conditional_matched_gt_count": 0,
            "missed_due_to_unmatched_objects": 0,
            "predicted_edge_count": 0,
            "tp_asserted": 0,
            "tp_uncertain": 0,
            "false_negative": 0,
            "tp_predicted": 0,
            "false_positive": 0,
            "abstention_count": 0,
            "near_sample_count": 0,
            "near_asserted": 0,
            "near_uncertain": 0,
            "near_absent": 0,
            "subset_sample_count": 0,
            "subset_detected_count": 0,
        }
        for predicate in PREDICATES
    }
    overall = {
        "conditional_matched_gt_relations": 0,
        "detected_relations": 0,
        "predicted_edges_between_matched_objects": 0,
        "predicted_edges_to_unmatched_or_unknown": 0,
        "contradictory_predicted_relation_count": 0,
        "abstention_count": 0,
        "tp_predicted": 0,
    }
    for report in reports:
        if not isinstance(report, dict):
            continue
        for predicate in PREDICATES:
            item = report.get("per_predicate", {}).get(predicate)
            if not item:
                continue
            target = totals[predicate]
            for key in (
                "end_to_end_gt_count",
                "conditional_matched_gt_count",
                "missed_due_to_unmatched_objects",
                "predicted_edge_count",
                "tp_asserted",
                "tp_uncertain",
                "false_negative",
                "tp_predicted",
                "false_positive",
                "abstention_count",
            ):
                target[key] += int(item.get(key, 0))
            near = item.get("near_threshold", {})
            target["near_sample_count"] += int(near.get("sample_count", 0))
            target["near_asserted"] += int(near.get("asserted", 0))
            target["near_uncertain"] += int(near.get("uncertain", 0))
            target["near_absent"] += int(near.get("absent", 0))
            subset = item.get("partial_or_nested", {})
            target["subset_sample_count"] += int(subset.get("sample_count", 0))
            target["subset_detected_count"] += int(subset.get("detected_count", 0))
        rep_overall = report.get("overall", {})
        for key in (
            "conditional_matched_gt_relations",
            "detected_relations",
            "predicted_edges_between_matched_objects",
            "predicted_edges_to_unmatched_or_unknown",
            "contradictory_predicted_relation_count",
            "abstention_count",
        ):
            overall[key] += int(rep_overall.get(key, 0))
        overall["tp_predicted"] += sum(
            int(report.get("per_predicate", {}).get(p, {}).get("tp_predicted", 0))
            for p in PREDICATES
        )
    per_predicate: dict[str, Any] = {}
    for predicate, item in totals.items():
        conditional = int(item["conditional_matched_gt_count"])
        detected = int(item["tp_asserted"] + item["tp_uncertain"])
        predicted = int(item["predicted_edge_count"])
        per_predicate[predicate] = {
            **item,
            "accuracy_asserted": float(item["tp_asserted"] / max(1, conditional)),
            "accuracy_including_uncertain": float(detected / max(1, conditional)),
            "precision": float(item["tp_predicted"] / max(1, predicted)),
            "recall_conditional": float(detected / max(1, conditional)),
            "end_to_end_recall": float(detected / max(1, int(item["end_to_end_gt_count"]))),
            "near_threshold_accuracy": float(
                (item["near_asserted"] + item["near_uncertain"])
                / max(1, int(item["near_sample_count"]))
            ),
            "partial_or_nested_accuracy": float(
                item["subset_detected_count"] / max(1, int(item["subset_sample_count"]))
            ),
        }
    final_overall = {
        **overall,
        "conditional_accuracy": float(
            overall["detected_relations"] / max(1, overall["conditional_matched_gt_relations"])
        ),
        "precision": float(
            overall["tp_predicted"] / max(1, overall["predicted_edges_between_matched_objects"])
        ),
    }
    return {
        "scene_count": len(reports),
        "per_predicate": per_predicate,
        "overall": final_overall,
    }
