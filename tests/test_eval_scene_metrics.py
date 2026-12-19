"""Unit tests for independent evaluator-side scene metrics and ground-truth relations."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from scene_test_utils import box_object, render_tabletop_depth  # noqa: E402

from embodied_eval.scene_metrics import (  # noqa: E402
    compute_gt_relations,
    count_contradictory_relations,
    evaluate_localization_and_geometry,
    evaluate_spatial_relations,
    latency_stats,
    summarize_localization_reports,
    summarize_spatial_reports,
)
from embodied_perception.mask_codec import encode_mask  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.mock]


def _rle_for_box(
    object_id: str, center: tuple[float, float, float], size: tuple[float, float, float]
):
    depth, masks = render_tabletop_depth([box_object(object_id, center, size)])
    mask = masks[object_id]
    _ = depth
    rle = encode_mask(mask)
    return rle, mask


def _gt_object(
    object_id: str,
    category: str,
    position: list[float],
    geometry: dict,
    mask_rle: list[int],
    *,
    visibility: str = "VISIBLE",
) -> dict:
    return {
        "object_id": object_id,
        "category": category,
        "label": f"{category}_{object_id}",
        "pose": {
            "position_m": [float(v) for v in position],
            "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
        "geometry": geometry,
        "visibility_group": visibility,
        "visible_fraction": 1.0,
        "mask_rle_counts": mask_rle,
        "width": 640,
        "height": 480,
    }


def test_localization_matching_metrics_and_unknown_obstacle_coverage():
    center_a = (0.50, 0.0, 0.285)
    size_a = (0.05, 0.05, 0.05)
    rle_a, mask_a = _rle_for_box("a", center_a, size_a)
    center_b = (0.42, 0.12, 0.28)
    size_b = (0.04, 0.04, 0.04)
    rle_b, mask_b = _rle_for_box("b", center_b, size_b)
    gt_objects = {
        "box_a": _gt_object(
            "box_a",
            "cube",
            list(center_a),
            {"kind": "box", "size": list(size_a)},
            list(rle_a.counts),
        ),
        "box_b": _gt_object(
            "box_b",
            "obstacle",
            list(center_b),
            {"kind": "obstacle", "size": list(size_b)},
            list(rle_b.counts),
            visibility="PARTIALLY_OCCLUDED",
        ),
        "box_c": _gt_object(
            "box_c",
            "apple",
            [0.35, -0.1, 0.293],
            {"kind": "sphere", "radius": 0.033},
            list(rle_b.counts),
        ),
    }
    predictions = {
        "image_width": 640,
        "image_height": 480,
        "detections": [
            {
                "detection_id": "det_1",
                "label": "rectangular_block",  # deliberately different from GT category
                "mask_valid": True,
                "mask": {
                    "width": 640,
                    "height": 480,
                    "counts": list(rle_a.counts),
                },
                "bbox_xyxy": [0.0, 0.0, 640.0, 480.0],
            }
        ],
    }
    graph = {
        "objects": [
            {
                "object_id": "scene_obj_0001",
                "node_kind": "semantic_object",
                "geometry_valid": True,
                "frame_local_detection_ids": ["det_1"],
                "label": "rectangular_block",
                "aliases": ["cube", "rectangular_block"],
                "position_m": [0.502, 0.001, 0.286],
                "size_m": [0.048, 0.049, 0.050],
                "footprint_center_xy": [0.502, 0.001],
                "footprint_yaw_rad": 0.0,
                "footprint_length_m": 0.048,
                "footprint_width_m": 0.049,
                "yaw_rad": 0.03,
                "yaw_observable": True,
                "yaw_period_rad": math.pi / 2.0,
                "geometry_quality": 0.9,
                "partial_observation": False,
                "support_surface": "table",
            },
            {
                "object_id": "scene_obj_0002",
                "node_kind": "unknown_obstacle",
                "geometry_valid": True,
                "is_unknown_obstacle": True,
                "frame_local_detection_ids": [],
                "label": "unknown_obstacle",
                "position_m": [0.42, 0.12, 0.28],
                "size_m": [0.04, 0.04, 0.04],
            },
        ]
    }
    report = evaluate_localization_and_geometry(
        graph,
        predictions,
        gt_objects,
        rejected_detections_count=1,
    )
    assert report["gt_visible_physical_count"] == 3
    assert report["matched_count"] == 1
    assert report["unmatched_gt_ids"] == ["box_b", "box_c"]
    assert report["summary"]["xy_error_m"]["mean"] == pytest.approx(
        math.hypot(0.002, 0.001), abs=1e-6
    )
    assert report["summary"]["abs_height_error_m"]["mean"] == pytest.approx(0.0, abs=1e-6)
    assert report["summary"]["yaw_observable_count"] == 1
    assert report["summary"]["yaw_error_rad"]["mean"] == pytest.approx(0.03, abs=1e-6)
    assert report["support_surface"]["accuracy"] == 1.0
    assert report["geometry_rejection_rate"] == pytest.approx(1.0)
    unknown = report["unknown_obstacles"]
    assert unknown["unknown_node_count"] == 1
    assert unknown["unmatched_gt_physical_count"] == 2
    # box_b is covered by the unknown obstacle center; box_c is not.
    assert unknown["unmatched_gt_covered_count"] == 1
    assert unknown["obstacle_gt_count"] == 1
    assert unknown["obstacle_gt_unknown_node_covered_count"] == 1
    assert unknown["obstacle_gt_collision_coverage"] == 1.0
    partial = report["by_visibility"]["PARTIALLY_OCCLUDED"]
    assert partial["visible_gt"] == 1 and partial["matched"] == 0
    summary = summarize_localization_reports([report])
    assert summary["matched_count"] == 1
    assert summary["reconstruction_success_rate"] == pytest.approx(1.0 / 3.0)
    assert latency_stats([1.0, 2.0, 3.0])["median"] == 2.0
    assert latency_stats([])["count"] == 0


def test_ground_truth_relations_independent_definitions_and_evaluation():
    spatial_config = {
        "lateral_separation_min_m": 0.015,
        "depth_separation_min_m": 0.015,
        "relation_deadband_m": 0.005,
        "near_distance_m": 0.08,
        "near_deadband_m": 0.012,
        "support_contact_tolerance_m": 0.012,
        "support_footprint_overlap_min_fraction": 0.35,
        "inside_xy_margin_m": 0.004,
        "inside_min_xy_containment_fraction": 0.8,
        "inside_below_rim_min_m": 0.005,
        "size_ratio_threshold": 1.15,
        "size_deadband_ratio": 0.05,
        "obstruction_corridor_width_m": 0.08,
        "obstruction_corridor_height_margin_m": 0.02,
        "obstruction_start_radius_m": 0.10,
    }

    def gt(
        object_id: str,
        position: list[float],
        size: list[float],
        *,
        category: str = "cube",
        kind: str = "box",
        visibility: str = "VISIBLE",
    ) -> dict:
        return {
            "object_id": object_id,
            "category": category,
            "label": category,
            "pose": {
                "position_m": list(position),
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
            "geometry": {"kind": kind, "size": size},
            "visibility_group": visibility,
            "visible_fraction": 1.0,
            "mask_rle_counts": [0, 100],
            "width": 10,
            "height": 10,
        }

    ground_truth = {
        "a": gt("a", [0.40, 0.10, 0.285], [0.05, 0.05, 0.05]),
        "b": gt("b", [0.50, 0.00, 0.285], [0.05, 0.05, 0.05]),
        "c": gt(
            "c",
            [0.5, 0.2, 0.30],
            [0.18, 0.18, 0.08],
            category="container",
            kind="open_box",
        )
        | {"geometry": {"kind": "open_box", "size": [0.18, 0.18, 0.08], "wall_thickness": 0.008}},
        "d": gt(
            "d",
            [0.5, 0.2, 0.288],
            [0.045, 0.045, 0.04],
            visibility="PARTIALLY_OCCLUDED",
        ),
    }
    ground_truth["d"]["pose"]["position_m"] = [0.5, 0.2, 0.26 + 0.008 + 0.02]
    prepared_graph = {
        "objects": [
            {"object_id": f"node_{key}", "node_kind": "semantic_object"} for key in ground_truth
        ],
        "relations": [
            {
                "subject_id": "node_a",
                "predicate": "left_of",
                "object_id": "node_b",
                "status": "ASSERTED",
                "confidence": 0.9,
            },
            {
                "subject_id": "node_b",
                "predicate": "right_of",
                "object_id": "node_a",
                "status": "ASSERTED",
                "confidence": 0.9,
            },
            {
                "subject_id": "node_a",
                "predicate": "in_front_of",
                "object_id": "node_b",
                "status": "ASSERTED",
                "confidence": 0.9,
            },
            {
                "subject_id": "node_d",
                "predicate": "inside",
                "object_id": "node_c",
                "status": "ASSERTED",
                "confidence": 0.8,
            },
            {
                "subject_id": "node_a",
                "predicate": "near",
                "object_id": "node_d",
                "status": "ASSERTED",
                "confidence": 0.8,
            },
        ],
    }
    localization = {
        "matched_records": [{"gt_id": key, "node_id": f"node_{key}"} for key in ground_truth]
    }
    report = evaluate_spatial_relations(
        prepared_graph,
        localization,
        ground_truth,
        spatial_config=spatial_config,
        table_top_z=0.26,
    )
    assert report["per_predicate"]["left_of"]["tp_asserted"] == 1
    assert report["per_predicate"]["right_of"]["tp_asserted"] == 1
    assert report["per_predicate"]["in_front_of"]["tp_asserted"] == 1
    assert report["per_predicate"]["inside"]["tp_asserted"] == 1
    assert report["per_predicate"]["near"]["tp_asserted"] >= 1
    assert report["overall"]["contradictory_predicted_relation_count"] == 0
    # GT relations are independently derived and follow the D9 convention.
    prepared = []
    for key, item in ground_truth.items():
        position = item["pose"]["position_m"]
        prepared.append(
            {
                "object_id": key,
                "category": item["category"],
                "geometry": item["geometry"],
                "kind": item["geometry"]["kind"],
                "position": np.asarray(position, dtype=float),
                "orientation_xyzw": item["pose"]["orientation_xyzw"],
                "yaw": 0.0,
                "long": max(item["geometry"]["size"][:2]),
                "short": min(item["geometry"]["size"][:2]),
                "height": item["geometry"]["size"][2],
                "width_x": item["geometry"]["size"][0],
                "width_y": item["geometry"]["size"][1],
                "visibility_group": item["visibility_group"],
                "mask": None,
                "table_top_z": 0.26,
                "interior": None,
                "bottom_z": position[2] - 0.5 * item["geometry"]["size"][2],
                "top_z": position[2] + 0.5 * item["geometry"]["size"][2],
                "support_surface": "table",
            }
        )
    # The container interior in raw prepared GT is reconstructed by _gt_prepare_objects
    # inside evaluate_spatial_relations; check independent axis relations directly.
    gt_rel = compute_gt_relations(prepared, spatial_config=spatial_config)
    assert ("a", "b") in gt_rel["relations"]["left_of"]
    assert ("a", "b") in gt_rel["relations"]["in_front_of"]
    assert ("b", "a") in gt_rel["relations"]["right_of"]
    conflicting_graph = {
        "objects": [],
        "relations": [
            {"subject_id": "x", "predicate": "left_of", "object_id": "y", "status": "ASSERTED"},
            {"subject_id": "x", "predicate": "right_of", "object_id": "y", "status": "ASSERTED"},
        ],
    }
    contradictions = count_contradictory_relations(conflicting_graph)
    assert contradictions["count"] >= 1
    summary = summarize_spatial_reports([report])
    assert summary["per_predicate"]["left_of"]["tp_asserted"] == 1
    assert summary["overall"]["contradictory_predicted_relation_count"] == 0
