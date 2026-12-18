"""Unit tests for independent evaluator-side perception metrics."""

from __future__ import annotations

import numpy as np
import pytest

from embodied_eval.perception_metrics import (
    aggregate_metrics,
    box_iou,
    categories_compatible,
    category_match_type,
    decode_mask_rle,
    evaluate_query_ambiguity_against_gt,
    evaluate_scene,
    mask_iou,
    normalize_gt_color,
)

pytestmark = pytest.mark.unit


def encode_box(x1: int, y1: int, x2: int, y2: int, width: int = 100, height: int = 100) -> tuple:
    mask = np.zeros((height, width), dtype=bool)
    mask[y1:y2, x1:x2] = True
    flat = mask.reshape(-1)
    if not flat.any():
        return (width, height, [])
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [flat.size]))
    counts = [int(v) for v in np.diff(boundaries)]
    if flat[0]:
        counts = [0, *counts]
    return (width, height, counts)


def rle_payload(box: tuple[int, int, int, int], width: int = 100, height: int = 100) -> dict:
    if box == (0, 0, 0, 0):
        counts = []
    else:
        _w, _h, counts = encode_box(*box, width=width, height=height)
    return {
        "encoding": "rle_row_major_bg_first",
        "width": width,
        "height": height,
        "counts": counts,
    }


def gt_object(
    oid: str,
    category: str,
    color: str,
    box: tuple[int, int, int, int],
    visibility: str = "VISIBLE",
    visible_fraction: float = 1.0,
) -> dict:
    return {
        "object_id": oid,
        "label": f"{color} {category}",
        "category": category,
        "color": color,
        "is_region": category == "marked_region",
        "visibility_group": visibility,
        "visible_fraction": visible_fraction,
        "border_truncated": False,
        "mask_rle_counts": rle_payload(box)["counts"],
    }


def pred_detection(
    did: str,
    label: str,
    box: tuple[int, int, int, int],
    color: str,
    *,
    confidence: float = 0.9,
    mask_box: tuple[int, int, int, int] | None = None,
    mask_valid: bool = True,
    color_unknown: bool = False,
    color_ambiguous: bool = False,
    border_truncated: bool = False,
    query: str | None = None,
    query_index: int | None = 0,
) -> dict:
    bbox = [float(v) for v in box]
    use_mask = mask_box if mask_box is not None else box
    mask = rle_payload(use_mask) if mask_valid else None
    area = int(sum(mask["counts"][1::2])) if isinstance(mask, dict) else 0
    return {
        "detection_id": did,
        "label": label,
        "matched_query": query or label,
        "model_text_label": query or label,
        "confidence": confidence,
        "bbox_xyxy": bbox,
        "bbox_area_px": max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])),
        "mask": mask,
        "mask_valid": bool(mask_valid and mask is not None),
        "mask_quality": 0.9 if mask is not None else None,
        "mask_area_px": area,
        "mask_area_fraction": area / 10000.0,
        "color": {
            "label": "unknown" if color_unknown else color,
            "confidence": 0.2 if color_unknown else 0.9,
            "unknown": color_unknown,
            "ambiguous": color_ambiguous,
        },
        "flags": ["segmentation_failed"] if not mask_valid else [],
        "border_truncated": border_truncated,
        "source": "grounding_dino",
        "source_observation_id": "obs-1",
        "segmentation_failure": "EMPTY_MASK" if not mask_valid else None,
        "query_index": query_index,
    }


def test_rle_decode_validation_and_helpers():
    mask = decode_mask_rle(rle_payload((1, 1, 3, 3))["counts"], 100, 100)
    assert mask.shape == (100, 100)
    assert int(mask.sum()) == 4
    assert decode_mask_rle([], 5, 5).sum() == 0
    with pytest.raises(ValueError):
        decode_mask_rle([1, 2], 2, 2)
    with pytest.raises(ValueError):
        decode_mask_rle([-1, 5], 2, 2)
    with pytest.raises(ValueError):
        decode_mask_rle([0, 4], 0, 4)
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert mask_iou(mask, mask) == pytest.approx(1.0)
    assert normalize_gt_color("light_gray") == "gray"
    assert normalize_gt_color("red") == "red"


def test_category_normalization_rules():
    assert category_match_type("cube", "cube") == "exact"
    assert category_match_type("block", "cube") == "synonym_normalized"
    assert category_match_type("block", "rectangular_block") == "synonym_normalized"
    assert category_match_type("cube", "rectangular_block") == "incorrect"
    assert category_match_type("cylinder", "container") == "incorrect"
    assert category_match_type("mystery", "cube") == "unknown"
    assert categories_compatible("block", "rectangular_block") is True
    assert categories_compatible("cube", "rectangular_block") is False


def test_scene_evaluation_detection_mask_color_duplicate_nested_visibility():
    gt = {
        "width": 100,
        "height": 100,
        "objects": [
            gt_object("cube_0", "cube", "red", (10, 10, 30, 50)),
            gt_object("cylinder_0", "cylinder", "blue", (50, 10, 70, 50)),
            gt_object("container_0", "container", "blue", (10, 50, 90, 90)),
            gt_object("region_0", "marked_region", "green", (70, 70, 90, 90)),
            gt_object("apple_0", "apple", "red", (0, 0, 0, 0), visibility="FULLY_OCCLUDED"),
        ],
    }
    predictions = {
        "completion_status": "SUCCESS",
        "success": True,
        "detections": [
            pred_detection("d1", "cube", (10, 10, 30, 50), "red"),
            pred_detection("d2", "cylinder", (50, 10, 70, 50), "blue"),
            pred_detection("d3", "container", (10, 50, 90, 90), "blue"),
            pred_detection("d4", "marked_region", (70, 70, 90, 90), "green"),
            pred_detection("d5", "cup", (95, 5, 99, 9), "white"),
        ],
        "raw_candidates": [
            {
                "candidate_id": "c1",
                "label": "cube",
                "bbox_xyxy": [10, 10, 30, 50],
                "confidence": 0.9,
            },
            {
                "candidate_id": "c1b",
                "label": "cube",
                "bbox_xyxy": [10, 10, 30, 50],
                "confidence": 0.7,
            },
            {
                "candidate_id": "c2",
                "label": "cylinder",
                "bbox_xyxy": [50, 10, 70, 50],
                "confidence": 0.8,
            },
            {
                "candidate_id": "c3",
                "label": "container",
                "bbox_xyxy": [10, 50, 90, 90],
                "confidence": 0.8,
            },
            {
                "candidate_id": "c4",
                "label": "marked_region",
                "bbox_xyxy": [70, 70, 90, 90],
                "confidence": 0.7,
            },
        ],
        "suppression_events": [
            {"suppressed_candidate_id": "c1b", "kept_candidate_id": "c1", "stage": "box"}
        ],
        "segmentation_failures": [],
    }
    metrics = evaluate_scene(predictions, gt, iou_threshold=0.5, min_visible_px=16)
    assert metrics["gt_total_instances"] == 5
    assert metrics["gt_visible_instances"] == 4
    detection = metrics["detection"]
    assert detection["tp"] == 4
    assert detection["fp"] == 1
    assert detection["fn"] == 0
    assert detection["precision"] == pytest.approx(0.8)
    assert detection["recall"] == pytest.approx(1.0)
    assert metrics["core"]["block_family"]["recall"] == pytest.approx(1.0)
    assert metrics["core"]["cylinder"]["recall"] == pytest.approx(1.0)
    assert metrics["core"]["container"]["recall"] == pytest.approx(1.0)
    assert metrics["mask"]["matched_mask_iou_mean"] == pytest.approx(1.0)
    assert metrics["mask"]["end_to_end_segmentation_coverage_iou0_5"] == pytest.approx(1.0)
    assert metrics["mask"]["empty_mask_failures"] == 0
    assert metrics["color"]["conditional_accuracy"] == pytest.approx(1.0)
    assert metrics["color"]["end_to_end_object_and_color_rate"] == pytest.approx(1.0)
    duplicate = metrics["duplicates"]
    assert duplicate["raw_candidate_count"] == 5
    assert duplicate["raw_matched_count"] == 5
    assert duplicate["raw_duplicate_count"] == 1
    assert duplicate["final_duplicate_count"] == 0
    assert duplicate["nested_pairs_total"] == 1
    assert duplicate["nested_pairs_retained"] == 1
    visibility = metrics["visibility"]["groups"]
    assert visibility["VISIBLE"]["gt_count"] == 4
    assert visibility["VISIBLE"]["recall"] == pytest.approx(1.0)
    assert visibility["FULLY_OCCLUDED"]["gt_count"] == 1
    assert visibility["FULLY_OCCLUDED"]["visible_eligible_count"] == 0
    assert visibility["FULLY_OCCLUDED"]["recall"] is None


def test_missed_object_mask_and_color_not_assigned_perfect_quality():
    gt = {
        "width": 100,
        "height": 100,
        "objects": [
            gt_object("cube_0", "cube", "red", (5, 5, 25, 25)),
            gt_object("cube_1", "cube", "blue", (30, 5, 50, 25)),
        ],
    }
    predictions = {
        "completion_status": "SUCCESS",
        "success": True,
        "detections": [
            pred_detection("d1", "cube", (5, 5, 25, 25), "red", mask_valid=False),
            pred_detection("d2", "cube", (30, 5, 50, 25), "blue", color_unknown=True),
        ],
        "raw_candidates": [],
        "suppression_events": [],
        "segmentation_failures": [{"candidate_id": "c1", "failure_reason": "EMPTY_MASK"}],
    }
    metrics = evaluate_scene(predictions, gt)
    assert metrics["detection"]["tp"] == 2
    assert metrics["mask"]["empty_mask_failures"] == 1
    assert metrics["mask"]["matched_pair_count"] == 2
    assert metrics["mask"]["matched_mask_iou_mean"] == pytest.approx(1.0)
    assert metrics["mask"]["end_to_end_segmentation_coverage_iou0_5"] == pytest.approx(0.5)
    assert metrics["mask"]["end_to_end_mean_mask_iou"] == pytest.approx(0.5)
    assert metrics["color"]["conditional_accuracy"] == pytest.approx(0.5)
    assert metrics["color"]["unknown_rate"] == pytest.approx(0.5)
    assert metrics["color"]["end_to_end_object_and_color_rate"] == pytest.approx(0.5)

    missed = {
        "completion_status": "SUCCESS",
        "success": True,
        "detections": [],
        "raw_candidates": [],
        "suppression_events": [],
        "segmentation_failures": [],
    }
    metrics_missed = evaluate_scene(missed, gt)
    assert metrics_missed["detection"]["fn"] == 2
    assert metrics_missed["detection"]["recall"] == 0.0
    assert metrics_missed["mask"]["end_to_end_mean_mask_iou"] == 0.0
    assert metrics_missed["mask"]["end_to_end_segmentation_coverage_iou0_5"] == 0.0
    assert metrics_missed["color"]["end_to_end_object_and_color_rate"] == 0.0


def test_category_accuracy_localization_vs_category():
    gt = {
        "width": 100,
        "height": 100,
        "objects": [
            gt_object("cube_0", "cube", "red", (5, 5, 25, 25)),
            gt_object("cylinder_0", "cylinder", "blue", (30, 5, 50, 25)),
            gt_object("container_0", "container", "blue", (5, 30, 25, 50)),
        ],
    }
    predictions = {
        "completion_status": "SUCCESS",
        "success": True,
        "detections": [
            pred_detection("d1", "block", (5, 5, 25, 25), "red"),
            pred_detection("d2", "cup", (30, 5, 50, 25), "blue"),
            pred_detection("d3", "mystery", (5, 30, 25, 50), "blue"),
        ],
        "raw_candidates": [],
        "suppression_events": [],
        "segmentation_failures": [],
    }
    metrics = evaluate_scene(predictions, gt)
    category = metrics["category"]
    assert category["localization_matches"] == 3
    assert category["exact"] == 0
    assert category["synonym_normalized"] == 1
    assert category["incorrect"] == 1
    assert category["unknown"] == 1
    assert category["accuracy_among_localization_matches"] == pytest.approx(1 / 3)
    # Class-aware detection only counts the block/cube generic match.
    assert metrics["detection"]["tp"] == 1
    assert metrics["core"]["block_family"]["tp"] == 1


def test_false_suppression_detection():
    gt = {
        "width": 100,
        "height": 100,
        "objects": [gt_object("cube_0", "cube", "red", (5, 5, 25, 25))],
    }
    predictions = {
        "completion_status": "SUCCESS",
        "success": True,
        "detections": [],
        "raw_candidates": [
            {"candidate_id": "c1", "label": "cube", "bbox_xyxy": [5, 5, 25, 25], "confidence": 0.9}
        ],
        "suppression_events": [
            {"suppressed_candidate_id": "c1", "kept_candidate_id": "other", "stage": "box"}
        ],
        "segmentation_failures": [],
    }
    metrics = evaluate_scene(predictions, gt)
    assert metrics["duplicates"]["false_suppression_count"] == 1


def test_aggregate_includes_failed_scenes_and_core_recall():
    gt = {
        "width": 100,
        "height": 100,
        "objects": [
            gt_object("cube_0", "cube", "red", (5, 5, 25, 25)),
            gt_object("cylinder_0", "cylinder", "blue", (30, 5, 50, 25)),
        ],
    }
    good_pred = {
        "completion_status": "SUCCESS",
        "success": True,
        "detections": [
            pred_detection("d1", "rectangular_block", (5, 5, 25, 25), "red"),
            pred_detection("d2", "cylinder", (30, 5, 50, 25), "blue"),
        ],
        "raw_candidates": [],
        "suppression_events": [],
        "segmentation_failures": [],
    }
    good_metrics = evaluate_scene(good_pred, gt)
    # Block-family matching accepts a rectangular_block label on a cube GT for
    # the combined family metric; separate cube recall remains category-correct.
    assert good_metrics["core"]["block_family"]["recall"] == pytest.approx(1.0)
    assert good_metrics["core"]["cube"]["recall"] == pytest.approx(0.0)
    failed_metrics = evaluate_scene(
        {"completion_status": "TIMEOUT", "success": False, "detections": []}, gt
    )
    aggregate = aggregate_metrics(
        [
            {"seed": 1, "completion_status": "SUCCESS", "success": True, "metrics": good_metrics},
            {
                "seed": 2,
                "completion_status": "TIMEOUT",
                "success": False,
                "metrics": failed_metrics,
            },
        ]
    )
    assert aggregate["scene_count"] == 2
    assert aggregate["failure_count"] == 1
    assert aggregate["completion_rate"] == pytest.approx(0.5)
    assert aggregate["completion_status_counts"]["TIMEOUT"] == 1
    assert aggregate["detection"]["visible_gt"] == 4
    assert aggregate["detection"]["tp"] == 1
    assert aggregate["detection"]["fn"] == 3
    assert aggregate["detection"]["recall"] == pytest.approx(0.25)
    assert aggregate["core_recall_at_iou0_5"]["block_family"] == pytest.approx(0.5)
    assert aggregate["core_recall_at_iou0_5"]["cylinder"] == pytest.approx(0.5)


def test_query_ambiguity_against_ground_truth():
    gt = {
        "width": 100,
        "height": 100,
        "objects": [
            gt_object("cube_0", "cube", "red", (5, 5, 25, 25)),
            gt_object("cube_1", "cube", "red", (30, 5, 50, 25)),
            gt_object("cube_2", "cube", "blue", (55, 5, 75, 25)),
        ],
    }
    payload = {
        "ambiguity_infos": [
            {
                "query": "red cube",
                "ambiguous": True,
                "candidate_detection_ids": ["d1", "d2"],
                "candidate_scores": [0.7, 0.6],
            }
        ]
    }
    result = evaluate_query_ambiguity_against_gt(
        payload,
        gt,
        query="red cube",
        canonical_category="cube",
        requested_color="red",
    )
    assert result["expected_matching_visible_count"] == 2
    assert result["expected_ambiguous"] is True
    assert result["observed_ambiguous"] is True
    assert result["outcome"] == "true_positive_ambiguity"
    unambig = evaluate_query_ambiguity_against_gt(
        payload,
        gt,
        query="blue cube",
        canonical_category="cube",
        requested_color="blue",
    )
    assert unambig["expected_ambiguous"] is False
    assert unambig["observed_ambiguous"] is False
    assert unambig["outcome"] == "true_negative_unambiguous"
    false_negative = evaluate_query_ambiguity_against_gt(
        {"ambiguity_infos": []},
        gt,
        query="red cube",
        canonical_category="cube",
        requested_color="red",
    )
    assert false_negative["outcome"] == "false_negative_ambiguity"
