"""Independent evaluator-side perception metrics and matching.

This module belongs to the isolated evaluation boundary. It consumes camera-
based perception results and independently generated evaluator masks; it never
feeds evaluator data into autonomous perception components.
"""

from __future__ import annotations

from typing import Any

import numpy as np

GT_COLOR_NORMALIZATION = {
    "dark_gray": "gray",
    "light_gray": "gray",
    "grey": "gray",
    "table_wood": "brown",
}

GENERIC_CATEGORY_MATCHES = {
    "block": {"cube", "rectangular_block"},
    "fruit": {"apple", "orange", "elongated_fruit"},
    "ball": {"apple", "orange"},
}

CORE_CATEGORIES = ("cube", "rectangular_block", "cylinder", "container")

KNOWN_CATEGORIES = {
    "cube",
    "rectangular_block",
    "cylinder",
    "container",
    "tray",
    "cup",
    "apple",
    "orange",
    "elongated_fruit",
    "irregular_composite",
    "obstacle",
    "marked_region",
    "block",
    "fruit",
    "ball",
    "bowl",
    "table",
    "unknown",
}


def normalize_gt_color(color_name: str) -> str:
    value = str(color_name).strip().lower()
    return GT_COLOR_NORMALIZATION.get(value, value)


def decode_mask_rle(
    counts: list[int] | tuple[int, ...],
    width: int,
    height: int,
    *,
    max_pixels: int = 25_000_000,
) -> np.ndarray:
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0 or w * h > max_pixels:
        raise ValueError(f"invalid mask dimensions {w}x{h}")
    if not counts:
        return np.zeros((h, w), dtype=bool)
    flat = np.zeros(w * h, dtype=bool)
    position = 0
    foreground = False
    for raw in counts:
        count = int(raw)
        if count < 0:
            raise ValueError("negative RLE run count")
        if position + count > flat.size:
            raise ValueError("RLE counts exceed mask pixel count")
        if foreground and count:
            flat[position : position + count] = True
        position += count
        foreground = not foreground
    if position != flat.size:
        raise ValueError(f"RLE counts sum to {position}, expected {flat.size}")
    return flat.reshape((h, w))


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih
    if intersection <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0.0 else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    intersection = int(np.logical_and(a, b).sum())
    if intersection == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return float(intersection / union) if union > 0 else 0.0


def category_match_type(pred_label: str, gt_category: str) -> str:
    pred = str(pred_label).strip().lower()
    gt = str(gt_category).strip().lower()
    if not pred or pred == "unknown":
        return "unknown"
    if pred == gt:
        return "exact"
    if pred in GENERIC_CATEGORY_MATCHES and gt in GENERIC_CATEGORY_MATCHES[pred]:
        return "synonym_normalized"
    if pred not in KNOWN_CATEGORIES:
        return "unknown"
    return "incorrect"


def categories_compatible(pred_label: str, gt_category: str) -> bool:
    return category_match_type(pred_label, gt_category) in ("exact", "synonym_normalized")


def _rle_foreground_area(counts: list[int] | tuple[int, ...]) -> int:
    return int(sum(int(v) for v in counts[1::2]))


def _prepare_gt_instances(
    gt_snapshot: dict[str, Any],
    *,
    min_visible_px: int = 16,
) -> list[dict[str, Any]]:
    width = int(gt_snapshot.get("width", gt_snapshot.get("mask_width", 0)))
    height = int(gt_snapshot.get("height", gt_snapshot.get("mask_height", 0)))
    prepared: list[dict[str, Any]] = []
    for obj in gt_snapshot.get("objects", []):
        counts = obj.get("mask_rle_counts")
        if counts is None:
            counts = obj.get("mask_rle", {}).get("counts", [])
        mask = decode_mask_rle(counts, width, height)
        area = int(mask.sum())
        ys, xs = np.where(mask)
        bbox = None
        if area > 0:
            bbox = (
                float(xs.min()),
                float(ys.min()),
                float(xs.max() + 1),
                float(ys.max() + 1),
            )
        visibility = str(obj.get("visibility_group", "VISIBLE")).upper()
        visible_eligible = bool(
            area >= int(min_visible_px) and visibility in ("VISIBLE", "PARTIALLY_OCCLUDED")
        )
        prepared.append(
            {
                "object_id": str(obj.get("object_id", "")),
                "label": str(obj.get("label", "")),
                "category": str(obj.get("category", "")).lower(),
                "color": normalize_gt_color(str(obj.get("color", obj.get("color_name", "")))),
                "is_region": bool(obj.get("is_region", False)),
                "visibility_group": visibility,
                "visible_fraction": float(obj.get("visible_fraction", 0.0)),
                "border_truncated": bool(obj.get("border_truncated", False)),
                "mask": mask,
                "mask_area_px": area,
                "bbox_xyxy": bbox,
                "visible_eligible": visible_eligible,
            }
        )
    return prepared


def _prepare_predictions(
    predictions_payload: dict[str, Any],
    *,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for detection in predictions_payload.get("detections", []):
        bbox = detection.get("bbox_xyxy", [0.0, 0.0, 0.0, 0.0])
        bbox_tuple = tuple(float(v) for v in bbox)
        mask_payload = detection.get("mask")
        mask = None
        mask_valid = bool(detection.get("mask_valid", False))
        if isinstance(mask_payload, dict) and mask_valid:
            try:
                counts = mask_payload.get("counts", [])
                mask = decode_mask_rle(
                    counts,
                    int(mask_payload.get("width", width)),
                    int(mask_payload.get("height", height)),
                )
            except Exception:  # noqa: BLE001
                mask = None
        color = detection.get("color") or {}
        prepared.append(
            {
                "detection_id": str(detection.get("detection_id", "")),
                "label": str(detection.get("label", "")).lower(),
                "matched_query": str(detection.get("matched_query", "")),
                "confidence": float(detection.get("confidence", 0.0)),
                "bbox_xyxy": bbox_tuple,
                "mask": mask,
                "mask_valid": bool(mask is not None),
                "mask_area_px": int(detection.get("mask_area_px", 0)),
                "mask_quality": detection.get("mask_quality"),
                "color": str(color.get("label", "unknown")).lower(),
                "color_confidence": float(color.get("confidence", 0.0)),
                "color_unknown": bool(color.get("unknown", True)),
                "color_ambiguous": bool(color.get("ambiguous", False)),
                "border_truncated": bool(detection.get("border_truncated", False)),
                "flags": list(detection.get("flags", [])),
                "source": str(detection.get("source", "")),
                "segmentation_failure": str(detection.get("segmentation_failure") or ""),
                "query_index": detection.get("query_index"),
            }
        )
    return prepared


def _assign(
    predictions: list[dict[str, Any]],
    gt_instances: list[dict[str, Any]],
    *,
    iou_threshold: float,
    require_category: bool,
) -> list[tuple[int, int, float, str]]:
    if not predictions or not gt_instances:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:  # noqa: BLE001
        linear_sum_assignment = None
    n_pred = len(predictions)
    n_gt = len(gt_instances)
    iou_matrix = np.zeros((n_pred, n_gt), dtype=float)
    category_matrix: list[list[str]] = []
    for i, pred in enumerate(predictions):
        row_types = []
        for j, gt in enumerate(gt_instances):
            gt_box = gt["bbox_xyxy"]
            iou = 0.0 if gt_box is None else box_iou(pred["bbox_xyxy"], gt_box)
            match_type = category_match_type(pred["label"], gt["category"])
            allowed = (match_type in ("exact", "synonym_normalized")) if require_category else True
            if allowed and iou >= iou_threshold:
                iou_matrix[i, j] = iou
            row_types.append(match_type)
        category_matrix.append(row_types)
    pairs: list[tuple[int, int, float]] = []
    if linear_sum_assignment is not None:
        reward = np.where(
            iou_matrix >= iou_threshold,
            1000.0 + iou_matrix,
            0.0,
        )
        cost = -reward
        row_ind, col_ind = linear_sum_assignment(cost)
        for i, j in zip(row_ind.tolist(), col_ind.tolist(), strict=False):
            if iou_matrix[i, j] >= iou_threshold:
                pairs.append((int(i), int(j), float(iou_matrix[i, j])))
    else:
        candidates = [
            (float(iou_matrix[i, j]), i, j)
            for i in range(n_pred)
            for j in range(n_gt)
            if iou_matrix[i, j] >= iou_threshold
        ]
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        used_pred: set[int] = set()
        used_gt: set[int] = set()
        for iou, i, j in candidates:
            if i in used_pred or j in used_gt:
                continue
            used_pred.add(i)
            used_gt.add(j)
            pairs.append((i, j, iou))
    return [
        (i, j, iou, category_matrix[i][j])
        for i, j, iou in sorted(pairs, key=lambda item: (item[0], item[1]))
    ]


def _assign_subset(
    predictions: list[dict[str, Any]],
    gt_instances: list[dict[str, Any]],
    pred_indices: list[int],
    gt_indices: list[int],
    *,
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    if not pred_indices or not gt_indices:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:  # noqa: BLE001
        linear_sum_assignment = None
    n_pred = len(pred_indices)
    n_gt = len(gt_indices)
    iou_matrix = np.zeros((n_pred, n_gt), dtype=float)
    for row, i in enumerate(pred_indices):
        pred = predictions[i]
        for col, j in enumerate(gt_indices):
            gt_box = gt_instances[j]["bbox_xyxy"]
            if gt_box is None:
                continue
            iou = box_iou(pred["bbox_xyxy"], gt_box)
            if iou >= iou_threshold:
                iou_matrix[row, col] = iou
    pairs: list[tuple[int, int, float]] = []
    if linear_sum_assignment is not None:
        cost = -np.where(iou_matrix >= iou_threshold, 1000.0 + iou_matrix, 0.0)
        rows, cols = linear_sum_assignment(cost)
        for row, col in zip(rows.tolist(), cols.tolist(), strict=False):
            if iou_matrix[row, col] >= iou_threshold:
                pairs.append((pred_indices[row], gt_indices[col], float(iou_matrix[row, col])))
    else:
        candidates = [
            (float(iou_matrix[r, c]), pred_indices[r], gt_indices[c])
            for r in range(n_pred)
            for c in range(n_gt)
            if iou_matrix[r, c] >= iou_threshold
        ]
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        used_pred: set[int] = set()
        used_gt: set[int] = set()
        for iou, i, j in candidates:
            if i in used_pred or j in used_gt:
                continue
            used_pred.add(i)
            used_gt.add(j)
            pairs.append((i, j, iou))
    return sorted(pairs, key=lambda item: (item[0], item[1]))


def _match_raw_candidates_to_gt(
    raw_candidates: list[dict[str, Any]],
    gt_instances: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    assignments: list[dict[str, Any]] = []
    for candidate in raw_candidates:
        bbox = candidate.get("bbox_xyxy", [0.0, 0.0, 0.0, 0.0])
        bbox_tuple = tuple(float(v) for v in bbox)
        label = str(candidate.get("label", "")).lower()
        best_gt: str | None = None
        best_iou = 0.0
        for gt in gt_instances:
            if not gt["visible_eligible"] or gt["bbox_xyxy"] is None:
                continue
            if not categories_compatible(label, gt["category"]):
                continue
            iou = box_iou(bbox_tuple, gt["bbox_xyxy"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt = gt["object_id"]
        assignments.append(
            {
                "candidate_id": str(candidate.get("candidate_id", "")),
                "label": label,
                "gt_object_id": best_gt,
                "iou": float(best_iou),
            }
        )
    return assignments


def evaluate_scene(
    predictions_payload: dict[str, Any],
    gt_snapshot: dict[str, Any],
    *,
    iou_threshold: float = 0.5,
    min_visible_px: int = 16,
) -> dict[str, Any]:
    """Evaluate one scene's camera-based predictions against evaluator masks."""

    width = int(gt_snapshot.get("width", gt_snapshot.get("mask_width", 0)))
    height = int(gt_snapshot.get("height", gt_snapshot.get("mask_height", 0)))
    gt_all = _prepare_gt_instances(gt_snapshot, min_visible_px=min_visible_px)
    gt_visible = [g for g in gt_all if g["visible_eligible"]]
    predictions = _prepare_predictions(predictions_payload, width=width, height=height)
    class_pairs = _assign(
        predictions,
        gt_visible,
        iou_threshold=iou_threshold,
        require_category=True,
    )
    localization_pairs = _assign(
        predictions,
        gt_visible,
        iou_threshold=iou_threshold,
        require_category=False,
    )
    matched_pred_indices = {i for i, _j, _iou, _mtype in class_pairs}
    matched_gt_indices = {j for _i, j, _iou, _mtype in class_pairs}
    tp = len(class_pairs)
    fp = len(predictions) - tp
    fn = len(gt_visible) - tp
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Matched pair records and mask metrics.
    matched_pairs: list[dict[str, Any]] = []
    mask_ious: list[float] = []
    color_correct = 0
    color_unknown = 0
    color_ambiguous = 0
    color_confusion: dict[str, dict[str, int]] = {}
    per_color_counts: dict[str, dict[str, int]] = {}
    end_to_end_correct_color = 0
    per_category_tp: dict[str, int] = {}
    per_category_mask_ious: dict[str, list[float]] = {}
    per_gt_end_to_end_mask_iou: dict[str, float] = {}
    end_to_end_mask_covered = 0
    empty_mask_failures = 0
    for i, j, box_iou_value, match_type in class_pairs:
        pred = predictions[i]
        gt = gt_visible[j]
        pred_mask = pred["mask"]
        gt_mask = gt["mask"]
        mask_overlap = (
            mask_iou(pred_mask, gt_mask) if pred_mask is not None and gt_mask is not None else 0.0
        )
        if pred_mask is None or not pred["mask_valid"]:
            empty_mask_failures += 1
        per_gt_end_to_end_mask_iou[gt["object_id"]] = float(mask_overlap)
        if mask_overlap >= 0.5 and pred_mask is not None:
            end_to_end_mask_covered += 1
        if pred_mask is not None:
            mask_ious.append(float(mask_overlap))
        gt_cat = gt["category"]
        pred_cat = pred["label"]
        per_category_tp[gt_cat] = per_category_tp.get(gt_cat, 0) + 1
        per_category_mask_ious.setdefault(gt_cat, [])
        if pred_mask is not None:
            per_category_mask_ious[gt_cat].append(float(mask_overlap))
        gt_color = gt["color"]
        pred_color = pred["color"]
        color_ok = bool(not pred["color_unknown"] and pred_color == gt_color)
        if color_ok:
            color_correct += 1
            end_to_end_correct_color += 1
        if pred["color_unknown"]:
            color_unknown += 1
        if pred["color_ambiguous"]:
            color_ambiguous += 1
        confusion = color_confusion.setdefault(gt_color, {})
        confusion[pred_color] = confusion.get(pred_color, 0) + 1
        color_stats = per_color_counts.setdefault(gt_color, {"total": 0, "correct": 0})
        color_stats["total"] += 1
        if color_ok:
            color_stats["correct"] += 1
        matched_pairs.append(
            {
                "prediction_index": i,
                "detection_id": pred["detection_id"],
                "prediction_label": pred_cat,
                "gt_object_id": gt["object_id"],
                "gt_category": gt_cat,
                "category_match_type": match_type,
                "box_iou": float(box_iou_value),
                "mask_iou": float(mask_overlap),
                "mask_valid": bool(pred_mask is not None),
                "predicted_color": pred_color,
                "gt_color": gt_color,
                "color_correct": color_ok,
                "source": pred["source"],
            }
        )
    for j, gt in enumerate(gt_visible):
        if j not in matched_gt_indices:
            per_gt_end_to_end_mask_iou[gt["object_id"]] = 0.0
    visible_count = len(gt_visible)
    mask_iou_mean = float(np.mean(mask_ious)) if mask_ious else 0.0
    mask_iou_median = float(np.median(mask_ious)) if mask_ious else 0.0
    mask_iou_p95 = float(np.percentile(mask_ious, 95)) if mask_ious else 0.0
    mask_iou_max = float(np.max(mask_ious)) if mask_ious else 0.0
    end_to_end_coverage = (
        float(end_to_end_mask_covered / visible_count) if visible_count > 0 else 0.0
    )
    end_to_end_mean_mask_iou = (
        float(sum(per_gt_end_to_end_mask_iou.values()) / visible_count)
        if visible_count > 0
        else 0.0
    )

    # Category accuracy among localization matches (ignoring category).
    loc_types: dict[str, int] = {
        "localization_matches": 0,
        "exact": 0,
        "synonym_normalized": 0,
        "incorrect": 0,
        "unknown": 0,
    }
    for _i, _j, _box_iou_value, match_type in localization_pairs:
        loc_types["localization_matches"] += 1
        if match_type in loc_types:
            loc_types[match_type] += 1
        else:
            loc_types["incorrect"] += 1
    loc_total = loc_types["localization_matches"]
    category_accuracy = (
        float((loc_types["exact"] + loc_types["synonym_normalized"]) / loc_total)
        if loc_total > 0
        else 0.0
    )

    # Per-category rows.
    all_categories = sorted(
        {g["category"] for g in gt_all}
        | {g["category"] for g in gt_visible}
        | {p["label"] for p in predictions}
    )
    per_category: dict[str, dict[str, Any]] = {}
    for category in all_categories:
        visible_gt_cat = [g for g in gt_visible if g["category"] == category]
        tp_cat = per_category_tp.get(category, 0)
        fp_cat = sum(
            1
            for index, pred in enumerate(predictions)
            if index not in matched_pred_indices and pred["label"] == category
        )
        fn_cat = len(visible_gt_cat) - tp_cat
        prec_cat = float(tp_cat / (tp_cat + fp_cat)) if (tp_cat + fp_cat) > 0 else 0.0
        rec_cat = float(tp_cat / len(visible_gt_cat)) if visible_gt_cat else 0.0
        mask_values = per_category_mask_ious.get(category, [])
        per_category[category] = {
            "visible_gt": len(visible_gt_cat),
            "total_gt": sum(1 for g in gt_all if g["category"] == category),
            "tp": int(tp_cat),
            "fp_label": int(fp_cat),
            "fn": int(fn_cat),
            "precision": prec_cat,
            "recall": rec_cat,
            "mean_mask_iou": float(np.mean(mask_values)) if mask_values else None,
            "median_mask_iou": float(np.median(mask_values)) if mask_values else None,
        }
    core_metrics: dict[str, Any] = {}
    for category in CORE_CATEGORIES:
        row = per_category.get(category)
        core_metrics[category] = {
            "visible_gt": int(row["visible_gt"]) if row else 0,
            "tp": int(row["tp"]) if row else 0,
            "recall": float(row["recall"]) if row else 0.0,
            "precision": float(row["precision"]) if row else 0.0,
            "mean_mask_iou": row["mean_mask_iou"] if row else None,
        }
    block_pred_indices = [
        index
        for index, pred in enumerate(predictions)
        if pred["label"] in ("cube", "rectangular_block", "block")
    ]
    block_gt_indices = [
        index
        for index, gt in enumerate(gt_visible)
        if gt["category"] in ("cube", "rectangular_block")
    ]
    block_family_pairs = _assign_subset(
        predictions,
        gt_visible,
        block_pred_indices,
        block_gt_indices,
        iou_threshold=iou_threshold,
    )
    block_visible = len(block_gt_indices)
    block_tp = len(block_family_pairs)
    core_metrics["block_family"] = {
        "visible_gt": int(block_visible),
        "tp": int(block_tp),
        "recall": float(block_tp / block_visible) if block_visible else 0.0,
    }

    # Visibility/occlusion and border analysis.
    visibility_groups: dict[str, dict[str, Any]] = {}
    for group in ("VISIBLE", "PARTIALLY_OCCLUDED", "FULLY_OCCLUDED", "OUT_OF_VIEW"):
        instances = [g for g in gt_all if g["visibility_group"] == group]
        matched = 0
        for j, gt in enumerate(gt_visible):
            if gt["visibility_group"] == group and j in matched_gt_indices:
                matched += 1
        if group in ("VISIBLE", "PARTIALLY_OCCLUDED"):
            eligible_count = len(instances)
            recall_group = float(matched / eligible_count) if eligible_count else 0.0
        else:
            eligible_count = 0
            recall_group = None
        visibility_groups[group] = {
            "gt_count": len(instances),
            "visible_eligible_count": eligible_count,
            "matched": int(matched),
            "recall": recall_group,
        }
    border_groups: dict[str, dict[str, Any]] = {}
    for flag, label in ((True, "border_truncated"), (False, "not_border_truncated")):
        instances = [g for g in gt_visible if g["border_truncated"] is flag]
        matched = sum(
            1
            for j, gt in enumerate(gt_visible)
            if gt["border_truncated"] is flag and j in matched_gt_indices
        )
        border_groups[label] = {
            "visible_gt": len(instances),
            "matched": int(matched),
            "recall": float(matched / len(instances)) if instances else None,
        }
    missed_categories = {
        category: int(per_category[category]["fn"])
        for category in sorted(per_category)
        if per_category[category]["fn"] > 0
    }

    # Color metrics.
    matched_total = len(matched_pairs)
    per_color_accuracy = {
        color: {
            "total": int(stats["total"]),
            "correct": int(stats["correct"]),
            "accuracy": float(stats["correct"] / stats["total"]) if stats["total"] else 0.0,
        }
        for color, stats in sorted(per_color_counts.items())
    }
    color_metrics = {
        "matched_detections": int(matched_total),
        "correct": int(color_correct),
        "conditional_accuracy": (
            float(color_correct / matched_total) if matched_total > 0 else 0.0
        ),
        "unknown_count": int(color_unknown),
        "unknown_rate": (float(color_unknown / matched_total) if matched_total > 0 else 0.0),
        "ambiguous_count": int(color_ambiguous),
        "ambiguous_rate": (float(color_ambiguous / matched_total) if matched_total > 0 else 0.0),
        "per_color": per_color_accuracy,
        "confusion": color_confusion,
        "end_to_end_correct_object_and_color": int(end_to_end_correct_color),
        "end_to_end_object_and_color_rate": (
            float(end_to_end_correct_color / visible_count) if visible_count > 0 else 0.0
        ),
    }

    # Duplicate evaluation.
    raw_candidates = predictions_payload.get("raw_candidates", [])
    raw_assignments = _match_raw_candidates_to_gt(raw_candidates, gt_visible)
    raw_matched = [a for a in raw_assignments if a["gt_object_id"] is not None]
    raw_counts: dict[str, int] = {}
    for assignment in raw_matched:
        gt_id = str(assignment["gt_object_id"])
        raw_counts[gt_id] = raw_counts.get(gt_id, 0) + 1
    raw_duplicate_count = sum(max(0, count - 1) for count in raw_counts.values())
    raw_duplicate_rate = float(raw_duplicate_count / len(raw_matched)) if raw_matched else 0.0
    final_counts: dict[str, int] = {}
    for j in matched_gt_indices:
        gt_id = gt_visible[j]["object_id"]
        final_counts[gt_id] = final_counts.get(gt_id, 0) + 1
    final_duplicate_count = sum(max(0, count - 1) for count in final_counts.values())
    final_duplicate_rate = float(final_duplicate_count / tp) if tp > 0 else 0.0
    suppression_events = predictions_payload.get("suppression_events", [])
    suppressed_ids = {str(e.get("suppressed_candidate_id", "")) for e in suppression_events}
    false_suppression_count = 0
    for gt_id, assigned in raw_counts.items():
        if assigned == 0:
            continue
        final_tp_ids = {matched_pairs[k]["gt_object_id"] for k in range(len(matched_pairs))}
        if gt_id in final_tp_ids:
            continue
        raw_ids_for_gt = {a["candidate_id"] for a in raw_matched if a["gt_object_id"] == gt_id}
        if raw_ids_for_gt & suppressed_ids:
            false_suppression_count += 1
    duplicate_metrics = {
        "raw_candidate_count": len(raw_candidates),
        "raw_matched_count": len(raw_matched),
        "raw_duplicate_count": int(raw_duplicate_count),
        "raw_duplicate_rate": raw_duplicate_rate,
        "final_prediction_count": len(predictions),
        "final_matched_count": int(tp),
        "final_duplicate_count": int(final_duplicate_count),
        "final_duplicate_rate": final_duplicate_rate,
        "suppression_event_count": len(suppression_events),
        "suppression_effectiveness": (
            float(1.0 - final_duplicate_rate / raw_duplicate_rate)
            if raw_duplicate_rate > 0
            else None
        ),
        "false_suppression_count": int(false_suppression_count),
    }
    # Nested container/object retention.
    nested_pairs_total = 0
    nested_pairs_retained = 0
    container_gt = [
        (idx, gt)
        for idx, gt in enumerate(gt_visible)
        if gt["category"] in ("container", "tray") and gt["bbox_xyxy"] is not None
    ]
    for gt_index, container in container_gt:
        cx1, cy1, cx2, cy2 = container["bbox_xyxy"]
        for other_index, other in enumerate(gt_visible):
            if other_index == gt_index or other["bbox_xyxy"] is None:
                continue
            if other["category"] in ("container", "tray"):
                continue
            ox1, oy1, ox2, oy2 = other["bbox_xyxy"]
            ix1, iy1 = max(cx1, ox1), max(cy1, oy1)
            ix2, iy2 = min(cx2, ox2), min(cy2, oy2)
            intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            other_area = max(1.0, (ox2 - ox1) * (oy2 - oy1))
            if intersection / other_area >= 0.5:
                nested_pairs_total += 1
                if gt_index in matched_gt_indices and other_index in matched_gt_indices:
                    nested_pairs_retained += 1
    duplicate_metrics["nested_pairs_total"] = int(nested_pairs_total)
    duplicate_metrics["nested_pairs_retained"] = int(nested_pairs_retained)
    duplicate_metrics["nested_pair_retention_rate"] = (
        float(nested_pairs_retained / nested_pairs_total) if nested_pairs_total else None
    )

    # Failure accounting fields from payload.
    failures = {
        "completion_status": str(predictions_payload.get("completion_status", "UNKNOWN")),
        "success": bool(predictions_payload.get("success", False)),
        "failure_code": predictions_payload.get("failure_code"),
        "failure_message": predictions_payload.get("failure_message"),
        "segmentation_failure_count": len(predictions_payload.get("segmentation_failures", [])),
        "empty_mask_failures": int(empty_mask_failures),
        "raw_empty_prediction": len(predictions) == 0,
    }
    return {
        "image_width": width,
        "image_height": height,
        "gt_total_instances": len(gt_all),
        "gt_visible_instances": visible_count,
        "predictions_count": len(predictions),
        "detection": {
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou_threshold": float(iou_threshold),
        },
        "core": core_metrics,
        "per_category": per_category,
        "mask": {
            "matched_pair_count": len(matched_pairs),
            "matched_mask_iou_mean": mask_iou_mean,
            "matched_mask_iou_median": mask_iou_median,
            "matched_mask_iou_p95": mask_iou_p95,
            "matched_mask_iou_max": mask_iou_max,
            "matched_mask_ious": mask_ious,
            "empty_mask_failures": int(empty_mask_failures),
            "segmentation_failure_count": len(predictions_payload.get("segmentation_failures", [])),
            "visible_gt_count": visible_count,
            "end_to_end_segmentation_coverage_iou0_5": end_to_end_coverage,
            "end_to_end_segmentation_covered_count": int(end_to_end_mask_covered),
            "end_to_end_mean_mask_iou": end_to_end_mean_mask_iou,
            "end_to_end_mask_iou_sum": float(sum(per_gt_end_to_end_mask_iou.values())),
            "unmatched_gt_count": int(fn),
        },
        "category": {
            **loc_types,
            "accuracy_among_localization_matches": category_accuracy,
        },
        "color": color_metrics,
        "duplicates": duplicate_metrics,
        "visibility": {
            "groups": visibility_groups,
            "border_truncation": border_groups,
            "missed_categories": missed_categories,
        },
        "failures": failures,
        "matched_pairs": matched_pairs,
    }


def aggregate_metrics(scene_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-scene evaluation records including failed scenes."""

    total_visible_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_predictions = 0
    total_raw_candidates = 0
    total_raw_matched = 0
    total_raw_duplicates = 0
    total_final_duplicates = 0
    total_color_correct = 0
    total_color_unknown = 0
    total_color_ambiguous = 0
    total_matched_pairs = 0
    total_end_to_end_color = 0
    total_end_to_end_mask_covered = 0
    total_end_to_end_mask_iou_sum = 0.0
    total_mask_ious: list[float] = []
    total_empty_masks = 0
    total_seg_failures = 0
    total_nested_pairs = 0
    total_nested_retained = 0
    total_false_suppression = 0
    block_family_visible = 0
    block_family_tp = 0
    category_totals: dict[str, dict[str, Any]] = {}
    visibility_totals: dict[str, dict[str, Any]] = {}
    border_totals: dict[str, dict[str, Any]] = {}
    color_confusion: dict[str, dict[str, int]] = {}
    per_color_totals: dict[str, dict[str, int]] = {}
    completion_counts: dict[str, int] = {}
    failures_count = 0
    scene_count = len(scene_records)
    per_scene_core: list[dict[str, Any]] = []
    source_totals: dict[str, dict[str, int]] = {}
    for record in scene_records:
        metrics = record.get("metrics") or record
        completion = str(
            record.get("completion_status")
            or metrics.get("failures", {}).get("completion_status", "UNKNOWN")
        )
        completion_counts[completion] = completion_counts.get(completion, 0) + 1
        if not bool(
            record.get("success")
            if "success" in record
            else metrics.get("failures", {}).get("success", False)
        ):
            failures_count += 1
        detection = metrics.get("detection", {})
        total_tp += int(detection.get("tp", 0))
        total_fp += int(detection.get("fp", 0))
        total_fn += int(detection.get("fn", 0))
        total_visible_gt += int(metrics.get("gt_visible_instances", 0))
        total_predictions += int(metrics.get("predictions_count", 0))
        duplicate = metrics.get("duplicates", {})
        total_raw_candidates += int(duplicate.get("raw_candidate_count", 0))
        total_raw_matched += int(duplicate.get("raw_matched_count", 0))
        total_raw_duplicates += int(duplicate.get("raw_duplicate_count", 0))
        total_final_duplicates += int(duplicate.get("final_duplicate_count", 0))
        total_false_suppression += int(duplicate.get("false_suppression_count", 0))
        total_nested_pairs += int(duplicate.get("nested_pairs_total", 0))
        total_nested_retained += int(duplicate.get("nested_pairs_retained", 0))
        mask = metrics.get("mask", {})
        total_mask_ious.extend(float(v) for v in mask.get("matched_mask_ious", []))
        total_empty_masks += int(mask.get("empty_mask_failures", 0))
        total_seg_failures += int(mask.get("segmentation_failure_count", 0))
        total_end_to_end_mask_covered += int(mask.get("end_to_end_segmentation_covered_count", 0))
        total_end_to_end_mask_iou_sum += float(mask.get("end_to_end_mask_iou_sum", 0.0))
        color = metrics.get("color", {})
        total_matched_pairs += int(color.get("matched_detections", 0))
        total_color_correct += int(color.get("correct", 0))
        total_color_unknown += int(color.get("unknown_count", 0))
        total_color_ambiguous += int(color.get("ambiguous_count", 0))
        total_end_to_end_color += int(color.get("end_to_end_correct_object_and_color", 0))
        for gt_color, preds in color.get("confusion", {}).items():
            target = color_confusion.setdefault(gt_color, {})
            for pred_color, count in preds.items():
                target[pred_color] = target.get(pred_color, 0) + int(count)
        for color_name, stats in color.get("per_color", {}).items():
            target = per_color_totals.setdefault(color_name, {"total": 0, "correct": 0})
            target["total"] += int(stats.get("total", 0))
            target["correct"] += int(stats.get("correct", 0))
        for category, row in metrics.get("per_category", {}).items():
            target = category_totals.setdefault(
                category,
                {
                    "visible_gt": 0,
                    "total_gt": 0,
                    "tp": 0,
                    "fp_label": 0,
                    "fn": 0,
                    "mask_iou_sum": 0.0,
                    "mask_iou_count": 0,
                },
            )
            target["visible_gt"] += int(row.get("visible_gt", 0))
            target["total_gt"] += int(row.get("total_gt", 0))
            target["tp"] += int(row.get("tp", 0))
            target["fp_label"] += int(row.get("fp_label", 0))
            target["fn"] += int(row.get("fn", 0))
            if row.get("mean_mask_iou") is not None and int(row.get("tp", 0)) > 0:
                target["mask_iou_sum"] += float(row["mean_mask_iou"]) * int(row["tp"])
                target["mask_iou_count"] += int(row["tp"])
        for pair in metrics.get("matched_pairs", []):
            source = str(pair.get("source", "unknown"))
            source_entry = source_totals.setdefault(
                source, {"tp": 0, "color_correct": 0, "mask_iou_sum": 0.0}
            )
            source_entry["tp"] += 1
            if pair.get("color_correct"):
                source_entry["color_correct"] += 1
            source_entry["mask_iou_sum"] += float(pair.get("mask_iou", 0.0))
        for group, row in metrics.get("visibility", {}).get("groups", {}).items():
            target = visibility_totals.setdefault(
                group, {"gt_count": 0, "visible_eligible_count": 0, "matched": 0}
            )
            target["gt_count"] += int(row.get("gt_count", 0))
            target["visible_eligible_count"] += int(row.get("visible_eligible_count", 0))
            target["matched"] += int(row.get("matched", 0))
        for group, row in metrics.get("visibility", {}).get("border_truncation", {}).items():
            target = border_totals.setdefault(group, {"visible_gt": 0, "matched": 0})
            target["visible_gt"] += int(row.get("visible_gt", 0))
            target["matched"] += int(row.get("matched", 0))
        block_family = metrics.get("core", {}).get("block_family", {})
        block_family_visible += int(block_family.get("visible_gt", 0))
        block_family_tp += int(block_family.get("tp", 0))
        per_scene_core.append(
            {
                "seed": record.get("seed"),
                "scenario": record.get("scenario"),
                "core": metrics.get("core", {}),
            }
        )
    precision = float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) else 0.0
    recall = float(total_tp / (total_tp + total_fn)) if (total_tp + total_fn) else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    per_category: dict[str, Any] = {}
    for category, row in sorted(category_totals.items()):
        prec = (
            float(row["tp"] / (row["tp"] + row["fp_label"]))
            if (row["tp"] + row["fp_label"])
            else 0.0
        )
        rec = float(row["tp"] / row["visible_gt"]) if row["visible_gt"] else 0.0
        per_category[category] = {
            "visible_gt": int(row["visible_gt"]),
            "total_gt": int(row["total_gt"]),
            "tp": int(row["tp"]),
            "fp": int(row["fp_label"]),
            "fn": int(row["fn"]),
            "precision": prec,
            "recall": rec,
            "mean_mask_iou": (
                float(row["mask_iou_sum"] / row["mask_iou_count"])
                if row["mask_iou_count"]
                else None
            ),
        }
    core_recall = {
        category: float(per_category.get(category, {}).get("recall", 0.0))
        for category in ("cube", "rectangular_block", "cylinder", "container")
    }
    core_recall["block_family"] = (
        float(block_family_tp / block_family_visible) if block_family_visible else 0.0
    )
    visibility_summary = {}
    for group, row in visibility_totals.items():
        visibility_summary[group] = {
            **row,
            "recall": (
                float(row["matched"] / row["visible_eligible_count"])
                if row["visible_eligible_count"]
                else None
            ),
        }
    border_summary = {
        group: {
            **row,
            "recall": float(row["matched"] / row["visible_gt"]) if row["visible_gt"] else None,
        }
        for group, row in border_totals.items()
    }
    per_color_accuracy = {
        color: {
            **stats,
            "accuracy": float(stats["correct"] / stats["total"]) if stats["total"] else 0.0,
        }
        for color, stats in sorted(per_color_totals.items())
    }
    mask_mean = float(np.mean(total_mask_ious)) if total_mask_ious else 0.0
    mask_median = float(np.median(total_mask_ious)) if total_mask_ious else 0.0
    mask_p95 = float(np.percentile(total_mask_ious, 95)) if total_mask_ious else 0.0
    mask_max = float(np.max(total_mask_ious)) if total_mask_ious else 0.0
    return {
        "scene_count": scene_count,
        "failure_count": failures_count,
        "completion_status_counts": completion_counts,
        "completion_rate": float((scene_count - failures_count) / scene_count)
        if scene_count
        else 0.0,
        "detection": {
            "visible_gt": int(total_visible_gt),
            "predictions": int(total_predictions),
            "tp": int(total_tp),
            "fp": int(total_fp),
            "fn": int(total_fn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "core_recall_at_iou0_5": core_recall,
        "per_category": per_category,
        "mask": {
            "matched_mask_iou_mean": mask_mean,
            "matched_mask_iou_median": mask_median,
            "matched_mask_iou_p95": mask_p95,
            "matched_mask_iou_max": mask_max,
            "matched_pair_count": len(total_mask_ious),
            "empty_mask_failures": int(total_empty_masks),
            "segmentation_failure_count": int(total_seg_failures),
            "visible_gt_count": int(total_visible_gt),
            "end_to_end_segmentation_coverage_iou0_5": (
                float(total_end_to_end_mask_covered / total_visible_gt) if total_visible_gt else 0.0
            ),
            "end_to_end_mean_mask_iou": (
                float(total_end_to_end_mask_iou_sum / total_visible_gt) if total_visible_gt else 0.0
            ),
        },
        "color": {
            "matched_detections": int(total_matched_pairs),
            "correct": int(total_color_correct),
            "conditional_accuracy": (
                float(total_color_correct / total_matched_pairs) if total_matched_pairs else 0.0
            ),
            "unknown_count": int(total_color_unknown),
            "unknown_rate": (
                float(total_color_unknown / total_matched_pairs) if total_matched_pairs else 0.0
            ),
            "ambiguous_count": int(total_color_ambiguous),
            "ambiguous_rate": (
                float(total_color_ambiguous / total_matched_pairs) if total_matched_pairs else 0.0
            ),
            "per_color": per_color_accuracy,
            "confusion": color_confusion,
            "end_to_end_correct_object_and_color": int(total_end_to_end_color),
            "end_to_end_object_and_color_rate": (
                float(total_end_to_end_color / total_visible_gt) if total_visible_gt else 0.0
            ),
        },
        "duplicates": {
            "raw_candidate_count": int(total_raw_candidates),
            "raw_matched_count": int(total_raw_matched),
            "raw_duplicate_count": int(total_raw_duplicates),
            "raw_duplicate_rate": (
                float(total_raw_duplicates / total_raw_matched) if total_raw_matched else 0.0
            ),
            "final_prediction_count": int(total_predictions),
            "final_matched_count": int(total_tp),
            "final_duplicate_count": int(total_final_duplicates),
            "final_duplicate_rate": (float(total_final_duplicates / total_tp) if total_tp else 0.0),
            "false_suppression_count": int(total_false_suppression),
            "nested_pairs_total": int(total_nested_pairs),
            "nested_pairs_retained": int(total_nested_retained),
            "nested_pair_retention_rate": (
                float(total_nested_retained / total_nested_pairs) if total_nested_pairs else None
            ),
        },
        "visibility": {
            "groups": visibility_summary,
            "border_truncation": border_summary,
        },
        "source_breakdown": {
            source: {
                **values,
                "color_accuracy": (
                    float(values["color_correct"] / values["tp"]) if values["tp"] else 0.0
                ),
                "mean_mask_iou": (
                    float(values["mask_iou_sum"] / values["tp"]) if values["tp"] else 0.0
                ),
            }
            for source, values in source_totals.items()
        },
        "per_scene_core": per_scene_core,
    }


def evaluate_query_ambiguity_against_gt(
    payload: dict[str, Any],
    gt_snapshot: dict[str, Any],
    *,
    query: str,
    canonical_category: str,
    requested_color: str | None,
) -> dict[str, Any]:
    """Compare predicted ambiguity for a targeted query against visible instances."""

    width = int(gt_snapshot.get("width", gt_snapshot.get("mask_width", 0)))
    height = int(gt_snapshot.get("height", gt_snapshot.get("mask_height", 0)))
    gt_all = _prepare_gt_instances(gt_snapshot)
    expected_matches = []
    for gt in gt_all:
        if not gt["visible_eligible"]:
            continue
        if not categories_compatible(canonical_category, gt["category"]):
            continue
        if requested_color is not None and gt["color"] != requested_color:
            continue
        expected_matches.append(gt["object_id"])
    expected_ambiguous = len(expected_matches) >= 2
    info = None
    for item in payload.get("ambiguity_infos", []):
        if str(item.get("query", "")) == query:
            info = item
            break
    observed_ambiguous = bool(info.get("ambiguous", False)) if info else False
    candidate_ids = list(info.get("candidate_detection_ids", [])) if info else []
    candidate_scores = list(info.get("candidate_scores", [])) if info else []
    if expected_ambiguous and observed_ambiguous:
        outcome = "true_positive_ambiguity"
    elif expected_ambiguous and not observed_ambiguous:
        outcome = "false_negative_ambiguity"
    elif observed_ambiguous and not expected_ambiguous:
        outcome = "false_positive_ambiguity"
    else:
        outcome = "true_negative_unambiguous"
    return {
        "query": query,
        "canonical_category": canonical_category,
        "requested_color": requested_color,
        "expected_matching_gt_ids": expected_matches,
        "expected_matching_visible_count": len(expected_matches),
        "expected_ambiguous": expected_ambiguous,
        "observed_ambiguous": observed_ambiguous,
        "candidate_detection_ids": candidate_ids,
        "candidate_scores": candidate_scores,
        "outcome": outcome,
        "image_width": width,
        "image_height": height,
    }
