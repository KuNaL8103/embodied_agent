"""Detection filtering, duplicate suppression, and ambiguity reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .configuration import PerceptionConfig
from .mask_codec import decode_mask
from .types import (
    AmbiguityInfo,
    Detection2D,
    DetectionCandidate,
    MaskRLE,
    PerceptionError,
    QueryPlan,
    SuppressionEvent,
)

GENERIC_CATEGORY_ROOTS = ("block", "fruit", "ball")
CONTAINER_CATEGORIES = ("container", "tray")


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


def box_containment(
    inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]
) -> float:
    """Fraction of the inner box area contained within the outer box."""

    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_inner = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return float(intersection / area_inner) if area_inner > 0.0 else 0.0


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape:
        raise PerceptionError(
            "INVALID_MASK",
            f"mask shapes differ: {a.shape} vs {b.shape}",
            stage="duplicate_suppression",
        )
    intersection = int(np.logical_and(a, b).sum())
    if intersection == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return float(intersection / union) if union > 0 else 0.0


def mask_rle_iou(rle_a: MaskRLE, rle_b: MaskRLE) -> float:
    return mask_iou(decode_mask(rle_a), decode_mask(rle_b))


def labels_equivalent(label_a: str, label_b: str, config: PerceptionConfig) -> bool:
    a = label_a.strip().lower()
    b = label_b.strip().lower()
    if a == b:
        return True
    # Generic family terms (block/fruit/ball) are synonymous with their specific
    # family members, but distinct specific categories (cube vs rectangular
    # block, apple vs orange) are never merged for duplicate suppression.
    if a in GENERIC_CATEGORY_ROOTS or b in GENERIC_CATEGORY_ROOTS:
        group_a = set(config.categories.synonym_group(a))
        group_b = set(config.categories.synonym_group(b))
        return bool(group_a & group_b)
    return False


def box_labels_equivalent(label_a: str, label_b: str, config: PerceptionConfig) -> bool:
    a = label_a.strip().lower()
    b = label_b.strip().lower()
    if a == b:
        return True
    if a in GENERIC_CATEGORY_ROOTS or b in GENERIC_CATEGORY_ROOTS:
        return labels_equivalent(a, b, config)
    return False


def _is_nested_container_pair(
    label_a: str,
    bbox_a: tuple[float, float, float, float],
    label_b: str,
    bbox_b: tuple[float, float, float, float],
    config: PerceptionConfig,
) -> bool:
    if not config.duplicates.preserve_nested_containers:
        return False
    a_container = label_a in CONTAINER_CATEGORIES
    b_container = label_b in CONTAINER_CATEGORIES
    if a_container == b_container:
        return False
    container_box, other_box = (bbox_a, bbox_b) if a_container else (bbox_b, bbox_a)
    container_area = max(0.0, container_box[2] - container_box[0]) * max(
        0.0, container_box[3] - container_box[1]
    )
    other_area = max(0.0, other_box[2] - other_box[0]) * max(0.0, other_box[3] - other_box[1])
    area_ratio = other_area / container_area if container_area > 0.0 else 1.0
    if area_ratio > config.duplicates.nested_max_area_ratio:
        # Nearly identical boxes are a label conflict on the same instance, not
        # a smaller object nested inside a container.
        return False
    containment = box_containment(other_box, container_box)
    iou = box_iou(container_box, other_box)
    return bool(
        containment >= 0.8
        or (iou >= config.duplicates.nested_container_min_box_iou and containment >= 0.5)
    )


@dataclass
class FilterOutput:
    kept: list[DetectionCandidate]
    rejected_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def filter_candidates(
    candidates: list[DetectionCandidate],
    config: PerceptionConfig,
    *,
    box_threshold_override: float | None = None,
    image_area_px: float | None = None,
) -> FilterOutput:
    kept: list[DetectionCandidate] = []
    rejected = {
        "below_threshold": 0,
        "small_area": 0,
        "invalid_geometry": 0,
        "nonfinite": 0,
    }
    for candidate in candidates:
        confidence = float(candidate.confidence)
        if not np.isfinite(confidence) or confidence < 0.0 or confidence > 1.0:
            rejected["nonfinite"] += 1
            continue
        if box_threshold_override is not None:
            threshold = float(box_threshold_override)
        else:
            threshold = float(
                config.detection.category_box_thresholds.get(
                    candidate.label, config.detection.box_threshold
                )
            )
        if confidence < threshold:
            rejected["below_threshold"] += 1
            continue
        x1, y1, x2, y2 = candidate.bbox_xyxy
        if not all(np.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            rejected["invalid_geometry"] += 1
            continue
        area = float((x2 - x1) * (y2 - y1))
        if area < config.detection.min_bbox_area_px:
            rejected["small_area"] += 1
            continue
        # Huge boxes (table/background/robot arm banners) are rejected using
        # image-area fraction supplied by the caller.
        if image_area_px is not None and area > config.detection.max_bbox_area_fraction * float(
            image_area_px
        ):
            rejected["oversized_bbox"] = rejected.get("oversized_bbox", 0) + 1
            continue
        max_aspect = config.detection.category_max_aspect_ratio.get(candidate.label)
        if max_aspect is not None:
            box_aspect = float((x2 - x1) / max(1e-6, (y2 - y1)))
            if box_aspect > max_aspect:
                rejected["category_aspect_filter"] = rejected.get("category_aspect_filter", 0) + 1
                continue
        if abs(area - float(candidate.bbox_area_px)) > 1e-3:
            candidate = DetectionCandidate(
                **{
                    **candidate.__dict__,
                    "bbox_area_px": area,
                }
            )
        kept.append(candidate)
    return FilterOutput(kept=kept, rejected_counts=rejected)


@dataclass
class SuppressionOutput:
    kept: list[Any]
    events: list[SuppressionEvent] = field(default_factory=list)
    nested_preserved: int = 0
    duplicate_mask_pairs_before: int = 0


def suppress_box_duplicates(
    candidates: list[DetectionCandidate],
    config: PerceptionConfig,
) -> SuppressionOutput:
    ordered = sorted(candidates, key=lambda c: (-c.confidence, c.candidate_id))
    kept: list[DetectionCandidate] = []
    events: list[SuppressionEvent] = []
    nested_preserved = 0
    duplicate_pairs = 0
    for candidate in ordered:
        suppressed = False
        for existing in kept:
            if _is_nested_container_pair(
                candidate.label,
                candidate.bbox_xyxy,
                existing.label,
                existing.bbox_xyxy,
                config,
            ):
                nested_preserved += 1
                continue
            compatible = (
                box_labels_equivalent(candidate.label, existing.label, config)
                if config.duplicates.same_synonym_group_only
                else True
            )
            if not compatible:
                continue
            iou = box_iou(candidate.bbox_xyxy, existing.bbox_xyxy)
            if iou >= config.duplicates.box_iou_threshold:
                duplicate_pairs += 1
                events.append(
                    SuppressionEvent(
                        kept_candidate_id=existing.candidate_id,
                        suppressed_candidate_id=candidate.candidate_id,
                        reason="box_iou_same_category_or_synonym",
                        label=candidate.label,
                        kept_label=existing.label,
                        overlap=iou,
                        stage="box",
                    )
                )
                suppressed = True
                break
        if not suppressed:
            kept.append(candidate)
    return SuppressionOutput(
        kept=kept,
        events=events,
        nested_preserved=nested_preserved,
        duplicate_mask_pairs_before=duplicate_pairs,
    )


def suppress_mask_duplicates(
    entries: list[tuple[DetectionCandidate, MaskRLE | None]],
    config: PerceptionConfig,
) -> SuppressionOutput:
    """Mask-IoU duplicate suppression preserving distinct nested objects."""

    ordered = sorted(entries, key=lambda item: (-item[0].confidence, item[0].candidate_id))
    kept: list[tuple[DetectionCandidate, MaskRLE | None]] = []
    decoded_kept: list[np.ndarray | None] = []
    events: list[SuppressionEvent] = []
    nested_preserved = 0
    duplicate_pairs = 0
    for candidate, mask in ordered:
        mask_array: np.ndarray | None = None
        if mask is not None:
            mask_array = decode_mask(mask)
        suppressed = False
        for index, (existing, existing_mask) in enumerate(kept):
            if _is_nested_container_pair(
                candidate.label,
                candidate.bbox_xyxy,
                existing.label,
                existing.bbox_xyxy,
                config,
            ):
                nested_preserved += 1
                continue
            compatible = (
                labels_equivalent(candidate.label, existing.label, config)
                if config.duplicates.same_synonym_group_only
                else True
            )
            if not compatible:
                continue
            iou = 0.0
            reason = ""
            if mask_array is not None and decoded_kept[index] is not None:
                existing_array = decoded_kept[index]
                assert existing_array is not None
                if mask_array.shape != existing_array.shape:
                    continue
                intersection = int(np.logical_and(mask_array, existing_array).sum())
                if intersection > 0:
                    union = int(np.logical_or(mask_array, existing_array).sum())
                    iou = float(intersection / union) if union > 0 else 0.0
                if iou >= config.duplicates.mask_iou_threshold:
                    reason = "mask_iou_same_category_or_synonym"
            else:
                # Fall back to very high box IoU only when at least one mask is
                # missing and labels/query categories are equivalent.
                if existing_mask is None or mask is None:
                    iou = box_iou(candidate.bbox_xyxy, existing.bbox_xyxy)
                    if iou >= max(
                        config.duplicates.box_iou_threshold, config.duplicates.mask_iou_threshold
                    ):
                        reason = "box_iou_degraded_mask_duplicate"
            if iou <= 0.0 or not reason:
                continue
            duplicate_pairs += 1
            events.append(
                SuppressionEvent(
                    kept_candidate_id=existing.candidate_id,
                    suppressed_candidate_id=candidate.candidate_id,
                    reason=reason,
                    label=candidate.label,
                    kept_label=existing.label,
                    overlap=iou,
                    stage="mask",
                )
            )
            suppressed = True
            break
        if not suppressed:
            kept.append((candidate, mask))
            decoded_kept.append(mask_array)
    return SuppressionOutput(
        kept=kept,
        events=events,
        nested_preserved=nested_preserved,
        duplicate_mask_pairs_before=duplicate_pairs,
    )


def evaluate_query_ambiguity(
    detections: list[Detection2D],
    query_plan: QueryPlan,
    config: PerceptionConfig,
    *,
    mode: str,
) -> list[AmbiguityInfo]:
    if str(mode).upper() != "TARGETED":
        return []
    cfg = config.ambiguity
    results: list[AmbiguityInfo] = []
    for query_index, query in enumerate(query_plan.processed_queries):
        plausible: list[Detection2D] = []
        for detection in detections:
            if detection.query_index is not None:
                matches_query = detection.query_index == query_index
            else:
                matches_query = detection.matched_query == query.original
            if not matches_query:
                continue
            if detection.confidence < max(query.box_threshold, cfg.min_candidate_confidence):
                continue
            if query.requested_color and cfg.color_compatibility_required:
                if detection.color.unknown:
                    if not cfg.unknown_color_compatible:
                        continue
                elif detection.color.label != query.requested_color:
                    continue
            plausible.append(detection)
        if not plausible:
            results.append(
                AmbiguityInfo(
                    query=query.original,
                    ambiguous=False,
                    candidate_detection_ids=(),
                    candidate_scores=(),
                    reason="no_matching_detection",
                    score_margin=None,
                    requested_color=query.requested_color,
                    candidate_categories=(),
                )
            )
            continue
        plausible.sort(key=lambda d: (-d.confidence, d.detection_id))
        scores = [float(d.confidence) for d in plausible]
        categories = tuple(d.label for d in plausible)
        ids = tuple(d.detection_id for d in plausible)
        margin = float(scores[0] - scores[1]) if len(scores) >= 2 else None
        if len(plausible) < cfg.min_candidates:
            results.append(
                AmbiguityInfo(
                    query=query.original,
                    ambiguous=False,
                    candidate_detection_ids=ids,
                    candidate_scores=tuple(scores),
                    reason="single_candidate",
                    score_margin=margin,
                    requested_color=query.requested_color,
                    candidate_categories=categories,
                )
            )
            continue
        multiple_categories = len(set(categories)) > 1
        ambiguous = bool(
            (margin is not None and margin <= cfg.confidence_separation_threshold)
            or (multiple_categories and cfg.require_multiple_categories_flag)
        )
        if ambiguous:
            reasons = []
            if margin is not None and margin <= cfg.confidence_separation_threshold:
                reasons.append(
                    f"confidence_margin={margin:.4f} <= {cfg.confidence_separation_threshold:.4f}"
                )
            if multiple_categories and cfg.require_multiple_categories_flag:
                reasons.append(f"multiple_candidate_categories={','.join(sorted(set(categories)))}")
            reason_text = "; ".join(reasons)
        else:
            reason_text = (
                f"multiple_candidates_clear_score_separation margin={margin:.4f} > "
                f"{cfg.confidence_separation_threshold:.4f}"
                if margin is not None
                else "multiple_candidates"
            )
        results.append(
            AmbiguityInfo(
                query=query.original,
                ambiguous=ambiguous,
                candidate_detection_ids=ids,
                candidate_scores=tuple(scores),
                reason=reason_text,
                score_margin=margin,
                requested_color=query.requested_color,
                candidate_categories=categories,
            )
        )
    return results
