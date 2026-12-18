"""Narrowly scoped classical marked-region detector (RGB-only backend)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .configuration import PerceptionConfig
from .image_utils import validate_rgb_uint8
from .mask_codec import encode_mask
from .types import (
    SOURCE_CLASSICAL_REGION,
    DetectionCandidate,
    MaskRLE,
    QueryPlan,
    validate_bbox_xyxy,
)


@dataclass
class RegionDetection:
    candidate: DetectionCandidate
    mask_rle: MaskRLE
    mask_area_px: int
    notes: dict[str, Any] = field(default_factory=dict)


class RegionDetector:
    """Classical HSV band thresholding + connected components for flat regions.

    This detector is explicitly labeled as a classical region backend and never
    reported as a Grounding DINO detection. It uses camera-derived RGB pixels
    only and does not inspect simulator segmentation, configured coordinates,
    or hidden scene information.
    """

    def __init__(self, config: PerceptionConfig) -> None:
        self.config = config

    def region_queries(self, query_plan: QueryPlan) -> list[tuple[int, Any]]:
        terms = tuple(self.config.region.query_terms)
        matched = []
        for index, query in enumerate(query_plan.processed_queries):
            normalized = query.normalized.lower()
            if query.canonical_category == "marked_region" or any(
                term in normalized for term in terms
            ):
                matched.append((index, query))
        return matched

    def detect(self, rgb_image: np.ndarray, query_plan: QueryPlan) -> list[RegionDetection]:
        import cv2

        image = validate_rgb_uint8(rgb_image)
        queries = self.region_queries(query_plan)
        if not self.config.region.enabled or not queries:
            return []
        height, width = int(image.shape[0]), int(image.shape[1])
        cfg = self.config.region
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hue_deg = hsv[:, :, 0].astype(np.float32) * 2.0
        sat = hsv[:, :, 1].astype(np.float32) / 255.0
        val = hsv[:, :, 2].astype(np.float32) / 255.0
        hue_mask = np.zeros((height, width), dtype=bool)
        for bands in cfg.hue_bands_deg.values():
            for low, high in bands:
                hue_mask |= (hue_deg >= low) & (hue_deg < high)
        raw_mask = (
            hue_mask & (sat >= cfg.saturation_min) & (val >= cfg.value_min) & (val <= cfg.value_max)
        ).astype(np.uint8) * 255
        kernel_size = max(1, int(cfg.morph_kernel))
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(
            cleaned, connectivity=8
        )
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        erosion_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        image_area = float(width * height)
        global_query_indices = {
            q.original: index for index, q in enumerate(query_plan.processed_queries)
        }
        query_index, query = queries[0]
        query_index = global_query_indices.get(query.original, query_index)
        candidates: list[tuple[float, int, dict[str, Any]]] = []
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area < cfg.min_area_px:
                continue
            if (area / image_area) > cfg.max_area_fraction:
                continue
            x = int(stats[label_id, cv2.CC_STAT_LEFT])
            y = int(stats[label_id, cv2.CC_STAT_TOP])
            w = int(stats[label_id, cv2.CC_STAT_WIDTH])
            h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
            if w <= 0 or h <= 0:
                continue
            rectangularity = float(area / float(w * h))
            if not cfg.min_rectangularity <= rectangularity <= cfg.max_rectangularity:
                continue
            aspect = float(w) / float(h)
            if not cfg.aspect_ratio_range[0] <= aspect <= cfg.aspect_ratio_range[1]:
                continue
            component = (labels == label_id).astype(np.uint8)
            contours, _hierarchy = cv2.findContours(
                component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            hull = cv2.convexHull(contour)
            hull_area = float(cv2.contourArea(hull))
            solidity = min(1.0, float(area / hull_area)) if hull_area > 0.0 else 0.0
            if solidity < cfg.min_solidity:
                continue
            interior = cv2.erode(component, erosion_kernel, iterations=1).astype(bool)
            if int(interior.sum()) < 16:
                interior = component.astype(bool)
            edge_density = float((edges[interior] > 0).mean()) if interior.any() else 0.0
            if edge_density > cfg.max_edge_density:
                continue
            try:
                clipped_box, border_truncated, clipped = validate_bbox_xyxy(
                    [float(x), float(y), float(x + w), float(y + h)],
                    width,
                    height,
                    min_side_px=2.0,
                    max_clipped_area_fraction=0.4,
                )
            except ValueError:
                continue
            margin = cfg.border_margin_px
            border_truncated = bool(
                border_truncated
                or x <= margin
                or y <= margin
                or x + w >= width - margin
                or y + h >= height - margin
            )
            mask_bool = component.astype(bool)
            try:
                rle = encode_mask(mask_bool)
            except Exception:  # noqa: BLE001
                continue
            quality_factor = max(0.0, min(1.0, 0.5 * rectangularity + 0.5 * solidity))
            confidence = float(cfg.confidence * quality_factor)
            candidates.append(
                (
                    confidence,
                    -area,
                    {
                        "bbox": clipped_box,
                        "rle": rle,
                        "area": area,
                        "confidence": confidence,
                        "clipped": clipped,
                        "border_truncated": border_truncated,
                        "rectangularity": rectangularity,
                        "solidity": solidity,
                        "edge_density": edge_density,
                        "aspect": aspect,
                    },
                )
            )
        candidates.sort(key=lambda item: (-item[0], item[1]))
        detections: list[RegionDetection] = []
        for counter, (confidence, _neg_area, data) in enumerate(candidates, start=1):
            bbox = data["bbox"]
            flags = ["classical_region_backend"]
            if data["border_truncated"]:
                flags.append("border_truncated")
            if data["clipped"]:
                flags.append("clipped_at_border")
            candidate = DetectionCandidate(
                candidate_id=f"region_{counter:04d}",
                query_index=query_index,
                matched_query=query.original,
                formatted_query=query.formatted_phrase,
                model_text_label="classical_hsv_region",
                label="marked_region",
                confidence=float(confidence),
                bbox_xyxy=bbox,
                bbox_area_px=float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])),
                query_batch_index=-1,
                source=SOURCE_CLASSICAL_REGION,
                border_truncated=bool(data["border_truncated"]),
                flags=tuple(flags),
            )
            detections.append(
                RegionDetection(
                    candidate=candidate,
                    mask_rle=data["rle"],
                    mask_area_px=int(data["area"]),
                    notes={
                        "rectangularity": float(data["rectangularity"]),
                        "solidity": float(data["solidity"]),
                        "edge_density": float(data["edge_density"]),
                        "aspect_ratio": float(data["aspect"]),
                    },
                )
            )
        return detections
