"""Typed data model for open-vocabulary 2D perception.

Bounding-box convention
-----------------------
All bounding boxes use the documented ``xyxy`` representation in original source
image pixel coordinates:

* Origin is the top-left corner of the image; pixel centers are at integer
  ``(u, v)`` coordinates (``u`` increases right, ``v`` increases down).
* Coordinates are continuous pixel-edge coordinates where a pixel column ``u``
  covers ``[u - 0.5, u + 0.5)`` in image coordinates. For practical clipping and
  area calculations boxes are treated as half-open intervals ``[x_min, x_max)``
  and ``[y_min, y_max)`` clipped to ``[0, width]`` x ``[0, height]``.
* A valid box is finite, has positive width/height, and lies inside the image
  after clipping. Non-finite or degenerate boxes are rejected.
* Box area is ``(x_max - x_min) * (y_max - y_min)`` in square pixels.

Supported RGB images are uint8 arrays of shape ``(height, width, 3)`` in RGB
channel order. Perception never reorders RGB to BGR.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

COMPLETION_SUCCESS = "SUCCESS"
COMPLETION_EMPTY = "EMPTY"
COMPLETION_PARTIAL = "PARTIAL"
COMPLETION_FAILED = "FAILED"
COMPLETION_TIMEOUT = "TIMEOUT"
COMPLETION_CANCELLED = "CANCELLED"
COMPLETION_STALE_OBSERVATION = "STALE_OBSERVATION"

VALID_COMPLETION_STATUSES = (
    COMPLETION_SUCCESS,
    COMPLETION_EMPTY,
    COMPLETION_PARTIAL,
    COMPLETION_FAILED,
    COMPLETION_TIMEOUT,
    COMPLETION_CANCELLED,
    COMPLETION_STALE_OBSERVATION,
)

MODE_INVENTORY = "INVENTORY"
MODE_TARGETED = "TARGETED"
VALID_MODES = (MODE_INVENTORY, MODE_TARGETED)

SOURCE_GROUNDING_DINO = "grounding_dino"
SOURCE_GROUNDING_DINO_BOX_ONLY = "grounding_dino_box_only"
SOURCE_CLASSICAL_REGION = "classical_region"

MASK_RLE_ENCODING = "rle_row_major_bg_first"


class PerceptionError(Exception):
    """Structured perception failure with a stable machine-readable code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        stage: str = "unknown",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = str(code)
        self.message = str(message)
        self.stage = str(stage)
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "stage": self.stage,
            "details": self.details,
        }


class CancelledError(PerceptionError):
    """Raised when a request is cancelled during cooperative stage checks."""

    def __init__(self, message: str = "request cancelled", *, stage: str = "unknown") -> None:
        super().__init__("CANCELLED", message, stage=stage)


@dataclass(frozen=True)
class MaskRLE:
    """Lossless run-length encoding of a binary instance mask.

    Flattening order is C/row-major over ``(height, width)``. Runs alternate
    starting with background (0): even indices are background counts, odd
    indices are foreground counts. An empty mask (or any all-background mask) is
    canonically encoded with ``counts == ()``. An all-foreground mask is
    ``counts == (0, width * height)``. Zero-length runs are rejected except the
    leading zero of an all-foreground/first-pixel-foreground mask.
    """

    width: int
    height: int
    counts: tuple[int, ...] = ()

    @property
    def pixel_count(self) -> int:
        return int(self.width) * int(self.height)

    @property
    def foreground_pixels(self) -> int:
        return int(sum(self.counts[1::2]))

    @property
    def area_fraction(self) -> float:
        total = self.pixel_count
        return float(self.foreground_pixels / total) if total > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "encoding": MASK_RLE_ENCODING,
            "width": int(self.width),
            "height": int(self.height),
            "counts": [int(v) for v in self.counts],
            "foreground_pixels": self.foreground_pixels,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MaskRLE:
        if payload.get("encoding", MASK_RLE_ENCODING) != MASK_RLE_ENCODING:
            raise ValueError(f"unsupported mask encoding {payload.get('encoding')!r}")
        counts = payload.get("counts", [])
        if not isinstance(counts, (list, tuple)):
            raise ValueError("mask counts must be a list")
        return cls(
            width=int(payload["width"]),
            height=int(payload["height"]),
            counts=tuple(int(v) for v in counts),
        )


@dataclass(frozen=True)
class ColorEstimate:
    label: str = "unknown"
    confidence: float = 0.0
    unknown: bool = True
    ambiguous: bool = False
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": float(self.confidence),
            "unknown": bool(self.unknown),
            "ambiguous": bool(self.ambiguous),
            "stats": dict(self.stats),
        }


@dataclass(frozen=True)
class AmbiguityInfo:
    query: str
    ambiguous: bool
    candidate_detection_ids: tuple[str, ...] = ()
    candidate_scores: tuple[float, ...] = ()
    reason: str = ""
    score_margin: float | None = None
    requested_color: str | None = None
    candidate_categories: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "ambiguous": bool(self.ambiguous),
            "candidate_detection_ids": list(self.candidate_detection_ids),
            "candidate_scores": [float(v) for v in self.candidate_scores],
            "reason": self.reason,
            "score_margin": (None if self.score_margin is None else float(self.score_margin)),
            "requested_color": self.requested_color,
            "candidate_categories": list(self.candidate_categories),
        }


@dataclass(frozen=True)
class ProcessedQuery:
    original: str
    normalized: str
    canonical_category: str
    formatted_phrase: str
    token_count: int
    batch_index: int
    requested_color: str | None = None
    box_threshold: float = 0.25
    text_threshold: float = 0.25
    is_classical_region: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "original": self.original,
            "normalized": self.normalized,
            "canonical_category": self.canonical_category,
            "formatted_phrase": self.formatted_phrase,
            "token_count": int(self.token_count),
            "batch_index": int(self.batch_index),
            "requested_color": self.requested_color,
            "box_threshold": float(self.box_threshold),
            "text_threshold": float(self.text_threshold),
            "is_classical_region": bool(self.is_classical_region),
        }


@dataclass(frozen=True)
class QueryBatch:
    batch_index: int
    queries: tuple[ProcessedQuery, ...]
    prompt: str
    token_count: int


@dataclass(frozen=True)
class QueryPlan:
    requested_queries: tuple[str, ...]
    processed_queries: tuple[ProcessedQuery, ...]
    batches: tuple[QueryBatch, ...]
    duplicate_queries_removed: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_queries": list(self.requested_queries),
            "processed_queries": [q.to_dict() for q in self.processed_queries],
            "batches": [
                {
                    "batch_index": batch.batch_index,
                    "prompt": batch.prompt,
                    "token_count": int(batch.token_count),
                    "queries": [q.original for q in batch.queries],
                }
                for batch in self.batches
            ],
            "duplicate_queries_removed": list(self.duplicate_queries_removed),
        }


@dataclass(frozen=True)
class DetectionCandidate:
    """Raw detector candidate before segmentation and suppression."""

    candidate_id: str
    query_index: int
    matched_query: str
    formatted_query: str
    model_text_label: str
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    bbox_area_px: float
    query_batch_index: int
    source: str = SOURCE_GROUNDING_DINO
    border_truncated: bool = False
    flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "query_index": int(self.query_index),
            "matched_query": self.matched_query,
            "formatted_query": self.formatted_query,
            "model_text_label": self.model_text_label,
            "label": self.label,
            "confidence": float(self.confidence),
            "bbox_xyxy": [float(v) for v in self.bbox_xyxy],
            "bbox_area_px": float(self.bbox_area_px),
            "query_batch_index": int(self.query_batch_index),
            "source": self.source,
            "border_truncated": bool(self.border_truncated),
            "flags": list(self.flags),
        }


@dataclass(frozen=True)
class MaskSegmentationResult:
    candidate_id: str
    mask_rle: MaskRLE | None
    mask_quality: float | None
    mask_area_px: int
    selected_multimask_index: int | None
    multimask_scores: tuple[float, ...] = ()
    inside_box_fraction: float | None = None
    failure_reason: str | None = None
    warnings: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return self.mask_rle is not None and self.failure_reason is None


@dataclass(frozen=True)
class SuppressionEvent:
    kept_candidate_id: str
    suppressed_candidate_id: str
    reason: str
    label: str
    kept_label: str
    overlap: float
    stage: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kept_candidate_id": self.kept_candidate_id,
            "suppressed_candidate_id": self.suppressed_candidate_id,
            "reason": self.reason,
            "label": self.label,
            "kept_label": self.kept_label,
            "overlap": float(self.overlap),
            "stage": self.stage,
        }


@dataclass(frozen=True)
class Detection2D:
    """Frame-local 2D detection with optional verified instance mask.

    Detection identifiers are frame-local labels for one result and are never
    persistent object identities.
    """

    detection_id: str
    label: str
    matched_query: str
    model_text_label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    bbox_area_px: float
    mask: MaskRLE | None
    mask_quality: float | None
    mask_area_px: int
    mask_area_fraction: float
    color: ColorEstimate
    flags: tuple[str, ...] = ()
    border_truncated: bool = False
    ambiguity: AmbiguityInfo | None = None
    source: str = SOURCE_GROUNDING_DINO
    source_observation_id: str = ""
    segmentation_failure: str | None = None
    query_index: int | None = None

    @property
    def mask_verified(self) -> bool:
        return self.mask is not None and self.segmentation_failure is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "detection_id": self.detection_id,
            "label": self.label,
            "matched_query": self.matched_query,
            "model_text_label": self.model_text_label,
            "confidence": float(self.confidence),
            "bbox_xyxy": [float(v) for v in self.bbox_xyxy],
            "bbox_area_px": float(self.bbox_area_px),
            "mask": None if self.mask is None else self.mask.to_dict(),
            "mask_valid": self.mask_verified,
            "mask_quality": None if self.mask_quality is None else float(self.mask_quality),
            "mask_area_px": int(self.mask_area_px),
            "mask_area_fraction": float(self.mask_area_fraction),
            "color": self.color.to_dict(),
            "flags": list(self.flags),
            "border_truncated": bool(self.border_truncated),
            "ambiguity": None if self.ambiguity is None else self.ambiguity.to_dict(),
            "source": self.source,
            "source_observation_id": self.source_observation_id,
            "segmentation_failure": self.segmentation_failure,
            "query_index": self.query_index,
        }


@dataclass(frozen=True)
class ObservationInfo:
    """Immutable metadata identifying one synchronized RGB-D observation."""

    observation_id: str
    stamp_sim_s: float
    frame_id: str
    optical_frame_id: str
    width: int
    height: int
    reset_generation: int
    received_wall_s: float
    color_camera_info: dict[str, Any] = field(default_factory=dict)
    depth_camera_info: dict[str, Any] = field(default_factory=dict)
    depth_valid_pixels: int = 0
    depth_invalid_pixels: int = 0
    depth_min_m: float = 0.0
    depth_max_m: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "stamp_sim_s": float(self.stamp_sim_s),
            "frame_id": self.frame_id,
            "optical_frame_id": self.optical_frame_id,
            "width": int(self.width),
            "height": int(self.height),
            "reset_generation": int(self.reset_generation),
            "received_wall_s": float(self.received_wall_s),
            "camera_info": {
                "color": dict(self.color_camera_info),
                "depth": dict(self.depth_camera_info),
            },
            "depth_stats": {
                "valid_pixels": int(self.depth_valid_pixels),
                "invalid_pixels": int(self.depth_invalid_pixels),
                "min_depth_m": float(self.depth_min_m),
                "max_depth_m": float(self.depth_max_m),
            },
        }


@dataclass(frozen=True)
class PipelineOptions:
    mode: str = MODE_INVENTORY
    instruction: str = ""
    request_id: str = ""
    box_threshold_override: float | None = None
    text_threshold_override: float | None = None
    resource_profile: str = "cpu_only"
    return_debug_image: bool = False
    observation: ObservationInfo | None = None
    include_raw_candidates: bool = True
    observation_age_at_start_s: float | None = None
    current_sim_time_s: float | None = None
    current_reset_generation: int | None = None


@dataclass
class PerceptionResult:
    request_id: str
    source_observation_id: str
    stamp_sim_s: float
    frame_id: str
    image_width: int
    image_height: int
    reset_generation: int
    requested_queries: list[str]
    processed_queries: list[dict[str, Any]]
    query_batches: list[dict[str, Any]]
    model_info: dict[str, Any]
    detections: list[Detection2D]
    stage_timings_s: dict[str, float]
    resource_profile: str
    device: dict[str, Any]
    completion_status: str
    success: bool
    failure_code: str | None = None
    failure_message: str | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    ambiguity_infos: list[AmbiguityInfo] = field(default_factory=list)
    raw_candidate_count: int = 0
    thresholded_candidate_count: int = 0
    suppressed_count: int = 0
    raw_candidates: list[dict[str, Any]] = field(default_factory=list)
    suppression_events: list[dict[str, Any]] = field(default_factory=list)
    segmentation_failures: list[dict[str, Any]] = field(default_factory=list)
    pipeline_stats: dict[str, Any] = field(default_factory=dict)
    observation: dict[str, Any] = field(default_factory=dict)
    observation_age_at_start_s: float | None = None
    observation_age_at_result_s: float | None = None
    inference_duration_s: float | None = None
    scene_freshness: str = "UNKNOWN"

    def to_dict(self, *, include_raw: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "request_id": self.request_id,
            "source_observation_id": self.source_observation_id,
            "stamp_sim_s": float(self.stamp_sim_s),
            "frame_id": self.frame_id,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "reset_generation": int(self.reset_generation),
            "requested_queries": list(self.requested_queries),
            "processed_queries": list(self.processed_queries),
            "query_batches": list(self.query_batches),
            "model_info": dict(self.model_info),
            "detections": [d.to_dict() for d in self.detections],
            "stage_timings_s": {str(k): float(v) for k, v in sorted(self.stage_timings_s.items())},
            "resource_profile": self.resource_profile,
            "device": dict(self.device),
            "completion_status": self.completion_status,
            "success": bool(self.success),
            "failure_code": self.failure_code,
            "failure_message": self.failure_message,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "ambiguity_infos": [a.to_dict() for a in self.ambiguity_infos],
            "raw_candidate_count": int(self.raw_candidate_count),
            "thresholded_candidate_count": int(self.thresholded_candidate_count),
            "suppressed_count": int(self.suppressed_count),
            "suppression_events": list(self.suppression_events),
            "segmentation_failures": list(self.segmentation_failures),
            "pipeline_stats": dict(self.pipeline_stats),
            "observation": dict(self.observation),
            "observation_age_at_start_s": self.observation_age_at_start_s,
            "observation_age_at_result_s": self.observation_age_at_result_s,
            "inference_duration_s": self.inference_duration_s,
            "scene_freshness": self.scene_freshness,
        }
        if include_raw:
            payload["raw_candidates"] = list(self.raw_candidates)
        return payload


def validate_bbox_xyxy(
    bbox: tuple[float, float, float, float] | list[float],
    width: int,
    height: int,
    *,
    min_side_px: float = 1.0,
    max_clipped_area_fraction: float = 0.5,
) -> tuple[tuple[float, float, float, float], bool, bool]:
    """Validate, clip, and report bounding-box border truncation.

    Returns ``(clipped_bbox, border_truncated, was_clipped)`` or raises
    ``ValueError`` for non-finite/degenerate boxes.
    """

    if len(bbox) != 4:
        raise ValueError("bbox must have four coordinates")
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError("bbox coordinates must be finite")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must satisfy x_max > x_min and y_max > y_min")
    image_w = int(width)
    image_h = int(height)
    if image_w <= 0 or image_h <= 0:
        raise ValueError("image dimensions must be positive")
    original_area = (x2 - x1) * (y2 - y1)
    cx1 = min(max(x1, 0.0), float(image_w))
    cy1 = min(max(y1, 0.0), float(image_h))
    cx2 = min(max(x2, 0.0), float(image_w))
    cy2 = min(max(y2, 0.0), float(image_h))
    clipped = (cx1 != x1) or (cy1 != y1) or (cx2 != x2) or (cy2 != y2)
    if cx2 - cx1 < min_side_px or cy2 - cy1 < min_side_px:
        raise ValueError("bbox is degenerate or outside image bounds")
    clipped_area = (cx2 - cx1) * (cy2 - cy1)
    if original_area <= 0.0 or (clipped_area / original_area) < max_clipped_area_fraction:
        raise ValueError("bbox is mostly outside image bounds")
    border_truncated = bool(
        clipped or x1 <= 1.0 or y1 <= 1.0 or x2 >= image_w - 1.0 or y2 >= image_h - 1.0
    )
    return (cx1, cy1, cx2, cy2), border_truncated, bool(clipped)


def mask_to_numpy(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    array = np.asarray(mask, dtype=bool)
    if array.shape != (int(height), int(width)):
        raise ValueError(
            f"mask shape {array.shape} does not match expected {(int(height), int(width))}"
        )
    return array
