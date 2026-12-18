"""Grounding DINO Tiny open-vocabulary object detector wrapper."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .configuration import PerceptionConfig
from .image_utils import to_pil_rgb, validate_rgb_uint8
from .model_registry import ModelRegistry
from .query_processor import QueryProcessor
from .resource_manager import ResourceManager
from .types import (
    SOURCE_GROUNDING_DINO,
    DetectionCandidate,
    PerceptionError,
    QueryPlan,
    validate_bbox_xyxy,
)


@dataclass
class DetectorOutput:
    candidates: list[DetectionCandidate] = field(default_factory=list)
    timings_s: dict[str, float] = field(default_factory=dict)
    batch_count: int = 0
    raw_model_detection_count: int = 0
    rejected_counts: dict[str, int] = field(default_factory=dict)
    batches: list[dict[str, Any]] = field(default_factory=list)
    model_info: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class Detector:
    """Real pretrained Grounding DINO Tiny inference via Transformers.

    The detector accepts RGB uint8 images, formats language prompts with the
    real tokenizer, enforces token limits through batch construction, and
    validates/clips model boxes back to original image coordinates.
    """

    def __init__(
        self,
        config: PerceptionConfig,
        registry: ModelRegistry,
        resource_manager: ResourceManager,
        query_processor: QueryProcessor | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.resource_manager = resource_manager
        self.query_processor = query_processor or QueryProcessor(config)
        self._tokenizer_attached = False
        self._model_info: dict[str, Any] = {}

    def ensure_tokenizer(self) -> QueryProcessor:
        if not self._tokenizer_attached:
            processor = self.registry.load_detector_tokenizer()
            self.query_processor.attach_tokenizer(processor.tokenizer)
            self._tokenizer_attached = True
        return self.query_processor

    def ensure_loaded(self) -> dict[str, Any]:
        self.ensure_tokenizer()
        loaded = self.resource_manager.get_detector()
        self._model_info = {
            "class": type(loaded["model"]).__name__,
            "processor_class": type(loaded["processor"]).__name__,
            "processor_load_s": float(loaded.get("processor_load_s", 0.0)),
            "model_load_s": float(loaded.get("model_load_s", 0.0)),
            "load_s": float(loaded.get("load_s", 0.0)),
            "torch_version": loaded.get("torch_version"),
            "transformers_version": loaded.get("transformers_version"),
        }
        return loaded

    def detect(
        self,
        rgb_image: np.ndarray,
        query_plan: QueryPlan,
        *,
        cancel_check: Any = None,
    ) -> DetectorOutput:
        import torch

        image = validate_rgb_uint8(rgb_image)
        height, width = int(image.shape[0]), int(image.shape[1])
        output = DetectorOutput()
        if not query_plan.batches:
            raise PerceptionError(
                "INVALID_QUERY", "no query batches available for detection", stage="detecting"
            )
        loaded = self.ensure_loaded()
        processor = loaded["processor"]
        model = loaded["model"]
        device = self.resource_manager.device_info().device
        model.eval()
        pil_image = to_pil_rgb(image)

        t_preprocess = 0.0
        t_inference = 0.0
        t_postprocess = 0.0
        raw_candidates: list[DetectionCandidate] = []
        rejected = {
            "below_query_threshold": 0,
            "invalid_box": 0,
            "small_box": 0,
            "clipped_rejected": 0,
            "max_detections_limit": 0,
        }
        detection_counter = 0
        global_query_indices = {
            query.original: index for index, query in enumerate(query_plan.processed_queries)
        }

        for batch in query_plan.batches:
            if cancel_check is not None and cancel_check():
                from .types import CancelledError

                raise CancelledError("request cancelled during detecting", stage="detecting")
            min_box_threshold = min(q.box_threshold for q in batch.queries)
            min_text_threshold = min(q.text_threshold for q in batch.queries)
            t0 = time.perf_counter()
            try:
                inputs = processor(
                    images=pil_image,
                    text=batch.prompt,
                    return_tensors="pt",
                )
                inputs = {
                    key: (
                        value.to(device)
                        if key == "pixel_values" and hasattr(value, "to")
                        else value
                    )
                    for key, value in inputs.items()
                }
            except Exception as exc:  # noqa: BLE001
                raise PerceptionError(
                    "DETECTOR_PREPROCESS_FAILED",
                    f"Grounding DINO preprocessing failed: {type(exc).__name__}: {exc}",
                    stage="detecting",
                ) from exc
            t_preprocess += time.perf_counter() - t0

            t1 = time.perf_counter()
            try:
                with torch.inference_mode():
                    model_outputs = model(**inputs)
            except Exception as exc:  # noqa: BLE001
                message = f"{type(exc).__name__}: {exc}"
                lowered = message.lower()
                code = (
                    "RESOURCE_EXHAUSTED"
                    if "out of memory" in lowered or "memory" in lowered
                    else "DETECTOR_INFERENCE_FAILED"
                )
                raise PerceptionError(
                    code,
                    f"Grounding DINO inference failed: {message}",
                    stage="detecting",
                ) from exc
            t_inference += time.perf_counter() - t1

            t2 = time.perf_counter()
            try:
                with torch.inference_mode():
                    post = processor.post_process_grounded_object_detection(
                        model_outputs,
                        inputs["input_ids"],
                        threshold=float(min_box_threshold),
                        text_threshold=float(min_text_threshold),
                        target_sizes=[(height, width)],
                    )[0]
                scores = post["scores"].detach().cpu().numpy()
                boxes = post["boxes"].detach().cpu().numpy()
                raw_labels = post.get("text_labels", post.get("labels"))
            except Exception as exc:  # noqa: BLE001
                raise PerceptionError(
                    "DETECTOR_POSTPROCESS_FAILED",
                    f"Grounding DINO post-processing failed: {type(exc).__name__}: {exc}",
                    stage="detecting",
                ) from exc
            t_postprocess += time.perf_counter() - t2

            batch_candidates: list[DetectionCandidate] = []
            model_count = int(len(scores))
            output.raw_model_detection_count += model_count
            batch_detection_limit = int(self.config.detection.max_detections_per_batch)
            for index in range(model_count):
                try:
                    score = float(scores[index])
                except (TypeError, ValueError):
                    rejected["invalid_box"] += 1
                    continue
                if not np.isfinite(score) or score < 0.0 or score > 1.0:
                    rejected["invalid_box"] += 1
                    continue
                box_values = boxes[index]
                if box_values is None or len(box_values) != 4:
                    rejected["invalid_box"] += 1
                    continue
                model_label = ""
                if raw_labels is not None and index < len(raw_labels):
                    model_label = str(raw_labels[index])
                query, exact_match = self.query_processor.match_prediction_to_query(
                    model_label, batch.queries
                )
                if score < float(query.box_threshold):
                    rejected["below_query_threshold"] += 1
                    continue
                try:
                    clipped_box, _border, clipped = validate_bbox_xyxy(
                        [float(v) for v in box_values],
                        width,
                        height,
                        min_side_px=self.config.detection.min_bbox_side_px,
                        max_clipped_area_fraction=self.config.detection.max_clipped_area_fraction,
                    )
                except ValueError:
                    rejected["invalid_box"] += 1
                    continue
                if clipped:
                    rejected["clipped_allowed"] = rejected.get("clipped_allowed", 0) + 1
                bx1, by1, bx2, by2 = clipped_box
                if (bx2 - bx1) < self.config.detection.min_bbox_side_px or (
                    by2 - by1
                ) < self.config.detection.min_bbox_side_px:
                    rejected["small_box"] += 1
                    continue
                area = float((bx2 - bx1) * (by2 - by1))
                if area < self.config.detection.min_bbox_area_px:
                    rejected["small_box"] += 1
                    continue
                margin = self.config.detection.border_margin_px
                border_truncated = bool(
                    clipped
                    or bx1 <= margin
                    or by1 <= margin
                    or bx2 >= width - margin
                    or by2 >= height - margin
                )
                flags: list[str] = []
                if not exact_match:
                    flags.append("query_mapping_inexact")
                if clipped:
                    flags.append("clipped_at_border")
                if border_truncated:
                    flags.append("border_truncated")
                detection_counter += 1
                batch_candidates.append(
                    DetectionCandidate(
                        candidate_id=f"cand_{detection_counter:06d}",
                        query_index=global_query_indices.get(query.original, 0),
                        matched_query=query.original,
                        formatted_query=query.formatted_phrase,
                        model_text_label=model_label,
                        label=query.canonical_category,
                        confidence=score,
                        bbox_xyxy=clipped_box,
                        bbox_area_px=area,
                        query_batch_index=batch.batch_index,
                        source=SOURCE_GROUNDING_DINO,
                        border_truncated=border_truncated,
                        flags=tuple(flags),
                    )
                )
            if len(batch_candidates) > batch_detection_limit:
                batch_candidates.sort(key=lambda c: (-c.confidence, c.candidate_id))
                rejected["max_detections_limit"] += len(batch_candidates) - batch_detection_limit
                batch_candidates = batch_candidates[:batch_detection_limit]
            raw_candidates.extend(batch_candidates)
            output.batches.append(
                {
                    "batch_index": batch.batch_index,
                    "prompt": batch.prompt,
                    "token_count": batch.token_count,
                    "query_count": len(batch.queries),
                    "model_detection_count": model_count,
                    "kept_candidate_count": len(batch_candidates),
                    "box_threshold_used": float(min_box_threshold),
                    "text_threshold_used": float(min_text_threshold),
                }
            )

        # Stable order: confidence descending, query batch, query phrase, box.
        raw_candidates.sort(
            key=lambda c: (
                -c.confidence,
                c.query_batch_index,
                c.candidate_id,
            )
        )
        output.candidates = raw_candidates
        output.batch_count = len(query_plan.batches)
        output.rejected_counts = rejected
        output.timings_s = {
            "detector_preprocess_s": float(t_preprocess),
            "detector_inference_s": float(t_inference),
            "detector_postprocess_s": float(t_postprocess),
        }
        output.model_info = {
            **self.registry.base_metadata()["detector"],
            **self._model_info,
        }
        return output
