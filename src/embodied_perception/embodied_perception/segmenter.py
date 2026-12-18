"""SAM 2.1 Hiera Tiny box-prompted instance segmentation wrapper."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .configuration import PerceptionConfig
from .image_utils import to_pil_rgb, validate_rgb_uint8
from .mask_codec import encode_mask
from .model_registry import ModelRegistry
from .resource_manager import ResourceManager
from .types import (
    DetectionCandidate,
    MaskRLE,
    MaskSegmentationResult,
    PerceptionError,
)


@dataclass
class SegmenterOutput:
    results: dict[str, MaskSegmentationResult] = field(default_factory=dict)
    timings_s: dict[str, float] = field(default_factory=dict)
    boxes_prompted: int = 0
    prompt_batches: int = 0
    model_info: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class Segmenter:
    """Real pretrained SAM 2.1 Hiera Tiny image segmentation via Transformers.

    Uses the single-image ``Sam2Model`` / ``Sam2Processor`` API, caches the
    image embedding once per request, batches box prompts conservatively, and
    validates every returned mask against the source image and prompt box.
    Predicted mask IoU scores are quality estimates, not measured mask IoU.
    """

    def __init__(
        self,
        config: PerceptionConfig,
        registry: ModelRegistry,
        resource_manager: ResourceManager,
    ) -> None:
        self.config = config
        self.registry = registry
        self.resource_manager = resource_manager
        self._model_info: dict[str, Any] = {}

    def ensure_loaded(self) -> dict[str, Any]:
        loaded = self.resource_manager.get_segmenter()
        self._model_info = {
            "class": type(loaded["model"]).__name__,
            "processor_class": type(loaded["processor"]).__name__,
            "processor_load_s": float(loaded.get("processor_load_s", 0.0)),
            "model_load_s": float(loaded.get("model_load_s", 0.0)),
            "load_s": float(loaded.get("load_s", 0.0)),
            "torch_version": loaded.get("torch_version"),
            "transformers_version": loaded.get("transformers_version"),
            "model_type_warning_observed": bool(loaded.get("model_type_warning_observed", False)),
            "compatibility_note": loaded.get("compatibility_note"),
        }
        return loaded

    def segment(
        self,
        rgb_image: np.ndarray,
        candidates: list[DetectionCandidate],
        *,
        cancel_check: Any = None,
    ) -> SegmenterOutput:
        import torch

        image = validate_rgb_uint8(rgb_image)
        height, width = int(image.shape[0]), int(image.shape[1])
        output = SegmenterOutput()
        if not candidates:
            output.timings_s = {
                "segmenter_preprocess_s": 0.0,
                "segmenter_embedding_s": 0.0,
                "segmenter_prompt_inference_s": 0.0,
                "segmenter_mask_postprocess_s": 0.0,
                "mask_encoding_s": 0.0,
            }
            return output
        loaded = self.ensure_loaded()
        processor = loaded["processor"]
        model = loaded["model"]
        model.eval()
        device = self.resource_manager.device_info().device
        pil_image = to_pil_rgb(image)
        boxes = [[float(v) for v in candidate.bbox_xyxy] for candidate in candidates]
        output.boxes_prompted = len(candidates)

        t0 = time.perf_counter()
        try:
            inputs = processor(
                images=pil_image,
                input_boxes=[boxes],
                return_tensors="pt",
            )
        except Exception as exc:  # noqa: BLE001
            raise PerceptionError(
                "SEGMENTER_PREPROCESS_FAILED",
                f"SAM 2.1 preprocessing failed: {type(exc).__name__}: {exc}",
                stage="segmenting",
            ) from exc
        preprocess_s = time.perf_counter() - t0
        pixel_values = inputs["pixel_values"].to(device)
        original_sizes = inputs["original_sizes"]
        scaled_boxes = inputs["input_boxes"].to(device)

        t1 = time.perf_counter()
        try:
            with torch.inference_mode():
                image_embeddings = model.get_image_embeddings(pixel_values)
        except Exception as exc:  # noqa: BLE001
            message = f"{type(exc).__name__}: {exc}"
            code = (
                "RESOURCE_EXHAUSTED"
                if "out of memory" in message.lower()
                else "SEGMENTER_INFERENCE_FAILED"
            )
            raise PerceptionError(
                code,
                f"SAM 2.1 image embedding failed: {message}",
                stage="segmenting",
            ) from exc
        embedding_s = time.perf_counter() - t1

        t_prompt = 0.0
        t_post = 0.0
        t_encode = 0.0
        batch_size = int(self.config.segmentation.max_boxes_per_prompt_batch)
        for start in range(0, len(candidates), batch_size):
            if cancel_check is not None and cancel_check():
                from .types import CancelledError

                raise CancelledError("request cancelled during segmenting", stage="segmenting")
            end = min(len(candidates), start + batch_size)
            chunk_candidates = candidates[start:end]
            chunk_boxes = scaled_boxes[:, start:end, :]
            output.prompt_batches += 1
            t2 = time.perf_counter()
            try:
                with torch.inference_mode():
                    sam_outputs = model(
                        image_embeddings=image_embeddings,
                        input_boxes=chunk_boxes,
                        multimask_output=True,
                    )
            except Exception as exc:  # noqa: BLE001
                message = f"{type(exc).__name__}: {exc}"
                code = (
                    "RESOURCE_EXHAUSTED"
                    if "out of memory" in message.lower()
                    else "SEGMENTER_INFERENCE_FAILED"
                )
                for candidate in chunk_candidates:
                    output.results[candidate.candidate_id] = MaskSegmentationResult(
                        candidate_id=candidate.candidate_id,
                        mask_rle=None,
                        mask_quality=None,
                        mask_area_px=0,
                        selected_multimask_index=None,
                        failure_reason=f"INFERENCE_FAILED: {message}",
                    )
                output.warnings.append(f"SAM prompt chunk failed: {code}: {message}")
                t_prompt += time.perf_counter() - t2
                continue
            t_prompt += time.perf_counter() - t2

            t3 = time.perf_counter()
            try:
                predicted_iou = sam_outputs.iou_scores.detach().cpu().numpy()
                if predicted_iou.ndim == 3:
                    predicted_iou = predicted_iou[0]
                processed_masks = processor.post_process_masks(
                    sam_outputs.pred_masks,
                    original_sizes,
                )
                if isinstance(processed_masks, (list, tuple)):
                    masks_tensor = processed_masks[0]
                else:
                    masks_tensor = processed_masks
                masks_np = masks_tensor.detach().cpu().numpy()
                if masks_np.ndim != 4:
                    raise ValueError(f"unexpected SAM mask shape {masks_np.shape}")
                if masks_np.shape[0] != len(chunk_candidates):
                    raise ValueError(
                        f"SAM returned {masks_np.shape[0]} masks for {len(chunk_candidates)} boxes"
                    )
                if masks_np.shape[2] != height or masks_np.shape[3] != width:
                    raise ValueError(
                        f"SAM mask spatial shape {masks_np.shape[2:]} != image {(height, width)}"
                    )
            except Exception as exc:  # noqa: BLE001
                message = f"{type(exc).__name__}: {exc}"
                for candidate in chunk_candidates:
                    output.results[candidate.candidate_id] = MaskSegmentationResult(
                        candidate_id=candidate.candidate_id,
                        mask_rle=None,
                        mask_quality=None,
                        mask_area_px=0,
                        selected_multimask_index=None,
                        failure_reason=f"MASK_POSTPROCESS_FAILED: {message}",
                    )
                output.warnings.append(f"SAM mask postprocessing failed: {message}")
                t_post += time.perf_counter() - t3
                continue
            t_post += time.perf_counter() - t3

            for local_index, candidate in enumerate(chunk_candidates):
                t4 = time.perf_counter()
                scores = np.asarray(predicted_iou[local_index], dtype=float).reshape(-1)
                if scores.size == 0 or not np.isfinite(scores).all():
                    output.results[candidate.candidate_id] = MaskSegmentationResult(
                        candidate_id=candidate.candidate_id,
                        mask_rle=None,
                        mask_quality=None,
                        mask_area_px=0,
                        selected_multimask_index=None,
                        failure_reason="INVALID_MASK_SCORE",
                    )
                    t_encode += time.perf_counter() - t4
                    continue
                best_index = int(np.argmax(scores))
                mask = np.asarray(masks_np[local_index, best_index], dtype=bool)
                quality = float(scores[best_index])
                mask_area = int(mask.sum())
                failure: str | None = None
                if mask.shape != (height, width):
                    failure = "INVALID_MASK_SHAPE"
                elif mask_area <= 0:
                    failure = "EMPTY_MASK"
                elif mask_area < self.config.segmentation.min_mask_area_px:
                    failure = "MASK_TOO_SMALL"
                elif (
                    mask_area / float(width * height)
                ) > self.config.segmentation.max_mask_area_fraction:
                    failure = "MASK_TOO_LARGE"
                elif (
                    not np.isfinite(quality) or quality < self.config.segmentation.min_mask_quality
                ):
                    failure = "LOW_MASK_QUALITY"
                expanded_fraction = self._inside_box_fraction(
                    mask,
                    candidate.bbox_xyxy,
                    expansion_px=self.config.segmentation.box_expansion_px,
                )
                if (
                    failure is None
                    and expanded_fraction < self.config.segmentation.min_mask_inside_box_fraction
                ):
                    failure = "MASK_MISALIGNED_WITH_BOX"
                if failure is not None:
                    output.results[candidate.candidate_id] = MaskSegmentationResult(
                        candidate_id=candidate.candidate_id,
                        mask_rle=None,
                        mask_quality=quality,
                        mask_area_px=mask_area,
                        selected_multimask_index=best_index,
                        multimask_scores=tuple(float(v) for v in scores),
                        inside_box_fraction=float(expanded_fraction),
                        failure_reason=failure,
                        warnings=(f"mask rejected: {failure}",),
                    )
                    t_encode += time.perf_counter() - t4
                    continue
                rle: MaskRLE = encode_mask(mask)
                output.results[candidate.candidate_id] = MaskSegmentationResult(
                    candidate_id=candidate.candidate_id,
                    mask_rle=rle,
                    mask_quality=quality,
                    mask_area_px=mask_area,
                    selected_multimask_index=best_index,
                    multimask_scores=tuple(float(v) for v in scores),
                    inside_box_fraction=float(expanded_fraction),
                    failure_reason=None,
                )
                t_encode += time.perf_counter() - t4

        output.timings_s = {
            "segmenter_preprocess_s": float(preprocess_s),
            "segmenter_embedding_s": float(embedding_s),
            "segmenter_prompt_inference_s": float(t_prompt),
            "segmenter_mask_postprocess_s": float(t_post),
            "mask_encoding_s": float(t_encode),
        }
        output.model_info = {
            **self.registry.base_metadata()["segmenter"],
            **self._model_info,
        }
        return output

    @staticmethod
    def _inside_box_fraction(
        mask: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
        *,
        expansion_px: float,
    ) -> float:
        height, width = mask.shape
        x1, y1, x2, y2 = bbox_xyxy
        left = max(0, int(np.floor(x1 - expansion_px)))
        top = max(0, int(np.floor(y1 - expansion_px)))
        right = min(width, int(np.ceil(x2 + expansion_px)) + 1)
        bottom = min(height, int(np.ceil(y2 + expansion_px)) + 1)
        area = int(mask.sum())
        if area <= 0:
            return 0.0
        inside = int(mask[top:bottom, left:right].sum())
        return float(inside / area)
