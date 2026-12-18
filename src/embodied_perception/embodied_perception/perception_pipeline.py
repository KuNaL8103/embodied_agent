"""ROS-free complete open-vocabulary perception pipeline."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from .color_classifier import ColorClassifier
from .configuration import PerceptionConfig
from .detector import Detector, DetectorOutput
from .image_utils import validate_rgb_uint8
from .mask_codec import decode_mask
from .model_registry import ModelRegistry
from .postprocessing import (
    evaluate_query_ambiguity,
    filter_candidates,
    suppress_box_duplicates,
    suppress_mask_duplicates,
)
from .region_detector import RegionDetection, RegionDetector
from .resource_manager import ResourceManager
from .segmenter import Segmenter, SegmenterOutput
from .types import (
    COMPLETION_CANCELLED,
    COMPLETION_EMPTY,
    COMPLETION_FAILED,
    COMPLETION_PARTIAL,
    COMPLETION_SUCCESS,
    MODE_TARGETED,
    SOURCE_GROUNDING_DINO,
    SOURCE_GROUNDING_DINO_BOX_ONLY,
    CancelledError,
    ColorEstimate,
    Detection2D,
    DetectionCandidate,
    PerceptionError,
    PerceptionResult,
    PipelineOptions,
)

ProgressCallback = Callable[[str], None]
CancelCheck = Callable[[], bool]


class PerceptionPipeline:
    """Runs detection, segmentation, filtering, color, ambiguity, and encoding.

    The pipeline is ROS-independent and uses only camera-derived RGB input and
    configured model/query assets. Privileged simulator state is never imported
    or consulted by this module.
    """

    def __init__(
        self,
        config: PerceptionConfig,
        *,
        registry: ModelRegistry | None = None,
        resource_manager: ResourceManager | None = None,
        model_root: Any = None,
        config_dir: Any = None,
        profile_name: str | None = None,
        detector: Detector | None = None,
        segmenter: Segmenter | None = None,
        color_classifier: ColorClassifier | None = None,
        region_detector: RegionDetector | None = None,
    ) -> None:
        self.config = config
        self.registry = registry or ModelRegistry(
            config, model_root=model_root, config_dir=config_dir
        )
        self.resource_manager = resource_manager or ResourceManager(
            config,
            self.registry,
            profile_name=profile_name,
            config_dir=config_dir,
        )
        self.detector = detector or Detector(config, self.registry, self.resource_manager)
        self.segmenter = segmenter or Segmenter(config, self.registry, self.resource_manager)
        self.color_classifier = color_classifier or ColorClassifier(config)
        self.region_detector = region_detector or RegionDetector(config)

    # --------------------------------------------------------------- helpers
    def _emit(self, callback: ProgressCallback | None, phase: str) -> None:
        if callback is not None:
            try:
                callback(str(phase))
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _check_cancel(cancel_check: CancelCheck | None, stage: str) -> None:
        if cancel_check is not None and cancel_check():
            raise CancelledError(f"request cancelled during {stage}", stage=stage)

    def _add_timing(self, timings: dict[str, float], key: str, elapsed: float) -> None:
        timings[key] = float(timings.get(key, 0.0) + max(0.0, float(elapsed)))

    def _base_result(
        self,
        *,
        request_id: str,
        options: PipelineOptions,
        rgb_shape: tuple[int, ...] | None,
        stage_timings: dict[str, float],
        model_info: dict[str, Any],
        started_wall: float,
    ) -> PerceptionResult:
        observation = options.observation
        width = int(observation.width) if observation is not None else 0
        height = int(observation.height) if observation is not None else 0
        if (width <= 0 or height <= 0) and rgb_shape is not None:
            height = int(rgb_shape[0])
            width = int(rgb_shape[1])
        device = self.resource_manager.device_info().to_dict()
        return PerceptionResult(
            request_id=request_id,
            source_observation_id=(observation.observation_id if observation is not None else ""),
            stamp_sim_s=float(observation.stamp_sim_s) if observation is not None else 0.0,
            frame_id=observation.frame_id if observation is not None else "",
            image_width=width,
            image_height=height,
            reset_generation=(int(observation.reset_generation) if observation is not None else 0),
            requested_queries=[],
            processed_queries=[],
            query_batches=[],
            model_info=model_info,
            detections=[],
            stage_timings_s=dict(stage_timings),
            resource_profile=self.resource_manager.profile.profile,
            device=device,
            completion_status=COMPLETION_FAILED,
            success=False,
            observation={} if observation is None else observation.to_dict(),
            observation_age_at_start_s=options.observation_age_at_start_s,
            inference_duration_s=float(time.perf_counter() - started_wall),
        )

    # ------------------------------------------------------------------ run
    def run(
        self,
        rgb_image: np.ndarray,
        queries: list[str] | None = None,
        options: PipelineOptions | None = None,
        *,
        progress_callback: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> PerceptionResult:
        options = options or PipelineOptions()
        request_id = options.request_id or f"req-{uuid.uuid4().hex[:12]}"
        options = replace(options, request_id=request_id)
        started = time.perf_counter()
        timings: dict[str, float] = {}
        model_info: dict[str, Any] = {"detector": {}, "segmenter": {}, "registry": {}}
        warnings: list[str] = []
        errors: list[dict[str, Any]] = []
        image_shape: tuple[int, ...] | None = None
        requested_queries = list(queries or [])
        result: PerceptionResult | None = None
        try:
            self._check_cancel(cancel_check, "request_validation")
            if str(options.mode).upper() not in ("INVENTORY", "TARGETED"):
                raise PerceptionError(
                    "INVALID_MODE",
                    f"unsupported perception mode {options.mode!r}",
                    stage="request_validation",
                )
            for name, value in (
                ("box_threshold_override", options.box_threshold_override),
                ("text_threshold_override", options.text_threshold_override),
            ):
                if value is not None and (
                    not np.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0
                ):
                    raise PerceptionError(
                        "INVALID_THRESHOLD",
                        f"{name} must be finite and in [0, 1], got {value!r}",
                        stage="request_validation",
                    )
            if options.resource_profile and options.resource_profile not in (
                self.config.default_profile,
                self.resource_manager.profile.profile,
            ):
                raise PerceptionError(
                    "UNSUPPORTED_RESOURCE_PROFILE",
                    f"worker resource profile is {self.resource_manager.profile.profile!r}, "
                    f"requested {options.resource_profile!r}",
                    stage="request_validation",
                )
            t0 = time.perf_counter()
            image = validate_rgb_uint8(rgb_image)
            image_shape = image.shape
            self._add_timing(timings, "image_validation_s", time.perf_counter() - t0)
            self._check_cancel(cancel_check, "query_processing")
            t0 = time.perf_counter()
            self._emit(progress_callback, "LOADING_DETECTOR")
            query_processor = self.detector.ensure_tokenizer()
            self._add_timing(timings, "tokenizer_load_s", time.perf_counter() - t0)
            query_processor = self.detector.query_processor
            t1 = time.perf_counter()
            query_plan = query_processor.process(
                mode=options.mode,
                queries=queries,
                box_threshold_override=options.box_threshold_override,
                text_threshold_override=options.text_threshold_override,
            )
            self._add_timing(timings, "query_processing_s", time.perf_counter() - t1)
            result = self._base_result(
                request_id=request_id,
                options=options,
                rgb_shape=image_shape,
                stage_timings=timings,
                model_info=model_info,
                started_wall=started,
            )
            result.requested_queries = list(query_plan.requested_queries)
            result.processed_queries = [q.to_dict() for q in query_plan.processed_queries]
            result.query_batches = [
                {
                    "batch_index": batch.batch_index,
                    "prompt": batch.prompt,
                    "token_count": batch.token_count,
                    "queries": [q.original for q in batch.queries],
                }
                for batch in query_plan.batches
            ]
            if query_plan.duplicate_queries_removed:
                warnings.append(
                    "duplicate queries removed: " + ", ".join(query_plan.duplicate_queries_removed)
                )
            base_metadata = self.registry.base_metadata()
            model_info["registry"] = {
                "model_root": base_metadata["model_root"],
                "local_files_only": base_metadata["local_files_only"],
                "trust_remote_code": base_metadata["trust_remote_code"],
                "torch_version": base_metadata["torch_version"],
                "transformers_version": base_metadata["transformers_version"],
            }
            model_info["detector"] = dict(base_metadata["detector"])
            model_info["segmenter"] = dict(base_metadata["segmenter"])

            # Detector loading/inference (skipped only when the request contains
            # no detector-eligible queries, e.g. a region-only query routed to
            # the explicitly labeled classical region backend).
            detector_output = DetectorOutput()
            if query_plan.batches:
                self._check_cancel(cancel_check, "detector_load")
                t0 = time.perf_counter()
                self.detector.ensure_loaded()
                self._add_timing(timings, "detector_load_s", time.perf_counter() - t0)
                self._emit(progress_callback, "DETECTING")
                self._check_cancel(cancel_check, "detecting")
                t0 = time.perf_counter()
                detector_output = self.detector.detect(image, query_plan, cancel_check=cancel_check)
                total_detect = time.perf_counter() - t0
                for key, value in detector_output.timings_s.items():
                    self._add_timing(timings, key, value)
                accounted = sum(detector_output.timings_s.values())
                if total_detect > accounted:
                    self._add_timing(timings, "detector_overhead_s", total_detect - accounted)
                if detector_output.model_info:
                    model_info["detector"].update(detector_output.model_info)
                result.model_info = dict(model_info)
                warnings.extend(detector_output.warnings)
                self._add_timing(timings, "detector_total_s", total_detect)
            else:
                self._add_timing(timings, "detector_load_s", 0.0)
                self._add_timing(timings, "detector_total_s", 0.0)
            self._check_cancel(cancel_check, "post_detection")

            # Classical marked-region backend (explicitly labeled source).
            region_masks: dict[str, RegionDetection] = {}
            region_candidates: list[DetectionCandidate] = []
            region_queries = self.region_detector.region_queries(query_plan)
            if self.config.region.enabled and region_queries:
                t0 = time.perf_counter()
                region_detections = self.region_detector.detect(image, query_plan)
                self._add_timing(timings, "region_detection_s", time.perf_counter() - t0)
                for detection in region_detections:
                    region_masks[detection.candidate.candidate_id] = detection
                    region_candidates.append(detection.candidate)
            else:
                self._add_timing(timings, "region_detection_s", 0.0)

            combined_candidates = list(detector_output.candidates) + region_candidates
            raw_candidate_count = len(combined_candidates)
            result.raw_candidate_count = raw_candidate_count
            result.raw_candidates = (
                [c.to_dict() for c in combined_candidates] if options.include_raw_candidates else []
            )
            result.pipeline_stats = {
                "detector_raw_model_detection_count": int(
                    detector_output.raw_model_detection_count
                ),
                "detector_rejected_counts": dict(detector_output.rejected_counts),
                "detector_batch_count": int(detector_output.batch_count),
                "detector_batches": list(detector_output.batches),
                "region_candidate_count": len(region_candidates),
                "raw_candidate_count_before_filtering": len(combined_candidates),
            }

            # Initial filtering and box duplicate suppression.
            t0 = time.perf_counter()
            filtered = filter_candidates(
                combined_candidates,
                self.config,
                box_threshold_override=options.box_threshold_override,
                image_area_px=float(image.shape[0] * image.shape[1]),
            )
            self._add_timing(timings, "initial_filtering_s", time.perf_counter() - t0)
            result.thresholded_candidate_count = len(filtered.kept)
            result.pipeline_stats["filter_rejected_counts"] = dict(filtered.rejected_counts)
            self._emit(progress_callback, "FILTERING")
            self._check_cancel(cancel_check, "box_suppression")
            t0 = time.perf_counter()
            box_suppressed = suppress_box_duplicates(filtered.kept, self.config)
            self._add_timing(timings, "box_suppression_s", time.perf_counter() - t0)
            result.pipeline_stats["box_suppressed_count"] = len(box_suppressed.events)
            result.pipeline_stats["nested_preserved_box"] = int(box_suppressed.nested_preserved)
            suppression_events = [event.to_dict() for event in box_suppressed.events]
            candidates_after_box = box_suppressed.kept
            self._check_cancel(cancel_check, "segmentation")

            # Segmentation stage (SAM for Grounding DINO candidates; classical
            # region masks are used directly and never passed through SAM).
            entries: list[tuple[DetectionCandidate, Any]] = []
            segmentation_failures: list[dict[str, Any]] = []
            segmentation_results: dict[str, Any] = {}
            model_info["segmenter"] = dict(model_info.get("segmenter", {}))
            sam_candidates = [c for c in candidates_after_box if c.candidate_id not in region_masks]
            if sam_candidates:
                self._emit(progress_callback, "LOADING_SEGMENTER")
                t0 = time.perf_counter()
                self.segmenter.ensure_loaded()
                self._add_timing(timings, "segmenter_load_s", time.perf_counter() - t0)
                self._emit(progress_callback, "SEGMENTING")
                self._check_cancel(cancel_check, "segmenting")
                t0 = time.perf_counter()
                segmenter_output: SegmenterOutput = self.segmenter.segment(
                    image, sam_candidates, cancel_check=cancel_check
                )
                total_seg = time.perf_counter() - t0
                for key, value in segmenter_output.timings_s.items():
                    self._add_timing(timings, key, value)
                accounted = sum(segmenter_output.timings_s.values())
                if total_seg > accounted:
                    self._add_timing(timings, "segmenter_overhead_s", total_seg - accounted)
                self._add_timing(timings, "segmenter_total_s", total_seg)
                if segmenter_output.model_info:
                    model_info["segmenter"].update(segmenter_output.model_info)
                result.model_info = dict(model_info)
                warnings.extend(segmenter_output.warnings)
                result.pipeline_stats["boxes_prompted_to_sam"] = int(
                    segmenter_output.boxes_prompted
                )
                result.pipeline_stats["sam_prompt_batches"] = int(segmenter_output.prompt_batches)
                segmentation_results = dict(segmenter_output.results)
                for candidate in candidates_after_box:
                    if candidate.candidate_id in region_masks:
                        continue
                    seg = segmenter_output.results.get(candidate.candidate_id)
                    if seg is None:
                        seg_failure = "MISSING_SEGMENTATION_RESULT"
                        segmentation_failures.append(
                            {
                                "candidate_id": candidate.candidate_id,
                                "label": candidate.label,
                                "matched_query": candidate.matched_query,
                                "bbox_xyxy": list(candidate.bbox_xyxy),
                                "failure_reason": seg_failure,
                            }
                        )
                        if self.config.segmentation.keep_box_only_on_segmentation_failure:
                            degraded = replace(
                                candidate,
                                source=SOURCE_GROUNDING_DINO_BOX_ONLY,
                                flags=tuple(candidate.flags) + ("segmentation_failed",),
                            )
                            entries.append((degraded, None))
                        continue
                    if not seg.valid:
                        segmentation_failures.append(
                            {
                                "candidate_id": candidate.candidate_id,
                                "label": candidate.label,
                                "matched_query": candidate.matched_query,
                                "bbox_xyxy": list(candidate.bbox_xyxy),
                                "failure_reason": seg.failure_reason,
                                "mask_quality": seg.mask_quality,
                                "inside_box_fraction": seg.inside_box_fraction,
                            }
                        )
                        if self.config.segmentation.keep_box_only_on_segmentation_failure:
                            degraded = replace(
                                candidate,
                                source=SOURCE_GROUNDING_DINO_BOX_ONLY,
                                flags=tuple(candidate.flags) + ("segmentation_failed",),
                            )
                            entries.append((degraded, None))
                    else:
                        entries.append((candidate, seg.mask_rle))
            for candidate in candidates_after_box:
                if candidate.candidate_id in region_masks:
                    entries.append((candidate, region_masks[candidate.candidate_id].mask_rle))
            self._check_cancel(cancel_check, "mask_suppression")

            # Mask-level duplicate suppression.
            t0 = time.perf_counter()
            mask_suppressed = suppress_mask_duplicates(entries, self.config)
            self._add_timing(timings, "mask_suppression_s", time.perf_counter() - t0)
            suppression_events.extend(event.to_dict() for event in mask_suppressed.events)
            result.pipeline_stats["mask_suppressed_count"] = len(mask_suppressed.events)
            result.pipeline_stats["nested_preserved_mask"] = int(mask_suppressed.nested_preserved)
            result.suppression_events = suppression_events
            result.suppressed_count = len(suppression_events)
            result.segmentation_failures = segmentation_failures
            if segmentation_failures:
                warnings.append(f"{len(segmentation_failures)} segmentation failure(s) reported")

            # Color classification and detection assembly.
            self._emit(progress_callback, "CLASSIFYING_COLOR")
            self._check_cancel(cancel_check, "color_classification")
            final_entries = mask_suppressed.kept
            # Deterministic frame-local detection ordering before ID assignment.
            final_entries_sorted = sorted(
                final_entries,
                key=lambda item: (
                    -item[0].confidence,
                    item[0].bbox_xyxy[0],
                    item[0].bbox_xyxy[1],
                    item[0].candidate_id,
                ),
            )
            detections: list[Detection2D] = []
            t_color = 0.0
            t_decode = 0.0
            source_obs_id = (
                options.observation.observation_id if options.observation is not None else ""
            )
            width = int(image.shape[1])
            height = int(image.shape[0])
            for index, (candidate, mask_rle) in enumerate(final_entries_sorted):
                mask_array = None
                decode_failed = False
                if mask_rle is not None:
                    t0 = time.perf_counter()
                    try:
                        mask_array = decode_mask(mask_rle)
                    except Exception:  # noqa: BLE001
                        decode_failed = True
                        mask_array = None
                    t_decode += time.perf_counter() - t0
                if mask_array is not None:
                    t0 = time.perf_counter()
                    color = self.color_classifier.classify(image, mask_array)
                    t_color += time.perf_counter() - t0
                    mask_area_px = int(mask_array.sum())
                    mask_area_fraction = float(mask_area_px / float(width * height))
                    mask_quality: float | None = None
                    seg_failure: str | None = None
                    flags = list(candidate.flags)
                    if candidate.candidate_id in region_masks:
                        mask_count = int(mask_rle.foreground_pixels)
                        mask_area_fraction = float(mask_count / float(width * height))
                        mask_quality = None
                        if "classical_region_backend" not in flags:
                            flags.append("classical_region_backend")
                    else:
                        seg_result = segmentation_results.get(candidate.candidate_id)
                        if seg_result is not None and seg_result.mask_quality is not None:
                            mask_quality = float(seg_result.mask_quality)
                    source = candidate.source
                else:
                    color = ColorEstimate(
                        label=self.config.color.unknown_label,
                        confidence=0.0,
                        unknown=True,
                        ambiguous=False,
                        stats={"reason": "no_verified_mask"},
                    )
                    mask_area_px = 0
                    mask_area_fraction = 0.0
                    mask_quality = None
                    seg_failure = (
                        "MASK_DECODE_FAILED"
                        if decode_failed
                        else next(
                            (
                                item.get("failure_reason")
                                for item in segmentation_failures
                                if item.get("candidate_id") == candidate.candidate_id
                            ),
                            "NO_VERIFIED_MASK",
                        )
                    )
                    flags = list(candidate.flags)
                    if "segmentation_failed" not in flags:
                        flags.append("segmentation_failed")
                    source = (
                        SOURCE_GROUNDING_DINO_BOX_ONLY
                        if candidate.source == SOURCE_GROUNDING_DINO
                        else candidate.source
                    )
                detections.append(
                    Detection2D(
                        detection_id=f"det_{index + 1:04d}",
                        label=candidate.label,
                        matched_query=candidate.matched_query,
                        model_text_label=candidate.model_text_label,
                        confidence=float(candidate.confidence),
                        bbox_xyxy=tuple(float(v) for v in candidate.bbox_xyxy),
                        bbox_area_px=float(candidate.bbox_area_px),
                        mask=mask_rle,
                        mask_quality=mask_quality,
                        mask_area_px=int(mask_area_px),
                        mask_area_fraction=float(mask_area_fraction),
                        color=color,
                        flags=tuple(dict.fromkeys(flags)),
                        border_truncated=bool(candidate.border_truncated),
                        ambiguity=None,
                        source=source,
                        source_observation_id=source_obs_id,
                        segmentation_failure=seg_failure,
                        query_index=int(candidate.query_index),
                    )
                )
            self._add_timing(timings, "mask_decode_s", t_decode)
            self._add_timing(timings, "color_classification_s", t_color)

            # Targeted color compatibility filtering: reject detections whose
            # query requested a color that clearly conflicts with the
            # deterministic predicted mask color.
            query_by_index = {
                index: query for index, query in enumerate(query_plan.processed_queries)
            }
            color_filtered: list[dict[str, Any]] = []
            filtered_detections: list[Detection2D] = []
            for detection in detections:
                query = (
                    query_by_index.get(detection.query_index)
                    if detection.query_index is not None
                    else None
                )
                if (
                    query is not None
                    and query.requested_color
                    and not detection.color.unknown
                    and detection.color.label != query.requested_color
                ):
                    color_filtered.append(
                        {
                            "detection_id": detection.detection_id,
                            "claim": detection.label,
                            "matched_query": detection.matched_query,
                            "requested_color": query.requested_color,
                            "predicted_color": detection.color.label,
                            "reason": "color_query_mismatch",
                        }
                    )
                    continue
                filtered_detections.append(detection)
            detections = filtered_detections
            result.pipeline_stats["color_filtered_count"] = len(color_filtered)
            result.pipeline_stats["color_filtered"] = color_filtered

            # Ambiguity reporting for targeted queries.
            self._emit(progress_callback, "FINALIZING")
            self._check_cancel(cancel_check, "finalizing")
            t0 = time.perf_counter()
            ambiguity_infos = evaluate_query_ambiguity(
                detections,
                query_plan,
                self.config,
                mode=options.mode,
            )
            self._add_timing(timings, "ambiguity_s", time.perf_counter() - t0)
            if str(options.mode).upper() == MODE_TARGETED and len(ambiguity_infos) == len(
                query_plan.processed_queries
            ):
                info_by_query_index = dict(enumerate(ambiguity_infos))
            else:
                info_by_query_index = {}
            enriched: list[Detection2D] = []
            for detection in detections:
                info = (
                    info_by_query_index.get(detection.query_index)
                    if detection.query_index is not None
                    else None
                )
                if info is not None and info.ambiguous:
                    flags = tuple(dict.fromkeys((*detection.flags, "ambiguous_query")))
                    detection = replace(detection, ambiguity=info, flags=flags)
                elif info is not None:
                    detection = replace(detection, ambiguity=info)
                enriched.append(detection)
            detections = enriched
            result.detections = detections
            result.ambiguity_infos = ambiguity_infos
            result.warnings = warnings
            result.errors = errors
            result.stage_timings_s = {
                **timings,
                "total_s": float(time.perf_counter() - started),
            }
            result.inference_duration_s = float(time.perf_counter() - started)
            if options.observation is not None and options.current_sim_time_s is not None:
                result.observation_age_at_result_s = max(
                    0.0,
                    float(options.current_sim_time_s) - float(options.observation.stamp_sim_s),
                )
            else:
                result.observation_age_at_result_s = None
            if (
                options.observation is not None
                and options.current_reset_generation is not None
                and int(options.observation.reset_generation)
                != int(options.current_reset_generation)
            ):
                result.scene_freshness = "RESET_INVALIDATED"
            elif (
                result.observation_age_at_result_s is not None
                and result.observation_age_at_result_s
                > self.config.rgbd.fresh_for_manipulation_max_age_sim_s
            ):
                result.scene_freshness = "AGED"
            elif options.observation is not None:
                result.scene_freshness = "CURRENT"
            if segmentation_failures and detections:
                result.completion_status = COMPLETION_PARTIAL
                result.success = True
            elif detections:
                result.completion_status = COMPLETION_SUCCESS
                result.success = True
            else:
                result.completion_status = COMPLETION_EMPTY
                result.success = True
            result.pipeline_stats["final_detection_count"] = len(detections)
            result.pipeline_stats["raw_candidate_count"] = raw_candidate_count
            result.pipeline_stats["thresholded_candidate_count"] = len(filtered.kept)
            result.pipeline_stats["suppressed_count"] = len(suppression_events)
            result.pipeline_stats["suppressed_count_total"] = len(suppression_events) + len(
                color_filtered
            )
            result.pipeline_stats["segmentation_failure_count"] = len(segmentation_failures)
            result.pipeline_stats["observation_age_at_start_s"] = options.observation_age_at_start_s
            result.pipeline_stats["model_residency"] = self.resource_manager.metadata()
            return result
        except CancelledError as exc:
            result = result or self._base_result(
                request_id=request_id,
                options=options,
                rgb_shape=image_shape,
                stage_timings=timings,
                model_info=model_info,
                started_wall=started,
            )
            result.requested_queries = requested_queries or result.requested_queries
            result.completion_status = COMPLETION_CANCELLED
            result.success = False
            result.failure_code = "CANCELLED"
            result.failure_message = exc.message
            result.errors = [exc.to_dict()]
            result.stage_timings_s = {
                **timings,
                "total_s": float(time.perf_counter() - started),
            }
            result.inference_duration_s = float(time.perf_counter() - started)
            return result
        except PerceptionError as exc:
            result = result or self._base_result(
                request_id=request_id,
                options=options,
                rgb_shape=image_shape,
                stage_timings=timings,
                model_info=model_info,
                started_wall=started,
            )
            result.requested_queries = requested_queries or result.requested_queries
            result.completion_status = COMPLETION_FAILED
            result.success = False
            result.failure_code = exc.code
            result.failure_message = exc.message
            result.errors = [exc.to_dict()]
            result.stage_timings_s = {
                **timings,
                "total_s": float(time.perf_counter() - started),
            }
            result.inference_duration_s = float(time.perf_counter() - started)
            result.pipeline_stats.setdefault("failed_stage", exc.stage)
            return result
        except Exception as exc:  # noqa: BLE001
            result = result or self._base_result(
                request_id=request_id,
                options=options,
                rgb_shape=image_shape,
                stage_timings=timings,
                model_info=model_info,
                started_wall=started,
            )
            result.requested_queries = requested_queries or result.requested_queries
            result.completion_status = COMPLETION_FAILED
            result.success = False
            result.failure_code = "PERCEPTION_INTERNAL_ERROR"
            result.failure_message = f"{type(exc).__name__}: {exc}"
            result.errors = [
                {
                    "code": "PERCEPTION_INTERNAL_ERROR",
                    "message": result.failure_message,
                    "stage": "pipeline",
                }
            ]
            result.stage_timings_s = {
                **timings,
                "total_s": float(time.perf_counter() - started),
            }
            result.inference_duration_s = float(time.perf_counter() - started)
            return result
        finally:
            try:
                self.resource_manager.maybe_release_after_request()
            except Exception:  # noqa: BLE001
                pass
