"""ROS-free pipeline unit tests with lightweight injected fake model stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from embodied_perception.configuration import load_perception_config
from embodied_perception.detector import DetectorOutput
from embodied_perception.mask_codec import encode_mask
from embodied_perception.perception_pipeline import PerceptionPipeline
from embodied_perception.query_processor import QueryProcessor
from embodied_perception.segmenter import SegmenterOutput
from embodied_perception.types import (
    COMPLETION_CANCELLED,
    COMPLETION_EMPTY,
    COMPLETION_FAILED,
    COMPLETION_PARTIAL,
    COMPLETION_SUCCESS,
    DetectionCandidate,
    MaskSegmentationResult,
    ObservationInfo,
    PipelineOptions,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_perception_config(ROOT / "config")

pytestmark = pytest.mark.unit


class CountingTokenizer:
    def __call__(self, text, **kwargs):
        tokens = str(text).split()
        return {"input_ids": [0, *range(len(tokens)), 1]}


class ProfileStub:
    def __init__(self, name: str) -> None:
        self.profile = name


class FakeResourceManager:
    def __init__(self) -> None:
        self.profile = ProfileStub("cpu_only")
        self.release_calls = 0

    def device_info(self):
        return type(
            "Device",
            (),
            {
                "to_dict": staticmethod(
                    lambda: {
                        "profile": "cpu_only",
                        "device": "cpu",
                        "precision": "float32",
                    }
                )
            },
        )()

    def maybe_release_after_request(self):
        self.release_calls += 1

    def metadata(self):
        return {"profile": "cpu_only", "detector_resident": False}

    def measure_memory_mib(self):
        return {"process_rss_mib": 1.0}


class FakeRegistry:
    def base_metadata(self):
        return {
            "model_root": "/tmp/fake-models",
            "local_files_only": True,
            "trust_remote_code": False,
            "torch_version": "test",
            "transformers_version": "test",
            "detector": {
                "model_id": CONFIG.detection.model_id,
                "revision": CONFIG.detection.revision,
                "license": "Apache-2.0",
            },
            "segmenter": {
                "model_id": CONFIG.segmentation.model_id,
                "revision": CONFIG.segmentation.revision,
                "license": "Apache-2.0",
            },
        }


class FakeDetector:
    def __init__(self, candidates_fn, config=CONFIG) -> None:
        self.query_processor = QueryProcessor(config, tokenizer=CountingTokenizer())
        self.candidates_fn = candidates_fn
        self.detect_calls = 0
        self.load_calls = 0

    def ensure_tokenizer(self):
        return self.query_processor

    def ensure_loaded(self):
        self.load_calls += 1
        return {}

    def detect(self, image, query_plan, *, cancel_check=None):
        self.detect_calls += 1
        candidates = self.candidates_fn(query_plan)
        return DetectorOutput(
            candidates=list(candidates),
            timings_s={
                "detector_preprocess_s": 0.001,
                "detector_inference_s": 0.002,
                "detector_postprocess_s": 0.001,
            },
            batch_count=len(query_plan.batches),
            raw_model_detection_count=len(candidates),
            rejected_counts={},
            batches=[],
            model_info={"class": "FakeDetector"},
        )


class FakeSegmenter:
    def __init__(self, mode: str = "valid") -> None:
        self.mode = mode
        self.segment_calls = 0

    def ensure_loaded(self):
        return {}

    def segment(self, image, candidates, *, cancel_check=None):
        self.segment_calls += 1
        height, width = image.shape[:2]
        results = {}
        for index, candidate in enumerate(candidates):
            if self.mode == "failure":
                results[candidate.candidate_id] = MaskSegmentationResult(
                    candidate_id=candidate.candidate_id,
                    mask_rle=None,
                    mask_quality=0.1,
                    mask_area_px=0,
                    selected_multimask_index=0,
                    failure_reason="EMPTY_MASK",
                )
                continue
            mask = np.zeros((height, width), dtype=bool)
            x1, y1, x2, y2 = (int(round(v)) for v in candidate.bbox_xyxy)
            mask[max(0, y1) : min(height, y2), max(0, x1) : min(width, x2)] = True
            rle = encode_mask(mask)
            results[candidate.candidate_id] = MaskSegmentationResult(
                candidate_id=candidate.candidate_id,
                mask_rle=rle,
                mask_quality=0.95 - 0.01 * index,
                mask_area_px=int(mask.sum()),
                selected_multimask_index=2,
            )
        return SegmenterOutput(
            results=results,
            timings_s={
                "segmenter_preprocess_s": 0.001,
                "segmenter_embedding_s": 0.001,
                "segmenter_prompt_inference_s": 0.001,
                "segmenter_mask_postprocess_s": 0.001,
                "mask_encoding_s": 0.001,
            },
            boxes_prompted=len(candidates),
            prompt_batches=1,
            model_info={"class": "FakeSegmenter"},
        )


def make_candidate(
    cid: str,
    box: tuple[float, float, float, float],
    confidence: float,
    *,
    query: str,
    label: str,
    query_index: int = 0,
) -> DetectionCandidate:
    return DetectionCandidate(
        candidate_id=cid,
        query_index=query_index,
        matched_query=query,
        formatted_query=query,
        model_text_label=query,
        label=label,
        confidence=confidence,
        bbox_xyxy=box,
        bbox_area_px=(box[2] - box[0]) * (box[3] - box[1]),
        query_batch_index=0,
    )


def observation_info(width: int = 64, height: int = 64) -> ObservationInfo:
    info = {
        "width": width,
        "height": height,
        "frame_id": "cam",
        "distortion_model": "plumb_bob",
        "d": [0.0, 0.0, 0.0, 0.0, 0.0],
        "k": [80.0, 0.0, width / 2.0, 0.0, 80.0, height / 2.0, 0.0, 0.0, 1.0],
        "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "p": [80.0, 0.0, width / 2.0, 0.0, 0.0, 80.0, height / 2.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    }
    return ObservationInfo(
        observation_id="obs-g0-t1000000000",
        stamp_sim_s=1.0,
        frame_id="cam",
        optical_frame_id="camera_color_optical_frame",
        width=width,
        height=height,
        reset_generation=0,
        received_wall_s=0.0,
        color_camera_info=info,
        depth_camera_info=info,
    )


def make_pipeline(
    *, candidates_fn, segmenter_mode: str = "valid", config=CONFIG
) -> tuple[PerceptionPipeline, FakeDetector, FakeSegmenter, FakeResourceManager]:
    detector = FakeDetector(candidates_fn, config=config)
    segmenter = FakeSegmenter(segmenter_mode)
    resource = FakeResourceManager()
    pipeline = PerceptionPipeline(
        config,
        registry=FakeRegistry(),
        resource_manager=resource,
        detector=detector,
        segmenter=segmenter,
    )
    return pipeline, detector, segmenter, resource


def red_image(size: int = 64) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:, :] = (214, 38, 38)
    return image


def test_pipeline_success_query_processing_segmentation_color_and_encoding():
    def candidates(plan):
        query = plan.batches[0].queries[0]
        return [
            make_candidate(
                "c1",
                (8.0, 8.0, 28.0, 28.0),
                0.8,
                query=query.original,
                label=query.canonical_category,
                query_index=0,
            )
        ]

    pipeline, detector, segmenter, resource = make_pipeline(candidates_fn=candidates)
    options = PipelineOptions(
        mode="TARGETED",
        request_id="req-test-1",
        observation=observation_info(),
        resource_profile="cpu_only",
    )
    result = pipeline.run(red_image(), queries=["red cube"], options=options)
    assert result.completion_status == COMPLETION_SUCCESS
    assert result.success is True
    assert len(result.detections) == 1
    detection = result.detections[0]
    assert detection.label == "cube"
    assert detection.matched_query == "red cube"
    assert detection.mask_verified is True
    assert detection.mask is not None
    assert detection.mask.width == 64 and detection.mask.height == 64
    assert detection.color.label == "red"
    assert detection.source == "grounding_dino"
    assert detection.source_observation_id == "obs-g0-t1000000000"
    assert detection.bbox_xyxy == (8.0, 8.0, 28.0, 28.0)
    assert result.stage_timings_s["detector_inference_s"] == pytest.approx(0.002)
    assert result.stage_timings_s["total_s"] >= 0.0
    assert result.model_info["detector"]["model_id"] == CONFIG.detection.model_id
    assert result.model_info["segmenter"]["model_id"] == CONFIG.segmentation.model_id
    assert detector.detect_calls == 1
    assert segmenter.segment_calls == 1
    assert resource.release_calls == 1
    assert result.source_observation_id == "obs-g0-t1000000000"
    assert result.reset_generation == 0
    payload = result.to_dict()
    assert payload["detections"][0]["mask"]["encoding"] == "rle_row_major_bg_first"


def test_pipeline_empty_result_is_success_not_failure():
    pipeline, detector, segmenter, _resource = make_pipeline(candidates_fn=lambda plan: [])
    options = PipelineOptions(mode="TARGETED", observation=observation_info())
    result = pipeline.run(red_image(), queries=["red cube"], options=options)
    assert result.completion_status == COMPLETION_EMPTY
    assert result.success is True
    assert result.failure_code is None
    assert result.detections == []
    assert detector.detect_calls == 1
    assert segmenter.segment_calls == 0


def test_pipeline_validation_failures_are_structured():
    pipeline, _detector, _segmenter, _resource = make_pipeline(candidates_fn=lambda plan: [])
    invalid_mode = pipeline.run(red_image(), queries=["cube"], options=PipelineOptions(mode="BAD"))
    assert invalid_mode.completion_status == COMPLETION_FAILED
    assert invalid_mode.failure_code == "INVALID_MODE"
    invalid_image = pipeline.run(
        np.zeros((4, 4, 3), dtype=np.uint8),
        queries=["cube"],
        options=PipelineOptions(mode="TARGETED"),
    )
    assert invalid_image.failure_code == "INVALID_IMAGE"
    invalid_threshold = pipeline.run(
        red_image(),
        queries=["cube"],
        options=PipelineOptions(mode="TARGETED", box_threshold_override=1.5),
    )
    assert invalid_threshold.failure_code == "INVALID_THRESHOLD"
    invalid_query = pipeline.run(
        red_image(),
        queries=["cube"],
        options=PipelineOptions(mode="TARGETED"),
    )
    assert invalid_query.completion_status == COMPLETION_EMPTY  # valid empty from same pipeline
    bad_profile = pipeline.run(
        red_image(),
        queries=["cube"],
        options=PipelineOptions(mode="TARGETED", resource_profile="gpu_split"),
    )
    assert bad_profile.failure_code == "UNSUPPORTED_RESOURCE_PROFILE"


def test_pipeline_cancellation_returns_cancelled():
    pipeline, detector, _segmenter, _resource = make_pipeline(candidates_fn=lambda plan: [])
    result = pipeline.run(
        red_image(),
        queries=["red cube"],
        options=PipelineOptions(mode="TARGETED", observation=observation_info()),
        cancel_check=lambda: True,
    )
    assert result.completion_status == COMPLETION_CANCELLED
    assert result.success is False
    assert result.failure_code == "CANCELLED"
    assert detector.detect_calls == 0


def test_pipeline_segmentation_failure_is_partial_and_explicit():
    def candidates(plan):
        query = plan.batches[0].queries[0]
        return [
            make_candidate(
                "c1",
                (8.0, 8.0, 28.0, 28.0),
                0.8,
                query=query.original,
                label=query.canonical_category,
                query_index=0,
            )
        ]

    pipeline, _detector, _segmenter, _resource = make_pipeline(
        candidates_fn=candidates, segmenter_mode="failure"
    )
    result = pipeline.run(
        red_image(),
        queries=["red cube"],
        options=PipelineOptions(mode="TARGETED", observation=observation_info()),
    )
    assert result.completion_status == COMPLETION_PARTIAL
    assert result.success is True
    assert len(result.segmentation_failures) == 1
    assert len(result.detections) == 1
    detection = result.detections[0]
    assert detection.mask_verified is False
    assert detection.source == "grounding_dino_box_only"
    assert detection.segmentation_failure == "EMPTY_MASK"
    assert "segmentation_failed" in detection.flags


def test_pipeline_color_mismatch_filtering_for_targeted_query():
    def candidates(plan):
        query = plan.batches[0].queries[0]
        return [
            make_candidate(
                "c1",
                (8.0, 8.0, 28.0, 28.0),
                0.8,
                query=query.original,
                label=query.canonical_category,
                query_index=0,
            )
        ]

    pipeline, _detector, _segmenter, _resource = make_pipeline(candidates_fn=candidates)
    result = pipeline.run(
        red_image(),
        queries=["blue cube"],
        options=PipelineOptions(mode="TARGETED", observation=observation_info()),
    )
    assert result.completion_status == COMPLETION_EMPTY
    assert result.success is True
    assert result.detections == []
    assert result.pipeline_stats["color_filtered_count"] == 1
    assert result.pipeline_stats["color_filtered"][0]["requested_color"] == "blue"


def test_pipeline_ambiguity_flags_competing_targeted_detections():
    def candidates(plan):
        query = plan.batches[0].queries[0]
        return [
            make_candidate(
                "c1",
                (8.0, 8.0, 24.0, 24.0),
                0.80,
                query=query.original,
                label=query.canonical_category,
                query_index=0,
            ),
            make_candidate(
                "c2",
                (36.0, 8.0, 52.0, 24.0),
                0.78,
                query=query.original,
                label=query.canonical_category,
                query_index=0,
            ),
        ]

    pipeline, _detector, _segmenter, _resource = make_pipeline(candidates_fn=candidates)
    result = pipeline.run(
        red_image(),
        queries=["red cube"],
        options=PipelineOptions(mode="TARGETED", observation=observation_info()),
    )
    assert result.completion_status == COMPLETION_SUCCESS
    assert len(result.detections) == 2
    assert len(result.ambiguity_infos) == 1
    assert result.ambiguity_infos[0].ambiguous is True
    assert all("ambiguous_query" in d.flags for d in result.detections)
    assert all(d.ambiguity is not None for d in result.detections)


def test_pipeline_region_only_query_skips_grounding_dino_inference():
    pipeline, detector, _segmenter, _resource = make_pipeline(
        candidates_fn=lambda plan: (_ for _ in ()).throw(AssertionError("detector called"))
    )
    result = pipeline.run(
        np.zeros((64, 64, 3), dtype=np.uint8),
        queries=["marked region"],
        options=PipelineOptions(mode="TARGETED", observation=observation_info()),
    )
    assert result.completion_status == COMPLETION_EMPTY
    assert result.success is True
    assert detector.detect_calls == 0
    assert result.pipeline_stats["detector_batch_count"] == 0
