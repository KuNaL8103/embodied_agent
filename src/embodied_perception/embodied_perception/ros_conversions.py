"""Direct ROS message conversions for perception (no cv_bridge dependency)."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from .image_utils import (
    camera_info_to_dict,
    depth_from_float32_message_data,
    rgb_from_image_message_data,
)
from .types import PerceptionResult


def stamp_to_seconds(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def seconds_to_stamp(seconds: float) -> Any:
    from builtin_interfaces.msg import Time

    if not math.isfinite(float(seconds)):
        raise ValueError("timestamp must be finite")
    total_ns = max(0, int(round(float(seconds) * 1_000_000_000.0)))
    sec, nanosec = divmod(total_ns, 1_000_000_000)
    return Time(sec=int(sec), nanosec=int(nanosec))


def make_image_msg(
    array: np.ndarray,
    encoding: str,
    *,
    stamp_sim_s: float,
    frame_id: str,
) -> Any:
    from sensor_msgs.msg import Image
    from std_msgs.msg import Header

    array_np = np.asarray(array)
    if encoding != "rgb8":
        raise ValueError(f"unsupported debug image encoding {encoding!r}")
    if array_np.ndim != 3 or array_np.shape[2] != 3 or array_np.dtype != np.uint8:
        raise ValueError(f"rgb8 requires uint8 HxWx3 array, got {array_np.shape} {array_np.dtype}")
    height, width = int(array_np.shape[0]), int(array_np.shape[1])
    return Image(
        header=Header(stamp=seconds_to_stamp(stamp_sim_s), frame_id=frame_id),
        height=height,
        width=width,
        encoding="rgb8",
        is_bigendian=0,
        step=int(width * 3),
        data=np.ascontiguousarray(array_np).tobytes(),
    )


def parse_rgb_image_message(message: Any) -> tuple[np.ndarray, dict[str, Any]]:
    stamp_s = stamp_to_seconds(message.header.stamp)
    frame_id = str(message.header.frame_id)
    rgb = rgb_from_image_message_data(
        message.data,
        encoding=str(message.encoding),
        width=int(message.width),
        height=int(message.height),
        step=int(message.step),
        is_bigendian=int(message.is_bigendian),
    )
    return rgb, {
        "stamp_sim_s": stamp_s,
        "frame_id": frame_id,
        "width": int(message.width),
        "height": int(message.height),
        "encoding": str(message.encoding),
    }


def parse_depth_image_message(message: Any) -> tuple[np.ndarray, dict[str, Any]]:
    stamp_s = stamp_to_seconds(message.header.stamp)
    frame_id = str(message.header.frame_id)
    depth = depth_from_float32_message_data(
        message.data,
        encoding=str(message.encoding),
        width=int(message.width),
        height=int(message.height),
        step=int(message.step),
        is_bigendian=int(message.is_bigendian),
    )
    return depth, {
        "stamp_sim_s": stamp_s,
        "frame_id": frame_id,
        "width": int(message.width),
        "height": int(message.height),
        "encoding": str(message.encoding),
    }


def parse_camera_info_message(message: Any) -> dict[str, Any]:
    info = camera_info_to_dict(message)
    info["frame_id"] = str(message.header.frame_id)
    info["stamp_sim_s"] = stamp_to_seconds(message.header.stamp)
    return info


def result_metadata_json(result: PerceptionResult) -> str:
    payload = result.to_dict(include_raw=True)
    payload.pop("detections", None)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def result_to_ros(
    result: PerceptionResult,
    *,
    result_message: Any | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Any:
    """Populate an embodied_interfaces/action/DetectObjects.Result-like object."""

    from embodied_interfaces.msg import ObjectDetection

    if result_message is None:
        from embodied_interfaces.action import DetectObjects

        result_message = DetectObjects.Result()
    result_message.success = bool(result.success)
    result_message.completion_status = str(result.completion_status)
    result_message.stamp = seconds_to_stamp(result.stamp_sim_s)
    result_message.frame_id = str(result.frame_id)
    result_message.source_observation_id = str(result.source_observation_id)
    result_message.image_width = int(result.image_width)
    result_message.image_height = int(result.image_height)
    result_message.reset_generation = int(result.reset_generation)
    result_message.requested_queries = list(result.requested_queries)
    result_message.processed_queries = [
        str(q.get("formatted_phrase", q.get("original", ""))) for q in result.processed_queries
    ]
    detector = result.model_info.get("detector", {})
    segmenter = result.model_info.get("segmenter", {})
    result_message.detector_model_id = str(detector.get("model_id", ""))
    result_message.detector_revision = str(detector.get("revision", ""))
    result_message.segmenter_model_id = str(segmenter.get("model_id", ""))
    result_message.segmenter_revision = str(segmenter.get("revision", ""))
    result_message.resource_profile = str(result.resource_profile)
    device_info = result.device or {}
    result_message.device = (
        f"{device_info.get('device', 'unknown')}:{device_info.get('precision', 'unknown')}"
    )
    result_message.detections = [
        detection_to_ros_message(detection, ObjectDetection) for detection in result.detections
    ]
    result_message.warnings = list(result.warnings)
    result_message.errors = [
        f"{err.get('code', 'ERROR')}: {err.get('message', '')}" for err in result.errors
    ]
    result_message.failure_code = str(result.failure_code or "")
    result_message.failure_message = str(result.failure_message or "")
    result_message.stage_timings_json = json.dumps(
        {str(k): float(v) for k, v in sorted(result.stage_timings_s.items())},
        sort_keys=True,
    )
    result_message.ambiguity_json = json.dumps(
        [info.to_dict() for info in result.ambiguity_infos], sort_keys=True
    )
    metadata = result.to_dict(include_raw=True)
    metadata.pop("detections", None)
    if extra_metadata:
        metadata["ros"] = extra_metadata
    result_message.metadata_json = json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    result_message.error_message = str(
        result.failure_message or (result.errors[0]["message"] if result.errors else "")
    )
    return result_message


def detection_to_ros_message(detection: Any, message_class: Any) -> Any:
    message = message_class()
    message.detection_id = str(detection.detection_id)
    message.label = str(detection.label)
    message.matched_query = str(detection.matched_query)
    message.model_text_label = str(detection.model_text_label)
    message.confidence = float(detection.confidence)
    message.bbox_xyxy = [float(v) for v in detection.bbox_xyxy]
    message.bbox_area_px = float(detection.bbox_area_px)
    message.mask_valid = bool(detection.mask_verified)
    if detection.mask is not None:
        message.mask_width = int(detection.mask.width)
        message.mask_height = int(detection.mask.height)
        message.mask_rle_counts = [int(v) for v in detection.mask.counts]
    else:
        message.mask_width = 0
        message.mask_height = 0
        message.mask_rle_counts = []
    message.mask_area_px = int(detection.mask_area_px)
    message.mask_area_fraction = float(detection.mask_area_fraction)
    message.mask_quality = (
        float(detection.mask_quality) if detection.mask_quality is not None else 0.0
    )
    message.color = str(detection.color.label)
    message.color_confidence = float(detection.color.confidence)
    message.color_unknown = bool(detection.color.unknown)
    message.color_ambiguous = bool(detection.color.ambiguous)
    message.border_truncated = bool(detection.border_truncated)
    message.flags = [str(v) for v in detection.flags]
    message.source = str(detection.source)
    message.source_observation_id = str(detection.source_observation_id)
    message.segmentation_failure = str(detection.segmentation_failure or "")
    if detection.ambiguity is not None:
        message.ambiguous = bool(detection.ambiguity.ambiguous)
        message.ambiguity_reason = str(detection.ambiguity.reason)
        message.ambiguity_candidate_ids = [
            str(v) for v in detection.ambiguity.candidate_detection_ids
        ]
        message.ambiguity_candidate_scores = [
            float(v) for v in detection.ambiguity.candidate_scores
        ]
    else:
        message.ambiguous = False
        message.ambiguity_reason = ""
        message.ambiguity_candidate_ids = []
        message.ambiguity_candidate_scores = []
    return message


def detection_dict_to_ros_message(detection: dict[str, Any], message_class: Any) -> Any:
    message = message_class()
    message.detection_id = str(detection.get("detection_id", ""))
    message.label = str(detection.get("label", ""))
    message.matched_query = str(detection.get("matched_query", ""))
    message.model_text_label = str(detection.get("model_text_label", ""))
    message.confidence = float(detection.get("confidence", 0.0))
    bbox = detection.get("bbox_xyxy", [0.0, 0.0, 0.0, 0.0])
    message.bbox_xyxy = [float(v) for v in bbox]
    message.bbox_area_px = float(detection.get("bbox_area_px", 0.0))
    mask = detection.get("mask")
    mask_valid = bool(detection.get("mask_valid", mask is not None))
    if isinstance(mask, dict) and mask_valid:
        message.mask_valid = True
        message.mask_width = int(mask.get("width", 0))
        message.mask_height = int(mask.get("height", 0))
        message.mask_rle_counts = [int(v) for v in mask.get("counts", [])]
    else:
        message.mask_valid = False
        message.mask_width = 0
        message.mask_height = 0
        message.mask_rle_counts = []
    message.mask_area_px = int(detection.get("mask_area_px", 0))
    message.mask_area_fraction = float(detection.get("mask_area_fraction", 0.0))
    mask_quality = detection.get("mask_quality")
    message.mask_quality = 0.0 if mask_quality is None else float(mask_quality)
    color = detection.get("color") or {}
    message.color = str(color.get("label", "unknown"))
    message.color_confidence = float(color.get("confidence", 0.0))
    message.color_unknown = bool(color.get("unknown", True))
    message.color_ambiguous = bool(color.get("ambiguous", False))
    message.border_truncated = bool(detection.get("border_truncated", False))
    message.flags = [str(v) for v in detection.get("flags", [])]
    message.source = str(detection.get("source", ""))
    message.source_observation_id = str(detection.get("source_observation_id", ""))
    message.segmentation_failure = str(detection.get("segmentation_failure") or "")
    ambiguity = detection.get("ambiguity")
    if isinstance(ambiguity, dict):
        message.ambiguous = bool(ambiguity.get("ambiguous", False))
        message.ambiguity_reason = str(ambiguity.get("reason", ""))
        message.ambiguity_candidate_ids = [
            str(v) for v in ambiguity.get("candidate_detection_ids", [])
        ]
        message.ambiguity_candidate_scores = [
            float(v) for v in ambiguity.get("candidate_scores", [])
        ]
    else:
        message.ambiguous = False
        message.ambiguity_reason = ""
        message.ambiguity_candidate_ids = []
        message.ambiguity_candidate_scores = []
    return message


def payload_to_ros_result(
    payload: dict[str, Any],
    *,
    result_message: Any | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Any:
    """Populate a DetectObjects.Result message from a serialized pipeline payload."""

    from embodied_interfaces.msg import ObjectDetection

    if result_message is None:
        from embodied_interfaces.action import DetectObjects

        result_message = DetectObjects.Result()
    result_message.success = bool(payload.get("success", False))
    result_message.completion_status = str(payload.get("completion_status", "FAILED"))
    result_message.stamp = seconds_to_stamp(float(payload.get("stamp_sim_s", 0.0)))
    result_message.frame_id = str(payload.get("frame_id", ""))
    result_message.source_observation_id = str(payload.get("source_observation_id", ""))
    result_message.image_width = int(payload.get("image_width", 0))
    result_message.image_height = int(payload.get("image_height", 0))
    result_message.reset_generation = int(payload.get("reset_generation", 0))
    result_message.requested_queries = [str(v) for v in payload.get("requested_queries", [])]
    result_message.processed_queries = [
        str(q.get("formatted_phrase", q.get("original", "")))
        for q in payload.get("processed_queries", [])
    ]
    model_info = payload.get("model_info") or {}
    detector = model_info.get("detector", {}) if isinstance(model_info, dict) else {}
    segmenter = model_info.get("segmenter", {}) if isinstance(model_info, dict) else {}
    result_message.detector_model_id = str(detector.get("model_id", ""))
    result_message.detector_revision = str(detector.get("revision", ""))
    result_message.segmenter_model_id = str(segmenter.get("model_id", ""))
    result_message.segmenter_revision = str(segmenter.get("revision", ""))
    result_message.resource_profile = str(payload.get("resource_profile", ""))
    device_info = payload.get("device") or {}
    result_message.device = (
        f"{device_info.get('device', 'unknown')}:{device_info.get('precision', 'unknown')}"
    )
    result_message.detections = [
        detection_dict_to_ros_message(detection, ObjectDetection)
        for detection in payload.get("detections", [])
    ]
    result_message.warnings = [str(v) for v in payload.get("warnings", [])]
    result_message.errors = [
        f"{err.get('code', 'ERROR')}: {err.get('message', '')}"
        for err in payload.get("errors", [])
        if isinstance(err, dict)
    ]
    result_message.failure_code = str(payload.get("failure_code") or "")
    result_message.failure_message = str(payload.get("failure_message") or "")
    result_message.stage_timings_json = json.dumps(
        {str(k): float(v) for k, v in sorted((payload.get("stage_timings_s") or {}).items())},
        sort_keys=True,
    )
    result_message.ambiguity_json = json.dumps(
        list(payload.get("ambiguity_infos") or []), sort_keys=True
    )
    metadata = dict(payload)
    metadata.pop("detections", None)
    if extra_metadata:
        metadata["ros"] = extra_metadata
    result_message.metadata_json = json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    result_message.error_message = str(
        payload.get("failure_message")
        or (payload["errors"][0].get("message", "") if payload.get("errors") else "")
    )
    return result_message


def failure_result_from_error(
    *,
    request_id: str,
    completion_status: str,
    error_code: str,
    error_message: str,
    frame_id: str = "",
    stamp_sim_s: float = 0.0,
    source_observation_id: str = "",
    image_width: int = 0,
    image_height: int = 0,
    reset_generation: int = 0,
    requested_queries: list[str] | None = None,
    resource_profile: str = "cpu_only",
    stage: str = "unknown",
    metadata: dict[str, Any] | None = None,
) -> PerceptionResult:
    from .types import PerceptionResult

    return PerceptionResult(
        request_id=request_id,
        source_observation_id=source_observation_id,
        stamp_sim_s=float(stamp_sim_s),
        frame_id=frame_id,
        image_width=int(image_width),
        image_height=int(image_height),
        reset_generation=int(reset_generation),
        requested_queries=list(requested_queries or []),
        processed_queries=[],
        query_batches=[],
        model_info={},
        detections=[],
        stage_timings_s={},
        resource_profile=resource_profile,
        device={},
        completion_status=completion_status,
        success=False,
        failure_code=error_code,
        failure_message=error_message,
        errors=[{"code": error_code, "message": error_message, "stage": stage}],
        pipeline_stats=dict(metadata or {}),
    )
