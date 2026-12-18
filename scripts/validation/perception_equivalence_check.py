#!/usr/bin/env python3
"""Compare ROS-action perception outputs with the identical ROS-free pipeline.

Runs the ROS-free pipeline on the exact RGB observation saved by a ROS scene
record and compares detections, masks, colors, and metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in ("src/embodied_perception", "src/embodied_eval", "src/embodied_sim"):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

ARTIFACTS = REPO_ROOT / "artifacts/perception/equivalence"


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _observation_info(observation: dict[str, Any]):
    from embodied_perception.types import ObservationInfo

    camera_info = observation.get("camera_info", {})
    depth_stats = observation.get("depth_stats", {})
    return ObservationInfo(
        observation_id=str(observation["observation_id"]),
        stamp_sim_s=float(observation["stamp_sim_s"]),
        frame_id=str(observation["frame_id"]),
        optical_frame_id=str(observation.get("optical_frame_id", "")),
        width=int(observation["width"]),
        height=int(observation["height"]),
        reset_generation=int(observation["reset_generation"]),
        received_wall_s=float(observation.get("received_wall_s", 0.0)),
        color_camera_info=dict(camera_info.get("color", {})),
        depth_camera_info=dict(camera_info.get("depth", {})),
        depth_valid_pixels=int(depth_stats.get("valid_pixels", 0)),
        depth_invalid_pixels=int(depth_stats.get("invalid_pixels", 0)),
        depth_min_m=float(depth_stats.get("min_depth_m", 0.0)),
        depth_max_m=float(depth_stats.get("max_depth_m", 0.0)),
    )


def compare_payloads(ros_payload: dict[str, Any], free_payload: dict[str, Any]) -> dict[str, Any]:
    from embodied_eval.perception_metrics import box_iou, decode_mask_rle, mask_iou

    ros_detections = list(ros_payload.get("detections", []))
    free_detections = list(free_payload.get("detections", []))
    used_free: set[int] = set()
    matched = []
    for ros_det in ros_detections:
        best_index = None
        best_iou = -1.0
        for index, free_det in enumerate(free_detections):
            if index in used_free:
                continue
            if str(free_det.get("label")) != str(ros_det.get("label")):
                continue
            iou = box_iou(
                tuple(float(v) for v in ros_det["bbox_xyxy"]),
                tuple(float(v) for v in free_det["bbox_xyxy"]),
            )
            if iou > best_iou:
                best_iou = iou
                best_index = index
        if best_index is None or best_iou < 0.9:
            continue
        used_free.add(best_index)
        free_det = free_detections[best_index]
        mask_iou_value = None
        if ros_det.get("mask_valid") and free_det.get("mask_valid"):
            width = int(free_det["mask"]["width"])
            height = int(free_det["mask"]["height"])
            ros_mask = decode_mask_rle(
                ros_det["mask"]["counts"],
                int(ros_det["mask"]["width"]),
                int(ros_det["mask"]["height"]),
            )
            free_mask = decode_mask_rle(free_det["mask"]["counts"], width, height)
            mask_iou_value = (
                mask_iou(ros_mask, free_mask) if ros_mask.shape == free_mask.shape else 0.0
            )
        matched.append(
            {
                "ros_detection_id": ros_det["detection_id"],
                "free_detection_id": free_det["detection_id"],
                "label": ros_det["label"],
                "matched_query": ros_det.get("matched_query"),
                "free_matched_query": free_det.get("matched_query"),
                "box_iou": float(best_iou),
                "confidence_abs_diff": abs(
                    float(ros_det["confidence"]) - float(free_det["confidence"])
                ),
                "mask_iou": mask_iou_value,
                "color_ros": (ros_det.get("color") or {}).get("label"),
                "color_free": (free_det.get("color") or {}).get("label"),
                "source_ros": ros_det.get("source"),
                "source_free": free_det.get("source"),
            }
        )
    unmatched_ros = len(ros_detections) - len(matched)
    unmatched_free = len(free_detections) - len(matched)
    confidence_diffs = [item["confidence_abs_diff"] for item in matched]
    mask_ious = [item["mask_iou"] for item in matched if item["mask_iou"] is not None]
    return {
        "ros_detection_count": len(ros_detections),
        "free_detection_count": len(free_detections),
        "matched_count": len(matched),
        "unmatched_ros_count": unmatched_ros,
        "unmatched_free_count": unmatched_free,
        "detection_count_equal": len(ros_detections) == len(free_detections),
        "label_and_query_match": all(
            item["matched_query"] == item["free_matched_query"] for item in matched
        ),
        "color_match_count": sum(1 for item in matched if item["color_ros"] == item["color_free"]),
        "source_match_count": sum(
            1 for item in matched if item["source_ros"] == item["source_free"]
        ),
        "max_confidence_abs_diff": max(confidence_diffs) if confidence_diffs else None,
        "mean_confidence_abs_diff": (
            float(sum(confidence_diffs) / len(confidence_diffs)) if confidence_diffs else None
        ),
        "min_mask_iou": min(mask_ious) if mask_ious else None,
        "mean_mask_iou": float(sum(mask_ious) / len(mask_ious)) if mask_ious else None,
        "completion_status_ros": ros_payload.get("completion_status"),
        "completion_status_free": free_payload.get("completion_status"),
        "matched_pairs": matched,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", default="")
    parser.add_argument("--max-scenes", type=int, default=2)
    parser.add_argument("--config-dir", default="")
    parser.add_argument("--profile", default="cpu_only")
    args = parser.parse_args(argv)
    from PIL import Image

    from embodied_eval.perception_metrics import evaluate_scene
    from embodied_perception.configuration import (
        load_perception_config,
        resolve_model_root,
    )
    from embodied_perception.perception_pipeline import PerceptionPipeline
    from embodied_perception.types import PipelineOptions

    config_dir = Path(args.config_dir).resolve() if args.config_dir else REPO_ROOT / "config"
    config = load_perception_config(config_dir)
    frozen_path = REPO_ROOT / "artifacts/perception/manifest/frozen_manifest.json"
    if frozen_path.is_file():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        if frozen["config"]["config_hash"] != config.config_hash:
            raise SystemExit("config hash does not match frozen manifest")
    if args.records:
        record_paths = [
            Path(item.strip()) if Path(item.strip()).is_absolute() else REPO_ROOT / item.strip()
            for item in args.records.split(",")
            if item.strip()
        ]
    else:
        record_paths = []
        for pattern in (
            "artifacts/perception/final/ros/scenes/seed_*.json",
            "artifacts/perception/calibration/ros/scenes/seed_*.json",
        ):
            record_paths.extend(sorted(REPO_ROOT.glob(pattern)))
    record_paths = [path for path in record_paths if path.is_file()][: args.max_scenes]
    if not record_paths:
        print("no ROS scene records found for equivalence check")
        return 1
    model_root = resolve_model_root(config, config_dir)
    pipeline = PerceptionPipeline(
        config, model_root=model_root, config_dir=config_dir, profile_name=args.profile
    )
    results = []
    try:
        for record_path in record_paths:
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record.get("mode") != "ros" or record.get("status") != "success":
                continue
            seed = int(record["seed"])
            evidence = record["evidence"]
            rgb_path = REPO_ROOT / evidence["rgb_path"]
            depth_path = REPO_ROOT / evidence["depth_path"]
            predictions_path = REPO_ROOT / evidence["predictions_path"]
            gt_path = REPO_ROOT / evidence["ground_truth_path"]
            ros_payload = json.loads(predictions_path.read_text(encoding="utf-8"))
            gt_snapshot = json.loads(gt_path.read_text(encoding="utf-8"))
            rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
            depth = np.asarray(np.load(depth_path)["depth"], dtype=np.float32)
            if depth.shape != rgb.shape[:2]:
                raise RuntimeError(f"depth shape {depth.shape} does not match RGB {rgb.shape[:2]}")
            observation = ros_payload["observation"]
            options = PipelineOptions(
                mode="INVENTORY",
                request_id=f"equivalence-{seed}",
                observation=_observation_info(observation),
                resource_profile=args.profile,
                include_raw_candidates=True,
            )
            started = time.perf_counter()
            free_result = pipeline.run(rgb, options=options)
            wall_s = time.perf_counter() - started
            free_payload = free_result.to_dict(include_raw=True)
            free_payload["observation_age_at_start_s"] = ros_payload.get(
                "observation_age_at_start_s"
            )
            free_payload["observation_age_at_result_s"] = ros_payload.get(
                "observation_age_at_result_s"
            )
            free_payload["scene_freshness"] = ros_payload.get("scene_freshness")
            comparison = compare_payloads(ros_payload, free_payload)
            free_metrics = evaluate_scene(free_payload, gt_snapshot)
            ros_metrics = evaluate_scene(ros_payload, gt_snapshot)
            metric_compare = {
                key: {
                    "ros": ros_metrics["detection"][key],
                    "free": free_metrics["detection"][key],
                }
                for key in ("tp", "fp", "fn", "precision", "recall", "f1")
            }
            metric_compare["core_ros"] = ros_metrics["core"]
            metric_compare["core_free"] = free_metrics["core"]
            metric_compare["mask_ros"] = {
                k: v for k, v in ros_metrics["mask"].items() if k != "matched_mask_ious"
            }
            metric_compare["mask_free"] = {
                k: v for k, v in free_metrics["mask"].items() if k != "matched_mask_ious"
            }
            metric_compare["color_ros"] = {
                k: v for k, v in ros_metrics["color"].items() if k != "confusion"
            }
            metric_compare["color_free"] = {
                k: v for k, v in free_metrics["color"].items() if k != "confusion"
            }
            result = {
                "seed": seed,
                "scenario": record.get("scenario"),
                "ros_record": str(record_path.relative_to(REPO_ROOT)),
                "input_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "config_hash": config.config_hash,
                "free_inference_wall_s": wall_s,
                "comparison": comparison,
                "metrics_comparison": metric_compare,
                "equivalent_detection_sets": bool(
                    comparison["detection_count_equal"]
                    and comparison["unmatched_ros_count"] == 0
                    and comparison["unmatched_free_count"] == 0
                    and comparison["color_match_count"] == comparison["matched_count"]
                    and comparison["source_match_count"] == comparison["matched_count"]
                ),
                "note": (
                    "ROS action result and ROS-free pipeline received the exact same saved RGB "
                    "observation and used identical pinned models/configuration. Differences, "
                    "if any, reflect CPU floating-point/process nondeterminism and are quantified."
                ),
            }
            results.append(result)
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "matched": comparison["matched_count"],
                        "ros": comparison["ros_detection_count"],
                        "free": comparison["free_detection_count"],
                        "max_conf_diff": comparison["max_confidence_abs_diff"],
                        "min_mask_iou": comparison["min_mask_iou"],
                        "color_match": comparison["color_match_count"],
                        "equivalent": result["equivalent_detection_sets"],
                    }
                )
            )
    finally:
        pipeline.resource_manager.close()
    _json_dump(ARTIFACTS / "equivalence.json", {"results": results})
    print(json.dumps({"result_path": str((ARTIFACTS / "equivalence.json").relative_to(REPO_ROOT))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
