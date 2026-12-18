#!/usr/bin/env python3
"""Targeted open-vocabulary query validation with real pretrained models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "src/embodied_perception",
    "src/embodied_eval",
    "src/embodied_sim",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

ARTIFACTS = REPO_ROOT / "artifacts/perception/targeted"
PROTOCOL_VERSION = 1
MIN_VISIBLE_PX = 16

COLORS = (
    "red",
    "green",
    "blue",
    "yellow",
    "orange",
    "purple",
    "cyan",
    "pink",
    "brown",
    "white",
    "black",
    "gray",
)
LONG_QUERY_SHAPES = (
    "cube",
    "cylinder",
    "container",
    "rectangular block",
    "cup",
    "tray",
    "marked region",
)

TARGETED_REQUESTS = (
    {
        "request_id": "targeted_1011_novel_absent_unsupported",
        "seed": 1011,
        "scenario": "basic_pick_place",
        "queries": ["red cube", "blue cylinder", "yellow cylinder", "purple elephant"],
        "description": "novel referring phrases, absent-object query, unsupported phrase",
    },
    {
        "request_id": "targeted_1012_targeted_and_ambiguous",
        "seed": 1012,
        "scenario": "sorting",
        "queries": ["red cube", "blue container", "small cylinder", "small cube"],
        "description": "targeted referring phrases and ambiguous similar-object queries",
    },
    {
        "request_id": "targeted_1013_fruit_and_block",
        "seed": 1013,
        "scenario": "cluttered_scene",
        "queries": ["orange fruit", "small green rectangular block"],
        "description": "novel fruit-like and descriptive block phrases",
    },
    {
        "request_id": "targeted_1014_cup_and_irregular",
        "seed": 1014,
        "scenario": "object_library_showcase",
        "queries": ["white cup", "purple irregular object"],
        "description": "novel container/irregular object phrases",
    },
    {
        "request_id": "targeted_1050_ambiguous_cubes",
        "seed": 1050,
        "scenario": "stacking",
        "queries": ["small cube"],
        "description": "ambiguous query matching multiple similar cubes",
    },
    {
        "request_id": "targeted_1015_long_batch",
        "seed": 1015,
        "scenario": "basic_pick_place",
        "queries": [f"{c} {s}" for c in COLORS for s in LONG_QUERY_SHAPES],
        "description": "long query set exceeding one Grounding DINO text batch",
    },
)


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _render_scene(scenario: str, seed: int) -> dict[str, Any]:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image

    from embodied_sim.privileged import GroundTruthProvider
    from embodied_sim.rendering import CameraRenderer
    from embodied_sim.sim_world import SimWorld

    world = SimWorld(scenario_name=scenario, seed=seed, camera_rate_hz=0.0)
    snapshot = world.create_render_snapshot()
    renderer = CameraRenderer(world.model, world.camera_cfg, world.calibration)
    try:
        frame = renderer.render(snapshot)
    finally:
        renderer.close()
    gt_snapshot = GroundTruthProvider(world).get_ground_truth_masks(
        snapshot_qpos=snapshot.qpos, reset_generation=0, include_regions=True
    )
    image = Image.fromarray(frame.rgb)
    return {
        "world": world,
        "frame": frame,
        "snapshot": snapshot,
        "gt_snapshot": gt_snapshot,
        "rgb": np.ascontiguousarray(frame.rgb),
        "depth": np.ascontiguousarray(frame.depth, dtype=np.float32),
        "image": image,
    }


def _gt_visible(gt_snapshot: dict[str, Any], metrics_module: Any) -> list[dict[str, Any]]:
    width = int(gt_snapshot["width"])
    height = int(gt_snapshot["height"])
    visible = []
    for obj in gt_snapshot["objects"]:
        mask = metrics_module.decode_mask_rle(obj["mask_rle_counts"], width, height)
        area = int(mask.sum())
        visibility = str(obj.get("visibility_group", "VISIBLE")).upper()
        if area < MIN_VISIBLE_PX or visibility not in ("VISIBLE", "PARTIALLY_OCCLUDED"):
            continue
        ys, xs = np.where(mask)
        visible.append(
            {
                "object_id": obj["object_id"],
                "label": obj.get("label", ""),
                "category": str(obj["category"]).lower(),
                "color": metrics_module.normalize_gt_color(obj.get("color", "")),
                "bbox_xyxy": (
                    float(xs.min()),
                    float(ys.min()),
                    float(xs.max() + 1),
                    float(ys.max() + 1),
                ),
                "mask_area_px": area,
                "visibility_group": visibility,
            }
        )
    return visible


def _evaluate_query(
    *,
    query: dict[str, Any],
    query_index: int,
    detections: list[dict[str, Any]],
    gt_visible: list[dict[str, Any]],
    gt_snapshot: dict[str, Any],
    payload: dict[str, Any],
    metrics_module: Any,
) -> dict[str, Any]:
    canonical = str(query.get("canonical_category", "unknown"))
    requested_color = query.get("requested_color")
    query_detections = [
        detection
        for detection in detections
        if detection.get("query_index") is None
        and query.get("original") in str(detection.get("matched_query", ""))
        or detection.get("query_index") == query_index
    ]
    if canonical not in ("unknown",):
        expected_gt = [
            gt
            for gt in gt_visible
            if metrics_module.categories_compatible(canonical, gt["category"])
            and (requested_color is None or gt["color"] == requested_color)
        ]
    else:
        expected_gt = []
    # Greedy one-to-one matching by bbox IoU >= 0.5 for reporting.
    pairs: list[dict[str, Any]] = []
    used_gt: set[str] = set()
    used_det: set[str] = set()
    candidates = []
    for detection in query_detections:
        for gt in expected_gt:
            iou = metrics_module.box_iou(
                tuple(float(v) for v in detection["bbox_xyxy"]), gt["bbox_xyxy"]
            )
            if iou >= 0.5:
                candidates.append((iou, detection["detection_id"], gt["object_id"]))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    detection_by_id = {d["detection_id"]: d for d in query_detections}
    gt_by_id = {g["object_id"]: g for g in expected_gt}
    for iou, det_id, gt_id in candidates:
        if det_id in used_det or gt_id in used_gt:
            continue
        used_det.add(det_id)
        used_gt.add(gt_id)
        detection = detection_by_id[det_id]
        gt = gt_by_id[gt_id]
        pairs.append(
            {
                "detection_id": det_id,
                "gt_object_id": gt_id,
                "gt_category": gt["category"],
                "gt_color": gt["color"],
                "predicted_label": detection["label"],
                "predicted_color": (detection.get("color") or {}).get("label"),
                "confidence": float(detection["confidence"]),
                "box_iou": float(iou),
                "correct_category": bool(
                    metrics_module.categories_compatible(detection["label"], gt["category"])
                ),
                "correct_color": bool((detection.get("color") or {}).get("label") == gt["color"]),
                "mask_valid": bool(detection.get("mask_valid")),
                "mask_area_px": int(detection.get("mask_area_px", 0)),
                "source": str(detection.get("source", "")),
            }
        )
    correct_matches = [pair for pair in pairs if pair["correct_category"]]
    incorrect_matches = [
        {
            "detection_id": detection["detection_id"],
            "label": detection["label"],
            "confidence": float(detection["confidence"]),
            "bbox_xyxy": detection["bbox_xyxy"],
            "reason": "no_matching_gt_or_wrong_category",
        }
        for detection in query_detections
        if detection["detection_id"] not in used_det
    ]
    missing = [
        {
            "gt_object_id": gt["object_id"],
            "category": gt["category"],
            "color": gt["color"],
        }
        for gt in expected_gt
        if gt["object_id"] not in used_gt
    ]
    ambiguity = metrics_module.evaluate_query_ambiguity_against_gt(
        payload,
        gt_snapshot,
        query=str(query["original"]),
        canonical_category=canonical,
        requested_color=requested_color,
    )
    return {
        "query": str(query["original"]),
        "formatted_query": str(query.get("formatted_phrase", "")),
        "canonical_category": canonical,
        "requested_color": requested_color,
        "batch_index": int(query.get("batch_index", -1)),
        "token_count": int(query.get("token_count", 0)),
        "detections": [
            {
                "detection_id": d["detection_id"],
                "label": d["label"],
                "confidence": float(d["confidence"]),
                "bbox_xyxy": d["bbox_xyxy"],
                "mask_valid": bool(d.get("mask_valid")),
                "mask_area_px": int(d.get("mask_area_px", 0)),
                "color": d.get("color"),
                "ambiguity": d.get("ambiguity"),
                "source": d.get("source"),
            }
            for d in query_detections
        ],
        "correct_matches": correct_matches,
        "incorrect_matches": incorrect_matches,
        "missing_detections": missing,
        "expected_visible_gt_count": len(expected_gt),
        "ambiguity": ambiguity,
    }


def run_request(
    request_spec: dict[str, Any],
    *,
    config: Any,
    pipeline: Any,
    output_dir: Path,
    metrics_module: Any,
    rgb_cache: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    from embodied_perception.debug_visualization import render_debug_image
    from embodied_perception.types import ObservationInfo, PipelineOptions

    seed = int(request_spec["seed"])
    scenario = str(request_spec["scenario"])
    key = (scenario, seed)
    if key not in rgb_cache:
        rgb_cache[key] = _render_scene(scenario, seed)
    rendered = rgb_cache[key]
    world = rendered["world"]
    frame = rendered["frame"]
    rgb = rendered["rgb"]
    depth = rendered["depth"]
    gt_snapshot = rendered["gt_snapshot"]
    calibration = world.calibration.camera_info()
    valid = np.isfinite(depth) & (depth > 0.0)
    observation = ObservationInfo(
        observation_id=f"obs-targeted-{seed}",
        stamp_sim_s=float(frame.stamp_sim_s),
        frame_id=world.calibration.frame_id,
        optical_frame_id=world.calibration.optical_frame_id,
        width=world.calibration.width,
        height=world.calibration.height,
        reset_generation=0,
        received_wall_s=time.monotonic(),
        color_camera_info=calibration,
        depth_camera_info=calibration,
        depth_valid_pixels=int(valid.sum()),
        depth_invalid_pixels=int((~valid).sum()),
        depth_min_m=float(depth[valid].min()) if valid.any() else 0.0,
        depth_max_m=float(depth.max()),
    )
    options = PipelineOptions(
        mode="TARGETED",
        request_id=str(request_spec["request_id"]),
        observation=observation,
        resource_profile="cpu_only",
        include_raw_candidates=True,
        observation_age_at_start_s=0.0,
    )
    started = time.perf_counter()
    result = pipeline.run(rgb, queries=list(request_spec["queries"]), options=options)
    wall_s = time.perf_counter() - started
    payload = result.to_dict(include_raw=True)
    rgb_path = output_dir / f"{request_spec['request_id']}_input_rgb.png"
    rendered["image"].save(rgb_path)
    debug_path = output_dir / f"{request_spec['request_id']}_debug.png"
    if result.success:
        debug_rgb = render_debug_image(rgb, payload, config)
        from PIL import Image

        Image.fromarray(debug_rgb).save(debug_path)
    result_path = output_dir / f"{request_spec['request_id']}_predictions.json"
    _json_dump(result_path, payload)
    gt_path = output_dir / f"{request_spec['request_id']}_ground_truth.json"
    _json_dump(gt_path, gt_snapshot)
    gt_visible = _gt_visible(gt_snapshot, metrics_module)
    query_evaluations = []
    detections = payload.get("detections", [])
    processed_queries = payload.get("processed_queries", [])
    for index, query in enumerate(processed_queries):
        query_evaluations.append(
            _evaluate_query(
                query=query,
                query_index=index,
                detections=detections,
                gt_visible=gt_visible,
                gt_snapshot=gt_snapshot,
                payload=payload,
                metrics_module=metrics_module,
            )
        )
    evaluation = {
        "request_id": request_spec["request_id"],
        "description": request_spec.get("description", ""),
        "seed": seed,
        "scenario": scenario,
        "queries_requested": list(request_spec["queries"]),
        "query_count_requested": len(request_spec["queries"]),
        "query_count_processed": len(processed_queries),
        "query_batch_count": len(payload.get("query_batches", [])),
        "query_batches": payload.get("query_batches", []),
        "result_completion_status": payload.get("completion_status"),
        "result_success": bool(payload.get("success")),
        "failure_code": payload.get("failure_code"),
        "failure_message": payload.get("failure_message"),
        "detection_count": len(detections),
        "wall_duration_s": wall_s,
        "stage_timings_s": payload.get("stage_timings_s", {}),
        "pipeline_stats": payload.get("pipeline_stats", {}),
        "queries": query_evaluations,
        "evidence": {
            "input_rgb": str(rgb_path.relative_to(REPO_ROOT)),
            "debug_image": str(debug_path.relative_to(REPO_ROOT)) if debug_path.is_file() else None,
            "predictions": str(result_path.relative_to(REPO_ROOT)),
            "ground_truth": str(gt_path.relative_to(REPO_ROOT)),
        },
    }
    return evaluation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", default="")
    parser.add_argument("--model-root", default="")
    parser.add_argument("--profile", default="cpu_only")
    parser.add_argument("--max-requests", type=int, default=0)
    parser.add_argument("--request-id", default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    from embodied_eval import perception_metrics as metrics_module
    from embodied_perception.configuration import (
        load_perception_config,
        resolve_model_root,
    )
    from embodied_perception.perception_pipeline import PerceptionPipeline

    config_dir = Path(args.config_dir).resolve() if args.config_dir else REPO_ROOT / "config"
    config = load_perception_config(config_dir)
    frozen_path = REPO_ROOT / "artifacts/perception/manifest/frozen_manifest.json"
    if frozen_path.is_file():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        if frozen["config"]["config_hash"] != config.config_hash:
            raise SystemExit(
                "current config hash does not match frozen manifest; re-freeze before targeted validation"
            )
    else:
        print("WARNING: frozen manifest missing; running targeted validation without freeze check")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    output_dir = ARTIFACTS
    model_root = (
        Path(args.model_root).resolve()
        if args.model_root
        else resolve_model_root(config, config_dir)
    )
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "config_hash": config.config_hash,
        "requests": list(TARGETED_REQUESTS),
    }
    manifest["manifest_hash"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _json_dump(output_dir / "manifest.json", manifest)
    selected = list(TARGETED_REQUESTS)
    if args.request_id:
        selected = [r for r in selected if r["request_id"] == args.request_id]
    pipeline = PerceptionPipeline(
        config,
        model_root=model_root,
        config_dir=config_dir,
        profile_name=args.profile,
    )
    results: list[dict[str, Any]] = []
    rgb_cache: dict[tuple[str, int], dict[str, Any]] = {}
    try:
        processed = 0
        for spec in selected:
            if args.max_requests and processed >= int(args.max_requests):
                break
            result_path = output_dir / f"{spec['request_id']}_evaluation.json"
            if result_path.is_file() and not args.force:
                evaluation = json.loads(result_path.read_text(encoding="utf-8"))
                if evaluation.get("config_hash") == config.config_hash:
                    results.append(evaluation)
                    print(
                        json.dumps(
                            {
                                "event": "skip_completed",
                                "request_id": spec["request_id"],
                            }
                        ),
                        flush=True,
                    )
                    continue
            print(
                json.dumps(
                    {
                        "event": "targeted_request_start",
                        "request_id": spec["request_id"],
                        "seed": spec["seed"],
                        "scenario": spec["scenario"],
                        "query_count": len(spec["queries"]),
                        "rss_mib": round(
                            __import__("psutil").Process().memory_info().rss / (1024 * 1024), 2
                        ),
                    }
                ),
                flush=True,
            )
            evaluation = run_request(
                spec,
                config=config,
                pipeline=pipeline,
                output_dir=output_dir,
                metrics_module=metrics_module,
                rgb_cache=rgb_cache,
            )
            evaluation["config_hash"] = config.config_hash
            evaluation["protocol_version"] = PROTOCOL_VERSION
            evaluation["model_info"] = pipeline.registry.base_metadata()
            _json_dump(output_dir / f"{spec['request_id']}_evaluation.json", evaluation)
            results.append(evaluation)
            processed += 1
            print(
                json.dumps(
                    {
                        "event": "targeted_request_complete",
                        "request_id": spec["request_id"],
                        "success": evaluation["result_success"],
                        "completion_status": evaluation["result_completion_status"],
                        "batches": evaluation["query_batch_count"],
                        "detections": evaluation["detection_count"],
                        "wall_s": round(evaluation["wall_duration_s"], 2),
                    }
                ),
                flush=True,
            )
    finally:
        try:
            pipeline.resource_manager.close()
        except Exception:  # noqa: BLE001
            pass
    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "config_hash": config.config_hash,
        "request_count": len(results),
        "requests": [
            {
                "request_id": item["request_id"],
                "seed": item["seed"],
                "scenario": item["scenario"],
                "query_count_requested": item["query_count_requested"],
                "query_count_processed": item["query_count_processed"],
                "query_batch_count": item["query_batch_count"],
                "result_success": item["result_success"],
                "completion_status": item["result_completion_status"],
                "detection_count": item["detection_count"],
                "wall_duration_s": item["wall_duration_s"],
                "queries": [
                    {
                        "query": q["query"],
                        "formatted_query": q["formatted_query"],
                        "canonical_category": q["canonical_category"],
                        "detection_count": len(q["detections"]),
                        "correct_match_count": len(q["correct_matches"]),
                        "incorrect_match_count": len(q["incorrect_matches"]),
                        "missing_detection_count": len(q["missing_detections"]),
                        "expected_visible_gt_count": q["expected_visible_gt_count"],
                        "ambiguity_outcome": q["ambiguity"]["outcome"],
                        "observed_ambiguous": q["ambiguity"]["observed_ambiguous"],
                        "expected_ambiguous": q["ambiguity"]["expected_ambiguous"],
                    }
                    for q in item["queries"]
                ],
            }
            for item in results
        ],
    }
    _json_dump(ARTIFACTS / "summary.json", summary)
    print(json.dumps({"summary_path": str((ARTIFACTS / "summary.json").relative_to(REPO_ROOT))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
