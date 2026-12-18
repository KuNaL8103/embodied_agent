#!/usr/bin/env python3
"""Resumable perception validation runner with frozen manifests and metrics.

Evaluation-only tooling. It uses camera-derived RGB-D observations and
independent evaluator instance masks; autonomous perception components never
import this script. Evidence is written under the gitignored artifacts/ tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "src/embodied_perception",
    "src/embodied_eval",
    "src/embodied_sim",
    "src/embodied_sim/../embodied_sim",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

ARTIFACTS = REPO_ROOT / "artifacts/perception"
MANIFEST_DIR = ARTIFACTS / "manifest"

CALIBRATION_SEEDS = (
    1001,
    1002,
    1003,
    1004,
    1005,
    1006,
    1007,
    1008,
    1009,
    1010,
    1021,
    1027,
    1035,
    1043,
    1046,
    1047,
    1051,
    1053,
    1055,
    1057,
)
CALIBRATION_SCENARIOS = (
    "basic_pick_place",
    "sorting",
    "cluttered_scene",
    "object_library_showcase",
    "spatial_placement",
    "stacking",
    "pushing",
    "obstacle_scene",
    "basic_pick_place",
    "cluttered_scene",
    "basic_pick_place",
    "sorting",
    "cluttered_scene",
    "object_library_showcase",
    "basic_pick_place",
    "object_library_showcase",
    "spatial_placement",
    "stacking",
    "pushing",
    "obstacle_scene",
)
FINAL_PATTERN = [
    "basic_pick_place",
    "sorting",
    "cluttered_scene",
    "object_library_showcase",
] * 8 + ["spatial_placement", "stacking", "pushing", "obstacle_scene"] * 2
HELD_OUT_MIN = 9001
HELD_OUT_MAX = 9100
EVALUATION_PROTOCOL_VERSION = 1
MIN_VISIBLE_PX = 16


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _load_development_seeds() -> list[int]:
    splits = yaml.safe_load((REPO_ROOT / "benchmarks/splits.yaml").read_text(encoding="utf-8"))
    seeds = [int(v) for v in splits["splits"]["development"]["seeds"]]
    held_out = [int(v) for v in splits["splits"]["held_out"]["seeds"]]
    assert set(seeds).isdisjoint(set(held_out))
    return seeds


def build_manifest(split: str) -> dict[str, Any]:
    development = _load_development_seeds()
    if split == "calibration":
        seeds = list(CALIBRATION_SEEDS)
        scenarios = list(CALIBRATION_SCENARIOS)
    elif split == "final":
        calibration = set(CALIBRATION_SEEDS)
        seeds = sorted(seed for seed in development if seed not in calibration)
        scenarios = list(FINAL_PATTERN)
    else:
        raise ValueError(f"unknown split {split!r}")
    if len(seeds) != len(set(seeds)):
        raise ValueError("manifest seeds contain duplicates")
    if len(seeds) != len(scenarios):
        raise ValueError(
            f"scenario assignment count {len(scenarios)} does not match seed count {len(seeds)}"
        )
    if split == "final" and len(seeds) != 40:
        raise ValueError(f"final manifest must contain exactly 40 seeds, got {len(seeds)}")
    if any(HELD_OUT_MIN <= seed <= HELD_OUT_MAX for seed in seeds):
        raise ValueError("held-out seed detected in development manifest")
    if set(seeds) & set(range(HELD_OUT_MIN, HELD_OUT_MAX + 1)):
        raise ValueError("held-out seed range touched")
    cases = [
        {
            "scene_index": index,
            "seed": int(seed),
            "scenario": str(scenario),
            "split": split,
            "sensor_profile": "rgbd_640x480_default_ros_topics",
        }
        for index, (seed, scenario) in enumerate(zip(seeds, scenarios, strict=True))
    ]
    payload = {
        "protocol_version": EVALUATION_PROTOCOL_VERSION,
        "split": split,
        "development_seed_pool": "benchmarks/splits.yaml development 1001-1060",
        "held_out_seeds_excluded": True,
        "held_out_range": [HELD_OUT_MIN, HELD_OUT_MAX],
        "seed_count": len(cases),
        "seeds": [case["seed"] for case in cases],
        "cases": cases,
        "evaluation_definitions": {
            "primary_iou_threshold": 0.5,
            "min_visible_px": MIN_VISIBLE_PX,
            "visible_eligibility": "mask_area_px >= min_visible_px and visibility_group in "
            "{VISIBLE, PARTIALLY_OCCLUDED}",
            "category_normalization": "perception.yaml canonical phrases; generic block matches "
            "cube/rectangular_block for family metrics",
            "matching": "one-to-one maximum-cardinality maximum-IoU (Hungarian) with category "
            "compatibility and IoU >= 0.5",
            "gt_masks": "MuJoCo evaluator-only instance segmentation rendered from the exact "
            "observation snapshot",
        },
    }
    payload["manifest_hash"] = _canonical_hash(payload)
    return payload


def _canonical_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _config_snapshot(config_dir: Path, profile_name: str) -> dict[str, Any]:
    perception_path = config_dir / "perception.yaml"
    profile_path = config_dir / "profiles" / f"{profile_name}.yaml"
    files = [
        perception_path,
        profile_path,
        config_dir / "cameras.yaml",
        config_dir / "objects.yaml",
    ]
    file_hashes = {}
    for path in files:
        if path.is_file():
            file_hashes[str(path.relative_to(config_dir))] = _sha256_bytes(path.read_bytes())
    from embodied_perception.configuration import load_perception_config

    config = load_perception_config(config_dir)
    return {
        "config_hash": config.config_hash,
        "profile": profile_name,
        "config_dir": str(config_dir),
        "file_sha256": file_hashes,
        "detector_model_id": config.detection.model_id,
        "detector_revision": config.detection.revision,
        "segmenter_model_id": config.segmentation.model_id,
        "segmenter_revision": config.segmentation.revision,
        "query_inventory_vocabulary": list(config.inventory_vocabulary),
        "thresholds": {
            "box_threshold": config.detection.box_threshold,
            "text_threshold": config.detection.text_threshold,
            "category_box_thresholds": dict(config.detection.category_box_thresholds),
            "min_bbox_area_px": config.detection.min_bbox_area_px,
            "max_bbox_area_fraction": config.detection.max_bbox_area_fraction,
            "category_max_aspect_ratio": dict(config.detection.category_max_aspect_ratio),
            "min_mask_area_px": config.segmentation.min_mask_area_px,
            "min_mask_quality": config.segmentation.min_mask_quality,
            "min_mask_inside_box_fraction": config.segmentation.min_mask_inside_box_fraction,
            "max_mask_area_fraction": config.segmentation.max_mask_area_fraction,
        },
        "duplicate_policy": {
            "box_iou_threshold": config.duplicates.box_iou_threshold,
            "mask_iou_threshold": config.duplicates.mask_iou_threshold,
            "same_synonym_group_only": config.duplicates.same_synonym_group_only,
            "preserve_nested_containers": config.duplicates.preserve_nested_containers,
            "nested_max_area_ratio": config.duplicates.nested_max_area_ratio,
        },
        "region_detector": {
            "enabled": config.region.enabled,
            "backend": config.region.backend,
            "hue_bands_deg": {
                k: list(map(list, v)) for k, v in config.region.hue_bands_deg.items()
            },
        },
        "color_classifier": {
            "erosion_pixels": config.color.erosion_pixels,
            "mixed_color_min_fraction": config.color.mixed_color_min_fraction,
            "color_confidence_min": config.color.color_confidence_min,
            "palette": {k: list(v) for k, v in sorted(config.color.palette.items())},
        },
    }


def command_manifest(args: argparse.Namespace) -> int:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("calibration", "final"):
        payload = build_manifest(split)
        _json_dump(MANIFEST_DIR / f"{split}_manifest.json", payload)
        print(
            f"wrote {split} manifest: {payload['seed_count']} scenes hash={payload['manifest_hash']}"
        )
    return 0


def command_freeze(args: argparse.Namespace) -> int:
    config_dir = Path(args.config_dir).resolve() if args.config_dir else REPO_ROOT / "config"
    profile = args.profile or "cpu_only"
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest_paths = {}
    for split in ("calibration", "final"):
        payload = build_manifest(split)
        path = MANIFEST_DIR / f"{split}_manifest.json"
        _json_dump(path, payload)
        manifest_paths[split] = {
            "path": str(path.relative_to(REPO_ROOT)),
            "manifest_hash": payload["manifest_hash"],
            "seed_count": payload["seed_count"],
        }
    frozen = {
        "protocol_version": EVALUATION_PROTOCOL_VERSION,
        "frozen_at_unix": time.time(),
        "config": _config_snapshot(config_dir, profile),
        "manifests": manifest_paths,
        "model_revisions": {
            "detector": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
            "segmenter": "de431c4043854a71d8101e17995dfe596bf101a5",
        },
        "min_visible_px": MIN_VISIBLE_PX,
    }
    frozen["frozen_hash"] = _canonical_hash(frozen)
    _json_dump(MANIFEST_DIR / "frozen_manifest.json", frozen)
    print(
        "frozen configuration hash="
        f"{frozen['config']['config_hash']} frozen_hash={frozen['frozen_hash']}"
    )
    return 0


def verify_frozen_config(config: Any, profile: str) -> dict[str, Any]:
    frozen_path = MANIFEST_DIR / "frozen_manifest.json"
    if not frozen_path.is_file():
        raise RuntimeError("frozen manifest missing; run freeze before final evaluation")
    frozen = _json_load(frozen_path)
    if frozen["config"]["config_hash"] != config.config_hash:
        raise RuntimeError(
            "current perception configuration hash does not match frozen manifest: "
            f"current={config.config_hash} frozen={frozen['config']['config_hash']}"
        )
    if frozen["config"]["profile"] != profile:
        raise RuntimeError(
            f"current profile {profile!r} does not match frozen profile "
            f"{frozen['config']['profile']!r}"
        )
    return frozen


# --------------------------------------------------------------- ROS-free run
def _read_meminfo() -> dict[str, float]:
    values: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] in (
                "MemTotal:",
                "MemAvailable:",
                "SwapTotal:",
                "SwapFree:",
            ):
                values[parts[0].rstrip(":")] = float(parts[1]) / 1024.0
    except OSError:
        pass
    return values


def _telemetry() -> dict[str, Any]:
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = None
    mem = _read_meminfo()
    gpu_temp = None
    gpu_used = None
    if shutil.which("nvidia-smi") is not None:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                gpu_temp = float(parts[0])
                gpu_used = float(parts[1])
        except Exception:  # noqa: BLE001
            pass
    return {
        "wall_time_unix": time.time(),
        "load_average": {"1m": load1, "5m": load5, "15m": load15},
        "mem_total_mib": mem.get("MemTotal"),
        "mem_available_mib": mem.get("MemAvailable"),
        "swap_total_mib": mem.get("SwapTotal"),
        "swap_free_mib": mem.get("SwapFree"),
        "gpu_temp_c": gpu_temp,
        "gpu_memory_used_mib": gpu_used,
        "cpu_thermal_telemetry": "unavailable_in_wsl2",
        "process_rss_mib": _process_rss_mib(),
    }


def _process_rss_mib() -> float:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:  # noqa: BLE001
        return 0.0


def _scene_paths(split: str, mode: str) -> dict[str, Path]:
    base = ARTIFACTS / split / mode
    return {
        "base": base,
        "scenes": base / "scenes",
        "attempts": base / "attempts",
        "predictions": base / "predictions",
        "ground_truth": base / "ground_truth",
        "metrics": base / "metrics",
        "observations": base / "observations",
    }


def _completed_scene_record(
    paths: dict[str, Path], seed: int, config_hash: str, *, retry_failed: bool
) -> dict[str, Any] | None:
    record_path = paths["scenes"] / f"seed_{seed}.json"
    if not record_path.is_file():
        return None
    try:
        record = _json_load(record_path)
    except (OSError, json.JSONDecodeError):
        return None
    if record.get("config_hash") != config_hash or int(record.get("seed", -1)) != int(seed):
        return None
    if record.get("status") == "failed" and retry_failed:
        return None
    return record


def _render_scene_ros_free(scenario: str, seed: int) -> dict[str, Any]:
    import cv2

    os.environ.setdefault("MUJOCO_GL", "egl")
    from embodied_sim.rendering import CameraRenderer
    from embodied_sim.sim_world import SimWorld

    world = SimWorld(scenario_name=scenario, seed=seed, camera_rate_hz=0.0)
    snapshot = world.create_render_snapshot()
    renderer = CameraRenderer(world.model, world.camera_cfg, world.calibration)
    try:
        frame = renderer.render(snapshot)
    finally:
        renderer.close()
    from embodied_eval.perception_metrics import decode_mask_rle
    from embodied_sim.privileged import GroundTruthProvider

    provider = GroundTruthProvider(world)
    gt_snapshot = provider.get_ground_truth_masks(
        snapshot_qpos=snapshot.qpos,
        reset_generation=0,
        include_regions=True,
    )
    qpos_hash = _sha256_bytes(np.ascontiguousarray(snapshot.qpos, dtype="<f8").tobytes())
    return {
        "world": world,
        "frame": frame,
        "snapshot": snapshot,
        "gt_snapshot": gt_snapshot,
        "qpos_sha256": qpos_hash,
        "rgb": np.ascontiguousarray(frame.rgb),
        "depth": np.ascontiguousarray(frame.depth, dtype=np.float32),
        "cv2_available": cv2 is not None,
        "decode_mask_rle": decode_mask_rle,
    }


def _run_scene_ros_free(
    *,
    case: dict[str, Any],
    split: str,
    config: Any,
    pipeline: Any,
    paths: dict[str, Path],
    attempt_index: int,
) -> dict[str, Any]:
    from PIL import Image

    from embodied_eval.perception_metrics import evaluate_scene
    from embodied_perception.types import ObservationInfo, PipelineOptions

    seed = int(case["seed"])
    scenario = str(case["scenario"])
    rendered = _render_scene_ros_free(scenario, seed)
    world = rendered["world"]
    frame = rendered["frame"]
    gt_snapshot = rendered["gt_snapshot"]
    rgb = rendered["rgb"]
    depth = rendered["depth"]
    stamp_sim_s = float(frame.stamp_sim_s)
    resolution = (int(world.calibration.width), int(world.calibration.height))
    observation_id = f"obs-g0-t{int(round(stamp_sim_s * 1e9))}"
    calibration_info = world.calibration.camera_info()
    valid = np.isfinite(depth) & (depth > 0.0)
    observation = ObservationInfo(
        observation_id=observation_id,
        stamp_sim_s=stamp_sim_s,
        frame_id=world.calibration.frame_id,
        optical_frame_id=world.calibration.optical_frame_id,
        width=resolution[0],
        height=resolution[1],
        reset_generation=0,
        received_wall_s=time.monotonic(),
        color_camera_info=dict(calibration_info),
        depth_camera_info=dict(calibration_info),
        depth_valid_pixels=int(valid.sum()),
        depth_invalid_pixels=int((~valid).sum()),
        depth_min_m=float(depth[valid].min()) if valid.any() else 0.0,
        depth_max_m=float(depth[valid].max()) if valid.any() else 0.0,
    )
    rgb_path = paths["observations"] / f"seed_{seed}_rgb.png"
    paths["observations"].mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(rgb_path)
    depth_path = paths["observations"] / f"seed_{seed}_depth.npz"
    np.savez_compressed(depth_path, depth=depth)
    gt_path = paths["ground_truth"] / f"seed_{seed}.json"
    _json_dump(gt_path, gt_snapshot)
    options = PipelineOptions(
        mode="INVENTORY",
        request_id=f"{split}-{seed}-inventory",
        resource_profile=pipeline.resource_manager.profile.profile,
        observation=observation,
        include_raw_candidates=True,
        observation_age_at_start_s=0.0,
    )
    started = time.perf_counter()
    result = pipeline.run(rgb, options=options)
    wall_s = time.perf_counter() - started
    result_payload = result.to_dict(include_raw=True)
    result_payload["observation_age_at_start_s"] = 0.0
    result_payload["observation_age_at_result_s"] = 0.0
    result_payload["scene_freshness"] = "CURRENT"
    predictions_path = paths["predictions"] / f"seed_{seed}.json"
    _json_dump(predictions_path, result_payload)
    metrics = evaluate_scene(
        result_payload,
        gt_snapshot,
        iou_threshold=0.5,
        min_visible_px=MIN_VISIBLE_PX,
    )
    metrics_path = paths["metrics"] / f"seed_{seed}.json"
    _json_dump(metrics_path, metrics)
    resource_snapshot = pipeline.resource_manager.measure_memory_mib()
    world_ok = rendered["qpos_sha256"] == _sha256_bytes(
        np.ascontiguousarray(rendered["snapshot"].qpos, dtype="<f8").tobytes()
    )
    status = "success" if result_payload.get("success") else "failed"
    return {
        "status": status,
        "seed": seed,
        "scenario": scenario,
        "split": split,
        "mode": "ros_free",
        "attempt": attempt_index,
        "config_hash": config.config_hash,
        "protocol_version": EVALUATION_PROTOCOL_VERSION,
        "observation_id": observation_id,
        "stamp_sim_s": stamp_sim_s,
        "reset_generation": 0,
        "frame_correspondence": {
            "method": "frozen SimWorld snapshot rendered once; RGB-D and evaluator masks share exact qpos",
            "qpos_sha256": rendered["qpos_sha256"],
            "observation_id": observation_id,
            "gt_matches_observation": bool(world_ok),
            "gt_matched_snapshot": bool(gt_snapshot.get("matched_snapshot", False)),
            "resolution": list(resolution),
        },
        "completion_status": result_payload.get("completion_status"),
        "success": bool(result_payload.get("success")),
        "failure_code": result_payload.get("failure_code"),
        "failure_message": result_payload.get("failure_message"),
        "stage_timings_s": result_payload.get("stage_timings_s", {}),
        "wall_duration_s": wall_s,
        "resource": {
            "pipeline_memory": resource_snapshot,
            "process_rss_mib": _process_rss_mib(),
            "telemetry": _telemetry(),
        },
        "detection_count": len(result_payload.get("detections", [])),
        "metrics_summary": {
            "visible_gt": metrics["gt_visible_instances"],
            "tp": metrics["detection"]["tp"],
            "fp": metrics["detection"]["fp"],
            "fn": metrics["detection"]["fn"],
            "core": metrics["core"],
            "color_conditional_accuracy": metrics["color"]["conditional_accuracy"],
        },
        "evidence": {
            "rgb_path": str(rgb_path.relative_to(REPO_ROOT)),
            "depth_path": str(depth_path.relative_to(REPO_ROOT)),
            "ground_truth_path": str(gt_path.relative_to(REPO_ROOT)),
            "predictions_path": str(predictions_path.relative_to(REPO_ROOT)),
            "metrics_path": str(metrics_path.relative_to(REPO_ROOT)),
        },
    }


def command_run_ros_free(args: argparse.Namespace) -> int:
    from embodied_perception.configuration import load_perception_config
    from embodied_perception.perception_pipeline import PerceptionPipeline

    config_dir = Path(args.config_dir).resolve() if args.config_dir else REPO_ROOT / "config"
    profile = args.profile or "cpu_only"
    config = load_perception_config(config_dir)
    if args.split == "final":
        verify_frozen_config(config, profile)
    manifest = build_manifest(args.split)
    manifest_path = MANIFEST_DIR / f"{args.split}_manifest.json"
    _json_dump(manifest_path, manifest)
    paths = _scene_paths(args.split, "ros_free")
    for value in paths.values():
        value.mkdir(parents=True, exist_ok=True)
    cases = manifest["cases"]
    if args.case_ids:
        wanted = {int(v) for v in args.case_ids.split(",") if v.strip()}
        cases = [case for case in cases if int(case["seed"]) in wanted]
    completed = 0
    processed = 0
    from embodied_perception.configuration import resolve_model_root

    model_root = (
        Path(args.model_root).resolve()
        if args.model_root
        else resolve_model_root(config, config_dir)
    )
    pipeline = PerceptionPipeline(
        config,
        model_root=model_root,
        config_dir=config_dir,
        profile_name=profile,
    )
    try:
        for case in cases:
            if args.max_scenes and processed >= int(args.max_scenes):
                break
            seed = int(case["seed"])
            existing = _completed_scene_record(
                paths, seed, config.config_hash, retry_failed=bool(args.retry_failed)
            )
            if existing is not None and not args.force:
                completed += 1
                print(
                    json.dumps(
                        {
                            "event": "skip_completed",
                            "seed": seed,
                            "status": existing.get("status"),
                            "completion_status": existing.get("completion_status"),
                        }
                    ),
                    flush=True,
                )
                continue
            attempt_index = 1
            attempts_dir = paths["attempts"]
            while (attempts_dir / f"seed_{seed}_attempt_{attempt_index}.json").exists():
                attempt_index += 1
            processed += 1
            print(
                json.dumps(
                    {
                        "event": "scene_start",
                        "seed": seed,
                        "scenario": case["scenario"],
                        "attempt": attempt_index,
                        "rss_mib": _process_rss_mib(),
                    }
                ),
                flush=True,
            )
            try:
                record = _run_scene_ros_free(
                    case=case,
                    split=args.split,
                    config=config,
                    pipeline=pipeline,
                    paths=paths,
                    attempt_index=attempt_index,
                )
            except Exception as exc:  # noqa: BLE001
                import traceback

                record = {
                    "status": "failed",
                    "seed": seed,
                    "scenario": case["scenario"],
                    "split": args.split,
                    "mode": "ros_free",
                    "attempt": attempt_index,
                    "config_hash": config.config_hash,
                    "protocol_version": EVALUATION_PROTOCOL_VERSION,
                    "completion_status": "FAILED",
                    "success": False,
                    "failure_code": type(exc).__name__,
                    "failure_message": str(exc),
                    "traceback": traceback.format_exc()[-4000:],
                    "evidence": {},
                }
            record["attempt_record_path"] = str(
                (paths["attempts"] / f"seed_{seed}_attempt_{attempt_index}.json").relative_to(
                    REPO_ROOT
                )
            )
            _json_dump(
                paths["attempts"] / f"seed_{seed}_attempt_{attempt_index}.json",
                {**record, "recorded_at_unix": time.time()},
            )
            _json_dump(paths["scenes"] / f"seed_{seed}.json", record)
            print(
                json.dumps(
                    {
                        "event": "scene_complete",
                        "seed": seed,
                        "status": record.get("status"),
                        "completion_status": record.get("completion_status"),
                        "detections": record.get("detection_count"),
                        "rss_mib": _process_rss_mib(),
                    }
                ),
                flush=True,
            )
            completed += 1
    finally:
        try:
            pipeline.resource_manager.close()
        except Exception:  # noqa: BLE001
            pass
    print(
        json.dumps(
            {
                "event": "batch_complete",
                "split": args.split,
                "processed_this_run": processed,
                "records_present": completed,
                "manifest_scene_count": manifest["seed_count"],
            }
        )
    )
    return 0


# ------------------------------------------------------------------ ROS run
class RosPerceptionSession:
    """Launch sim_node + perception_node (eval_mode=true) for evaluator use."""

    def __init__(
        self,
        *,
        scenario: str,
        seed: int,
        domain_id: int,
        config_dir: Path,
        profile: str,
        model_root: Path | None,
        log_path: Path,
    ) -> None:
        self.scenario = scenario
        self.seed = seed
        self.domain_id = domain_id
        self.config_dir = config_dir
        self.profile = profile
        self.model_root = model_root
        self.log_path = log_path
        self.process: subprocess.Popen[str] | None = None
        self.log_handle: Any = None
        self.node: Any = None
        self.executor: Any = None
        self._spin_thread: Any = None
        self._spin_stop = None
        self.reset_client: Any = None
        self.gt_client: Any = None
        self.action_client: Any = None
        self.latest: dict[str, Any] = {
            "clock_s": 0.0,
            "generation": None,
            "frames": {},
            "latest_frame_key": None,
            "debug_images": [],
            "feedback": [],
            "callback_counts": {"color": 0, "depth": 0, "color_info": 0, "depth_info": 0},
            "callback_errors": [],
        }
        self._lock = None

    def start(self, timeout_s: float = 75.0) -> None:
        import rclpy
        from diagnostic_msgs.msg import DiagnosticArray
        from rclpy.action import ActionClient
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import CameraInfo, Image

        from embodied_eval.client import GroundTruthClient
        from embodied_interfaces.action import DetectObjects
        from embodied_interfaces.srv import ResetScenario

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = self.log_path.open("w", encoding="utf-8")
        command = (
            "source scripts/env.sh && exec ros2 launch embodied_bringup perception.launch.py "
            f"scenario:={self.scenario} seed:={self.seed} headless:=true viewer:=false "
            "eval_mode:=true rtf:=1.0 camera_rate:=1.0 camera_width:=640 camera_height:=480 "
            f"config_dir:={self.config_dir} resource_profile:={self.profile} "
            f"model_root:={self.model_root or ''} include_motion:=false debug_image:=false "
            "perception_timeout:=180.0"
        )
        env = dict(os.environ)
        env["ROS_DOMAIN_ID"] = str(self.domain_id)
        self.process = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(REPO_ROOT),
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            env=env,
        )
        os.environ["ROS_DOMAIN_ID"] = str(self.domain_id)
        if not rclpy.ok():
            rclpy.init()
        self.node = Node(f"perception_eval_client_{os.getpid()}")
        self.reset_client = self.node.create_client(ResetScenario, "/sim/reset_scenario")
        self.gt_client = GroundTruthClient(self.node, "/sim_eval/get_ground_truth")
        self.action_client = ActionClient(self.node, DetectObjects, "/perception/detect")
        qos_sensor = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        qos_clock = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        import threading

        self._lock = threading.Lock()

        def on_clock(msg: Any) -> None:
            with self._lock:
                self.latest["clock_s"] = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9

        def on_diag(msg: Any) -> None:
            for status in msg.status:
                if str(status.name) != "simulation":
                    continue
                values = {str(kv.key): str(kv.value) for kv in status.values}
                raw = values.get("reset_generation")
                if raw is not None and raw != "":
                    with self._lock:
                        self.latest["generation"] = int(float(raw))

        def on_image(msg: Any, kind: str) -> None:
            from embodied_perception.image_utils import depth_from_float32_message_data
            from embodied_perception.ros_conversions import parse_rgb_image_message

            stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            key = int(round(stamp_s * 1_000_000_000))
            try:
                if kind == "color":
                    rgb, meta = parse_rgb_image_message(msg)
                    with self._lock:
                        self.latest["callback_counts"]["color"] += 1
                        entry = self.latest["frames"].setdefault(key, {})
                        entry["color"] = rgb
                        entry["stamp"] = meta["stamp_sim_s"]
                        entry["frame_id"] = meta["frame_id"]
                        entry["width"] = meta["width"]
                        entry["height"] = meta["height"]
                else:
                    depth = depth_from_float32_message_data(
                        msg.data,
                        encoding=str(msg.encoding),
                        width=int(msg.width),
                        height=int(msg.height),
                        step=int(msg.step),
                        is_bigendian=int(msg.is_bigendian),
                    )
                    with self._lock:
                        self.latest["callback_counts"]["depth"] += 1
                        entry = self.latest["frames"].setdefault(key, {})
                        entry["depth"] = depth
                with self._lock:
                    entry = self.latest["frames"].get(key, {})
                    if all(k in entry for k in ("color", "depth", "color_info", "depth_info")):
                        self.latest["latest_frame_key"] = key
                    if len(self.latest["frames"]) > 6:
                        for old_key in sorted(self.latest["frames"])[:-4]:
                            if old_key != self.latest["latest_frame_key"]:
                                self.latest["frames"].pop(old_key, None)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self.latest["callback_errors"].append(
                        f"image {kind}: {type(exc).__name__}: {exc}"
                    )

        def on_info(msg: Any, kind: str) -> None:
            from embodied_perception.ros_conversions import parse_camera_info_message

            info = parse_camera_info_message(msg)
            key = int(round(float(info["stamp_sim_s"]) * 1_000_000_000))
            with self._lock:
                self.latest["callback_counts"][
                    "color_info" if kind == "color" else "depth_info"
                ] += 1
                entry = self.latest["frames"].setdefault(key, {})
                entry["color_info" if kind == "color" else "depth_info"] = info
                if all(k in entry for k in ("color", "depth", "color_info", "depth_info")):
                    self.latest["latest_frame_key"] = key

        def on_debug(msg: Any) -> None:
            with self._lock:
                self.latest["debug_images"].append(msg)

        self.node.create_subscription(Clock, "/clock", on_clock, qos_clock)
        self.node.create_subscription(DiagnosticArray, "/diagnostics", on_diag, 10)
        self.node.create_subscription(
            Image, "/camera/color/image_raw", lambda m: on_image(m, "color"), qos_sensor
        )
        self.node.create_subscription(
            Image, "/camera/depth/image_raw", lambda m: on_image(m, "depth"), qos_sensor
        )
        self.node.create_subscription(
            CameraInfo,
            "/camera/color/camera_info",
            lambda m: on_info(m, "color"),
            qos_sensor,
        )
        self.node.create_subscription(
            CameraInfo,
            "/camera/depth/camera_info",
            lambda m: on_info(m, "depth"),
            qos_sensor,
        )
        self.node.create_subscription(Image, "/perception/debug_image", on_debug, qos_sensor)
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self._spin_stop = threading.Event()
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"perception launch exited early code={self.process.returncode}; log:\n"
                    f"{self.log_path.read_text(encoding='utf-8')}"
                )
            if (
                self.reset_client.service_is_ready()
                and self.action_client.server_is_ready()
                and self.gt_client.available(timeout_s=0.05)
            ):
                return
            time.sleep(0.05)
        raise TimeoutError(
            f"perception ROS stack did not become ready; log:\n{self.log_path.read_text()}"
        )

    def _spin_loop(self) -> None:
        import rclpy

        while not self._spin_stop.is_set() and rclpy.ok():
            try:
                self.executor.spin_once(timeout_sec=0.02)
            except Exception:  # noqa: BLE001
                if self._spin_stop.is_set() or not rclpy.ok():
                    break
                time.sleep(0.01)

    def wait_until(self, predicate: Any, timeout_s: float, description: str) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        raise TimeoutError(f"timed out waiting for {description}")

    def reset_scenario(self, scenario: str, seed: int) -> dict[str, Any]:
        from embodied_interfaces.srv import ResetScenario

        request = ResetScenario.Request()
        request.scenario_id = scenario
        request.seed = int(seed)
        request.enable_eval_mode = True
        future = self.reset_client.call_async(request)
        self.wait_until(lambda: future.done(), 20.0, "reset scenario service")
        response = future.result()
        import re

        match = re.search(r"generation (\d+)->(\d+)", str(response.message))
        new_generation = int(match.group(2)) if match else None
        time_match = re.search(r"sim_time_s=([0-9.]+)", str(response.message))
        sim_time_s = float(time_match.group(1)) if time_match else None
        # Discard client-side cached frames from before the reset so the next
        # observation cannot be mistaken for a new-generation frame just
        # because diagnostics advanced while an old frame was still latest.
        if bool(response.success):
            with self._lock:
                self.latest["frames"].clear()
                self.latest["latest_frame_key"] = None
        return {
            "success": bool(response.success),
            "message": str(response.message),
            "generation": new_generation,
            "sim_time_s": sim_time_s,
        }

    def wait_fresh_frame(
        self,
        *,
        after_key: int,
        expected_generation: int | None,
        min_stamp_s: float | None = None,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        def fresh() -> bool:
            with self._lock:
                key = self.latest["latest_frame_key"]
                if key is None or int(key) <= int(after_key):
                    return False
                entry = self.latest["frames"].get(key)
                if entry is None or not all(
                    part in entry for part in ("color", "depth", "color_info", "depth_info")
                ):
                    return False
                if min_stamp_s is not None and float(entry.get("stamp", -1.0)) <= float(
                    min_stamp_s
                ):
                    return False
                if expected_generation is not None:
                    if self.latest["generation"] != int(expected_generation):
                        return False
                return True

        try:
            self.wait_until(fresh, timeout_s, "fresh camera observation")
        except TimeoutError as exc:
            with self._lock:
                raise TimeoutError(
                    f"{exc}; generation={self.latest['generation']} "
                    f"expected_generation={expected_generation} "
                    f"latest_frame_key={self.latest['latest_frame_key']} "
                    f"min_stamp_s={min_stamp_s} "
                    f"frame_stamps={sorted(self.latest['frames'].keys())[-6:]} "
                    f"counts={self.latest['callback_counts']} "
                    f"errors={self.latest['callback_errors'][-3:]}"
                ) from exc
        with self._lock:
            key = self.latest["latest_frame_key"]
            entry = self.latest["frames"][key]
            return {
                "key": int(key),
                "stamp_sim_s": float(entry["stamp"]),
                "frame_id": str(entry["frame_id"]),
                "width": int(entry["width"]),
                "height": int(entry["height"]),
                "rgb": np.asarray(entry["color"]).copy(),
                "depth": np.asarray(entry["depth"]).copy(),
                "color_info": dict(entry["color_info"]),
                "depth_info": dict(entry["depth_info"]),
                "generation": int(self.latest["generation"] or 0),
            }

    def send_detect_goal(
        self,
        *,
        mode: str,
        queries: list[str],
        observation_id: str,
        timeout_s: float,
        return_debug_image: bool = False,
        instruction: str = "",
    ) -> dict[str, Any]:
        from embodied_interfaces.action import DetectObjects

        goal = DetectObjects.Goal()
        goal.mode = mode
        goal.queries = list(queries)
        goal.instruction = instruction
        goal.return_debug_image = bool(return_debug_image)
        goal.observation_id = observation_id
        goal.timeout_sec = float(timeout_s)
        self.wait_until(self.action_client.server_is_ready, 5.0, "perception action server")
        phases: list[str] = []

        def on_feedback(feedback_msg: Any) -> None:
            try:
                phases.append(str(feedback_msg.feedback.phase))
            except Exception:  # noqa: BLE001
                pass

        started = time.monotonic()
        send_future = self.action_client.send_goal_async(goal, feedback_callback=on_feedback)
        self.wait_until(lambda: send_future.done(), 5.0, "goal acceptance")
        goal_handle = send_future.result()
        if not goal_handle.accepted:
            return {
                "accepted": False,
                "wall_s": time.monotonic() - started,
                "phases": phases,
                "result": None,
            }
        result_future = goal_handle.get_result_async()
        self.wait_until(lambda: result_future.done(), timeout_s + 15.0, "perception action result")
        wrapped = result_future.result()
        return {
            "accepted": True,
            "wall_s": time.monotonic() - started,
            "phases": phases,
            "status": int(wrapped.status),
            "result": wrapped.result,
        }

    def close(self) -> None:
        import rclpy

        if self._spin_stop is not None:
            self._spin_stop.set()
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=1.5)
        if self.node is not None:
            try:
                if self.gt_client is not None:
                    self.gt_client.destroy()
            except Exception:  # noqa: BLE001
                pass
            try:
                self.node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
        if self.executor is not None:
            try:
                self.executor.shutdown()
            except Exception:  # noqa: BLE001
                pass
        if self.process is not None and self.process.poll() is None:
            import signal

            try:
                os.killpg(os.getpgid(self.process.pid), signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self.process.wait(timeout=3.0)
        if self.log_handle is not None:
            try:
                self.log_handle.close()
            except Exception:  # noqa: BLE001
                pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:  # noqa: BLE001
                pass


def _dict_from_ros_result(result_message: Any, metadata: dict[str, Any]) -> dict[str, Any]:
    payload = dict(metadata)
    detections: list[dict[str, Any]] = []
    for message in result_message.detections:
        mask_valid = bool(message.mask_valid)
        mask = (
            {
                "encoding": "rle_row_major_bg_first",
                "width": int(message.mask_width),
                "height": int(message.mask_height),
                "counts": [int(v) for v in message.mask_rle_counts],
                "foreground_pixels": int(message.mask_area_px),
            }
            if mask_valid
            else None
        )
        ambiguity = None
        if message.ambiguity_reason or message.ambiguity_candidate_ids:
            ambiguity = {
                "query": message.matched_query,
                "ambiguous": bool(message.ambiguous),
                "candidate_detection_ids": [str(v) for v in message.ambiguity_candidate_ids],
                "candidate_scores": [float(v) for v in message.ambiguity_candidate_scores],
                "reason": str(message.ambiguity_reason),
            }
        detections.append(
            {
                "detection_id": str(message.detection_id),
                "label": str(message.label),
                "matched_query": str(message.matched_query),
                "model_text_label": str(message.model_text_label),
                "confidence": float(message.confidence),
                "bbox_xyxy": [float(v) for v in message.bbox_xyxy],
                "bbox_area_px": float(message.bbox_area_px),
                "mask": mask,
                "mask_valid": mask_valid,
                "mask_quality": (
                    float(message.mask_quality) if message.mask_quality > 0.0 else None
                ),
                "mask_area_px": int(message.mask_area_px),
                "mask_area_fraction": float(message.mask_area_fraction),
                "color": {
                    "label": str(message.color),
                    "confidence": float(message.color_confidence),
                    "unknown": bool(message.color_unknown),
                    "ambiguous": bool(message.color_ambiguous),
                },
                "flags": [str(v) for v in message.flags],
                "border_truncated": bool(message.border_truncated),
                "ambiguity": ambiguity,
                "source": str(message.source),
                "source_observation_id": str(message.source_observation_id),
                "segmentation_failure": (
                    str(message.segmentation_failure) if message.segmentation_failure else None
                ),
            }
        )
    payload["detections"] = detections
    return payload


def command_run_ros(args: argparse.Namespace) -> int:
    from PIL import Image

    from embodied_eval.perception_metrics import evaluate_scene
    from embodied_perception.configuration import load_perception_config, resolve_model_root

    config_dir = Path(args.config_dir).resolve() if args.config_dir else REPO_ROOT / "config"
    profile = args.profile or "cpu_only"
    config = load_perception_config(config_dir)
    if args.split == "final":
        verify_frozen_config(config, profile)
    manifest = build_manifest(args.split)
    _json_dump(MANIFEST_DIR / f"{args.split}_manifest.json", manifest)
    paths = _scene_paths(args.split, "ros")
    for value in paths.values():
        value.mkdir(parents=True, exist_ok=True)
    cases = manifest["cases"]
    if args.case_ids:
        wanted = {int(v) for v in args.case_ids.split(",") if v.strip()}
        cases = [case for case in cases if int(case["seed"]) in wanted]
    model_root = (
        Path(args.model_root).resolve()
        if args.model_root
        else resolve_model_root(config, config_dir)
    )
    session = RosPerceptionSession(
        scenario=str(cases[0]["scenario"]) if cases else "basic_pick_place",
        seed=int(cases[0]["seed"]) if cases else 1001,
        domain_id=int(args.domain_id),
        config_dir=config_dir,
        profile=profile,
        model_root=model_root,
        log_path=ARTIFACTS / "ros" / f"session_{int(time.time())}.log",
    )
    try:
        session.start()
        processed = 0
        records_present = 0
        last_key = 0
        for case in cases:
            if args.max_scenes and processed >= int(args.max_scenes):
                break
            seed = int(case["seed"])
            scenario = str(case["scenario"])
            existing = _completed_scene_record(
                paths, seed, config.config_hash, retry_failed=bool(args.retry_failed)
            )
            if existing is not None and not args.force:
                records_present += 1
                # Do not inherit a previous session's stamp as after_key: a
                # fresh launch starts sim time at zero while preserved clocks
                # within a session only advance on reset.
                print(
                    json.dumps(
                        {"event": "skip_completed", "seed": seed, "status": existing.get("status")}
                    ),
                    flush=True,
                )
                continue
            attempt_index = 1
            while (paths["attempts"] / f"seed_{seed}_attempt_{attempt_index}.json").exists():
                attempt_index += 1
            processed += 1
            print(
                json.dumps(
                    {
                        "event": "scene_start",
                        "mode": "ros",
                        "seed": seed,
                        "scenario": scenario,
                        "attempt": attempt_index,
                        "rss_mib": _process_rss_mib(),
                    }
                ),
                flush=True,
            )
            try:
                reset = session.reset_scenario(scenario, seed)
                if not reset["success"]:
                    raise RuntimeError(f"reset failed: {reset['message']}")
                capture_retries = 0
                while True:
                    frame = session.wait_fresh_frame(
                        after_key=last_key,
                        expected_generation=reset["generation"],
                        min_stamp_s=reset.get("sim_time_s"),
                        timeout_s=12.0,
                    )
                    last_key = int(frame["key"])
                    # The client's own topic assembly can complete a few
                    # milliseconds before the perception node commits its
                    # synchronized RGB-D bundle; allow callbacks to finish
                    # before requesting that exact observation_id.
                    time.sleep(0.35)
                    observation_id = f"obs-g{frame['generation']}-t{frame['key']}"
                    rgb_path = paths["observations"] / f"seed_{seed}_rgb.png"
                    depth_path = paths["observations"] / f"seed_{seed}_depth.npz"
                    Image.fromarray(frame["rgb"]).save(rgb_path)
                    np.savez_compressed(depth_path, depth=frame["depth"])
                    gt_response = session.gt_client.call(
                        include_instance_masks=True,
                        image_stamp_s=frame["stamp_sim_s"],
                        reset_generation=frame["generation"],
                        timeout_s=15.0,
                        spin=False,
                    )
                    if not gt_response.success:
                        raise RuntimeError(f"evaluator masks unavailable: {gt_response.message}")
                    gt_snapshot = gt_response.to_snapshot()
                    gt_path = paths["ground_truth"] / f"seed_{seed}.json"
                    _json_dump(gt_path, gt_snapshot)
                    action = session.send_detect_goal(
                        mode="INVENTORY",
                        queries=[],
                        observation_id=observation_id,
                        timeout_s=float(args.perception_timeout),
                        return_debug_image=False,
                    )
                    result_message = action.get("result")
                    if result_message is None:
                        raise RuntimeError("perception action goal was rejected")
                    try:
                        metadata = json.loads(result_message.metadata_json)
                    except Exception:  # noqa: BLE001
                        metadata = {}
                    result_payload = _dict_from_ros_result(result_message, metadata)
                    result_payload.setdefault("success", bool(result_message.success))
                    result_payload.setdefault(
                        "completion_status", str(result_message.completion_status)
                    )
                    result_payload.setdefault(
                        "source_observation_id", str(result_message.source_observation_id)
                    )
                    result_payload.setdefault("stamp_sim_s", frame["stamp_sim_s"])
                    meta_ros = metadata.get("ros", {}) if isinstance(metadata, dict) else {}
                    freshness = meta_ros.get("scene_freshness", "UNKNOWN")
                    # An observation can be absent from the node buffer when
                    # the evaluator client assembled its RGB-D bundle a few
                    # milliseconds before the node did. Retry with the next
                    # fresh frame; no inference was started for such failures.
                    if (
                        str(result_payload.get("completion_status")) == "STALE_OBSERVATION"
                        and str(result_payload.get("failure_code"))
                        in ("MISSING_OBSERVATION", "RESET_INVALIDATED", "STALE_OBSERVATION")
                        and not bool(result_payload.get("success"))
                        and capture_retries < 12
                    ):
                        capture_retries += 1
                        print(
                            json.dumps(
                                {
                                    "event": "capture_retry",
                                    "seed": seed,
                                    "retry": capture_retries,
                                    "failure_code": result_payload.get("failure_code"),
                                    "observation_id": observation_id,
                                }
                            ),
                            flush=True,
                        )
                        continue
                    if str(result_payload.get("source_observation_id")) != observation_id or int(
                        result_payload.get("reset_generation", frame["generation"])
                    ) != int(frame["generation"]):
                        raise RuntimeError(
                            "perception result observation identity does not match captured frame: "
                            f"expected observation_id={observation_id} "
                            f"generation={frame['generation']} "
                            f"got source_observation_id="
                            f"{result_payload.get('source_observation_id')!r} "
                            f"reset_generation={result_payload.get('reset_generation')!r} "
                            f"completion_status={result_payload.get('completion_status')!r} "
                            f"failure_code={result_payload.get('failure_code')!r} "
                            f"failure_message={result_payload.get('failure_message')!r}"
                        )
                    break
                result_payload["observation_age_at_result_s"] = meta_ros.get(
                    "observation_age_at_result_sim_s"
                )
                result_payload["scene_freshness"] = freshness
                predictions_path = paths["predictions"] / f"seed_{seed}.json"
                _json_dump(predictions_path, result_payload)
                metrics = evaluate_scene(
                    result_payload,
                    gt_snapshot,
                    iou_threshold=0.5,
                    min_visible_px=MIN_VISIBLE_PX,
                )
                metrics_path = paths["metrics"] / f"seed_{seed}.json"
                _json_dump(metrics_path, metrics)
                record = {
                    "status": "success" if result_payload.get("success") else "failed",
                    "seed": seed,
                    "scenario": scenario,
                    "split": args.split,
                    "mode": "ros",
                    "attempt": attempt_index,
                    "config_hash": config.config_hash,
                    "protocol_version": EVALUATION_PROTOCOL_VERSION,
                    "observation_id": observation_id,
                    "stamp_sim_s": frame["stamp_sim_s"],
                    "reset_generation": frame["generation"],
                    "capture_retry_count": capture_retries,
                    "frame_correspondence": {
                        "method": "sim_node rendered camera frame plus evaluator masks from the "
                        "same cached snapshot; perception action selected the exact observation_id",
                        "observation_id": observation_id,
                        "observation_stamp_sim_s": frame["stamp_sim_s"],
                        "gt_stamp_sim_s": gt_response.stamp_sim_s,
                        "gt_frame_id": gt_response.frame_id,
                        "gt_reset_generation": gt_response.reset_generation,
                        "gt_width": gt_response.mask_width,
                        "gt_height": gt_response.mask_height,
                        "stamp_key": int(frame["key"]),
                        "resolution": [frame["width"], frame["height"]],
                        "gt_matches_observation": bool(
                            abs(gt_response.stamp_sim_s - frame["stamp_sim_s"]) < 1e-6
                            and gt_response.reset_generation == frame["generation"]
                            and gt_response.frame_id == frame["frame_id"]
                            and gt_response.mask_width == frame["width"]
                            and gt_response.mask_height == frame["height"]
                        ),
                    },
                    "completion_status": result_payload.get("completion_status"),
                    "success": bool(result_payload.get("success")),
                    "failure_code": result_payload.get("failure_code"),
                    "failure_message": result_payload.get("failure_message"),
                    "stage_timings_s": result_payload.get("stage_timings_s", {}),
                    "wall_duration_s": action["wall_s"],
                    "action_phases": action["phases"],
                    "resource": {
                        "worker_process_stats": (
                            result_payload.get("pipeline_stats", {}) or {}
                        ).get("worker_process_stats"),
                        "process_rss_mib": _process_rss_mib(),
                        "telemetry": _telemetry(),
                    },
                    "detection_count": len(result_payload.get("detections", [])),
                    "metrics_summary": {
                        "visible_gt": metrics["gt_visible_instances"],
                        "tp": metrics["detection"]["tp"],
                        "fp": metrics["detection"]["fp"],
                        "fn": metrics["detection"]["fn"],
                        "core": metrics["core"],
                        "color_conditional_accuracy": metrics["color"]["conditional_accuracy"],
                    },
                    "evidence": {
                        "rgb_path": str(rgb_path.relative_to(REPO_ROOT)),
                        "depth_path": str(depth_path.relative_to(REPO_ROOT)),
                        "ground_truth_path": str(gt_path.relative_to(REPO_ROOT)),
                        "predictions_path": str(predictions_path.relative_to(REPO_ROOT)),
                        "metrics_path": str(metrics_path.relative_to(REPO_ROOT)),
                    },
                }
                if not record["frame_correspondence"]["gt_matches_observation"]:
                    raise RuntimeError("ground-truth masks do not match captured observation frame")
            except Exception as exc:  # noqa: BLE001
                import traceback

                record = {
                    "status": "failed",
                    "seed": seed,
                    "scenario": scenario,
                    "split": args.split,
                    "mode": "ros",
                    "attempt": attempt_index,
                    "config_hash": config.config_hash,
                    "protocol_version": EVALUATION_PROTOCOL_VERSION,
                    "completion_status": "FAILED",
                    "success": False,
                    "failure_code": type(exc).__name__,
                    "failure_message": str(exc),
                    "traceback": traceback.format_exc()[-4000:],
                    "evidence": {},
                }
            record["attempt_record_path"] = str(
                (paths["attempts"] / f"seed_{seed}_attempt_{attempt_index}.json").relative_to(
                    REPO_ROOT
                )
            )
            _json_dump(
                paths["attempts"] / f"seed_{seed}_attempt_{attempt_index}.json",
                {**record, "recorded_at_unix": time.time()},
            )
            _json_dump(paths["scenes"] / f"seed_{seed}.json", record)
            records_present += 1
            print(
                json.dumps(
                    {
                        "event": "scene_complete",
                        "mode": "ros",
                        "seed": seed,
                        "status": record.get("status"),
                        "completion_status": record.get("completion_status"),
                        "detections": record.get("detection_count"),
                        "wall_s": record.get("wall_duration_s"),
                        "rss_mib": _process_rss_mib(),
                    }
                ),
                flush=True,
            )
        print(
            json.dumps(
                {
                    "event": "batch_complete",
                    "split": args.split,
                    "mode": "ros",
                    "processed_this_run": processed,
                    "records_present": records_present,
                    "manifest_scene_count": manifest["seed_count"],
                }
            )
        )
    finally:
        session.close()
    return 0


# ---------------------------------------------------------------- summaries
def command_summarize(args: argparse.Namespace) -> int:
    from embodied_eval.perception_metrics import aggregate_metrics
    from embodied_perception.configuration import load_perception_config

    config_dir = Path(args.config_dir).resolve() if args.config_dir else REPO_ROOT / "config"
    profile = args.profile or "cpu_only"
    config = load_perception_config(config_dir)
    if args.split == "final":
        verify_frozen_config(config, profile)
    manifest = build_manifest(args.split)
    mode = args.mode
    paths = _scene_paths(args.split, mode)
    records: list[dict[str, Any]] = []
    missing: list[int] = []
    for case in manifest["cases"]:
        seed = int(case["seed"])
        record_path = paths["scenes"] / f"seed_{seed}.json"
        if not record_path.is_file():
            missing.append(seed)
            continue
        record = _json_load(record_path)
        if record.get("config_hash") != config.config_hash:
            missing.append(seed)
            continue
        metrics_path = paths["metrics"] / f"seed_{seed}.json"
        if metrics_path.is_file():
            record["metrics"] = _json_load(metrics_path)
        else:
            record["metrics"] = {
                "gt_visible_instances": 0,
                "gt_total_instances": 0,
                "predictions_count": 0,
                "detection": {"tp": 0, "fp": 0, "fn": 0},
                "core": {},
                "per_category": {},
                "mask": {},
                "category": {},
                "color": {},
                "duplicates": {},
                "visibility": {},
                "failures": {
                    "completion_status": record.get("completion_status", "UNKNOWN"),
                    "success": bool(record.get("success", False)),
                },
                "matched_pairs": [],
            }
        records.append(record)
    aggregate = aggregate_metrics(records)
    durations = [
        float(record.get("wall_duration_s", 0.0))
        for record in records
        if record.get("wall_duration_s") is not None
    ]
    stage_totals: dict[str, list[float]] = {}
    for record in records:
        for key, value in (record.get("stage_timings_s") or {}).items():
            stage_totals.setdefault(str(key), []).append(float(value))

    def stats(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"mean": None, "median": None, "p95": None, "max": None, "min": None}
        arr = np.asarray(values, dtype=float)
        return {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(arr.max()),
            "min": float(arr.min()),
            "n": int(arr.size),
        }

    summary = {
        "split": args.split,
        "mode": mode,
        "config_hash": config.config_hash,
        "protocol_version": EVALUATION_PROTOCOL_VERSION,
        "generated_at_unix": time.time(),
        "manifest_seed_count": manifest["seed_count"],
        "completed_scene_count": len(records),
        "missing_seeds": missing,
        "complete": len(missing) == 0,
        "metrics": aggregate,
        "latency_wall_s": stats(durations),
        "stage_timing_s": {k: stats(v) for k, v in sorted(stage_totals.items())},
        "per_scene": [
            {
                "seed": record.get("seed"),
                "scenario": record.get("scenario"),
                "completion_status": record.get("completion_status"),
                "success": record.get("success"),
                "detection_count": record.get("detection_count"),
                "wall_duration_s": record.get("wall_duration_s"),
            }
            for record in records
        ],
    }
    summary_dir = ARTIFACTS / args.split / mode
    summary_path = summary_dir / f"summary_{config.config_hash[:12]}.json"
    _json_dump(summary_path, summary)
    print(json.dumps({"summary_path": str(summary_path.relative_to(REPO_ROOT))}))
    print(
        json.dumps(
            {
                "complete": summary["complete"],
                "completed": summary["completed_scene_count"],
                "manifest": summary["manifest_seed_count"],
                "core_recall": aggregate["core_recall_at_iou0_5"],
                "detection": aggregate["detection"],
                "mask": aggregate["mask"],
                "color_conditional_accuracy": aggregate["color"]["conditional_accuracy"],
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("manifest", help="write deterministic calibration/final manifests")
    freeze = sub.add_parser("freeze", help="freeze configuration and manifests")
    freeze.add_argument("--config-dir", default="")
    freeze.add_argument("--profile", default="cpu_only")
    run = sub.add_parser("run-ros-free", help="run bounded resumable rpm evaluation")
    run.add_argument("--split", choices=["calibration", "final"], required=True)
    run.add_argument("--max-scenes", type=int, default=2)
    run.add_argument("--case-ids", default="")
    run.add_argument("--config-dir", default="")
    run.add_argument("--model-root", default="")
    run.add_argument("--profile", default="cpu_only")
    run.add_argument("--retry-failed", action="store_true")
    run.add_argument("--force", action="store_true")
    run_ros = sub.add_parser("run-ros", help="run bounded resumable ROS action evaluation")
    run_ros.add_argument("--split", choices=["calibration", "final"], required=True)
    run_ros.add_argument("--max-scenes", type=int, default=1)
    run_ros.add_argument("--case-ids", default="")
    run_ros.add_argument("--config-dir", default="")
    run_ros.add_argument("--model-root", default="")
    run_ros.add_argument("--profile", default="cpu_only")
    run_ros.add_argument("--domain-id", type=int, default=92)
    run_ros.add_argument("--perception-timeout", type=float, default=180.0)
    run_ros.add_argument("--retry-failed", action="store_true")
    run_ros.add_argument("--force", action="store_true")
    summarize = sub.add_parser("summarize", help="aggregate scene records")
    summarize.add_argument("--split", choices=["calibration", "final"], required=True)
    summarize.add_argument("--mode", default="ros_free")
    summarize.add_argument("--config-dir", default="")
    summarize.add_argument("--profile", default="cpu_only")
    args = parser.parse_args(argv)
    if args.command == "manifest":
        return command_manifest(args)
    if args.command == "freeze":
        return command_freeze(args)
    if args.command == "run-ros-free":
        return command_run_ros_free(args)
    if args.command == "run-ros":
        return command_run_ros(args)
    if args.command == "summarize":
        return command_summarize(args)
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())
