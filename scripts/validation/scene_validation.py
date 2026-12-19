#!/usr/bin/env python3
"""Resumable offline RGB-D scene-understanding validation runner.

Evaluation-only tooling. Uses verified recorded perception artifacts (RGB-D,
masks, calibration, deterministic snapshot correspondence) to evaluate 3D
reconstruction and spatial reasoning without re-running foundation models.
Recorded observations are labeled offline_artifact_replay and never become an
authoritative live planning scene.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "src/embodied_scene",
    "src/embodied_perception",
    "src/embodied_eval",
    "src/embodied_sim",
    "src/embodied_motion",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

ARTIFACTS = REPO_ROOT / "artifacts/scene_understanding"
MANIFEST_DIR = ARTIFACTS / "manifest"
PERCEPTION_ARTIFACTS = REPO_ROOT / "artifacts/perception"
CALIBRATION_SOURCE = PERCEPTION_ARTIFACTS / "calibration/ros_free"
FINAL_SOURCE = PERCEPTION_ARTIFACTS / "final/ros"
PROTOCOL_VERSION = 1
CALIBRATION_CASES = [
    (1001, "artifacts/perception/calibration/ros"),
    (1007, "artifacts/perception/calibration/ros_free"),
    (1008, "artifacts/perception/calibration/ros_free"),
]
HELD_OUT_MIN = 9001
HELD_OUT_MAX = 9100


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return _sha256_bytes(text.encode("utf-8"))


def _telemetry() -> dict[str, Any]:
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = None
    mem_available = None
    mem_total = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "MemAvailable:":
                mem_available = float(parts[1]) / 1024.0
            elif len(parts) >= 2 and parts[0] == "MemTotal:":
                mem_total = float(parts[1]) / 1024.0
    except OSError:
        pass
    gpu_temp = None
    gpu_used = None
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,memory.used",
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
    rss_mib = None
    try:
        import psutil

        rss_mib = float(psutil.Process().memory_info().rss / (1024.0 * 1024.0))
    except Exception:  # noqa: BLE001
        pass
    return {
        "wall_time_unix": time.time(),
        "load_average": {"1m": load1, "5m": load5, "15m": load15},
        "mem_total_mib": mem_total,
        "mem_available_mib": mem_available,
        "gpu_temp_c": gpu_temp,
        "gpu_memory_used_mib": gpu_used,
        "cpu_thermal_telemetry": "unavailable_in_wsl2",
        "process_rss_mib": rss_mib,
    }


def _source_dir(split: str) -> Path:
    return CALIBRATION_SOURCE if split == "calibration" else FINAL_SOURCE


def build_manifest(split: str) -> dict[str, Any]:
    if split == "calibration":
        cases = []
        for seed, source_root in CALIBRATION_CASES:
            record = _json_load(REPO_ROOT / source_root / "scenes" / f"seed_{seed}.json")
            cases.append(
                {
                    "scene_index": len(cases),
                    "seed": int(seed),
                    "scenario": str(record["scenario"]),
                    "split": split,
                    "source_mode": "offline_artifact_replay",
                    "source_root": source_root,
                }
            )
    elif split == "final":
        perception_manifest = _json_load(PERCEPTION_ARTIFACTS / "manifest/final_manifest.json")
        if int(perception_manifest.get("seed_count", 0)) != 40:
            raise RuntimeError("frozen perception final manifest missing or wrong seed count")
        cases = []
        for index, case in enumerate(perception_manifest["cases"]):
            seed = int(case["seed"])
            if HELD_OUT_MIN <= seed <= HELD_OUT_MAX:
                raise RuntimeError("held-out seed detected in development manifest")
            cases.append(
                {
                    "scene_index": index,
                    "seed": seed,
                    "scenario": str(case["scenario"]),
                    "split": split,
                    "source_mode": "offline_artifact_replay",
                    "source_root": str(_source_dir(split).relative_to(REPO_ROOT)),
                }
            )
    else:
        raise ValueError(f"unknown split {split!r}")
    seeds = [case["seed"] for case in cases]
    if len(seeds) != len(set(seeds)):
        raise RuntimeError("manifest contains duplicate seeds")
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "split": split,
        "held_out_seeds_excluded": True,
        "held_out_range": [HELD_OUT_MIN, HELD_OUT_MAX],
        "seed_count": len(cases),
        "seeds": seeds,
        "cases": cases,
        "evaluation_definitions": {
            "artifact_reuse": "verified recorded perception RGB-D observations and model masks",
            "matching": "one-to-one Hungarian matching on 2D mask IoU >= 0.5 independent of semantic label",
            "geometry": "3D reconstruction errors against deterministic simulator snapshot geometry (evaluation only)",
            "relations": "independent ground-truth-derived spatial labels using frozen thresholds",
            "association_ground_truth": "evaluation-only matching between scene graph nodes and GT instance masks",
        },
    }
    payload["manifest_hash"] = _canonical_hash(payload)
    return payload


def command_manifest(_args: argparse.Namespace) -> int:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("calibration", "final"):
        manifest = build_manifest(split)
        _json_dump(MANIFEST_DIR / f"{split}_manifest.json", manifest)
        print(
            f"wrote {split} manifest: {manifest['seed_count']} scenes "
            f"hash={manifest['manifest_hash']}"
        )
    return 0


def _config_snapshot() -> dict[str, Any]:
    from embodied_perception.configuration import load_perception_config
    from embodied_scene.configuration import load_scene_config

    scene_cfg = load_scene_config(REPO_ROOT / "config")
    perception_cfg = load_perception_config(REPO_ROOT / "config")
    files = [
        REPO_ROOT / "config/scene.yaml",
        REPO_ROOT / "config/perception.yaml",
        REPO_ROOT / "config/cameras.yaml",
        REPO_ROOT / "config/motion.yaml",
    ]
    return {
        "scene_config_hash": scene_cfg.config_hash,
        "perception_config_hash": perception_cfg.config_hash,
        "file_sha256": {str(p.relative_to(REPO_ROOT)): _sha256_file(p) for p in files},
        "scene_config_effective": {
            "geometry": scene_cfg.geometry.__dict__,
            "point_cloud": scene_cfg.point_cloud.__dict__,
            "table_plane": scene_cfg.table_plane.__dict__,
            "semantic": scene_cfg.semantic.__dict__,
            "obstacles": {
                **{k: v for k, v in scene_cfg.obstacles.__dict__.items() if k != "robot_exclusion"},
                "robot_exclusion": scene_cfg.obstacles.robot_exclusion.__dict__,
            },
            "tracking": scene_cfg.tracking.__dict__,
            "spatial": scene_cfg.spatial.__dict__,
            "collision": scene_cfg.collision.__dict__,
        },
        "model_revisions_pinned_in_perception": {
            "detector": perception_cfg.detection.revision,
            "segmenter": perception_cfg.segmentation.revision,
        },
    }


def command_freeze(_args: argparse.Namespace) -> int:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for split in ("calibration", "final"):
        manifest = build_manifest(split)
        _json_dump(MANIFEST_DIR / f"{split}_manifest.json", manifest)
        manifests[split] = {
            "path": str((MANIFEST_DIR / f"{split}_manifest.json").relative_to(REPO_ROOT)),
            "manifest_hash": manifest["manifest_hash"],
            "seed_count": manifest["seed_count"],
        }
    perception_frozen_path = PERCEPTION_ARTIFACTS / "manifest/frozen_manifest.json"
    perception_frozen = _json_load(perception_frozen_path)
    current = _config_snapshot()
    if perception_frozen["config"]["config_hash"] != current["perception_config_hash"]:
        raise RuntimeError(
            "current perception configuration hash does not match frozen perception manifest; "
            "recorded artifacts cannot be verified"
        )
    frozen = {
        "protocol_version": PROTOCOL_VERSION,
        "frozen_at_unix": time.time(),
        "config": current,
        "manifests": manifests,
        "perception_frozen_manifest": {
            "path": str(perception_frozen_path.relative_to(REPO_ROOT)),
            "frozen_hash": perception_frozen["frozen_hash"],
            "config_hash": perception_frozen["config"]["config_hash"],
        },
    }
    frozen["frozen_hash"] = _canonical_hash(frozen)
    _json_dump(MANIFEST_DIR / "frozen_manifest.json", frozen)
    print(
        f"frozen scene_config_hash={current['scene_config_hash']} "
        f"perception_config_hash={current['perception_config_hash']} "
        f"frozen_hash={frozen['frozen_hash']}"
    )
    return 0


def verify_frozen(*, require_frozen: bool = True) -> dict[str, Any]:
    frozen_path = MANIFEST_DIR / "frozen_manifest.json"
    if not frozen_path.is_file():
        if require_frozen:
            raise RuntimeError("frozen scene manifest missing; run freeze before final evaluation")
        return {}
    frozen = _json_load(frozen_path)
    current = _config_snapshot()
    if frozen["config"]["scene_config_hash"] != current["scene_config_hash"]:
        raise RuntimeError(
            "scene configuration hash differs from frozen manifest: "
            f"current={current['scene_config_hash']} frozen={frozen['config']['scene_config_hash']}"
        )
    if frozen["config"]["perception_config_hash"] != current["perception_config_hash"]:
        raise RuntimeError("perception configuration changed since scene freeze")
    if frozen["config"]["file_sha256"] != current["file_sha256"]:
        raise RuntimeError("configuration file contents changed since scene freeze")
    for split in ("calibration", "final"):
        manifest = build_manifest(split)
        frozen_manifest = frozen["manifests"][split]
        if manifest["manifest_hash"] != frozen_manifest["manifest_hash"]:
            raise RuntimeError(f"{split} manifest hash differs from frozen manifest")
    return frozen


def _verify_artifact_observation(
    split: str,
    case: dict[str, Any],
    *,
    frozen_perception_hash: str,
    load_rgb: bool = False,
) -> dict[str, Any]:
    """Load and verify exact recorded observation provenance and GT correspondence."""

    import mujoco

    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image

    from embodied_eval.perception_metrics import decode_mask_rle, mask_iou
    from embodied_scene.configuration import load_scene_config
    from embodied_scene.geometry import RigidTransform, matrix_to_quaternion_xyzw
    from embodied_scene.obstacles import build_robot_exclusion_model
    from embodied_sim.privileged import GroundTruthProvider
    from embodied_sim.rendering import CameraRenderer
    from embodied_sim.sim_world import SimWorld

    seed = int(case["seed"])
    scenario = str(case["scenario"])
    source = REPO_ROOT / str(
        case.get("source_root", str(_source_dir(split).relative_to(REPO_ROOT)))
    )
    paths = {
        "scene_record": source / "scenes" / f"seed_{seed}.json",
        "predictions": source / "predictions" / f"seed_{seed}.json",
        "ground_truth": source / "ground_truth" / f"seed_{seed}.json",
        "depth": source / "observations" / f"seed_{seed}_depth.npz",
        "rgb": source / "observations" / f"seed_{seed}_rgb.png",
    }
    for name, path in paths.items():
        if not path.is_file():
            raise RuntimeError(f"missing {name} artifact: {path}")
    record = _json_load(paths["scene_record"])
    predictions = _json_load(paths["predictions"])
    saved_gt = _json_load(paths["ground_truth"])
    depth = np.load(paths["depth"])["depth"]
    rgb = np.asarray(Image.open(paths["rgb"]).convert("RGB"), dtype=np.uint8) if load_rgb else None
    config_hash = str(record.get("config_hash", ""))
    if config_hash != frozen_perception_hash:
        raise RuntimeError(
            f"artifact perception config hash {config_hash} != frozen {frozen_perception_hash}"
        )
    if not bool(record.get("success", False)) or not bool(predictions.get("success", False)):
        raise RuntimeError("artifact record/predictions are not successful")
    manifest = _json_load(_source_dir(split) / "scenes" / f"seed_{seed}.json")
    del manifest
    observation_id = str(record["observation_id"])
    if str(predictions.get("source_observation_id", "")) != observation_id:
        raise RuntimeError("prediction source_observation_id mismatch")
    stamp_sim_s = float(record["stamp_sim_s"])
    if abs(float(predictions.get("stamp_sim_s", -1.0)) - stamp_sim_s) > 1e-6:
        raise RuntimeError("prediction stamp mismatch with scene record")
    reset_generation = int(record["reset_generation"])
    if int(predictions.get("reset_generation", -1)) != reset_generation:
        raise RuntimeError("prediction reset_generation mismatch with scene record")
    if depth.shape != (480, 640):
        raise RuntimeError(f"unexpected recorded depth shape {depth.shape}")
    camera_info = dict(predictions["observation"]["camera_info"]["color"])
    camera_info["frame_id"] = "camera_color_optical_frame"
    expected_k = [579.4112549695428, 0.0, 319.5, 0.0, 579.4112549695428, 239.5, 0.0, 0.0, 1.0]
    if any(
        abs(float(a) - float(b)) > 1e-6 for a, b in zip(camera_info["k"], expected_k, strict=True)
    ):
        raise RuntimeError("artifact camera intrinsics do not match configured calibration")
    # Deterministic simulator snapshot used only for evaluation/provenance verification.
    world = SimWorld(
        config_dir=REPO_ROOT / "config",
        scenario_name=scenario,
        seed=seed,
        camera_rate_hz=0.0,
    )
    # Reproduce the settled deterministic robot/object state at the observation
    # timestamp (objects settle within ~1 s after reset; the recorded observation
    # was captured at stamp_sim_s). This is evaluation-only provenance work.
    settle_ticks = max(0, int(round(float(stamp_sim_s) / float(world.control_period_s))))
    for _ in range(settle_ticks):
        world.control_step()
    snapshot = world.create_render_snapshot()
    provider = GroundTruthProvider(world)
    rendered_gt = provider.get_ground_truth_masks(
        snapshot_qpos=snapshot.qpos,
        reset_generation=reset_generation,
        include_regions=True,
    )
    rendered_by_id = {obj["object_id"]: obj for obj in rendered_gt["objects"]}
    width = int(saved_gt.get("width", 640))
    height = int(saved_gt.get("height", 480))
    min_mask_iou = 1.0
    mask_count = 0
    saved_object_ids = []
    for saved_obj in saved_gt.get("objects", []):
        object_id = str(saved_obj.get("object_id", ""))
        saved_object_ids.append(object_id)
        rendered_obj = rendered_by_id.get(object_id)
        if rendered_obj is None:
            raise RuntimeError(f"saved GT object {object_id} missing from deterministic snapshot")
        saved_mask = decode_mask_rle(saved_obj.get("mask_rle_counts", []), width, height)
        rendered_mask = decode_mask_rle(rendered_obj.get("mask_rle_counts", []), width, height)
        iou = mask_iou(saved_mask, rendered_mask)
        min_mask_iou = min(min_mask_iou, iou)
        mask_count += 1
        if iou < 0.99:
            raise RuntimeError(
                f"saved evaluator mask for {object_id} does not match settled snapshot (IoU={iou:.6f})"
            )
    # Render the snapshot and verify saved depth on GT object mask pixels. This
    # verifies that the recorded observation corresponds to the same camera pose
    # and snapshot (timestamp-correct observation correspondence).
    renderer = CameraRenderer(world.model, world.camera_cfg, world.calibration)
    try:
        frame = renderer.render(snapshot)
    finally:
        renderer.close()
    union_mask = np.zeros((height, width), dtype=bool)
    for saved_obj in saved_gt.get("objects", []):
        union_mask |= decode_mask_rle(saved_obj.get("mask_rle_counts", []), width, height)
    if union_mask.any():
        rendered_depth = np.asarray(frame.depth, dtype=np.float64)
        saved_depth = np.asarray(depth, dtype=np.float64)
        valid = union_mask & (saved_depth > 0) & (rendered_depth > 0)
        if valid.any():
            differences = np.abs(saved_depth[valid] - rendered_depth[valid])
            max_depth_diff = float(differences.max())
            depth_match_fraction = float((differences <= 0.002).mean())
        else:
            max_depth_diff = 0.0
            depth_match_fraction = 0.0
        if depth_match_fraction < 0.99:
            raise RuntimeError(
                "saved observation depth correspondence with settled snapshot failed: "
                f"match_fraction={depth_match_fraction:.6f}"
            )
    else:
        max_depth_diff = 0.0
        depth_match_fraction = 1.0
    camera_pose = world.camera_pose()
    transform_world_optical = RigidTransform(
        tuple(float(v) for v in camera_pose.position_world),
        camera_pose.rotation_world_from_optical,
        source_frame="camera_color_optical_frame",
        target_frame="world",
    )
    # Static robot base transform verified from deterministic TF.
    tf = world.tf_snapshot()
    base_entry = next(
        entry
        for entry in tf["static"]
        if entry["child_frame_id"] == "panda_link0" and entry["parent_frame_id"] == "world"
    )
    if (
        np.linalg.norm(np.asarray(base_entry["translation"])) > 1e-9
        or abs(float(base_entry["rotation_xyzw"][3]) - 1.0) > 1e-9
    ):
        raise RuntimeError("robot base frame is not identity in world as expected")
    transform_base_from_world = RigidTransform.identity("world", "panda_link0")
    scene_cfg = load_scene_config(REPO_ROOT / "config")
    frames = list(scene_cfg.obstacles.robot_exclusion.frame_ids)
    body_names = [
        "link0",
        "link1",
        "link2",
        "link3",
        "link4",
        "link5",
        "link6",
        "link7",
        "hand",
        "left_finger",
        "right_finger",
    ]
    poses: dict[str, Any] = {}
    for frame, body_name in zip(frames, body_names, strict=True):
        body_id = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, body_name))
        position = tuple(float(v) for v in world.data.xpos[body_id])
        rotation = np.asarray(world.data.xmat[body_id], dtype=float).reshape(3, 3)
        poses[frame] = (position, matrix_to_quaternion_xyzw(rotation))
    robot_exclusion_model = build_robot_exclusion_model(
        poses,
        scene_cfg.obstacles.robot_exclusion,
        timestamp_s=stamp_sim_s,
    )
    # Build evaluation-only GT object records (masks + snapshot poses/geometry).
    snapshot_objects = {obj["object_id"]: obj for obj in world.ground_truth_snapshot()["objects"]}
    gt_objects: dict[str, dict[str, Any]] = {}
    for saved_obj in saved_gt.get("objects", []):
        object_id = str(saved_obj.get("object_id", ""))
        merged = dict(saved_obj)
        merged["width"] = width
        merged["height"] = height
        if object_id in snapshot_objects:
            snapshot_obj = snapshot_objects[object_id]
            merged["pose"] = snapshot_obj["pose"]
            merged["geometry"] = snapshot_obj["geometry"]
            merged["category"] = snapshot_obj["category"]
            merged["label"] = snapshot_obj["label"]
        gt_objects[object_id] = merged
    provenance = {
        "verified": True,
        "method": (
            "frozen perception config hash + manifest observation identity + settled-snapshot "
            "mask correspondence (IoU >= 0.99) + settled-snapshot depth correspondence "
            "(>= 99% pixels within 2 mm on GT masks)"
        ),
        "observation_id": observation_id,
        "stamp_sim_s": stamp_sim_s,
        "reset_generation": reset_generation,
        "perception_config_hash": frozen_perception_hash,
        "gt_mask_count_verified": int(mask_count),
        "min_gt_mask_iou_vs_snapshot": float(min_mask_iou),
        "max_gt_mask_depth_diff_vs_rendered_m": float(max_depth_diff),
        "gt_mask_depth_match_fraction_within_2mm": float(depth_match_fraction),
        "camera_pose_world_m": [float(v) for v in camera_pose.position_world],
        "camera_orientation_world_optical_xyzw": [
            float(v) for v in matrix_to_quaternion_xyzw(camera_pose.rotation_world_from_optical)
        ],
        "transform_source": "deterministic scenario camera transform verified by exact snapshot mask/depth correspondence",
        "config_hash": config_hash,
        "artifact_sha256": {
            name: _sha256_file(path)
            for name, path in paths.items()
            if name != "rgb" or rgb is not None
        },
    }
    return {
        "observation_id": observation_id,
        "stamp_sim_s": stamp_sim_s,
        "reset_generation": reset_generation,
        "camera_info": camera_info,
        "depth": np.asarray(depth, dtype=np.float32),
        "rgb": rgb,
        "predictions": predictions,
        "transform_world_optical": transform_world_optical,
        "transform_base_from_world": transform_base_from_world,
        "robot_exclusion_model": robot_exclusion_model,
        "robot_link_poses_world": poses,
        "gt_objects": gt_objects,
        "provenance": provenance,
        "paths": {name: str(path.relative_to(REPO_ROOT)) for name, path in paths.items()},
        "scenario": scenario,
        "seed": seed,
        "table_top_z": float(world.scenario.table_top_z),
        "verification_render_seconds": None,
    }


def _run_offline_scene(
    case: dict[str, Any],
    *,
    split: str,
    frozen_perception_hash: str,
    config: Any,
    save_clouds: bool,
    collect_rgb: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from embodied_eval.scene_metrics import (
        evaluate_localization_and_geometry,
        evaluate_spatial_relations,
    )
    from embodied_scene.pipeline import (
        SceneObservationInput,
        SceneUnderstandingPipeline,
        perception_result_from_payload,
    )

    seed = int(case["seed"])
    verified = _verify_artifact_observation(
        split,
        case,
        frozen_perception_hash=frozen_perception_hash,
        load_rgb=collect_rgb,
    )
    predictions = verified["predictions"]
    perception = perception_result_from_payload(predictions)
    perception.metadata_json = json.dumps(
        {"config_hash": frozen_perception_hash, "source": "recorded_artifact"}
    )
    observation = SceneObservationInput(
        observation_id=verified["observation_id"],
        stamp_sim_s=float(verified["stamp_sim_s"]),
        reset_generation=int(verified["reset_generation"]),
        scene_frame="world",
        optical_frame_id="camera_color_optical_frame",
        camera_info=verified["camera_info"],
        depth_m=verified["depth"],
        rgb=verified["rgb"],
        transform_world_optical=verified["transform_world_optical"],
        transform_base_from_world=verified["transform_base_from_world"],
        transform_provenance="offline_replay_verified_snapshot_correspondence",
        robot_exclusion_model=verified["robot_exclusion_model"],
        robot_link_poses_world=verified["robot_link_poses_world"],
        source_mode="offline_artifact_replay",
        freshness_state="CURRENT",
        freshness_warnings=(
            "offline artifact replay observation; not a live observation; not authoritative for live planning",
        ),
        observation_age_sim_s=0.0,
        observation_age_wall_s=0.0,
        perception_metadata={"config_hash": frozen_perception_hash},
    )
    pipeline = SceneUnderstandingPipeline(config)
    pipeline_started = time.perf_counter()
    outcome = pipeline.process(
        observation,
        perception,
        collect_point_clouds=save_clouds,
    )
    pipeline_wall_s = time.perf_counter() - pipeline_started
    localization = evaluate_localization_and_geometry(
        outcome.graph.model_dump(mode="json") if outcome.graph is not None else {"objects": []},
        predictions,
        verified["gt_objects"],
        table_top_z=verified["table_top_z"],
    )
    spatial_config = {
        "lateral_separation_min_m": config.spatial.lateral_separation_min_m,
        "depth_separation_min_m": config.spatial.depth_separation_min_m,
        "relation_deadband_m": config.spatial.relation_deadband_m,
        "near_distance_m": config.spatial.near_distance_m,
        "near_deadband_m": config.spatial.near_deadband_m,
        "support_contact_tolerance_m": config.spatial.support_contact_tolerance_m,
        "support_footprint_overlap_min_fraction": config.spatial.support_footprint_overlap_min_fraction,
        "inside_xy_margin_m": config.spatial.inside_xy_margin_m,
        "inside_min_xy_containment_fraction": config.spatial.inside_min_xy_containment_fraction,
        "inside_below_rim_min_m": config.spatial.inside_below_rim_min_m,
        "size_ratio_threshold": config.spatial.size_ratio_threshold,
        "size_deadband_ratio": config.spatial.size_deadband_ratio,
        "obstruction_corridor_width_m": config.spatial.obstruction_corridor_width_m,
        "obstruction_corridor_height_margin_m": config.spatial.obstruction_corridor_height_margin_m,
        "obstruction_start_radius_m": config.spatial.obstruction_start_radius_m,
    }
    spatial = evaluate_spatial_relations(
        outcome.graph.model_dump(mode="json") if outcome.graph is not None else {"objects": []},
        localization,
        verified["gt_objects"],
        spatial_config=spatial_config,
        table_top_z=verified["table_top_z"],
    )
    graph_dir = ARTIFACTS / split / "offline/graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    graph_path = graph_dir / f"seed_{seed}.json"
    if outcome.graph is not None:
        _json_dump(graph_path, outcome.graph.model_dump(mode="json"))
    cloud_path = None
    if save_clouds and outcome.selected_point_clouds:
        cloud_dir = ARTIFACTS / split / "offline/point_clouds"
        cloud_dir.mkdir(parents=True, exist_ok=True)
        cloud_path = cloud_dir / f"seed_{seed}.npz"
        np.savez_compressed(cloud_path, **outcome.selected_point_clouds)
    record = {
        "status": "success" if outcome.success else "failed",
        "seed": seed,
        "scenario": case["scenario"],
        "split": split,
        "mode": "offline_artifact_replay",
        "attempt": 1,
        "protocol_version": PROTOCOL_VERSION,
        "scene_config_hash": config.config_hash,
        "perception_config_hash": frozen_perception_hash,
        "success": bool(outcome.success),
        "processing_status": outcome.processing_status,
        "completion_status": outcome.completion_status,
        "failure_code": outcome.failure_code,
        "failure_message": outcome.failure_message,
        "warnings": list(outcome.warnings),
        "provenance": verified["provenance"],
        "graph_path": str(graph_path.relative_to(REPO_ROOT)) if graph_path.is_file() else None,
        "point_clouds_path": (
            str(cloud_path.relative_to(REPO_ROOT)) if cloud_path is not None else None
        ),
        "graph_summary": (
            {
                "scene_id": outcome.graph.scene_id,
                "scene_version": outcome.graph.metadata.scene_version,
                "scene_freshness": outcome.graph.metadata.scene_freshness,
                "planning_usable": outcome.graph.metadata.planning_usable,
                "scene_quality": outcome.graph.metadata.scene_quality,
                "processing_status": outcome.graph.metadata.processing_status,
                "object_count": len(outcome.graph.objects),
                "semantic_object_count": sum(
                    1 for node in outcome.graph.objects if node.node_kind == "semantic_object"
                ),
                "unknown_obstacle_count": sum(
                    1 for node in outcome.graph.objects if node.node_kind == "unknown_obstacle"
                ),
                "visual_region_count": sum(
                    1 for node in outcome.graph.objects if node.node_kind == "visual_region"
                ),
                "relation_count": len(outcome.graph.relations),
                "abstention_count": len(outcome.graph.abstentions),
                "tracking_state_counts": {
                    state: sum(1 for node in outcome.graph.objects if node.tracking_state == state)
                    for state in ("TENTATIVE", "CONFIRMED", "LOST", "STALE")
                },
            }
            if outcome.graph is not None
            else {}
        ),
        "table_plane": outcome.table_plane,
        "obstacle_discovery": {
            k: v for k, v in outcome.unknown_obstacle_estimate.items() if k != "obstacles"
        },
        "rejected_detections": outcome.rejected_detections,
        "stage_timings_s": outcome.stage_timings_s,
        "pipeline_wall_s": float(pipeline_wall_s),
        "localization": localization,
        "spatial_relations": spatial,
        "tracking": {
            "created_ids": outcome.tracking_result.get("created_ids", []),
            "merged_duplicate_count": outcome.tracking_result.get("merged_duplicate_count", 0),
            "track_count": outcome.tracking_result.get("track_count", 0),
            "flags": outcome.tracking_result.get("flags", []),
        },
        "telemetry": _telemetry(),
        "resources": {
            "selected_point_clouds_saved": bool(cloud_path is not None),
        },
    }
    return record, outcome


def _completed_record(
    path: Path, config_hash: str, frozen_hash: str, seed: int
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        record = _json_load(path)
    except Exception:  # noqa: BLE001
        return None
    if (
        record.get("scene_config_hash") != config_hash
        or record.get("frozen_hash") != frozen_hash
        or int(record.get("seed", -1)) != int(seed)
    ):
        return None
    return record


def command_evaluate_offline(args: argparse.Namespace) -> int:
    from embodied_scene.configuration import load_scene_config

    split = str(args.split)
    config = load_scene_config(REPO_ROOT / "config")
    frozen = verify_frozen(require_frozen=(split == "final"))
    if split == "final":
        frozen_hash = frozen["frozen_hash"]
        frozen_perception_hash = frozen["config"]["perception_config_hash"]
    else:
        frozen_hash = frozen.get("frozen_hash", "unfrozen-calibration")
        frozen_perception_hash = _config_snapshot()["perception_config_hash"]
    manifest = build_manifest(split)
    manifest_path = MANIFEST_DIR / f"{split}_manifest.json"
    _json_dump(manifest_path, manifest)
    base = ARTIFACTS / split / "offline"
    paths = {
        "base": base,
        "scenes": base / "scenes",
        "attempts": base / "attempts",
        "graphs": base / "graphs",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    cases = list(manifest["cases"])
    if args.case_ids:
        wanted = {int(v) for v in args.case_ids.split(",") if v.strip()}
        cases = [case for case in cases if int(case["seed"]) in wanted]
    save_cloud_seeds = (
        {int(v) for v in args.save_cloud_seeds.split(",") if v.strip()}
        if args.save_cloud_seeds
        else set()
    )
    processed = 0
    for case in cases:
        if args.max_scenes and processed >= int(args.max_scenes):
            break
        seed = int(case["seed"])
        existing = _completed_record(
            paths["scenes"] / f"seed_{seed}.json",
            config.config_hash,
            frozen_hash,
            seed,
        )
        if existing is not None and not args.force and existing.get("status") == "success":
            print(json.dumps({"event": "skip_completed", "seed": seed}), flush=True)
            continue
        attempt_index = 1
        while (paths["attempts"] / f"seed_{seed}_attempt_{attempt_index}.json").exists():
            attempt_index += 1
        processed += 1
        print(
            json.dumps(
                {
                    "event": "scene_start",
                    "seed": seed,
                    "scenario": case["scenario"],
                    "attempt": attempt_index,
                }
            ),
            flush=True,
        )
        started = time.monotonic()
        try:
            record, _outcome = _run_offline_scene(
                case,
                split=split,
                frozen_perception_hash=frozen_perception_hash,
                config=config,
                save_clouds=seed in save_cloud_seeds,
                collect_rgb=seed in save_cloud_seeds,
            )
            record["attempt"] = attempt_index
            record["frozen_hash"] = frozen_hash
            record["evaluation_wall_s"] = float(time.monotonic() - started)
        except Exception as exc:  # noqa: BLE001
            import traceback as tb

            record = {
                "status": "failed",
                "seed": seed,
                "scenario": case["scenario"],
                "split": split,
                "mode": "offline_artifact_replay",
                "attempt": attempt_index,
                "protocol_version": PROTOCOL_VERSION,
                "scene_config_hash": config.config_hash,
                "perception_config_hash": frozen_perception_hash,
                "frozen_hash": frozen_hash,
                "success": False,
                "failure_code": type(exc).__name__,
                "failure_message": str(exc),
                "traceback": tb.format_exc()[-4000:],
                "evaluation_wall_s": float(time.monotonic() - started),
                "telemetry": _telemetry(),
            }
        _json_dump(paths["attempts"] / f"seed_{seed}_attempt_{attempt_index}.json", record)
        _json_dump(paths["scenes"] / f"seed_{seed}.json", record)
        print(
            json.dumps(
                {
                    "event": "scene_complete",
                    "seed": seed,
                    "status": record.get("status"),
                    "processing_status": record.get("processing_status"),
                    "objects": record.get("graph_summary", {}).get("object_count"),
                    "unknown": record.get("graph_summary", {}).get("unknown_obstacle_count"),
                    "wall_s": round(float(record.get("evaluation_wall_s", 0.0)), 3),
                }
            ),
            flush=True,
        )
    summary = summarize_offline(split, manifest, config, frozen_hash)
    summary_path = base / f"summary_{config.config_hash[:12]}.json"
    _json_dump(summary_path, summary)
    print(
        json.dumps(
            {
                "event": "summary_written",
                "path": str(summary_path.relative_to(REPO_ROOT)),
                "scenes": summary["scene_count"],
            }
        ),
        flush=True,
    )
    return 0


def _combine_latency(records: list[dict[str, Any]], key_path: tuple[str, ...]) -> dict[str, Any]:
    from embodied_eval.scene_metrics import latency_stats

    values: list[float] = []
    for record in records:
        current: Any = record
        for key in key_path:
            if not isinstance(current, dict) or key not in current:
                current = None
                break
            current = current[key]
        if isinstance(current, (int, float)):
            values.append(float(current))
    return latency_stats(values)


def summarize_offline(
    split: str,
    manifest: dict[str, Any],
    config: Any,
    frozen_hash: str,
) -> dict[str, Any]:
    from embodied_eval.scene_metrics import (
        latency_stats,
        summarize_localization_reports,
        summarize_spatial_reports,
    )

    scenes_dir = ARTIFACTS / split / "offline/scenes"
    records: list[dict[str, Any]] = []
    missing: list[int] = []
    for case in manifest["cases"]:
        seed = int(case["seed"])
        path = scenes_dir / f"seed_{seed}.json"
        if path.is_file():
            record = _json_load(path)
            record["seed"] = seed
            record["scenario"] = case["scenario"]
            records.append(record)
        else:
            missing.append(seed)
    successful = [record for record in records if record.get("status") == "success"]
    localization_reports = [
        record["localization"]
        for record in successful
        if isinstance(record.get("localization"), dict)
    ]
    spatial_reports = [
        record["spatial_relations"]
        for record in successful
        if isinstance(record.get("spatial_relations"), dict)
    ]
    localization_summary = summarize_localization_reports(localization_reports)
    spatial_summary = summarize_spatial_reports(spatial_reports)
    # Rejection reasons across all scenes.
    rejection_reasons: dict[str, int] = {}
    for record in successful:
        for rejection in record.get("rejected_detections", []):
            for reason in rejection.get("reasons", []):
                rejection_reasons[str(reason)] = rejection_reasons.get(str(reason), 0) + 1
    stage_names = set()
    for record in successful:
        stage_names.update(record.get("stage_timings_s", {}).keys())
    timings = {
        name: latency_stats(
            [
                float(record["stage_timings_s"][name])
                for record in successful
                if name in record.get("stage_timings_s", {})
            ]
        )
        for name in sorted(stage_names)
    }
    # Mask decoding / extraction breakdown from point cloud summaries if present.
    memory = {
        "process_rss_mib": latency_stats(
            [
                float(record["telemetry"]["process_rss_mib"])
                for record in successful
                if isinstance(record.get("telemetry"), dict)
                and record["telemetry"].get("process_rss_mib") is not None
            ]
        ),
        "available_mem_mib": latency_stats(
            [
                float(record["telemetry"]["mem_available_mib"])
                for record in successful
                if isinstance(record.get("telemetry"), dict)
                and record["telemetry"].get("mem_available_mib") is not None
            ]
        ),
        "cpu_thermal_telemetry": "unavailable_in_wsl2",
    }
    return {
        "split": split,
        "mode": "offline_artifact_replay",
        "protocol_version": PROTOCOL_VERSION,
        "scene_count": len(records),
        "manifest_scene_count": manifest["seed_count"],
        "successful_scene_count": len(successful),
        "failed_scene_count": len(records) - len(successful),
        "missing_scene_seeds": missing,
        "scene_config_hash": config.config_hash,
        "frozen_hash": frozen_hash,
        "manifest_hash": manifest["manifest_hash"],
        "reused_recorded_observations": int(len(successful)),
        "newly_executed_foundation_model_requests": 0,
        "scene_success_rate": float(len(successful) / max(1, len(records))),
        "localization_geometry": localization_summary,
        "spatial_relations": spatial_summary,
        "reported_rejection_reasons": rejection_reasons,
        "timings": timings,
        "pipeline_wall_s": latency_stats(
            [
                float(record["pipeline_wall_s"])
                for record in successful
                if "pipeline_wall_s" in record
            ]
        ),
        "evaluation_wall_s_total": latency_stats(
            [
                float(record["evaluation_wall_s"])
                for record in records
                if record.get("evaluation_wall_s") is not None
            ]
        ),
        "memory": memory,
        "failed_scene_records": [
            {
                "seed": record["seed"],
                "scenario": record.get("scenario"),
                "failure_code": record.get("failure_code"),
                "failure_message": record.get("failure_message"),
            }
            for record in records
            if record.get("status") != "success"
        ],
        "per_scene_summary": [
            {
                "seed": record["seed"],
                "scenario": record.get("scenario"),
                "status": record.get("status"),
                "matched": record.get("localization", {}).get("matched_count"),
                "visible_gt": record.get("localization", {}).get("gt_visible_physical_count"),
                "unknown_obstacles": record.get("graph_summary", {}).get("unknown_obstacle_count"),
                "stage_timings_s": record.get("stage_timings_s", {}),
                "pipeline_wall_s": record.get("pipeline_wall_s"),
            }
            for record in records
        ],
    }


def command_summarize(args: argparse.Namespace) -> int:
    from embodied_scene.configuration import load_scene_config

    config = load_scene_config(REPO_ROOT / "config")
    manifest = build_manifest(args.split)
    frozen = verify_frozen(require_frozen=(args.split == "final"))
    frozen_hash = frozen.get("frozen_hash", "unfrozen-calibration")
    summary = summarize_offline(args.split, manifest, config, frozen_hash)
    path = ARTIFACTS / args.split / f"offline/summary_{config.config_hash[:12]}.json"
    _json_dump(path, summary)
    print(
        json.dumps(
            {
                "path": str(path.relative_to(REPO_ROOT)),
                **{
                    k: summary[k]
                    for k in ("scene_count", "successful_scene_count", "failed_scene_count")
                },
            }
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("manifest")
    sub.add_parser("freeze")
    evaluate = sub.add_parser("evaluate-offline")
    evaluate.add_argument("--split", choices=["calibration", "final"], required=True)
    evaluate.add_argument("--max-scenes", type=int, default=0)
    evaluate.add_argument("--case-ids", default="")
    evaluate.add_argument("--save-cloud-seeds", default="")
    evaluate.add_argument("--force", action="store_true")
    summarize = sub.add_parser("summarize")
    summarize.add_argument("--split", choices=["calibration", "final"], required=True)
    args = parser.parse_args()
    if args.command == "manifest":
        return command_manifest(args)
    if args.command == "freeze":
        return command_freeze(args)
    if args.command == "evaluate-offline":
        return command_evaluate_offline(args)
    if args.command == "summarize":
        return command_summarize(args)
    raise ValueError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
