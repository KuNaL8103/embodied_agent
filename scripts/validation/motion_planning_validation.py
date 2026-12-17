#!/usr/bin/env python3
"""Resumable quantitative motion-planning validation and evidence runner.

This tool is part of the validation tooling (outside runtime packages). It uses
explicit controlled collision-object fixtures and real ROS 2 simulation
interfaces. It is not part of the autonomous runtime path.
"""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in ("src/embodied_motion", "src/embodied_sim", "src/embodied_eval"):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

from embodied_motion.collision_checker import CollisionChecker
from embodied_motion.collision_objects import CollisionObject
from embodied_motion.configuration import load_motion_config
from embodied_motion.direct_interpolation import DirectInterpolationPlanner
from embodied_motion.ik_solver import IkSolver
from embodied_motion.kinematics import RobotKinematics
from embodied_motion.planning_scene import PlanningScene
from embodied_motion.planning_types import (
    ExecutionStatus,
    FailureReason,
    GeometryType,
    Pose,
    Provenance,
)
from embodied_motion.rrt_connect import RRTConnectPlanner
from embodied_motion.trajectory_timing import TrajectoryTimer
from embodied_sim.configuration import load_robot_config

ROBOT_CFG = load_robot_config(REPO_ROOT / "config")
MOTION_CFG = load_motion_config(REPO_ROOT / "config")
KINEMATICS = RobotKinematics(ROBOT_CFG)
HOME = np.asarray(ROBOT_CFG.home_arm_qpos, dtype=float)
JOINT_LIMITS = np.asarray(ROBOT_CFG.joint_position_limits, dtype=float)
TABLE_TOP_Z = MOTION_CFG.table.position_m[2] + MOTION_CFG.table.half_extents_m[2]
ARTIFACTS = REPO_ROOT / "artifacts/motion_planning"
MANIFEST_DIR = ARTIFACTS / "manifest"
RESULTS_DIR = ARTIFACTS / "results"
RUNTIME_CONFIG_DIR = ARTIFACTS / "runtime_config"
DESIGN_DIR = ARTIFACTS / "design"

FROZEN_IK_POSITION_TOLERANCE_M = MOTION_CFG.ik.position_tolerance_m
FROZEN_IK_ORIENTATION_TOLERANCE_RAD = MOTION_CFG.ik.orientation_tolerance_rad
PLANNING_TIMEOUT_S = 5.0
EXECUTION_SETUP_TIMEOUT_S = 5.0


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _development_seeds() -> list[int]:
    splits = yaml.safe_load((REPO_ROOT / "benchmarks/splits.yaml").read_text(encoding="utf-8"))
    seeds = [int(v) for v in splits["splits"]["development"]["seeds"]]
    assert len(seeds) >= 50
    return seeds


def _scene_checker(objects: list[CollisionObject] | None = None, carried=None):
    scene = PlanningScene(ROBOT_CFG, MOTION_CFG, initial_objects=objects or [])
    if carried is not None:
        scene.attach_carried_object(carried[0], carried[1])
    snapshot = scene.snapshot()
    checker = scene.create_checker_from_snapshot(snapshot)
    return scene, snapshot, checker


# ------------------------------------------------------------------ telemetry
def _read_meminfo() -> dict[str, float] | None:
    try:
        lines = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    values: dict[str, float] = {}
    for line in lines:
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:"):
            values[parts[0].rstrip(":")] = float(parts[1]) / 1024.0
    return values


def _read_nvidia_telemetry() -> dict[str, Any]:
    result: dict[str, Any] = {
        "gpu_temp_c": None,
        "gpu_memory_used_mib": None,
        "gpu_memory_total_mib": None,
        "available": False,
    }
    if shutil.which("nvidia-smi") is None:
        return result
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
    except Exception:  # noqa: BLE001
        return result
    if proc.returncode != 0 or not proc.stdout.strip():
        return result
    parts = [part.strip() for part in proc.stdout.strip().splitlines()[0].split(",")]
    try:
        result["gpu_temp_c"] = float(parts[0])
        result["gpu_memory_used_mib"] = float(parts[1])
        result["gpu_memory_total_mib"] = float(parts[2])
        result["available"] = True
    except (IndexError, ValueError):
        return result
    return result


def _cpu_temp_availability() -> dict[str, Any]:
    candidates = (
        sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp"))
        if Path("/sys/class/thermal").exists()
        else []
    )
    readable = []
    for candidate in candidates:
        try:
            value = float(candidate.read_text(encoding="utf-8").strip())
            if value > 0:
                readable.append({"path": str(candidate), "millidegrees_c": value})
        except (OSError, ValueError):
            continue
    return {
        "available": bool(readable),
        "reason": None if readable else "no readable CPU thermal zones in WSL2 environment",
        "sensors": readable,
    }


def _telemetry_snapshot() -> dict[str, Any]:
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = None
    mem = _read_meminfo() or {}
    return {
        "wall_time_unix": time.time(),
        "load_average": {"1m": load1, "5m": load5, "15m": load15},
        "memory_available_mib": mem.get("MemAvailable"),
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "gpu": _read_nvidia_telemetry(),
        "cpu_thermal": _cpu_temp_availability(),
        "cpu_count": os.cpu_count(),
        "note": "CPU temperature telemetry is unavailable in the WSL2 environment; "
        "bounded batches and process-level cooldowns are used.",
    }


def _cooldown(telemetry: dict[str, Any], timeout_s: float = 25.0) -> dict[str, Any]:
    """Wait for host load to settle using available telemetry (not a fixed 2 s delay)."""
    cpu_count = os.cpu_count() or 1
    load_target = max(1.5, 0.25 * cpu_count)
    started = time.monotonic()
    samples = []
    while time.monotonic() - started < timeout_s:
        snapshot = _telemetry_snapshot()
        samples.append(snapshot)
        try:
            load1 = os.getloadavg()[0]
        except OSError:
            load1 = 0.0
        gpu_temp = snapshot["gpu"].get("gpu_temp_c")
        gpu_ok = gpu_temp is None or gpu_temp <= 75.0
        if load1 <= load_target and gpu_ok and time.monotonic() - started >= 1.0:
            break
        time.sleep(0.5)
    return {
        "waited_s": time.monotonic() - started,
        "load_target": load_target,
        "samples": samples[-1:],
        "telemetry_available": telemetry["cpu_thermal"]["available"],
        "gpu_available": telemetry["gpu"]["available"],
    }


# ------------------------------------------------------------------- manifest
def _sample_clipped(rng: np.random.Generator, centre: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(
        centre + rng.uniform(-scale, scale, size=7),
        JOINT_LIMITS[:, 0] + 0.02,
        JOINT_LIMITS[:, 1] - 0.02,
    )


def generate_manifest_a(args: argparse.Namespace) -> dict[str, Any]:
    del args
    seeds = _development_seeds()[:50]
    scene, snapshot, checker = _scene_checker()
    cases = []
    exclusions = []
    started = time.perf_counter()
    for index, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        case_id = f"A{index:02d}"
        found = None
        attempts = 0
        last_reason = "no attempts"
        while attempts < 3000:
            attempts += 1
            start = _sample_clipped(rng, HOME, 0.48)
            goal = _sample_clipped(rng, HOME, 0.62)
            if float(np.linalg.norm(goal - start)) < 0.22:
                last_reason = "start_goal_too_close"
                continue
            try:
                start_pose = KINEMATICS.forward_kinematics(start)
                goal_pose = KINEMATICS.forward_kinematics(goal)
            except Exception as exc:  # noqa: BLE001
                last_reason = f"fk_error:{type(exc).__name__}"
                continue
            if (
                start_pose.position[2] < TABLE_TOP_Z + 0.14
                or goal_pose.position[2] < TABLE_TOP_Z + 0.14
            ):
                last_reason = "tcp_too_low"
                continue
            start_check = checker.check_state(start)
            if not start_check.valid:
                last_reason = "start_in_collision"
                continue
            goal_check = checker.check_state(goal)
            if not goal_check.valid:
                last_reason = "goal_in_collision"
                continue
            home_to_start = checker.check_motion(HOME, start)
            if not home_to_start.valid:
                last_reason = "home_to_start_collision"
                continue
            reference = checker.check_motion(start, goal)
            if not reference.valid:
                last_reason = "direct_reference_collision"
                continue
            found = {
                "case_id": case_id,
                "seed": int(seed),
                "start_configuration": [float(v) for v in start],
                "goal_configuration": [float(v) for v in goal],
                "setup_path_valid": True,
                "reference_connectivity": {
                    "method": "direct_joint_interpolation_collision_free_reference",
                    "min_clearance_m": float(reference.min_clearance_m),
                    "checked_states": int(reference.checked_states),
                    "start_tcp_m": [float(v) for v in start_pose.position],
                    "goal_tcp_m": [float(v) for v in goal_pose.position],
                },
                "generation_attempts": attempts,
            }
            break
        if found is None:
            exclusions.append({"case_id": case_id, "seed": int(seed), "reason": last_reason})
        else:
            cases.append(found)
    manifest = {
        "experiment": "A_obstacle_free",
        "description": "Controlled obstacle-free joint-space planning and execution validation cases.",
        "schema_version": 1,
        "created_unix": time.time(),
        "generation_duration_s": time.perf_counter() - started,
        "development_seeds_used": [int(case["seed"]) for case in cases],
        "held_out_seeds_used": [],
        "config": {
            "motion_config_hash": _sha256_file(REPO_ROOT / "config/motion.yaml"),
            "motion_config": dataclasses.asdict(MOTION_CFG),
            "planning_timeout_s": PLANNING_TIMEOUT_S,
            "planner_seed_policy": "case seed modulo 65536 + 1",
            "success_definition": "Frozen feasibility reference path is collision-free; "
            "planner returns a post-validated collision-free path within timeout.",
        },
        "generated_cases": len(cases) + len(exclusions),
        "feasible_cases": len(cases),
        "excluded_cases": exclusions,
        "cases": cases,
    }
    _json_dump(MANIFEST_DIR / "experiment_a_cases.json", manifest)
    return manifest


def _obstacle_object(case: dict[str, Any]) -> CollisionObject:
    obstacle = case["obstacle"]
    return CollisionObject(
        "obstacle_0",
        GeometryType.BOX,
        tuple(float(v) for v in obstacle["position_m"]),
        size_m=tuple(float(v) for v in obstacle["size_m"]),
        source=Provenance.CONTROLLED_FIXTURE,
    )


def generate_manifest_b(args: argparse.Namespace) -> dict[str, Any]:
    del args
    seeds = _development_seeds()[:50]
    cases = []
    rejected_attempts: list[dict[str, Any]] = []
    design_started = time.perf_counter()
    rrt_timer = TrajectoryTimer(ROBOT_CFG, MOTION_CFG)
    for index, seed in enumerate(seeds):
        rng = np.random.default_rng(seed + 5000)
        case_id = f"B{index:02d}"
        found = None
        attempts = 0
        while attempts < 1200:
            attempts += 1
            # Sample start close to home so the controlled setup path is safe.
            start = _sample_clipped(rng, HOME, 0.34)
            goal = _sample_clipped(rng, HOME, 0.65)
            if float(np.linalg.norm(goal - start)) < 0.25:
                rejected_attempts.append(
                    {"case_id": case_id, "attempt": attempts, "reason": "distance"}
                )
                continue
            # Build an obstacle intersected by the direct joint-space sweep.
            fraction = float(rng.uniform(0.35, 0.65))
            mid_q = start + fraction * (goal - start)
            mid_tcp = KINEMATICS.forward_kinematics(mid_q).position
            sx = float(rng.uniform(0.03, 0.06))
            sy = float(rng.uniform(0.04, 0.11))
            desired_top = float(mid_tcp[2] + rng.uniform(-0.10, 0.02))
            sz = float(np.clip(desired_top - TABLE_TOP_Z, 0.12, 0.34))
            x = float(np.clip(mid_tcp[0] + rng.uniform(-0.07, 0.07), 0.36, 0.64))
            y = float(np.clip(mid_tcp[1] + rng.uniform(-0.07, 0.07), -0.28, 0.28))
            footprint_radius = 0.5 * math.hypot(sx, sy)
            if not (
                0.27 + footprint_radius <= x <= 0.73 - footprint_radius
                and -0.38 + footprint_radius <= y <= 0.38 - footprint_radius
            ):
                rejected_attempts.append(
                    {"case_id": case_id, "attempt": attempts, "reason": "outside_workspace"}
                )
                continue
            obstacle = {
                "object_id": "obstacle_0",
                "geometry_type": "box",
                "position_m": [x, y, TABLE_TOP_Z + 0.5 * sz],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "size_m": [sx, sy, sz],
                "source": "controlled_fixture",
            }
            obstacle_obj = _obstacle_object({"obstacle": obstacle})
            scene, snapshot, checker = _scene_checker([obstacle_obj])
            try:
                start_check = checker.check_state(start)
                goal_check = checker.check_state(goal)
            except Exception as exc:  # noqa: BLE001
                rejected_attempts.append(
                    {"case_id": case_id, "attempt": attempts, "reason": f"state_error:{exc}"}
                )
                continue
            if not start_check.valid:
                rejected_attempts.append(
                    {"case_id": case_id, "attempt": attempts, "reason": "start_collision"}
                )
                continue
            if not goal_check.valid:
                rejected_attempts.append(
                    {"case_id": case_id, "attempt": attempts, "reason": "goal_collision"}
                )
                continue
            setup_motion = checker.check_motion(HOME, start)
            if not setup_motion.valid:
                rejected_attempts.append(
                    {"case_id": case_id, "attempt": attempts, "reason": "setup_collision"}
                )
                continue
            direct = checker.check_motion(start, goal)
            if direct.valid:
                rejected_attempts.append(
                    {"case_id": case_id, "attempt": attempts, "reason": "direct_valid"}
                )
                continue
            if direct.collision is None or direct.collision.violating_category != "environment":
                rejected_attempts.append(
                    {"case_id": case_id, "attempt": attempts, "reason": "direct_fail_category"}
                )
                continue
            if (
                direct.collision.violating_pair is None
                or "obstacle_0" not in direct.collision.violating_pair
            ):
                rejected_attempts.append(
                    {"case_id": case_id, "attempt": attempts, "reason": "direct_fail_not_obstacle"}
                )
                continue
            if not direct.intermediate_collision:
                rejected_attempts.append(
                    {
                        "case_id": case_id,
                        "attempt": attempts,
                        "reason": "not_intermediate_collision",
                    }
                )
                continue
            # Design-time feasibility check; final planning is executed fresh.
            planner = RRTConnectPlanner(ROBOT_CFG, MOTION_CFG, KINEMATICS, None)
            outcome = planner.plan(
                start,
                goal_configuration=goal,
                snapshot=snapshot,
                checker=checker,
                timeout_s=PLANNING_TIMEOUT_S,
                seed=int(seed) % 65536 + 1,
            )
            if not outcome.success:
                rejected_attempts.append(
                    {
                        "case_id": case_id,
                        "attempt": attempts,
                        "reason": f"design_rrt_failed:{outcome.failure_reason.value}",
                    }
                )
                continue
            timing = rrt_timer.time_parameterize(
                outcome.geometric_path, checker=checker, scene_version=snapshot.version
            )
            if not timing.success:
                rejected_attempts.append(
                    {
                        "case_id": case_id,
                        "attempt": attempts,
                        "reason": f"design_timing_failed:{timing.failure_reason.value}",
                    }
                )
                continue
            found = {
                "case_id": case_id,
                "seed": int(seed),
                "start_configuration": [float(v) for v in start],
                "goal_configuration": [float(v) for v in goal],
                "setup_path_valid": True,
                "obstacle": obstacle,
                "direct_interpolation_expected_failure": {
                    "reason": direct.collision.violating_category,
                    "pair": direct.collision.violating_pair,
                    "min_clearance_m": float(direct.min_clearance_m),
                    "intermediate_collision": bool(direct.intermediate_collision),
                },
                "design_feasibility": {
                    "method": "design_phase_rrt_connect_plan_and_timing_validation",
                    "rrt_success": True,
                    "waypoint_count": int(outcome.waypoint_count),
                    "timing_duration_s": float(timing.duration_s),
                    "timing_scale": float(
                        timing.trajectory.metadata.get("controller_time_scale", 1.0)
                        if timing.trajectory
                        else 1.0
                    ),
                },
                "generation_attempts": attempts,
            }
            break
        if found is None:
            raise RuntimeError(f"failed to generate feasible obstacle case {case_id}")
        cases.append(found)
        print(
            f"generated {case_id} seed={seed} attempts={attempts} "
            f"obstacle_size={found['obstacle']['size_m']}",
            flush=True,
        )
    manifest = {
        "experiment": "B_obstacle_containing",
        "description": "Controlled obstacle-containing joint-space planning and execution cases "
        "with explicit fixed live-simulation obstacle fixtures matching the isolated planning scene.",
        "schema_version": 1,
        "created_unix": time.time(),
        "generation_duration_s": time.perf_counter() - design_started,
        "development_seeds_used": [int(case["seed"]) for case in cases],
        "held_out_seeds_used": [],
        "config": {
            "motion_config_hash": _sha256_file(REPO_ROOT / "config/motion.yaml"),
            "motion_config": dataclasses.asdict(MOTION_CFG),
            "planning_timeout_s": PLANNING_TIMEOUT_S,
            "planner_seed_policy": "case seed modulo 65536 + 1",
            "success_definition": "RRT-Connect returns a post-validated collision-free timed "
            "trajectory within timeout; direct interpolation is rejected on identical validation rules.",
        },
        "generated_cases": len(cases),
        "feasible_cases": len(cases),
        "excluded_cases": [],
        "cases": cases,
    }
    _json_dump(MANIFEST_DIR / "experiment_b_cases.json", manifest)
    _json_dump(
        DESIGN_DIR / "manifest_b_design_attempts.json",
        {
            "created_unix": time.time(),
            "duration_s": time.perf_counter() - design_started,
            "total_rejected_attempts": len(rejected_attempts),
            "rejection_reason_counts": _count_by_key(rejected_attempts, "reason"),
            "rejected_attempts": rejected_attempts[-500:],
        },
    )
    return manifest


def freeze_manifest(args: argparse.Namespace) -> dict[str, Any]:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest_a_path = MANIFEST_DIR / "experiment_a_cases.json"
    manifest_b_path = MANIFEST_DIR / "experiment_b_cases.json"
    if not manifest_a_path.is_file():
        generate_manifest_a(args)
    if not manifest_b_path.is_file():
        generate_manifest_b(args)
    manifest_a = _json_load(manifest_a_path)
    manifest_b = _json_load(manifest_b_path)
    motion_hash = _sha256_file(REPO_ROOT / "config/motion.yaml")
    for manifest in (manifest_a, manifest_b):
        if manifest["config"]["motion_config_hash"] != motion_hash:
            raise RuntimeError(
                "manifest config hash does not match current config/motion.yaml; regenerate "
                "manifests explicitly before freezing"
            )
    frozen = {
        "schema_version": 1,
        "frozen_unix": time.time(),
        "development_seeds_only": True,
        "held_out_seeds_used": [],
        "config_hashes": {
            "motion_yaml": motion_hash,
            "robot_yaml": _sha256_file(REPO_ROOT / "config/robot.yaml"),
            "safety_yaml": _sha256_file(REPO_ROOT / "config/safety.yaml"),
        },
        "frozen_thresholds": {
            "ik_position_tolerance_m": FROZEN_IK_POSITION_TOLERANCE_M,
            "ik_orientation_tolerance_rad": FROZEN_IK_ORIENTATION_TOLERANCE_RAD,
            "environment_clearance_m": MOTION_CFG.collision.environment_clearance_m,
            "self_clearance_m": MOTION_CFG.collision.self_clearance_m,
            "carried_clearance_m": MOTION_CFG.collision.carried_clearance_m,
            "planning_timeout_s": PLANNING_TIMEOUT_S,
            "success_definition_obstacle_free": manifest_a["config"]["success_definition"],
            "success_definition_obstacle": manifest_b["config"]["success_definition"],
        },
        "manifests": {
            "experiment_a": {
                "path": str(manifest_a_path.relative_to(REPO_ROOT)),
                "sha256": _sha256_file(manifest_a_path),
                "cases": len(manifest_a["cases"]),
            },
            "experiment_b": {
                "path": str(manifest_b_path.relative_to(REPO_ROOT)),
                "sha256": _sha256_file(manifest_b_path),
                "cases": len(manifest_b["cases"]),
            },
        },
    }
    _json_dump(MANIFEST_DIR / "frozen_manifest.json", frozen)
    print(json.dumps(frozen, indent=2))
    return frozen


def _verify_frozen_manifest() -> tuple[dict[str, Any], dict[str, Any]]:
    frozen_path = MANIFEST_DIR / "frozen_manifest.json"
    if not frozen_path.is_file():
        raise RuntimeError("frozen_manifest.json missing; run `manifest` and `freeze` first")
    frozen = _json_load(frozen_path)
    current_motion_hash = _sha256_file(REPO_ROOT / "config/motion.yaml")
    if frozen["config_hashes"]["motion_yaml"] != current_motion_hash:
        raise RuntimeError("motion.yaml changed after manifest freeze")
    for key in ("experiment_a", "experiment_b"):
        path = REPO_ROOT / frozen["manifests"][key]["path"]
        if _sha256_file(path) != frozen["manifests"][key]["sha256"]:
            raise RuntimeError(f"manifest {key} changed after freeze")
    manifest_a = _json_load(REPO_ROOT / frozen["manifests"]["experiment_a"]["path"])
    manifest_b = _json_load(REPO_ROOT / frozen["manifests"]["experiment_b"]["path"])
    return manifest_a, manifest_b


def _count_by_key(records: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        value = str(record.get(key, "UNKNOWN"))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


# ---------------------------------------------------------------- IK validation
def _latency_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean_s": None, "median_s": None, "p95_s": None, "max_s": None, "min_s": None}
    array = np.asarray(values, dtype=float)
    return {
        "mean_s": float(np.mean(array)),
        "median_s": float(np.median(array)),
        "p95_s": float(np.percentile(array, 95)),
        "max_s": float(np.max(array)),
        "min_s": float(np.min(array)),
    }


def run_ik(args: argparse.Namespace) -> dict[str, Any]:
    del args
    _verify_frozen_manifest()
    scene, snapshot, checker = _scene_checker()
    ik_solver = IkSolver(KINEMATICS, MOTION_CFG)
    seeds = _development_seeds()[:40]
    records = []
    failures = []
    latencies = []
    positions_residuals = []
    orientations_residuals = []
    restarts_used = []
    # Generate deterministic reachable poses from known valid joint configurations.
    for seed in seeds:
        rng = np.random.default_rng(seed)
        target_q = None
        for _ in range(500):
            candidate = _sample_clipped(rng, HOME, 0.45)
            result_state = checker.check_state(candidate)
            if result_state.valid:
                target_q = candidate
                break
        if target_q is None:
            failures.append({"seed": seed, "reason": "no_valid_roundtrip_configuration"})
            continue
        target_pose = KINEMATICS.forward_kinematics(target_q)
        seed_q = np.clip(
            target_q + rng.normal(0.0, 0.15, size=7),
            JOINT_LIMITS[:, 0] + 0.01,
            JOINT_LIMITS[:, 1] - 0.01,
        )
        result = ik_solver.solve(
            target_pose,
            seed_q,
            checker=checker,
            gripper_width_m=snapshot.gripper_width_m,
            position_tolerance_m=FROZEN_IK_POSITION_TOLERANCE_M,
            orientation_tolerance_rad=FROZEN_IK_ORIENTATION_TOLERANCE_RAD,
            number_of_restarts=MOTION_CFG.ik.number_of_restarts,
            timeout_s=MOTION_CFG.ik.timeout_s,
        )
        latencies.append(result.runtime_s)
        restarts_used.append(result.restarts_used)
        record = {
            "seed": int(seed),
            "success": bool(result.success),
            "failure_reason": result.failure_reason.value,
            "position_error_m": float(result.position_error_m)
            if math.isfinite(result.position_error_m)
            else None,
            "orientation_error_rad": float(result.orientation_error_rad)
            if math.isfinite(result.orientation_error_rad)
            else None,
            "iterations": int(result.iterations),
            "restarts_used": int(result.restarts_used),
            "runtime_s": float(result.runtime_s),
            "candidate_count": len(result.candidates),
            "collision_valid": bool(result.collision_valid),
            "message": result.message,
        }
        if result.success:
            assert result.solution is not None
            recovered = KINEMATICS.forward_kinematics(result.solution)
            independent_position_error, independent_orientation_error = KINEMATICS.pose_error(
                recovered, target_pose
            )
            record["independent_fk_position_error_m"] = float(independent_position_error)
            record["independent_fk_orientation_error_rad"] = float(independent_orientation_error)
            positions_residuals.append(independent_position_error)
            orientations_residuals.append(independent_orientation_error)
            record["within_frozen_tolerance"] = bool(
                independent_position_error <= FROZEN_IK_POSITION_TOLERANCE_M
                and independent_orientation_error <= FROZEN_IK_ORIENTATION_TOLERANCE_RAD
            )
        records.append(record)

    # Explicit failure probes (invalid inputs, unreachable target, collision-invalid target).
    probes = []
    target_pose = KINEMATICS.forward_kinematics(HOME)
    probes.append(
        {
            "probe": "invalid_frame",
            "result": ik_solver.solve(target_pose, HOME, frame_id="unsupported").as_dict(),
        }
    )
    probes.append(
        {
            "probe": "invalid_seed_shape",
            "result": ik_solver.solve(target_pose, [0.0] * 6).as_dict(),
        }
    )
    probes.append(
        {
            "probe": "invalid_seed_nonfinite",
            "result": ik_solver.solve(target_pose, [math.nan] + list(HOME[1:])).as_dict(),
        }
    )
    far_pose = Pose((5.0, 0.0, 1.0), target_pose.orientation_xyzw)
    probes.append(
        {
            "probe": "unreachable_target",
            "result": ik_solver.solve(
                far_pose,
                HOME,
                checker=checker,
                maximum_iterations=30,
                timeout_s=0.5,
                number_of_restarts=1,
            ).as_dict(),
        }
    )
    timeout_probe = ik_solver.solve(target_pose, HOME, timeout_s=1e-9)
    probes.append({"probe": "timeout", "result": timeout_probe.as_dict()})
    obstacle_anchor_q = HOME + np.array([0.1, -0.05, 0.04, 0.06, -0.03, 0.05, 0.02])
    obstacle_anchor_pose = KINEMATICS.forward_kinematics(obstacle_anchor_q)
    obstacle_obj = CollisionObject(
        "ik_collision_obstacle",
        GeometryType.BOX,
        obstacle_anchor_pose.position_m,
        size_m=(0.08, 0.08, 0.08),
        source=Provenance.CONTROLLED_FIXTURE,
    )
    blocked_scene, blocked_snapshot, blocked_checker = _scene_checker([obstacle_obj])
    collision_probe = ik_solver.solve(
        obstacle_anchor_pose,
        obstacle_anchor_q,
        checker=blocked_checker,
        number_of_restarts=2,
        timeout_s=1.0,
    )
    probes.append({"probe": "collision_invalid", "result": collision_probe.as_dict()})

    reachable = [
        record
        for record in records
        if record["success"] and record.get("within_frozen_tolerance", False)
    ]
    payload = {
        "experiment": "IK_roundtrip_validation",
        "created_unix": time.time(),
        "frozen_tolerances": {
            "position_m": FROZEN_IK_POSITION_TOLERANCE_M,
            "orientation_rad": FROZEN_IK_ORIENTATION_TOLERANCE_RAD,
        },
        "requests": len(records),
        "valid_solutions": len(reachable),
        "valid_solution_rate": len(reachable) / len(records) if records else 0.0,
        "failures": [record for record in records if not record["success"]],
        "failure_reason_counts": _count_by_key(
            [record for record in records if not record["success"]], "failure_reason"
        ),
        "position_residual_m": {
            "mean": float(np.mean(positions_residuals)) if positions_residuals else None,
            "median": float(np.median(positions_residuals)) if positions_residuals else None,
            "p95": float(np.percentile(positions_residuals, 95)) if positions_residuals else None,
            "max": float(np.max(positions_residuals)) if positions_residuals else None,
        },
        "orientation_residual_rad": {
            "mean": float(np.mean(orientations_residuals)) if orientations_residuals else None,
            "median": float(np.median(orientations_residuals)) if orientations_residuals else None,
            "p95": float(np.percentile(orientations_residuals, 95))
            if orientations_residuals
            else None,
            "max": float(np.max(orientations_residuals)) if orientations_residuals else None,
        },
        "latency": _latency_stats(latencies),
        "restart_count": {
            "mean": float(np.mean(restarts_used)) if restarts_used else None,
            "median": float(np.median(restarts_used)) if restarts_used else None,
            "max": int(np.max(restarts_used)) if restarts_used else None,
        },
        "failure_probes": [
            {
                "probe": probe["probe"],
                "success": bool(probe["result"]["success"]),
                "failure_reason": probe["result"]["failure_reason"],
                "message": probe["result"]["message"],
            }
            for probe in probes
        ],
        "failure_probe_expected_all_failed": all(
            not probe["result"]["success"] for probe in probes
        ),
        "records": records,
        "telemetry": _telemetry_snapshot(),
    }
    _json_dump(RESULTS_DIR / "ik.json", payload)
    print(
        json.dumps(
            {
                "requests": payload["requests"],
                "valid_solutions": payload["valid_solutions"],
                "valid_solution_rate": payload["valid_solution_rate"],
                "latency": payload["latency"],
            },
            indent=2,
        )
    )
    return payload


# ------------------------------------------------------------ planning phases
def _plan_timing_record(result, timer: TrajectoryTimer, checker, version: int) -> dict[str, Any]:
    record: dict[str, Any] = {
        "plan_success": bool(result.success),
        "failure_reason": result.failure_reason.value,
        "message": result.message,
        "planning_time_s": float(result.planning_time_s),
        "path_length": float(result.path_length),
        "waypoint_count": int(result.waypoint_count),
        "validity_check_count": int(result.validity_check_count),
        "min_sampled_clearance_m": float(result.min_sampled_clearance_m),
        "simplified": bool(result.simplified),
        "timing_success": False,
        "timing_failure_reason": None,
        "duration_s": None,
        "max_velocity_rad_s": None,
        "max_acceleration_rad_s2": None,
        "limit_violations": 0,
        "post_validation_valid": False,
        "controller_time_scale": None,
        "timing_time_s": None,
    }
    if not result.success:
        return record
    timing = timer.time_parameterize(result.geometric_path, checker=checker, scene_version=version)
    record["timing_success"] = bool(timing.success)
    record["timing_failure_reason"] = timing.failure_reason.value
    record["timing_time_s"] = float(timing.timing_time_s)
    record["duration_s"] = float(timing.duration_s)
    if timing.max_velocity_rad_s is not None:
        record["max_velocity_rad_s"] = [float(v) for v in timing.max_velocity_rad_s]
    if timing.max_acceleration_rad_s2 is not None:
        record["max_acceleration_rad_s2"] = [float(v) for v in timing.max_acceleration_rad_s2]
    if timing.trajectory is not None:
        record["controller_time_scale"] = float(
            timing.trajectory.metadata.get("controller_time_scale", 1.0)
        )
    if timing.validation is not None:
        record["post_validation_valid"] = bool(timing.validation.valid)
        record["min_clearance_timed_m"] = timing.validation.metrics.get("min_clearance_m")
        record["controller_reference_max_velocity_rad_s"] = timing.validation.metrics.get(
            "max_velocity_rad_s"
        )
        record["controller_reference_max_acceleration_rad_s2"] = timing.validation.metrics.get(
            "max_acceleration_rad_s2"
        )
        if not timing.validation.valid:
            record["limit_violations"] += 1
    if timing.failure_reason in (
        FailureReason.VELOCITY_LIMIT_VIOLATION,
        FailureReason.ACCELERATION_LIMIT_VIOLATION,
        FailureReason.JOINT_LIMIT_VIOLATION,
    ):
        record["limit_violations"] += 1
    return record


def run_planning(args: argparse.Namespace) -> dict[str, Any]:
    del args
    manifest_a, manifest_b = _verify_frozen_manifest()
    timer = TrajectoryTimer(ROBOT_CFG, MOTION_CFG)
    ik_solver = IkSolver(KINEMATICS, MOTION_CFG)
    rrt_planner = RRTConnectPlanner(ROBOT_CFG, MOTION_CFG, KINEMATICS, ik_solver)
    direct_planner = DirectInterpolationPlanner(ROBOT_CFG, MOTION_CFG, KINEMATICS, ik_solver)

    def run_cohort(
        cases: list[dict[str, Any]], obstacle_mode: bool
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rrt_records = []
        direct_records = []
        for case in cases:
            objects = [_obstacle_object(case)] if obstacle_mode else []
            scene, snapshot, _ = _scene_checker(objects)
            start = np.asarray(case["start_configuration"], dtype=float)
            goal = np.asarray(case["goal_configuration"], dtype=float)
            seed = (int(case["seed"]) % 65536) + 1
            direct_checker = scene.create_checker_from_snapshot(snapshot)
            direct = direct_planner.plan(
                start,
                goal_configuration=goal,
                snapshot=snapshot,
                checker=direct_checker,
                timeout_s=PLANNING_TIMEOUT_S,
                seed=seed,
            )
            rrt_checker = scene.create_checker_from_snapshot(snapshot)
            rrt = rrt_planner.plan(
                start,
                goal_configuration=goal,
                snapshot=snapshot,
                checker=rrt_checker,
                timeout_s=PLANNING_TIMEOUT_S,
                seed=seed,
            )
            direct_record = {
                "case_id": case["case_id"],
                "seed": int(case["seed"]),
                "plan_success": bool(direct.success),
                "failure_reason": direct.failure_reason.value,
                "message": direct.message,
                "planning_time_s": float(direct.planning_time_s),
                "waypoint_count": int(direct.waypoint_count),
                "path_length": float(direct.path_length),
                "validity_check_count": int(direct.validity_check_count),
                "detail": direct.detail,
            }
            rrt_record = {
                "case_id": case["case_id"],
                "seed": int(case["seed"]),
                **_plan_timing_record(rrt, timer, rrt_checker, snapshot.version),
                "detail": rrt.detail,
                "geometric_path": [[float(v) for v in waypoint] for waypoint in rrt.geometric_path],
            }
            rrt_records.append(rrt_record)
            direct_records.append(direct_record)
            print(
                f"planned {case['case_id']} rrt={rrt.success} direct={direct.success} "
                f"rrt_t={rrt.planning_time_s:.3f}s",
                flush=True,
            )
        return rrt_records, direct_records

    rrt_a, direct_a = run_cohort(manifest_a["cases"], obstacle_mode=False)
    rrt_b, direct_b = run_cohort(manifest_b["cases"], obstacle_mode=True)
    paired = []
    counts = {
        "both_succeed": 0,
        "both_fail": 0,
        "rrt_only_succeeds": 0,
        "direct_only_succeeds": 0,
    }
    for rrt_record, direct_record in zip(rrt_b, direct_b, strict=True):
        rrt_ok = bool(rrt_record["plan_success"] and rrt_record["timing_success"])
        direct_ok = bool(direct_record["plan_success"])
        paired.append(
            {
                "case_id": rrt_record["case_id"],
                "rrt_success": rrt_ok,
                "direct_success": direct_ok,
                "rrt_failure_reason": rrt_record["failure_reason"],
                "direct_failure_reason": direct_record["failure_reason"],
            }
        )
        if rrt_ok and direct_ok:
            counts["both_succeed"] += 1
        elif not rrt_ok and not direct_ok:
            counts["both_fail"] += 1
        elif rrt_ok and not direct_ok:
            counts["rrt_only_succeeds"] += 1
        else:
            counts["direct_only_succeeds"] += 1
    payload_a = _summarize_planning("A_obstacle_free", rrt_a, len(manifest_a["cases"]))
    payload_b = _summarize_planning("B_obstacle_containing", rrt_b, len(manifest_b["cases"]))
    payload_c = {
        "experiment": "C_direct_interpolation_comparison",
        "created_unix": time.time(),
        "cases": len(paired),
        "paired_counts": counts,
        "rrt_success_count": sum(1 for item in paired if item["rrt_success"]),
        "direct_success_count": sum(1 for item in paired if item["direct_success"]),
        "direct_failure_reason_counts": _count_by_key(
            [record for record in direct_b if not record["plan_success"]], "failure_reason"
        ),
        "direct_backend_a": _summarize_direct_records("A_obstacle_free", direct_a),
        "direct_backend_b": _summarize_direct_records("B_obstacle_containing", direct_b),
        "paired_cases": paired,
        "telemetry": _telemetry_snapshot(),
    }
    _json_dump(RESULTS_DIR / "planning_a.json", payload_a)
    _json_dump(RESULTS_DIR / "planning_b.json", payload_b)
    _json_dump(RESULTS_DIR / "planning_c.json", payload_c)
    print(
        json.dumps(
            {
                "summary_a": payload_a["summary"],
                "summary_b": payload_b["summary"],
                "paired_c": counts,
            },
            indent=2,
        )
    )
    return {"a": payload_a, "b": payload_b, "c": payload_c}


def _summarize_direct_records(experiment: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    successes = [r for r in records if r["plan_success"]]
    failures = [r for r in records if not r["plan_success"]]
    failure_reasons = _count_by_key(failures, "failure_reason")
    return {
        "experiment": experiment,
        "attempt_count": len(records),
        "success_count": len(successes),
        "success_rate": len(successes) / len(records) if records else 0.0,
        "timeout_count": failure_reasons.get("TIMEOUT", 0),
        "invalid_input_count": 0,
        "collision_rejection_count": failure_reasons.get("INVALID_PATH", 0),
        "failure_reason_counts": failure_reasons,
        "planning_latency_all_s": _latency_stats([r["planning_time_s"] for r in records]),
        "planning_latency_success_s": _latency_stats([r["planning_time_s"] for r in successes]),
        "planning_latency_failed_s": _latency_stats([r["planning_time_s"] for r in failures]),
        "path_length_rad": {
            "mean": float(np.mean([r["path_length"] for r in successes])) if successes else None,
            "median": float(np.median([r["path_length"] for r in successes]))
            if successes
            else None,
            "max": float(np.max([r["path_length"] for r in successes])) if successes else None,
        },
        "waypoint_count": {
            "mean": float(np.mean([r["waypoint_count"] for r in successes])) if successes else None,
            "median": float(np.median([r["waypoint_count"] for r in successes]))
            if successes
            else None,
            "max": int(np.max([r["waypoint_count"] for r in successes])) if successes else None,
        },
        "validity_check_count": {
            "mean": float(np.mean([r["validity_check_count"] for r in successes]))
            if successes
            else None,
            "median": float(np.median([r["validity_check_count"] for r in successes]))
            if successes
            else None,
            "max": int(np.max([r["validity_check_count"] for r in successes]))
            if successes
            else None,
        },
        "records": records,
        "telemetry": _telemetry_snapshot(),
    }


def _summarize_planning(
    experiment: str, records: list[dict[str, Any]], total_cases: int
) -> dict[str, Any]:
    successes = [r for r in records if r["plan_success"]]
    failures = [r for r in records if not r["plan_success"]]
    timed_successes = [r for r in records if r["plan_success"] and r["timing_success"]]
    plan_latency = _latency_stats([r["planning_time_s"] for r in successes])
    all_latency = _latency_stats([r["planning_time_s"] for r in records])
    failure_latency = _latency_stats([r["planning_time_s"] for r in failures])
    timing_latency = _latency_stats(
        [r["timing_time_s"] for r in records if r.get("timing_time_s") is not None]
    )
    durations = [r["duration_s"] for r in timed_successes if r.get("duration_s") is not None]
    path_lengths = [r["path_length"] for r in successes]
    waypoint_counts = [r["waypoint_count"] for r in successes]
    validity_checks = [r["validity_check_count"] for r in successes]
    clearances = [r["min_sampled_clearance_m"] for r in successes]
    max_vel = []
    max_acc = []
    for record in timed_successes:
        vel = record.get("controller_reference_max_velocity_rad_s")
        acc = record.get("controller_reference_max_acceleration_rad_s2")
        if vel is not None:
            max_vel.append(vel)
        if acc is not None:
            max_acc.append(acc)
    timing_failure_reasons = _count_by_key(
        [r for r in successes if not r["timing_success"]], "timing_failure_reason"
    )
    limit_violations = sum(int(r.get("limit_violations", 0)) for r in timed_successes)
    summary = {
        "attempt_count": len(records),
        "total_frozen_cases": total_cases,
        "success_count": len(successes),
        "success_rate": len(successes) / total_cases if total_cases else 0.0,
        "timing_success_count": len(timed_successes),
        "timing_success_rate_among_successful": len(timed_successes) / len(successes)
        if successes
        else 0.0,
        "timeout_count": _count_by_key(failures, "failure_reason").get("TIMEOUT", 0),
        "invalid_input_count": sum(
            1
            for r in failures
            if r["failure_reason"] in ("INVALID_START", "INVALID_GOAL", "INVALID_PATH")
        ),
        "failure_reason_counts": _count_by_key(failures, "failure_reason"),
        "timing_failure_reason_counts": timing_failure_reasons,
        "limit_violations": limit_violations,
        "planning_latency_success_s": plan_latency,
        "planning_latency_all_s": all_latency,
        "planning_latency_failed_s": failure_latency,
        "timing_latency_s": timing_latency,
        "duration_s": {
            "mean": float(np.mean(durations)) if durations else None,
            "median": float(np.median(durations)) if durations else None,
            "p95": float(np.percentile(durations, 95)) if durations else None,
            "max": float(np.max(durations)) if durations else None,
        },
        "path_length_rad": {
            "mean": float(np.mean(path_lengths)) if path_lengths else None,
            "median": float(np.median(path_lengths)) if path_lengths else None,
            "max": float(np.max(path_lengths)) if path_lengths else None,
        },
        "waypoint_count": {
            "mean": float(np.mean(waypoint_counts)) if waypoint_counts else None,
            "median": float(np.median(waypoint_counts)) if waypoint_counts else None,
            "max": int(np.max(waypoint_counts)) if waypoint_counts else None,
        },
        "validity_check_count": {
            "mean": float(np.mean(validity_checks)) if validity_checks else None,
            "median": float(np.median(validity_checks)) if validity_checks else None,
            "max": int(np.max(validity_checks)) if validity_checks else None,
        },
        "min_sampled_clearance_m": {
            "min": float(np.min(clearances)) if clearances else None,
            "mean": float(np.mean(clearances)) if clearances else None,
            "max": float(np.max(clearances)) if clearances else None,
        },
        "controller_reference_max_velocity_rad_s": float(np.max(max_vel)) if max_vel else None,
        "controller_reference_max_acceleration_rad_s2": float(np.max(max_acc)) if max_acc else None,
    }
    return {
        "experiment": experiment,
        "created_unix": time.time(),
        "summary": summary,
        "records": records,
        "telemetry": _telemetry_snapshot(),
    }


# --------------------------------------------------------------- resources
def run_resources(args: argparse.Namespace) -> dict[str, Any]:
    del args
    manifest_a, manifest_b = _verify_frozen_manifest()
    try:
        import psutil

        process = psutil.Process(os.getpid())
        rss_reader = lambda: process.memory_info().rss / (1024.0 * 1024.0)  # noqa: E731
        cpu_percent_reader = lambda: process.cpu_percent(interval=0.0)  # noqa: E731
    except Exception:  # noqa: BLE001
        process = None
        rss_reader = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # noqa: E731
        cpu_percent_reader = lambda: float("nan")  # noqa: E731

    # Warm up imports and one scene build before measuring construction time.
    warm_scene = PlanningScene(ROBOT_CFG, MOTION_CFG)
    warm_scene.clear_objects()
    construction_times = []
    update_times = []
    for index in range(10):
        start = time.perf_counter()
        scene = PlanningScene(ROBOT_CFG, MOTION_CFG)
        construction_times.append(time.perf_counter() - start)
        obj = CollisionObject(
            f"resource_obj_{index}",
            GeometryType.BOX,
            (0.55, 0.10, 0.40),
            size_m=(0.04, 0.04, 0.06),
        )
        start = time.perf_counter()
        scene.add_object(obj)
        update_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        scene.update_object(
            CollisionObject(
                f"resource_obj_{index}",
                GeometryType.BOX,
                (0.56, 0.11, 0.41),
                size_m=(0.05, 0.05, 0.07),
            )
        )
        update_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        scene.remove_object(f"resource_obj_{index}")
        update_times.append(time.perf_counter() - start)

    # Repeated OMPL RRT-Connect planning lifecycle and memory behavior.
    case = manifest_b["cases"][0]
    objects = [_obstacle_object(case)]
    start_q = np.asarray(case["start_configuration"], dtype=float)
    goal_q = np.asarray(case["goal_configuration"], dtype=float)
    ik_solver = IkSolver(KINEMATICS, MOTION_CFG)
    planner = RRTConnectPlanner(ROBOT_CFG, MOTION_CFG, KINEMATICS, ik_solver)
    scene, snapshot, checker = _scene_checker(objects)
    # One warmup plan, not part of lifecycle stats.
    planner.plan(
        start_q,
        goal_configuration=goal_q,
        snapshot=snapshot,
        checker=checker,
        timeout_s=PLANNING_TIMEOUT_S,
        seed=1,
    )
    rss_initial = rss_reader()
    rss_samples = [{"iteration": 0, "rss_mib": rss_initial}]
    success_count = 0
    lifecycle_latencies = []
    repeated_count = 30
    for iteration in range(1, repeated_count + 1):
        started = time.perf_counter()
        result = planner.plan(
            start_q,
            goal_configuration=goal_q,
            snapshot=snapshot,
            checker=checker,
            timeout_s=PLANNING_TIMEOUT_S,
            seed=iteration + 1,
        )
        lifecycle_latencies.append(time.perf_counter() - started)
        if result.success:
            success_count += 1
        if iteration % 10 == 0:
            rss_samples.append({"iteration": iteration, "rss_mib": rss_reader()})
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    payload = {
        "experiment": "resources_and_ompl_lifecycle",
        "created_unix": time.time(),
        "scene_construction_s": {
            "mean": float(np.mean(construction_times)),
            "median": float(np.median(construction_times)),
            "max": float(np.max(construction_times)),
            "samples": len(construction_times),
        },
        "scene_update_s": {
            "mean": float(np.mean(update_times)),
            "median": float(np.median(update_times)),
            "max": float(np.max(update_times)),
            "samples": len(update_times),
            "operations": "add, update, remove (3 updates per sample scene)",
        },
        "ompl_lifecycle": {
            "repeated_plans": repeated_count,
            "successful_plans": success_count,
            "success_rate": success_count / repeated_count,
            "latency_s": _latency_stats(lifecycle_latencies),
            "rss_initial_mib": float(rss_initial),
            "rss_final_mib": float(rss_samples[-1]["rss_mib"]),
            "rss_delta_mib": float(rss_samples[-1]["rss_mib"] - rss_initial),
            "rss_samples": rss_samples,
            "max_rss_delta_mib": float(
                max(sample["rss_mib"] for sample in rss_samples) - rss_initial
            ),
            "note": "OMPL 2.0.3 nanobind shutdown leak diagnostics may still appear at process "
            "exit; bounded repeated planning stability is measured via RSS.",
        },
        "process_peak_rss_mib": float(peak_rss),
        "cpu_percent_sample": float(cpu_percent_reader()) if process is not None else None,
        "telemetry": _telemetry_snapshot(),
        "thermal_telemetry_availability": {
            "cpu_temperature": "NOT MEASURED (unavailable in WSL2)",
            "gpu_temperature": _read_nvidia_telemetry(),
        },
    }
    _json_dump(RESULTS_DIR / "resources.json", payload)
    print(json.dumps(payload["ompl_lifecycle"], indent=2))
    return payload


# -------------------------------------------------------------- ROS helpers
def _parse_reset_generation(message: str) -> int | None:
    match = re.search(r"generation \d+->(\d+)", message)
    return int(match.group(1)) if match else None


class ValidationRosSession:
    """Single rclpy node with one background executor and external TrajectoryExecutor."""

    _counter = 0

    def __init__(self, log_path: Path) -> None:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

        os.environ.setdefault("ROS_DOMAIN_ID", "91")
        self.rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        ValidationRosSession._counter += 1
        self.node = Node(f"validation_ros_session_{os.getpid()}_{ValidationRosSession._counter}")
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = log_path.open("w", encoding="utf-8")
        self.processes: list[tuple[str, subprocess.Popen[str], Any]] = []
        self.latest: dict[str, Any] = {
            "clock_s": 0.0,
            "joints": {},
            "joint_stamp_s": 0.0,
            "safety": None,
            "monitor_status": None,
            "monitor_diagnostics": {},
            "diagnostics": {},
            "diagnostics_wall_s": 0.0,
        }
        self._lock = threading.Lock()
        self._spin_stop = threading.Event()
        from rclpy.executors import MultiThreadedExecutor

        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()
        from diagnostic_msgs.msg import DiagnosticArray
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import JointState

        from embodied_interfaces.msg import SafetyStatus

        qos_sensor = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        qos_latched = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        def on_clock(msg: Any) -> None:
            with self._lock:
                self.latest["clock_s"] = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9

        def on_joint(msg: Any) -> None:
            with self._lock:
                self.latest["joints"] = {
                    str(name): float(position)
                    for name, position in zip(msg.name, msg.position, strict=False)
                }
                self.latest["joint_stamp_s"] = (
                    float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
                )

        def on_safety(msg: Any) -> None:
            with self._lock:
                self.latest["safety"] = msg

        def on_diagnostics(msg: Any) -> None:
            parsed = {
                str(status.name): {str(kv.key): str(kv.value) for kv in status.values}
                for status in msg.status
            }
            with self._lock:
                self.latest["diagnostics"] = parsed
                self.latest["diagnostics_wall_s"] = time.monotonic()

        def on_monitor_status(msg: Any) -> None:
            with self._lock:
                self.latest["monitor_status"] = msg

        def on_monitor_diagnostics(msg: Any) -> None:
            parsed = {
                str(status.name): {str(kv.key): str(kv.value) for kv in status.values}
                for status in msg.status
            }
            with self._lock:
                self.latest["monitor_diagnostics"] = parsed

        self.node.create_subscription(Clock, "/clock", on_clock, qos_sensor)
        self.node.create_subscription(JointState, "/joint_states", on_joint, qos_sensor)
        self.node.create_subscription(SafetyStatus, "/safety/status", on_safety, qos_latched)
        self.node.create_subscription(
            SafetyStatus, "/safety/monitor_status", on_monitor_status, qos_latched
        )
        self.node.create_subscription(
            DiagnosticArray, "/motion/safety_monitor/diagnostics", on_monitor_diagnostics, 10
        )
        self.node.create_subscription(DiagnosticArray, "/diagnostics", on_diagnostics, 10)
        from embodied_interfaces.srv import (
            PlanJointPath,
            ResetSafety,
            ResetScenario,
            TriggerEstop,
            UpdatePlanningScene,
        )

        self.reset_client = self.node.create_client(ResetScenario, "/sim/reset_scenario")
        self.estop_client = self.node.create_client(TriggerEstop, "/safety/trigger_estop")
        self.reset_safety_client = self.node.create_client(ResetSafety, "/safety/reset")
        self.plan_client = self.node.create_client(PlanJointPath, "/motion/plan_joint_path")
        self.scene_client = self.node.create_client(
            UpdatePlanningScene, "/motion/update_planning_scene"
        )

    def _spin_loop(self) -> None:
        while not self._spin_stop.is_set() and self.rclpy.ok():
            try:
                self.executor.spin_once(timeout_sec=0.02)
            except Exception:  # noqa: BLE001
                if self._spin_stop.is_set() or not self.rclpy.ok():
                    break
                time.sleep(0.01)

    def _spawn(self, name: str, command: str, log_path: Path | None = None) -> None:
        env = dict(os.environ)
        env["ROS_DOMAIN_ID"] = os.environ.get("ROS_DOMAIN_ID", "91")
        if log_path is None:
            handle = self.log_handle
        else:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(REPO_ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            env=env,
        )
        self.processes.append((name, process, handle))

    def launch_sim(
        self,
        *,
        scenario: str,
        seed: int,
        config_dir: Path,
        camera_rate: float = 0.0,
        camera_width: int = 640,
        camera_height: int = 480,
        eval_mode: bool = False,
        rtf: float = 1.0,
    ) -> None:
        command = (
            "source scripts/env.sh && exec ros2 launch embodied_bringup sim.launch.py "
            f"scenario:={scenario} seed:={seed} headless:=true viewer:=false "
            f"eval_mode:={'true' if eval_mode else 'false'} rtf:={rtf} "
            f"camera_rate:={camera_rate} camera_width:={camera_width} "
            f"camera_height:={camera_height} config_dir:={config_dir}"
        )
        self._spawn("sim", command)
        self.wait_until(self.reset_client.service_is_ready, 25.0, "reset service")
        self.wait_until(
            lambda: self.latest["clock_s"] > 0.1 and len(self.latest["joints"]) >= 9,
            15.0,
            "simulation observations",
        )

    def launch_motion_stack(
        self,
        *,
        scenario: str = "basic_pick_place",
        seed: int = 1001,
        camera_rate: float = 0.0,
        camera_width: int = 640,
        camera_height: int = 480,
        eval_mode: bool = False,
        rtf: float = 1.0,
    ) -> None:
        command = (
            "source scripts/env.sh && exec ros2 launch embodied_bringup motion.launch.py "
            f"scenario:={scenario} seed:={seed} headless:=true viewer:=false "
            f"eval_mode:={'true' if eval_mode else 'false'} rtf:={rtf} "
            f"camera_rate:={camera_rate} camera_width:={camera_width} "
            f"camera_height:={camera_height}"
        )
        self._spawn("motion_stack", command)
        self.wait_until(self.reset_client.service_is_ready, 25.0, "reset service")
        self.wait_until(self.plan_client.service_is_ready, 25.0, "motion plan service")
        self.wait_until(
            lambda: (
                self.latest["clock_s"] > 0.1
                and len(self.latest["joints"]) >= 9
                and self.latest_safety() is not None
            ),
            15.0,
            "motion stack observations",
        )

    def launch_safety_monitor(
        self,
        params: dict[str, str] | None = None,
        log_path: Path | None = None,
    ) -> None:
        param_args = " ".join(f"-p {key}:={value}" for key, value in (params or {}).items())
        command = (
            "source scripts/env.sh && exec ros2 run embodied_motion safety_monitor_node "
            f"--ros-args {param_args}"
        )
        self._spawn(
            "safety_monitor",
            command,
            log_path or (ARTIFACTS / "safety_monitor_node.log"),
        )

    def wait_until(self, predicate: Any, timeout_s: float, description: str) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        raise TimeoutError(f"timed out waiting for {description}")

    def wait_fresh_state(self, timeout_s: float = 5.0) -> None:
        self.wait_until(
            lambda: (
                self.latest["joint_stamp_s"] > 0.0
                and self.latest["clock_s"] - self.latest["joint_stamp_s"] < 0.5
                and len(self.latest["joints"]) >= 9
            ),
            timeout_s,
            "fresh joint state",
        )

    def call_service(self, client: Any, request: Any, timeout_s: float = 15.0) -> Any:
        self.wait_until(client.service_is_ready, 5.0, f"service {client.srv_name}")
        future = client.call_async(request)
        self.wait_until(future.done, timeout_s, f"service {client.srv_name}")
        return future.result()

    def reset_scenario(self, scenario_id: str, seed: int, *, eval_mode: bool = False) -> Any:
        from embodied_interfaces.srv import ResetScenario

        request = ResetScenario.Request()
        request.scenario_id = scenario_id
        request.seed = int(seed)
        request.enable_eval_mode = bool(eval_mode)
        return self.call_service(self.reset_client, request, timeout_s=20.0)

    def trigger_estop(self, reason: str) -> Any:
        from embodied_interfaces.srv import TriggerEstop

        request = TriggerEstop.Request()
        request.reason = reason
        return self.call_service(self.estop_client, request, timeout_s=10.0)

    def reset_safety(self, reason: str) -> Any:
        from embodied_interfaces.srv import ResetSafety

        request = ResetSafety.Request()
        request.reason = reason
        return self.call_service(self.reset_safety_client, request, timeout_s=10.0)

    def current_arm_positions(self) -> np.ndarray:
        with self._lock:
            joints = dict(self.latest["joints"])
        return np.array(
            [float(joints.get(name, float("nan"))) for name in ROBOT_CFG.ros_joint_names],
            dtype=float,
        )

    def latest_diagnostics(self) -> dict[str, dict[str, str]]:
        with self._lock:
            return {key: dict(value) for key, value in self.latest["diagnostics"].items()}

    def latest_safety(self) -> Any:
        with self._lock:
            return self.latest["safety"]

    def latest_monitor_status(self) -> Any:
        with self._lock:
            return self.latest["monitor_status"]

    def wait_nominal_home(self, timeout_s: float = 15.0) -> None:
        def predicate() -> bool:
            safety = self.latest_safety()
            if safety is None or str(safety.state) != "NOMINAL" or bool(safety.estop_engaged):
                return False
            q = self.current_arm_positions()
            if not np.isfinite(q).all():
                return False
            return bool(np.max(np.abs(q - HOME)) <= 0.06)

        try:
            self.wait_until(predicate, timeout_s, "nominal home state")
        except TimeoutError as exc:
            safety = self.latest_safety()
            q = self.current_arm_positions()
            raise TimeoutError(
                f"{exc}; safety={None if safety is None else (safety.state, safety.estop_engaged, list(safety.active_faults), safety.message)}; "
                f"q={q.tolist()}; max_home_error={float(np.nanmax(np.abs(q - HOME)))}; "
                f"clock={self.latest['clock_s']}; joints={self.latest['joints']}; "
                f"controllers={self.latest_diagnostics().get('controllers', {})}"
            ) from exc

    def stop(self) -> None:
        self._spin_stop.set()
        if self._spin_thread.is_alive():
            self._spin_thread.join(timeout=1.5)
        try:
            self.executor.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if self.rclpy.ok():
            rclpy_shutdown = getattr(self.rclpy, "shutdown", None)
            if rclpy_shutdown is not None:
                try:
                    rclpy_shutdown()
                except Exception:  # noqa: BLE001
                    pass
        for _name, process, handle in self.processes:
            if process.poll() is None:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=3.0)
            if handle is not self.log_handle:
                try:
                    handle.close()
                except Exception:  # noqa: BLE001
                    pass
        self.processes = []
        try:
            self.log_handle.close()
        except Exception:  # noqa: BLE001
            pass


def _prepare_runtime_config(manifest_a: dict[str, Any], manifest_b: dict[str, Any]) -> Path:
    runtime_config = RUNTIME_CONFIG_DIR / "config"
    if runtime_config.exists():
        shutil.rmtree(runtime_config)
    (runtime_config / "scenarios").mkdir(parents=True, exist_ok=True)
    for name in (
        "robot.yaml",
        "simulation.yaml",
        "cameras.yaml",
        "objects.yaml",
        "motion.yaml",
        "safety.yaml",
    ):
        shutil.copy2(REPO_ROOT / "config" / name, runtime_config / name)
    free_scenario = {
        "name": "motion_val_free",
        "description": "Controlled obstacle-free motion validation fixture (no movable objects).",
        "workspace": {
            "x": [0.25, 0.75],
            "y": [-0.40, 0.40],
            "table_z": 0.26,
            "reachability": {"min_radius_m": 0.20, "max_radius_m": 0.80},
        },
        "placement": {"max_attempts": 10, "clearance_m": 0.02},
        "objects": [],
        "camera": {"randomize": False, "position_jitter_m": 0.02, "target_jitter_m": 0.01},
        "lighting": {"randomize": False, "intensity_jitter": 0.1},
    }
    (runtime_config / "scenarios" / "motion_val_free.yaml").write_text(
        yaml.safe_dump(free_scenario, sort_keys=False), encoding="utf-8"
    )
    for case in manifest_b["cases"]:
        obstacle = case["obstacle"]
        scenario = {
            "name": case["scenario_name"],
            "description": "Controlled obstacle fixture matching the isolated planning scene "
            f"for validation case {case['case_id']}.",
            "workspace": {
                "x": [0.25, 0.75],
                "y": [-0.40, 0.40],
                "table_z": 0.26,
                "reachability": {"min_radius_m": 0.20, "max_radius_m": 0.80},
            },
            "placement": {"max_attempts": 10, "clearance_m": 0.02},
            "objects": [],
            "obstacles": [
                {
                    "position_m": [obstacle["position_m"][0], obstacle["position_m"][1]],
                    "size_m": list(obstacle["size_m"]),
                    "color": "dark_gray",
                }
            ],
            "camera": {"randomize": False, "position_jitter_m": 0.02, "target_jitter_m": 0.01},
            "lighting": {"randomize": False, "intensity_jitter": 0.1},
        }
        (runtime_config / "scenarios" / f"{case['scenario_name']}.yaml").write_text(
            yaml.safe_dump(scenario, sort_keys=False), encoding="utf-8"
        )
    return runtime_config


def _case_scenario_name(case: dict[str, Any], obstacle_mode: bool) -> str:
    return case.get("scenario_name") or f"motion_val_{case['case_id'].lower()}_{int(case['seed'])}"


def _annotate_scenarios(manifest_a: dict[str, Any], manifest_b: dict[str, Any]) -> None:
    for case in manifest_a["cases"]:
        case["scenario_name"] = "motion_val_free"
    for case in manifest_b["cases"]:
        case["scenario_name"] = f"motion_val_{case['case_id'].lower()}_{int(case['seed'])}"


def _make_checker_scene(
    scene: PlanningScene, version: int, reset_generation: int
) -> CollisionChecker:
    snapshot = scene.snapshot()
    return CollisionChecker(
        ROBOT_CFG,
        MOTION_CFG,
        snapshot.table,
        snapshot.objects,
        snapshot.carried,
        snapshot.allowed_contacts,
        scene_version=version,
        reset_generation=reset_generation,
    )


def _timed_trajectory_from_timed(timing) -> Any:
    assert timing.trajectory is not None
    return timing.trajectory


def _episode_path(experiment: str, run_name: str, case_id: str) -> Path:
    return ARTIFACTS / "execution" / experiment / run_name / f"{case_id}.json"


def run_execute(args: argparse.Namespace) -> dict[str, Any]:
    from embodied_motion.trajectory_executor import TrajectoryExecutor

    experiment = str(args.experiment).upper()
    manifest_a, manifest_b = _verify_frozen_manifest()
    _annotate_scenarios(manifest_a, manifest_b)
    manifest = manifest_a if experiment == "A" else manifest_b
    obstacle_mode = experiment == "B"
    runtime_config = _prepare_runtime_config(manifest_a, manifest_b)
    run_name = str(args.run_dir)
    results_dir = ARTIFACTS / "execution" / experiment / run_name
    results_dir.mkdir(parents=True, exist_ok=True)
    plan_results_path = RESULTS_DIR / (
        "planning_a.json" if experiment == "A" else "planning_b.json"
    )
    if not plan_results_path.is_file():
        raise RuntimeError(f"planning results missing for {experiment}; run planning phase first")
    planning_payload = _json_load(plan_results_path)
    planning_by_case = {record["case_id"]: record for record in planning_payload["records"]}

    case_filter = {
        item.strip() for item in str(getattr(args, "case_ids", "") or "").split(",") if item.strip()
    }
    remaining = [
        case
        for case in manifest["cases"]
        if not _episode_path(experiment, run_name, case["case_id"]).is_file()
        and (not case_filter or case["case_id"] in case_filter)
    ]
    max_episodes = int(args.max_episodes)
    batch = remaining[:max_episodes]
    session = ValidationRosSession(
        ARTIFACTS / "execution" / f"{experiment}_{run_name}_{os.getpid()}_sim_node.log"
    )
    summary: dict[str, Any] = {
        "experiment": experiment,
        "run_name": run_name,
        "batch_case_ids": [case["case_id"] for case in batch],
        "remaining_before_batch": len(remaining),
        "completed_this_batch": 0,
    }
    executor = None
    try:
        first = batch[0] if batch else manifest["cases"][0]
        session.launch_sim(
            scenario=_case_scenario_name(first, obstacle_mode),
            seed=int(first["seed"]),
            config_dir=runtime_config,
        )
        executor = TrajectoryExecutor(config_dir=REPO_ROOT / "config", node=session.node)
        assert executor.wait_for_server(5.0)
        for case in batch:
            episode_started = time.time()
            case_id = case["case_id"]
            path = _episode_path(experiment, run_name, case_id)
            if path.is_file():
                continue
            objects = [_obstacle_object(case)] if obstacle_mode else []
            scene, snapshot, base_checker = _scene_checker(objects)
            scene_version = int(snapshot.version)
            start_q = np.asarray(case["start_configuration"], dtype=float)
            planning_record = planning_by_case.get(case_id, {})
            episode: dict[str, Any] = {
                "case_id": case_id,
                "seed": int(case["seed"]),
                "scenario_name": _case_scenario_name(case, obstacle_mode),
                "experiment": experiment,
                "run_name": run_name,
                "scene_version": scene_version,
                "geometry": {
                    "objects": [obj.as_dict() for obj in objects],
                    "obstacle_geometry_matches_live_fixture": bool(obstacle_mode),
                    "fixture_disclosure": "Explicit controlled collision-object fixture; "
                    "not perception-derived geometry.",
                },
                "planning": planning_record,
                "completed": False,
                "failure_reasons": [],
            }
            try:
                reset_response = session.reset_scenario(
                    _case_scenario_name(case, obstacle_mode), int(case["seed"]), eval_mode=False
                )
                episode["reset_response_success"] = bool(reset_response.success)
                if not reset_response.success:
                    raise RuntimeError(f"scenario reset failed: {reset_response.message}")
                session.wait_until(
                    lambda: (
                        session.latest_diagnostics().get("simulation", {}).get("reset_generation")
                        not in (None, "")
                    ),
                    5.0,
                    "diagnostics reset generation",
                )
                session.wait_nominal_home()
                session.wait_fresh_state()
                # Spin briefly so forced reset diagnostics arrive.
                time.sleep(0.15)
                diagnostics = session.latest_diagnostics()
                reset_generation = int(
                    float(diagnostics.get("simulation", {}).get("reset_generation", "0"))
                )
                parsed_generation = _parse_reset_generation(reset_response.message)
                if parsed_generation is not None:
                    reset_generation = int(parsed_generation)
                episode["reset_generation"] = reset_generation

                # Establish the planned start configuration through a validated
                # direct setup trajectory executed by the real ROS controller.
                timer = TrajectoryTimer(ROBOT_CFG, MOTION_CFG)
                setup_timing = timer.time_parameterize(
                    [HOME, start_q],
                    checker=_make_checker_scene(scene, scene_version, reset_generation),
                    scene_version=scene_version,
                )
                if not setup_timing.success or setup_timing.trajectory is None:
                    episode["failure_reasons"].append(
                        f"setup_timing_failed:{setup_timing.failure_reason.value}"
                    )
                    raise RuntimeError(setup_timing.message)
                setup_checker = _make_checker_scene(scene, scene_version, reset_generation)
                setup_exec = executor.execute(
                    setup_timing.trajectory,
                    checker=setup_checker,
                    expected_scene_version=scene_version,
                    expected_reset_generation=reset_generation,
                )
                episode["setup_execution"] = setup_exec.as_dict()
                episode["setup_timing"] = {
                    "success": bool(setup_timing.success),
                    "duration_s": float(setup_timing.duration_s),
                    "max_velocity_rad_s": (
                        [float(v) for v in setup_timing.max_velocity_rad_s]
                        if setup_timing.max_velocity_rad_s is not None
                        else None
                    ),
                    "max_acceleration_rad_s2": (
                        [float(v) for v in setup_timing.max_acceleration_rad_s2]
                        if setup_timing.max_acceleration_rad_s2 is not None
                        else None
                    ),
                }
                if setup_exec.outcome is not ExecutionStatus.SUCCEEDED:
                    episode["failure_reasons"].append(
                        f"setup_execution_failed:{setup_exec.outcome.value}"
                    )
                    raise RuntimeError(
                        f"setup execution failed: {setup_exec.outcome.value}: {setup_exec.message}"
                    )
                session.wait_fresh_state()
                actual_start = session.current_arm_positions()
                start_error = float(np.max(np.abs(actual_start - start_q)))
                episode["actual_start_error_rad"] = start_error
                if start_error > ROBOT_CFG.start_tolerance:
                    episode["failure_reasons"].append(f"stale_start_after_setup:{start_error:.4f}")
                    raise RuntimeError(
                        f"actual start error {start_error:.4f} exceeds start tolerance after setup"
                    )

                if not planning_record.get("plan_success", False):
                    episode["failure_reasons"].append("final_rrt_planning_failed")
                    episode["completed"] = True
                    episode["planned_motion_executed"] = False
                    _json_dump(path, episode)
                    continue
                # Execute the frozen final RRT-Connect geometric path from the
                # final planning cohort, re-timed and re-validated against the
                # current isolated planning scene before execution.
                frozen_path_rows = planning_record.get("geometric_path") or []
                if len(frozen_path_rows) == 0:
                    episode["failure_reasons"].append("final_plan_geometric_path_missing")
                    episode["planned_motion_executed"] = False
                    episode["completed"] = True
                    _json_dump(path, episode)
                    continue
                planned_checker = _make_checker_scene(scene, scene_version, reset_generation)
                frozen_path_validation = planned_checker.validate_path(
                    [np.asarray(row, dtype=float) for row in frozen_path_rows]
                )
                episode["final_plan_path_revalidation"] = {
                    "valid": bool(frozen_path_validation.valid),
                    "min_clearance_m": float(frozen_path_validation.min_clearance_m),
                    "checked_states": int(frozen_path_validation.checked_states),
                }
                if not frozen_path_validation.valid:
                    episode["failure_reasons"].append("final_plan_path_invalid_in_execution_scene")
                    episode["planned_motion_executed"] = False
                    episode["completed"] = True
                    _json_dump(path, episode)
                    continue
                timing = timer.time_parameterize(
                    [np.asarray(row, dtype=float) for row in frozen_path_rows],
                    checker=planned_checker,
                    scene_version=scene_version,
                )
                episode["timing"] = {
                    "success": bool(timing.success),
                    "failure_reason": timing.failure_reason.value,
                    "duration_s": float(timing.duration_s),
                    "timing_time_s": float(timing.timing_time_s),
                    "max_spline_deviation_rad": float(timing.max_spline_deviation_rad),
                    "max_velocity_rad_s": (
                        [float(v) for v in timing.max_velocity_rad_s]
                        if timing.max_velocity_rad_s is not None
                        else None
                    ),
                    "max_acceleration_rad_s2": (
                        [float(v) for v in timing.max_acceleration_rad_s2]
                        if timing.max_acceleration_rad_s2 is not None
                        else None
                    ),
                    "controller_time_scale": (
                        float(timing.trajectory.metadata.get("controller_time_scale", 1.0))
                        if timing.trajectory is not None
                        else None
                    ),
                    "post_validation": (
                        timing.validation.as_dict() if timing.validation is not None else None
                    ),
                }
                if not timing.success or timing.trajectory is None:
                    episode["failure_reasons"].append(
                        f"timing_failed:{timing.failure_reason.value}"
                    )
                    episode["planned_motion_executed"] = False
                    episode["completed"] = True
                    _json_dump(path, episode)
                    continue
                execution_checker = _make_checker_scene(scene, scene_version, reset_generation)
                result = executor.execute(
                    timing.trajectory,
                    checker=execution_checker,
                    expected_scene_version=scene_version,
                    expected_reset_generation=reset_generation,
                )
                episode["planned_motion_executed"] = True
                episode["execution"] = result.as_dict()
                episode["execution"]["feedback_sample_count"] = len(executor.last_feedback_samples)
                if result.outcome is not ExecutionStatus.SUCCEEDED:
                    episode["failure_reasons"].append(f"execution_failed:{result.outcome.value}")
                time.sleep(0.12)
                diagnostics = session.latest_diagnostics()
                safety_diag = diagnostics.get("safety", {})
                safety_status = session.latest_safety()
                contact_faults = [
                    item for item in str(safety_diag.get("contact_faults", "")).split(",") if item
                ]
                active_faults = list(safety_status.active_faults) if safety_status else []
                episode["contacts"] = {
                    "contact_counts": safety_diag.get("contact_counts", ""),
                    "contact_faults": contact_faults,
                    "diagnostic_active_faults": safety_diag.get("active_faults", ""),
                    "safety_status_state": str(safety_status.state) if safety_status else None,
                    "safety_status_active_faults": active_faults,
                    "unintended_contact_count": len(set(contact_faults) | set(active_faults)),
                    "gripper_object_contact_count": int(
                        float(safety_diag.get("gripper_object_contact_count", 0.0) or 0.0)
                    ),
                    "gripper_object_contact_force_sum_n": float(
                        float(safety_diag.get("gripper_object_contact_force_sum_n", 0.0) or 0.0)
                    ),
                }
                if contact_faults or active_faults:
                    episode["failure_reasons"].append(
                        "unintended_contact:"
                        + ",".join(sorted(set(contact_faults) | set(active_faults)))
                    )
                if str(safety_status.state) != "NOMINAL" if safety_status else True:
                    episode["failure_reasons"].append(
                        f"safety_state_not_nominal:{None if safety_status is None else safety_status.state}"
                    )
                episode["completed"] = True
            except Exception as exc:  # noqa: BLE001
                episode["failure_reasons"].append(f"episode_exception:{type(exc).__name__}:{exc}")
                episode["completed"] = True
            finally:
                episode["wall_end_unix"] = time.time()
                episode["wall_duration_s"] = episode["wall_end_unix"] - episode_started
                episode["telemetry"] = _telemetry_snapshot()
                _json_dump(path, episode)
                summary["completed_this_batch"] += 1
                print(
                    f"episode {case_id}: failures={episode['failure_reasons']} "
                    f"outcome={episode.get('execution', {}).get('outcome')}",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.close()
        session.stop()
        telemetry = _telemetry_snapshot()
        cooldown = _cooldown(telemetry)
        summary["cooldown"] = cooldown
        summary["telemetry"] = telemetry
        remaining_after = [
            case["case_id"]
            for case in manifest["cases"]
            if not _episode_path(experiment, run_name, case["case_id"]).is_file()
        ]
        summary["remaining_after_batch"] = remaining_after
        summary["all_completed"] = len(remaining_after) == 0
        log_path = ARTIFACTS / "execution" / f"{experiment}_{run_name}_{os.getpid()}_sim_node.log"
        if log_path.is_file():
            log_text = log_path.read_text(encoding="utf-8")
            if "Traceback" in log_text:
                summary["log_contains_traceback"] = True
        print(json.dumps(summary, indent=2), flush=True)
        _json_dump(
            ARTIFACTS / "execution" / experiment / run_name / f"batch_{int(time.time())}.json",
            summary,
        )
    return summary


def summarize_execution(args: argparse.Namespace) -> dict[str, Any]:
    experiment = str(args.experiment).upper()
    manifest_a, manifest_b = _verify_frozen_manifest()
    manifest = manifest_a if experiment == "A" else manifest_b
    run_name = str(args.run_dir)
    episodes = []
    missing = []
    for case in manifest["cases"]:
        path = _episode_path(experiment, run_name, case["case_id"])
        if path.is_file():
            episodes.append(_json_load(path))
        else:
            missing.append(case["case_id"])
    completed = [episode for episode in episodes if episode.get("completed")]
    executed = [
        episode
        for episode in episodes
        if episode.get("planned_motion_executed")
        and episode.get("execution", {}).get("outcome") is not None
    ]
    successes = [
        episode
        for episode in executed
        if episode["execution"]["outcome"] == ExecutionStatus.SUCCEEDED.value
        and not episode.get("failure_reasons")
    ]
    unintended_contacts = sum(
        int(episode.get("contacts", {}).get("unintended_contact_count", 0)) for episode in executed
    )
    collision_events = sum(
        1
        for episode in executed
        if episode.get("execution", {}).get("outcome") == ExecutionStatus.COLLISION.value
    )
    safety_escalations = sum(
        1
        for episode in executed
        if episode.get("execution", {}).get("outcome") == ExecutionStatus.ESTOPPED.value
        or episode.get("contacts", {}).get("safety_status_state") not in (None, "NOMINAL")
    )
    rmse = [
        float(episode["execution"]["metrics"]["tracking_rmse_rad"])
        for episode in executed
        if "tracking_rmse_rad" in episode.get("execution", {}).get("metrics", {})
    ]
    max_errors = [
        float(episode["execution"]["metrics"]["max_tracking_error_rad"])
        for episode in executed
        if "max_tracking_error_rad" in episode.get("execution", {}).get("metrics", {})
    ]
    final_errors = [
        float(episode["execution"]["metrics"]["final_error_rad"])
        for episode in executed
        if "final_error_rad" in episode.get("execution", {}).get("metrics", {})
    ]
    durations_sim = [
        float(episode["execution"]["metrics"]["duration_sim_s"])
        for episode in executed
        if episode.get("execution", {}).get("metrics", {}).get("duration_sim_s", -1) >= 0
    ]
    durations_wall = [
        float(episode["execution"]["metrics"]["duration_wall_s"])
        for episode in executed
        if episode.get("execution", {}).get("metrics", {}).get("duration_wall_s", -1) >= 0
    ]
    failure_counts: dict[str, int] = {}
    for episode in episodes:
        for reason in episode.get("failure_reasons", []):
            token = str(reason).split(":")[0]
            failure_counts[token] = failure_counts.get(token, 0) + 1
    payload = {
        "experiment": experiment,
        "run_name": run_name,
        "created_unix": time.time(),
        "total_frozen_cases": len(manifest["cases"]),
        "completed_case_files": len(completed),
        "remaining_case_ids": missing,
        "planned_motion_executed_count": len(executed),
        "execution_success_count": len(successes),
        "execution_success_rate_of_executed": len(successes) / len(executed) if executed else 0.0,
        "execution_success_rate_of_frozen_cases": len(successes) / len(manifest["cases"]),
        "execution_failure_count": len(executed) - len(successes),
        "failure_reason_counts": failure_counts,
        "unintended_contacts_total": unintended_contacts,
        "collision_events": collision_events,
        "safety_escalations": safety_escalations,
        "tracking_rmse_rad": _summary_stats(rmse),
        "max_tracking_error_rad": _summary_stats(max_errors),
        "final_error_rad": _summary_stats(final_errors),
        "duration_sim_s": _summary_stats(durations_sim),
        "duration_wall_s": _summary_stats(durations_wall),
        "episodes_with_failures": [
            {
                "case_id": episode["case_id"],
                "failure_reasons": episode.get("failure_reasons", []),
                "execution_outcome": episode.get("execution", {}).get("outcome"),
            }
            for episode in episodes
            if episode.get("failure_reasons")
        ],
        "telemetry": _telemetry_snapshot(),
    }
    _json_dump(RESULTS_DIR / f"execution_{experiment.lower()}.json", payload)
    print(json.dumps(payload, indent=2))
    return payload


def _summary_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "p95": None, "max": None, "n": 0}
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
        "n": len(values),
    }


def run_carried(args: argparse.Namespace) -> dict[str, Any]:
    del args
    sys.path.insert(0, str(REPO_ROOT / "scripts/validation"))
    from transport_fixture import (
        TRANSPORT_SCENARIO_NAME,
        TRANSPORT_SEED,
        prepare_transport_runtime_config,
        run_transport_episode,
    )

    runtime_config = prepare_transport_runtime_config()
    session = ValidationRosSession(ARTIFACTS / "carried_fixture_sim_node.log")
    try:
        session.launch_sim(
            scenario=TRANSPORT_SCENARIO_NAME,
            seed=TRANSPORT_SEED,
            config_dir=runtime_config,
            camera_rate=0.0,
            eval_mode=True,
        )
        evidence, _frames = run_transport_episode(session, record_frames=False)
    finally:
        session.stop()
    evidence["telemetry"] = _telemetry_snapshot()
    if not evidence.get("completed", False) and not evidence.get("failure_reasons"):
        evidence["failure_reasons"] = ["incomplete"]
    _json_dump(RESULTS_DIR / "carried.json", evidence)
    print(
        json.dumps(
            {
                "completed": evidence.get("completed", False),
                "failure_reasons": evidence.get("failure_reasons", []),
                "robot_only_direct_valid": evidence.get("robot_only_direct_path", {}).get("valid"),
                "carried_direct_valid": evidence.get("carried_direct_path", {}).get("valid"),
                "carried_direct_pair": evidence.get("carried_direct_path", {}).get(
                    "violating_pair"
                ),
                "carried_rrt_success": evidence.get("carried_rrt_plan", {}).get("success"),
                "transport_outcome": evidence.get("transport_execution", {}).get("outcome"),
                "retention": evidence.get("object_retention"),
                "contacts": evidence.get("contacts"),
            },
            indent=2,
        )
    )
    return evidence


def _timed_from_ros_message(message: Any, robot_cfg: Any) -> Any:
    from embodied_motion.planning_types import TimedTrajectory

    times = []
    positions = []
    velocities = []
    accelerations = []
    has_acc = True
    for point in message.points:
        times.append(float(point.time_from_start.sec) + float(point.time_from_start.nanosec) * 1e-9)
        positions.append([float(v) for v in point.positions])
        velocities.append(
            [float(v) for v in point.velocities]
            if point.velocities
            else [0.0] * len(message.joint_names)
        )
        if point.accelerations:
            accelerations.append([float(v) for v in point.accelerations])
        else:
            has_acc = False
            accelerations.append([0.0] * len(message.joint_names))
    times_array = np.asarray(times, dtype=float)
    return TimedTrajectory(
        joint_names=tuple(str(name) for name in message.joint_names),
        times_s=times_array,
        positions=np.asarray(positions, dtype=float),
        velocities=np.asarray(velocities, dtype=float),
        accelerations=np.asarray(accelerations, dtype=float) if has_acc else None,
        duration_s=float(times_array[-1]) if times_array.size else 0.0,
    )


def _make_plan_request(start: np.ndarray, goal: np.ndarray, timeout: float = 5.0) -> Any:
    from embodied_interfaces.srv import PlanJointPath

    request = PlanJointPath.Request()
    request.start_joint_positions = [float(v) for v in start]
    request.goal_joint_positions = [float(v) for v in goal]
    request.timeout_sec = float(timeout)
    request.planning_backend = "rrt_connect"
    return request


def _wait_executor_feedback(
    executor: Any,
    timeout_s: float = 4.0,
    *,
    min_sim_time_s: float | None = None,
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        samples = executor.last_feedback_samples
        if min_sim_time_s is None:
            if len(samples) >= 1:
                return True
        else:
            for sample in samples:
                stamp = sample.get("sim_time_s")
                if stamp is not None and float(stamp) >= float(min_sim_time_s) - 1e-3:
                    return True
        time.sleep(0.01)
    return False


class _ValidationSyntheticJointPublisher:
    def __init__(self, session: ValidationRosSession, topic: str) -> None:
        from sensor_msgs.msg import JointState

        self.session = session
        self._msg_type = JointState
        self._publisher = session.node.create_publisher(JointState, topic, 10)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._bad = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.published_count = 0

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def inject_limit_violation(self) -> None:
        with self._lock:
            self._bad = True

    def clear_fault(self) -> None:
        with self._lock:
            self._bad = False

    def _loop(self) -> None:
        names = list(ROBOT_CFG.ros_joint_names) + list(ROBOT_CFG.ros_gripper_joints)
        while not self._stop.is_set():
            msg = self._msg_type()
            msg.name = names
            with self._lock:
                bad = self._bad
            q = HOME.copy()
            if bad:
                q[3] = 3.5
            msg.position = [float(v) for v in q] + [0.04, 0.02]
            msg.velocity = [0.0] * 9
            stamp = float(session_clock(self.session))
            msg.header.stamp.sec = int(stamp)
            msg.header.stamp.nanosec = int((stamp - int(stamp)) * 1e9)
            self._publisher.publish(msg)
            self.published_count += 1
            self._stop.wait(0.01)


def session_clock(session: ValidationRosSession) -> float:
    with session._lock:
        return float(session.latest["clock_s"])


def run_safety(args: argparse.Namespace) -> dict[str, Any]:
    del args
    from embodied_motion.trajectory_executor import TrajectoryExecutor

    results: dict[str, Any] = {
        "experiment": "E_safety_and_cancellation",
        "created_unix": time.time(),
        "fixture_disclosure": "Controlled ROS 2 integration fixture; not hardware-certified safety.",
    }
    robot_cfg = ROBOT_CFG
    motion_cfg = MOTION_CFG
    long_goal = HOME + np.array([0.2, -0.12, 0.06, 0.12, -0.06, 0.10, 0.06])
    small_goal = HOME + np.array([0.1, -0.05, 0.02, 0.05, 0.0, -0.03, 0.02])
    timer = TrajectoryTimer(robot_cfg, motion_cfg)

    # 1) Motion stack service/executor actions.
    session = ValidationRosSession(ARTIFACTS / "safety_motion_stack.log")
    executor = None
    try:
        session.launch_motion_stack(scenario="basic_pick_place", seed=1001, camera_rate=0.0)
        executor = TrajectoryExecutor(config_dir=REPO_ROOT / "config", node=session.node)
        assert executor.wait_for_server(5.0)
        session.reset_scenario("basic_pick_place", 1001, eval_mode=False)
        session.wait_nominal_home()
        session.wait_fresh_state()
        from embodied_interfaces.srv import UpdatePlanningScene

        clear_req = UpdatePlanningScene.Request()
        clear_req.scene_graph_json = '{"clear_dynamic": true}'
        session.call_service(session.scene_client, clear_req)
        plan_req = _make_plan_request(HOME, long_goal)
        plan_resp = session.call_service(session.plan_client, plan_req, timeout_s=10.0)
        if not plan_resp.success:
            raise RuntimeError(f"planning failed: {plan_resp.message}")
        timed_long = _timed_from_ros_message(plan_resp.trajectory, robot_cfg)
        checker_long = CollisionChecker(
            robot_cfg,
            motion_cfg,
            motion_cfg.table,
            (),
            None,
            (),
            scene_version=int(plan_resp.scene_version),
            reset_generation=int(plan_resp.reset_generation),
        )
        cancel_result_holder: dict[str, Any] = {}

        def run_cancel_execute() -> None:
            cancel_result_holder["result"] = executor.execute(
                timed_long,
                checker=checker_long,
                expected_scene_version=int(plan_resp.scene_version),
                expected_reset_generation=int(plan_resp.reset_generation),
            )

        cancel_clock_before = session_clock(session)
        worker = threading.Thread(target=run_cancel_execute)
        worker.start()
        started_feedback = _wait_executor_feedback(executor, min_sim_time_s=cancel_clock_before)
        cancel_started = time.monotonic()
        executor.request_cancel()
        worker.join(timeout=10.0)
        cancel_wall = time.monotonic() - cancel_started
        cancel_result = cancel_result_holder.get("result")
        results["cancellation"] = {
            "feedback_started": bool(started_feedback),
            "outcome": cancel_result.outcome.value if cancel_result else None,
            "result": cancel_result.as_dict() if cancel_result else None,
            "observed_cancel_latency_wall_s": cancel_wall,
            "within_0_5s_budget": cancel_wall <= 0.5,
            "sim_safety_state": str(session.latest_safety().state)
            if session.latest_safety()
            else None,
        }

        # Stale start and scene revision rejection.
        session.reset_scenario("basic_pick_place", 1001, eval_mode=False)
        session.wait_nominal_home()
        session.wait_fresh_state()
        plan_small = session.call_service(
            session.plan_client, _make_plan_request(HOME, small_goal), timeout_s=10.0
        )
        if not plan_small.success:
            raise RuntimeError(f"small plan failed: {plan_small.message}")
        timed_small = _timed_from_ros_message(plan_small.trajectory, robot_cfg)
        checker_small = CollisionChecker(
            robot_cfg,
            motion_cfg,
            motion_cfg.table,
            (),
            None,
            (),
            scene_version=int(plan_small.scene_version),
            reset_generation=int(plan_small.reset_generation),
        )
        small_exec = executor.execute(
            timed_small,
            checker=checker_small,
            expected_scene_version=int(plan_small.scene_version),
            expected_reset_generation=int(plan_small.reset_generation),
        )
        stale_result = executor.execute(
            timed_small,
            checker=checker_small,
            expected_scene_version=int(plan_small.scene_version),
            expected_reset_generation=int(plan_small.reset_generation),
        )
        results["stale_start"] = {
            "initial_execution_outcome": small_exec.outcome.value,
            "stale_execution_outcome": stale_result.outcome.value,
            "stale_execution_message": stale_result.message,
        }

        session.reset_scenario("basic_pick_place", 1001, eval_mode=False)
        session.wait_nominal_home()
        session.wait_fresh_state()
        plan_scene = session.call_service(
            session.plan_client, _make_plan_request(HOME, small_goal), timeout_s=10.0
        )
        if not plan_scene.success:
            raise RuntimeError(f"scene plan failed: {plan_scene.message}")
        timed_scene = _timed_from_ros_message(plan_scene.trajectory, robot_cfg)
        add_req = UpdatePlanningScene.Request()
        add_req.scene_graph_json = (
            '{"objects": [{"object_id": "safety_scene_object", "geometry_type": "box", '
            '"position_m": [0.85, 0.35, 0.45], "size_m": [0.03, 0.03, 0.03], '
            '"source": "controlled_fixture"}]}'
        )
        add_resp = session.call_service(session.scene_client, add_req)
        checker_scene = CollisionChecker(
            robot_cfg,
            motion_cfg,
            motion_cfg.table,
            (),
            None,
            (),
            scene_version=int(plan_scene.scene_version),
            reset_generation=int(plan_scene.reset_generation),
        )
        scene_changed = executor.execute(
            timed_scene,
            checker=checker_scene,
            expected_scene_version=int(add_resp.scene_version),
            expected_reset_generation=int(plan_scene.reset_generation),
        )
        results["scene_revision"] = {
            "original_scene_version": int(plan_scene.scene_version),
            "updated_scene_version": int(add_resp.scene_version),
            "outcome": scene_changed.outcome.value,
            "message": scene_changed.message,
        }
        clear_req2 = UpdatePlanningScene.Request()
        clear_req2.scene_graph_json = '{"clear_dynamic": true}'
        session.call_service(session.scene_client, clear_req2)

        # E-stop during planned motion, rejection while latched, explicit reset.
        session.reset_scenario("basic_pick_place", 1001, eval_mode=False)
        session.wait_nominal_home()
        session.wait_fresh_state()
        plan_estop = session.call_service(
            session.plan_client, _make_plan_request(HOME, long_goal), timeout_s=10.0
        )
        if not plan_estop.success:
            raise RuntimeError(f"estop plan failed: {plan_estop.message}")
        timed_estop = _timed_from_ros_message(plan_estop.trajectory, robot_cfg)
        checker_estop = CollisionChecker(
            robot_cfg,
            motion_cfg,
            motion_cfg.table,
            (),
            None,
            (),
            scene_version=int(plan_estop.scene_version),
            reset_generation=int(plan_estop.reset_generation),
        )
        estop_holder: dict[str, Any] = {}

        def run_estop_execute() -> None:
            estop_holder["result"] = executor.execute(
                timed_estop,
                checker=checker_estop,
                expected_scene_version=int(plan_estop.scene_version),
                expected_reset_generation=int(plan_estop.reset_generation),
            )

        estop_clock_before = session_clock(session)
        worker = threading.Thread(target=run_estop_execute)
        worker.start()
        _wait_executor_feedback(executor, min_sim_time_s=estop_clock_before)
        estop_request_started = time.monotonic()
        estop_resp = session.trigger_estop("validation safety experiment")
        service_latency = time.monotonic() - estop_request_started
        worker.join(timeout=10.0)
        total_estop_wall = time.monotonic() - estop_request_started
        estop_result = estop_holder.get("result")
        session.wait_until(
            lambda: (
                session.latest_safety() is not None
                and str(session.latest_safety().state) == "ESTOP"
            ),
            3.0,
            "simulator ESTOP",
        )
        latched_result = executor.execute(
            timed_estop,
            checker=checker_estop,
            expected_scene_version=int(plan_estop.scene_version),
            expected_reset_generation=int(plan_estop.reset_generation),
        )
        time.sleep(0.2)
        reset_safety_resp = session.reset_safety("validation safety reset")
        time.sleep(0.2)
        results["estop"] = {
            "service_response_success": bool(estop_resp.success),
            "service_latency_s": service_latency,
            "total_service_to_result_wall_s": total_estop_wall,
            "execution_outcome": estop_result.outcome.value if estop_result else None,
            "execution_result": estop_result.as_dict() if estop_result else None,
            "motion_rejected_while_latched_outcome": latched_result.outcome.value,
            "explicit_reset_success": bool(reset_safety_resp.success),
            "safety_after_reset": str(session.latest_safety().state)
            if session.latest_safety()
            else None,
            "within_0_5s_budget": total_estop_wall <= 0.5,
        }

        # Reset during active planned motion.
        session.reset_scenario("basic_pick_place", 1001, eval_mode=False)
        session.wait_nominal_home()
        session.wait_fresh_state()
        plan_reset = session.call_service(
            session.plan_client, _make_plan_request(HOME, long_goal), timeout_s=10.0
        )
        if not plan_reset.success:
            raise RuntimeError(f"reset plan failed: {plan_reset.message}")
        timed_reset = _timed_from_ros_message(plan_reset.trajectory, robot_cfg)
        checker_reset = CollisionChecker(
            robot_cfg,
            motion_cfg,
            motion_cfg.table,
            (),
            None,
            (),
            scene_version=int(plan_reset.scene_version),
            reset_generation=int(plan_reset.reset_generation),
        )
        reset_holder: dict[str, Any] = {}

        def run_reset_execute() -> None:
            reset_holder["result"] = executor.execute(
                timed_reset,
                checker=checker_reset,
                expected_scene_version=int(plan_reset.scene_version),
                expected_reset_generation=int(plan_reset.reset_generation),
            )

        reset_clock_before = session_clock(session)
        worker = threading.Thread(target=run_reset_execute)
        worker.start()
        _wait_executor_feedback(executor, min_sim_time_s=reset_clock_before)
        reset_during = session.reset_scenario("basic_pick_place", 1002, eval_mode=False)
        worker.join(timeout=10.0)
        reset_result = reset_holder.get("result")
        session.wait_nominal_home()
        results["reset_invalidation"] = {
            "reset_response_success": bool(reset_during.success),
            "outcome": reset_result.outcome.value if reset_result else None,
            "result": reset_result.as_dict() if reset_result else None,
            "safety_state_after": str(session.latest_safety().state)
            if session.latest_safety()
            else None,
        }

        # Planning timeout via the actual ROS service.
        timeout_req = _make_plan_request(HOME, long_goal, timeout=1e-6)
        timeout_resp = session.call_service(session.plan_client, timeout_req)
        results["planning_timeout"] = {
            "success": bool(timeout_resp.success),
            "failure_reason": str(timeout_resp.failure_reason),
            "message": str(timeout_resp.message),
            "planning_time_sec": float(timeout_resp.planning_time_sec),
            "typed_timeout": str(timeout_resp.failure_reason) == "TIMEOUT",
        }
    finally:
        if executor is not None:
            executor.close()
        session.stop()
    results["telemetry_actions"] = _telemetry_snapshot()

    # 2) Independent safety monitor failure injection and stale state stream.
    monitor_session = ValidationRosSession(ARTIFACTS / "safety_monitor_experiment.log")
    publisher = None
    monitor_executor = None
    try:
        monitor_session.launch_sim(
            scenario="basic_pick_place",
            seed=1001,
            config_dir=REPO_ROOT / "config",
            camera_rate=0.0,
            eval_mode=False,
        )
        monitor_session.launch_safety_monitor({"joint_states_topic": "/test_joint_states"})
        publisher = _ValidationSyntheticJointPublisher(monitor_session, "/test_joint_states")
        publisher.start()
        monitor_session.wait_until(
            lambda: (
                monitor_session.latest_monitor_status() is not None
                and str(monitor_session.latest_monitor_status().state) == "NOMINAL"
            ),
            10.0,
            "monitor nominal",
        )
        monitor_session.wait_nominal_home()
        monitor_session.wait_fresh_state()
        checker_monitor = CollisionChecker(
            robot_cfg,
            motion_cfg,
            motion_cfg.table,
            (),
            None,
            (),
            scene_version=0,
            reset_generation=0,
        )
        timing_monitor = timer.time_parameterize(
            [HOME, long_goal], checker=checker_monitor, scene_version=0
        )
        assert timing_monitor.success and timing_monitor.trajectory is not None
        monitor_executor = TrajectoryExecutor(
            config_dir=REPO_ROOT / "config", node=monitor_session.node
        )
        assert monitor_executor.wait_for_server(5.0)
        injection_holder: dict[str, Any] = {}

        def run_monitor_execute() -> None:
            injection_holder["result"] = monitor_executor.execute(
                timing_monitor.trajectory,
                checker=checker_monitor,
                expected_scene_version=0,
                expected_reset_generation=0,
            )

        monitor_clock_before = session_clock(monitor_session)
        worker = threading.Thread(target=run_monitor_execute)
        worker.start()
        _wait_executor_feedback(monitor_executor, min_sim_time_s=monitor_clock_before)
        nominal_diag_before_injection = dict(
            monitor_session.latest["monitor_diagnostics"].get("safety_monitor", {})
        )
        nominal_status_before_injection = monitor_session.latest_monitor_status()
        inject_wall = time.monotonic()
        publisher.inject_limit_violation()
        worker.join(timeout=10.0)
        monitor_result_wall = time.monotonic() - inject_wall
        monitor_execution = injection_holder.get("result")
        monitor_session.wait_until(
            lambda: (
                monitor_session.latest_safety() is not None
                and str(monitor_session.latest_safety().state) == "ESTOP"
            ),
            3.0,
            "simulator ESTOP from monitor",
        )
        sim_estop_wall = time.monotonic() - inject_wall
        time.sleep(0.15)
        monitor_status = monitor_session.latest_monitor_status()
        monitor_diag = dict(monitor_session.latest["monitor_diagnostics"].get("safety_monitor", {}))
        detection_raw = monitor_diag.get("last_detection_to_request_s")
        detection_to_request = float(detection_raw) if detection_raw not in (None, "") else None
        results["independent_monitor_injection"] = {
            "execution_outcome": monitor_execution.outcome.value if monitor_execution else None,
            "execution_result": monitor_execution.as_dict() if monitor_execution else None,
            "injection_to_sim_estop_wall_s": sim_estop_wall,
            "injection_to_executor_result_wall_s": monitor_result_wall,
            "monitor_detection_to_request_wall_s": detection_to_request,
            "monitor_status_state": str(monitor_status.state) if monitor_status else None,
            "monitor_status_message": str(monitor_status.message) if monitor_status else None,
            "monitor_estop_requests_sent": monitor_diag.get("estop_requests_sent"),
            "monitor_estop_responses_ok": monitor_diag.get("estop_responses_ok"),
            "monitor_last_estop_response_latency_s": monitor_diag.get(
                "last_estop_response_latency_s"
            ),
            # Any monitor e-stop request during the nominal observation window
            # before the injected fault is a false positive.
            "false_positive_estop_requests_during_nominal": int(
                float(nominal_diag_before_injection.get("estop_requests_sent", 0.0) or 0.0)
            ),
            "nominal_monitor_status_before_injection": (
                str(nominal_status_before_injection.state)
                if nominal_status_before_injection is not None
                else None
            ),
            "sim_safety_state": str(monitor_session.latest_safety().state)
            if monitor_session.latest_safety()
            else None,
            "within_0_5s_budget": sim_estop_wall <= 0.5,
        }
        publisher.clear_fault()
        time.sleep(0.25)
        reset_safety_resp = monitor_session.reset_safety("monitor validation recovery")
        monitor_session.wait_until(
            lambda: (
                monitor_session.latest_safety() is not None
                and str(monitor_session.latest_safety().state) == "NOMINAL"
                and monitor_session.latest_monitor_status() is not None
                and str(monitor_session.latest_monitor_status().state) == "NOMINAL"
            ),
            8.0,
            "monitor recovery",
        )
        # Stop publishing joint states while /clock continues -> stale stream escalation.
        stale_started = time.monotonic()
        publisher.stop()
        monitor_session.wait_until(
            lambda: (
                monitor_session.latest_safety() is not None
                and str(monitor_session.latest_safety().state) == "ESTOP"
            ),
            5.0,
            "stale stream monitor ESTOP",
        )
        stale_wall = time.monotonic() - stale_started
        time.sleep(0.15)
        stale_status = monitor_session.latest_monitor_status()
        results["unavailable_slow_state_stream"] = {
            "sim_estop_wall_s": stale_wall,
            "monitor_status_state": str(stale_status.state) if stale_status else None,
            "monitor_status_message": str(stale_status.message) if stale_status else None,
            "active_conditions": str(
                monitor_session.latest["monitor_diagnostics"]
                .get("safety_monitor", {})
                .get("active_conditions")
            ),
            "reset_safety_response_success": bool(reset_safety_resp.success),
        }
    finally:
        if monitor_executor is not None:
            monitor_executor.close()
        if publisher is not None:
            publisher.stop()
        monitor_session.stop()

    # 3) Safety responsiveness with concurrent planning and rendering active.
    render_session = ValidationRosSession(ARTIFACTS / "safety_render_experiment.log")
    render_executor = None
    try:
        render_session.launch_motion_stack(
            scenario="basic_pick_place",
            seed=1001,
            camera_rate=2.0,
            camera_width=320,
            camera_height=240,
        )
        render_session.wait_nominal_home()
        render_executor = TrajectoryExecutor(
            config_dir=REPO_ROOT / "config", node=render_session.node
        )
        assert render_executor.wait_for_server(5.0)
        render_session.wait_until(
            lambda: (
                render_session.latest_diagnostics()
                .get("rendering", {})
                .get("camera_frames_published", "0")
                not in {"0", ""}
            ),
            12.0,
            "rendered frame",
        )
        plan_render = render_session.call_service(
            render_session.plan_client, _make_plan_request(HOME, long_goal), timeout_s=10.0
        )
        assert plan_render.success, plan_render.message
        timed_render = _timed_from_ros_message(plan_render.trajectory, robot_cfg)
        checker_render = CollisionChecker(
            robot_cfg,
            motion_cfg,
            motion_cfg.table,
            (),
            None,
            (),
            scene_version=int(plan_render.scene_version),
            reset_generation=int(plan_render.reset_generation),
        )
        concurrent_future = render_session.plan_client.call_async(
            _make_plan_request(HOME, small_goal, timeout=5.0)
        )
        render_holder: dict[str, Any] = {}

        def run_render_execute() -> None:
            render_holder["result"] = render_executor.execute(
                timed_render,
                checker=checker_render,
                expected_scene_version=int(plan_render.scene_version),
                expected_reset_generation=int(plan_render.reset_generation),
            )

        render_clock_before = session_clock(render_session)
        worker = threading.Thread(target=run_render_execute)
        worker.start()
        _wait_executor_feedback(render_executor, min_sim_time_s=render_clock_before)
        render_cancel_started = time.monotonic()
        render_executor.request_cancel()
        worker.join(timeout=10.0)
        render_cancel_wall = time.monotonic() - render_cancel_started
        render_result = render_holder.get("result")
        render_session.wait_until(lambda: concurrent_future.done(), 10.0, "concurrent planning")
        concurrent_response = concurrent_future.result()
        diagnostics = render_session.latest_diagnostics()
        results["concurrent_planning_rendering_responsiveness"] = {
            "cancellation_outcome": render_result.outcome.value if render_result else None,
            "cancellation_wall_s": render_cancel_wall,
            "within_0_5s_budget": render_cancel_wall <= 0.5,
            "concurrent_planning_success": bool(concurrent_response.success),
            "concurrent_planning_failure_reason": str(concurrent_response.failure_reason),
            "camera_frames_published": diagnostics.get("rendering", {}).get(
                "camera_frames_published"
            ),
            "render_total_latency_ms": diagnostics.get("rendering", {}).get(
                "render_total_latency_ms"
            ),
            "rtf_achieved": diagnostics.get("simulation_timing", {}).get("rtf_achieved"),
            "final_safety_state": str(render_session.latest_safety().state)
            if render_session.latest_safety()
            else None,
        }
    finally:
        if render_executor is not None:
            render_executor.close()
        render_session.stop()

    results["telemetry"] = _telemetry_snapshot()
    results["all_required_outcomes_observed"] = bool(
        results.get("cancellation", {}).get("outcome") == "CANCELLED"
        and results.get("stale_start", {}).get("stale_execution_outcome") == "STALE_START"
        and results.get("scene_revision", {}).get("outcome") == "SCENE_CHANGED"
        and results.get("estop", {}).get("execution_outcome") == "ESTOPPED"
        and results.get("estop", {}).get("explicit_reset_success")
        and results.get("reset_invalidation", {}).get("outcome") == "RESET"
        and results.get("planning_timeout", {}).get("typed_timeout")
        and results.get("independent_monitor_injection", {}).get("execution_outcome") == "ESTOPPED"
        and results.get("concurrent_planning_rendering_responsiveness", {}).get(
            "cancellation_outcome"
        )
        == "CANCELLED"
    )
    _json_dump(RESULTS_DIR / "safety.json", results)
    print(
        json.dumps(
            {k: v for k, v in results.items() if k not in ("telemetry",)}, indent=2, default=str
        )
    )
    return results


# ------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in (
        "manifest-a",
        "manifest-b",
        "freeze",
        "ik",
        "planning",
        "resources",
        "carried",
        "safety",
    ):
        subparsers.add_parser(name)
    execute_parser = subparsers.add_parser("execute")
    execute_parser.add_argument("--experiment", choices=["A", "B"], required=True)
    execute_parser.add_argument("--run-dir", default="final")
    execute_parser.add_argument("--max-episodes", type=int, default=5)
    execute_parser.add_argument("--case-ids", default="")
    summarize_parser = subparsers.add_parser("summarize-execution")
    summarize_parser.add_argument("--experiment", choices=["A", "B"], required=True)
    summarize_parser.add_argument("--run-dir", default="final")
    args = parser.parse_args(argv)
    if args.command == "manifest-a":
        manifest = generate_manifest_a(args)
        print(
            json.dumps(
                {"generated": manifest["generated_cases"], "feasible": manifest["feasible_cases"]}
            )
        )
    elif args.command == "manifest-b":
        manifest = generate_manifest_b(args)
        print(
            json.dumps(
                {"generated": manifest["generated_cases"], "feasible": manifest["feasible_cases"]}
            )
        )
    elif args.command == "freeze":
        freeze_manifest(args)
    elif args.command == "ik":
        run_ik(args)
    elif args.command == "planning":
        run_planning(args)
    elif args.command == "resources":
        run_resources(args)
    elif args.command == "carried":
        run_carried(args)
    elif args.command == "safety":
        run_safety(args)
    elif args.command == "execute":
        run_execute(args)
    elif args.command == "summarize-execution":
        summarize_execution(args)
    else:
        parser.error(f"unknown command {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
