#!/usr/bin/env python3
"""Offline planning studies using genuine recorded RGB-D-derived scene graphs.

Offline artifact replay collision payloads are explicitly marked non-authoritative
for live planning and are consumed directly by the isolated PlanningScene library
for these planning-validity studies.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "src/embodied_scene",
    "src/embodied_motion",
    "src/embodied_sim",
    "src/embodied_eval",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

ARTIFACTS = REPO_ROOT / "artifacts/scene_understanding"
STUDY_DIR = ARTIFACTS / "motion_study"
HOLD_OUT_MIN = 9001
HOLD_OUT_MAX = 9100


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_graph(seed: int) -> Any:
    from embodied_scene.graph import SceneGraphModel

    path = ARTIFACTS / "final/offline/graphs" / f"seed_{seed}.json"
    if not path.is_file():
        raise RuntimeError(
            f"missing recorded scene graph for seed {seed}: run final offline evaluation"
        )
    return SceneGraphModel.from_json(path.read_text(encoding="utf-8"))


def _search_case(
    scene: Any,
    *,
    home: np.ndarray,
    kinematics: Any,
    direct_planner: Any,
    rrt_planner: Any,
    rng_seed: int = 0,
) -> dict[str, Any]:
    rng = np.random.default_rng(rng_seed)
    limits = np.asarray(kinematics.joint_position_limits, dtype=float)
    snapshot = scene.snapshot()
    checker = scene.create_checker_from_snapshot(snapshot)
    candidates: list[np.ndarray] = []
    started = time.perf_counter()
    while len(candidates) < 160 and time.perf_counter() - started < 15.0:
        q = np.clip(
            home + rng.uniform(-0.7, 0.7, size=7),
            limits[:, 0] + 0.05,
            limits[:, 1] - 0.05,
        )
        try:
            position = kinematics.forward_kinematics(q).position
        except Exception:  # noqa: BLE001
            continue
        if not (
            0.32 <= position[2] <= 0.45
            and 0.2 <= position[0] <= 0.75
            and -0.35 <= position[1] <= 0.35
        ):
            continue
        if checker.check_state(q).valid:
            candidates.append(q)
    object_ids = {obj.object_id for obj in scene.objects}
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            first, second = candidates[i], candidates[j]
            if float(np.linalg.norm(second - first)) < 0.5:
                continue
            motion = checker.check_motion(first, second)
            if (
                motion.valid
                or motion.collision is None
                or motion.collision.violating_category != "environment"
            ):
                continue
            pair = str(motion.collision.violating_pair or "")
            if not any(object_id in pair for object_id in object_ids):
                continue
            direct = direct_planner.plan(
                first,
                goal_configuration=second,
                snapshot=snapshot,
                checker=checker,
                timeout_s=1.0,
            )
            if direct.success:
                continue
            rrt = rrt_planner.plan(
                first,
                goal_configuration=second,
                snapshot=snapshot,
                checker=checker,
                timeout_s=5.0,
                seed=2,
            )
            if not rrt.success:
                continue
            return {
                "found": True,
                "start_configuration": [float(v) for v in first],
                "goal_configuration": [float(v) for v in second],
                "direct_plan_success": False,
                "direct_failure_reason": direct.failure_reason.value,
                "direct_violating_pair": pair,
                "direct_violating_category": motion.collision.violating_category,
                "direct_min_clearance_m": float(motion.collision.min_clearance_m),
                "rrt_plan_success": True,
                "rrt_waypoint_count": int(rrt.waypoint_count),
                "rrt_path_length_rad": float(rrt.path_length),
                "rrt_min_sampled_clearance_m": float(rrt.min_sampled_clearance_m),
                "rrt_planning_time_s": float(rrt.planning_time_s),
                "candidate_configurations_checked": len(candidates),
                "search_wall_s": float(time.perf_counter() - started),
            }
    return {"found": False, "candidate_configurations_checked": len(candidates)}


def main() -> int:
    from embodied_motion.configuration import load_motion_config
    from embodied_motion.direct_interpolation import DirectInterpolationPlanner
    from embodied_motion.ik_solver import IkSolver
    from embodied_motion.kinematics import RobotKinematics
    from embodied_motion.planning_scene import PlanningScene
    from embodied_motion.rrt_connect import RRTConnectPlanner
    from embodied_scene.collision import (
        SceneCollisionConversionError,
        collision_payload_json,
        scene_graph_collision_payload,
    )
    from embodied_scene.configuration import load_scene_config
    from embodied_sim.configuration import load_robot_config

    config = load_scene_config(REPO_ROOT / "config")
    robot_cfg = load_robot_config(REPO_ROOT / "config")
    motion_cfg = load_motion_config(REPO_ROOT / "config")
    home = np.asarray(robot_cfg.home_arm_qpos, dtype=float)
    kinematics = RobotKinematics(robot_cfg)
    ik_solver = IkSolver(kinematics, motion_cfg)
    direct = DirectInterpolationPlanner(robot_cfg, motion_cfg, kinematics, ik_solver)
    rrt = RRTConnectPlanner(robot_cfg, motion_cfg, kinematics, ik_solver)
    STUDY_DIR.mkdir(parents=True, exist_ok=True)

    evidence: dict[str, Any] = {
        "mode": "offline_replay_planning_study",
        "authoritative_for_live_planning": False,
        "note": (
            "Scene graphs were reconstructed from genuine recorded RGB-D observations; "
            "offline replay payloads are rejected as authoritative live planning scenes by default."
        ),
        "scene_config_hash": config.config_hash,
        "generated_unix": time.time(),
        "studies": {},
    }

    # Study 1: semantic perceived object affects path validity; RRT alternative exists.
    semantic_seed = 1011
    semantic_graph = _load_graph(semantic_seed)
    semantic_payload = scene_graph_collision_payload(
        semantic_graph,
        config.collision,
        allow_offline_replay=True,
    )
    (STUDY_DIR / f"seed_{semantic_seed}_collision_payload.json").write_text(
        collision_payload_json(semantic_payload), encoding="utf-8"
    )
    semantic_scene = PlanningScene(robot_cfg, motion_cfg)
    semantic_update = semantic_scene.update_payload(semantic_payload, remove_missing=True)
    if not semantic_update.success:
        raise RuntimeError(f"semantic collision payload rejected: {semantic_update.message}")
    semantic_case = _search_case(
        semantic_scene,
        home=home,
        kinematics=kinematics,
        direct_planner=direct,
        rrt_planner=rrt,
        rng_seed=0,
    )
    (STUDY_DIR / f"seed_{semantic_seed}_graph.json").write_text(
        semantic_graph.canonical_json(), encoding="utf-8"
    )
    evidence["studies"]["semantic_perceived_object_effect"] = {
        "seed": semantic_seed,
        "scene_version": int(semantic_graph.metadata.scene_version),
        "planning_scene_version_after_update": int(semantic_update.scene_version),
        "collision_object_ids": [obj.object_id for obj in semantic_scene.objects],
        "object_metadata": [
            {
                "object_id": obj.object_id,
                "label": obj.metadata.get("label"),
                "node_kind": obj.metadata.get("node_kind"),
                "collision_representation": obj.metadata.get("collision_representation"),
                "source": obj.source.value,
            }
            for obj in semantic_scene.objects
        ],
        **semantic_case,
    }

    # Study 2: unlabeled depth-derived unknown obstacle affects path validity.
    unknown_seed = 1018
    unknown_graph = _load_graph(unknown_seed)
    unknown_payload_all = scene_graph_collision_payload(
        unknown_graph,
        config.collision,
        allow_offline_replay=True,
        include_unknown_obstacles=True,
    )
    unknown_only_objects = [
        item
        for item in unknown_payload_all["objects"]
        if item["metadata"].get("is_unknown_obstacle")
    ]
    unknown_payload = dict(unknown_payload_all)
    unknown_payload["objects"] = unknown_only_objects
    (STUDY_DIR / f"seed_{unknown_seed}_unknown_only_collision_payload.json").write_text(
        collision_payload_json(unknown_payload), encoding="utf-8"
    )
    (STUDY_DIR / f"seed_{unknown_seed}_graph.json").write_text(
        unknown_graph.canonical_json(), encoding="utf-8"
    )
    unknown_scene = PlanningScene(robot_cfg, motion_cfg)
    unknown_update = unknown_scene.update_payload(unknown_payload, remove_missing=True)
    if not unknown_update.success:
        raise RuntimeError(f"unknown obstacle payload rejected: {unknown_update.message}")
    unknown_case = _search_case(
        unknown_scene,
        home=home,
        kinematics=kinematics,
        direct_planner=direct,
        rrt_planner=rrt,
        rng_seed=0,
    )
    evidence["studies"]["unknown_obstacle_effect"] = {
        "seed": unknown_seed,
        "scene_version": int(unknown_graph.metadata.scene_version),
        "planning_scene_version_after_update": int(unknown_update.scene_version),
        "unknown_obstacle_count": len(unknown_only_objects),
        "collision_object_ids": [obj.object_id for obj in unknown_scene.objects],
        "object_metadata": [
            {
                "object_id": obj.object_id,
                "node_kind": obj.metadata.get("node_kind"),
                "collision_representation": obj.metadata.get("collision_representation"),
                "source": obj.source.value,
            }
            for obj in unknown_scene.objects
        ],
        **unknown_case,
    }

    # Study 3: stale/invalid geometry and offline replay authority checks.
    errors: dict[str, str] = {}
    stale_graph = copy.deepcopy(semantic_graph)
    stale_graph.metadata.planning_usable = False
    try:
        scene_graph_collision_payload(stale_graph, config.collision, allow_offline_replay=True)
    except SceneCollisionConversionError as exc:
        errors["planning_unusable"] = exc.code
    reset_graph = copy.deepcopy(semantic_graph)
    reset_graph.metadata.scene_freshness = "RESET_INVALIDATED"
    try:
        scene_graph_collision_payload(reset_graph, config.collision, allow_offline_replay=True)
    except SceneCollisionConversionError as exc:
        errors["reset_invalidated"] = exc.code
    try:
        scene_graph_collision_payload(semantic_graph, config.collision)
    except SceneCollisionConversionError as exc:
        errors["offline_replay_default_rejected"] = exc.code
    try:
        scene_graph_collision_payload(
            semantic_graph, config.collision, allow_offline_replay=True, expected_scene_version=999
        )
    except SceneCollisionConversionError as exc:
        errors["scene_version_mismatch"] = exc.code
    evidence["studies"]["stale_invalid_geometry_rejection"] = {
        "errors": errors,
        "all_rejected": len(errors) == 4,
    }

    # Study 4: scene update invalidates obsolete planning scene version.
    stale_check_scene = PlanningScene(robot_cfg, motion_cfg)
    first_update = stale_check_scene.update_payload(semantic_payload, remove_missing=True)
    old_version = int(first_update.scene_version)
    newer_graph = copy.deepcopy(unknown_graph)
    newer_graph.metadata.scene_version = max(
        int(newer_graph.metadata.scene_version), int(semantic_graph.metadata.scene_version) + 1
    )
    newer_payload = scene_graph_collision_payload(
        newer_graph, config.collision, allow_offline_replay=True
    )
    second_update = stale_check_scene.update_payload(newer_payload, remove_missing=True)
    evidence["studies"]["scene_update_invalidates_obsolete_plan"] = {
        "old_planning_scene_version": old_version,
        "new_planning_scene_version": int(second_update.scene_version),
        "version_incremented": bool(second_update.scene_version > old_version),
        "old_scene_version_matches_current": bool(old_version == second_update.scene_version),
        "service_level_check": "verified separately via ROS PlanJointPath expected_scene_version in live validation",
    }

    output_path = STUDY_DIR / "motion_study.json"
    _json_dump(output_path, evidence)
    print(
        json.dumps(
            {
                "path": str(output_path.relative_to(REPO_ROOT)),
                "semantic_found": semantic_case.get("found"),
                "unknown_found": unknown_case.get("found"),
                "rejections": errors,
            }
        )
    )
    return 0 if semantic_case.get("found") and unknown_case.get("found") else 1


if __name__ == "__main__":
    raise SystemExit(main())
