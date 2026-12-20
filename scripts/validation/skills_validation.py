#!/usr/bin/env python3
"""Deterministic controlled physical validation for autonomous manipulation skills.

Episodes execute the real ROS-independent skill cores against the live MuJoCo
contact-physics simulator through the explicitly non-autonomous controlled
fixture (``skills_physics_fixture.py``). Exact fixture geometry is used only to
provide controlled observed-equivalent scene graphs and independent physical
ground-truth checks; autonomous runtime packages remain free of privileged
state. Held-out seeds 9001-9100 are rejected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "scripts/validation",
    "src/embodied_skills",
    "src/embodied_sim",
    "src/embodied_motion",
    "src/embodied_scene",
    "src/embodied_perception",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

ARTIFACTS = REPO_ROOT / "artifacts/manipulation_skills"
CONTROLLED_DIR = ARTIFACTS / "controlled"
MANIFEST_PATH = ARTIFACTS / "manifest/controlled_manifest.json"
HOLD_OUT_MIN = 9001
HOLD_OUT_MAX = 9100

FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "pick_place_container": {
        "scenario": "basic_pick_place",
        "seeds": list(range(1001, 1031)),
        "required": 30,
        "success_threshold": 0.80,
        "description": "pick red cube and place it inside blue container (30 episodes)",
    },
    "relative_placement": {
        "scenario": "spatial_placement",
        "seeds": list(range(1031, 1041)),
        "required": 10,
        "success_threshold": 0.80,
        "description": "pick red cube and place left_of green cylinder (10 episodes)",
    },
    "two_block_stack": {
        "scenario": "stacking",
        "seeds": list(range(1041, 1051)),
        "required": 10,
        "success_threshold": 0.80,
        "description": "pick red cube and stack it on green cube (10 episodes)",
    },
    "three_block_stack": {
        "scenario": "stacking",
        "seeds": list(range(1051, 1061)),
        "required": 10,
        "success_threshold": 0.80,
        "description": "stack red on green then yellow on red (10 episodes)",
    },
    "push_region": {
        "scenario": "pushing",
        "seeds": list(range(1041, 1051)),
        "required": 10,
        "success_threshold": 0.80,
        "description": "push yellow cube into marked goal region (10 episodes)",
    },
    "slip_stress": {
        "scenario": "basic_pick_place",
        "seeds": list(range(1001, 1011)),
        "required": 10,
        "success_threshold": 0.90,
        "description": (
            "deliberately low grasp effort (0.2 N) must produce genuine physical "
            "slip/non-lift detected as GRASP_SLIP (10 episodes)"
        ),
    },
}


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _canonical_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _telemetry() -> dict[str, Any]:
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = None
    mem_available = None
    mem_total = None
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "MemAvailable:":
            mem_available = float(parts[1]) / 1024.0
        elif len(parts) >= 2 and parts[0] == "MemTotal:":
            mem_total = float(parts[1]) / 1024.0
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
        "runner_rss_mib": rss_mib,
        "cpu_thermal_telemetry": "unavailable_in_wsl2",
    }


def _validate_seed(seed: int) -> None:
    if HOLD_OUT_MIN <= int(seed) <= HOLD_OUT_MAX:
        raise RuntimeError(f"held-out seed {seed} is forbidden in development validation")
    if not (1001 <= int(seed) <= 1060):
        raise RuntimeError(f"controlled validation seed {seed} is outside development split")


def build_manifest() -> dict[str, Any]:
    families = []
    for name, spec in FAMILY_SPECS.items():
        seeds = [int(v) for v in spec["seeds"]]
        if len(seeds) != int(spec["required"]):
            raise RuntimeError(f"family {name} seed count mismatch")
        for seed in seeds:
            _validate_seed(seed)
        families.append(
            {
                "name": name,
                "scenario": str(spec["scenario"]),
                "seeds": seeds,
                "required_episodes": int(spec["required"]),
                "success_threshold": float(spec["success_threshold"]),
                "description": str(spec["description"]),
            }
        )
    config_files = [
        "config/skills.yaml",
        "config/skill_catalog.yaml",
        "config/motion.yaml",
        "config/scene.yaml",
        "config/robot.yaml",
        "config/simulation.yaml",
        "config/objects.yaml",
        "config/safety.yaml",
    ]
    config_hashes = {
        relative: _sha256_file(REPO_ROOT / relative)
        for relative in config_files
        if (REPO_ROOT / relative).is_file()
    }
    runtime_files = sorted(
        str(path.relative_to(REPO_ROOT))
        for path in (REPO_ROOT / "src/embodied_skills/embodied_skills").glob("*.py")
    )
    runtime_hashes = {relative: _sha256_file(REPO_ROOT / relative) for relative in runtime_files}
    fixture_relative = "scripts/validation/skills_physics_fixture.py"
    manifest = {
        "protocol_version": 1,
        "split": "development_controlled_physical",
        "mode": "controlled_physical_fixture",
        "autonomous_perception": False,
        "fixture_disclosure": (
            "Controlled physical integration fixture using exact privileged fixture geometry "
            "and in-process SimWorld execution. This is not autonomous perception-driven manipulation."
        ),
        "held_out_seeds_excluded": True,
        "held_out_range": [HOLD_OUT_MIN, HOLD_OUT_MAX],
        "families": families,
        "total_episodes": sum(item["required_episodes"] for item in families),
        "config_hashes": config_hashes,
        "runtime_source_hashes": runtime_hashes,
        "fixture_sha256": _sha256_file(REPO_ROOT / fixture_relative),
        "validation_script_sha256": _sha256_file(Path(__file__).resolve()),
        "seed_policy": "development seeds 1001-1060 only; disjoint held-out 9001-9100 untouched",
    }
    manifest["manifest_hash"] = _canonical_hash(manifest)
    return manifest


def _skill_run(
    episode: Any,
    skill_name: str,
    params: dict[str, Any],
    *,
    timeout_s: float = 240.0,
) -> tuple[Any, dict[str, Any]]:
    from embodied_skills.context import CancelToken
    from embodied_skills.registry import SKILLS
    from embodied_skills.skill_base import SkillGuards

    started = time.monotonic()
    result = SKILLS[skill_name].run(
        params,
        episode.context,
        guards=SkillGuards(),
        cancel=CancelToken(),
        timeout_s=float(timeout_s),
    )
    return result, {
        "skill": skill_name,
        "parameters": params,
        "outcome": result.outcome.value,
        "success": bool(result.success),
        "message": str(result.message),
        "wall_duration_s": float(time.monotonic() - started),
        "stage_timings_s": {
            str(k): float(v) for k, v in sorted((result.stage_timings_s or {}).items())
        },
        "holding_state": result.holding_state,
        "effects": result.effects,
        "details": result.details,
    }


def _gt_pose(episode: Any, scenario_object_id: str) -> list[float]:
    from embodied_sim.privileged import GroundTruthProvider

    state = GroundTruthProvider(episode.world).object_state(scenario_object_id)
    if state is None:
        raise RuntimeError(f"missing ground-truth object {scenario_object_id}")
    return [float(v) for v in state["pose"]["position_m"]]


def _node_for_scenario(episode: Any, scenario_object_id: str) -> Any:
    fixture_id = episode.builder.id_map[scenario_object_id]
    node = episode.session.get_known_node(fixture_id)
    if node is None:
        raise RuntimeError(f"missing fixture node for {scenario_object_id}")
    return node


def _episode_resource_summary(episode: Any) -> dict[str, Any]:
    safety = episode.transport.safety_state()
    contacts = episode.world.last_contact_summary.as_dict()
    return {
        "safety": {
            "state": safety.state,
            "estop_engaged": bool(safety.estop_engaged),
            "active_faults": list(safety.active_faults),
            "message": safety.message,
            "nominal": bool(safety.permits_motion),
        },
        "contacts": contacts,
        "final_holding_state": episode.holding.state.value,
        "final_holding_object_id": episode.holding.object_id,
    }


def _fixture_object_for_node(episode: Any, node_id: str) -> str:
    for scenario_id, fixture_id in episode.builder.id_map.items():
        if fixture_id == node_id:
            return scenario_id
    raise RuntimeError(f"no scenario mapping for fixture node {node_id}")


def _run_pick_place_container(seed: int) -> dict[str, Any]:
    from skills_physics_fixture import start_controlled_episode

    episode = start_controlled_episode("basic_pick_place", seed)
    cube = episode.find_object_id(label="cube", color="red")
    container = episode.find_object_id(label="container", color="blue")
    if cube is None or container is None:
        raise RuntimeError("missing red cube or blue container")
    cube_scenario_id = _fixture_object_for_node(episode, cube)
    container_scenario_id = _fixture_object_for_node(episode, container)
    container_node = episode.session.get_known_node(container)
    steps = []
    pick_result, pick_record = _skill_run(
        episode,
        "pick",
        {"target_object_id": cube, "visual_verification": True, "close_max_effort_n": 2.0},
    )
    steps.append(pick_record)
    place_result = None
    place_record = None
    if pick_result.success:
        place_result, place_record = _skill_run(
            episode,
            "place",
            {
                "held_object_id": cube,
                "destination": {"kind": "container", "container_object_id": container},
                "settle_time_s": 0.5,
            },
        )
        steps.append(place_record)
    final_xy = _gt_pose(episode, cube_scenario_id)
    container_pose = _gt_pose(episode, container_scenario_id)
    interior = container_node.interior
    if interior is not None and bool(interior.valid) and interior.shape == "box":
        half_x = 0.5 * float(interior.inner_length_m)
        half_y = 0.5 * float(interior.inner_width_m)
        contained_xy = bool(
            abs(final_xy[0] - container_pose[0]) <= half_x
            and abs(final_xy[1] - container_pose[1]) <= half_y
        )
        floor_z = (
            float(container_pose[2])
            - 0.5 * float(container_node.size_m[2])
            + float(interior.floor_height_m)
        )
        cube_node = _node_for_scenario(episode, cube_scenario_id)
        cube_bottom = final_xy[2] - 0.5 * float(cube_node.size_m[2])
        on_floor = bool(cube_bottom >= floor_z - 0.015 and cube_bottom <= floor_z + 0.04)
    else:
        contained_xy = False
        floor_z = None
        on_floor = False
    resource = _episode_resource_summary(episode)
    skills_ok = bool(pick_record.get("success") and place_record and place_record.get("success"))
    success = bool(
        skills_ok
        and contained_xy
        and on_floor
        and resource["safety"]["nominal"]
        and resource["final_holding_state"] == "RELEASED"
    )
    return {
        "status": "success" if success else "failed",
        "seed": int(seed),
        "scenario": "basic_pick_place",
        "family": "pick_place_container",
        "steps": steps,
        "evaluation": {
            "skills_predicted_success": skills_ok,
            "gt_cube_center_m": final_xy,
            "gt_container_center_m": container_pose,
            "contained_xy": contained_xy,
            "on_container_floor": on_floor,
            "container_floor_z_m": floor_z,
        },
        "resources": resource,
    }


def _run_relative_placement(seed: int) -> dict[str, Any]:
    from skills_physics_fixture import start_controlled_episode

    episode = start_controlled_episode("spatial_placement", seed)
    cube = episode.find_object_id(label="cube", color="red")
    reference = episode.find_object_id(label="cylinder", color="green")
    if cube is None or reference is None:
        raise RuntimeError("missing red cube or green cylinder")
    cube_sid = _fixture_object_for_node(episode, cube)
    reference_sid = _fixture_object_for_node(episode, reference)
    steps = []
    pick_result, pick_record = _skill_run(
        episode,
        "pick",
        {"target_object_id": cube, "visual_verification": True, "close_max_effort_n": 2.0},
    )
    steps.append(pick_record)
    place_result = None
    place_record = None
    if pick_result.success:
        place_result, place_record = _skill_run(
            episode,
            "place",
            {
                "held_object_id": cube,
                "destination": {
                    "kind": "relative_object",
                    "reference_object_id": reference,
                    "relation": "left_of",
                },
                "settle_time_s": 0.5,
            },
        )
        steps.append(place_record)
    cube_pose = _gt_pose(episode, cube_sid)
    ref_pose = _gt_pose(episode, reference_sid)
    cube_node = _node_for_scenario(episode, cube_sid)
    left_of = bool(cube_pose[1] - 0.5 * float(cube_node.size_m[1]) > ref_pose[1])
    same_table = bool(abs(cube_pose[2] - ref_pose[2]) < 0.10)
    resource = _episode_resource_summary(episode)
    skills_ok = bool(pick_record.get("success") and place_record and place_record.get("success"))
    success = bool(
        skills_ok
        and left_of
        and same_table
        and resource["safety"]["nominal"]
        and resource["final_holding_state"] == "RELEASED"
    )
    return {
        "status": "success" if success else "failed",
        "seed": int(seed),
        "scenario": "spatial_placement",
        "family": "relative_placement",
        "steps": steps,
        "evaluation": {
            "skills_predicted_success": skills_ok,
            "gt_cube_center_m": cube_pose,
            "gt_reference_center_m": ref_pose,
            "delta_xy_m": [cube_pose[0] - ref_pose[0], cube_pose[1] - ref_pose[1]],
            "left_of": left_of,
            "same_table": same_table,
        },
        "resources": resource,
    }


def _run_stacking(seed: int, *, three_blocks: bool) -> dict[str, Any]:
    from skills_physics_fixture import start_controlled_episode

    episode = start_controlled_episode("stacking", seed)
    red = episode.find_object_id(label="cube", color="red")
    green = episode.find_object_id(label="cube", color="green")
    yellow = episode.find_object_id(label="cube", color="yellow")
    if red is None or green is None or yellow is None:
        raise RuntimeError("missing stacking cubes")
    red_sid = _fixture_object_for_node(episode, red)
    green_sid = _fixture_object_for_node(episode, green)
    yellow_sid = _fixture_object_for_node(episode, yellow)
    steps = []
    pick1, pick1_record = _skill_run(
        episode,
        "pick",
        {"target_object_id": red, "visual_verification": True, "close_max_effort_n": 2.0},
    )
    steps.append(pick1_record)
    stack1 = None
    if pick1.success:
        stack1, stack1_record = _skill_run(
            episode,
            "stack",
            {"held_object_id": red, "support_object_id": green, "settle_time_s": 0.5},
        )
        steps.append(stack1_record)
    stack2 = None
    pick2_ok = False
    if three_blocks and stack1 is not None and stack1.success:
        pick2, pick2_record = _skill_run(
            episode,
            "pick",
            {"target_object_id": yellow, "visual_verification": True, "close_max_effort_n": 2.0},
        )
        steps.append(pick2_record)
        pick2_ok = bool(pick2.success)
        if pick2_ok:
            stack2, stack2_record = _skill_run(
                episode,
                "stack",
                {"held_object_id": yellow, "support_object_id": red, "settle_time_s": 0.5},
            )
            steps.append(stack2_record)
    red_pose = _gt_pose(episode, red_sid)
    green_pose = _gt_pose(episode, green_sid)
    yellow_pose = _gt_pose(episode, yellow_sid)
    red_node = _node_for_scenario(episode, red_sid)
    green_node = _node_for_scenario(episode, green_sid)
    yellow_node = _node_for_scenario(episode, yellow_sid)
    red_on_green = bool(
        red_pose[2] - 0.5 * float(red_node.size_m[2])
        >= green_pose[2] + 0.5 * float(green_node.size_m[2]) - 0.020
    )
    chain_ok = red_on_green
    yellow_on_red = None
    if three_blocks:
        yellow_on_red = bool(
            yellow_pose[2] - 0.5 * float(yellow_node.size_m[2])
            >= red_pose[2] + 0.5 * float(red_node.size_m[2]) - 0.020
        )
        chain_ok = bool(red_on_green and yellow_on_red)
    resource = _episode_resource_summary(episode)
    skills_ok = bool(
        pick1_record.get("success")
        and stack1 is not None
        and stack1.success
        and (not three_blocks or (pick2_ok and stack2 is not None and stack2.success))
    )
    success = bool(
        skills_ok
        and chain_ok
        and resource["safety"]["nominal"]
        and resource["final_holding_state"] == "RELEASED"
    )
    return {
        "status": "success" if success else "failed",
        "seed": int(seed),
        "scenario": "stacking",
        "family": "three_block_stack" if three_blocks else "two_block_stack",
        "steps": steps,
        "evaluation": {
            "skills_predicted_success": skills_ok,
            "gt_red_center_m": red_pose,
            "gt_green_center_m": green_pose,
            "gt_yellow_center_m": yellow_pose,
            "red_on_green": red_on_green,
            "yellow_on_red": yellow_on_red,
            "chain_ok": chain_ok,
        },
        "resources": resource,
    }


def _run_push_region(seed: int) -> dict[str, Any]:
    from skills_physics_fixture import start_controlled_episode

    episode = start_controlled_episode("pushing", seed)
    cube = episode.find_object_id(label="cube", color="yellow")
    region = episode.find_region_id()
    if cube is None or region is None:
        raise RuntimeError("missing yellow push cube or region")
    cube_sid = _fixture_object_for_node(episode, cube)
    cube_node = _node_for_scenario(episode, cube_sid)
    initial_pose = _gt_pose(episode, cube_sid)
    push_result, push_record = _skill_run(
        episode,
        "push",
        {"target_object_id": cube, "destination_object_id": region},
    )
    final_pose = _gt_pose(episode, cube_sid)
    region_node = episode.session.get_known_node(region)
    region_center = [float(v) for v in region_node.position_m]
    half_l = 0.5 * float(region_node.footprint_length_m)
    half_w = 0.5 * float(region_node.footprint_width_m)
    # Region footprint yaw is zero in the pushing scenario; evaluate center margins.
    inside_region = bool(
        abs(final_pose[0] - region_center[0]) <= half_l
        and abs(final_pose[1] - region_center[1]) <= half_w
    )
    displacement = float(np.linalg.norm(np.asarray(final_pose) - np.asarray(initial_pose)))
    resource = _episode_resource_summary(episode)
    success = bool(
        push_record.get("success")
        and inside_region
        and resource["safety"]["nominal"]
        and displacement >= 0.02
    )
    return {
        "status": "success" if success else "failed",
        "seed": int(seed),
        "scenario": "pushing",
        "family": "push_region",
        "steps": [push_record],
        "evaluation": {
            "gt_initial_center_m": initial_pose,
            "gt_final_center_m": final_pose,
            "gt_displacement_m": displacement,
            "region_center_m": region_center,
            "inside_region_footprint": inside_region,
            "cube_footprint_m": [
                float(cube_node.footprint_length_m),
                float(cube_node.footprint_width_m),
            ],
        },
        "resources": resource,
    }


def _run_slip_stress(seed: int) -> dict[str, Any]:
    from skills_physics_fixture import start_controlled_episode

    episode = start_controlled_episode("basic_pick_place", seed)
    cube = episode.find_object_id(label="cube", color="red")
    if cube is None:
        raise RuntimeError("missing red cube")
    cube_sid = _fixture_object_for_node(episode, cube)
    initial_pose = _gt_pose(episode, cube_sid)
    effort = 0.2
    result, record = _skill_run(
        episode,
        "pick",
        {
            "target_object_id": cube,
            "visual_verification": True,
            "close_max_effort_n": effort,
        },
    )
    final_pose = _gt_pose(episode, cube_sid)
    vertical_change = float(final_pose[2] - initial_pose[2])
    horizontal_change = float(
        math.hypot(final_pose[0] - initial_pose[0], final_pose[1] - initial_pose[1])
    )
    resource = _episode_resource_summary(episode)
    detected_slip = bool(result.outcome.value == "GRASP_SLIP" and not result.success)
    genuine_physical_slip = bool(vertical_change < 0.04 and resource["safety"]["nominal"])
    success = bool(detected_slip and genuine_physical_slip)
    return {
        "status": "success" if success else "failed",
        "seed": int(seed),
        "scenario": "basic_pick_place",
        "family": "slip_stress",
        "steps": [record],
        "evaluation": {
            "assigned_effort_n": effort,
            "expected_detection_outcome": "GRASP_SLIP",
            "detected_slip": detected_slip,
            "genuine_physical_slip": genuine_physical_slip,
            "gt_initial_center_m": initial_pose,
            "gt_final_center_m": final_pose,
            "gt_vertical_change_m": vertical_change,
            "gt_horizontal_change_m": horizontal_change,
        },
        "resources": resource,
    }


def _run_episode(family: str, seed: int) -> dict[str, Any]:
    started = time.monotonic()
    telemetry_start = _telemetry()
    try:
        if family == "pick_place_container":
            payload = _run_pick_place_container(seed)
        elif family == "relative_placement":
            payload = _run_relative_placement(seed)
        elif family == "two_block_stack":
            payload = _run_stacking(seed, three_blocks=False)
        elif family == "three_block_stack":
            payload = _run_stacking(seed, three_blocks=True)
        elif family == "push_region":
            payload = _run_push_region(seed)
        elif family == "slip_stress":
            payload = _run_slip_stress(seed)
        else:
            raise ValueError(f"unknown family {family!r}")
        payload["error"] = ""
    except Exception as exc:  # noqa: BLE001
        import traceback

        payload = {
            "status": "failed",
            "family": family,
            "seed": int(seed),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-4000:],
            "steps": [],
            "evaluation": {},
            "resources": {},
        }
    payload["wall_duration_s"] = float(time.monotonic() - started)
    payload["telemetry_start"] = telemetry_start
    payload["telemetry_end"] = _telemetry()
    payload["mode"] = "controlled_physical_fixture"
    payload["autonomous_perception"] = False
    return payload


def _family_summary(family_spec: dict[str, Any], cases_dir: Path) -> dict[str, Any]:
    records = []
    missing = []
    for seed in family_spec["seeds"]:
        path = cases_dir / family_spec["name"] / f"seed_{seed}.json"
        if path.is_file():
            records.append(_json_load(path))
        else:
            missing.append(int(seed))
    successes = [record for record in records if record.get("status") == "success"]
    total = int(family_spec["required_episodes"])
    rate = float(len(successes) / total) if total else 0.0
    durations = [float(record.get("wall_duration_s", 0.0)) for record in records]
    return {
        "name": family_spec["name"],
        "scenario": family_spec["scenario"],
        "description": family_spec["description"],
        "required_episodes": total,
        "completed_episodes": len(records),
        "missing_seeds": missing,
        "successes": len(successes),
        "failures": len(records) - len(successes),
        "success_rate": rate,
        "threshold": float(family_spec["success_threshold"]),
        "threshold_met": bool(
            len(records) == total and rate >= float(family_spec["success_threshold"])
        ),
        "episode_wall_duration_s": {
            "mean": float(np.mean(durations)) if durations else None,
            "median": float(np.median(durations)) if durations else None,
            "max": float(np.max(durations)) if durations else None,
        },
        "failed_seeds": [int(r["seed"]) for r in records if r.get("status") != "success"],
    }


def _print_summary(summary: dict[str, Any]) -> None:
    print("family                 success  rate   threshold  met   failures")
    for item in summary["families"]:
        print(
            f"{item['name']:22s} {item['successes']:3d}/{item['required_episodes']:<3d} "
            f"{item['success_rate'] * 100:5.1f}% {item['threshold'] * 100:5.1f}% "
            f"{str(item['threshold_met']):5s} {item['failed_seeds']}"
        )
    print(
        f"overall: {summary['total_successes']}/{summary['total_episodes']} "
        f"({summary['overall_success_rate'] * 100:.1f}%) all_thresholds_met="
        f"{summary['all_thresholds_met']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("write-manifest", help="write frozen controlled validation manifest")
    run_parser = subparsers.add_parser("run", help="run controlled validation families")
    run_parser.add_argument("--family", action="append", default=[])
    run_parser.add_argument(
        "--seeds", default="", help="comma-separated seed override for piloting"
    )
    run_parser.add_argument("--force", action="store_true")
    run_parser.add_argument("--max-cases", type=int, default=0)
    run_parser.add_argument("--no-summary", action="store_true")
    subparsers.add_parser("summarize", help="summarize saved controlled validation records")
    args = parser.parse_args(argv)

    manifest = build_manifest()
    if args.command == "write-manifest":
        if MANIFEST_PATH.is_file():
            existing = _json_load(MANIFEST_PATH)
            if existing.get("manifest_hash") != manifest.get("manifest_hash"):
                raise RuntimeError(
                    "existing frozen controlled manifest differs; refusing to overwrite without manual review"
                )
        _json_dump(MANIFEST_PATH, manifest)
        print(f"wrote manifest {MANIFEST_PATH} hash={manifest['manifest_hash']}")
        return 0

    if args.command == "run":
        frozen = _json_load(MANIFEST_PATH) if MANIFEST_PATH.is_file() else None
        if frozen is not None and frozen.get("manifest_hash") != manifest.get("manifest_hash"):
            raise RuntimeError(
                "controlled manifest is frozen but current config/source differs; "
                "inspect changes and intentionally refreeze if required"
            )
        if frozen is None:
            _json_dump(MANIFEST_PATH, manifest)
        selected = set(args.family) if args.family else set(FAMILY_SPECS)
        seed_override = (
            [int(v) for v in args.seeds.split(",") if v.strip()] if str(args.seeds).strip() else []
        )
        cases_dir = CONTROLLED_DIR / "cases"
        attempts_dir = CONTROLLED_DIR / "attempts"
        executed = 0
        for family_spec in manifest["families"]:
            family = str(family_spec["name"])
            if family not in selected:
                continue
            seeds = seed_override or [int(v) for v in family_spec["seeds"]]
            for seed in seeds:
                _validate_seed(seed)
                case_path = cases_dir / family / f"seed_{seed}.json"
                if case_path.is_file() and not args.force:
                    existing = _json_load(case_path)
                    if existing.get("status") == "success":
                        print(f"skip existing success {family} seed={seed}", flush=True)
                        continue
                if args.max_cases and executed >= int(args.max_cases):
                    break
                print(f"run {family} seed={seed}", flush=True)
                payload = _run_episode(family, seed)
                attempt_index = 1
                attempts_dir.mkdir(parents=True, exist_ok=True)
                while (
                    attempts_dir / f"{family}_seed_{seed}_attempt_{attempt_index:02d}.json"
                ).exists():
                    attempt_index += 1
                attempt_path = (
                    attempts_dir / f"{family}_seed_{seed}_attempt_{attempt_index:02d}.json"
                )
                _json_dump(attempt_path, payload)
                _json_dump(case_path, payload)
                executed += 1
                print(
                    f"  -> {payload['status']} wall={payload.get('wall_duration_s', 0.0):.1f}s "
                    f"outcomes={[step.get('outcome') for step in payload.get('steps', [])]}",
                    flush=True,
                )
            if args.max_cases and executed >= int(args.max_cases):
                break
        if args.no_summary:
            return 0
    if args.command == "summarize" or args.command == "run":
        cases_dir = CONTROLLED_DIR / "cases"
        families = [_family_summary(family_spec, cases_dir) for family_spec in manifest["families"]]
        total_successes = sum(item["successes"] for item in families)
        total_episodes = sum(item["required_episodes"] for item in families)
        summary = {
            "protocol_version": 1,
            "mode": "controlled_physical_fixture",
            "autonomous_perception": False,
            "manifest_hash": manifest["manifest_hash"],
            "families": families,
            "total_successes": total_successes,
            "total_completed_episodes": sum(item["completed_episodes"] for item in families),
            "total_episodes": total_episodes,
            "overall_success_rate": (
                float(total_successes / total_episodes) if total_episodes else 0.0
            ),
            "all_thresholds_met": bool(
                all(item["threshold_met"] for item in families)
                and sum(item["completed_episodes"] for item in families) == total_episodes
            ),
            "config_hashes": manifest["config_hashes"],
        }
        _json_dump(CONTROLLED_DIR / "summary.json", summary)
        _print_summary(summary)
        return 0 if summary["all_thresholds_met"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
