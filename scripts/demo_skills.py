#!/usr/bin/env python3
"""Developer harness for autonomous geometric manipulation skills.

Two explicit modes are provided:

* ``controlled`` runs real MuJoCo contact-physics episodes in the isolated
  controlled integration fixture (exact fixture geometry, not autonomous
  perception). It is fast and useful for deterministic debugging.
* ``ros`` launches the complete simulation, local foundation-model perception,
  scene-understanding, motion and skill-server stack and executes one scripted
  episode through the public ``/skills/execute`` action. This mode is
  CPU-intensive and takes minutes because perception inference runs locally.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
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


def _result_summary(result: Any) -> dict[str, Any]:
    return {
        "outcome": result.outcome.value
        if hasattr(result.outcome, "value")
        else str(result.outcome),
        "success": bool(result.success),
        "message": str(result.message),
        "holding_state": (
            result.holding_state.get("state", "") if isinstance(result.holding_state, dict) else ""
        ),
        "stages_s": {
            str(key): round(float(value), 4)
            for key, value in sorted((result.stage_timings_s or {}).items())
        },
        "effects": result.effects,
    }


def _run_controlled_demo(demo: str, *, scenario: str, seed: int) -> dict[str, Any]:
    from skills_physics_fixture import FIXTURE_DISCLOSURE, start_controlled_episode

    from embodied_skills.context import CancelToken
    from embodied_skills.registry import SKILLS
    from embodied_skills.skill_base import SkillGuards

    if demo == "slip_stress":
        scenario = scenario or "basic_pick_place"
        seed = int(seed or 1011)
    else:
        defaults = {
            "pick_place_container": ("basic_pick_place", 1011),
            "relative_place": ("spatial_placement", 1060),
            "two_block_stack": ("stacking", 1050),
            "three_block_stack": ("stacking", 1050),
            "push_region": ("pushing", 1045),
            "motion_skills": ("basic_pick_place", 1011),
        }
        default_scenario, default_seed = defaults[demo]
        scenario = scenario or default_scenario
        seed = int(seed or default_seed)

    episode = start_controlled_episode(scenario, seed)
    steps: list[dict[str, Any]] = []

    def call(skill: str, params: dict[str, Any], timeout_s: float = 180.0) -> Any:
        outcome = SKILLS[skill].run(
            params,
            episode.context,
            guards=SkillGuards(),
            cancel=CancelToken(),
            timeout_s=timeout_s,
        )
        entry = {"skill": skill, "parameters": params, **_result_summary(outcome)}
        steps.append(entry)
        print(
            f"[{demo}] {skill}: outcome={entry['outcome']} success={entry['success']} "
            f"message={entry['message']}",
            flush=True,
        )
        return outcome

    def pick_cube(color: str) -> Any:
        object_id = episode.find_object_id(label="cube", color=color)
        if object_id is None:
            raise RuntimeError(f"cube color {color!r} not found in fixture scene")
        return call(
            "pick",
            {
                "target_object_id": object_id,
                "visual_verification": True,
                "close_max_effort_n": 2.0,
            },
        )

    objective_met = False
    if demo == "pick_place_container":
        cube = episode.find_object_id(label="cube", color="red")
        container = episode.find_object_id(label="container", color="blue")
        if cube is None or container is None:
            raise RuntimeError("fixture scene is missing red cube or blue container")
        picked = pick_cube("red")
        if picked.success:
            placed = call(
                "place",
                {
                    "held_object_id": cube,
                    "destination": {"kind": "container", "container_object_id": container},
                    "settle_time_s": 0.5,
                },
            )
            objective_met = bool(placed.success)
    elif demo == "relative_place":
        cube = episode.find_object_id(label="cube", color="red")
        reference = episode.find_object_id(label="cylinder", color="green")
        if cube is None or reference is None:
            raise RuntimeError("fixture scene is missing red cube or green cylinder")
        picked = pick_cube("red")
        if picked.success:
            placed = call(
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
            objective_met = bool(placed.success)
    elif demo in ("two_block_stack", "three_block_stack"):
        red = episode.find_object_id(label="cube", color="red")
        green = episode.find_object_id(label="cube", color="green")
        yellow = episode.find_object_id(label="cube", color="yellow")
        if red is None or green is None:
            raise RuntimeError("fixture scene is missing stacking cubes")
        picked = pick_cube("red")
        objective_met = False
        if picked.success:
            first = call(
                "stack",
                {"held_object_id": red, "support_object_id": green, "settle_time_s": 0.5},
            )
            objective_met = bool(first.success)
            if objective_met and demo == "three_block_stack":
                if yellow is None:
                    raise RuntimeError("fixture scene is missing third stacking cube")
                picked_third = pick_cube("yellow")
                objective_met = False
                if picked_third.success:
                    second = call(
                        "stack",
                        {"held_object_id": yellow, "support_object_id": red, "settle_time_s": 0.5},
                    )
                    objective_met = bool(second.success)
    elif demo == "push_region":
        cube = episode.find_object_id(label="cube", color="yellow")
        region = episode.find_region_id()
        if cube is None or region is None:
            raise RuntimeError("fixture scene is missing push cube or region")
        pushed = call("push", {"target_object_id": cube, "destination_object_id": region})
        objective_met = bool(pushed.success)
    elif demo == "motion_skills":
        moved = call("move_to_perception_pose", {})
        homed = call("move_home", {})
        retreated = call("retreat", {"distance_m": 0.03, "direction": "up"})
        objective_met = bool(moved.success and homed.success and retreated.success)
    elif demo == "slip_stress":
        cube = episode.find_object_id(label="cube", color="red")
        if cube is None:
            raise RuntimeError("fixture scene is missing red cube")
        slipped = call(
            "pick",
            {
                "target_object_id": cube,
                "visual_verification": True,
                "close_max_effort_n": 0.2,
            },
        )
        objective_met = slipped.outcome.value == "GRASP_SLIP" and not slipped.success
    else:
        raise ValueError(f"unsupported demo {demo!r}")

    safety = episode.transport.safety_state()
    return {
        "mode": "controlled_physical_fixture",
        "fixture_disclosure": FIXTURE_DISCLOSURE,
        "autonomous_perception": False,
        "demo": demo,
        "scenario": scenario,
        "seed": seed,
        "objective_met": bool(objective_met),
        "steps": steps,
        "safety": safety.as_dict(),
    }


def _launch_ros_stack(args: argparse.Namespace) -> tuple[subprocess.Popen[str], Any]:
    os.environ.setdefault("ROS_DOMAIN_ID", str(args.domain_id))
    log_path = Path(args.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w", encoding="utf-8")
    command = (
        "source scripts/env.sh && exec ros2 launch embodied_bringup skills.launch.py "
        f"scenario:={args.scenario} seed:={int(args.seed)} headless:=true viewer:=false "
        f"eval_mode:=false rtf:=1.0 camera_rate:=1.0 camera_width:=640 camera_height:=480 "
        f"resource_profile:=cpu_only debug_image:=false perception_timeout:=300.0 "
        f"scene_timeout:=300.0 observation_wait_timeout:=25.0 enable_trace:=true rviz:=false"
    )
    env = dict(os.environ)
    env["ROS_DOMAIN_ID"] = str(args.domain_id)
    process = subprocess.Popen(
        ["bash", "-lc", command],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    return process, log_handle


def _stop_process(process: subprocess.Popen[str], log_handle: Any) -> None:
    if process.poll() is None:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
    log_handle.close()


def _run_ros_demo(args: argparse.Namespace) -> dict[str, Any]:
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.node import Node

    from embodied_interfaces.action import ExecuteSkill, UpdateScene

    process, log_handle = _launch_ros_stack(args)
    rclpy.init()
    node = Node(f"demo_skills_client_{os.getpid()}")
    steps: list[dict[str, Any]] = []

    def spin_wait(predicate: Any, timeout_s: float, description: str) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            if predicate():
                return
            if process.poll() is not None:
                raise RuntimeError(f"ROS stack exited early ({process.returncode})")
        raise TimeoutError(f"timed out waiting for {description}")

    try:
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

        from embodied_interfaces.msg import SafetyStatus
        from embodied_interfaces.srv import ResetSafety

        scene_client = ActionClient(node, UpdateScene, "/scene/update")
        skill_client = ActionClient(node, ExecuteSkill, "/skills/execute")
        safety_state = {"state": "UNKNOWN", "estop": False}
        reset_safety_client = node.create_client(ResetSafety, "/safety/reset")

        def on_safety(message: Any) -> None:
            safety_state["state"] = str(message.state)
            safety_state["estop"] = bool(message.estop_engaged)

        node.create_subscription(
            SafetyStatus,
            "/safety/status",
            on_safety,
            QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        spin_wait(
            lambda: scene_client.server_is_ready() and skill_client.server_is_ready(),
            args.startup_timeout_s,
            "scene and skill action servers",
        )

        def recover_safety(reason: str) -> None:
            if not args.recover_safety:
                return
            for _ in range(5):
                spin_wait(lambda: True, 0.1, "safety sample")
            if safety_state["state"] == "NOMINAL" and not safety_state["estop"]:
                return
            if not reset_safety_client.wait_for_service(timeout_sec=2.0):
                print("[ros-demo] /safety/reset unavailable", flush=True)
                return
            request = ResetSafety.Request()
            request.reason = f"demo_skills operator recovery ({reason})"
            future = reset_safety_client.call_async(request)
            spin_wait(lambda: future.done(), 5.0, "safety reset response")
            print(
                f"[ros-demo] operator safety reset ({reason}): state before="
                f"{safety_state['state']}",
                flush=True,
            )
            time.sleep(0.5)

        scene_goal = UpdateScene.Goal()
        scene_goal.reason = "demo_skills_initial_inventory"
        scene_goal.force_refresh = True
        send_future = scene_client.send_goal_async(scene_goal)
        spin_wait(lambda: send_future.done(), 10.0, "scene update goal acceptance")
        handle = send_future.result()
        if handle is None or not handle.accepted:
            raise RuntimeError("scene update goal rejected")
        result_future = handle.get_result_async()
        spin_wait(lambda: result_future.done(), args.action_timeout_s, "initial scene update")
        scene_result = result_future.result().result
        if not scene_result.success:
            raise RuntimeError(
                f"initial scene update failed: {scene_result.failure_code} "
                f"{scene_result.error_message}"
            )
        recover_safety("post_initial_scene_update")
        graph = json.loads(scene_result.graph_json)
        semantic = [
            node_payload
            for node_payload in graph.get("objects", [])
            if node_payload.get("node_kind") == "semantic_object"
        ]

        def find_object(label: str, color: str | None = None) -> str:
            aliases = {str(label).lower().replace(" ", "_")}
            if aliases & {"cube", "cuboid"}:
                aliases |= {"rectangular_block", "block"}
            elif aliases & {"rectangular_block", "block"}:
                aliases |= {"rectangular_block", "block"}
            elif aliases & {"cylinder", "cup"}:
                aliases |= {"cylinder", "cup"}
            elif aliases & {"container", "tray", "bin"}:
                aliases |= {"container", "tray", "bin"}
            for item in semantic:
                item_label = str(item.get("label", "")).lower().replace(" ", "_")
                if item_label not in aliases:
                    continue
                if color is not None and str(item.get("color", "")).lower() != color.lower():
                    continue
                return str(item["object_id"])
            raise RuntimeError(f"object label={label!r} color={color!r} not found in live graph")

        region_ids = [
            str(item["object_id"])
            for item in graph.get("objects", [])
            if item.get("node_kind") == "visual_region"
        ]

        def execute_skill(
            skill: str,
            *,
            target: str = "",
            reference: str = "",
            relation: str = "",
            params: dict[str, Any] | None = None,
        ) -> Any:
            recover_safety(f"pre_{skill}")
            goal = ExecuteSkill.Goal()
            goal.skill_name = skill
            goal.target_object_id = target
            goal.reference_object_id = reference
            goal.placement_relation = relation
            goal.parameters_json = json.dumps(params or {})
            goal.timeout_s = float(args.action_timeout_s)
            goal.allow_scene_refresh = True
            send_future = skill_client.send_goal_async(goal)
            spin_wait(lambda: send_future.done(), 10.0, f"{skill} goal acceptance")
            skill_handle = send_future.result()
            if skill_handle is None or not skill_handle.accepted:
                raise RuntimeError(f"{skill} goal rejected")
            skill_result_future = skill_handle.get_result_async()
            spin_wait(
                lambda: skill_result_future.done(),
                args.action_timeout_s + 20.0,
                f"{skill} result",
            )
            message = skill_result_future.result().result
            recover_safety(f"post_{skill}")
            entry = {
                "skill": skill,
                "success": bool(message.success),
                "outcome": str(message.outcome),
                "message": str(message.message),
                "holding_state": json.loads(message.holding_state_json or "{}"),
                "effects": json.loads(message.effects_json or "{}"),
                "stage_timings_s": json.loads(message.stage_timings_json or "{}"),
            }
            steps.append(entry)
            print(
                f"[ros-demo] {skill}: outcome={entry['outcome']} success={entry['success']} "
                f"message={entry['message']}",
                flush=True,
            )
            return message

        objective_met = False
        if args.demo == "pick_place_container":
            cube = find_object("cube", "red")
            container = find_object("container")
            pick = execute_skill(
                "pick",
                target=cube,
                params={"target_object_id": cube, "visual_verification": False},
            )
            if pick.success:
                place = execute_skill(
                    "place",
                    target=cube,
                    reference=container,
                    relation="inside",
                    params={
                        "held_object_id": cube,
                        "destination": {
                            "kind": "container",
                            "container_object_id": container,
                        },
                        "settle_time_s": 0.5,
                    },
                )
                objective_met = bool(place.success)
        elif args.demo == "relative_place":
            cube = find_object("cube", "red")
            reference = find_object("cylinder", "green")
            pick = execute_skill(
                "pick",
                target=cube,
                params={"target_object_id": cube, "visual_verification": False},
            )
            if pick.success:
                place = execute_skill(
                    "place",
                    target=cube,
                    reference=reference,
                    relation="left_of",
                    params={
                        "held_object_id": cube,
                        "destination": {
                            "kind": "relative_object",
                            "reference_object_id": reference,
                            "relation": "left_of",
                        },
                        "settle_time_s": 0.5,
                    },
                )
                objective_met = bool(place.success)
        elif args.demo == "push_region":
            cube = find_object("cube", "yellow")
            if not region_ids:
                raise RuntimeError("no visual region observed in live scene")
            pushed = execute_skill(
                "push",
                target=cube,
                reference=region_ids[0],
                relation="inside",
                params={"target_object_id": cube, "destination_object_id": region_ids[0]},
            )
            objective_met = bool(pushed.success)
        elif args.demo == "two_block_stack":
            red = find_object("cube", "red")
            green = find_object("cube", "green")
            pick = execute_skill(
                "pick",
                target=red,
                params={"target_object_id": red, "visual_verification": False},
            )
            if pick.success:
                stacked = execute_skill(
                    "stack",
                    target=red,
                    reference=green,
                    relation="on_top_of",
                    params={
                        "held_object_id": red,
                        "support_object_id": green,
                        "settle_time_s": 0.5,
                    },
                )
                objective_met = bool(stacked.success)
        elif args.demo == "motion_skills":
            moved = execute_skill("move_to_perception_pose")
            homed = execute_skill("move_home")
            objective_met = bool(moved.success and homed.success)
        elif args.demo == "slip_stress":
            cube = find_object("cube", "red")
            slipped = execute_skill(
                "pick",
                target=cube,
                params={
                    "target_object_id": cube,
                    "visual_verification": True,
                    "close_max_effort_n": 0.2,
                },
            )
            objective_met = str(slipped.outcome) == "GRASP_SLIP" and not slipped.success
        else:
            raise ValueError(f"unsupported ROS demo {args.demo!r}")
        return {
            "mode": "live_ros",
            "demo": args.demo,
            "scenario": args.scenario,
            "seed": int(args.seed),
            "objective_met": bool(objective_met),
            "steps": steps,
            "log_path": str(args.log_path),
        }
    finally:
        try:
            node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if rclpy.ok():
            rclpy.shutdown()
        _stop_process(process, log_handle)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controlled", "ros"), default="controlled")
    parser.add_argument(
        "--demo",
        choices=(
            "pick_place_container",
            "relative_place",
            "two_block_stack",
            "three_block_stack",
            "push_region",
            "motion_skills",
            "slip_stress",
        ),
        default="pick_place_container",
    )
    parser.add_argument("--scenario", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="", help="optional JSON summary path")
    parser.add_argument("--domain-id", type=int, default=88)
    parser.add_argument(
        "--log-path", default=str(REPO_ROOT / "artifacts/manipulation_skills/demo_skill_stack.log")
    )
    parser.add_argument("--startup-timeout-s", type=float, default=120.0)
    parser.add_argument("--action-timeout-s", type=float, default=420.0)
    parser.add_argument(
        "--recover-safety",
        action="store_true",
        help=(
            "as a validation operator, explicitly call /safety/reset when the "
            "independent monitor latches ESTOP after long CPU inference; never "
            "enabled automatically by skill nodes"
        ),
    )
    args = parser.parse_args(argv)
    if args.mode == "controlled":
        payload = _run_controlled_demo(
            args.demo,
            scenario=args.scenario or "",
            seed=int(args.seed or 0),
        )
    else:
        if not args.scenario:
            args.scenario = "basic_pick_place"
        if int(args.seed or 0) <= 0:
            args.seed = 1011
        payload = _run_ros_demo(args)
    if args.output:
        path = Path(args.output)
        if not path.is_absolute():
            path = REPO_ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"demo={payload['demo']} mode={payload['mode']} objective_met={payload['objective_met']}")
    return 0 if payload["objective_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
