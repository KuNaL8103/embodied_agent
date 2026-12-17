#!/usr/bin/env python3
"""Generate genuine motion-planning demonstrations and feature-based public media.

Raw evidence is written under the gitignored artifacts/motion_planning/demos tree.
Controlled obstacle/carrying fixtures are explicitly disclosed as non-perception
fixtures; the simulator remains the sole live actuator owner.
"""
# ruff: noqa: E402

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
REPO_ROOT = Path(__file__).resolve().parents[1]
for relative in (
    "src/embodied_motion",
    "src/embodied_sim",
    "scripts/validation",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

import motion_planning_validation as mpv  # noqa: E402
import numpy as np  # noqa: E402
import transport_fixture  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from embodied_motion.cartesian_path import plan_cartesian_path  # noqa: E402
from embodied_motion.configuration import load_motion_config  # noqa: E402
from embodied_motion.direct_interpolation import DirectInterpolationPlanner  # noqa: E402
from embodied_motion.ik_solver import IkSolver  # noqa: E402
from embodied_motion.kinematics import RobotKinematics  # noqa: E402
from embodied_motion.planning_scene import PlanningScene  # noqa: E402
from embodied_motion.planning_types import ExecutionStatus  # noqa: E402
from embodied_motion.trajectory_executor import TrajectoryExecutor  # noqa: E402
from embodied_motion.trajectory_timing import TrajectoryTimer  # noqa: E402
from embodied_sim.configuration import load_robot_config  # noqa: E402

ROBOT_CFG = load_robot_config(REPO_ROOT / "config")
MOTION_CFG = load_motion_config(REPO_ROOT / "config")
HOME = np.asarray(ROBOT_CFG.home_arm_qpos, dtype=float)
ARTIFACT_DIR = REPO_ROOT / "artifacts/motion_planning/demos"
MEDIA_DIR = REPO_ROOT / "docs/media"
KINEMATICS = RobotKinematics(ROBOT_CFG)


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text)
    draw.rectangle([bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2], fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 255))


def _save_gif(frames: list[Image.Image], path: Path, durations_ms: list[int]) -> None:
    if len(frames) < 2:
        raise RuntimeError(f"need at least two frames to create GIF {path}")
    converted = [frame.convert("P", palette=Image.ADAPTIVE, colors=128) for frame in frames]
    converted[0].save(
        path,
        save_all=True,
        append_images=converted[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    if path.stat().st_size > 3 * 1024 * 1024:
        step = max(1, len(converted) // 10)
        reduced = []
        for frame in frames[::step]:
            width, height = frame.size
            reduced.append(
                frame.resize(
                    (int(width * 0.75), int(height * 0.75)), Image.Resampling.LANCZOS
                ).convert("P", palette=Image.ADAPTIVE, colors=96)
            )
        reduced[0].save(
            path,
            save_all=True,
            append_images=reduced[1:],
            duration=durations_ms[::step],
            loop=0,
            optimize=True,
        )


def _image_subscription(session: Any, frames: list[dict[str, Any]], active: dict[str, bool]) -> Any:
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image

    qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=5,
        reliability=ReliabilityPolicy.BEST_EFFORT,
    )
    lock = threading.Lock()

    def on_image(msg: Any) -> None:
        if not active.get("capturing", False):
            return
        try:
            rgb = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, 3)
        except Exception:  # noqa: BLE001
            return
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        with lock:
            frames.append({"stamp_sim_s": stamp, "rgb": rgb.copy()})

    return session.node.create_subscription(Image, "/camera/color/image_raw", on_image, qos)


def demo_ik_reach() -> dict[str, Any]:
    target_q = HOME + np.array([0.18, -0.10, 0.06, 0.10, -0.06, 0.08, 0.05])
    target_pose = KINEMATICS.forward_kinematics(target_q)
    seed = np.clip(
        target_q + np.array([0.12, -0.08, 0.05, -0.07, 0.04, -0.05, 0.03]),
        np.asarray(ROBOT_CFG.joint_position_limits)[:, 0] + 0.01,
        np.asarray(ROBOT_CFG.joint_position_limits)[:, 1] - 0.01,
    )
    scene = PlanningScene(ROBOT_CFG, MOTION_CFG)
    checker = scene.create_checker_from_snapshot(scene.snapshot())
    solver = IkSolver(KINEMATICS, MOTION_CFG)
    result = solver.solve(
        target_pose,
        seed,
        checker=checker,
        number_of_restarts=MOTION_CFG.ik.number_of_restarts,
        timeout_s=MOTION_CFG.ik.timeout_s,
    )
    assert result.success and result.solution is not None
    recovered = KINEMATICS.forward_kinematics(result.solution)
    position_error, orientation_error = KINEMATICS.pose_error(recovered, target_pose)
    payload = {
        "demonstration": "forward_and_inverse_kinematics",
        "target_tcp_pose": target_pose.to_dict(),
        "seed_joint_positions": [float(v) for v in seed],
        "result": result.as_dict(),
        "independent_fk_position_error_m": float(position_error),
        "independent_fk_orientation_error_rad": float(orientation_error),
        "within_frozen_tolerances": bool(
            position_error <= MOTION_CFG.ik.position_tolerance_m
            and orientation_error <= MOTION_CFG.ik.orientation_tolerance_rad
        ),
        "note": "Reachable target generated by forward kinematics from a known valid "
        "joint configuration; solved with Mink + independent FK verification.",
    }
    _json_dump(ARTIFACT_DIR / "ik_reach.json", payload)
    return payload


def demo_cartesian_approach() -> dict[str, Any]:
    manifest_a, manifest_b = mpv._verify_frozen_manifest()
    mpv._annotate_scenarios(manifest_a, manifest_b)
    mpv._prepare_runtime_config(manifest_a, manifest_b)
    session = mpv.ValidationRosSession(ARTIFACT_DIR / "cartesian_sim_node.log")
    executor = None
    try:
        session.launch_sim(
            scenario="motion_val_free",
            seed=1010,
            config_dir=mpv.RUNTIME_CONFIG_DIR / "config",
            camera_rate=0.0,
        )
        reset_response = session.reset_scenario("motion_val_free", 1010, eval_mode=False)
        reset_generation = mpv._parse_reset_generation(reset_response.message) or 0
        session.wait_nominal_home()
        session.wait_fresh_state()
        time.sleep(0.12)
        start_q = session.current_arm_positions()
        scene = PlanningScene(ROBOT_CFG, MOTION_CFG)
        scene.update_reset_generation(reset_generation)
        scene.update_robot_state(start_q, gripper_width_m=0.08)
        snapshot = scene.snapshot()
        checker = scene.create_checker_from_snapshot(snapshot)
        kinematics = RobotKinematics(ROBOT_CFG)
        solver = IkSolver(kinematics, MOTION_CFG)
        start_pose = kinematics.forward_kinematics(start_q)
        approach_target_q = start_q + np.array([0.10, -0.05, 0.03, 0.04, -0.02, 0.03, 0.02])
        approach_pose = kinematics.forward_kinematics(approach_target_q)
        approach = plan_cartesian_path(
            scene, kinematics, solver, start_q, approach_pose, timeout_s=6.0
        )
        timer = TrajectoryTimer(ROBOT_CFG, MOTION_CFG)
        approach_timing = None
        approach_execution = None
        executor = TrajectoryExecutor(config_dir=REPO_ROOT / "config", node=session.node)
        assert executor.wait_for_server(5.0)
        if approach.success:
            approach_timing = timer.time_parameterize(
                approach.as_geometric_path(),
                checker=checker,
                scene_version=0,
                gripper_width_m=0.08,
            )
            if approach_timing.success and approach_timing.trajectory is not None:
                approach_execution = executor.execute(
                    approach_timing.trajectory,
                    checker=checker,
                    expected_scene_version=0,
                    expected_reset_generation=reset_generation,
                    gripper_width_m=0.08,
                )
        retreat = None
        retreat_timing = None
        retreat_execution = None
        if (
            approach_execution is not None
            and approach_execution.outcome is ExecutionStatus.SUCCEEDED
        ):
            session.wait_fresh_state()
            time.sleep(0.05)
            current_q = session.current_arm_positions()
            # Small joint-space settle offset is within start tolerance; use the
            # achieved arm state as the next Cartesian start via FK.
            retreat_scene = PlanningScene(ROBOT_CFG, MOTION_CFG)
            retreat_scene.update_reset_generation(reset_generation)
            retreat_scene.update_robot_state(current_q, gripper_width_m=0.08)
            retreat_checker = retreat_scene.create_checker_from_snapshot(retreat_scene.snapshot())
            retreat_target = start_pose
            retreat = plan_cartesian_path(
                retreat_scene,
                kinematics,
                solver,
                current_q,
                retreat_target,
                timeout_s=6.0,
            )
            if retreat.success:
                retreat_timing = timer.time_parameterize(
                    retreat.as_geometric_path(),
                    checker=retreat_checker,
                    scene_version=0,
                    gripper_width_m=0.08,
                )
                if retreat_timing.success and retreat_timing.trajectory is not None:
                    retreat_execution = executor.execute(
                        retreat_timing.trajectory,
                        checker=retreat_checker,
                        expected_scene_version=0,
                        expected_reset_generation=reset_generation,
                        gripper_width_m=0.08,
                    )
        payload = {
            "demonstration": "collision_aware_cartesian_approach_and_retreat",
            "approach": {
                "plan": approach.as_dict(),
                "timing": approach_timing.as_dict() if approach_timing else None,
                "execution": approach_execution.as_dict() if approach_execution else None,
            },
            "retreat": {
                "plan": retreat.as_dict() if retreat else None,
                "timing": retreat_timing.as_dict() if retreat_timing else None,
                "execution": retreat_execution.as_dict() if retreat_execution else None,
            },
            "success": bool(
                approach_execution is not None
                and approach_execution.outcome is ExecutionStatus.SUCCEEDED
                and retreat_execution is not None
                and retreat_execution.outcome is ExecutionStatus.SUCCEEDED
            ),
            "note": "Straight-line Cartesian TCP approach/retreat generated with sequential "
            "Mink IK, joint continuity checks, collision validation, TOPPRA timing, and real "
            "ROS controller execution.",
        }
    finally:
        if executor is not None:
            executor.close()
        session.stop()
    _json_dump(ARTIFACT_DIR / "cartesian_approach.json", payload)
    return payload


def demo_collision_aware_motion() -> tuple[
    dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]
]:
    manifest_a, manifest_b = mpv._verify_frozen_manifest()
    mpv._annotate_scenarios(manifest_a, manifest_b)
    mpv._prepare_runtime_config(manifest_a, manifest_b)
    planning_b = mpv._json_load(mpv.RESULTS_DIR / "planning_b.json")
    planning_by_id = {record["case_id"]: record for record in planning_b["records"]}
    candidates = [
        case
        for case in manifest_b["cases"]
        if planning_by_id.get(case["case_id"], {}).get("plan_success")
        and planning_by_id[case["case_id"]].get("timing_success")
        and planning_by_id[case["case_id"]].get("waypoint_count", 2) >= 3
        and case["obstacle"]["size_m"][2] >= 0.20
    ]
    if not candidates:
        candidates = [
            case
            for case in manifest_b["cases"]
            if planning_by_id.get(case["case_id"], {}).get("plan_success")
        ]
    case = candidates[0]
    record = planning_by_id[case["case_id"]]
    obstacle_spec = case["obstacle"]
    obstacle = mpv._obstacle_object(case)
    scene = PlanningScene(ROBOT_CFG, MOTION_CFG, initial_objects=[obstacle])
    start_q = np.asarray(case["start_configuration"], dtype=float)
    frozen_path = [np.asarray(row, dtype=float) for row in record["geometric_path"]]
    timer = TrajectoryTimer(ROBOT_CFG, MOTION_CFG)
    session = mpv.ValidationRosSession(ARTIFACT_DIR / "collision_aware_sim_node.log")
    executor = None
    frames: list[dict[str, Any]] = []
    feedback_samples: list[dict[str, Any]] = []
    camera_active = {"capturing": False}
    camera_sub = None
    payload: dict[str, Any] = {"demonstration": "collision_aware_planned_execution"}
    try:
        session.launch_sim(
            scenario=case["scenario_name"],
            seed=int(case["seed"]),
            config_dir=mpv.RUNTIME_CONFIG_DIR / "config",
            camera_rate=4.0,
            camera_width=320,
            camera_height=240,
        )
        session.reset_scenario(case["scenario_name"], int(case["seed"]), eval_mode=False)
        session.wait_nominal_home()
        session.wait_fresh_state()
        time.sleep(0.12)
        reset_generation = int(
            float(session.latest_diagnostics().get("simulation", {}).get("reset_generation", "0"))
        )
        checker = mpv._make_checker_scene(scene, scene.version, reset_generation)
        setup_timing = timer.time_parameterize(
            [HOME, start_q], checker=checker, scene_version=scene.version
        )
        assert setup_timing.success and setup_timing.trajectory is not None
        executor = TrajectoryExecutor(config_dir=REPO_ROOT / "config", node=session.node)
        assert executor.wait_for_server(5.0)
        setup_exec = executor.execute(
            setup_timing.trajectory,
            checker=checker,
            expected_scene_version=scene.version,
            expected_reset_generation=reset_generation,
        )
        assert setup_exec.outcome is ExecutionStatus.SUCCEEDED, setup_exec.message
        session.wait_fresh_state()
        time.sleep(0.1)
        planned_timing = timer.time_parameterize(
            frozen_path,
            checker=mpv._make_checker_scene(scene, scene.version, reset_generation),
            scene_version=scene.version,
        )
        assert planned_timing.success and planned_timing.trajectory is not None
        # Enable camera capture just before planned execution; wait one frame interval.
        camera_sub = _image_subscription(session, frames, camera_active)
        time.sleep(0.3)
        camera_active["capturing"] = True
        result = executor.execute(
            planned_timing.trajectory,
            checker=mpv._make_checker_scene(scene, scene.version, reset_generation),
            expected_scene_version=scene.version,
            expected_reset_generation=reset_generation,
        )
        time.sleep(0.25)
        camera_active["capturing"] = False
        feedback_samples = executor.last_feedback_samples
        diagnostics = session.latest_diagnostics()
        safety = session.latest_safety()
        payload.update(
            {
                "case_id": case["case_id"],
                "seed": int(case["seed"]),
                "fixture_disclosure": "Explicit controlled obstacle fixture matching the isolated "
                "planning scene; not perception-derived geometry.",
                "obstacle": obstacle_spec,
                "setup_execution": setup_exec.as_dict(),
                "planned_geometric_path": [
                    [float(v) for v in waypoint] for waypoint in frozen_path
                ],
                "timing": planned_timing.as_dict(),
                "execution": result.as_dict(),
                "feedback_sample_count": len(feedback_samples),
                "feedback_samples": feedback_samples,
                "safety_state": str(safety.state) if safety else None,
                "contact_faults": diagnostics.get("safety", {}).get("contact_faults"),
                "frame_count": len(frames),
                "frame_stamps_sim_s": [float(frame["stamp_sim_s"]) for frame in frames],
                "success": bool(
                    result.outcome is ExecutionStatus.SUCCEEDED
                    and safety is not None
                    and str(safety.state) == "NOMINAL"
                ),
            }
        )
        local_handles = []
        for frame in frames:
            image = Image.fromarray(frame["rgb"])
            draw = ImageDraw.Draw(image)
            _draw_label(
                draw,
                (5, 5),
                f"RRT-Connect planned motion | obstacle fixture {case['case_id']} | "
                f"t={frame['stamp_sim_s']:.2f}s",
            )
            local_handles.append((image, frame["stamp_sim_s"]))
        if local_handles:
            _save_gif(
                [item[0] for item in local_handles],
                MEDIA_DIR / "collision_aware_motion.gif",
                [100] * len(local_handles),
            )
            payload["media_path"] = "docs/media/collision_aware_motion.gif"
    finally:
        if camera_sub is not None:
            try:
                session.node.destroy_subscription(camera_sub)
            except Exception:  # noqa: BLE001
                pass
        if executor is not None:
            executor.close()
        session.stop()
    _json_dump(ARTIFACT_DIR / "collision_aware_motion.json", payload)
    return payload, frames, feedback_samples


def demo_carried_transport() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    runtime_config = transport_fixture.prepare_transport_runtime_config()
    session = mpv.ValidationRosSession(ARTIFACT_DIR / "carried_transport_sim_node.log")
    try:
        session.launch_sim(
            scenario=transport_fixture.TRANSPORT_SCENARIO_NAME,
            seed=transport_fixture.TRANSPORT_SEED,
            config_dir=runtime_config,
            camera_rate=4.0,
            camera_width=320,
            camera_height=240,
            eval_mode=True,
        )
        evidence, frames = transport_fixture.run_transport_episode(
            session, record_frames=True, camera_view="carried_transport"
        )
    finally:
        session.stop()
    handles = []
    for frame in frames:
        image = Image.fromarray(frame["rgb"])
        draw = ImageDraw.Draw(image)
        _draw_label(
            draw,
            (5, 5),
            "Controlled grasp + carried-object transport around obstacle "
            f"(fixture; t={frame['stamp_sim_s']:.2f}s)",
        )
        handles.append(image)
    if len(handles) >= 2:
        _save_gif(handles, MEDIA_DIR / "carried_object_clearance.gif", [120] * len(handles))
        evidence["media_path"] = "docs/media/carried_object_clearance.gif"
    _json_dump(ARTIFACT_DIR / "carried_object_transport.json", evidence)
    return evidence, frames


def demo_safety_monitor_estop() -> dict[str, Any]:
    session = mpv.ValidationRosSession(ARTIFACT_DIR / "safety_monitor_demo_sim_node.log")
    executor = None
    publisher = None
    camera_sub = None
    frames: list[dict[str, Any]] = []
    camera_active = {"capturing": False}
    payload: dict[str, Any] = {
        "demonstration": "independent_safety_monitor_interrupting_planned_motion",
        "fixture_disclosure": "Controlled ROS integration fixture; the safety monitor "
        "observes a separate synthetic joint-state stream so a limit violation can be "
        "injected without modifying live simulation state. Not hardware safety certification.",
    }
    try:
        session.launch_sim(
            scenario="basic_pick_place",
            seed=1001,
            config_dir=REPO_ROOT / "config",
            camera_rate=5.0,
            camera_width=320,
            camera_height=240,
            eval_mode=False,
        )
        session.launch_safety_monitor(
            {"joint_states_topic": "/test_joint_states"},
            log_path=ARTIFACT_DIR / "safety_monitor_demo_node.log",
        )
        publisher = mpv._ValidationSyntheticJointPublisher(session, "/test_joint_states")
        publisher.start()
        session.wait_until(
            lambda: (
                session.latest_monitor_status() is not None
                and str(session.latest_monitor_status().state) == "NOMINAL"
            ),
            10.0,
            "monitor nominal status",
        )
        reset_response = session.reset_scenario("basic_pick_place", 1001, eval_mode=False)
        reset_generation = mpv._parse_reset_generation(reset_response.message) or 0
        session.wait_nominal_home()
        session.wait_fresh_state()
        time.sleep(0.15)
        start_q = session.current_arm_positions()
        goal_q = start_q + np.array([-1.8, 0.5, 1.0, 0.6, 0.3, 0.4, 0.6])
        scene = PlanningScene(ROBOT_CFG, MOTION_CFG)
        scene.update_reset_generation(reset_generation)
        scene.update_robot_state(start_q, gripper_width_m=0.08)
        snapshot = scene.snapshot()
        checker = scene.create_checker_from_snapshot(snapshot)
        kinematics = RobotKinematics(ROBOT_CFG)
        solver = IkSolver(kinematics, MOTION_CFG)
        planner = DirectInterpolationPlanner(ROBOT_CFG, MOTION_CFG, kinematics, solver)
        planning = planner.plan(
            start_q,
            goal_configuration=goal_q,
            timeout_s=5.0,
            scene=scene,
            snapshot=snapshot,
            checker=checker,
        )
        assert planning.success, f"safety demo setup planning failed: {planning.message}"
        timer = TrajectoryTimer(ROBOT_CFG, MOTION_CFG)
        timing = timer.time_parameterize(
            planning.geometric_path,
            checker=checker,
            scene_version=snapshot.version,
            gripper_width_m=0.08,
        )
        assert timing.success and timing.trajectory is not None, timing.message
        executor = TrajectoryExecutor(config_dir=REPO_ROOT / "config", node=session.node)
        assert executor.wait_for_server(5.0)
        camera_sub = _image_subscription(session, frames, camera_active)
        camera_active["capturing"] = True
        session.wait_until(lambda: len(frames) >= 1, 8.0, "initial safety demo frame")
        result_holder: dict[str, Any] = {}

        def run_execute() -> None:
            result_holder["result"] = executor.execute(
                timing.trajectory,
                checker=checker,
                expected_scene_version=snapshot.version,
                expected_reset_generation=reset_generation,
                gripper_width_m=0.08,
            )

        worker = threading.Thread(target=run_execute)
        worker.start()
        session.wait_until(
            lambda: len(executor.last_feedback_samples) >= 1,
            5.0,
            "safety demo motion feedback",
        )
        # Let the robot visibly execute the planned motion before fault injection.
        time.sleep(1.0)
        nominal_diag = dict(session.latest["monitor_diagnostics"].get("safety_monitor", {}))
        injection_wall = time.monotonic()
        publisher.inject_limit_violation()
        worker.join(timeout=10.0)
        injection_to_result = time.monotonic() - injection_wall
        session.wait_until(
            lambda: (
                session.latest_safety() is not None
                and str(session.latest_safety().state) == "ESTOP"
            ),
            3.0,
            "safety demo simulator ESTOP",
        )
        injection_to_sim_estop = time.monotonic() - injection_wall
        time.sleep(0.45)
        camera_active["capturing"] = False
        execution = result_holder.get("result")
        monitor_status = session.latest_monitor_status()
        monitor_diag = dict(session.latest["monitor_diagnostics"].get("safety_monitor", {}))
        payload.update(
            {
                "planned_path_waypoint_count": int(planning.waypoint_count),
                "planned_trajectory_duration_s": float(timing.duration_s),
                "goal_joint_positions": [float(v) for v in goal_q],
                "execution_outcome": execution.outcome.value if execution else None,
                "execution_result": execution.as_dict() if execution else None,
                "injection_to_executor_result_wall_s": float(injection_to_result),
                "injection_to_sim_estop_wall_s": float(injection_to_sim_estop),
                "monitor_status_state": str(monitor_status.state) if monitor_status else None,
                "monitor_status_message": str(monitor_status.message) if monitor_status else None,
                "monitor_detection_to_request_wall_s": monitor_diag.get(
                    "last_detection_to_request_s"
                ),
                "monitor_estop_response_latency_s": monitor_diag.get(
                    "last_estop_response_latency_s"
                ),
                "monitor_estop_requests_sent": monitor_diag.get("estop_requests_sent"),
                "monitor_estop_responses_ok": monitor_diag.get("estop_responses_ok"),
                "monitor_nominal_estop_requests_before_injection": int(
                    float(nominal_diag.get("estop_requests_sent", 0.0) or 0.0)
                ),
                "frame_count": len(frames),
                "frame_stamps_sim_s": [float(frame["stamp_sim_s"]) for frame in frames],
                "success": bool(
                    execution is not None
                    and execution.outcome.value == "ESTOPPED"
                    and session.latest_safety() is not None
                    and str(session.latest_safety().state) == "ESTOP"
                ),
            }
        )
        image_handles = []
        for frame in frames:
            image = Image.fromarray(frame["rgb"])
            draw = ImageDraw.Draw(image)
            _draw_label(
                draw,
                (5, 5),
                "Independent monitor: injected joint-limit fault -> simulator ESTOP "
                f"(fixture, t={frame['stamp_sim_s']:.2f}s)",
            )
            image_handles.append(image)
        if len(image_handles) >= 2:
            _save_gif(
                image_handles,
                MEDIA_DIR / "safety_monitor_estop.gif",
                [160] * len(image_handles),
            )
            payload["media_path"] = "docs/media/safety_monitor_estop.gif"
        publisher.clear_fault()
        time.sleep(0.2)
        reset_safety_response = session.reset_safety("safety demonstration cleanup")
        payload["explicit_reset_after_demo_success"] = bool(reset_safety_response.success)
    finally:
        if camera_sub is not None:
            try:
                session.node.destroy_subscription(camera_sub)
            except Exception:  # noqa: BLE001
                pass
        if executor is not None:
            executor.close()
        if publisher is not None:
            publisher.stop()
        session.stop()
    _json_dump(ARTIFACT_DIR / "safety_monitor_estop.json", payload)
    return payload


def demo_planner_comparison() -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest_a, manifest_b = mpv._verify_frozen_manifest()
    planning_b = mpv._json_load(mpv.RESULTS_DIR / "planning_b.json")
    planning_c = mpv._json_load(mpv.RESULTS_DIR / "planning_c.json")
    by_id = {record["case_id"]: record for record in planning_b["records"]}
    paired = [
        item
        for item in planning_c["paired_cases"]
        if item["rrt_success"] and not item["direct_success"]
    ]
    # Pick a case with a clear multi-waypoint RRT detour.
    case = None
    record = None
    for candidate in manifest_b["cases"]:
        candidate_record = by_id.get(candidate["case_id"])
        if (
            candidate_record
            and candidate_record.get("plan_success")
            and candidate_record.get("timing_success")
            and candidate_record.get("waypoint_count", 2) >= 3
        ):
            if any(item["case_id"] == candidate["case_id"] for item in paired):
                case = candidate
                record = candidate_record
                break
    if case is None or record is None:
        case = manifest_b["cases"][0]
        record = by_id[case["case_id"]]
    start = np.asarray(case["start_configuration"], dtype=float)
    goal = np.asarray(case["goal_configuration"], dtype=float)
    direct_points = [
        KINEMATICS.forward_kinematics(start + alpha * (goal - start)).position
        for alpha in np.linspace(0.0, 1.0, 41)
    ]
    rrt_path = [np.asarray(row, dtype=float) for row in record["geometric_path"]]
    rrt_points = []
    for index in range(len(rrt_path) - 1):
        for alpha in np.linspace(0.0, 1.0, 21, endpoint=False):
            rrt_points.append(
                KINEMATICS.forward_kinematics(
                    rrt_path[index] + alpha * (rrt_path[index + 1] - rrt_path[index])
                ).position
            )
    rrt_points.append(KINEMATICS.forward_kinematics(rrt_path[-1]).position)
    obstacle = case["obstacle"]
    center = np.asarray(obstacle["position_m"], dtype=float)
    size = np.asarray(obstacle["size_m"], dtype=float)
    half = size / 2.0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    direct_array = np.asarray(direct_points)
    rrt_array = np.asarray(rrt_points)
    # XY view
    axes[0].plot(
        direct_array[:, 0], direct_array[:, 1], "r--", label="Direct interpolation (rejected)"
    )
    axes[0].plot(rrt_array[:, 0], rrt_array[:, 1], "b-", label="OMPL RRT-Connect (valid)")
    rect = plt.Rectangle(
        (center[0] - half[0], center[1] - half[1]),
        size[0],
        size[1],
        color="saddlebrown",
        alpha=0.65,
        label="Controlled obstacle fixture",
    )
    axes[0].add_patch(rect)
    axes[0].scatter(
        [direct_array[0, 0]], [direct_array[0, 1]], c="green", marker="o", label="Start TCP"
    )
    axes[0].scatter(
        [direct_array[-1, 0]], [direct_array[-1, 1]], c="purple", marker="s", label="Goal TCP"
    )
    axes[0].set_xlabel("world x (m)")
    axes[0].set_ylabel("world y (m)")
    axes[0].set_title(f"{case['case_id']} TCP path (top view)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[0].axis("equal")
    # XZ view
    axes[1].plot(
        direct_array[:, 0], direct_array[:, 2], "r--", label="Direct interpolation (rejected)"
    )
    axes[1].plot(rrt_array[:, 0], rrt_array[:, 2], "b-", label="OMPL RRT-Connect (valid)")
    z_rect = plt.Rectangle(
        (center[0] - half[0], center[2] - half[2]),
        size[0],
        size[2],
        color="saddlebrown",
        alpha=0.65,
    )
    axes[1].add_patch(z_rect)
    axes[1].set_xlabel("world x (m)")
    axes[1].set_ylabel("world z (m)")
    axes[1].set_title(f"TCP path side view | RRT clear {record['min_sampled_clearance_m']:.3f} m")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.suptitle(
        "Direct interpolation vs OMPL RRT-Connect on identical frozen validation case "
        f"(planning {record['planning_time_s']:.3f} s, {record['waypoint_count']} waypoints)",
        fontsize=10,
    )
    fig.tight_layout()
    output = MEDIA_DIR / "motion_planner_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    plt.close(fig)
    payload = {
        "demonstration": "direct_interpolation_vs_rrt_connect_comparison",
        "case_id": case["case_id"],
        "seed": int(case["seed"]),
        "obstacle": obstacle,
        "direct_interpolation_path_tcp_m": [[float(v) for v in p] for p in direct_array],
        "rrt_tcp_path_m": [[float(v) for v in p] for p in rrt_array],
        "rrt_waypoint_count": int(record["waypoint_count"]),
        "rrt_min_sampled_clearance_m": float(record["min_sampled_clearance_m"]),
        "rrt_planning_time_s": float(record["planning_time_s"]),
        "media_path": "docs/media/motion_planner_comparison.png",
        "fixture_disclosure": "Explicit controlled obstacle fixture; not perception-derived.",
    }
    _json_dump(ARTIFACT_DIR / "planner_comparison.json", payload)
    return payload


def demo_trajectory_tracking(
    feedback_samples: list[dict[str, Any]], motion_payload: dict[str, Any]
) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = [s for s in feedback_samples if s.get("sim_time_s") is not None]
    if not samples:
        samples = feedback_samples
    if not samples:
        raise RuntimeError("no feedback samples available for trajectory tracking plot")
    times = np.asarray(
        [float(sample["sim_time_s"]) for sample in samples],
        dtype=float,
    )
    times = times - times[0]
    desired = np.asarray([sample["desired_positions"] for sample in samples], dtype=float)
    actual = np.asarray([sample["actual_positions"] for sample in samples], dtype=float)
    error = actual - desired
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True)
    for joint in range(7):
        axis = axes[joint // 4, joint % 4]
        axis.plot(times, desired[:, joint], "b-", label="desired")
        axis.plot(times, actual[:, joint], "r--", label="actual")
        axis.set_title(f"panda_joint{joint + 1}", fontsize=9)
        axis.grid(True, alpha=0.3)
        if joint in (0, 4):
            axis.set_ylabel("rad")
        if joint >= 4:
            axis.set_xlabel("simulation time (s)")
    error_axis = axes[1, 3]
    error_axis.plot(times, np.max(np.abs(error), axis=1), "k-", label="max |error|")
    error_axis.set_title("max tracking |error|", fontsize=9)
    error_axis.set_xlabel("simulation time (s)")
    error_axis.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=7, loc="best")
    metrics = motion_payload.get("execution", {}).get("metrics", {})
    fig.suptitle(
        "Real ROS trajectory execution tracking "
        f"({motion_payload.get('case_id')}, RMSE {metrics.get('tracking_rmse_rad', 0.0):.4f} rad, "
        f"max error {metrics.get('max_tracking_error_rad', 0.0):.4f} rad)",
        fontsize=10,
    )
    fig.tight_layout()
    output = MEDIA_DIR / "trajectory_tracking.png"
    fig.savefig(output, dpi=130)
    plt.close(fig)
    payload = {
        "demonstration": "planned_trajectory_ros_execution_tracking",
        "case_id": motion_payload.get("case_id"),
        "feedback_sample_count": len(samples),
        "metrics": metrics,
        "max_abs_tracking_error_rad_from_samples": float(np.max(np.abs(error))),
        "media_path": "docs/media/trajectory_tracking.png",
        "note": "Desired vs actual joint feedback captured during genuine ROS action execution "
        "of a collision-validated planned trajectory.",
    }
    _json_dump(ARTIFACT_DIR / "trajectory_tracking.json", payload)
    return payload


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    ik_payload = demo_ik_reach()
    summary["ik"] = ik_payload["within_frozen_tolerances"]
    cart_payload = demo_cartesian_approach()
    summary["cartesian"] = cart_payload["success"]
    motion_payload, _frames, feedback = demo_collision_aware_motion()
    summary["collision_aware_motion"] = motion_payload.get("success")
    summary["trajectory_tracking"] = demo_trajectory_tracking(feedback, motion_payload)[
        "media_path"
    ]
    carried_payload, _carried_frames = demo_carried_transport()
    summary["carried_transport"] = carried_payload.get("completed")
    summary["planner_comparison"] = demo_planner_comparison()["case_id"]
    safety_payload = demo_safety_monitor_estop()
    summary["safety_monitor_estop"] = safety_payload.get("success")
    _json_dump(ARTIFACT_DIR / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return (
        0
        if all(
            [
                summary["ik"],
                summary["cartesian"],
                summary["collision_aware_motion"],
                summary["carried_transport"],
                summary["safety_monitor_estop"],
            ]
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
