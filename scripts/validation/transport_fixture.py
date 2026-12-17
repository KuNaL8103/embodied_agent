#!/usr/bin/env python3
"""Controlled carried-object grasp and transport validation fixture.

This validation fixture uses the isolated controlled grasp fixture (privileged
ground-truth setup/test-only IK) to obtain a genuine physical grasp, then plans
and executes a collision-aware transport motion around a fixed obstacle using
explicit collision-object inputs and the isolated motion-planning library. It is
not part of the autonomous runtime path or perception-driven manipulation.
"""
# ruff: noqa: E402

from __future__ import annotations

import math
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "src/embodied_motion",
    "src/embodied_sim",
    "src/embodied_eval",
    "scripts/validation",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

from controlled_grasp_fixture import (  # noqa: E402
    FIXTURE_DISCLOSURE,
    FixtureIK,
    FixtureThresholds,
    scenario_object_height,
    top_down_rotation,
)

from embodied_motion.collision_objects import CollisionObject  # noqa: E402
from embodied_motion.configuration import load_motion_config  # noqa: E402
from embodied_motion.ik_solver import IkSolver  # noqa: E402
from embodied_motion.kinematics import RobotKinematics  # noqa: E402
from embodied_motion.planning_scene import PlanningScene  # noqa: E402
from embodied_motion.planning_types import (  # noqa: E402
    ExecutionStatus,
    GeometryType,
    Pose,
    Provenance,
)
from embodied_motion.rrt_connect import RRTConnectPlanner  # noqa: E402
from embodied_motion.trajectory_executor import TrajectoryExecutor  # noqa: E402
from embodied_motion.trajectory_timing import TrajectoryTimer  # noqa: E402
from embodied_sim.configuration import load_robot_config  # noqa: E402

TRANSPORT_SCENARIO_NAME = "motion_transport_fixture"
TRANSPORT_SEED = 1051
TRANSPORT_OBSTACLE_SPEC = {
    "object_id": "obstacle_0",
    "geometry_type": "box",
    "position_m": [0.50, -0.03, 0.34],
    "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
    "size_m": [0.045, 0.045, 0.16],
    "source": "controlled_fixture",
}
TRANSPORT_GOAL_OFFSET_M = [0.04, 0.22, 0.05]
TRANSPORT_CUBE_SIZE_M = (0.05, 0.05, 0.05)
TRANSPORT_CARRIED_UNCERTAINTY_M = 0.002
TRANSPORT_GRIPPER_WIDTH_M = 0.05


def prepare_transport_runtime_config() -> Path:
    runtime_root = REPO_ROOT / "artifacts/motion_planning/runtime_config"
    config_dir = runtime_root / "config"
    scenarios_dir = config_dir / "scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "robot.yaml",
        "simulation.yaml",
        "cameras.yaml",
        "objects.yaml",
        "motion.yaml",
        "safety.yaml",
    ):
        shutil.copy2(REPO_ROOT / "config" / name, config_dir / name)
    base_scenario = yaml.safe_load(
        (REPO_ROOT / "config/scenarios/grasp_validation_cube.yaml").read_text(encoding="utf-8")
    )
    base_scenario["name"] = TRANSPORT_SCENARIO_NAME
    base_scenario["description"] = (
        "Controlled carried-object transport fixture: one cube for physical grasp "
        "plus a fixed obstacle matching the explicit planning-scene geometry."
    )
    base_scenario["obstacles"] = [
        {
            "position_m": [
                TRANSPORT_OBSTACLE_SPEC["position_m"][0],
                TRANSPORT_OBSTACLE_SPEC["position_m"][1],
            ],
            "size_m": list(TRANSPORT_OBSTACLE_SPEC["size_m"]),
            "color": "dark_gray",
        }
    ]
    (scenarios_dir / f"{TRANSPORT_SCENARIO_NAME}.yaml").write_text(
        yaml.safe_dump(base_scenario, sort_keys=False), encoding="utf-8"
    )
    return config_dir


class _RawRosActions:
    def __init__(self, session: Any) -> None:
        from control_msgs.action import FollowJointTrajectory, GripperCommand
        from rclpy.action import ActionClient
        from rclpy.callback_groups import ReentrantCallbackGroup

        self.session = session
        group = ReentrantCallbackGroup()
        self.arm_client = ActionClient(
            session.node,
            FollowJointTrajectory,
            "/arm_controller/follow_joint_trajectory",
            callback_group=group,
        )
        self.gripper_client = ActionClient(
            session.node,
            GripperCommand,
            "/gripper_controller/gripper_cmd",
            callback_group=group,
        )

    def _wait(self, predicate: Any, timeout_s: float, description: str) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        raise TimeoutError(f"timed out waiting for {description}")

    def send_arm(self, robot_cfg: Any, target_q: np.ndarray, duration_s: float) -> dict[str, Any]:
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        self._wait(self.arm_client.server_is_ready, 5.0, "arm action server")
        goal = FollowJointTrajectory.Goal()
        trajectory = JointTrajectory()
        trajectory.joint_names = list(robot_cfg.ros_joint_names)
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in target_q]
        seconds = int(duration_s)
        point.time_from_start = Duration(
            sec=seconds, nanosec=int(round((duration_s - seconds) * 1e9))
        )
        trajectory.points = [point]
        goal.trajectory = trajectory
        send_future = self.arm_client.send_goal_async(goal)
        self._wait(send_future.done, 5.0, "arm goal acceptance")
        handle = send_future.result()
        if not handle.accepted:
            return {
                "accepted": False,
                "status": None,
                "error_code": None,
                "error_string": "rejected",
            }
        result_future = handle.get_result_async()
        self._wait(result_future.done, max(10.0, duration_s + 10.0), "arm goal result")
        response = result_future.result()
        status_map = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}
        return {
            "accepted": True,
            "status": status_map.get(int(response.status), f"STATUS_{response.status}"),
            "status_code": int(response.status),
            "error_code": int(response.result.error_code),
            "error_string": str(response.result.error_string),
        }

    def send_gripper(self, position_m: float) -> dict[str, Any]:
        from control_msgs.action import GripperCommand

        self._wait(self.gripper_client.server_is_ready, 5.0, "gripper action server")
        goal = GripperCommand.Goal()
        goal.command.position = float(position_m)
        goal.command.max_effort = 0.0
        send_future = self.gripper_client.send_goal_async(goal)
        self._wait(send_future.done, 5.0, "gripper goal acceptance")
        handle = send_future.result()
        if not handle.accepted:
            return {"accepted": False, "status": "REJECTED"}
        result_future = handle.get_result_async()
        self._wait(result_future.done, 12.0, "gripper goal result")
        response = result_future.result()
        result = response.result
        if int(response.status) == 4 and bool(result.reached_goal):
            status = "reached"
        elif int(response.status) == 4 and bool(result.stalled):
            status = "stalled"
        elif int(response.status) == 4:
            status = "completed_no_contact"
        elif int(response.status) == 5:
            status = "canceled"
        else:
            status = "aborted"
        return {
            "accepted": True,
            "status": status,
            "status_code": int(response.status),
            "position_m": float(result.position),
            "effort_n": float(result.effort),
            "reached_goal": bool(result.reached_goal),
            "stalled": bool(result.stalled),
        }


def _camera_subscription(
    session: Any, frames: list[dict[str, Any]], lock: threading.Lock, active: dict[str, bool]
) -> Any:
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image

    qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=5,
        reliability=ReliabilityPolicy.BEST_EFFORT,
    )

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


def _ground_truth_cube(session: Any) -> dict[str, Any]:
    from embodied_eval.client import GroundTruthClient

    client = GroundTruthClient(session.node, "/sim_eval/get_ground_truth")
    try:
        result = client.call([], timeout_s=8.0, spin=False)
    finally:
        client.destroy()
    if not result.success:
        raise RuntimeError(f"ground-truth service failed: {result.message}")
    if not result.object_ids:
        raise RuntimeError("ground-truth returned no objects")
    return {
        "object_ids": list(result.object_ids),
        "labels": list(result.labels),
        "poses": list(result.poses),
    }


def run_transport_episode(
    session: Any,
    *,
    record_frames: bool = False,
    camera_view: str = "transport",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute the controlled grasp + carried transport fixture on a ROS session."""

    robot_cfg = load_robot_config(REPO_ROOT / "config")
    motion_cfg = load_motion_config(REPO_ROOT / "config")
    kinematics = RobotKinematics(robot_cfg)
    thresholds = FixtureThresholds.load(REPO_ROOT / "config")
    fixture_ik = FixtureIK(robot_cfg)
    actions = _RawRosActions(session)
    frames: list[dict[str, Any]] = []
    frames_lock = threading.Lock()
    camera_active = {"capturing": False}
    camera_sub = None
    if record_frames:
        camera_sub = _camera_subscription(session, frames, frames_lock, camera_active)

    evidence: dict[str, Any] = {
        "fixture_disclosure": FIXTURE_DISCLOSURE,
        "scenario_name": TRANSPORT_SCENARIO_NAME,
        "seed": TRANSPORT_SEED,
        "carried_object_geometry_provenance": "explicit controlled fixture estimate "
        "(dimensions from controlled scenario config; not perception-derived)",
        "obstacle_geometry_provenance": "explicit controlled fixture matching live scenario obstacle",
        "obstacle": TRANSPORT_OBSTACLE_SPEC,
        "thresholds": thresholds.__dict__,
        "failure_reasons": [],
    }
    reset_response = session.reset_scenario(TRANSPORT_SCENARIO_NAME, TRANSPORT_SEED, eval_mode=True)
    evidence["reset_response"] = {
        "success": bool(reset_response.success),
        "message": str(reset_response.message),
    }
    if not reset_response.success:
        evidence["failure_reasons"].append("reset_failed")
        return evidence, frames
    session.wait_nominal_home()
    session.wait_fresh_state()
    time.sleep(0.15)
    diagnostics = session.latest_diagnostics()
    reset_generation = int(float(diagnostics.get("simulation", {}).get("reset_generation", "0")))
    evidence["reset_generation"] = reset_generation
    if record_frames:
        camera_active["capturing"] = True

    gt_initial = _ground_truth_cube(session)
    cube_index = 0
    for index, object_id in enumerate(gt_initial["object_ids"]):
        if "cube" in object_id:
            cube_index = index
            break
    cube_id = gt_initial["object_ids"][cube_index]
    initial_pose = gt_initial["poses"][cube_index]
    p0 = np.asarray(initial_pose["position_m"], dtype=float)
    quat = initial_pose["orientation_xyzw"]
    yaw = math.atan2(
        2.0 * (quat[3] * quat[2] + quat[0] * quat[1]),
        1.0 - 2.0 * (quat[1] * quat[1] + quat[2] * quat[2]),
    )
    rotation = top_down_rotation(yaw)
    height = float(
        scenario_object_height(REPO_ROOT / "config", "grasp_validation_cube", "cube")["height_m"]
    )
    grasp_tcp = np.array([p0[0], p0[1], p0[2] + height / 2.0 - thresholds.grasp_depth_below_top_m])
    pre_tcp = grasp_tcp + np.array([0.0, 0.0, thresholds.approach_clearance_m])
    lift_tcp = grasp_tcp + np.array([0.0, 0.0, thresholds.lift_height_m])
    current_arm = session.current_arm_positions()
    ik_pre = fixture_ik.solve_tcp(pre_tcp, rotation, current_arm)
    ik_grasp = (
        fixture_ik.solve_tcp(grasp_tcp, rotation, ik_pre["positions"])
        if ik_pre["success"]
        else {"success": False}
    )
    ik_lift = (
        fixture_ik.solve_tcp(lift_tcp, rotation, ik_grasp["positions"])
        if ik_grasp["success"]
        else {"success": False}
    )
    evidence["cube_id"] = cube_id
    evidence["initial_cube_pose"] = initial_pose
    evidence["fixture_ik"] = {
        "pre": {
            "success": bool(ik_pre["success"]),
            "position_error_m": ik_pre.get("position_error_m"),
            "orientation_error_rad": ik_pre.get("orientation_error_rad"),
        },
        "grasp": {
            "success": bool(ik_grasp["success"]),
            "position_error_m": ik_grasp.get("position_error_m"),
            "orientation_error_rad": ik_grasp.get("orientation_error_rad"),
        },
        "lift": {
            "success": bool(ik_lift["success"]),
            "position_error_m": ik_lift.get("position_error_m"),
            "orientation_error_rad": ik_lift.get("orientation_error_rad"),
        },
    }
    if not (ik_pre["success"] and ik_grasp["success"] and ik_lift["success"]):
        evidence["failure_reasons"].append("fixture_ik_failed")
        if camera_sub is not None:
            session.node.destroy_subscription(camera_sub)
        return evidence, frames

    # Controlled fixture physical grasp using genuine gripper/arm actions.
    phases: dict[str, Any] = {}
    phases["gripper_open"] = actions.send_gripper(thresholds.gripper_open_width_m)
    phases["arm_pre_grasp"] = actions.send_arm(
        robot_cfg, ik_pre["positions"], thresholds.pre_grasp_duration_s
    )
    phases["arm_approach"] = actions.send_arm(
        robot_cfg, ik_grasp["positions"], thresholds.approach_duration_s
    )
    phases["gripper_close"] = actions.send_gripper(thresholds.gripper_close_width_m)
    session.wait_fresh_state()
    time.sleep(0.08)
    gt_grasp = _ground_truth_cube(session)
    grasp_pose = gt_grasp["poses"][cube_index]
    phases["arm_lift"] = actions.send_arm(
        robot_cfg, ik_lift["positions"], thresholds.lift_duration_s
    )
    time.sleep(0.08)
    session.wait_fresh_state()
    gt_after_lift = _ground_truth_cube(session)
    after_lift_pose = gt_after_lift["poses"][cube_index]
    actual_start = session.current_arm_positions()
    safety_after_lift = session.latest_safety()
    evidence["grasp_phases"] = phases
    evidence["grasp_cube_pose"] = grasp_pose
    evidence["after_lift_cube_pose"] = after_lift_pose
    evidence["actual_start_joint_positions"] = [float(v) for v in actual_start]
    evidence["safety_after_lift"] = {
        "state": str(safety_after_lift.state) if safety_after_lift else None,
        "estop_engaged": bool(safety_after_lift.estop_engaged) if safety_after_lift else None,
        "active_faults": list(safety_after_lift.active_faults) if safety_after_lift else [],
    }
    evidence["lift_height_m"] = float(
        after_lift_pose["position_m"][2] - np.asarray(grasp_pose["position_m"])[2]
    )
    for phase_name, phase in phases.items():
        if phase_name.startswith("arm_"):
            if phase.get("status") != "SUCCEEDED" or phase.get("error_code") != 0:
                evidence["failure_reasons"].append(f"{phase_name}_failed:{phase}")
        else:
            if phase.get("status") not in ("reached", "stalled"):
                evidence["failure_reasons"].append(f"{phase_name}_failed:{phase}")
    if safety_after_lift is None or str(safety_after_lift.state) != "NOMINAL":
        evidence["failure_reasons"].append("safety_not_nominal_after_lift")
    if evidence["lift_height_m"] < 0.10:
        evidence["failure_reasons"].append(f"lift_height_too_small:{evidence['lift_height_m']:.4f}")

    # Explicit isolated planning scene with obstacle and carried cube estimate.
    obstacle = CollisionObject(
        TRANSPORT_OBSTACLE_SPEC["object_id"],
        GeometryType.BOX,
        tuple(TRANSPORT_OBSTACLE_SPEC["position_m"]),
        orientation_xyzw=tuple(TRANSPORT_OBSTACLE_SPEC["orientation_xyzw"]),
        size_m=tuple(TRANSPORT_OBSTACLE_SPEC["size_m"]),
        source=Provenance.CONTROLLED_FIXTURE,
    )
    carried_cube = CollisionObject(
        "cube_held",
        GeometryType.BOX,
        (0.0, 0.0, 0.0),
        size_m=TRANSPORT_CUBE_SIZE_M,
        uncertainty_m=TRANSPORT_CARRIED_UNCERTAINTY_M,
        source=Provenance.CARRIED_ESTIMATE,
    )
    attach_pose_in_tcp = Pose((0.0, 0.0, 0.0))
    scene_robot = PlanningScene(robot_cfg, motion_cfg, initial_objects=[obstacle])
    scene_robot.update_reset_generation(reset_generation)
    scene_robot.update_robot_state(actual_start, gripper_width_m=TRANSPORT_GRIPPER_WIDTH_M)
    snapshot_robot = scene_robot.snapshot()
    checker_robot = scene_robot.create_checker_from_snapshot(snapshot_robot)
    scene_carried = PlanningScene(robot_cfg, motion_cfg, initial_objects=[obstacle])
    scene_carried.attach_carried_object(carried_cube, attach_pose_in_tcp)
    scene_carried.update_reset_generation(reset_generation)
    scene_carried.update_robot_state(actual_start, gripper_width_m=TRANSPORT_GRIPPER_WIDTH_M)
    snapshot_carried = scene_carried.snapshot()
    checker_carried = scene_carried.create_checker_from_snapshot(snapshot_carried)

    goal_tcp = lift_tcp + np.asarray(TRANSPORT_GOAL_OFFSET_M, dtype=float)
    goal_pose = Pose.from_matrix(goal_tcp, rotation)
    ik_solver = IkSolver(kinematics, motion_cfg)
    goal_ik = ik_solver.solve(
        goal_pose,
        actual_start,
        checker=checker_carried,
        gripper_width_m=TRANSPORT_GRIPPER_WIDTH_M,
        number_of_restarts=4,
        timeout_s=3.0,
    )
    evidence["goal_ik"] = {
        "success": bool(goal_ik.success),
        "failure_reason": goal_ik.failure_reason.value,
        "position_error_m": float(goal_ik.position_error_m)
        if math.isfinite(goal_ik.position_error_m)
        else None,
        "orientation_error_rad": float(goal_ik.orientation_error_rad)
        if math.isfinite(goal_ik.orientation_error_rad)
        else None,
        "message": goal_ik.message,
    }
    if not goal_ik.success or goal_ik.solution is None:
        evidence["failure_reasons"].append("transport_goal_ik_failed")
        if camera_sub is not None:
            session.node.destroy_subscription(camera_sub)
        return evidence, frames
    goal_q = goal_ik.solution

    robot_only_direct = checker_robot.check_motion(
        actual_start, goal_q, gripper_width_m=TRANSPORT_GRIPPER_WIDTH_M
    )
    carried_only_direct = checker_carried.check_motion(
        actual_start, goal_q, gripper_width_m=TRANSPORT_GRIPPER_WIDTH_M
    )
    evidence["robot_only_direct_path"] = {
        "start_joint_positions": [float(v) for v in actual_start],
        "goal_joint_positions": [float(v) for v in goal_q],
        "valid": bool(robot_only_direct.valid),
        "min_clearance_m": float(robot_only_direct.min_clearance_m),
        "checked_states": int(robot_only_direct.checked_states),
        "message": robot_only_direct.message,
    }
    evidence["carried_direct_path"] = {
        "valid": bool(carried_only_direct.valid),
        "min_clearance_m": float(carried_only_direct.min_clearance_m),
        "intermediate_collision": bool(carried_only_direct.intermediate_collision),
        "violating_category": (
            carried_only_direct.collision.violating_category
            if carried_only_direct.collision is not None
            else None
        ),
        "violating_pair": (
            carried_only_direct.collision.violating_pair
            if carried_only_direct.collision is not None
            else None
        ),
        "message": carried_only_direct.message,
    }
    if not robot_only_direct.valid:
        evidence["failure_reasons"].append("robot_only_path_invalid")
    if carried_only_direct.valid:
        evidence["failure_reasons"].append("carried_path_unexpectedly_valid")
    elif (
        carried_only_direct.collision is None
        or carried_only_direct.collision.violating_category != "carried"
        or carried_only_direct.collision.violating_pair != "carried-obstacle_0"
    ):
        evidence["failure_reasons"].append("carried_path_wrong_failure_category")

    planner = RRTConnectPlanner(robot_cfg, motion_cfg, kinematics, ik_solver)
    rrt_result = planner.plan(
        actual_start,
        goal_configuration=goal_q,
        snapshot=snapshot_carried,
        checker=checker_carried,
        timeout_s=5.0,
        seed=7,
    )
    evidence["carried_rrt_plan"] = {
        "success": bool(rrt_result.success),
        "failure_reason": rrt_result.failure_reason.value,
        "planning_time_s": float(rrt_result.planning_time_s),
        "waypoint_count": int(rrt_result.waypoint_count),
        "path_length": float(rrt_result.path_length),
        "validity_check_count": int(rrt_result.validity_check_count),
        "min_sampled_clearance_m": float(rrt_result.min_sampled_clearance_m),
        "simplified": bool(rrt_result.simplified),
        "geometric_path": [[float(v) for v in waypoint] for waypoint in rrt_result.geometric_path],
        "message": rrt_result.message,
    }
    if not rrt_result.success:
        evidence["failure_reasons"].append("carried_rrt_failed")
        if camera_sub is not None:
            session.node.destroy_subscription(camera_sub)
        return evidence, frames
    timer = TrajectoryTimer(robot_cfg, motion_cfg)
    timing = timer.time_parameterize(
        rrt_result.geometric_path,
        checker=checker_carried,
        scene_version=snapshot_carried.version,
        gripper_width_m=TRANSPORT_GRIPPER_WIDTH_M,
    )
    evidence["carried_timing"] = {
        "success": bool(timing.success),
        "failure_reason": timing.failure_reason.value,
        "duration_s": float(timing.duration_s),
        "controller_time_scale": (
            float(timing.trajectory.metadata.get("controller_time_scale", 1.0))
            if timing.trajectory is not None
            else None
        ),
        "post_validation": (timing.validation.as_dict() if timing.validation is not None else None),
        "message": timing.message,
    }
    if not timing.success or timing.trajectory is None:
        evidence["failure_reasons"].append("carried_timing_failed")
        if camera_sub is not None:
            session.node.destroy_subscription(camera_sub)
        return evidence, frames

    executor = TrajectoryExecutor(config_dir=REPO_ROOT / "config", node=session.node)
    try:
        execution = executor.execute(
            timing.trajectory,
            checker=checker_carried,
            expected_scene_version=snapshot_carried.version,
            expected_reset_generation=reset_generation,
            gripper_width_m=TRANSPORT_GRIPPER_WIDTH_M,
        )
    finally:
        executor.close()
    evidence["transport_execution"] = execution.as_dict()
    evidence["transport_execution"]["feedback_sample_count"] = len(executor.last_feedback_samples)
    if execution.outcome is not ExecutionStatus.SUCCEEDED:
        evidence["failure_reasons"].append(f"transport_execution_failed:{execution.outcome.value}")
    if record_frames:
        time.sleep(0.15)
    if camera_sub is not None:
        camera_active["capturing"] = False
        try:
            session.node.destroy_subscription(camera_sub)
        except Exception:  # noqa: BLE001
            pass

    time.sleep(0.1)
    session.wait_fresh_state()
    gt_final = _ground_truth_cube(session)
    final_pose = gt_final["poses"][cube_index]
    final_arm = session.current_arm_positions()
    final_tcp_pose = kinematics.forward_kinematics(final_arm)
    before_relative = np.asarray(after_lift_pose["position_m"], dtype=float) - (lift_tcp)
    after_relative = np.asarray(final_pose["position_m"], dtype=float) - final_tcp_pose.position
    relative_change = float(np.linalg.norm(after_relative - before_relative))
    object_displacement = float(
        np.linalg.norm(
            np.asarray(final_pose["position_m"], dtype=float)
            - np.asarray(after_lift_pose["position_m"], dtype=float)
        )
    )
    safety_final = session.latest_safety()
    diagnostics_final = session.latest_diagnostics()
    safety_diag = diagnostics_final.get("safety", {})
    contact_faults = [
        item for item in str(safety_diag.get("contact_faults", "")).split(",") if item
    ]
    active_faults = list(safety_final.active_faults) if safety_final else []
    evidence["final_cube_pose"] = final_pose
    evidence["object_displacement_m"] = object_displacement
    evidence["object_retention"] = {
        "relative_displacement_change_m": relative_change,
        "object_displacement_m": object_displacement,
        "retained": bool(relative_change <= thresholds.max_relative_displacement_m),
    }
    evidence["final_safety"] = {
        "state": str(safety_final.state) if safety_final else None,
        "estop_engaged": bool(safety_final.estop_engaged) if safety_final else None,
        "active_faults": active_faults,
    }
    evidence["contacts"] = {
        "contact_counts": safety_diag.get("contact_counts", ""),
        "contact_faults": contact_faults,
        "unintended_contact_count": len(set(contact_faults) | set(active_faults)),
        "gripper_object_contact_count": int(
            float(safety_diag.get("gripper_object_contact_count", 0.0) or 0.0)
        ),
        "gripper_object_contact_force_sum_n": float(
            float(safety_diag.get("gripper_object_contact_force_sum_n", 0.0) or 0.0)
        ),
        "gripper_object_contact_force_max_n": float(
            float(safety_diag.get("gripper_object_contact_force_max_n", 0.0) or 0.0)
        ),
    }
    if not evidence["object_retention"]["retained"]:
        evidence["failure_reasons"].append("object_not_retained")
    if evidence["object_displacement_m"] < 0.12:
        evidence["failure_reasons"].append("object_transport_displacement_small")
    if safety_final is None or str(safety_final.state) != "NOMINAL":
        evidence["failure_reasons"].append("final_safety_not_nominal")
    if contact_faults or active_faults:
        evidence["failure_reasons"].append(
            "unintended_contact:" + ",".join(sorted(set(contact_faults) | set(active_faults)))
        )
    if evidence["contacts"]["gripper_object_contact_count"] < 1:
        evidence["failure_reasons"].append("missing_gripper_object_contact_evidence")
    evidence["completed"] = not evidence["failure_reasons"]
    evidence["camera_view"] = camera_view
    evidence["frame_count"] = len(frames)
    return evidence, frames
