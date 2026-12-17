"""Controlled contact-physics grasp-validation fixture (privileged evaluation tooling).

This module is a clearly isolated physics-validation fixture. It may use known
object poses from the privileged ground-truth interface, test-only numerical IK,
and controlled fixture trajectories. It is NOT part of the autonomous execution
path and does not implement autonomous perception-guided manipulation.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mink
import mujoco
import numpy as np

from embodied_sim.configuration import (
    RobotConfig,
    default_config_dir,
    load_objects_config,
    load_robot_config,
    load_scenario_config,
    load_yaml_mapping,
)
from embodied_sim.sim_world import SimWorld
from embodied_sim.trajectory_controller import TrajectoryPoint

FIXTURE_DISCLOSURE = (
    "Controlled physics-validation fixture using real simulated gripper contact. "
    "This is not autonomous perception-guided manipulation."
)


@dataclass(frozen=True)
class FixtureThresholds:
    approach_clearance_m: float
    grasp_depth_below_top_m: float
    lift_height_m: float
    hold_duration_s: float
    min_actual_lift_m: float
    max_relative_displacement_m: float
    min_contact_force_sum_n: float
    min_contact_count: int
    pre_grasp_duration_s: float
    approach_duration_s: float
    lift_duration_s: float
    home_settle_s: float
    gripper_open_width_m: float
    gripper_close_width_m: float
    max_final_arm_error_rad: float
    require_nominal_safety: bool
    require_goal_success: bool

    @classmethod
    def load(cls, config_dir: Path | str | None = None) -> FixtureThresholds:
        cfg_dir = Path(config_dir) if config_dir is not None else default_config_dir()
        data = load_yaml_mapping(cfg_dir / "validation.yaml")
        block = data.get("contact_physics_fixture")
        if not isinstance(block, dict):
            raise ValueError("validation.yaml missing contact_physics_fixture section")
        return cls(
            approach_clearance_m=float(block["approach_clearance_m"]),
            grasp_depth_below_top_m=float(block["grasp_depth_below_top_m"]),
            lift_height_m=float(block["lift_height_m"]),
            hold_duration_s=float(block["hold_duration_s"]),
            min_actual_lift_m=float(block["min_actual_lift_m"]),
            max_relative_displacement_m=float(block["max_relative_displacement_m"]),
            min_contact_force_sum_n=float(block["min_contact_force_sum_n"]),
            min_contact_count=int(block["min_contact_count"]),
            pre_grasp_duration_s=float(block["pre_grasp_duration_s"]),
            approach_duration_s=float(block["approach_duration_s"]),
            lift_duration_s=float(block["lift_duration_s"]),
            home_settle_s=float(block["home_settle_s"]),
            gripper_open_width_m=float(block["gripper_open_width_m"]),
            gripper_close_width_m=float(block["gripper_close_width_m"]),
            max_final_arm_error_rad=float(block["max_final_arm_error_rad"]),
            require_nominal_safety=bool(block.get("require_nominal_safety", True)),
            require_goal_success=bool(block.get("require_goal_success", True)),
        )


def _yaw_from_quat_xyzw(quat: list[float] | tuple[float, ...]) -> float:
    x, y, z, w = (float(v) for v in quat)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def top_down_rotation(yaw_rad: float) -> np.ndarray:
    """Hand rotation with hand +z down and finger closing axis along object local x."""
    ex, ey = math.cos(yaw_rad), math.sin(yaw_rad)
    y_axis = np.array([ex, ey, 0.0])
    z_axis = np.array([0.0, 0.0, -1.0])
    x_axis = np.cross(y_axis, z_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


class FixtureIK:
    """Deterministic test-only numerical IK for the controlled fixture."""

    def __init__(self, robot_cfg: RobotConfig) -> None:
        self.robot_cfg = robot_cfg
        self.panda_model = mujoco.MjModel.from_xml_path(str(robot_cfg.model_path))
        self.tcp_offset = np.asarray(robot_cfg.tcp_offset_in_hand, dtype=float)
        self.home_arm = np.asarray(robot_cfg.home_arm_qpos, dtype=float)

    def solve_tcp(
        self,
        tcp_position: np.ndarray,
        rotation: np.ndarray,
        q_seed_arm: np.ndarray,
    ) -> dict[str, Any]:
        seeds = [np.asarray(q_seed_arm, dtype=float), self.home_arm.copy()]
        last_error = (float("inf"), float("inf"))
        for seed_index, seed in enumerate(seeds):
            q9 = np.zeros(self.panda_model.nq)
            q9[:7] = np.clip(
                seed,
                [pair[0] for pair in self.robot_cfg.joint_position_limits],
                [pair[1] for pair in self.robot_cfg.joint_position_limits],
            )
            q9[7:9] = 0.04
            conf = mink.Configuration(self.panda_model, q=q9)
            target_matrix = np.eye(4)
            target_matrix[:3, :3] = rotation
            target_matrix[:3, 3] = (
                np.asarray(tcp_position, dtype=float) - rotation @ self.tcp_offset
            )
            target = mink.SE3.from_matrix(target_matrix)
            task = mink.FrameTask(
                frame_name="hand",
                frame_type="body",
                position_cost=1.0,
                orientation_cost=1.0,
            )
            task.set_target(target)
            position_error = float("inf")
            orientation_error = float("inf")
            for _ in range(200):
                velocity = mink.solve_ik(
                    conf,
                    [task],
                    0.05,
                    solver="daqp",
                    damping=1.0e-3,
                    limits=[mink.ConfigurationLimit(self.panda_model)],
                )
                conf.integrate_inplace(velocity, 0.05)
                current = conf.get_transform_frame_to_world("hand", "body")
                position_error = float(np.linalg.norm(target.translation() - current.translation()))
                current_rotation = current.rotation().as_matrix()
                cosine = float(
                    np.clip((np.trace(current_rotation.T @ rotation) - 1.0) / 2.0, -1.0, 1.0)
                )
                orientation_error = float(math.acos(cosine))
                if position_error < 1.0e-4 and orientation_error < 1.0e-4:
                    break
            last_error = (position_error, orientation_error)
            if position_error < 1.0e-3 and orientation_error < 1.0e-3:
                q_arm = np.asarray(conf.q[:7], dtype=float)
                within = all(
                    self.robot_cfg.joint_position_limits[i][0]
                    <= q_arm[i]
                    <= self.robot_cfg.joint_position_limits[i][1]
                    for i in range(7)
                )
                if within:
                    return {
                        "success": True,
                        "positions": q_arm,
                        "position_error_m": position_error,
                        "orientation_error_rad": orientation_error,
                        "seed_index": seed_index,
                    }
        return {
            "success": False,
            "positions": None,
            "position_error_m": last_error[0],
            "orientation_error_rad": last_error[1],
            "seed_index": -1,
        }


def scenario_object_height(config_dir: Path, scenario_name: str, category: str) -> dict[str, Any]:
    scenario_cfg = load_scenario_config(scenario_name, config_dir)
    objects_cfg = load_objects_config(config_dir)
    entries = [entry for entry in scenario_cfg["objects"] if entry.get("category") == category]
    if not entries:
        raise ValueError(f"scenario {scenario_name!r} has no object of category {category!r}")
    entry = entries[0]
    cat_cfg = objects_cfg["categories"][category]
    kind = cat_cfg["kind"]
    if kind == "box":
        size = entry.get("size_m")
        if size is None:
            edge = float(np.mean(cat_cfg["edge_m"]))
            size = [edge, edge, edge]
        height = float(size[2])
    elif kind == "cylinder":
        height = float(entry.get("height_m", np.mean(cat_cfg["height_m"])))
    else:
        raise ValueError(f"unsupported grasp-validation category kind: {kind!r}")
    return {
        "category": category,
        "kind": kind,
        "height_m": height,
        "scenario_name": scenario_name,
    }


def _result_payload(
    *,
    episode_id: str,
    scenario_name: str,
    seed: int,
    category: str,
    thresholds: FixtureThresholds,
    phases: dict[str, Any],
    ik: dict[str, Any],
    geometry: dict[str, Any],
    initial_pose: dict[str, Any] | None,
    grasp_pose: dict[str, Any] | None,
    final_pose: dict[str, Any] | None,
    tcp_before_lift: list[float] | None,
    tcp_after_hold: list[float] | None,
    contact: dict[str, Any],
    safety_states: list[str],
    safety_faults_seen: list[str],
    initial_safety_state: str,
    final_safety_state: str,
    reset_after: dict[str, Any],
    reset_generation: int,
    scenario_hash: str,
    config_hash: str,
    sim_time_start: float,
    sim_time_end: float,
    wall_time_start: float,
    wall_time_end: float,
    mode: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    failures: list[str] = []
    lift_height = None
    relative_change = None
    if initial_pose is not None and final_pose is not None:
        lift_height = float(final_pose["position_m"][2] - initial_pose["position_m"][2])
    if (
        grasp_pose is not None
        and final_pose is not None
        and tcp_before_lift is not None
        and tcp_after_hold is not None
    ):
        before = np.asarray(grasp_pose["position_m"]) - np.asarray(tcp_before_lift)
        after = np.asarray(final_pose["position_m"]) - np.asarray(tcp_after_hold)
        relative_change = float(np.linalg.norm(after - before))
    final_arm_errors = [
        float(p["final_error_rad"])
        for p in phases.values()
        if isinstance(p, dict) and p.get("final_error_rad") is not None
    ]
    max_final_arm_error = max(final_arm_errors) if final_arm_errors else None
    if thresholds.require_nominal_safety:
        if initial_safety_state != "NOMINAL" or final_safety_state != "NOMINAL":
            failures.append(
                f"safety_not_nominal:start={initial_safety_state},end={final_safety_state}"
            )
        non_nominal = [state for state in safety_states if state != "NOMINAL"]
        if non_nominal:
            failures.append(f"non_nominal_safety_states:{sorted(set(non_nominal))}")
        if safety_faults_seen:
            failures.append("safety_faults:" + ",".join(sorted(set(safety_faults_seen))))
    if thresholds.require_goal_success:
        for phase_name, phase in phases.items():
            if not isinstance(phase, dict):
                continue
            status = phase.get("status", "")
            error_code = phase.get("error_code")
            if phase_name.startswith("arm_"):
                if status != "SUCCEEDED" or error_code not in (0, None):
                    failures.append(f"{phase_name}_failed:{status}:{error_code}")
            elif phase_name == "gripper_open":
                if status not in ("reached", "stalled"):
                    failures.append(f"gripper_open_failed:{status}")
            elif phase_name == "gripper_close":
                if status not in ("stalled", "reached"):
                    failures.append(f"gripper_close_failed:{status}")
    if lift_height is None:
        failures.append("missing_lift_height")
    elif lift_height < thresholds.min_actual_lift_m:
        failures.append(
            f"lift_height_below_threshold:{lift_height:.4f}<{thresholds.min_actual_lift_m:.4f}"
        )
    if relative_change is None:
        failures.append("missing_relative_displacement")
    elif relative_change > thresholds.max_relative_displacement_m:
        failures.append(
            f"relative_displacement_above_threshold:"
            f"{relative_change:.4f}>{thresholds.max_relative_displacement_m:.4f}"
        )
    contact_count = int(contact.get("gripper_object_contact_count", 0))
    contact_force_sum = float(contact.get("gripper_object_contact_force_sum_n", 0.0))
    if contact_count < thresholds.min_contact_count:
        failures.append(f"contact_count_below_threshold:{contact_count}")
    if contact_force_sum < thresholds.min_contact_force_sum_n:
        failures.append(
            f"contact_force_sum_below_threshold:"
            f"{contact_force_sum:.4f}<{thresholds.min_contact_force_sum_n:.4f}"
        )
    if max_final_arm_error is None:
        failures.append("missing_arm_tracking_metrics")
    elif max_final_arm_error > thresholds.max_final_arm_error_rad:
        failures.append(
            f"arm_final_tracking_error_above_threshold:"
            f"{max_final_arm_error:.4f}>{thresholds.max_final_arm_error_rad:.4f}"
        )
    success = not failures
    result: dict[str, Any] = {
        "episode_id": episode_id,
        "scenario_name": scenario_name,
        "seed": int(seed),
        "category": category,
        "mode": mode,
        "success": bool(success),
        "failure_reasons": failures,
        "lift_height_m": lift_height,
        "relative_displacement_m": relative_change,
        "contact": contact,
        "phases": phases,
        "ik": ik,
        "geometry": geometry,
        "initial_pose": initial_pose,
        "grasp_pose": grasp_pose,
        "final_pose": final_pose,
        "tcp_before_lift": tcp_before_lift,
        "tcp_after_hold": tcp_after_hold,
        "safety": {
            "states_seen": sorted(set(safety_states)),
            "faults_seen": sorted(set(safety_faults_seen)),
            "initial_state": initial_safety_state,
            "final_state": final_safety_state,
        },
        "reset_after_episode": reset_after,
        "reset_generation": int(reset_generation),
        "scenario_hash": scenario_hash,
        "config_hash": config_hash,
        "sim_time_start_s": float(sim_time_start),
        "sim_time_end_s": float(sim_time_end),
        "wall_time_start_s": float(wall_time_start),
        "wall_time_end_s": float(wall_time_end),
        "final_arm_error_rad": max_final_arm_error,
        "thresholds": thresholds.__dict__,
        "fixture_disclosure": FIXTURE_DISCLOSURE,
    }
    if extra:
        result["extra"] = extra
    return result


class DirectGraspFixture:
    """Run controlled grasp-validation episodes without ROS using SimWorld controllers."""

    def __init__(
        self,
        config_dir: Path | str | None = None,
        thresholds: FixtureThresholds | None = None,
    ) -> None:
        self.config_dir = Path(config_dir) if config_dir is not None else default_config_dir()
        self.robot_cfg = load_robot_config(self.config_dir)
        self.thresholds = thresholds or FixtureThresholds.load(self.config_dir)
        self.ik = FixtureIK(self.robot_cfg)
        self.joint_names = list(self.robot_cfg.ros_joint_names)
        self._world: SimWorld | None = None
        self._world_key: tuple[str, int] | None = None
        self._safety_states: list[str] = []
        self._safety_faults_seen: list[str] = []

    def _ensure_world(self, scenario_name: str, seed: int) -> SimWorld:
        if self._world is None:
            self._world = SimWorld(
                config_dir=self.config_dir,
                scenario_name=scenario_name,
                seed=seed,
                preserve_clock=True,
            )
            self._world_key = (scenario_name, seed)
        return self._world

    def _run_arm_goal(
        self, goal_id: str, world: SimWorld, q_target: np.ndarray, duration: float
    ) -> dict[str, Any]:
        from embodied_sim.trajectory_controller import TrajectoryError

        try:
            world.submit_arm_goal(
                goal_id,
                self.joint_names,
                [TrajectoryPoint(tuple(float(v) for v in q_target), float(duration))],
            )
        except TrajectoryError as exc:
            return {
                "status": "REJECTED",
                "error_code": exc.code,
                "error_string": exc.message,
                "final_error_rad": None,
            }
        max_steps = int((duration + self.robot_cfg.max_execution_timeout_s) / 0.01) + 100
        for _ in range(max_steps):
            info = world.control_step()
            self._safety_states.append(info.safety.state)
            if info.contact_summary.faults:
                self._safety_faults_seen.extend(info.contact_summary.faults.keys())
            outcome = world.arm_controller.active_outcome(goal_id)
            if outcome is not None:
                metrics = outcome.metrics
                return {
                    "status": outcome.status,
                    "error_code": outcome.error_code,
                    "error_string": outcome.error_string,
                    "final_error_rad": (metrics.final_error_rad if metrics else None),
                    "rmse_rad": metrics.rmse_rad if metrics else None,
                    "max_tracking_error_rad": (metrics.max_tracking_error_rad if metrics else None),
                    "duration_sim_s": outcome.sim_time_s,
                    "wall_time_s": outcome.wall_time_s,
                }
        world.cancel_arm_goal(goal_id)
        world.control_step()
        return {
            "status": "WATCHDOG_TIMEOUT",
            "error_code": None,
            "error_string": "fixture step budget exceeded",
            "final_error_rad": None,
        }

    def _run_gripper_goal(self, goal_id: str, world: SimWorld, width: float) -> dict[str, Any]:
        from embodied_sim.trajectory_controller import TrajectoryError

        try:
            world.submit_gripper_goal(goal_id, width, 0.0)
        except TrajectoryError as exc:
            return {
                "status": "REJECTED",
                "error_string": exc.message,
                "position_m": world.gripper_width_m(),
            }
        for _ in range(1000):
            info = world.control_step()
            self._safety_states.append(info.safety.state)
            if info.contact_summary.faults:
                self._safety_faults_seen.extend(info.contact_summary.faults.keys())
            outcome = world.gripper_controller.active_outcome(goal_id)
            if outcome is not None:
                return {
                    "status": outcome.status,
                    "reached_goal": outcome.reached_goal,
                    "stalled": outcome.stalled,
                    "position_m": outcome.position_m,
                    "effort_n": outcome.effort_n,
                    "error_string": outcome.error_string,
                    "duration_sim_s": outcome.sim_time_s,
                }
        world.cancel_gripper_goal(goal_id)
        world.control_step()
        return {
            "status": "WATCHDOG_TIMEOUT",
            "error_string": "fixture gripper step budget exceeded",
            "position_m": world.gripper_width_m(),
        }

    def run_episode(self, category: str, seed: int) -> dict[str, Any]:
        scenario_name = f"grasp_validation_{category}"
        geometry = scenario_object_height(self.config_dir, scenario_name, category)
        episode_id = f"{scenario_name}:{category}:seed{seed}"
        wall_start = time.time()
        world = self._ensure_world(scenario_name, seed)
        # Ensure a fresh deterministic initial state at the reset generation.
        world.reset(scenario_name=scenario_name, seed=seed, preserve_clock=True)
        self._world_key = (scenario_name, seed)
        reset_generation = world.reset_generation
        sim_time_start = world.sim_time_s
        self._safety_states = []
        self._safety_faults_seen = []
        safety_states = self._safety_states
        safety_faults_seen = self._safety_faults_seen
        initial_safety_state = world.safety.state

        settle_ticks = int(round(self.thresholds.home_settle_s / world.control_period_s))
        for _ in range(settle_ticks):
            info = world.control_step()
            safety_states.append(info.safety.state)
            if info.contact_summary.faults:
                safety_faults_seen.extend(info.contact_summary.faults.keys())

        provider = None
        from embodied_sim.privileged import GroundTruthProvider

        provider = GroundTruthProvider(world)
        gt_initial = provider.get_ground_truth()
        objects = [obj for obj in gt_initial["objects"] if obj["category"] == category]
        if not objects:
            raise RuntimeError(f"no {category} object found in scenario {scenario_name}")
        obj_initial = objects[0]
        initial_pose = obj_initial["pose"]
        p0 = np.asarray(initial_pose["position_m"], dtype=float)
        yaw = _yaw_from_quat_xyzw(initial_pose["orientation_xyzw"])
        rotation = top_down_rotation(yaw)
        height = float(geometry["height_m"])
        grasp_tcp = np.array(
            [
                p0[0],
                p0[1],
                p0[2] + height / 2.0 - self.thresholds.grasp_depth_below_top_m,
            ]
        )
        pre_tcp = grasp_tcp + np.array([0.0, 0.0, self.thresholds.approach_clearance_m])
        lift_tcp = grasp_tcp + np.array([0.0, 0.0, self.thresholds.lift_height_m])
        current_arm = world.robot_state_snapshot().arm_positions.copy()
        ik_pre = self.ik.solve_tcp(pre_tcp, rotation, current_arm)
        ik_grasp = (
            self.ik.solve_tcp(grasp_tcp, rotation, ik_pre["positions"])
            if ik_pre["success"]
            else {"success": False, "position_error_m": None, "orientation_error_rad": None}
        )
        ik_lift = (
            self.ik.solve_tcp(lift_tcp, rotation, ik_grasp["positions"])
            if ik_grasp["success"]
            else {"success": False, "position_error_m": None, "orientation_error_rad": None}
        )
        ik_summary = {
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
        phases: dict[str, Any] = {}
        grasp_pose = None
        final_pose = None
        tcp_before_lift = None
        tcp_after_hold = None
        contact_payload: dict[str, Any] = {}
        wall_end = time.time()
        sim_end = world.sim_time_s

        if not (ik_pre["success"] and ik_grasp["success"] and ik_lift["success"]):
            failure = {
                "episode_id": episode_id,
                "scenario_name": scenario_name,
                "seed": seed,
                "category": category,
                "mode": "direct",
                "success": False,
                "failure_reasons": ["ik_failed"],
                "ik": ik_summary,
                "geometry": geometry,
                "phases": phases,
                "initial_pose": initial_pose,
            }
            return failure

        phases["gripper_open"] = self._run_gripper_goal(
            f"{episode_id}:open", world, self.thresholds.gripper_open_width_m
        )
        phases["arm_pre_grasp"] = self._run_arm_goal(
            f"{episode_id}:pre",
            world,
            ik_pre["positions"],
            self.thresholds.pre_grasp_duration_s,
        )
        phases["arm_approach"] = self._run_arm_goal(
            f"{episode_id}:approach",
            world,
            ik_grasp["positions"],
            self.thresholds.approach_duration_s,
        )
        phases["gripper_close"] = self._run_gripper_goal(
            f"{episode_id}:close", world, self.thresholds.gripper_close_width_m
        )
        gt_grasp = provider.get_ground_truth()
        grasp_obj = [obj for obj in gt_grasp["objects"] if obj["category"] == category][0]
        grasp_pose = grasp_obj["pose"]
        tcp_before_lift = [float(v) for v in world.tcp_pose()[0]]
        phases["arm_lift"] = self._run_arm_goal(
            f"{episode_id}:lift",
            world,
            ik_lift["positions"],
            self.thresholds.lift_duration_s,
        )
        hold_ticks = int(round(self.thresholds.hold_duration_s / world.control_period_s))
        for _ in range(hold_ticks):
            info = world.control_step()
            safety_states.append(info.safety.state)
            if info.contact_summary.faults:
                safety_faults_seen.extend(info.contact_summary.faults.keys())
        tcp_after_hold = [float(v) for v in world.tcp_pose()[0]]
        gt_final = provider.get_ground_truth()
        final_obj = [obj for obj in gt_final["objects"] if obj["category"] == category][0]
        final_pose = final_obj["pose"]
        contact_payload = world.last_contact_summary.as_dict()
        final_safety_state = world.safety.state
        sim_end = world.sim_time_s
        wall_end = time.time()
        # Standard controller event log snapshot from the world.
        events = world.events()
        try:
            reset_report = world.reset(scenario_name=scenario_name, seed=seed, preserve_clock=True)
            reset_after = {
                "success": bool(reset_report["success"]),
                "reset_generation": reset_report["reset_generation"],
                "safety_state": reset_report["safety_state"],
            }
            self._world_key = (scenario_name, seed)
        except Exception as exc:  # noqa: BLE001
            reset_after = {"success": False, "message": f"{type(exc).__name__}: {exc}"}
        result = _result_payload(
            episode_id=episode_id,
            scenario_name=scenario_name,
            seed=seed,
            category=category,
            thresholds=self.thresholds,
            phases=phases,
            ik=ik_summary,
            geometry=geometry,
            initial_pose=initial_pose,
            grasp_pose=grasp_pose,
            final_pose=final_pose,
            tcp_before_lift=tcp_before_lift,
            tcp_after_hold=tcp_after_hold,
            contact=contact_payload,
            safety_states=safety_states,
            safety_faults_seen=safety_faults_seen,
            initial_safety_state=initial_safety_state,
            final_safety_state=final_safety_state,
            reset_after=reset_after,
            reset_generation=reset_generation,
            scenario_hash=world.scenario_hash,
            config_hash=world.config_hash,
            sim_time_start=sim_time_start,
            sim_time_end=sim_end,
            wall_time_start=wall_start,
            wall_time_end=wall_end,
            mode="direct",
            extra={"world_event_count": len(events)},
        )
        return result


@dataclass
class RosGraspFixture:
    """Genuine ROS action/service-level validation client for the controlled fixture."""

    config_dir: Path
    thresholds: FixtureThresholds
    node: Any
    rtf: float = 1.0
    _initialized: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        from rclpy.action import ActionClient
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

        from embodied_eval.client import GroundTruthClient
        from embodied_interfaces.srv import ResetScenario

        self.robot_cfg = load_robot_config(self.config_dir)
        self.joint_names = list(self.robot_cfg.ros_joint_names)
        self.ik = FixtureIK(self.robot_cfg)
        self._reset_client = self.node.create_client(ResetScenario, "/sim/reset_scenario")
        self._gt_client = GroundTruthClient(self.node, "/sim_eval/get_ground_truth")
        self._arm_client = ActionClient(
            self.node,
            __import__(
                "control_msgs.action", fromlist=["FollowJointTrajectory"]
            ).FollowJointTrajectory,
            "/arm_controller/follow_joint_trajectory",
        )
        self._gripper_client = ActionClient(
            self.node,
            __import__("control_msgs.action", fromlist=["GripperCommand"]).GripperCommand,
            "/gripper_controller/gripper_cmd",
        )
        from diagnostic_msgs.msg import DiagnosticArray
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import JointState

        from embodied_interfaces.msg import SafetyStatus

        self._clock_time = 0.0
        self._latest_joints: dict[str, float] = {}
        self._latest_safety = None
        self._latest_diag: dict[str, dict[str, str]] = {}
        self._diag_count = 0
        self._safety_states: list[str] = []
        self._safety_faults: list[str] = []
        qos_sensor = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        qos_latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.node.create_subscription(Clock, "/clock", self._on_clock, qos_sensor)
        self.node.create_subscription(JointState, "/joint_states", self._on_joints, qos_sensor)
        self.node.create_subscription(SafetyStatus, "/safety/status", self._on_safety, qos_latched)
        self.node.create_subscription(DiagnosticArray, "/diagnostics", self._on_diag, 10)
        self._initialized = True

    def _on_clock(self, msg: Any) -> None:
        self._clock_time = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9

    def _on_joints(self, msg: Any) -> None:
        for name, position in zip(msg.name, msg.position, strict=False):
            self._latest_joints[str(name)] = float(position)

    def _on_safety(self, msg: Any) -> None:
        self._latest_safety = msg
        state = str(msg.state)
        if not self._safety_states or self._safety_states[-1] != state:
            self._safety_states.append(state)
        for fault in msg.active_faults:
            self._safety_faults.append(str(fault))

    def _on_diag(self, msg: Any) -> None:
        parsed: dict[str, dict[str, str]] = {}
        for status in msg.status:
            parsed[str(status.name)] = {str(kv.key): str(kv.value) for kv in status.values}
        self._latest_diag = parsed
        self._diag_count += 1

    def _spin_once(self, timeout_s: float = 0.02) -> None:
        import rclpy

        rclpy.spin_once(self.node, timeout_sec=timeout_s)

    def wait_until(self, predicate: Any, timeout_s: float, description: str) -> bool:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            self._spin_once(0.02)
            if predicate():
                return True
        raise TimeoutError(f"timed out waiting for {description}")

    def wait_ready(self, timeout_s: float = 20.0) -> None:
        self.wait_until(
            lambda: (
                self._reset_client.service_is_ready()
                and self._gt_client.client.service_is_ready()
                and self._arm_client.server_is_ready()
                and self._gripper_client.server_is_ready()
                and self._latest_safety is not None
                and self._clock_time > 0.0
            ),
            timeout_s,
            "simulation services/actions",
        )

    def _call_service(self, client: Any, request: Any, timeout_s: float = 15.0) -> Any:
        future = client.call_async(request)
        self.wait_until(lambda: future.done(), timeout_s, "service response")
        return future.result()

    def reset_scenario(self, scenario_name: str, seed: int) -> dict[str, Any]:
        from embodied_interfaces.srv import ResetScenario

        request = ResetScenario.Request()
        request.scenario_id = scenario_name
        request.seed = int(seed)
        request.enable_eval_mode = True
        response = self._call_service(self._reset_client, request, timeout_s=20.0)
        parsed_sim_time = None
        if response.success:
            match = re.search(r"sim_time_s=([0-9.eE+-]+)", str(response.message))
            if match:
                parsed_sim_time = float(match.group(1))
        return {
            "success": bool(response.success),
            "message": str(response.message),
            "sim_time_s": parsed_sim_time,
        }

    def _send_arm_goal(self, q_target: np.ndarray, duration: float) -> dict[str, Any]:
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        goal = FollowJointTrajectory.Goal()
        trajectory = JointTrajectory()
        trajectory.joint_names = list(self.joint_names)
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in q_target]
        point.time_from_start = Duration(
            sec=int(duration), nanosec=int(round((duration - int(duration)) * 1e9))
        )
        trajectory.points = [point]
        goal.trajectory = trajectory
        feedback_errors: list[float] = []
        feedback_count = 0

        def on_feedback(message: Any) -> None:
            nonlocal feedback_count
            feedback_count += 1
            feedback = message.feedback
            errors = list(feedback.error.positions)
            if errors:
                feedback_errors.append(max(abs(float(v)) for v in errors))

        send_future = self._arm_client.send_goal_async(goal, feedback_callback=on_feedback)
        self.wait_until(lambda: send_future.done(), 5.0, "arm goal acceptance")
        goal_handle = send_future.result()
        if not goal_handle.accepted:
            return {
                "status": "REJECTED",
                "error_code": None,
                "error_string": "goal not accepted",
                "final_error_rad": None,
            }
        result_future = goal_handle.get_result_async()
        wall_timeout = max(
            10.0, (duration + self.robot_cfg.max_execution_timeout_s + 10.0) / max(self.rtf, 0.05)
        )
        self.wait_until(lambda: result_future.done(), wall_timeout, "arm goal result")
        response = result_future.result()
        status_code = int(response.status)
        status_map = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}
        status = status_map.get(status_code, f"STATUS_{status_code}")
        feedback_error_max = max(feedback_errors) if feedback_errors else None
        # Measure actual final tracking error from fresh joint state feedback.
        for _ in range(4):
            self._spin_once(0.01)
        q_actual = self._current_arm_positions()
        final_error = float(np.max(np.abs(q_actual - np.asarray(q_target, dtype=float))))
        return {
            "status": status,
            "error_code": int(response.result.error_code),
            "error_string": str(response.result.error_string),
            "final_error_rad": final_error,
            "max_feedback_error_rad": feedback_error_max,
            "feedback_samples": feedback_count,
        }

    def _send_gripper_goal(self, position_m: float) -> dict[str, Any]:
        from control_msgs.action import GripperCommand

        goal = GripperCommand.Goal()
        goal.command.position = float(position_m)
        goal.command.max_effort = 0.0
        send_future = self._gripper_client.send_goal_async(goal)
        self.wait_until(lambda: send_future.done(), 5.0, "gripper goal acceptance")
        goal_handle = send_future.result()
        if not goal_handle.accepted:
            return {"status": "REJECTED", "error_string": "gripper goal not accepted"}
        result_future = goal_handle.get_result_async()
        self.wait_until(lambda: result_future.done(), 15.0, "gripper goal result")
        response = result_future.result()
        status_code = int(response.status)
        result = response.result
        if status_code == 4 and bool(result.reached_goal):
            status = "reached"
        elif status_code == 4 and bool(result.stalled):
            status = "stalled"
        elif status_code == 4:
            status = "reached" if result.reached_goal else "completed_no_contact"
        elif status_code == 5:
            status = "canceled"
        else:
            status = "aborted"
        return {
            "status": status,
            "goal_status": status_code,
            "position_m": float(result.position),
            "effort_n": float(result.effort),
            "stalled": bool(result.stalled),
            "reached_goal": bool(result.reached_goal),
        }

    def _current_arm_positions(self) -> np.ndarray:
        return np.array(
            [float(self._latest_joints.get(name, 0.0)) for name in self.joint_names],
            dtype=float,
        )

    def run_episode(self, category: str, seed: int) -> dict[str, Any]:
        scenario_name = f"grasp_validation_{category}"
        geometry = scenario_object_height(self.config_dir, scenario_name, category)
        episode_id = f"{scenario_name}:{category}:seed{seed}"
        wall_start = time.time()
        self._safety_states = []
        self._safety_faults = []
        reset_start = self.reset_scenario(scenario_name, seed)
        if not reset_start["success"]:
            return {
                "episode_id": episode_id,
                "scenario_name": scenario_name,
                "seed": seed,
                "category": category,
                "mode": "ros",
                "success": False,
                "failure_reasons": [f"start_reset_failed:{reset_start['message']}"],
                "geometry": geometry,
            }
        base_sim = reset_start["sim_time_s"] or self._clock_time
        sim_time_start = float(base_sim)
        self.wait_until(
            lambda: self._clock_time >= sim_time_start + self.thresholds.home_settle_s,
            10.0,
            "home settling",
        )
        self.wait_until(lambda: self._latest_safety is not None, 3.0, "safety status")
        initial_safety_state = str(self._latest_safety.state)
        gt_initial = self._gt_client.call(timeout_s=5.0, spin=True)
        if not gt_initial.success:
            raise RuntimeError(f"ground truth failed: {gt_initial.message}")
        objects = [
            (oid, label, pose)
            for oid, label, pose in zip(
                gt_initial.object_ids, gt_initial.labels, gt_initial.poses, strict=False
            )
            if category in oid
        ]
        if not objects:
            raise RuntimeError(f"no {category} object found in ground truth")
        _, _label, initial_pose = objects[0]
        p0 = np.asarray(initial_pose["position_m"], dtype=float)
        yaw = _yaw_from_quat_xyzw(initial_pose["orientation_xyzw"])
        rotation = top_down_rotation(yaw)
        height = float(geometry["height_m"])
        grasp_tcp = np.array(
            [
                p0[0],
                p0[1],
                p0[2] + height / 2.0 - self.thresholds.grasp_depth_below_top_m,
            ]
        )
        pre_tcp = grasp_tcp + np.array([0.0, 0.0, self.thresholds.approach_clearance_m])
        lift_tcp = grasp_tcp + np.array([0.0, 0.0, self.thresholds.lift_height_m])
        current_arm = self._current_arm_positions()
        ik_pre = self.ik.solve_tcp(pre_tcp, rotation, current_arm)
        ik_grasp = (
            self.ik.solve_tcp(grasp_tcp, rotation, ik_pre["positions"])
            if ik_pre["success"]
            else {"success": False}
        )
        ik_lift = (
            self.ik.solve_tcp(lift_tcp, rotation, ik_grasp["positions"])
            if ik_grasp["success"]
            else {"success": False}
        )
        ik_summary = {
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
            return {
                "episode_id": episode_id,
                "scenario_name": scenario_name,
                "seed": seed,
                "category": category,
                "mode": "ros",
                "success": False,
                "failure_reasons": ["ik_failed"],
                "ik": ik_summary,
                "geometry": geometry,
                "initial_pose": initial_pose,
            }
        phases: dict[str, Any] = {}
        phases["gripper_open"] = self._send_gripper_goal(self.thresholds.gripper_open_width_m)
        phases["arm_pre_grasp"] = self._send_arm_goal(
            ik_pre["positions"], self.thresholds.pre_grasp_duration_s
        )
        phases["arm_approach"] = self._send_arm_goal(
            ik_grasp["positions"], self.thresholds.approach_duration_s
        )
        phases["gripper_close"] = self._send_gripper_goal(self.thresholds.gripper_close_width_m)
        gt_grasp = self._gt_client.call(timeout_s=5.0, spin=True)
        grasp_obj = [
            pose
            for oid, pose in zip(gt_grasp.object_ids, gt_grasp.poses, strict=False)
            if category in oid
        ][0]
        grasp_pose = grasp_obj

        # TCP estimate from the current joint feedback via forward kinematics helper.
        def current_tcp() -> list[float]:
            self._spin_once(0.01)
            # Use MuJoCo forward kinematics on the panda-only model for TCP measurement.
            arm = self._current_arm_positions()
            scratch = mujoco.MjData(self.ik.panda_model)
            scratch.qpos[:7] = arm
            scratch.qpos[7:9] = 0.04
            mujoco.mj_forward(self.ik.panda_model, scratch)
            hand_id = mujoco.mj_name2id(self.ik.panda_model, mujoco.mjtObj.mjOBJ_BODY, "hand")
            hand_pos = scratch.xpos[hand_id]
            hand_rot = scratch.xmat[hand_id].reshape(3, 3)
            return [float(v) for v in hand_pos + hand_rot @ self.ik.tcp_offset]

        tcp_before_lift = current_tcp()
        phases["arm_lift"] = self._send_arm_goal(
            ik_lift["positions"], self.thresholds.lift_duration_s
        )
        hold_start_sim = self._clock_time
        hold_start_diag = self._diag_count
        self.wait_until(
            lambda: self._clock_time >= hold_start_sim + self.thresholds.hold_duration_s,
            15.0,
            "grasp hold duration",
        )
        self.wait_until(
            lambda: self._diag_count > hold_start_diag,
            4.0,
            "fresh diagnostics during hold",
        )
        tcp_after_hold = current_tcp()
        gt_final = self._gt_client.call(timeout_s=5.0, spin=True)
        final_pose = [
            pose
            for oid, pose in zip(gt_final.object_ids, gt_final.poses, strict=False)
            if category in oid
        ][0]
        safety_diag = self._latest_diag.get("safety", {})
        contact_payload = {
            "gripper_object_contact_count": int(
                float(safety_diag.get("gripper_object_contact_count", 0.0) or 0.0)
            ),
            "gripper_object_contact_force_sum_n": float(
                safety_diag.get("gripper_object_contact_force_sum_n", 0.0) or 0.0
            ),
            "gripper_object_contact_force_max_n": float(
                safety_diag.get("gripper_object_contact_force_max_n", 0.0) or 0.0
            ),
            "contact_counts": safety_diag.get("contact_counts", ""),
            "contact_faults": safety_diag.get("contact_faults", ""),
        }
        if safety_diag.get("contact_faults"):
            self._safety_faults.extend([f for f in safety_diag["contact_faults"].split(",") if f])
        final_safety_state = (
            str(self._latest_safety.state) if self._latest_safety is not None else "UNKNOWN"
        )
        sim_time_end = self._clock_time
        wall_end = time.time()
        reset_end = self.reset_scenario(scenario_name, seed)
        result = _result_payload(
            episode_id=episode_id,
            scenario_name=scenario_name,
            seed=seed,
            category=category,
            thresholds=self.thresholds,
            phases=phases,
            ik=ik_summary,
            geometry=geometry,
            initial_pose=initial_pose,
            grasp_pose=grasp_pose,
            final_pose=final_pose,
            tcp_before_lift=tcp_before_lift,
            tcp_after_hold=tcp_after_hold,
            contact=contact_payload,
            safety_states=self._safety_states,
            safety_faults_seen=self._safety_faults,
            initial_safety_state=initial_safety_state,
            final_safety_state=final_safety_state,
            reset_after=reset_end,
            reset_generation=0,
            scenario_hash="",
            config_hash="",
            sim_time_start=sim_time_start,
            sim_time_end=sim_time_end,
            wall_time_start=wall_start,
            wall_time_end=wall_end,
            mode="ros",
            extra={"attach_rtf": self.rtf},
        )
        return result
