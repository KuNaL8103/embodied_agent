"""ROS-independent MuJoCo simulation world: single live actuator owner."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .camera import CameraCalibration, CameraPoseWorld, camera_pose_from_data
from .configuration import (
    CameraConfig,
    ConfigError,
    RobotConfig,
    SimulationConfig,
    configuration_hash,
    default_config_dir,
    load_camera_config,
    load_objects_config,
    load_robot_config,
    load_simulation_config,
)
from .contact_monitor import ContactMonitor, ContactSummary
from .gripper_controller import (
    GripperCommandRequest,
    GripperController,
    GripperControlOutput,
    GripperGoalOutcome,
    width_to_ctrl,
)
from .model_builder import build_scene_xml
from .rendering import RenderSnapshot
from .robot_model import (
    RobotModelMap,
    resolve_robot_map,
    robot_joint_positions,
    robot_joint_velocities,
    tcp_pose_from_hand,
)
from .safety import SafetyManager, SafetySnapshot
from .scenario_generator import Scenario, ScenarioGenerator
from .state_snapshot import RobotStateSnapshot, physical_state_hash
from .trajectory_controller import (
    ERROR_INVALID_GOAL,
    ArmControlOutput,
    ArmGoalOutcome,
    ArmTrajectory,
    ArmTrajectoryController,
    TrajectoryError,
    TrajectoryPoint,
    build_arm_trajectory,
    map_joint_names,
    validate_tolerance_joints,
)
from .transforms import (
    BODY_TO_OPTICAL_ROTATION,
    matrix_to_quat_xyzw,
    quat_wxyz_to_xyzw,
    relative_transform,
)


@dataclass
class SimStepInfo:
    sim_time_s: float
    reset_generation: int
    arm_outcome: ArmGoalOutcome | None
    gripper_outcome: GripperGoalOutcome | None
    contact_summary: ContactSummary
    safety: SafetySnapshot
    arm_state: str
    gripper_state: str


@dataclass
class SimMetrics:
    physics_steps: int = 0
    control_steps: int = 0
    resets: int = 0
    estop_latency_s: float | None = None
    max_estop_latency_s: float | None = None
    last_cancel_latency_s: float | None = None
    max_cancel_latency_s: float | None = None
    last_estop_reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class SimWorld:
    """Owns the live MuJoCo model/data, actuator commands, controllers, and safety."""

    def __init__(
        self,
        *,
        config_dir: Path | str | None = None,
        scenario_name: str | None = None,
        seed: int | None = None,
        camera_rate_hz: float | None = None,
        camera_resolution: tuple[int, int] | None = None,
        preserve_clock: bool = False,
    ) -> None:
        self.config_dir = Path(config_dir) if config_dir is not None else default_config_dir()
        self.robot_cfg: RobotConfig = load_robot_config(self.config_dir)
        self.sim_cfg: SimulationConfig = load_simulation_config(self.config_dir)
        self.base_camera_cfg: CameraConfig = load_camera_config(
            self.config_dir, self.sim_cfg.camera_name
        )
        self.camera_cfg: CameraConfig = replace(
            self.base_camera_cfg,
            width=int(camera_resolution[0]) if camera_resolution else self.base_camera_cfg.width,
            height=int(camera_resolution[1]) if camera_resolution else self.base_camera_cfg.height,
            rate_hz=float(
                camera_rate_hz if camera_rate_hz is not None else self.base_camera_cfg.rate_hz
            ),
        )
        self.calibration = CameraCalibration.from_config(self.camera_cfg)
        self.objects_cfg = load_objects_config(self.config_dir)
        if abs(self.robot_cfg.control_period_s - self.sim_cfg.control_period_s) > 1e-9:
            raise ConfigError(
                "robot.controller.control_period_s and simulation.control_period_s must match"
            )
        self._preserve_clock_default = bool(preserve_clock)
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._scenario_name = scenario_name or self.sim_cfg.default_scenario
        self._seed = int(self.sim_cfg.default_seed if seed is None else seed)
        self._generator = ScenarioGenerator(self.config_dir, camera_name=self.sim_cfg.camera_name)
        self.scenario: Scenario
        self.config_hash: str
        self.xml_text: str
        self.model: mujoco.MjModel
        self.data: mujoco.MjData
        self.robot_map: RobotModelMap
        self.contact_monitor: ContactMonitor
        self._reset_generation = 0
        self._model_version = 0
        self._events: list[dict[str, Any]] = []
        self._metrics = SimMetrics()
        self._step_count = 0
        self._render_sequence = 0
        self._last_step_info: SimStepInfo | None = None
        self._last_contact_summary = ContactSummary()
        self._last_arm_output: ArmControlOutput | None = None
        self._last_gripper_output: GripperControlOutput | None = None
        self._eval_gripper_release_until_sim_s: float = -1.0
        self._eval_gripper_release_width_m: float = 0.08
        self._estop_request_monotonic: float | None = None
        self._cancel_request_monotonic: dict[str, float] = {}
        self._goal_counter = 0
        self.arm_controller = ArmTrajectoryController(self.robot_cfg)
        self.safety = SafetyManager()
        self.gripper_controller: GripperController
        self._last_reset_report: dict[str, Any] = {}
        self._build_world(initial=True)

    # ------------------------------------------------------------------ build
    def _build_world(self, *, initial: bool, reset_time: float = 0.0) -> None:
        self.scenario = self._generator.generate(self._scenario_name, self._seed)
        self.config_hash = configuration_hash(self.config_dir, self._scenario_name)
        self.xml_text = build_scene_xml(
            self.robot_cfg,
            self.camera_cfg,
            self.scenario,
            self.objects_cfg,
        )
        self.model = mujoco.MjModel.from_xml_string(self.xml_text)
        self.data = mujoco.MjData(self.model)
        self.robot_map = resolve_robot_map(self.model, self.robot_cfg, self.camera_cfg.camera_name)
        if abs(float(self.model.opt.timestep) - self.sim_cfg.timestep_s) > 1e-12:
            raise ConfigError(
                f"compiled model timestep {self.model.opt.timestep} does not match configured "
                f"{self.sim_cfg.timestep_s}"
            )
        self._apply_initial_state(reset_time=float(reset_time))
        interactive_body_ids: set[int] = set()
        for obj in self.scenario.objects:
            if obj.kind in ("open_box", "tray"):
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, obj.object_id)
                if body_id >= 0:
                    interactive_body_ids.add(int(body_id))
        robot_body_ids = set(self.robot_map.arm_body_ids) | {self.robot_map.hand_body_id}
        self.contact_monitor = ContactMonitor(
            self.model,
            robot_body_ids=robot_body_ids,
            finger_body_ids=set(self.robot_map.finger_body_ids),
            table_body_id=self.robot_map.table_body_id,
            interactive_body_ids=interactive_body_ids,
        )
        # Derive gripper actuator force-law parameters from the compiled model.
        grip_id = self.robot_map.gripper_actuator_id
        stiffness = -float(self.model.actuator_biasprm[grip_id, 1])
        damping = -float(self.model.actuator_biasprm[grip_id, 2])
        gain = float(self.model.actuator_gainprm[grip_id, 0])
        if initial:
            self.gripper_controller = GripperController(
                self.robot_cfg,
                actuator_stiffness_n_per_m=stiffness,
                actuator_damping_n_s_per_m=damping,
                actuator_gain=gain,
            )
        else:
            self.gripper_controller.stiffness = stiffness
            self.gripper_controller.damping = damping
            self.gripper_controller.gain = gain
        self._model_version += 1
        self._last_contact_summary = ContactSummary()
        self._last_arm_output = None
        self._last_gripper_output = None

    def _apply_initial_state(self, *, reset_time: float) -> None:
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        arm_q = np.asarray(self.robot_cfg.home_arm_qpos, dtype=float)
        fingers_q = np.asarray(self.robot_cfg.home_gripper_qpos, dtype=float)
        self.data.qpos[list(self.robot_map.arm_qpos_indices)] = arm_q
        self.data.qpos[list(self.robot_map.gripper_qpos_indices)] = fingers_q
        for obj in self.scenario.objects:
            if obj.static:
                continue
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, obj.object_id)
            if body_id < 0:
                raise ConfigError(f"object body {obj.object_id!r} missing from compiled model")
            joint_start = int(self.model.body_jntadr[body_id])
            joint_count = int(self.model.body_jntnum[body_id])
            free_joint = None
            for joint in range(joint_start, joint_start + joint_count):
                if int(self.model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    free_joint = joint
                    break
            if free_joint is None:
                raise ConfigError(f"movable object {obj.object_id!r} has no free joint")
            address = int(self.model.jnt_qposadr[free_joint])
            self.data.qpos[address : address + 3] = np.asarray(obj.position_m, dtype=float)
            self.data.qpos[address + 3 : address + 7] = np.asarray(
                obj.orientation_wxyz, dtype=float
            )
        self.data.time = float(reset_time)
        mujoco.mj_forward(self.model, self.data)
        gripper_width = float(fingers_q[0] + fingers_q[1])
        gripper_ctrl = width_to_ctrl(gripper_width, self.robot_cfg)
        self._write_actuators(arm_q, gripper_ctrl)
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------- actuator ownership
    def _write_actuators(self, arm_ctrl: np.ndarray, gripper_ctrl: float) -> None:
        """Single live actuator write point (decision D1)."""
        arm_values = np.asarray(arm_ctrl, dtype=float)
        if arm_values.shape != (7,):
            raise ValueError(f"arm ctrl must have shape (7,), got {arm_values.shape}")
        if not np.isfinite(arm_values).all() or not math.isfinite(float(gripper_ctrl)):
            raise ValueError("refusing to write non-finite actuator commands")
        for index, actuator_id in enumerate(self.robot_map.arm_actuator_ids):
            low = float(self.model.actuator_ctrlrange[actuator_id, 0])
            high = float(self.model.actuator_ctrlrange[actuator_id, 1])
            self.data.ctrl[actuator_id] = float(np.clip(arm_values[index], low, high))
        grip_id = self.robot_map.gripper_actuator_id
        low = float(self.model.actuator_ctrlrange[grip_id, 0])
        high = float(self.model.actuator_ctrlrange[grip_id, 1])
        self.data.ctrl[grip_id] = float(np.clip(gripper_ctrl, low, high))

    # ------------------------------------------------------------- properties
    @property
    def scenario_name(self) -> str:
        return self._scenario_name

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def reset_generation(self) -> int:
        return self._reset_generation

    @property
    def model_version(self) -> int:
        return self._model_version

    @property
    def scenario_hash(self) -> str:
        return self.scenario.scenario_hash

    @property
    def sim_time_s(self) -> float:
        with self._lock:
            return float(self.data.time)

    @property
    def timestep_s(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def control_period_s(self) -> float:
        return float(self.robot_cfg.control_period_s)

    @property
    def substeps_per_control(self) -> int:
        return int(round(self.control_period_s / self.timestep_s))

    @property
    def last_contact_summary(self) -> ContactSummary:
        with self._lock:
            return self._last_contact_summary

    @property
    def metrics(self) -> SimMetrics:
        with self._lock:
            return self._metrics

    @property
    def last_step_info(self) -> SimStepInfo | None:
        with self._lock:
            return self._last_step_info

    def events(self, since_index: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(event) for event in self._events[since_index:]]

    def _log_event(self, kind: str, detail: dict[str, Any] | None = None) -> None:
        self._events.append(
            {
                "event": kind,
                "sim_time_s": float(self.data.time),
                "wall_time_s": time.time(),
                "wall_monotonic_s": time.monotonic(),
                "reset_generation": int(self._reset_generation),
                "detail": detail or {},
            }
        )
        if len(self._events) > 2000:
            self._events = self._events[-1000:]

    # ----------------------------------------------------------- state queries
    def robot_state_snapshot(self) -> RobotStateSnapshot:
        with self._lock:
            arm_positions, finger_positions = robot_joint_positions(self.robot_map, self.data.qpos)
            arm_velocities, finger_velocities = robot_joint_velocities(
                self.robot_map, self.data.qvel
            )
            hand_pos = np.asarray(self.data.xpos[self.robot_map.hand_body_id], dtype=float)
            hand_rot = np.asarray(self.data.xmat[self.robot_map.hand_body_id], dtype=float).reshape(
                3, 3
            )
            tcp_pos, tcp_rot, _ = tcp_pose_from_hand(
                hand_pos, hand_rot, self.robot_cfg.tcp_offset_in_hand
            )
            joint_positions = np.concatenate([arm_positions, finger_positions])
            joint_velocities = np.concatenate([arm_velocities, finger_velocities])
            joint_names = tuple(
                list(self.robot_cfg.ros_joint_names) + list(self.robot_cfg.ros_gripper_joints)
            )
            return RobotStateSnapshot(
                sim_time_s=float(self.data.time),
                reset_generation=int(self._reset_generation),
                arm_positions=arm_positions.copy(),
                arm_velocities=arm_velocities.copy(),
                finger_positions=finger_positions.copy(),
                finger_velocities=finger_velocities.copy(),
                joint_names=joint_names,
                joint_positions=joint_positions.copy(),
                joint_velocities=joint_velocities.copy(),
                tcp_position=tcp_pos,
                tcp_quaternion_xyzw=matrix_to_quat_xyzw(tcp_rot),
            )

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            hand_pos = np.asarray(self.data.xpos[self.robot_map.hand_body_id], dtype=float)
            hand_rot = np.asarray(self.data.xmat[self.robot_map.hand_body_id], dtype=float).reshape(
                3, 3
            )
            tcp_pos, tcp_rot, _ = tcp_pose_from_hand(
                hand_pos, hand_rot, self.robot_cfg.tcp_offset_in_hand
            )
            return tcp_pos, tcp_rot

    def hand_pose(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            return (
                np.asarray(self.data.xpos[self.robot_map.hand_body_id], dtype=float).copy(),
                np.asarray(self.data.xmat[self.robot_map.hand_body_id], dtype=float)
                .reshape(3, 3)
                .copy(),
            )

    def gripper_width_m(self) -> float:
        with self._lock:
            _, fingers = robot_joint_positions(self.robot_map, self.data.qpos)
            return float(fingers[0] + fingers[1])

    def camera_pose(self) -> CameraPoseWorld:
        with self._lock:
            return camera_pose_from_data(self.model, self.data, self.robot_map.camera_id)

    def camera_pose_from_qpos(self, qpos: np.ndarray) -> CameraPoseWorld:
        with self._lock:
            scratch = mujoco.MjData(self.model)
            scratch.qpos[:] = qpos
            scratch.time = float(self.data.time)
            mujoco.mj_forward(self.model, scratch)
            return camera_pose_from_data(self.model, scratch, self.robot_map.camera_id)

    def create_render_snapshot(self) -> RenderSnapshot:
        with self._lock:
            self._render_sequence += 1
            return RenderSnapshot(
                qpos=np.asarray(self.data.qpos, dtype=float).copy(),
                qvel=np.asarray(self.data.qvel, dtype=float).copy(),
                sim_time_s=float(self.data.time),
                stamp_sim_s=float(self.data.time),
                generation=int(self._reset_generation),
                sequence=int(self._render_sequence),
                scenario_name=str(self.scenario_name),
                scenario_hash=str(self.scenario_hash),
                camera_pose=camera_pose_from_data(self.model, self.data, self.robot_map.camera_id),
            )

    def physical_state_hash(self, *, include_time: bool = True) -> str:
        with self._lock:
            return physical_state_hash(
                self.data.qpos,
                self.data.qvel,
                float(self.data.time) if include_time else None,
            )

    def tf_snapshot(self) -> dict[str, Any]:
        """Return all robot/camera/table transforms computed from one live state."""
        with self._lock:
            stamp = float(self.data.time)
            generation = int(self._reset_generation)
            static: list[dict[str, Any]] = []
            dynamic: list[dict[str, Any]] = []

            def body_pose(body_id: int) -> tuple[np.ndarray, np.ndarray]:
                return (
                    np.asarray(self.data.xpos[body_id], dtype=float),
                    np.asarray(self.data.xmat[body_id], dtype=float).reshape(3, 3),
                )

            def entry(
                parent: str,
                child: str,
                position: np.ndarray,
                rotation: np.ndarray,
                *,
                is_static: bool,
            ) -> dict[str, Any]:
                quat = matrix_to_quat_xyzw(rotation)
                record = {
                    "parent_frame_id": parent,
                    "child_frame_id": child,
                    "translation": [float(v) for v in position],
                    "rotation_xyzw": [float(v) for v in quat],
                    "stamp_sim_s": stamp,
                    "reset_generation": generation,
                    "is_static": is_static,
                }
                (static if is_static else dynamic).append(record)
                return record

            body_to_frame = dict(self.robot_cfg.body_frame_map)
            chain_bodies = [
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
            world_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for name in chain_bodies:
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                world_poses[name] = body_pose(body_id)
            parent_map = {
                "link0": self.sim_cfg.world_frame,
                "link1": "link0",
                "link2": "link1",
                "link3": "link2",
                "link4": "link3",
                "link5": "link4",
                "link6": "link5",
                "link7": "link6",
                "hand": "link7",
                "left_finger": "hand",
                "right_finger": "hand",
            }
            for name in chain_bodies:
                parent = parent_map[name]
                child_frame = body_to_frame[name]
                if parent == self.sim_cfg.world_frame:
                    entry(
                        self.sim_cfg.world_frame,
                        child_frame,
                        world_poses[name][0],
                        world_poses[name][1],
                        is_static=True,
                    )
                else:
                    parent_frame = body_to_frame[parent]
                    local_pos, local_rot = relative_transform(
                        world_poses[parent][0],
                        world_poses[parent][1],
                        world_poses[name][0],
                        world_poses[name][1],
                    )
                    entry(parent_frame, child_frame, local_pos, local_rot, is_static=False)
            # Static TCP frame relative to panda_hand.
            tcp_offset = np.asarray(self.robot_cfg.tcp_offset_in_hand, dtype=float)
            entry(
                self.robot_cfg.body_frame_map["hand"],
                self.robot_cfg.tcp_frame,
                tcp_offset,
                np.eye(3),
                is_static=True,
            )
            # Static table transform from world.
            table_pos, table_rot = body_pose(self.robot_map.table_body_id)
            entry(
                self.sim_cfg.world_frame,
                self.sim_cfg.table_frame,
                table_pos,
                table_rot,
                is_static=True,
            )
            # Camera link is dynamic because scenario resets may randomize extrinsics.
            pose = camera_pose_from_data(self.model, self.data, self.robot_map.camera_id)
            entry(
                self.sim_cfg.world_frame,
                self.camera_cfg.frame_id,
                pose.position_world,
                pose.rotation_world_from_camera_link,
                is_static=False,
            )
            entry(
                self.camera_cfg.frame_id,
                self.camera_cfg.optical_frame_id,
                np.zeros(3),
                BODY_TO_OPTICAL_ROTATION,
                is_static=True,
            )
            return {
                "stamp_sim_s": stamp,
                "reset_generation": generation,
                "static": static,
                "dynamic": dynamic,
            }

    # ---------------------------------------------------------- control ticking
    def control_step(self) -> SimStepInfo:
        with self._lock:
            now = float(self.data.time)
            dt = self.control_period_s
            arm_v, fingers = robot_joint_positions(self.robot_map, self.data.qpos)
            arm_vdot, finger_velocities = robot_joint_velocities(self.robot_map, self.data.qvel)
            gripper_contact = any(
                category == "gripper_object_contact"
                for _, _, category, _ in self._last_contact_summary.interactions
            )
            arm_out = self.arm_controller.control_step(now, dt, arm_v, arm_vdot)
            grip_out = self.gripper_controller.control_step(
                now,
                dt,
                fingers,
                finger_velocities,
                float(self.data.actuator_force[self.robot_map.gripper_actuator_id]),
                gripper_contact=gripper_contact,
            )
            gripper_ctrl = float(grip_out.gripper_ctrl)
            if now <= self._eval_gripper_release_until_sim_s:
                gripper_ctrl = width_to_ctrl(
                    float(self._eval_gripper_release_width_m), self.robot_cfg
                )
            self._write_actuators(arm_out.arm_ctrl, gripper_ctrl)
            if (
                self._estop_request_monotonic is not None
                and self._metrics.estop_latency_s is None
                and self.safety.estop_latched
            ):
                latency = time.monotonic() - self._estop_request_monotonic
                self._metrics.estop_latency_s = float(latency)
                self._metrics.max_estop_latency_s = max(
                    latency, self._metrics.max_estop_latency_s or 0.0
                )
            substeps = self.substeps_per_control
            for _ in range(substeps):
                mujoco.mj_step(self.model, self.data)
            self._metrics.physics_steps += substeps
            self._metrics.control_steps += 1
            self._step_count += 1
            finite = bool(
                np.isfinite(self.data.qpos).all()
                and np.isfinite(self.data.qvel).all()
                and np.isfinite(self.data.ctrl).all()
            )
            if not finite:
                self.safety.trigger_estop("non-finite simulation state", float(self.data.time))
                self.arm_controller.request_estop_stop()
                self.gripper_controller.request_estop_stop()
            contact_summary = self.contact_monitor.classify_active_contacts(self.data)
            previous_fault_keys = set(self._last_contact_summary.faults)
            new_fault_keys = set(contact_summary.faults) - previous_fault_keys
            self.safety.update_faults(contact_summary.faults, float(self.data.time))
            if new_fault_keys and self.arm_controller.active_goal_id is not None:
                self.arm_controller.request_safety_stop(
                    "contact fault: "
                    + "; ".join(str(contact_summary.faults[key]) for key in sorted(new_fault_keys))
                )
            self._last_contact_summary = contact_summary
            self._last_arm_output = arm_out
            self._last_gripper_output = grip_out
            if arm_out.outcome is not None:
                self._handle_arm_outcome(arm_out.outcome)
            if grip_out.outcome is not None:
                self._handle_gripper_outcome(grip_out.outcome)
            info = SimStepInfo(
                sim_time_s=float(self.data.time),
                reset_generation=int(self._reset_generation),
                arm_outcome=arm_out.outcome,
                gripper_outcome=grip_out.outcome,
                contact_summary=contact_summary,
                safety=self.safety.snapshot(),
                arm_state=arm_out.state,
                gripper_state=grip_out.state,
            )
            self._last_step_info = info
            self._condition.notify_all()
            return info

    def _handle_arm_outcome(self, outcome: ArmGoalOutcome) -> None:
        latency = None
        request_time = self._cancel_request_monotonic.pop(outcome.goal_id, None)
        if request_time is not None and outcome.status in (
            "CANCELED",
            "SAFETY_STOP",
            "ESTOP",
        ):
            latency = time.monotonic() - request_time
            self._metrics.last_cancel_latency_s = float(latency)
            self._metrics.max_cancel_latency_s = max(
                latency, self._metrics.max_cancel_latency_s or 0.0
            )
        self._log_event(
            "arm_goal_outcome",
            {
                **outcome.as_dict(),
                "cancel_latency_s": latency,
            },
        )

    def _handle_gripper_outcome(self, outcome: GripperGoalOutcome) -> None:
        latency = None
        request_time = self._cancel_request_monotonic.pop(outcome.goal_id, None)
        if request_time is not None and outcome.status in ("canceled", "estop"):
            latency = time.monotonic() - request_time
            self._metrics.last_cancel_latency_s = float(latency)
            self._metrics.max_cancel_latency_s = max(
                latency, self._metrics.max_cancel_latency_s or 0.0
            )
        self._log_event("gripper_goal_outcome", {**outcome.as_dict(), "cancel_latency_s": latency})

    def run_control_ticks(self, count: int) -> SimStepInfo | None:
        info: SimStepInfo | None = None
        for _ in range(int(count)):
            info = self.control_step()
        return info

    # --------------------------------------------------------------- arm goal
    def submit_arm_goal(
        self,
        goal_id: str,
        joint_names: list[str] | tuple[str, ...],
        points: list[TrajectoryPoint],
        *,
        header_timestamp_s: float | None = None,
        path_tolerances: list[tuple[str, float]] | None = None,
        goal_tolerances: list[tuple[str, float]] | None = None,
        goal_time_tolerance_s: float = 0.0,
    ) -> ArmTrajectory:
        with self._lock:
            if not self.safety.motion_allowed():
                raise TrajectoryError(
                    ERROR_INVALID_GOAL,
                    f"motion rejected: safety state is {self.safety.state}",
                )
            if self.arm_controller.active_goal_id is not None:
                raise TrajectoryError(
                    ERROR_INVALID_GOAL,
                    "concurrent arm goal rejected: goal "
                    f"{self.arm_controller.active_goal_id!r} is active",
                )
            map_joint_names(self.robot_cfg, joint_names)
            path_tol = validate_tolerance_joints(
                self.robot_cfg,
                path_tolerances,
                self.robot_cfg.default_path_tolerance,
                context="path_tolerance",
            )
            goal_tol = validate_tolerance_joints(
                self.robot_cfg,
                goal_tolerances,
                self.robot_cfg.default_goal_tolerance,
                context="goal_tolerance",
            )
            if not math.isfinite(float(goal_time_tolerance_s)) or goal_time_tolerance_s < 0.0:
                raise TrajectoryError(ERROR_INVALID_GOAL, "goal_time_tolerance is invalid")
            if goal_time_tolerance_s > 10.0:
                raise TrajectoryError(
                    ERROR_INVALID_GOAL, "goal_time_tolerance must not exceed 10 seconds"
                )
            goal_time = (
                float(goal_time_tolerance_s)
                if goal_time_tolerance_s > 0.0
                else self.robot_cfg.goal_time_tolerance_s
            )
            arm_q, _ = robot_joint_positions(self.robot_map, self.data.qpos)
            trajectory = build_arm_trajectory(
                self.robot_cfg,
                joint_names,
                points,
                arm_q,
                header_timestamp_s=header_timestamp_s,
                current_sim_time_s=float(self.data.time),
            )
            self.arm_controller.start_goal(
                goal_id,
                trajectory,
                float(self.data.time),
                arm_q,
                path_tolerance=path_tol,
                goal_tolerance=goal_tol,
                goal_time_tolerance_s=goal_time,
                execution_timeout_s=self.robot_cfg.max_execution_timeout_s,
            )
            self._log_event(
                "arm_goal_submitted",
                {
                    "goal_id": goal_id,
                    "joint_names": list(joint_names),
                    "duration_s": trajectory.duration_s,
                    "peak_velocity_rad_s": [float(v) for v in trajectory.peak_velocity()],
                    "peak_acceleration_rad_s2": [float(v) for v in trajectory.peak_acceleration()],
                },
            )
            self._condition.notify_all()
            return trajectory

    def wait_arm_outcome(self, goal_id: str, timeout_wall_s: float) -> ArmGoalOutcome | None:
        deadline = time.monotonic() + max(0.0, float(timeout_wall_s))
        with self._condition:
            while True:
                outcome = self.arm_controller.active_outcome(goal_id)
                if outcome is not None:
                    return outcome
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._condition.wait(timeout=min(remaining, 0.1))

    def cancel_arm_goal(self, goal_id: str | None = None) -> bool:
        with self._lock:
            active = self.arm_controller.active_goal_id
            request_time = time.monotonic()
            ok = self.arm_controller.request_cancel(goal_id)
            if ok and active is not None:
                self._cancel_request_monotonic[active] = request_time
                self._log_event("arm_cancel_requested", {"goal_id": active})
            return ok

    def arm_feedback_snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            goal_id = self.arm_controller.active_goal_id
            if goal_id is None:
                return None
            return {
                "goal_id": goal_id,
                "joint_names": list(self.robot_cfg.ros_joint_names),
                "desired_positions": self.arm_controller.last_desired.copy(),
                "desired_velocities": self.arm_controller.last_desired_velocity.copy(),
                "actual_positions": self.arm_controller.last_actual.copy(),
                "actual_velocities": self.arm_controller.last_actual_velocity.copy(),
                "error_positions": self.arm_controller.last_error.copy(),
                "sim_time_s": float(self.data.time),
                "reset_generation": int(self._reset_generation),
            }

    # ----------------------------------------------------------- gripper goal
    def submit_gripper_goal(
        self,
        goal_id: str,
        position_m: float,
        max_effort_n: float = 0.0,
        *,
        timeout_s: float | None = None,
    ) -> GripperCommandRequest:
        with self._lock:
            if not self.safety.motion_allowed():
                raise TrajectoryError(
                    ERROR_INVALID_GOAL,
                    f"gripper command rejected: safety state is {self.safety.state}",
                )
            if self.gripper_controller.active_goal_id is not None:
                raise TrajectoryError(
                    ERROR_INVALID_GOAL,
                    "concurrent gripper goal rejected: goal "
                    f"{self.gripper_controller.active_goal_id!r} is active",
                )
            position = float(position_m)
            effort = float(max_effort_n)
            if not math.isfinite(position):
                raise TrajectoryError(ERROR_INVALID_GOAL, "gripper position must be finite")
            if not math.isfinite(effort) or effort < 0.0:
                raise TrajectoryError(
                    ERROR_INVALID_GOAL, "gripper max_effort must be finite and non-negative"
                )
            if position < self.robot_cfg.gripper_min_width - 1e-9 or (
                position > self.robot_cfg.gripper_max_width + 1e-9
            ):
                raise TrajectoryError(
                    ERROR_INVALID_GOAL,
                    f"gripper position {position:.5f} m outside supported range "
                    f"[{self.robot_cfg.gripper_min_width:.3f}, "
                    f"{self.robot_cfg.gripper_max_width:.3f}] m",
                )
            if effort > self.robot_cfg.gripper_max_tendon_force + 1e-9:
                raise TrajectoryError(
                    ERROR_INVALID_GOAL,
                    f"gripper max_effort {effort:.3f} N exceeds actuator limit "
                    f"{self.robot_cfg.gripper_max_tendon_force:.3f} N",
                )
            if timeout_s is None or timeout_s <= 0.0:
                timeout = self.robot_cfg.gripper_default_timeout
            else:
                timeout = float(timeout_s)
            if not math.isfinite(timeout) or timeout <= 0.0 or timeout > 30.0:
                raise TrajectoryError(ERROR_INVALID_GOAL, "gripper timeout is invalid")
            request = GripperCommandRequest(
                goal_id=goal_id,
                position_m=position,
                max_effort_n=effort,
                timeout_s=timeout,
                received_wall_time=time.time(),
            )
            _, fingers = robot_joint_positions(self.robot_map, self.data.qpos)
            width = float(fingers[0] + fingers[1])
            self.gripper_controller.start_goal(request, float(self.data.time), width)
            self._log_event(
                "gripper_goal_submitted",
                {
                    "goal_id": goal_id,
                    "position_m": position,
                    "max_effort_n": effort,
                    "timeout_s": timeout,
                    "start_width_m": width,
                },
            )
            self._condition.notify_all()
            return request

    def wait_gripper_outcome(
        self, goal_id: str, timeout_wall_s: float
    ) -> GripperGoalOutcome | None:
        deadline = time.monotonic() + max(0.0, float(timeout_wall_s))
        with self._condition:
            while True:
                outcome = self.gripper_controller.active_outcome(goal_id)
                if outcome is not None:
                    return outcome
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._condition.wait(timeout=min(remaining, 0.1))

    def cancel_gripper_goal(self, goal_id: str | None = None) -> bool:
        with self._lock:
            active = self.gripper_controller.active_goal_id
            request_time = time.monotonic()
            ok = self.gripper_controller.request_cancel(goal_id)
            if ok and active is not None:
                self._cancel_request_monotonic[active] = request_time
                self._log_event("gripper_cancel_requested", {"goal_id": active})
            return ok

    def gripper_feedback_snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            goal_id = self.gripper_controller.active_goal_id
            if goal_id is None:
                return None
            _, fingers = robot_joint_positions(self.robot_map, self.data.qpos)
            width = float(fingers[0] + fingers[1])
            effort = abs(float(self.data.actuator_force[self.robot_map.gripper_actuator_id]))
            return {
                "goal_id": goal_id,
                "width_m": width,
                "effort_n": effort,
                "state": self.gripper_controller.state,
                "sim_time_s": float(self.data.time),
                "reset_generation": int(self._reset_generation),
            }

    # --------------------------------------------------------- safety/reset
    def trigger_estop_guarded(
        self, reason: str, expected_safety_reset_count: int | None
    ) -> tuple[bool, str, SafetySnapshot]:
        """Atomically reject stale e-stop requests whose reset baseline changed."""
        with self._lock:
            current_count = int(self.safety.reset_count)
            if (
                expected_safety_reset_count is not None
                and int(expected_safety_reset_count) != current_count
            ):
                snapshot = self.safety.snapshot()
                return (
                    False,
                    "stale e-stop request rejected: safety_reset_count changed "
                    f"{int(expected_safety_reset_count)}->{current_count}; "
                    f"current safety state {snapshot.state}",
                    snapshot,
                )
            return True, "", self.trigger_estop(reason)

    def trigger_estop(self, reason: str) -> SafetySnapshot:
        with self._lock:
            self._estop_request_monotonic = time.monotonic()
            self._metrics.estop_latency_s = None
            self._metrics.last_estop_reason = reason
            snapshot = self.safety.trigger_estop(reason, float(self.data.time))
            self.arm_controller.request_estop_stop()
            self.gripper_controller.request_estop_stop()
            self._log_event("estop_requested", {"reason": reason})
            self._condition.notify_all()
            return snapshot

    def reset_safety(self, reason: str) -> tuple[bool, str]:
        with self._lock:
            _, arm_v = robot_joint_velocities(self.robot_map, self.data.qvel)
            _, finger_v = robot_joint_velocities(self.robot_map, self.data.qvel)
            goals_inactive = (
                self.arm_controller.active_goal_id is None
                and self.gripper_controller.active_goal_id is None
            )
            stopped = (
                float(np.max(np.abs(arm_v))) <= 0.05 and float(np.max(np.abs(finger_v))) <= 0.01
            )
            no_contact_faults = not self._last_contact_summary.faults
            safe_condition = bool(goals_inactive and stopped and no_contact_faults)
            ok, message = self.safety.reset(reason, safe_condition, float(self.data.time))
            if ok:
                self.arm_controller.release_estop_stop()
                self.gripper_controller.release_estop_stop()
                self._estop_request_monotonic = None
                self._log_event("safety_reset", {"reason": reason, "message": message})
            else:
                self._log_event("safety_reset_rejected", {"reason": reason, "message": message})
            self._condition.notify_all()
            return ok, message

    def reset(
        self,
        scenario_name: str | None = None,
        seed: int | None = None,
        *,
        preserve_clock: bool | None = None,
        increment_generation: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            self._eval_gripper_release_until_sim_s = -1.0
            self._eval_gripper_release_width_m = 0.08
            old_time = float(self.data.time)
            old_generation = int(self._reset_generation)
            old_model_version = int(self._model_version)
            new_name = scenario_name or self._scenario_name
            new_seed = int(self._seed if seed is None else seed)
            same_scenario = new_name == self._scenario_name and new_seed == int(self._seed)
            if preserve_clock is None:
                preserve_clock = self._preserve_clock_default
            active_arm = self.arm_controller.active_goal_id
            active_gripper = self.gripper_controller.active_goal_id
            arm_q, _ = robot_joint_positions(self.robot_map, self.data.qpos)
            _, fingers = robot_joint_positions(self.robot_map, self.data.qpos)
            self.arm_controller.reset(old_time, arm_q)
            self.gripper_controller.reset(old_time, fingers)
            if active_arm is not None:
                outcome = self.arm_controller.active_outcome(active_arm)
                if outcome is not None:
                    self._log_event("arm_goal_outcome", outcome.as_dict())
            if active_gripper is not None:
                outcome = self.gripper_controller.active_outcome(active_gripper)
                if outcome is not None:
                    self._log_event("gripper_goal_outcome", outcome.as_dict())
            self._scenario_name = new_name
            self._seed = new_seed
            reset_time = old_time if preserve_clock else 0.0
            if increment_generation:
                self._reset_generation += 1
            if same_scenario:
                # Reuse the compiled model for deterministic same-scenario
                # resets; rebuilding the MJCF model can block the physics loop
                # for close to the monitor's stale-state timeout under load.
                self._apply_initial_state(reset_time=reset_time)
                self._model_version += 1
                self._last_contact_summary = ContactSummary()
                self._last_arm_output = None
                self._last_gripper_output = None
            else:
                self._build_world(initial=False, reset_time=reset_time)
            new_arm_q, new_fingers = robot_joint_positions(self.robot_map, self.data.qpos)
            self.arm_controller.reset(float(self.data.time), new_arm_q)
            self.gripper_controller.reset(float(self.data.time), new_fingers)
            self.safety.on_scenario_reset(old_time)
            if self.safety.estop_latched:
                self.arm_controller.request_estop_stop()
                self.gripper_controller.request_estop_stop()
            self._metrics.resets += 1
            self._metrics.estop_latency_s = None
            self._cancel_request_monotonic.clear()
            self._condition.notify_all()
            self._last_reset_report = {
                "success": True,
                "message": (
                    f"scenario {self._scenario_name!r} seed {self._seed} reset "
                    f"(generation {old_generation}->{self._reset_generation})"
                ),
                "scenario_name": self._scenario_name,
                "scenario_id": self._scenario_name,
                "seed": int(self._seed),
                "scenario_hash": self.scenario_hash,
                "config_hash": self.config_hash,
                "reset_generation": int(self._reset_generation),
                "previous_generation": old_generation,
                "sim_time_s": float(self.data.time),
                "clock_preserved": bool(preserve_clock),
                "model_version": int(self._model_version),
                "previous_model_version": old_model_version,
                "active_arm_goal_canceled": active_arm,
                "active_gripper_goal_canceled": active_gripper,
                "safety_state": self.safety.state,
                "estop_latched": self.safety.estop_latched,
            }
            return dict(self._last_reset_report)

    # -------------------------------------------- evaluation-only fault hooks
    def _movable_object(self, object_id: str) -> tuple[Any, int, int, int]:
        target = str(object_id)
        for obj in self.scenario.objects:
            if obj.object_id != target:
                continue
            if obj.static:
                raise ValueError(f"object {target!r} is static and cannot be displaced")
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, target)
            if body_id < 0:
                raise ValueError(f"object body {target!r} missing from model")
            joint_start = int(self.model.body_jntadr[body_id])
            joint_count = int(self.model.body_jntnum[body_id])
            for joint in range(joint_start, joint_start + joint_count):
                if int(self.model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    return (
                        obj,
                        int(self.model.jnt_qposadr[joint]),
                        int(self.model.jnt_dofadr[joint]),
                        body_id,
                    )
            raise ValueError(f"object {target!r} has no free joint")
        raise ValueError(f"unknown scenario object {target!r}")

    def eval_displace_object(
        self,
        object_id: str,
        position_m: Any,
        orientation_xyzw: Any | None = None,
    ) -> dict[str, Any]:
        """Evaluation-only physical displacement; never used by autonomous paths."""

        position = [float(v) for v in position_m]
        if len(position) != 3 or any(not math.isfinite(v) for v in position):
            raise ValueError("position_m must contain three finite values")
        with self._lock:
            obj, qpos_adr, dof_adr, body_id = self._movable_object(object_id)
            orientation_xyzw_out = list(orientation_xyzw) if orientation_xyzw is not None else None
            if orientation_xyzw_out is not None:
                if len(orientation_xyzw_out) != 4 or any(
                    not math.isfinite(float(v)) for v in orientation_xyzw_out
                ):
                    raise ValueError("orientation_xyzw must contain four finite values")
                x, y, z, w = (float(v) for v in orientation_xyzw_out)
                norm = math.sqrt(x * x + y * y + z * z + w * w)
                if norm <= 1e-12:
                    raise ValueError("orientation_xyzw must be non-zero")
                x, y, z, w = x / norm, y / norm, z / norm, w / norm
                self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = np.asarray([w, x, y, z], dtype=float)
            else:
                quat_wxyz = self.data.qpos[qpos_adr + 3 : qpos_adr + 7].copy()
                w, x, y, z = (float(v) for v in quat_wxyz)
                orientation_xyzw_out = [x, y, z, w]
            self.data.qpos[qpos_adr : qpos_adr + 3] = np.asarray(position, dtype=float)
            self.data.qvel[dof_adr : dof_adr + 6] = 0.0
            mujoco.mj_forward(self.model, self.data)
            self._log_event(
                "eval_displace_object",
                {"object_id": str(object_id), "position_m": position},
            )
            return {
                "object_id": str(object_id),
                "position_m": [float(v) for v in self.data.qpos[qpos_adr : qpos_adr + 3]],
                "orientation_xyzw": [float(v) for v in orientation_xyzw_out],
                "sim_time_s": float(self.data.time),
                "reset_generation": int(self._reset_generation),
            }

    def eval_set_object_velocity(
        self,
        object_id: str,
        *,
        linear_velocity_m_s: Any | None = None,
        angular_velocity_rad_s: Any | None = None,
    ) -> dict[str, Any]:
        """Evaluation-only velocity disturbance for a free-joint object."""

        with self._lock:
            _obj, _qpos_adr, dof_adr, body_id = self._movable_object(object_id)
            if linear_velocity_m_s is not None:
                linear = [float(v) for v in linear_velocity_m_s]
                if len(linear) != 3 or any(not math.isfinite(v) for v in linear):
                    raise ValueError("linear_velocity_m_s must contain three finite values")
                # MuJoCo free-joint qvel layout: first 3 angular, next 3 linear.
                self.data.qvel[dof_adr + 3 : dof_adr + 6] = np.asarray(linear, dtype=float)
            if angular_velocity_rad_s is not None:
                angular = [float(v) for v in angular_velocity_rad_s]
                if len(angular) != 3 or any(not math.isfinite(v) for v in angular):
                    raise ValueError("angular_velocity_rad_s must contain three finite values")
                self.data.qvel[dof_adr : dof_adr + 3] = np.asarray(angular, dtype=float)
            velocity_world = np.zeros(6)
            mujoco.mj_objectVelocity(
                self.model,
                self.data,
                mujoco.mjtObj.mjOBJ_BODY,
                body_id,
                velocity_world,
                0,
            )
            mujoco.mj_forward(self.model, self.data)
            return {
                "object_id": str(object_id),
                "angular_velocity_rad_s": [float(v) for v in velocity_world[:3]],
                "linear_velocity_m_s": [float(v) for v in velocity_world[3:]],
                "sim_time_s": float(self.data.time),
                "reset_generation": int(self._reset_generation),
            }

    def eval_request_gripper_release(
        self, *, duration_s: float = 0.6, width_m: float = 0.08
    ) -> dict[str, Any]:
        """Evaluation-only temporary gripper-open override (controlled slip/contact loss)."""

        duration = float(duration_s)
        width = float(width_m)
        if not math.isfinite(duration) or duration <= 0.0 or duration > 5.0:
            raise ValueError("duration_s must be in (0, 5]")
        if not math.isfinite(width) or width < 0.0 or width > self.robot_cfg.gripper_max_width:
            raise ValueError("width_m is outside gripper range")
        with self._lock:
            self._eval_gripper_release_until_sim_s = float(self.data.time) + duration
            self._eval_gripper_release_width_m = width
            self._log_event(
                "eval_gripper_release",
                {"duration_s": duration, "width_m": width},
            )
            return {
                "requested_duration_s": duration,
                "width_m": width,
                "until_sim_time_s": self._eval_gripper_release_until_sim_s,
                "sim_time_s": float(self.data.time),
                "reset_generation": int(self._reset_generation),
            }

    def clear_eval_fault_state(self) -> None:
        with self._lock:
            self._eval_gripper_release_until_sim_s = -1.0
            self._eval_gripper_release_width_m = 0.08

    # --------------------------------------------------- privileged evaluation
    def ground_truth_snapshot(self, object_ids: list[str] | None = None) -> dict[str, Any]:
        """Privileged ground-truth object state. Evaluation use only (D7)."""
        with self._lock:
            requested = set(object_ids) if object_ids else None
            objects: list[dict[str, Any]] = []
            for obj in self.scenario.objects:
                if requested is not None and obj.object_id not in requested:
                    continue
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, obj.object_id)
                position = np.asarray(self.data.xpos[body_id], dtype=float).copy()
                orientation = quat_wxyz_to_xyzw(self.data.xquat[body_id])
                velocity_world = np.zeros(6)
                mujoco.mj_objectVelocity(
                    self.model,
                    self.data,
                    mujoco.mjtObj.mjOBJ_BODY,
                    body_id,
                    velocity_world,
                    0,
                )
                objects.append(
                    {
                        "object_id": obj.object_id,
                        "label": obj.label,
                        "category": obj.category,
                        "static": bool(obj.static),
                        "pose": {
                            "position_m": [float(v) for v in position],
                            "orientation_xyzw": [float(v) for v in orientation],
                        },
                        "velocity": {
                            "angular_rad_s": [float(v) for v in velocity_world[:3]],
                            "linear_m_s": [float(v) for v in velocity_world[3:]],
                        },
                        "geometry": {
                            **{
                                k: (list(v) if isinstance(v, tuple) else v)
                                for k, v in obj.params.items()
                            },
                            "kind": obj.kind,
                        },
                    }
                )
            return {
                "sim_time_s": float(self.data.time),
                "reset_generation": int(self._reset_generation),
                "scenario_name": self.scenario.name,
                "scenario_id": self.scenario.name,
                "seed": int(self.scenario.seed),
                "scenario_hash": self.scenario.scenario_hash,
                "config_hash": self.config_hash,
                "objects": objects,
                "target_regions": [
                    region.canonical_dict() for region in self.scenario.target_regions
                ],
            }

    def object_names(self) -> tuple[str, ...]:
        return tuple(obj.object_id for obj in self.scenario.objects)

    # ------------------------------------------------------------- diagnostics
    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            _, finger_pos = robot_joint_positions(self.robot_map, self.data.qpos)
            width = float(finger_pos[0] + finger_pos[1])
            effort = abs(float(self.data.actuator_force[self.robot_map.gripper_actuator_id]))
            last_arm_metrics = (
                self.arm_controller.last_metrics.as_dict()
                if self.arm_controller.last_metrics is not None
                else None
            )
            return {
                "simulation_state": "RUNNING",
                "scenario": self._scenario_name,
                "seed": int(self._seed),
                "scenario_hash": self.scenario_hash,
                "config_hash": self.config_hash,
                "sim_time_s": float(self.data.time),
                "timestep_s": float(self.model.opt.timestep),
                "physics_steps": int(self._metrics.physics_steps),
                "control_steps": int(self._metrics.control_steps),
                "reset_generation": int(self._reset_generation),
                "model_version": int(self._model_version),
                "arm_controller_state": self.arm_controller.state,
                "active_arm_goal_id": self.arm_controller.active_goal_id,
                "gripper_controller_state": self.gripper_controller.state,
                "active_gripper_goal_id": self.gripper_controller.active_goal_id,
                "gripper_width_m": width,
                "gripper_effort_n": effort,
                "safety": {
                    "state": self.safety.state,
                    "estop_engaged": self.safety.estop_latched,
                    "active_faults": list(self.safety.snapshot().active_faults),
                    "estop_latency_s": self._metrics.estop_latency_s,
                    "cancel_latency_s": self._metrics.last_cancel_latency_s,
                },
                "contacts": self._last_contact_summary.as_dict(),
                "last_arm_metrics": last_arm_metrics,
                "estop_latency_s": self._metrics.estop_latency_s,
                "max_estop_latency_s": self._metrics.max_estop_latency_s,
                "last_cancel_latency_s": self._metrics.last_cancel_latency_s,
                "max_cancel_latency_s": self._metrics.max_cancel_latency_s,
            }
