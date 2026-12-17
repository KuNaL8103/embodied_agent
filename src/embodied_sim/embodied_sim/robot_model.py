"""Verified mapping between the MuJoCo Menagerie Franka Panda model and ROS interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from .configuration import ConfigError, RobotConfig


@dataclass(frozen=True)
class RobotModelMap:
    arm_joint_ids: tuple[int, ...]
    gripper_joint_ids: tuple[int, int]
    arm_qpos_indices: tuple[int, ...]
    gripper_qpos_indices: tuple[int, int]
    arm_dof_indices: tuple[int, ...]
    gripper_dof_indices: tuple[int, int]
    arm_actuator_ids: tuple[int, ...]
    gripper_actuator_id: int
    hand_body_id: int
    arm_body_ids: tuple[int, ...]
    finger_body_ids: tuple[int, int]
    table_body_id: int
    camera_id: int
    home_qpos: np.ndarray
    home_ctrl: np.ndarray
    joint_position_limits: np.ndarray
    joint_velocity_limits: np.ndarray
    joint_acceleration_limits: np.ndarray
    joint_effort_limits: np.ndarray


def _id(model: mujoco.MjModel, obj_type: int, name: str, kind: str) -> int:
    found = mujoco.mj_name2id(model, obj_type, name)
    if found < 0:
        raise ConfigError(f"required {kind} {name!r} is missing from the MuJoCo model")
    return int(found)


def resolve_robot_map(
    model: mujoco.MjModel,
    robot_cfg: RobotConfig,
    camera_name: str,
) -> RobotModelMap:
    """Resolve and cross-check all name/index mappings against the compiled model."""
    if model.nq < 9 or model.nv < 9 or model.nu < 8:
        raise ConfigError(
            f"unexpected model dimensions nq={model.nq}, nv={model.nv}, nu={model.nu}; "
            "expected at least 9 joint coordinates and 8 actuators"
        )
    arm_joint_ids = tuple(
        _id(model, mujoco.mjtObj.mjOBJ_JOINT, name, "joint") for name in robot_cfg.mjcf_joint_names
    )
    gripper_joint_ids = tuple(
        _id(model, mujoco.mjtObj.mjOBJ_JOINT, name, "joint")
        for name in robot_cfg.mjcf_gripper_joints
    )
    if len(set(arm_joint_ids)) != 7 or len(set(gripper_joint_ids)) != 2:
        raise ConfigError("joint mapping contains duplicates")
    for joint_id in arm_joint_ids:
        if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise ConfigError("arm joint is not a hinge joint in the MJCF model")
    for joint_id in gripper_joint_ids:
        if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_SLIDE):
            raise ConfigError("gripper joint is not a slide joint in the MJCF model")
    arm_qpos = tuple(int(model.jnt_qposadr[j]) for j in arm_joint_ids)
    gripper_qpos = tuple(int(model.jnt_qposadr[j]) for j in gripper_joint_ids)
    arm_dof = tuple(int(model.jnt_dofadr[j]) for j in arm_joint_ids)
    gripper_dof = tuple(int(model.jnt_dofadr[j]) for j in gripper_joint_ids)
    arm_actuators = tuple(
        _id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name, "actuator")
        for name in robot_cfg.arm_actuators
    )
    gripper_actuator = _id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, robot_cfg.gripper_actuator, "actuator"
    )
    for actuator_id in arm_actuators:
        target_joint = int(model.actuator_trnid[actuator_id, 0])
        if target_joint not in arm_joint_ids:
            raise ConfigError(
                f"arm actuator {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)} "
                "does not drive an arm joint"
            )
    tendon_id = int(model.actuator_trnid[gripper_actuator, 0])
    tendon_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TENDON, tendon_id)
    if tendon_name != robot_cfg.gripper_tendon:
        raise ConfigError(
            f"gripper actuator drives tendon {tendon_name!r}, expected {robot_cfg.gripper_tendon!r}"
        )
    hand_body_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, "hand", "body")
    arm_body_ids = tuple(_id(model, mujoco.mjtObj.mjOBJ_BODY, f"link{i}", "body") for i in range(8))
    finger_body_ids = (
        _id(model, mujoco.mjtObj.mjOBJ_BODY, "left_finger", "body"),
        _id(model, mujoco.mjtObj.mjOBJ_BODY, "right_finger", "body"),
    )
    table_body_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, "table", "body")
    camera_id = _id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name, "camera")

    # Verify joint limits in MJCF match configured physical limits.
    mjcf_limits = np.asarray(model.jnt_range, dtype=float)
    configured_limits = np.asarray(robot_cfg.joint_position_limits, dtype=float)
    for index, joint_id in enumerate(arm_joint_ids):
        if not bool(model.jnt_limited[joint_id]):
            raise ConfigError(f"arm joint {robot_cfg.mjcf_joint_names[index]!r} is not limited")
        mjcf_range = mjcf_limits[joint_id]
        if not np.allclose(mjcf_range, configured_limits[index], atol=1e-4):
            raise ConfigError(
                f"configured limits for {robot_cfg.mjcf_joint_names[index]!r} {configured_limits[index]} "
                f"do not match MJCF range {mjcf_range}"
            )
    home_qpos = np.zeros(model.nq, dtype=float)
    key_id = _id(model, mujoco.mjtObj.mjOBJ_KEY, robot_cfg.home_keyframe, "keyframe")
    key_qpos = np.asarray(model.key_qpos[key_id], dtype=float)
    for index, qpos_index in enumerate(arm_qpos):
        home_qpos[qpos_index] = float(robot_cfg.home_arm_qpos[index])
        if (
            qpos_index < key_qpos.size
            and abs(float(key_qpos[qpos_index]) - float(robot_cfg.home_arm_qpos[index])) > 1e-4
        ):
            raise ConfigError("configured home arm qpos does not match MJCF home keyframe")
    for index, qpos_index in enumerate(gripper_qpos):
        home_qpos[qpos_index] = float(robot_cfg.home_gripper_qpos[index])
        if (
            qpos_index < key_qpos.size
            and abs(float(key_qpos[qpos_index]) - float(robot_cfg.home_gripper_qpos[index])) > 1e-4
        ):
            raise ConfigError("configured home gripper qpos does not match MJCF home keyframe")
    home_ctrl = np.zeros(model.nu, dtype=float)
    key_ctrl = np.asarray(model.key_ctrl[key_id], dtype=float)
    for index, actuator_id in enumerate(arm_actuators):
        home_ctrl[actuator_id] = float(robot_cfg.home_arm_qpos[index])
    home_width = float(sum(robot_cfg.home_gripper_qpos))
    span = robot_cfg.gripper_max_width - robot_cfg.gripper_min_width
    ctrl_low, ctrl_high = robot_cfg.gripper_ctrl_range
    normalized = (home_width - robot_cfg.gripper_min_width) / span
    home_ctrl[gripper_actuator] = ctrl_low + normalized * (ctrl_high - ctrl_low)
    if key_ctrl.size == model.nu:
        if abs(float(key_ctrl[gripper_actuator]) - home_ctrl[gripper_actuator]) > 1e-2:
            raise ConfigError("configured home gripper command does not match MJCF home keyframe")
        for actuator_id in arm_actuators:
            if abs(float(key_ctrl[actuator_id]) - home_ctrl[actuator_id]) > 1e-4:
                raise ConfigError("configured home arm command does not match MJCF home keyframe")
    return RobotModelMap(
        arm_joint_ids=arm_joint_ids,
        gripper_joint_ids=(int(gripper_joint_ids[0]), int(gripper_joint_ids[1])),
        arm_qpos_indices=(int(arm_qpos[0]),) + tuple(int(v) for v in arm_qpos[1:]),
        gripper_qpos_indices=(int(gripper_qpos[0]), int(gripper_qpos[1])),
        arm_dof_indices=(int(arm_dof[0]),) + tuple(int(v) for v in arm_dof[1:]),
        gripper_dof_indices=(int(gripper_dof[0]), int(gripper_dof[1])),
        arm_actuator_ids=(int(arm_actuators[0]),) + tuple(int(v) for v in arm_actuators[1:]),
        gripper_actuator_id=int(gripper_actuator),
        hand_body_id=int(hand_body_id),
        arm_body_ids=arm_body_ids,
        finger_body_ids=finger_body_ids,
        table_body_id=int(table_body_id),
        camera_id=int(camera_id),
        home_qpos=home_qpos,
        home_ctrl=home_ctrl,
        joint_position_limits=configured_limits,
        joint_velocity_limits=np.asarray(robot_cfg.joint_velocity_limits, dtype=float),
        joint_acceleration_limits=np.asarray(robot_cfg.joint_acceleration_limits, dtype=float),
        joint_effort_limits=np.asarray(robot_cfg.joint_effort_limits, dtype=float),
    )


def joint_state_names(robot_cfg: RobotConfig) -> list[str]:
    """ROS joint_states names in the fixed arm + fingers order."""
    return list(robot_cfg.ros_joint_names) + list(robot_cfg.ros_gripper_joints)


def robot_joint_positions(
    model_map: RobotModelMap, qpos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    arm = np.asarray(qpos[list(model_map.arm_qpos_indices)], dtype=float)
    fingers = np.asarray(qpos[list(model_map.gripper_qpos_indices)], dtype=float)
    return arm, fingers


def robot_joint_velocities(
    model_map: RobotModelMap, qvel: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    arm = np.asarray(qvel[list(model_map.arm_dof_indices)], dtype=float)
    fingers = np.asarray(qvel[list(model_map.gripper_dof_indices)], dtype=float)
    return arm, fingers


def tcp_pose_from_hand(
    hand_position: np.ndarray,
    hand_rotation: np.ndarray,
    tcp_offset_in_hand: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return TCP position, rotation matrix, and 4x4 transform in world coordinates."""
    offset = np.asarray(tcp_offset_in_hand, dtype=float)
    position = (
        np.asarray(hand_position, dtype=float)
        + np.asarray(hand_rotation, dtype=float).reshape(3, 3) @ offset
    )
    rotation = np.asarray(hand_rotation, dtype=float).reshape(3, 3)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = position
    return position, rotation, transform


def robot_summary(model: mujoco.MjModel, model_map: RobotModelMap) -> dict[str, Any]:
    def name(obj_type: int, idx: int) -> str:
        return mujoco.mj_id2name(model, obj_type, idx) or f"unnamed_{idx}"

    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "arm_joints": [name(mujoco.mjtObj.mjOBJ_JOINT, j) for j in model_map.arm_joint_ids],
        "gripper_joints": [name(mujoco.mjtObj.mjOBJ_JOINT, j) for j in model_map.gripper_joint_ids],
        "arm_actuators": [
            name(mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in model_map.arm_actuator_ids
        ],
        "gripper_actuator": name(mujoco.mjtObj.mjOBJ_ACTUATOR, model_map.gripper_actuator_id),
        "arm_qpos_indices": list(model_map.arm_qpos_indices),
        "gripper_qpos_indices": list(model_map.gripper_qpos_indices),
        "arm_dof_indices": list(model_map.arm_dof_indices),
        "gripper_dof_indices": list(model_map.gripper_dof_indices),
        "hand_body_id": model_map.hand_body_id,
        "table_body_id": model_map.table_body_id,
    }
