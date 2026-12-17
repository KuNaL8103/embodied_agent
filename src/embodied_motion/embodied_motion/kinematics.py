"""Isolated Franka Panda forward kinematics and TCP Jacobians."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from embodied_sim.configuration import RobotConfig, load_robot_config

from .planning_types import FailureReason, Pose, orientation_error_rad


class KinematicsError(ValueError):
    """Invalid kinematic query or configuration."""

    def __init__(self, message: str, reason: FailureReason = FailureReason.INVALID_INPUT):
        super().__init__(message)
        self.reason = reason


class RobotKinematics:
    """Reusable seven-joint Panda kinematics backed by an isolated Menagerie model."""

    def __init__(
        self,
        robot_cfg: RobotConfig | None = None,
        *,
        config_dir: Path | str | None = None,
        model_path: Path | str | None = None,
    ) -> None:
        self.robot_cfg = robot_cfg or load_robot_config(
            Path(config_dir) if config_dir is not None else None
        )
        path = Path(model_path) if model_path is not None else Path(self.robot_cfg.model_path)
        if not path.is_file():
            raise KinematicsError(
                f"Franka Panda model not found at {path}; run scripts/fetch_assets.sh first",
                FailureReason.INVALID_SCENE,
            )
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.arm_joint_ids = tuple(self._joint_id(name) for name in self.robot_cfg.mjcf_joint_names)
        self.gripper_joint_ids = tuple(
            self._joint_id(name) for name in self.robot_cfg.mjcf_gripper_joints
        )
        self.arm_qpos_indices = tuple(int(self.model.jnt_qposadr[j]) for j in self.arm_joint_ids)
        self.gripper_qpos_indices = tuple(
            int(self.model.jnt_qposadr[j]) for j in self.gripper_joint_ids
        )
        self.arm_dof_indices = tuple(int(self.model.jnt_dofadr[j]) for j in self.arm_joint_ids)
        self._hand_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand"))
        if self._hand_body_id < 0:
            raise KinematicsError("MuJoCo Panda model is missing the 'hand' body")
        if self.model.nq < 9 or self.model.nv < 9:
            raise KinematicsError("unexpected Panda model dimensions")
        self.joint_position_limits = np.asarray(self.robot_cfg.joint_position_limits, dtype=float)
        self.joint_velocity_limits = np.asarray(self.robot_cfg.joint_velocity_limits, dtype=float)
        self.joint_acceleration_limits = np.asarray(
            self.robot_cfg.joint_acceleration_limits, dtype=float
        )
        self.tcp_offset_in_hand = np.asarray(self.robot_cfg.tcp_offset_in_hand, dtype=float)
        self.base_frame = self.robot_cfg.base_frame
        self.tcp_frame = self.robot_cfg.tcp_frame
        self._last_qpos = np.zeros(self.model.nq, dtype=float)

    def _joint_id(self, name: str) -> int:
        joint_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name))
        if joint_id < 0:
            raise KinematicsError(f"MuJoCo Panda model is missing joint {name!r}")
        return joint_id

    def validate_configuration(
        self,
        joint_positions: Any,
        *,
        check_limits: bool = True,
        tolerance: float = 1e-6,
        reason: FailureReason = FailureReason.INVALID_INPUT,
    ) -> np.ndarray:
        try:
            q = np.asarray(joint_positions, dtype=float)
        except (TypeError, ValueError) as exc:
            raise KinematicsError(f"joint configuration is not numeric: {exc}", reason) from exc
        if q.shape != (7,):
            raise KinematicsError(
                f"joint configuration must have shape (7,), got {q.shape}", reason
            )
        if not np.isfinite(q).all():
            raise KinematicsError("joint configuration contains non-finite values", reason)
        if check_limits:
            low = self.joint_position_limits[:, 0] - tolerance
            high = self.joint_position_limits[:, 1] + tolerance
            if np.any(q < low) or np.any(q > high):
                index = int(np.argmax((q < low) | (q > high)))
                raise KinematicsError(
                    f"joint {index + 1} value {q[index]:.5f} rad is outside limits "
                    f"[{self.joint_position_limits[index, 0]:.5f}, "
                    f"{self.joint_position_limits[index, 1]:.5f}]",
                    FailureReason.JOINT_LIMIT_VIOLATION,
                )
        return q.copy()

    def _set_state(self, q: np.ndarray, gripper_width_m: float = 0.08) -> None:
        width = float(gripper_width_m)
        if not math.isfinite(width) or width < 0.0 or width > 0.08 + 1e-9:
            raise KinematicsError(f"invalid gripper width {gripper_width_m!r}")
        qpos = np.zeros(self.model.nq, dtype=float)
        for index, qpos_index in enumerate(self.arm_qpos_indices):
            qpos[qpos_index] = float(q[index])
        for qpos_index in self.gripper_qpos_indices:
            qpos[qpos_index] = 0.5 * width
        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        # mj_kinematics updates body/geom pose; mj_comPos is needed for Jacobians and
        # center-of-mass-dependent quantities.
        mujoco.mj_comPos(self.model, self.data)

    def forward_kinematics(
        self,
        joint_positions: Any,
        *,
        frame: str | None = None,
        gripper_width_m: float = 0.08,
        check_limits: bool = True,
    ) -> Pose:
        """Return the TCP (or hand) pose in the robot-base/world frame."""
        requested = self.tcp_frame if frame is None else str(frame)
        if requested not in (self.tcp_frame, "tcp", "panda_hand", "hand"):
            raise KinematicsError(
                f"unsupported FK frame {requested!r}", FailureReason.INVALID_FRAME
            )
        q = self.validate_configuration(joint_positions, check_limits=check_limits)
        self._set_state(q, gripper_width_m)
        hand_position = np.asarray(self.data.xpos[self._hand_body_id], dtype=float).copy()
        hand_rotation = np.asarray(self.data.xmat[self._hand_body_id], dtype=float).reshape(3, 3)
        if requested in ("panda_hand", "hand"):
            position = hand_position
            rotation = hand_rotation
        else:
            position = hand_position + hand_rotation @ self.tcp_offset_in_hand
            rotation = hand_rotation
        if not np.isfinite(position).all() or not np.isfinite(rotation).all():
            raise KinematicsError("non-finite forward kinematics result", FailureReason.NONFINITE)
        return Pose.from_matrix(position, rotation)

    def tcp_jacobian(
        self,
        joint_positions: Any,
        *,
        gripper_width_m: float = 0.08,
        check_limits: bool = True,
    ) -> np.ndarray:
        """Return the 6x7 TCP Jacobian [linear; angular] in world coordinates.

        Rows 0-2 map joint velocities to the TCP linear velocity in world frame.
        Rows 3-5 map joint velocities to the hand/TCP angular velocity in world
        frame. Only the seven arm joints are included.
        """
        q = self.validate_configuration(joint_positions, check_limits=check_limits)
        self._set_state(q, gripper_width_m)
        hand_position = np.asarray(self.data.xpos[self._hand_body_id], dtype=float)
        hand_rotation = np.asarray(self.data.xmat[self._hand_body_id], dtype=float).reshape(3, 3)
        tcp_position = hand_position + hand_rotation @ self.tcp_offset_in_hand
        jac_translation = np.zeros((3, self.model.nv), dtype=float)
        jac_rotation = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jac(
            self.model,
            self.data,
            jac_translation,
            jac_rotation,
            tcp_position,
            self._hand_body_id,
        )
        columns = list(self.arm_dof_indices)
        jacobian = np.vstack([jac_translation[:, columns], jac_rotation[:, columns]])
        if not np.isfinite(jacobian).all():
            raise KinematicsError("non-finite TCP Jacobian", FailureReason.NONFINITE)
        return jacobian

    @staticmethod
    def pose_error(current: Pose, target: Pose) -> tuple[float, float]:
        position_error = float(np.linalg.norm(current.position - target.position))
        rotation_error = orientation_error_rad(current.rotation_matrix(), target.rotation_matrix())
        return position_error, rotation_error

    def tcp_jacobian_singular_values(self, joint_positions: Any) -> np.ndarray:
        jacobian = self.tcp_jacobian(joint_positions)
        return np.linalg.svd(jacobian, compute_uv=False)

    def manipulability(self, joint_positions: Any) -> float:
        singular_values = self.tcp_jacobian_singular_values(joint_positions)
        return float(np.prod(singular_values))

    def jacobian_condition_number(self, joint_positions: Any) -> float:
        singular_values = self.tcp_jacobian_singular_values(joint_positions)
        smallest = float(singular_values[-1])
        if smallest <= 0.0:
            return float("inf")
        return float(singular_values[0] / smallest)

    def home_configuration(self) -> np.ndarray:
        return np.asarray(self.robot_cfg.home_arm_qpos, dtype=float).copy()

    def summary(self) -> dict[str, Any]:
        return {
            "base_frame": self.base_frame,
            "tcp_frame": self.tcp_frame,
            "arm_joint_names_mjcf": list(self.robot_cfg.mjcf_joint_names),
            "arm_joint_names_ros": list(self.robot_cfg.ros_joint_names),
            "arm_qpos_indices": list(self.arm_qpos_indices),
            "arm_dof_indices": list(self.arm_dof_indices),
            "gripper_qpos_indices": list(self.gripper_qpos_indices),
            "tcp_offset_in_hand_m": [float(v) for v in self.tcp_offset_in_hand],
            "joint_position_limits_rad": self.joint_position_limits.tolist(),
            "joint_velocity_limits_rad_s": self.joint_velocity_limits.tolist(),
            "joint_acceleration_limits_rad_s2": self.joint_acceleration_limits.tolist(),
        }
