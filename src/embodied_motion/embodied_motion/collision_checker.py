"""Isolated MuJoCo collision model and geometric clearance checking."""

from __future__ import annotations

import math
import xml.sax.saxutils as saxutils
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from embodied_sim.configuration import RobotConfig
from embodied_sim.transforms import matrix_to_quat_xyzw, quat_xyzw_to_wxyz

from .collision_objects import (
    AllowedContactPolicy,
    CarriedObjectAttachment,
    CollisionObject,
    CollisionObjectError,
)
from .configuration import CollisionConfig, MotionConfig, TableGeometryConfig
from .kinematics import KinematicsError
from .planning_types import (
    CollisionCheckResult,
    FailureReason,
    GeometryType,
    PathValidationResult,
)

_ROBOT_BODY_NAMES = (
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
)


def _fmt(value: float) -> str:
    return f"{float(value):.12g}"


def _vec(values: tuple[float, ...] | list[float] | np.ndarray) -> str:
    return " ".join(_fmt(v) for v in values)


def _object_geom_xml(name: str, obj: CollisionObject) -> str:
    padding = obj.effective_padding_m
    if obj.geometry_type in (GeometryType.BOX, GeometryType.OBB):
        assert obj.size_m is not None
        half = [0.5 * float(v) + padding for v in obj.size_m]
        if any(v <= 0.0 for v in half):
            raise CollisionObjectError("padded box geometry collapsed to non-positive size")
        return f'<geom name="{name}_geom" type="box" size="{_vec(half)}"/>'
    if obj.geometry_type is GeometryType.SPHERE:
        assert obj.radius_m is not None
        radius = float(obj.radius_m) + padding
        return f'<geom name="{name}_geom" type="sphere" size="{_fmt(radius)}"/>'
    if obj.geometry_type is GeometryType.CYLINDER:
        assert obj.radius_m is not None and obj.height_m is not None
        radius = float(obj.radius_m) + padding
        half_height = 0.5 * float(obj.height_m) + padding
        return (
            f'<geom name="{name}_geom" type="cylinder" size="{_fmt(radius)} {_fmt(half_height)}"/>'
        )
    raise CollisionObjectError(f"unsupported collision geometry {obj.geometry_type!r}")


def _frame_rotation_xyzw(frame_id: str) -> tuple[float, float, float, float]:
    del frame_id
    # world, panda_link0 and robot_base coincide at identity in the pinned
    # Menagerie simulation model; this identity is asserted by architecture tests.
    return (0.0, 0.0, 0.0, 1.0)


def build_planning_xml(
    robot_cfg: RobotConfig,
    table: TableGeometryConfig,
    objects: list[CollisionObject],
    carried: CarriedObjectAttachment | None,
) -> tuple[str, dict[str, str]]:
    model_path = Path(robot_cfg.model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Franka Panda model not found at {model_path}; run scripts/fetch_assets.sh first"
        )
    mesh_dir = model_path.parent / "assets"
    if not mesh_dir.is_dir():
        raise FileNotFoundError(f"Franka Panda mesh directory not found: {mesh_dir}")
    object_xml: list[str] = []
    object_names: dict[str, str] = {}
    for index, obj in enumerate(objects):
        xml_name = f"motion_obj_{index}"
        object_names[obj.object_id] = xml_name
        quat_wxyz = quat_xyzw_to_wxyz(obj.orientation_xyzw)
        geom = _object_geom_xml(xml_name, obj)
        object_xml.append(
            f'    <body name="{xml_name}_body" pos="{_vec(obj.position_m)}" '
            f'quat="{_vec(quat_wxyz)}">{geom}</body>'
        )
    carried_xml: list[str] = []
    if carried is not None:
        obj = carried.collision_object
        geom = _object_geom_xml("motion_carried", obj)
        # A static world child whose pose is updated in the isolated planning model
        # to follow the TCP attachment transform during collision checks.
        carried_xml.append(
            f'    <body name="motion_carried_body" pos="0 0 0" quat="1 0 0 0">{geom}</body>'
        )
    xml = f"""<mujoco model="embodied_motion_planning_scene">
  <include file={saxutils.quoteattr(str(model_path))}/>
  <compiler angle="radian" meshdir={saxutils.quoteattr(str(mesh_dir))} autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <body name="planning_table_body" pos="{_vec(table.position_m)}" quat="1 0 0 0">
      <geom name="planning_table_geom" type="box" size="{_vec(table.half_extents_m)}"/>
    </body>
{chr(10).join(object_xml)}
{chr(10).join(carried_xml)}
  </worldbody>
</mujoco>
"""
    return xml, object_names


@dataclass(frozen=True)
class _Pair:
    geom1: int
    geom2: int
    category: str
    threshold: float
    label: str


class CollisionChecker:
    """Collision and clearance checker owning an isolated MjModel/MjData pair."""

    def __init__(
        self,
        robot_cfg: RobotConfig,
        motion_cfg: MotionConfig,
        table: TableGeometryConfig,
        objects: tuple[CollisionObject, ...] | list[CollisionObject] = (),
        carried: CarriedObjectAttachment | None = None,
        allowed_contacts: tuple[AllowedContactPolicy, ...] | list[AllowedContactPolicy] = (),
        *,
        scene_version: int = 0,
        reset_generation: int = 0,
        supported_frames: tuple[str, ...] | None = None,
    ) -> None:
        self.robot_cfg = robot_cfg
        self.motion_cfg = motion_cfg
        self.table = table
        self.objects = tuple(objects)
        self.carried = carried
        self.allowed_contacts = tuple(allowed_contacts)
        self.scene_version = int(scene_version)
        self.reset_generation = int(reset_generation)
        self.supported_frames = tuple(
            supported_frames if supported_frames is not None else motion_cfg.supported_pose_frames
        )
        self._validate_objects()
        self._xml, self._object_xml_names = build_planning_xml(
            robot_cfg, table, list(self.objects), self.carried
        )
        self.model = mujoco.MjModel.from_xml_string(self._xml)
        self.data = mujoco.MjData(self.model)
        if self.model.nq != 9:
            raise CollisionObjectError(
                f"planning model expected nq=9 for the seven-joint Panda, got {self.model.nq}",
                FailureReason.INVALID_SCENE,
            )
        self._resolve_indices()
        self._build_pairs()
        self.state_check_count = 0
        self._fromto = np.zeros(6, dtype=float)

    # --------------------------------------------------------------- validation
    def _validate_objects(self) -> None:
        for obj in self.objects:
            if obj.frame_id not in self.supported_frames:
                raise CollisionObjectError(
                    f"object {obj.object_id!r} uses unsupported frame {obj.frame_id!r}; "
                    f"supported: {self.supported_frames}",
                    FailureReason.UNSUPPORTED_FRAME,
                )
        if self.carried is not None:
            obj = self.carried.collision_object
            if obj.frame_id not in self.supported_frames:
                raise CollisionObjectError(
                    f"carried object {obj.object_id!r} uses unsupported frame {obj.frame_id!r}",
                    FailureReason.UNSUPPORTED_FRAME,
                )
            if any(existing.object_id == obj.object_id for existing in self.objects):
                raise CollisionObjectError(
                    f"duplicate collision geometry for object {obj.object_id!r}: both environment "
                    "and carried representatives are present"
                )

    def _resolve_indices(self) -> None:
        self._arm_qpos_indices = [
            int(
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                ]
            )
            for name in self.robot_cfg.mjcf_joint_names
        ]
        self._gripper_qpos_indices = [
            int(
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                ]
            )
            for name in self.robot_cfg.mjcf_gripper_joints
        ]
        self._hand_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand"))
        self._tcp_offset = np.asarray(self.robot_cfg.tcp_offset_in_hand, dtype=float)
        self._robot_body_ids = {
            name: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name))
            for name in _ROBOT_BODY_NAMES
        }
        if any(body_id < 0 for body_id in self._robot_body_ids.values()):
            raise CollisionObjectError(
                "planning model is missing expected Panda bodies", FailureReason.INVALID_SCENE
            )
        robot_body_lookup = {body_id: name for name, body_id in self._robot_body_ids.items()}
        self._geom_body_name: dict[int, str] = {}
        self._robot_geoms: list[int] = []
        for geom_id in range(self.model.ngeom):
            body_id = int(self.model.geom_bodyid[geom_id])
            body_name = robot_body_lookup.get(body_id)
            if body_name is None:
                continue
            if (
                int(self.model.geom_contype[geom_id]) == 0
                and int(self.model.geom_conaffinity[geom_id]) == 0
            ):
                continue
            self._geom_body_name[geom_id] = body_name
            self._robot_geoms.append(geom_id)
        self._table_geom_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "planning_table_geom")
        )
        if self._table_geom_id < 0:
            raise CollisionObjectError("planning table geom missing", FailureReason.INVALID_SCENE)
        self._object_geoms: dict[str, list[int]] = {}
        self._object_geom_to_id: dict[int, str] = {}
        for object_id, xml_name in self._object_xml_names.items():
            geom_id = int(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{xml_name}_geom")
            )
            if geom_id < 0:
                raise CollisionObjectError(
                    f"planning geom missing for object {object_id!r}",
                    FailureReason.INVALID_SCENE,
                )
            self._object_geoms[object_id] = [geom_id]
            self._object_geom_to_id[geom_id] = object_id
        self._carried_geom_id: int | None = None
        self._carried_body_id: int | None = None
        if self.carried is not None:
            self._carried_geom_id = int(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "motion_carried_geom")
            )
            self._carried_body_id = int(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "motion_carried_body")
            )
            if self._carried_geom_id < 0 or self._carried_body_id < 0:
                raise CollisionObjectError(
                    "carried collision geom missing", FailureReason.INVALID_SCENE
                )

    # ------------------------------------------------------------------ pairs
    def _allowed(self, robot_body: str, object_id: str | None) -> bool:
        if object_id is None:
            return False
        for policy in self.allowed_contacts:
            if object_id in policy.object_ids and robot_body in policy.expanded_robot_links():
                return True
        return False

    def _allowed_carried(self, object_id: str | None, label: str) -> bool:
        for policy in self.allowed_contacts:
            if object_id is not None and object_id in policy.carried_contact_object_ids:
                return True
            if object_id is None and label == "table" and policy.allow_carried_table_contact:
                return True
        return False

    def _build_pairs(self) -> None:
        collision_cfg: CollisionConfig = self.motion_cfg.collision
        pairs: list[_Pair] = []
        # Robot self-collision triples of non-adjacent rigid bodies.
        for index, geom1 in enumerate(self._robot_geoms):
            body1 = int(self.model.geom_bodyid[geom1])
            name1 = self._geom_body_name[geom1]
            for geom2 in self._robot_geoms[index + 1 :]:
                body2 = int(self.model.geom_bodyid[geom2])
                if body1 == body2:
                    continue
                if (
                    int(self.model.body_parentid[body1]) == body2
                    or int(self.model.body_parentid[body2]) == body1
                ):
                    # Adjacent parent-child links are joined by a fixed/actuated joint
                    # and are geometrically in contact by construction.
                    continue
                name2 = self._geom_body_name[geom2]
                pairs.append(
                    _Pair(
                        geom1,
                        geom2,
                        "self",
                        collision_cfg.self_clearance_m,
                        f"{name1}-{name2}",
                    )
                )
        # Robot vs table and explicit environment objects.
        env_pairs: list[tuple[int, str | None, str]] = [(self._table_geom_id, None, "table")]
        for object_id, geoms in self._object_geoms.items():
            for geom in geoms:
                env_pairs.append((geom, object_id, object_id))
        for geom1 in self._robot_geoms:
            body_name = self._geom_body_name[geom1]
            for geom2, object_id, label in env_pairs:
                if self._allowed(body_name, object_id):
                    continue
                pairs.append(
                    _Pair(
                        geom1,
                        geom2,
                        "environment",
                        collision_cfg.environment_clearance_m,
                        f"{body_name}-{label}",
                    )
                )
        # Carried object vs environment and unintended robot links. The
        # carried-vs-robot proximity uses the robot self-clearance threshold
        # because a grasped object is intentionally close to the hand/palm.
        if self._carried_geom_id is not None:
            for geom2, _object_id, label in env_pairs:
                if self._allowed_carried(_object_id, label):
                    continue
                pairs.append(
                    _Pair(
                        self._carried_geom_id,
                        geom2,
                        "carried",
                        collision_cfg.carried_clearance_m,
                        f"carried-{label}",
                    )
                )
            for geom2 in self._robot_geoms:
                body_name = self._geom_body_name[geom2]
                if body_name in ("left_finger", "right_finger", "hand"):
                    # The grasped object is intentionally inside the gripper
                    # hand/finger envelope; the conservative hand collision mesh
                    # approximates the fingers and must not reject the carried
                    # object clearance check.
                    continue
                pairs.append(
                    _Pair(
                        self._carried_geom_id,
                        geom2,
                        "carried_robot",
                        collision_cfg.self_clearance_m,
                        f"carried-{body_name}",
                    )
                )
        self._pairs = tuple(pairs)
        self._default_path_step_rad = min(
            float(collision_cfg.path_validation_max_step_rad),
            float(self.motion_cfg.timing.validation_step_rad),
        )

    # ---------------------------------------------------------------- kinematics
    def _validate_q(
        self,
        q: Any,
        *,
        check_limits: bool = True,
        reason: FailureReason = FailureReason.INVALID_INPUT,
    ) -> np.ndarray:
        try:
            values = np.asarray(q, dtype=float)
        except (TypeError, ValueError) as exc:
            raise KinematicsError(f"joint configuration is not numeric: {exc}", reason) from exc
        if values.shape != (7,):
            raise KinematicsError(
                f"joint configuration must have shape (7,), got {values.shape}", reason
            )
        if not np.isfinite(values).all():
            raise KinematicsError("joint configuration contains non-finite values", reason)
        if check_limits:
            limits = np.asarray(self.robot_cfg.joint_position_limits, dtype=float)
            if np.any(values < limits[:, 0] - 1e-6) or np.any(values > limits[:, 1] + 1e-6):
                index = int(
                    np.argmax((values < limits[:, 0] - 1e-6) | (values > limits[:, 1] + 1e-6))
                )
                raise KinematicsError(
                    f"joint {index + 1} value {values[index]:.5f} rad is outside limits",
                    FailureReason.JOINT_LIMIT_VIOLATION,
                )
        return values.copy()

    def _set_q(self, q: np.ndarray, gripper_width_m: float) -> None:
        width = float(gripper_width_m)
        if not math.isfinite(width) or width < -1e-9 or width > 0.08 + 1e-9:
            raise CollisionObjectError(f"invalid gripper width {gripper_width_m!r}")
        width = min(max(width, 0.0), 0.08)
        self.data.qpos[:] = 0.0
        for index, qpos_index in enumerate(self._arm_qpos_indices):
            self.data.qpos[qpos_index] = float(q[index])
        for qpos_index in self._gripper_qpos_indices:
            self.data.qpos[qpos_index] = 0.5 * width
        self.data.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        if self.carried is not None and self._carried_body_id is not None:
            hand_position = np.asarray(self.data.xpos[self._hand_body_id], dtype=float)
            hand_rotation = np.asarray(self.data.xmat[self._hand_body_id], dtype=float).reshape(
                3, 3
            )
            tcp_position = hand_position + hand_rotation @ self._tcp_offset
            tcp_rotation = hand_rotation
            relative = self.carried.pose_in_tcp
            relative_rotation = relative.rotation_matrix()
            carried_position = tcp_position + tcp_rotation @ relative.position
            carried_rotation = tcp_rotation @ relative_rotation
            quat = quat_xyzw_to_wxyz(matrix_to_quat_xyzw(carried_rotation))
            self.model.body_pos[self._carried_body_id] = carried_position
            self.model.body_quat[self._carried_body_id] = quat
            mujoco.mj_kinematics(self.model, self.data)

    # ----------------------------------------------------------------- queries
    def check_state(self, q: Any, *, gripper_width_m: float = 0.08) -> CollisionCheckResult:
        q_array = self._validate_q(q)
        self._set_q(q_array, gripper_width_m)
        self.state_check_count += 1
        min_by_category: dict[str, float] = {
            "self": math.inf,
            "environment": math.inf,
            "carried": math.inf,
            "carried_robot": math.inf,
        }
        violation_category: str | None = None
        violation_pair: str | None = None
        margin_thresholds: dict[str, float] = {
            "self": self.motion_cfg.collision.self_clearance_m,
            "environment": self.motion_cfg.collision.environment_clearance_m,
            "carried": self.motion_cfg.collision.carried_clearance_m,
            "carried_robot": self.motion_cfg.collision.self_clearance_m,
        }
        # Evaluate every pair up to the diagnostic query range so clearance
        # reporting is independent of threshold-only short-circuiting.
        for pair in self._pairs:
            distance = float(
                mujoco.mj_geomDistance(
                    self.model,
                    self.data,
                    pair.geom1,
                    pair.geom2,
                    self.motion_cfg.collision.distance_query_range_m,
                    self._fromto,
                )
            )
            if not math.isfinite(distance):
                raise KinematicsError(
                    "non-finite collision distance query result", FailureReason.NONFINITE
                )
            if distance < min_by_category[pair.category]:
                min_by_category[pair.category] = distance
            threshold = margin_thresholds[pair.category]
            if distance < threshold - 1e-9 and violation_category is None:
                violation_category = pair.category
                violation_pair = pair.label
        carried_clearance: float | None
        if self.carried is None:
            carried_clearance = None
            overall = min(min_by_category["self"], min_by_category["environment"])
        else:
            carried_clearance = float(
                min(min_by_category["carried"], min_by_category["carried_robot"])
            )
            overall = min(
                min_by_category["self"],
                min_by_category["environment"],
                min_by_category["carried"],
                min_by_category["carried_robot"],
            )
        return CollisionCheckResult(
            valid=violation_category is None,
            min_clearance_m=float(overall),
            self_clearance_m=float(min_by_category["self"]),
            environment_clearance_m=float(min_by_category["environment"]),
            carried_clearance_m=carried_clearance,
            violating_category=violation_category,
            violating_pair=violation_pair,
            required_clearances_m=dict(margin_thresholds),
        )

    def is_state_valid(self, q: Any, *, gripper_width_m: float = 0.08) -> bool:
        try:
            result = self.check_state(q, gripper_width_m=gripper_width_m)
        except KinematicsError:
            return False
        return result.valid

    def minimum_clearance(self, q: Any, *, gripper_width_m: float = 0.08) -> float:
        return self.check_state(q, gripper_width_m=gripper_width_m).min_clearance_m

    def check_motion(
        self,
        q_start: Any,
        q_goal: Any,
        *,
        gripper_width_m: float = 0.08,
        step_rad: float | None = None,
    ) -> PathValidationResult:
        return self.validate_path(
            [q_start, q_goal], gripper_width_m=gripper_width_m, step_rad=step_rad
        )

    def validate_path(
        self,
        waypoints: Any,
        *,
        gripper_width_m: float = 0.08,
        step_rad: float | None = None,
    ) -> PathValidationResult:
        if isinstance(waypoints, np.ndarray):
            waypoint_list = [row for row in np.asarray(waypoints, dtype=float)]
        else:
            waypoint_list = list(waypoints)
        if not waypoint_list:
            return PathValidationResult(
                valid=False,
                min_clearance_m=math.inf,
                checked_states=0,
                message="empty path",
            )
        arrays = [self._validate_q(q) for q in waypoint_list]
        resolution = float(step_rad) if step_rad is not None else self._default_path_step_rad
        if not math.isfinite(resolution) or resolution <= 0.0:
            raise CollisionObjectError("path validation resolution must be positive")
        start_array = arrays[0]
        goal_array = arrays[-1]
        min_clearance = math.inf
        checked_states = 0
        previous_details = self.check_state(start_array, gripper_width_m=gripper_width_m)
        checked_states += 1
        min_clearance = min(min_clearance, previous_details.min_clearance_m)
        if not previous_details.valid:
            return PathValidationResult(
                valid=False,
                min_clearance_m=float(min_clearance),
                checked_states=checked_states,
                failed_segment_index=0 if len(arrays) > 1 else None,
                failed_interpolation_index=0,
                failed_state=start_array.copy(),
                collision=previous_details,
                intermediate_collision=False,
                message=f"start state invalid: {previous_details.violating_pair}",
            )
        if len(arrays) == 1:
            return PathValidationResult(
                valid=True,
                min_clearance_m=float(min_clearance),
                checked_states=checked_states,
            )
        for segment_index in range(len(arrays) - 1):
            first = arrays[segment_index]
            second = arrays[segment_index + 1]
            if segment_index > 0:
                state_details = self.check_state(first, gripper_width_m=gripper_width_m)
                checked_states += 1
                min_clearance = min(min_clearance, state_details.min_clearance_m)
                if not state_details.valid:
                    return PathValidationResult(
                        valid=False,
                        min_clearance_m=float(min_clearance),
                        checked_states=checked_states,
                        failed_segment_index=segment_index,
                        failed_interpolation_index=0,
                        failed_state=first.copy(),
                        collision=state_details,
                        intermediate_collision=not (
                            np.allclose(first, start_array, atol=1e-9)
                            or np.allclose(first, goal_array, atol=1e-9)
                        ),
                        message=f"waypoint collision: {state_details.violating_pair}",
                    )
            delta = second - first
            max_delta = float(np.max(np.abs(delta)))
            steps = max(1, int(math.ceil(max_delta / resolution)))
            for step in range(1, steps + 1):
                alpha = float(step) / float(steps)
                q = first + alpha * delta
                details = self.check_state(q, gripper_width_m=gripper_width_m)
                checked_states += 1
                min_clearance = min(min_clearance, details.min_clearance_m)
                if not details.valid:
                    is_global_endpoint = np.allclose(q, start_array, atol=1e-9) or np.allclose(
                        q, goal_array, atol=1e-9
                    )
                    return PathValidationResult(
                        valid=False,
                        min_clearance_m=float(min_clearance),
                        checked_states=checked_states,
                        failed_segment_index=segment_index,
                        failed_interpolation_index=step,
                        failed_state=q.copy(),
                        collision=details,
                        intermediate_collision=not is_global_endpoint,
                        message=(
                            f"collision at segment {segment_index} sample {step}/{steps}: "
                            f"{details.violating_category} {details.violating_pair} "
                            f"(clearance {details.min_clearance_m:.4f} m)"
                        ),
                    )
        return PathValidationResult(
            valid=True,
            min_clearance_m=float(min_clearance),
            checked_states=checked_states,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "scene_version": int(self.scene_version),
            "reset_generation": int(self.reset_generation),
            "robot_geom_count": len(self._robot_geoms),
            "object_count": len(self.objects),
            "visited_pair_count": len(self._pairs),
            "carried_object": (
                self.carried.collision_object.object_id if self.carried is not None else None
            ),
            "self_pairs": sum(1 for p in self._pairs if p.category == "self"),
            "environment_pairs": sum(1 for p in self._pairs if p.category == "environment"),
            "carried_pairs": sum(
                1 for p in self._pairs if p.category in ("carried", "carried_robot")
            ),
            "allowed_contact_policies": [p.as_dict() for p in self.allowed_contacts],
        }
