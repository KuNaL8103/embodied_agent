"""Isolated planning scene with explicit provenance and atomic scene updates."""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from embodied_sim.configuration import ConfigError, RobotConfig, load_robot_config

from .collision_checker import CollisionChecker
from .collision_objects import (
    AllowedContactPolicy,
    CarriedObjectAttachment,
    CollisionObject,
    CollisionObjectError,
)
from .configuration import MotionConfig, TableGeometryConfig, load_motion_config
from .planning_types import (
    CollisionCheckResult,
    FailureReason,
    PathValidationResult,
    Pose,
)


class PlanningSceneError(ValueError):
    def __init__(
        self,
        message: str,
        reason: FailureReason = FailureReason.INVALID_SCENE,
    ) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class SceneSnapshot:
    """Immutable planner-facing view of one scene revision."""

    version: int
    reset_generation: int
    table: TableGeometryConfig
    objects: tuple[CollisionObject, ...]
    carried: CarriedObjectAttachment | None
    allowed_contacts: tuple[AllowedContactPolicy, ...]
    robot_joint_positions: tuple[float, ...]
    gripper_width_m: float
    robot_state_timestamp_s: float | None
    supported_pose_frames: tuple[str, ...]
    created_monotonic_s: float = field(default_factory=time.monotonic)

    def create_checker(self, robot_cfg: RobotConfig, motion_cfg: MotionConfig) -> CollisionChecker:
        return CollisionChecker(
            robot_cfg,
            motion_cfg,
            self.table,
            self.objects,
            self.carried,
            self.allowed_contacts,
            scene_version=self.version,
            reset_generation=self.reset_generation,
            supported_frames=self.supported_pose_frames,
        )


@dataclass(frozen=True)
class SceneUpdateResult:
    success: bool
    scene_version: int
    message: str
    failure_reason: FailureReason = FailureReason.NONE


class PlanningScene:
    """Owns an isolated MuJoCo planning model/data pair; never touches live simulation."""

    def __init__(
        self,
        robot_cfg: RobotConfig | None = None,
        motion_cfg: MotionConfig | None = None,
        *,
        config_dir: Path | str | None = None,
        table: TableGeometryConfig | None = None,
        initial_objects: tuple[CollisionObject, ...] | list[CollisionObject] = (),
    ) -> None:
        cfg_dir = Path(config_dir) if config_dir is not None else None
        self.robot_cfg = robot_cfg or load_robot_config(cfg_dir)
        self.motion_cfg = motion_cfg or load_motion_config(cfg_dir)
        self._table = table or self.motion_cfg.table
        self._lock = threading.RLock()
        self._objects: dict[str, CollisionObject] = {}
        self._carried: CarriedObjectAttachment | None = None
        self._allowed_contacts: tuple[AllowedContactPolicy, ...] = ()
        self._version = 0
        self._reset_generation = 0
        self._robot_q = tuple(float(v) for v in self.robot_cfg.home_arm_qpos)
        self._gripper_width = float(
            self.robot_cfg.home_gripper_qpos[0] + self.robot_cfg.home_gripper_qpos[1]
        )
        self._robot_state_timestamp_s: float | None = None
        self._construction_times: list[float] = []
        for obj in initial_objects:
            self._validate_object(obj)
            if obj.object_id in self._objects:
                raise PlanningSceneError(
                    f"duplicate collision object id {obj.object_id!r}",
                    FailureReason.OBJECT_EXISTS,
                )
            self._objects[obj.object_id] = obj
        self._isolated = self._build_isolated()

    # --------------------------------------------------------------- properties
    @property
    def version(self) -> int:
        with self._lock:
            return int(self._version)

    @property
    def reset_generation(self) -> int:
        with self._lock:
            return int(self._reset_generation)

    @property
    def robot_joint_positions(self) -> tuple[float, ...]:
        with self._lock:
            return tuple(self._robot_q)

    @property
    def gripper_width_m(self) -> float:
        with self._lock:
            return float(self._gripper_width)

    @property
    def objects(self) -> tuple[CollisionObject, ...]:
        with self._lock:
            return tuple(self._objects[object_id] for object_id in sorted(self._objects))

    @property
    def carried_object(self) -> CarriedObjectAttachment | None:
        with self._lock:
            return self._carried

    @property
    def allowed_contacts(self) -> tuple[AllowedContactPolicy, ...]:
        with self._lock:
            return self._allowed_contacts

    @property
    def model(self) -> Any:
        with self._lock:
            return self._isolated.model

    @property
    def data(self) -> Any:
        with self._lock:
            return self._isolated.data

    @property
    def last_construction_time_s(self) -> float:
        with self._lock:
            return float(self._construction_times[-1]) if self._construction_times else 0.0

    @property
    def last_update_time_s(self) -> float:
        with self._lock:
            return float(self._construction_times[-1]) if self._construction_times else 0.0

    def construction_times(self) -> list[float]:
        with self._lock:
            return list(self._construction_times)

    # ---------------------------------------------------------------- validation
    def _validate_object(self, obj: CollisionObject) -> None:
        if not isinstance(obj, CollisionObject):
            raise PlanningSceneError("expected CollisionObject", FailureReason.INVALID_GEOMETRY)
        if obj.frame_id not in self.motion_cfg.supported_pose_frames:
            raise PlanningSceneError(
                f"unsupported frame_id {obj.frame_id!r}; supported: "
                f"{self.motion_cfg.supported_pose_frames}",
                FailureReason.UNSUPPORTED_FRAME,
            )

    def _validate_allowed_contacts(
        self, policies: tuple[AllowedContactPolicy, ...] | list[AllowedContactPolicy]
    ) -> tuple[AllowedContactPolicy, ...]:
        allowed_links = set(self.motion_cfg.collision.allowed_contact_robot_links)
        result: list[AllowedContactPolicy] = []
        seen_contexts: set[str] = set()
        for policy in policies:
            if not isinstance(policy, AllowedContactPolicy):
                raise PlanningSceneError(
                    "allowed contact policy must be an AllowedContactPolicy",
                    FailureReason.INVALID_INPUT,
                )
            for link in policy.robot_links:
                if link not in allowed_links:
                    raise PlanningSceneError(
                        f"robot link/group {link!r} is not allowed by configuration",
                        FailureReason.INVALID_INPUT,
                    )
            if policy.context_id in seen_contexts:
                raise PlanningSceneError(
                    f"duplicate allowed-contact context_id {policy.context_id!r}",
                    FailureReason.INVALID_INPUT,
                )
            if (
                not policy.robot_links
                and not policy.carried_contact_object_ids
                and not (policy.allow_carried_table_contact)
            ):
                raise PlanningSceneError(
                    "allowed-contact policy has no robot or carried contact scope",
                    FailureReason.INVALID_INPUT,
                )
            seen_contexts.add(policy.context_id)
            result.append(policy)
        return tuple(result)

    # ---------------------------------------------------------- isolated model
    def _build_isolated(self) -> CollisionChecker:
        start = time.perf_counter()
        try:
            checker = CollisionChecker(
                self.robot_cfg,
                self.motion_cfg,
                self._table,
                tuple(self._objects[object_id] for object_id in sorted(self._objects)),
                self._carried,
                self._allowed_contacts,
                scene_version=self._version,
                reset_generation=self._reset_generation,
                supported_frames=self.motion_cfg.supported_pose_frames,
            )
        except (CollisionObjectError, ConfigError, ValueError) as exc:
            if isinstance(exc, CollisionObjectError):
                raise PlanningSceneError(str(exc), exc.reason) from exc
            raise PlanningSceneError(str(exc), FailureReason.INVALID_SCENE) from exc
        elapsed = time.perf_counter() - start
        self._construction_times.append(float(elapsed))
        return checker

    def _rebuild_locked(self) -> None:
        self._isolated = self._build_isolated()

    # --------------------------------------------------------------- operations
    def snapshot(self) -> SceneSnapshot:
        with self._lock:
            return SceneSnapshot(
                version=int(self._version),
                reset_generation=int(self._reset_generation),
                table=self._table,
                objects=tuple(self._objects[object_id] for object_id in sorted(self._objects)),
                carried=self._carried,
                allowed_contacts=self._allowed_contacts,
                robot_joint_positions=self._robot_q,
                gripper_width_m=float(self._gripper_width),
                robot_state_timestamp_s=self._robot_state_timestamp_s,
                supported_pose_frames=self.motion_cfg.supported_pose_frames,
            )

    def create_checker_from_snapshot(self, snapshot: SceneSnapshot) -> CollisionChecker:
        return snapshot.create_checker(self.robot_cfg, self.motion_cfg)

    def add_object(self, obj: CollisionObject) -> int:
        self._validate_object(obj)
        with self._lock:
            if obj.object_id in self._objects:
                raise PlanningSceneError(
                    f"collision object {obj.object_id!r} already exists",
                    FailureReason.OBJECT_EXISTS,
                )
            candidate = dict(self._objects)
            candidate[obj.object_id] = obj
            self._objects = candidate
            self._version += 1
            self._rebuild_locked()
            return int(self._version)

    def update_object(self, obj: CollisionObject) -> int:
        self._validate_object(obj)
        with self._lock:
            if obj.object_id not in self._objects:
                raise PlanningSceneError(
                    f"collision object {obj.object_id!r} not found",
                    FailureReason.OBJECT_NOT_FOUND,
                )
            candidate = dict(self._objects)
            candidate[obj.object_id] = obj
            self._objects = candidate
            self._version += 1
            self._rebuild_locked()
            return int(self._version)

    def remove_object(self, object_id: str) -> int:
        with self._lock:
            if object_id not in self._objects:
                raise PlanningSceneError(
                    f"collision object {object_id!r} not found",
                    FailureReason.OBJECT_NOT_FOUND,
                )
            candidate = dict(self._objects)
            del candidate[object_id]
            self._objects = candidate
            self._version += 1
            self._rebuild_locked()
            return int(self._version)

    def replace_objects(self, objects: list[CollisionObject] | tuple[CollisionObject, ...]) -> int:
        new_map: dict[str, CollisionObject] = {}
        for obj in objects:
            self._validate_object(obj)
            if obj.object_id in new_map:
                raise PlanningSceneError(
                    f"duplicate collision object id {obj.object_id!r}",
                    FailureReason.OBJECT_EXISTS,
                )
            new_map[obj.object_id] = obj
        with self._lock:
            if self._carried is not None and self._carried.collision_object.object_id in new_map:
                raise PlanningSceneError(
                    f"object {self._carried.collision_object.object_id!r} is currently carried; "
                    "detach it before adding an environment representative",
                    FailureReason.OBJECT_EXISTS,
                )
            self._objects = new_map
            self._version += 1
            self._rebuild_locked()
            return int(self._version)

    def clear_objects(self) -> int:
        return self.replace_objects(())

    def clear_dynamic_objects(self) -> int:
        return self.clear_objects()

    def update_allowed_contacts(
        self, policies: list[AllowedContactPolicy] | tuple[AllowedContactPolicy, ...]
    ) -> int:
        validated = self._validate_allowed_contacts(policies)
        with self._lock:
            self._allowed_contacts = validated
            self._version += 1
            self._rebuild_locked()
            return int(self._version)

    def clear_allowed_contacts(self) -> int:
        return self.update_allowed_contacts(())

    def allowed_contact_context(
        self, policies: list[AllowedContactPolicy] | tuple[AllowedContactPolicy, ...]
    ) -> _AllowedContactContext:
        return _AllowedContactContext(self, policies)

    def attach_carried_object(self, obj: CollisionObject, pose_in_tcp: Pose) -> int:
        self._validate_object(obj)
        if not isinstance(pose_in_tcp, Pose):
            raise PlanningSceneError("pose_in_tcp must be a Pose", FailureReason.INVALID_POSE)
        with self._lock:
            if self._carried is not None:
                raise PlanningSceneError(
                    f"carried object {self._carried.collision_object.object_id!r} is already "
                    "attached; detach it first",
                    FailureReason.OBJECT_EXISTS,
                )
            candidate = dict(self._objects)
            candidate.pop(obj.object_id, None)
            self._objects = candidate
            self._carried = CarriedObjectAttachment(collision_object=obj, pose_in_tcp=pose_in_tcp)
            self._version += 1
            self._rebuild_locked()
            return int(self._version)

    def detach_carried_object(
        self, object_id: str, environment_object: CollisionObject | None = None
    ) -> int:
        if environment_object is not None:
            self._validate_object(environment_object)
            if environment_object.object_id != object_id:
                raise PlanningSceneError(
                    "detach environment_object id must match detached carried object id",
                    FailureReason.INVALID_INPUT,
                )
        with self._lock:
            if self._carried is None:
                raise PlanningSceneError(
                    "no carried object is attached", FailureReason.OBJECT_NOT_FOUND
                )
            if self._carried.collision_object.object_id != object_id:
                raise PlanningSceneError(
                    f"carried object is {self._carried.collision_object.object_id!r}, "
                    f"not {object_id!r}",
                    FailureReason.OBJECT_NOT_FOUND,
                )
            candidate = dict(self._objects)
            if environment_object is not None:
                candidate[object_id] = environment_object
            self._carried = None
            self._objects = candidate
            self._version += 1
            self._rebuild_locked()
            return int(self._version)

    def update_robot_state(
        self,
        joint_positions: Any,
        *,
        gripper_width_m: float | None = None,
        timestamp_s: float | None = None,
        reset_generation: int | None = None,
    ) -> None:
        values = self._isolated._validate_q(joint_positions)
        width = self._gripper_width if gripper_width_m is None else float(gripper_width_m)
        if not (width >= 0.0 and width <= 0.08 + 1e-9):
            raise PlanningSceneError(
                f"gripper width {width} m outside [0.0, 0.08]", FailureReason.INVALID_INPUT
            )
        width = min(max(width, 0.0), 0.08)
        if reset_generation is not None:
            generation = int(reset_generation)
            if generation < 0:
                raise PlanningSceneError("reset_generation must be non-negative")
        else:
            generation = None
        with self._lock:
            self._robot_q = tuple(float(v) for v in values)
            self._gripper_width = float(width)
            if timestamp_s is not None:
                self._robot_state_timestamp_s = float(timestamp_s)
            if generation is not None and generation != self._reset_generation:
                self._reset_generation = generation
                self._isolated.reset_generation = generation

    def update_reset_generation(self, reset_generation: int) -> None:
        generation = int(reset_generation)
        if generation < 0:
            raise PlanningSceneError("reset_generation must be non-negative")
        with self._lock:
            self._reset_generation = generation
            self._isolated.reset_generation = generation

    def reset(
        self,
        *,
        clear_objects: bool = True,
        reset_generation: int | None = None,
    ) -> int:
        with self._lock:
            if clear_objects:
                self._objects = {}
            self._carried = None
            self._allowed_contacts = ()
            self._robot_q = tuple(float(v) for v in self.robot_cfg.home_arm_qpos)
            self._gripper_width = float(
                self.robot_cfg.home_gripper_qpos[0] + self.robot_cfg.home_gripper_qpos[1]
            )
            self._robot_state_timestamp_s = None
            if reset_generation is not None:
                self._reset_generation = int(reset_generation)
            self._version += 1
            self._rebuild_locked()
            return int(self._version)

    def atomic_update(
        self,
        *,
        objects: list[CollisionObject] | None = None,
        remove_object_ids: list[str] | None = None,
        replace_objects: bool = False,
        carried_object: CarriedObjectAttachment | None = None,
        detach_carried: bool = False,
        allowed_contacts: list[AllowedContactPolicy] | None = None,
    ) -> SceneUpdateResult:
        """Validate a complete update before mutating; commit once with one version bump."""
        started = time.perf_counter()
        try:
            validated_objects: list[CollisionObject] = []
            for obj in objects or []:
                self._validate_object(obj)
                validated_objects.append(obj)
            if objects is not None:
                ids = [obj.object_id for obj in validated_objects]
                if len(set(ids)) != len(ids):
                    raise PlanningSceneError(
                        "duplicate object ids in update payload", FailureReason.OBJECT_EXISTS
                    )
            if carried_object is not None:
                if detach_carried:
                    raise PlanningSceneError(
                        "cannot attach and detach a carried object in one update",
                        FailureReason.INVALID_INPUT,
                    )
                self._validate_object(carried_object.collision_object)
                if not isinstance(carried_object.pose_in_tcp, Pose):
                    raise PlanningSceneError(
                        "carried pose_in_tcp must be a Pose", FailureReason.INVALID_POSE
                    )
            validated_allowed = (
                self._validate_allowed_contacts(allowed_contacts)
                if allowed_contacts is not None
                else None
            )
        except PlanningSceneError as exc:
            return SceneUpdateResult(False, self.version, str(exc), exc.reason)
        except CollisionObjectError as exc:
            return SceneUpdateResult(False, self.version, str(exc), exc.reason)
        with self._lock:
            try:
                new_objects = {} if replace_objects else dict(self._objects)
                if detach_carried:
                    new_objects = dict(self._objects)
                    if self._carried is None:
                        raise PlanningSceneError(
                            "no carried object is attached", FailureReason.OBJECT_NOT_FOUND
                        )
                    new_carried = None
                else:
                    new_carried = self._carried
                if remove_object_ids:
                    for object_id in remove_object_ids:
                        if object_id not in new_objects:
                            raise PlanningSceneError(
                                f"collision object {object_id!r} not found",
                                FailureReason.OBJECT_NOT_FOUND,
                            )
                        del new_objects[object_id]
                for obj in validated_objects:
                    new_objects[obj.object_id] = obj
                if carried_object is not None:
                    if new_carried is not None:
                        raise PlanningSceneError(
                            f"carried object {new_carried.collision_object.object_id!r} is "
                            "already attached",
                            FailureReason.OBJECT_EXISTS,
                        )
                    new_carried = carried_object
                    if carried_object.collision_object.object_id in new_objects:
                        del new_objects[carried_object.collision_object.object_id]
                if new_carried is not None and (
                    new_carried.collision_object.object_id in new_objects
                ):
                    raise PlanningSceneError(
                        f"duplicate representation of carried object "
                        f"{new_carried.collision_object.object_id!r}",
                        FailureReason.OBJECT_EXISTS,
                    )
                new_allowed = (
                    validated_allowed if validated_allowed is not None else self._allowed_contacts
                )
                # Validate candidate model before committing state.
                candidate_checker = CollisionChecker(
                    self.robot_cfg,
                    self.motion_cfg,
                    self._table,
                    tuple(new_objects[oid] for oid in sorted(new_objects)),
                    new_carried,
                    new_allowed,
                    scene_version=self._version + 1,
                    reset_generation=self._reset_generation,
                    supported_frames=self.motion_cfg.supported_pose_frames,
                )
                self._objects = new_objects
                self._carried = new_carried
                self._allowed_contacts = new_allowed
                self._version += 1
                self._isolated = candidate_checker
                self._construction_times.append(time.perf_counter() - started)
                return SceneUpdateResult(
                    True,
                    int(self._version),
                    f"planning scene updated to version {self._version}",
                )
            except PlanningSceneError as exc:
                return SceneUpdateResult(False, self.version, str(exc), exc.reason)
            except CollisionObjectError as exc:
                return SceneUpdateResult(False, self.version, str(exc), exc.reason)

    # ---------------------------------------------------------------- queries
    def check_state(
        self, joint_positions: Any, *, gripper_width_m: float | None = None
    ) -> CollisionCheckResult:
        width = self._gripper_width if gripper_width_m is None else float(gripper_width_m)
        with self._lock:
            return self._isolated.check_state(joint_positions, gripper_width_m=width)

    def is_state_valid(self, joint_positions: Any, *, gripper_width_m: float | None = None) -> bool:
        width = self._gripper_width if gripper_width_m is None else float(gripper_width_m)
        with self._lock:
            return self._isolated.is_state_valid(joint_positions, gripper_width_m=width)

    def minimum_clearance(
        self, joint_positions: Any, *, gripper_width_m: float | None = None
    ) -> float:
        width = self._gripper_width if gripper_width_m is None else float(gripper_width_m)
        with self._lock:
            return self._isolated.minimum_clearance(joint_positions, gripper_width_m=width)

    def check_motion(
        self,
        q_start: Any,
        q_goal: Any,
        *,
        gripper_width_m: float | None = None,
        step_rad: float | None = None,
    ) -> PathValidationResult:
        width = self._gripper_width if gripper_width_m is None else float(gripper_width_m)
        with self._lock:
            return self._isolated.check_motion(
                q_start, q_goal, gripper_width_m=width, step_rad=step_rad
            )

    def validate_path(
        self,
        waypoints: list[Any] | tuple[Any, ...],
        *,
        gripper_width_m: float | None = None,
        step_rad: float | None = None,
    ) -> PathValidationResult:
        width = self._gripper_width if gripper_width_m is None else float(gripper_width_m)
        with self._lock:
            return self._isolated.validate_path(waypoints, gripper_width_m=width, step_rad=step_rad)

    def update_payload(
        self, payload: dict[str, Any], *, remove_missing: bool = False
    ) -> SceneUpdateResult:
        """Apply a JSON-like scene update payload atomically."""
        if not isinstance(payload, dict):
            return SceneUpdateResult(
                False,
                self.version,
                "scene update payload must be a JSON object",
                FailureReason.INVALID_INPUT,
            )
        try:
            raw_objects = payload.get("objects", [])
            if raw_objects is None:
                raw_objects = []
            if not isinstance(raw_objects, list):
                raise PlanningSceneError("objects must be a list", FailureReason.INVALID_INPUT)
            parsed_objects = [CollisionObject.from_dict(item) for item in raw_objects]
            remove_ids_raw = payload.get("remove_object_ids", [])
            if not isinstance(remove_ids_raw, list):
                raise PlanningSceneError(
                    "remove_object_ids must be a list", FailureReason.INVALID_INPUT
                )
            remove_ids = [str(v) for v in remove_ids_raw]
            carried = None
            if payload.get("carried_object") is not None:
                carried_payload = payload["carried_object"]
                if not isinstance(carried_payload, dict):
                    raise PlanningSceneError(
                        "carried_object must be an object", FailureReason.INVALID_GEOMETRY
                    )
                obj_payload = carried_payload.get("collision_object", carried_payload)
                pose_payload = carried_payload.get("pose_in_tcp")
                if pose_payload is None:
                    raise PlanningSceneError(
                        "carried_object requires pose_in_tcp", FailureReason.INVALID_POSE
                    )
                carried = CarriedObjectAttachment(
                    CollisionObject.from_dict(obj_payload),
                    Pose.from_dict(pose_payload),
                )
            detach_carried = bool(payload.get("detach_carried", False))
            raw_allowed = payload.get("allowed_contacts") if "allowed_contacts" in payload else None
            allowed: list[AllowedContactPolicy] | None = None
            if raw_allowed is not None:
                if not isinstance(raw_allowed, list):
                    raise PlanningSceneError(
                        "allowed_contacts must be a list", FailureReason.INVALID_INPUT
                    )
                allowed = [AllowedContactPolicy.from_dict(item) for item in raw_allowed]
            clear_dynamic = bool(payload.get("clear_dynamic", False))
            replace = bool(remove_missing or clear_dynamic or payload.get("replace", False))
            return self.atomic_update(
                objects=parsed_objects,
                remove_object_ids=remove_ids,
                replace_objects=replace,
                carried_object=carried,
                detach_carried=detach_carried,
                allowed_contacts=allowed,
            )
        except CollisionObjectError as exc:
            return SceneUpdateResult(False, self.version, str(exc), exc.reason)
        except PlanningSceneError as exc:
            return SceneUpdateResult(False, self.version, str(exc), exc.reason)
        except (TypeError, ValueError) as exc:
            return SceneUpdateResult(
                False,
                self.version,
                f"invalid scene update payload: {exc}",
                FailureReason.INVALID_INPUT,
            )

    def snapshot_copy(self) -> SceneSnapshot:
        return copy.copy(self.snapshot())


class _AllowedContactContext:
    def __init__(
        self,
        scene: PlanningScene,
        policies: list[AllowedContactPolicy] | tuple[AllowedContactPolicy, ...],
    ) -> None:
        self._scene = scene
        self._policies = tuple(policies)
        self._previous: tuple[AllowedContactPolicy, ...] = ()
        self._entered = False

    def __enter__(self) -> PlanningScene:
        self._previous = self._scene.allowed_contacts
        self._scene.update_allowed_contacts(self._policies)
        self._entered = True
        return self._scene

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._entered:
            self._scene.update_allowed_contacts(self._previous)
        return None
