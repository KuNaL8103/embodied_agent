"""Typed outcomes, skill parameter models, candidates and state representations."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class OutcomeCode(StrEnum):
    SUCCESS = "SUCCESS"
    NO_GRASP_FEASIBLE = "NO_GRASP_FEASIBLE"
    GRASP_NO_CONTACT = "GRASP_NO_CONTACT"
    GRASP_SLIP = "GRASP_SLIP"
    MOTION_PLAN_FAILED = "MOTION_PLAN_FAILED"
    UNREACHABLE = "UNREACHABLE"
    COLLISION_EVENT = "COLLISION_EVENT"
    OBJECT_NOT_FOUND = "OBJECT_NOT_FOUND"
    OBJECT_MOVED = "OBJECT_MOVED"
    STALE_SCENE = "STALE_SCENE"
    PLACE_UNSTABLE = "PLACE_UNSTABLE"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"
    ESTOPPED = "ESTOPPED"
    # Additional structured outcomes used by the deterministic skill layer.
    INVALID_PARAMETERS = "INVALID_PARAMETERS"
    UNKNOWN_SKILL = "UNKNOWN_SKILL"
    BUSY = "BUSY"
    INVALID_STATE = "INVALID_STATE"
    INSUFFICIENT_GEOMETRY = "INSUFFICIENT_GEOMETRY"
    INCOMPATIBLE_CONTAINER = "INCOMPATIBLE_CONTAINER"
    INSUFFICIENT_SUPPORT = "INSUFFICIENT_SUPPORT"
    NO_PLACEMENT_FEASIBLE = "NO_PLACEMENT_FEASIBLE"
    DESTINATION_UNREACHABLE = "DESTINATION_UNREACHABLE"
    SCENE_CHANGED = "SCENE_CHANGED"
    SCENE_NOT_USABLE = "SCENE_NOT_USABLE"
    RESET_INVALIDATED = "RESET_INVALIDATED"
    GRASP_UNCERTAIN = "GRASP_UNCERTAIN"
    GRIPPER_FAULT = "GRIPPER_FAULT"
    EXECUTION_FAILED = "EXECUTION_FAILED"
    VERIFICATION_INCONCLUSIVE = "VERIFICATION_INCONCLUSIVE"
    PUSH_UNSAFE = "PUSH_UNSAFE"
    PUSH_UNSATISFIED = "PUSH_UNSATISFIED"
    IDENTITY_UNCERTAIN = "IDENTITY_UNCERTAIN"
    RETREAT_UNSAFE = "RETREAT_UNSAFE"
    LIFT_INSUFFICIENT = "LIFT_INSUFFICIENT"
    SAFETY_NOT_NOMINAL = "SAFETY_NOT_NOMINAL"


SUCCESS_OUTCOMES = frozenset({OutcomeCode.SUCCESS})


class HoldingState(StrEnum):
    EMPTY = "EMPTY"
    CANDIDATE = "CANDIDATE"
    PROVISIONALLY_HELD = "PROVISIONALLY_HELD"
    VERIFIED_HELD = "VERIFIED_HELD"
    UNCERTAIN = "UNCERTAIN"
    RELEASED = "RELEASED"
    LOST = "LOST"


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class PoseSpec(_Model):
    position_m: list[float] = Field(min_length=3, max_length=3)
    orientation_xyzw: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 1.0], min_length=4, max_length=4
    )
    frame_id: str = "world"

    @field_validator("position_m", "orientation_xyzw")
    @classmethod
    def _finite(cls, value: list[float]) -> list[float]:
        numbers = [_finite_float(v, "pose component") for v in value]
        return numbers

    @model_validator(mode="after")
    def _norm_quat(self) -> PoseSpec:
        norm = math.sqrt(sum(v * v for v in self.orientation_xyzw))
        if norm <= 1e-12:
            raise ValueError("orientation_xyzw must be non-zero")
        return self


class GraspCandidateModel(_Model):
    candidate_id: str
    family: str
    shape: str
    grasp_pose: PoseSpec
    pregrasp_pose: PoseSpec
    retreat_pose: PoseSpec
    approach_direction: list[float] = Field(min_length=3, max_length=3)
    opening_m: float = Field(gt=0.0, le=0.08)
    predicted_width_m: float = Field(gt=0.0)
    score: float
    feasible: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)
    score_terms: dict[str, float] = Field(default_factory=dict)
    geometry_evidence: dict[str, Any] = Field(default_factory=dict)
    planning_evidence: dict[str, Any] = Field(default_factory=dict)
    force_closure_certified: bool = False


class TableDestination(_Model):
    kind: Literal["table_pose"] = "table_pose"
    pose: PoseSpec


class RegionDestination(_Model):
    kind: Literal["marked_region"] = "marked_region"
    region_object_id: str = Field(min_length=1)


class ContainerDestination(_Model):
    kind: Literal["container"] = "container"
    container_object_id: str = Field(min_length=1)


class SupportDestination(_Model):
    kind: Literal["support_object"] = "support_object"
    support_object_id: str = Field(min_length=1)
    align_yaw: bool = True


class RelativeDestination(_Model):
    kind: Literal["relative_object"] = "relative_object"
    reference_object_id: str = Field(min_length=1)
    relation: Literal["left_of", "right_of", "in_front_of", "behind", "near"]
    gap_m: float | None = Field(default=None, ge=0.0, le=0.5)


DestinationSpec = Annotated[
    TableDestination
    | RegionDestination
    | ContainerDestination
    | SupportDestination
    | RelativeDestination,
    Field(discriminator="kind"),
]


def _timeout_field(value: float | None, name: str = "timeout_s") -> float | None:
    if value is None:
        return None
    number = _finite_float(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


class SkillParams(_Model):
    timeout_s: float | None = None

    @field_validator("timeout_s")
    @classmethod
    def _timeout(cls, value: float | None) -> float | None:
        return _timeout_field(value)


class ReachParams(SkillParams):
    target_pose: PoseSpec
    position_tolerance_m: float | None = Field(default=None, gt=0.0)
    orientation_tolerance_rad: float | None = Field(default=None, gt=0.0)


class GraspParams(SkillParams):
    target_object_id: str = Field(min_length=1)
    candidate_index: int = Field(default=-1, ge=-1)
    max_candidates: int | None = Field(default=None, ge=1, le=64)
    open_width_m: float | None = Field(default=None, gt=0.0, le=0.08)
    close_max_effort_n: float | None = Field(default=None, ge=0.0, le=100.0)


class PickParams(GraspParams):
    lift_height_m: float | None = Field(default=None, gt=0.0, le=0.4)
    verification_extra_object_ids: list[str] = Field(default_factory=list)
    visual_verification: bool = True


class PlaceParams(SkillParams):
    held_object_id: str | None = None
    destination: DestinationSpec
    retreat_distance_m: float | None = Field(default=None, gt=0.0, le=0.3)
    verification_extra_object_ids: list[str] = Field(default_factory=list)
    settle_time_s: float | None = Field(default=None, ge=0.0, le=5.0)


class StackParams(SkillParams):
    held_object_id: str | None = None
    support_object_id: str = Field(min_length=1)
    align_yaw: bool = True
    retreat_distance_m: float | None = Field(default=None, gt=0.0, le=0.3)
    verification_extra_object_ids: list[str] = Field(default_factory=list)
    settle_time_s: float | None = Field(default=None, ge=0.0, le=5.0)


class ReleaseParams(SkillParams):
    held_object_id: str | None = None
    open_width_m: float | None = Field(default=None, gt=0.0, le=0.08)


class RetreatParams(SkillParams):
    distance_m: float | None = Field(default=None, gt=0.0, le=0.4)
    direction: Literal["up", "back", "along_tool_z"] = "up"


class PushParams(SkillParams):
    target_object_id: str = Field(min_length=1)
    direction_xy: list[float] | None = Field(default=None, min_length=2, max_length=2)
    displacement_m: float | None = Field(default=None, gt=0.0, le=0.5)
    destination_object_id: str | None = None
    destination_xy: list[float] | None = Field(default=None, min_length=2, max_length=2)
    position_tolerance_m: float | None = Field(default=None, gt=0.0, le=0.2)
    lateral_tolerance_m: float | None = Field(default=None, gt=0.0, le=0.2)
    speed_scale: float | None = Field(default=None, ge=1.0, le=8.0)

    @model_validator(mode="after")
    def _require_direction_or_destination(self) -> PushParams:
        has_direction = self.direction_xy is not None and self.displacement_m is not None
        has_dest = self.destination_object_id is not None or self.destination_xy is not None
        if not has_direction and not has_dest:
            raise ValueError(
                "push requires direction_xy+displacement_m or a destination_object_id/destination_xy"
            )
        if self.direction_xy is not None:
            norm = math.hypot(self.direction_xy[0], self.direction_xy[1])
            if not math.isfinite(norm) or norm <= 1e-9:
                raise ValueError("direction_xy must be a non-zero finite 2D vector")
        if self.direction_xy is not None and self.displacement_m is None:
            raise ValueError("direction_xy requires displacement_m")
        return self


class MoveToPerceptionPoseParams(SkillParams):
    position_tolerance_rad: float | None = Field(default=None, gt=0.0, le=0.5)


class MoveHomeParams(SkillParams):
    position_tolerance_rad: float | None = Field(default=None, gt=0.0, le=0.5)


class SkillFeedbackModel(_Model):
    phase: str
    progress: float = Field(ge=0.0, le=1.0)
    target_object_id: str = ""
    status: str = "RUNNING"
    failure_information: str = ""


class SkillResultModel(_Model):
    skill_name: str
    outcome: OutcomeCode
    success: bool
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    holding_state: dict[str, Any] = Field(default_factory=dict)
    scene_version: int = 0
    reset_generation: int = 0
    effects: dict[str, Any] = Field(default_factory=dict)
    trace_id: str = ""
    trace_path: str = ""
    stage_timings_s: dict[str, float] = Field(default_factory=dict)
    final_observation_id: str = ""
    recovery_hints: list[str] = Field(default_factory=list)


class SkillMetadataModel(_Model):
    name: str
    description: str
    parameters_model: str
    preconditions: list[str]
    effects: list[str]
    outcomes: list[str]
    required_observations: list[str]
    limitations: list[str]
    parameters_schema: dict[str, Any]


__all__ = [
    "ContainerDestination",
    "DestinationSpec",
    "GraspCandidateModel",
    "GraspParams",
    "HoldingState",
    "MoveHomeParams",
    "MoveToPerceptionPoseParams",
    "OutcomeCode",
    "PickParams",
    "PlaceParams",
    "PoseSpec",
    "PushParams",
    "ReachParams",
    "RegionDestination",
    "RelativeDestination",
    "ReleaseParams",
    "RetreatParams",
    "SkillFeedbackModel",
    "SkillMetadataModel",
    "SkillParams",
    "SkillResultModel",
    "StackParams",
    "SupportDestination",
    "TableDestination",
]
