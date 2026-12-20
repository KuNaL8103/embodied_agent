"""Consistent holding-state and carried-object attachment bookkeeping."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from embodied_motion.collision_objects import CollisionObject
from embodied_motion.planning_types import (
    GeometryType,
    Pose,
    Provenance,
    compose_pose,
    inverse_pose,
)

from .types import GraspCandidateModel, HoldingState

HOLDING_SCHEMA_VERSION = 1


def conservative_collision_for_node(
    node: Any,
    *,
    padding_m: float,
    uncertainty_scale: float = 1.0,
    object_id: str | None = None,
) -> CollisionObject:
    """Build conservative carried geometry from one perception-derived node."""

    shape = str(getattr(node, "shape", "") or "").lower()
    size = [float(v) for v in getattr(node, "size_m", [0.0, 0.0, 0.0])]
    if len(size) != 3 or any(v <= 0.0 for v in size):
        raise ValueError(f"invalid node dimensions for carried collision: {size}")
    orientation = tuple(float(v) for v in getattr(node, "orientation_xyzw", (0.0, 0.0, 0.0, 1.0)))
    position = tuple(float(v) for v in getattr(node, "position_m", (0.0, 0.0, 0.0)))
    dim_unc = max(float(v) for v in getattr(node, "dimension_uncertainty_m", (0.01,)))
    pos_unc = max(float(v) for v in getattr(node, "position_uncertainty_m", (0.01,)))
    uncertainty = max(0.0, max(dim_unc, pos_unc) * float(uncertainty_scale))
    padded = max(0.0, float(padding_m))
    metadata = {
        "scene_node_id": str(getattr(node, "object_id", "")),
        "label": str(getattr(node, "label", "")),
        "shape": shape,
        "carried_representation": "conservative_perception_estimate",
        "geometry_source": "observation_derived_perception_estimate",
        "uncertainty_scale": float(uncertainty_scale),
    }
    obj_id = str(object_id or getattr(node, "object_id", "carried_object"))
    if shape == "cylinder" or shape == "cup" or shape == "container":
        radius = max(0.002, 0.5 * max(size[0], size[1]))
        return CollisionObject(
            object_id=obj_id,
            geometry_type=GeometryType.CYLINDER,
            position_m=position,
            orientation_xyzw=orientation,
            radius_m=float(radius),
            height_m=float(max(size[2], 0.004)),
            frame_id=str(getattr(node, "frame_id", "world") or "world"),
            padding_m=padded,
            uncertainty_m=float(min(uncertainty, 0.25)),
            timestamp_s=float(getattr(node, "timestamp_s", 0.0) or 0.0),
            source=Provenance.CARRIED_ESTIMATE,
            metadata=metadata,
        )
    if shape == "sphere":
        radius = max(0.002, 0.5 * float(size[2]))
        return CollisionObject(
            object_id=obj_id,
            geometry_type=GeometryType.SPHERE,
            position_m=position,
            orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            radius_m=float(radius),
            frame_id=str(getattr(node, "frame_id", "world") or "world"),
            padding_m=padded,
            uncertainty_m=float(min(uncertainty, 0.25)),
            timestamp_s=float(getattr(node, "timestamp_s", 0.0) or 0.0),
            source=Provenance.CARRIED_ESTIMATE,
            metadata=metadata,
        )
    return CollisionObject(
        object_id=obj_id,
        geometry_type=GeometryType.OBB,
        position_m=position,
        orientation_xyzw=orientation,
        size_m=(float(size[0]), float(size[1]), float(size[2])),
        frame_id=str(getattr(node, "frame_id", "world") or "world"),
        padding_m=padded,
        uncertainty_m=float(min(uncertainty, 0.25)),
        timestamp_s=float(getattr(node, "timestamp_s", 0.0) or 0.0),
        source=Provenance.CARRIED_ESTIMATE,
        metadata=metadata,
    )


def evaluate_grasp_contact(
    *,
    expected_label: str,
    predicted_object_width_m: float,
    measured_width_m: float,
    effort_n: float,
    stalled: bool,
    contact_evidence: bool,
    config: Any,
) -> dict[str, Any]:
    """Classify physical gripper closing evidence without claiming object identity."""

    gripper_cfg = config.gripper
    closed_gap = float(gripper_cfg.closed_pad_gap_m)
    expected_public = max(0.0, float(predicted_object_width_m) - closed_gap)
    tolerance = float(gripper_cfg.width_consistent_tolerance_m)
    effort_contact = float(effort_n) >= float(gripper_cfg.contact_effort_min_n)
    nonzero_opening = float(measured_width_m) > float(gripper_cfg.min_grasp_width_m)
    has_contact = bool(
        stalled
        or contact_evidence
        or (effort_contact and nonzero_opening)
        or (measured_width_m > max(closed_gap + 0.004, 0.5 * expected_public))
    )
    width_delta = float(measured_width_m) - float(expected_public)
    if not has_contact and float(measured_width_m) <= closed_gap + 0.005 and not stalled:
        classification = "closed_without_object"
        reason = "gripper fully closed without contact evidence"
    elif has_contact and abs(width_delta) <= tolerance:
        classification = "contact_consistent_with_expected_width"
        reason = "contact evidence and measured opening consistent with estimated object width"
    elif has_contact and width_delta > tolerance:
        classification = "contact_wider_than_expected"
        reason = "measured opening wider than estimated object width"
    elif has_contact and width_delta < -tolerance:
        classification = "contact_narrower_than_expected"
        reason = "measured opening narrower than estimated object width"
    else:
        classification = "inconclusive"
        reason = "insufficient contact/opening evidence"
    return {
        "classification": classification,
        "reason": reason,
        "expected_object_width_m": float(predicted_object_width_m),
        "expected_public_width_m": float(expected_public),
        "measured_width_m": float(measured_width_m),
        "width_delta_m": float(width_delta),
        "width_tolerance_m": float(tolerance),
        "effort_n": float(effort_n),
        "stalled": bool(stalled),
        "contact_evidence": bool(has_contact),
        "effort_contact": bool(effort_contact),
        "nonzero_opening": bool(nonzero_opening),
        "expected_label": str(expected_label),
    }


@dataclass
class HoldingRecord:
    state: HoldingState = HoldingState.EMPTY
    object_id: str = ""
    label: str = ""
    color: str = ""
    shape: str = ""
    scene_version: int = 0
    reset_generation: int = 0
    candidate: dict[str, Any] | None = None
    node_snapshot: dict[str, Any] | None = None
    collision_object: dict[str, Any] | None = None
    pose_in_tcp: dict[str, Any] | None = None
    measured_width_m: float | None = None
    grasp_width_m: float | None = None
    effort_n: float = 0.0
    contact_evidence: bool = False
    grasp_classification: str = ""
    previous_state: str = ""
    reason: str = ""
    updated_monotonic_s: float = field(default_factory=time.monotonic)
    width_history_m: list[float] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    visual_confirmation: bool = False
    proprioceptive_confirmation: bool = False
    verification_mode: str = ""
    attachment_active: bool = False
    last_known_world_pose: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": HOLDING_SCHEMA_VERSION,
            "state": self.state.value,
            "object_id": self.object_id,
            "label": self.label,
            "color": self.color,
            "shape": self.shape,
            "scene_version": int(self.scene_version),
            "reset_generation": int(self.reset_generation),
            "candidate": self.candidate,
            "node_snapshot": self.node_snapshot,
            "collision_object": self.collision_object,
            "pose_in_tcp": self.pose_in_tcp,
            "measured_width_m": self.measured_width_m,
            "grasp_width_m": self.grasp_width_m,
            "effort_n": float(self.effort_n),
            "contact_evidence": bool(self.contact_evidence),
            "grasp_classification": self.grasp_classification,
            "previous_state": self.previous_state,
            "reason": self.reason,
            "updated_monotonic_s": float(self.updated_monotonic_s),
            "width_history_m": [float(v) for v in self.width_history_m],
            "events": list(self.events[-64:]),
            "visual_confirmation": bool(self.visual_confirmation),
            "proprioceptive_confirmation": bool(self.proprioceptive_confirmation),
            "verification_mode": self.verification_mode,
            "attachment_active": bool(self.attachment_active),
            "last_known_world_pose": self.last_known_world_pose,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> HoldingRecord:
        data = dict(payload)
        data.pop("schema_version", None)
        data["state"] = HoldingState(str(data.get("state", "EMPTY")))
        allowed = {name for name in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in allowed})


class HoldingStateManager:
    """Single owner of consistent holding state transitions and attachments."""

    def __init__(self, config: Any) -> None:
        self.config = config
        self.record = HoldingRecord()

    @property
    def state(self) -> HoldingState:
        return self.record.state

    @property
    def object_id(self) -> str:
        return self.record.object_id

    @property
    def attachment_active(self) -> bool:
        return bool(self.record.attachment_active)

    def _transition(
        self,
        state: HoldingState,
        reason: str,
        **updates: Any,
    ) -> HoldingRecord:
        previous = self.record.state.value
        updated = HoldingRecord(**{**self.record.__dict__, **updates})
        updated.previous_state = previous
        updated.state = state
        updated.reason = str(reason)
        updated.updated_monotonic_s = time.monotonic()
        event = {
            "from": previous,
            "to": state.value,
            "reason": str(reason),
            "object_id": updated.object_id,
            "monotonic_s": updated.updated_monotonic_s,
        }
        updated.events = list(self.record.events)
        updated.events.append(event)
        updated.events = updated.events[-64:]
        self.record = updated
        return self.record

    def reset_empty(self, reason: str = "reset") -> HoldingRecord:
        return self._transition(
            HoldingState.EMPTY,
            reason,
            object_id="",
            label="",
            color="",
            shape="",
            candidate=None,
            node_snapshot=None,
            collision_object=None,
            pose_in_tcp=None,
            measured_width_m=None,
            grasp_width_m=None,
            effort_n=0.0,
            contact_evidence=False,
            grasp_classification="",
            visual_confirmation=False,
            proprioceptive_confirmation=False,
            verification_mode="",
            attachment_active=False,
            width_history_m=[],
            last_known_world_pose=None,
        )

    def begin_candidate(
        self,
        *,
        node: Any,
        candidate: GraspCandidateModel,
        scene_version: int,
        reset_generation: int,
    ) -> HoldingRecord:
        return self._transition(
            HoldingState.CANDIDATE,
            "grasp candidate selected",
            object_id=str(node.object_id),
            label=str(node.label),
            color=str(node.color),
            shape=str(node.shape),
            scene_version=int(scene_version),
            reset_generation=int(reset_generation),
            candidate=candidate.model_dump(mode="json"),
            node_snapshot=node.model_dump(mode="json"),
            collision_object=None,
            pose_in_tcp=None,
            measured_width_m=None,
            grasp_width_m=None,
            effort_n=0.0,
            contact_evidence=False,
            grasp_classification="",
            visual_confirmation=False,
            proprioceptive_confirmation=False,
            verification_mode="",
            attachment_active=False,
            width_history_m=[],
            last_known_world_pose=None,
        )

    def provisional_grasp(
        self,
        *,
        node: Any,
        candidate: GraspCandidateModel,
        tcp_pose: Pose,
        measured_width_m: float,
        effort_n: float,
        contact_evidence: bool,
        classification: dict[str, Any],
        scene_version: int,
        reset_generation: int,
    ) -> HoldingRecord:
        object_pose = Pose(
            tuple(float(v) for v in node.position_m),
            tuple(float(v) for v in node.orientation_xyzw),
        )
        pose_in_tcp = compose_pose(inverse_pose(tcp_pose), object_pose)
        collision = conservative_collision_for_node(
            node,
            padding_m=float(self.config.scene.carried_extra_padding_m),
            uncertainty_scale=float(self.config.scene.carried_uncertainty_scale),
        )
        return self._transition(
            HoldingState.PROVISIONALLY_HELD,
            str(classification.get("reason", "provisional contact grasp")),
            object_id=str(node.object_id),
            label=str(node.label),
            color=str(node.color),
            shape=str(node.shape),
            scene_version=int(scene_version),
            reset_generation=int(reset_generation),
            candidate=candidate.model_dump(mode="json"),
            node_snapshot=node.model_dump(mode="json"),
            collision_object=collision.as_dict(),
            pose_in_tcp=pose_in_tcp.to_dict(),
            measured_width_m=float(measured_width_m),
            grasp_width_m=float(measured_width_m),
            effort_n=float(effort_n),
            contact_evidence=True,
            grasp_classification=str(classification.get("classification", "")),
            visual_confirmation=False,
            proprioceptive_confirmation=False,
            verification_mode="provisional_contact",
            attachment_active=True,
            width_history_m=[float(measured_width_m)],
            last_known_world_pose=object_pose.to_dict(),
        )

    def record_width(self, measured_width_m: float) -> dict[str, Any]:
        width = float(measured_width_m)
        history = list(self.record.width_history_m) + [width]
        history = history[-32:]
        baseline = (
            float(self.record.grasp_width_m) if self.record.grasp_width_m is not None else width
        )
        delta = abs(width - baseline)
        slip_limit = float(self.config.pick.slip_width_delta_m)
        slipped = bool(delta > slip_limit or width <= float(self.config.gripper.min_grasp_width_m))
        self.record.width_history_m = history
        self.record.measured_width_m = width
        self.record.updated_monotonic_s = time.monotonic()
        return {
            "measured_width_m": width,
            "baseline_width_m": baseline,
            "delta_m": float(delta),
            "slip_limit_m": slip_limit,
            "slipped": slipped,
        }

    def mark_verified_held(
        self,
        *,
        visual_confirmation: bool,
        proprioceptive_confirmation: bool,
        verification_mode: str,
        reason: str = "lift and hold verification passed",
    ) -> HoldingRecord:
        return self._transition(
            HoldingState.VERIFIED_HELD,
            reason,
            visual_confirmation=bool(visual_confirmation),
            proprioceptive_confirmation=bool(proprioceptive_confirmation),
            verification_mode=str(verification_mode),
            attachment_active=True,
        )

    def mark_uncertain(self, reason: str) -> HoldingRecord:
        keep_attachment = bool(self.record.attachment_active)
        return self._transition(
            HoldingState.UNCERTAIN,
            reason,
            proprioceptive_confirmation=False,
            attachment_active=keep_attachment,
        )

    def mark_slip(self, reason: str) -> HoldingRecord:
        return self._transition(
            HoldingState.LOST,
            reason,
            proprioceptive_confirmation=False,
            attachment_active=False,
            collision_object=None,
            pose_in_tcp=None,
        )

    def mark_lost(self, reason: str) -> HoldingRecord:
        return self.mark_slip(reason)

    def mark_released(
        self,
        *,
        object_id: str,
        measured_width_m: float,
        last_world_pose: dict[str, Any] | None = None,
        reason: str = "gripper opened after placement",
    ) -> HoldingRecord:
        return self._transition(
            HoldingState.RELEASED,
            reason,
            object_id=str(object_id),
            measured_width_m=float(measured_width_m),
            attachment_active=False,
            collision_object=None,
            pose_in_tcp=None,
            last_known_world_pose=last_world_pose,
            width_history_m=list(self.record.width_history_m) + [float(measured_width_m)],
        )

    def handle_reset_generation(self, reset_generation: int) -> bool:
        """Invalidate any held state when the simulator reset generation changes."""

        generation = int(reset_generation)
        if self.record.state == HoldingState.EMPTY and self.record.reset_generation == 0:
            self.record.reset_generation = generation
            return False
        if generation != int(self.record.reset_generation):
            self.reset_empty(
                f"reset generation changed {self.record.reset_generation}->{generation}"
            )
            self.record.reset_generation = generation
            return True
        return False

    def carried_collision_object(self) -> CollisionObject | None:
        if not self.record.attachment_active or self.record.collision_object is None:
            return None
        return CollisionObject.from_dict(self.record.collision_object)

    def pose_in_tcp_pose(self) -> Pose | None:
        if not self.record.attachment_active or self.record.pose_in_tcp is None:
            return None
        return Pose.from_dict(self.record.pose_in_tcp)

    def require_attachment(self) -> tuple[CollisionObject, Pose] | None:
        obj = self.carried_collision_object()
        pose = self.pose_in_tcp_pose()
        if obj is None or pose is None:
            return None
        return obj, pose

    def as_dict(self) -> dict[str, Any]:
        return self.record.as_dict()
