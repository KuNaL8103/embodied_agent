"""Contact classification for tabletop manipulation safety monitoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

ROBOT = "robot"
GRIPPER = "gripper"
TABLE = "table"
STATIC_ENV = "static_env"
MOVABLE = "movable"
INTERACTIVE_OBJECT = "interactive_object"  # trays/containers that support objects
IGNORED = "ignored"

CATEGORY_SELF = "robot_self_contact"
CATEGORY_ROBOT_TABLE = "robot_table_contact"
CATEGORY_ROBOT_STATIC = "robot_static_environment_contact"
CATEGORY_ROBOT_OBJECT = "robot_object_contact"
CATEGORY_GRIPPER_OBJECT = "gripper_object_contact"
CATEGORY_OBJECT_SUPPORT = "object_support_contact"
CATEGORY_OBJECT_OBJECT = "object_object_contact"

# Faults downgrade the safety state to DEGRADED; intentional/expected contacts do not.
FAULT_CATEGORIES = {
    CATEGORY_SELF,
    CATEGORY_ROBOT_TABLE,
    CATEGORY_ROBOT_STATIC,
    CATEGORY_ROBOT_OBJECT,
}

FAULT_FORCE_THRESHOLD_N = 0.5


@dataclass
class ContactSummary:
    counts: dict[str, int] = field(default_factory=dict)
    fault_forces: dict[str, float] = field(default_factory=dict)
    faults: dict[str, str] = field(default_factory=dict)
    max_force_n: float = 0.0
    interactions: list[tuple[int, int, str, float]] = field(default_factory=list)

    def as_dict(self, *, anonymized: bool = True) -> dict[str, Any]:
        gripper_forces = [
            force
            for _, _, category, force in self.interactions
            if category == CATEGORY_GRIPPER_OBJECT
        ]
        return {
            "counts": dict(sorted(self.counts.items())),
            "fault_forces_n": {k: round(v, 4) for k, v in sorted(self.fault_forces.items())},
            "faults": dict(sorted(self.faults.items())),
            "max_force_n": round(self.max_force_n, 4),
            "gripper_object_contact_count": len(gripper_forces),
            "gripper_object_contact_force_sum_n": round(float(sum(gripper_forces)), 4),
            "gripper_object_contact_force_max_n": round(
                float(max(gripper_forces)) if gripper_forces else 0.0, 4
            ),
        }


def classify_pair(class_a: str, class_b: str) -> str:
    """Deterministically classify a pair of body classes."""
    pair = tuple(sorted((class_a, class_b)))
    if IGNORED in pair:
        return "ignored"
    if class_a in (ROBOT, GRIPPER) and class_b in (ROBOT, GRIPPER):
        return CATEGORY_SELF
    if pair == tuple(sorted((ROBOT, TABLE))):
        return CATEGORY_ROBOT_TABLE
    if pair == tuple(sorted((ROBOT, STATIC_ENV))):
        return CATEGORY_ROBOT_STATIC
    if pair == tuple(sorted((GRIPPER, TABLE))):
        # Fingertips grazing the table are a robot-table safety fault.
        return CATEGORY_ROBOT_TABLE
    if pair == tuple(sorted((GRIPPER, STATIC_ENV))):
        return CATEGORY_ROBOT_STATIC
    if pair == tuple(sorted((ROBOT, MOVABLE))):
        return CATEGORY_ROBOT_OBJECT
    if pair == tuple(sorted((ROBOT, INTERACTIVE_OBJECT))):
        return CATEGORY_ROBOT_OBJECT
    if pair == tuple(sorted((GRIPPER, MOVABLE))):
        return CATEGORY_GRIPPER_OBJECT
    if pair == tuple(sorted((GRIPPER, INTERACTIVE_OBJECT))):
        return CATEGORY_GRIPPER_OBJECT
    if pair == tuple(sorted((MOVABLE, TABLE))):
        return CATEGORY_OBJECT_SUPPORT
    if pair == tuple(sorted((MOVABLE, STATIC_ENV))):
        # Floor contacts are support; obstacle contacts are object-object style.
        return CATEGORY_OBJECT_SUPPORT
    if pair == tuple(sorted((MOVABLE, INTERACTIVE_OBJECT))):
        return CATEGORY_OBJECT_SUPPORT
    if pair == tuple(sorted((INTERACTIVE_OBJECT, TABLE))):
        return CATEGORY_OBJECT_SUPPORT
    if pair == tuple(sorted((INTERACTIVE_OBJECT, STATIC_ENV))):
        return CATEGORY_OBJECT_SUPPORT
    if pair == tuple(sorted((MOVABLE, MOVABLE))):
        return CATEGORY_OBJECT_OBJECT
    if pair == tuple(sorted((INTERACTIVE_OBJECT, INTERACTIVE_OBJECT))):
        return CATEGORY_OBJECT_SUPPORT
    if TABLE in pair and STATIC_ENV in pair:
        return CATEGORY_OBJECT_SUPPORT
    return "ignored"


def _body_class_map(
    model: mujoco.MjModel,
    robot_body_ids: set[int],
    gripper_body_ids: set[int],
    table_body_id: int,
    interactive_body_ids: set[int],
) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for body_id in range(model.nbody):
        if body_id in robot_body_ids:
            mapping[body_id] = ROBOT
        elif body_id in gripper_body_ids:
            mapping[body_id] = GRIPPER
        elif body_id == table_body_id:
            mapping[body_id] = TABLE
        elif body_id == 0:
            mapping[body_id] = STATIC_ENV
        elif body_id in interactive_body_ids:
            mapping[body_id] = INTERACTIVE_OBJECT
        else:
            # Bodies with a free joint are movable objects; fixed bodies are static.
            body_joint_start = int(model.body_jntadr[body_id])
            joint_count = int(model.body_jntnum[body_id])
            is_free = False
            for j in range(body_joint_start, body_joint_start + joint_count):
                if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    is_free = True
                    break
            if is_free:
                category = None
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
                if name.startswith("tray_") or name.startswith("container_"):
                    category = INTERACTIVE_OBJECT
                else:
                    category = MOVABLE
                mapping[body_id] = category
            else:
                mapping[body_id] = STATIC_ENV
    return mapping


class ContactMonitor:
    """Classify active MuJoCo contacts after each physics step."""

    def __init__(
        self,
        model: mujoco.MjModel,
        robot_body_ids: set[int],
        finger_body_ids: set[int],
        table_body_id: int,
        interactive_body_ids: set[int] | None = None,
        *,
        fault_force_threshold_n: float = FAULT_FORCE_THRESHOLD_N,
    ) -> None:
        self.model = model
        self.fault_force_threshold_n = float(fault_force_threshold_n)
        self._body_class = _body_class_map(
            model,
            robot_body_ids=robot_body_ids,
            gripper_body_ids=finger_body_ids,
            table_body_id=table_body_id,
            interactive_body_ids=interactive_body_ids or set(),
        )
        self._force_buffer = np.zeros((6, 1), dtype=np.float64)

    def classify_active_contacts(self, data: mujoco.MjData) -> ContactSummary:
        summary = ContactSummary()
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            body1 = int(self.model.geom_bodyid[geom1])
            body2 = int(self.model.geom_bodyid[geom2])
            class1 = self._body_class.get(body1, IGNORED)
            class2 = self._body_class.get(body2, IGNORED)
            category = classify_pair(class1, class2)
            if category == "ignored":
                continue
            mujoco.mj_contactForce(self.model, data, index, self._force_buffer)
            normal_force = abs(float(self._force_buffer[0, 0]))
            summary.counts[category] = summary.counts.get(category, 0) + 1
            summary.max_force_n = max(summary.max_force_n, normal_force)
            if category == CATEGORY_GRIPPER_OBJECT:
                summary.interactions.append((geom1, geom2, category, normal_force))
            if category in FAULT_CATEGORIES and normal_force >= self.fault_force_threshold_n:
                summary.fault_forces[category] = max(
                    summary.fault_forces.get(category, 0.0), normal_force
                )
                name1 = (
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body1) or f"body{body1}"
                )
                name2 = (
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body2) or f"body{body2}"
                )
                summary.faults[category] = (
                    f"contact category {category} ({name1}<->{name2}) "
                    f"with normal force {normal_force:.3f} N"
                )
        return summary
