"""Deterministic symbolic scene state and hypothetical skill-effect simulation."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from embodied_scene.graph import ObjectNodeModel, SceneGraphModel

from .configuration import PlanningConfig
from .schemas import GoalPredicateModel


class TruthValue(StrEnum):
    OBSERVED_TRUE = "OBSERVED_TRUE"
    OBSERVED_FALSE = "OBSERVED_FALSE"
    UNKNOWN = "UNKNOWN"
    UNCERTAIN = "UNCERTAIN"
    STALE = "STALE"


class HoldingKind(StrEnum):
    EMPTY = "EMPTY"
    HOLDING = "HOLDING"
    UNCERTAIN = "UNCERTAIN"
    UNKNOWN = "UNKNOWN"


@dataclass
class HoldingInfo:
    kind: HoldingKind = HoldingKind.EMPTY
    object_id: str = ""
    provisional: bool = False
    state_label: str = "EMPTY"
    source: str = "default_empty_assumption"
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "object_id": self.object_id,
            "provisional": bool(self.provisional),
            "state_label": self.state_label,
            "source": self.source,
            "reason": self.reason,
        }

    @property
    def gripper_empty(self) -> bool:
        return self.kind == HoldingKind.EMPTY


def parse_holding_state(
    payload: str | dict[str, Any] | None,
) -> tuple[HoldingInfo, ObjectNodeModel | None]:
    """Parse holding state supplied by the caller (skills holding-state JSON)."""

    if payload is None or payload == "":
        return (
            HoldingInfo(
                kind=HoldingKind.EMPTY,
                state_label="EMPTY",
                source="default_empty_assumption",
                reason="holding_state_json omitted; only valid for planning requests starting empty",
            ),
            None,
        )
    data: Any = payload
    if isinstance(payload, str):
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid holding_state_json: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("holding_state_json must be a JSON object")
    if "holding" in data and isinstance(data["holding"], dict) and "state" not in data:
        data = data["holding"]
    raw_state = str(data.get("state", "EMPTY") or "EMPTY").strip().upper()
    object_id = str(data.get("object_id", "") or "").strip()
    node_snapshot: ObjectNodeModel | None = None
    snapshot = data.get("node_snapshot")
    if isinstance(snapshot, dict) and snapshot:
        try:
            node_snapshot = ObjectNodeModel.model_validate(snapshot)
        except Exception:  # noqa: BLE001
            node_snapshot = None
    if raw_state in ("EMPTY", "RELEASED", "LOST"):
        return (
            HoldingInfo(
                kind=HoldingKind.EMPTY,
                state_label=raw_state,
                source="explicit",
                reason="gripper empty per explicit holding state",
            ),
            node_snapshot,
        )
    if raw_state in ("VERIFIED_HELD", "PROVISIONALLY_HELD"):
        if not object_id:
            raise ValueError(f"holding state {raw_state} requires object_id")
        return (
            HoldingInfo(
                kind=HoldingKind.HOLDING,
                object_id=object_id,
                provisional=raw_state == "PROVISIONALLY_HELD",
                state_label=raw_state,
                source="explicit",
                reason="explicit holding state",
            ),
            node_snapshot,
        )
    if raw_state in ("CANDIDATE", "UNCERTAIN"):
        return (
            HoldingInfo(
                kind=HoldingKind.UNCERTAIN,
                object_id=object_id,
                state_label=raw_state,
                source="explicit",
                reason=f"holding state {raw_state} blocks planning/motion until resolved",
            ),
            node_snapshot,
        )
    raise ValueError(f"unsupported holding state {raw_state!r}")


@dataclass
class SymbolicState:
    """Mutable hypothetical state used only for deterministic plan validation."""

    scene_id: str
    scene_version: int
    reset_generation: int
    scene_freshness: str
    planning_usable: bool
    frame_id: str = "world"
    robot_base_frame: str = "panda_link0"
    nodes: dict[str, ObjectNodeModel] = field(default_factory=dict)
    positions: dict[str, list[float]] = field(default_factory=dict)
    supports: dict[str, str] = field(default_factory=dict)
    inside: set[tuple[str, str]] = field(default_factory=set)
    on_top_of: set[tuple[str, str]] = field(default_factory=set)
    supported_by: set[tuple[str, str]] = field(default_factory=set)
    in_region: set[tuple[str, str]] = field(default_factory=set)
    relative: set[tuple[str, str, str]] = field(default_factory=set)
    obstructing: set[tuple[str, str]] = field(default_factory=set)
    obstructing_uncertain: set[tuple[str, str]] = field(default_factory=set)
    holding: HoldingInfo = field(default_factory=HoldingInfo)
    held_provisional: bool = False
    held_object_id: str = ""
    moved_ids: set[str] = field(default_factory=set)
    initial_positions: dict[str, list[float]] = field(default_factory=dict)
    container_contents: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)
    stale: bool = False

    @classmethod
    def from_graph(
        cls,
        graph: SceneGraphModel,
        holding: HoldingInfo | None = None,
        held_snapshot: ObjectNodeModel | None = None,
        config: PlanningConfig | None = None,
    ) -> SymbolicState:
        metadata = graph.metadata
        state = cls(
            scene_id=str(graph.scene_id),
            scene_version=int(metadata.scene_version),
            reset_generation=int(metadata.reset_generation),
            scene_freshness=str(metadata.scene_freshness),
            planning_usable=bool(metadata.planning_usable),
            frame_id=str(metadata.frame_id or "world"),
            robot_base_frame=str(metadata.robot_base_frame or "panda_link0"),
            holding=holding or HoldingInfo(),
        )
        allowed = (
            set(config.planning.allowed_scene_freshness) if config else {"CURRENT", "STABLE_AGED"}
        )
        state.stale = (
            not state.planning_usable
            or state.scene_freshness.upper() not in allowed
            or state.scene_freshness.upper() in ("STALE", "RESET_INVALIDATED", "TF_UNAVAILABLE")
        )
        for node in graph.objects:
            state.nodes[node.object_id] = node
            state.positions[node.object_id] = [float(v) for v in node.position_m]
            support = str(node.support_surface or "unknown")
            if support and support != "unknown":
                state.supports[node.object_id] = support
        if not state.holding.gripper_empty and state.holding.object_id:
            state.held_object_id = state.holding.object_id
            state.held_provisional = bool(state.holding.provisional)
            if state.holding.object_id not in state.nodes and held_snapshot is not None:
                state.nodes[held_snapshot.object_id] = held_snapshot
                state.positions[held_snapshot.object_id] = [
                    float(v) for v in held_snapshot.position_m
                ]
                state.warnings.append(
                    f"holding object {held_snapshot.object_id} taken from explicit node_snapshot"
                )
        for relation in graph.relations:
            subject = relation.subject_id
            obj = relation.object_id
            if subject not in state.nodes or obj not in state.nodes:
                continue
            if relation.status == "ASSERTED":
                if relation.predicate == "inside":
                    state.inside.add((subject, obj))
                    state.supports[subject] = obj
                    state.container_contents.setdefault(obj, []).append(subject)
                elif relation.predicate == "on_top_of":
                    state.on_top_of.add((subject, obj))
                    state.supports[subject] = obj
                elif relation.predicate == "supported_by":
                    state.supported_by.add((subject, obj))
                    state.supports[subject] = obj
                elif relation.predicate in (
                    "left_of",
                    "right_of",
                    "in_front_of",
                    "behind",
                    "near",
                ):
                    state.relative.add((subject, relation.predicate, obj))
                elif relation.predicate == "obstructing":
                    state.obstructing.add((subject, obj))
            elif relation.status == "UNCERTAIN":
                if relation.predicate == "obstructing":
                    state.obstructing_uncertain.add((subject, obj))
        state.initial_positions = copy.deepcopy(state.positions)
        return state

    def clone(self) -> SymbolicState:
        cloned = copy.copy(self)
        cloned.positions = copy.deepcopy(self.positions)
        cloned.supports = dict(self.supports)
        cloned.inside = set(self.inside)
        cloned.on_top_of = set(self.on_top_of)
        cloned.supported_by = set(self.supported_by)
        cloned.in_region = set(self.in_region)
        cloned.relative = set(self.relative)
        cloned.obstructing = set(self.obstructing)
        cloned.obstructing_uncertain = set(self.obstructing_uncertain)
        cloned.holding = copy.copy(self.holding)
        cloned.moved_ids = set(self.moved_ids)
        cloned.initial_positions = copy.deepcopy(self.initial_positions)
        cloned.container_contents = {k: list(v) for k, v in self.container_contents.items()}
        cloned.warnings = list(self.warnings)
        cloned.history = list(self.history)
        return cloned

    # ------------------------------------------------------------ basic predicates
    def node(self, object_id: str) -> ObjectNodeModel | None:
        return self.nodes.get(object_id)

    def exists_fact(self, object_id: str) -> TruthValue:
        if self.stale:
            return TruthValue.STALE
        return TruthValue.OBSERVED_TRUE if object_id in self.nodes else TruthValue.UNKNOWN

    def visible_fact(self, object_id: str) -> TruthValue:
        if self.stale:
            return TruthValue.STALE
        node = self.nodes.get(object_id)
        if node is None:
            return TruthValue.UNKNOWN
        state = str(node.visibility_state or "").upper()
        if state == "VISIBLE":
            return TruthValue.OBSERVED_TRUE
        if state in ("OCCLUDED", "UNOBSERVED"):
            return TruthValue.OBSERVED_FALSE
        return TruthValue.UNKNOWN

    def geometry_usable_fact(self, object_id: str) -> TruthValue:
        if self.stale:
            return TruthValue.STALE
        node = self.nodes.get(object_id)
        if node is None:
            return TruthValue.UNKNOWN
        if bool(node.partial_observation):
            return TruthValue.UNCERTAIN
        tracking = str(node.tracking_state or "").upper()
        if tracking in ("LOST", "STALE", "OCCLUDED"):
            return TruthValue.STALE
        if (
            str(node.node_kind) != "semantic_object"
            or bool(node.is_unknown_obstacle)
            or not bool(node.geometry_valid)
        ):
            return TruthValue.OBSERVED_FALSE
        return TruthValue.OBSERVED_TRUE

    def reachable_fact(
        self, object_id: str, config: PlanningConfig, workspace_bounds: dict[str, Any]
    ) -> TruthValue:
        if self.stale:
            return TruthValue.STALE
        node = self.nodes.get(object_id)
        if node is None:
            return TruthValue.UNKNOWN
        position = self.positions.get(object_id) or [float(v) for v in node.position_m]
        if len(position) != 3 or any(not math.isfinite(float(v)) for v in position):
            return TruthValue.UNCERTAIN
        x, y, z = (float(v) for v in position)
        bounds = workspace_bounds.get("workspace_bounds_m", {})
        x_b = bounds.get("x", [0.0, 1.0])
        y_b = bounds.get("y", [-0.9, 0.9])
        z_b = bounds.get("z", [0.0, 1.4])
        inside = (
            float(x_b[0]) <= x <= float(x_b[1])
            and float(y_b[0]) <= y <= float(y_b[1])
            and float(z_b[0]) <= z <= float(z_b[1])
        )
        radius = math.sqrt(x * x + y * y)
        reachable = inside and config.planning.min_reach_m <= radius <= config.planning.max_reach_m
        return TruthValue.OBSERVED_TRUE if reachable else TruthValue.OBSERVED_FALSE

    def supported_fact(self, object_id: str) -> TruthValue:
        if self.stale:
            return TruthValue.STALE
        if object_id not in self.nodes:
            return TruthValue.UNKNOWN
        support = self.supports.get(object_id)
        if support is None:
            node = self.nodes[object_id]
            raw = str(node.support_surface or "unknown")
            if raw in ("", "unknown"):
                return TruthValue.UNKNOWN
            return TruthValue.OBSERVED_TRUE
        if support == "unknown":
            return TruthValue.UNKNOWN
        if support == "table":
            return TruthValue.OBSERVED_TRUE
        if support in self.nodes:
            return TruthValue.OBSERVED_TRUE
        return TruthValue.UNKNOWN

    def inside_fact(self, subject_id: str, container_id: str) -> TruthValue:
        if self.stale:
            return TruthValue.STALE
        if subject_id not in self.nodes or container_id not in self.nodes:
            return TruthValue.UNKNOWN
        if (subject_id, container_id) in self.inside:
            return TruthValue.OBSERVED_TRUE
        return TruthValue.OBSERVED_FALSE

    def on_top_fact(self, subject_id: str, support_id: str) -> TruthValue:
        if self.stale:
            return TruthValue.STALE
        if subject_id not in self.nodes or support_id not in self.nodes:
            return TruthValue.UNKNOWN
        if (subject_id, support_id) in self.on_top_of or (
            subject_id,
            support_id,
        ) in self.supported_by:
            return TruthValue.OBSERVED_TRUE
        return TruthValue.OBSERVED_FALSE

    def clear_fact(self, object_id: str) -> TruthValue:
        if self.stale:
            return TruthValue.STALE
        if object_id not in self.nodes:
            return TruthValue.UNKNOWN
        if any(target == object_id for _, target in self.obstructing):
            return TruthValue.OBSERVED_FALSE
        if any(target == object_id for _, target in self.obstructing_uncertain):
            return TruthValue.UNCERTAIN
        return TruthValue.OBSERVED_TRUE

    def gripper_empty_fact(self) -> TruthValue:
        if self.stale:
            return TruthValue.STALE
        if self.holding.kind == HoldingKind.EMPTY:
            return TruthValue.OBSERVED_TRUE
        if self.holding.kind == HoldingKind.HOLDING:
            return TruthValue.OBSERVED_FALSE
        if self.holding.kind == HoldingKind.UNCERTAIN:
            return TruthValue.UNCERTAIN
        return TruthValue.UNKNOWN

    def holding_fact(self, object_id: str) -> TruthValue:
        if self.stale:
            return TruthValue.STALE
        if self.holding.kind == HoldingKind.HOLDING and self.held_object_id == object_id:
            return TruthValue.OBSERVED_TRUE
        if self.holding.kind == HoldingKind.UNCERTAIN:
            return TruthValue.UNCERTAIN
        if self.holding.kind == HoldingKind.EMPTY:
            return TruthValue.OBSERVED_FALSE
        return TruthValue.UNKNOWN

    def fact_summary(
        self,
        config: PlanningConfig,
        workspace_bounds: dict[str, Any],
    ) -> dict[str, Any]:
        objects: dict[str, Any] = {}
        for oid in sorted(self.nodes):
            objects[oid] = {
                "exists": self.exists_fact(oid).value,
                "visible": self.visible_fact(oid).value,
                "geometry_usable": self.geometry_usable_fact(oid).value,
                "reachable": self.reachable_fact(oid, config, workspace_bounds).value,
                "supported": self.supported_fact(oid).value,
                "clear": self.clear_fact(oid).value,
            }
        return {
            "scene_id": self.scene_id,
            "scene_version": self.scene_version,
            "reset_generation": self.reset_generation,
            "scene_freshness": self.scene_freshness,
            "stale": bool(self.stale),
            "holding": self.holding.as_dict(),
            "objects": objects,
            "inside": sorted([list(v) for v in self.inside]),
            "on_top_of": sorted([list(v) for v in self.on_top_of]),
            "supported_by": sorted([list(v) for v in self.supported_by]),
            "in_region": sorted([list(v) for v in self.in_region]),
            "relative": sorted([list(v) for v in self.relative]),
            "obstructing": sorted([list(v) for v in self.obstructing]),
            "moved_ids": sorted(self.moved_ids),
        }

    # --------------------------------------------------------- simulation effects
    def _remove_subject_relations(self, subject_id: str) -> None:
        self.inside = {pair for pair in self.inside if subject_id not in pair}
        self.on_top_of = {pair for pair in self.on_top_of if subject_id not in pair}
        self.supported_by = {pair for pair in self.supported_by if subject_id not in pair}
        self.in_region = {pair for pair in self.in_region if subject_id not in pair}
        self.relative = {item for item in self.relative if subject_id not in (item[0], item[2])}
        self.obstructing = {pair for pair in self.obstructing if pair[0] != subject_id}
        self.obstructing_uncertain = {
            pair for pair in self.obstructing_uncertain if pair[0] != subject_id
        }
        for container, contents in list(self.container_contents.items()):
            self.container_contents[container] = [oid for oid in contents if oid != subject_id]
        if subject_id in self.supports and self.supports[subject_id] != "table":
            self.supports[subject_id] = "unknown"

    def _remove_reference_relations(self, object_id: str) -> None:
        self.inside = {pair for pair in self.inside if pair[1] != object_id}
        self.on_top_of = {pair for pair in self.on_top_of if pair[1] != object_id}
        self.supported_by = {pair for pair in self.supported_by if pair[1] != object_id}
        self.in_region = {pair for pair in self.in_region if pair[1] != object_id}
        self.relative = {item for item in self.relative if item[2] != object_id}

    def apply_grasp(self, target_id: str) -> None:
        self.held_object_id = target_id
        self.held_provisional = True
        self.holding = HoldingInfo(
            kind=HoldingKind.HOLDING,
            object_id=target_id,
            provisional=True,
            state_label="PROVISIONALLY_HELD",
            source="symbolic_simulation",
        )
        self.history.append(f"grasp:{target_id}")

    def apply_pick(self, target_id: str) -> None:
        self._remove_subject_relations(target_id)
        self.moved_ids.add(target_id)
        self.held_object_id = target_id
        self.held_provisional = False
        self.holding = HoldingInfo(
            kind=HoldingKind.HOLDING,
            object_id=target_id,
            provisional=False,
            state_label="VERIFIED_HELD",
            source="symbolic_simulation",
        )
        self.history.append(f"pick:{target_id}")

    def apply_release(self) -> str:
        released = self.held_object_id
        self.held_object_id = ""
        self.held_provisional = False
        self.holding = HoldingInfo(
            kind=HoldingKind.EMPTY,
            state_label="RELEASED",
            source="symbolic_simulation",
        )
        if released:
            self.moved_ids.add(released)
        self.history.append(f"release:{released}")
        return released

    def _place_position_from_support(self, target_id: str, support_id: str) -> None:
        target_node = self.nodes.get(target_id)
        support_node = self.nodes.get(support_id)
        if target_node is None or support_node is None:
            return
        support_pos = self.positions.get(support_id, [float(v) for v in support_node.position_m])
        height = float(target_node.size_m[2])
        support_height = float(support_node.size_m[2])
        self.positions[target_id] = [
            float(support_pos[0]),
            float(support_pos[1]),
            float(support_pos[2]) - 0.5 * support_height + support_height + 0.5 * height,
        ]

    def apply_place(
        self,
        target_id: str,
        *,
        destination_kind: str,
        destination_object_id: str,
        relation: str | None = None,
        relative_gap_m: float = 0.03,
        table_z_m: float = 0.26,
    ) -> None:
        self._remove_subject_relations(target_id)
        self.moved_ids.add(target_id)
        node = self.nodes.get(target_id)
        if destination_kind == "container":
            self.inside.add((target_id, destination_object_id))
            self.supports[target_id] = destination_object_id
            self.container_contents.setdefault(destination_object_id, []).append(target_id)
            dest_node = self.nodes.get(destination_object_id)
            if dest_node is not None and dest_node.interior is not None:
                center = list(dest_node.interior.center_xy)
                self.positions[target_id] = [
                    float(center[0]),
                    float(center[1]),
                    table_z_m
                    + float(dest_node.interior.floor_height_m)
                    + 0.5 * float(node.size_m[2] if node else 0.04),
                ]
        elif destination_kind == "support_object":
            self.on_top_of.add((target_id, destination_object_id))
            self.supported_by.add((target_id, destination_object_id))
            self.supports[target_id] = destination_object_id
            self._place_position_from_support(target_id, destination_object_id)
        elif destination_kind == "marked_region":
            self.in_region.add((target_id, destination_object_id))
            dest_node = self.nodes.get(destination_object_id)
            if dest_node is not None and node is not None:
                center = [float(v) for v in dest_node.footprint_center_xy]
                self.positions[target_id] = [
                    center[0],
                    center[1],
                    table_z_m + 0.5 * float(node.size_m[2]),
                ]
        elif destination_kind == "relative_object" and relation:
            ref_node = self.nodes.get(destination_object_id)
            if ref_node is not None and node is not None:
                from embodied_skills.pose_utils import (
                    node_footprint_yaw,
                    project_footprint_extent_along,
                )

                ref_pos = self.positions.get(
                    destination_object_id, [float(v) for v in ref_node.position_m]
                )
                ref_yaw = node_footprint_yaw(ref_node)
                subj_len, subj_width = (float(node.size_m[0]), float(node.size_m[1]))
                ref_len, ref_width = (
                    float(ref_node.footprint_length_m or ref_node.size_m[0]),
                    float(ref_node.footprint_width_m or ref_node.size_m[1]),
                )
                subj_extent_x = project_footprint_extent_along(
                    subj_len, subj_width, ref_yaw, [1.0, 0.0]
                )
                subj_extent_y = project_footprint_extent_along(
                    subj_len, subj_width, ref_yaw, [0.0, 1.0]
                )
                ref_extent_x = project_footprint_extent_along(
                    ref_len, ref_width, ref_yaw, [1.0, 0.0]
                )
                ref_extent_y = project_footprint_extent_along(
                    ref_len, ref_width, ref_yaw, [0.0, 1.0]
                )
                cx, cy = float(ref_pos[0]), float(ref_pos[1])
                if relation == "left_of":
                    tx, ty = cx, cy + 0.5 * (subj_extent_y + ref_extent_y) + relative_gap_m
                elif relation == "right_of":
                    tx, ty = cx, cy - 0.5 * (subj_extent_y + ref_extent_y) - relative_gap_m
                elif relation == "in_front_of":
                    tx, ty = cx - 0.5 * (subj_extent_x + ref_extent_x) - relative_gap_m, cy
                elif relation == "behind":
                    tx, ty = cx + 0.5 * (subj_extent_x + ref_extent_x) + relative_gap_m, cy
                else:  # near
                    tx, ty = cx, cy + 0.5 * (subj_extent_y + ref_extent_y) + relative_gap_m
                self.positions[target_id] = [
                    float(tx),
                    float(ty),
                    table_z_m + 0.5 * float(node.size_m[2]),
                ]
            self.relative.add((target_id, relation, destination_object_id))
        self.held_object_id = ""
        self.held_provisional = False
        self.holding = HoldingInfo(
            kind=HoldingKind.EMPTY,
            state_label="EMPTY",
            source="symbolic_simulation",
        )
        self.history.append(
            f"place:{target_id}:{destination_kind}:{destination_object_id}"
            + (f":{relation}" if relation else "")
        )

    def _remove_reference_relations_from_subject(self, subject_id: str) -> None:
        self.relative = {item for item in self.relative if item[0] != subject_id}

    def apply_stack(self, target_id: str, support_id: str) -> None:
        self._remove_subject_relations(target_id)
        self.moved_ids.add(target_id)
        self.on_top_of.add((target_id, support_id))
        self.supported_by.add((target_id, support_id))
        self.supports[target_id] = support_id
        self._place_position_from_support(target_id, support_id)
        self.held_object_id = ""
        self.held_provisional = False
        self.holding = HoldingInfo(
            kind=HoldingKind.EMPTY,
            state_label="EMPTY",
            source="symbolic_simulation",
        )
        self.history.append(f"stack:{target_id}:{support_id}")

    def apply_push(
        self,
        target_id: str,
        region_id: str,
        *,
        table_z_m: float = 0.26,
    ) -> None:
        self._remove_subject_relations(target_id)
        self.moved_ids.add(target_id)
        self.in_region.add((target_id, region_id))
        region_node = self.nodes.get(region_id)
        target_node = self.nodes.get(target_id)
        if region_node is not None and target_node is not None:
            center = [float(v) for v in region_node.footprint_center_xy]
            self.positions[target_id] = [
                center[0],
                center[1],
                table_z_m + 0.5 * float(target_node.size_m[2]),
            ]
        self.history.append(f"push:{target_id}:{region_id}")

    def move_object_with_dependents(self, object_id: str) -> None:
        self._remove_reference_relations(object_id)

    # ------------------------------------------------------------- goal checking
    def size_volume(self, object_id: str) -> float | None:
        node = self.nodes.get(object_id)
        if node is None:
            return None
        sizes = [float(v) for v in node.size_m]
        if len(sizes) != 3 or any((not math.isfinite(v)) or v <= 0.0 for v in sizes):
            return None
        return sizes[0] * sizes[1] * sizes[2]

    def stack_order_satisfied(
        self, ordered_ids: list[str], *, order: str | None = None, tolerance: float = 1e-9
    ) -> bool:
        if len(ordered_ids) < 2:
            return False
        for upper_idx in range(1, len(ordered_ids)):
            lower = ordered_ids[upper_idx - 1]
            upper = ordered_ids[upper_idx]
            if (upper, lower) not in self.on_top_of and (
                upper,
                lower,
            ) not in self.supported_by:
                return False
        if order in ("ascending", "descending"):
            volumes = [self.size_volume(oid) for oid in ordered_ids]
            if any(v is None for v in volumes):
                return False
            nums = [float(v) for v in volumes if v is not None]
            for left, right in zip(nums, nums[1:], strict=False):
                if order == "descending" and left <= right + tolerance:
                    return False
                if order == "ascending" and left >= right - tolerance:
                    return False
        return True

    def left_to_right_order_satisfied(
        self, ordered_ids: list[str], *, order: str | None = None, tolerance: float = 1e-9
    ) -> bool:
        if len(ordered_ids) < 2:
            return False
        positions = [self.positions.get(oid) for oid in ordered_ids]
        if any(pos is None or len(pos) != 3 for pos in positions):
            return False
        ys = [float(pos[1]) for pos in positions if pos is not None]
        # D9 convention: left = larger robot-base +y.
        for left, right in zip(ys, ys[1:], strict=False):
            if not (left > right + tolerance):
                return False
        if order in ("ascending", "descending"):
            volumes = [self.size_volume(oid) for oid in ordered_ids]
            if any(v is None for v in volumes):
                return False
            nums = [float(v) for v in volumes if v is not None]
            for left, right in zip(nums, nums[1:], strict=False):
                if order == "ascending" and left >= right - tolerance:
                    return False
                if order == "descending" and left <= right + tolerance:
                    return False
        return True

    def goal_satisfied(self, goal: GoalPredicateModel) -> bool:
        predicate = goal.predicate
        if predicate == "inside":
            return bool(goal.subject_ids) and all(
                (oid, goal.object_id) in self.inside for oid in goal.subject_ids
            )
        if predicate == "in_region":
            return bool(goal.subject_ids) and all(
                (oid, goal.object_id) in self.in_region for oid in goal.subject_ids
            )
        if predicate == "on_top_of":
            return bool(goal.subject_ids) and all(
                (oid, goal.object_id) in self.on_top_of
                or (oid, goal.object_id) in self.supported_by
                for oid in goal.subject_ids
            )
        if predicate == "relative":
            if not goal.relation or not goal.subject_ids:
                return False
            return all(
                (oid, str(goal.relation), goal.object_id) in self.relative
                for oid in goal.subject_ids
            )
        if predicate == "holding":
            return (
                self.holding.kind == HoldingKind.HOLDING and self.held_object_id in goal.subject_ids
            )
        if predicate == "gripper_empty":
            return self.holding.kind == HoldingKind.EMPTY
        if predicate == "ordered_by_size":
            if goal.arrangement == "stack_bottom_to_top":
                return self.stack_order_satisfied(goal.subject_ids, order=goal.order)
            if goal.arrangement == "left_to_right":
                return self.left_to_right_order_satisfied(goal.subject_ids, order=goal.order)
            return False
        if predicate == "stacked_order":
            return self.stack_order_satisfied(goal.subject_ids, order=goal.order)
        return False
