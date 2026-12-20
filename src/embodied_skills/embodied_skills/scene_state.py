"""Scene session management: freshness, invalidation, targeted merge, association."""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from embodied_scene.geometry import RigidTransform
from embodied_scene.graph import (
    NODE_KIND_UNKNOWN_OBSTACLE,
    ObjectNodeModel,
    SceneGraphModel,
    SceneMetadataModel,
)
from embodied_scene.objects import InteriorGeometry
from embodied_scene.relations import SpatialObject, compute_spatial_relations

from .context import CancelToken
from .eligibility import (
    node_center_array,
    node_identity_matches,
    target_query_phrase,
)
from .pose_utils import node_footprint_dimensions
from .types import OutcomeCode


@dataclass
class SceneRefreshResult:
    success: bool
    outcome: OutcomeCode
    message: str = ""
    scene_version: int = 0
    reset_generation: int = 0
    observation_id: str = ""
    fresh_object_ids: list[str] = field(default_factory=list)
    carried_over_object_ids: list[str] = field(default_factory=list)
    unexpected_changes: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    timings_s: dict[str, float] = field(default_factory=dict)


@dataclass
class RelocationAssociation:
    matched: bool
    node_id: str = ""
    node: Any | None = None
    basis: str = ""
    ambiguous: bool = False
    candidate_ids: list[str] = field(default_factory=list)
    distance_m: float | None = None
    identity_confidence: float = 0.0
    message: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "matched": bool(self.matched),
            "node_id": self.node_id,
            "basis": self.basis,
            "ambiguous": bool(self.ambiguous),
            "candidate_ids": list(self.candidate_ids),
            "distance_m": self.distance_m,
            "identity_confidence": float(self.identity_confidence),
            "message": self.message,
        }


def _interior_from_node(node: ObjectNodeModel) -> InteriorGeometry | None:
    model = node.interior
    if model is None:
        return None
    return InteriorGeometry(
        valid=bool(model.valid),
        shape=model.shape,
        center_xy=(float(model.center_xy[0]), float(model.center_xy[1])),
        yaw_rad=float(model.yaw_rad),
        inner_length_m=float(model.inner_length_m),
        inner_width_m=float(model.inner_width_m),
        inner_radius_m=float(model.inner_radius_m),
        floor_height_m=float(model.floor_height_m),
        rim_height_m=float(model.rim_height_m),
        wall_thickness_m=float(model.wall_thickness_m),
        bottom_thickness_m=float(model.bottom_thickness_m),
        confidence=float(model.confidence),
        source=model.source,
        flags=list(model.flags),
    )


def _node_to_spatial(node: ObjectNodeModel) -> SpatialObject:
    top_above = float(
        node.measured_quantities.get("top_height_above_support_m", max(0.0, float(node.size_m[2])))
    )
    bottom_above = float(node.measured_quantities.get("bottom_height_above_support_m", 0.0))
    # Heights are measured above the support plane. Reconstruct that plane from
    # the node bottom minus the recorded bottom offset (the object bottom is the
    # world bottom of the node), so elevated stack cubes do not double-count the
    # offset when their support is resolved from geometry. Node metadata is not
    # required because it is not carried over the ROS scene-graph message.
    node_bottom_z = float(node.position_m[2]) - 0.5 * float(node.size_m[2])
    support_plane_z = node_bottom_z - bottom_above
    return SpatialObject(
        object_id=node.object_id,
        label=node.label,
        shape=node.shape,
        center_xyz=tuple(float(v) for v in node.position_m),  # type: ignore[arg-type]
        size_xyz=tuple(float(v) for v in node.size_m),  # type: ignore[arg-type]
        footprint_center_xy=(
            float(node.footprint_center_xy[0]),
            float(node.footprint_center_xy[1]),
        ),
        footprint_yaw_rad=float(node.footprint_yaw_rad),
        footprint_length_m=float(node.footprint_length_m),
        footprint_width_m=float(node.footprint_width_m),
        top_height_m=float(top_above),
        bottom_height_m=float(bottom_above),
        support_surface=node.support_surface,
        geometry_valid=bool(node.geometry_valid),
        geometry_quality=float(node.geometry_quality),
        partial_observation=bool(node.partial_observation),
        is_unknown_obstacle=bool(node.is_unknown_obstacle),
        is_visual_region=node.node_kind == "visual_region",
        collision_relevant=bool(node.collision_relevant),
        interior=_interior_from_node(node),
        volume_m3=float(node.volume_m3),
        support_plane_z_at_center_m=float(support_plane_z),
    )


def _footprint_overlap_fraction(first: ObjectNodeModel, second: ObjectNodeModel) -> float:
    first_xy = node_center_array(first)[:2]
    second_xy = node_center_array(second)[:2]
    l1, w1 = node_footprint_dimensions(first)
    l2, w2 = node_footprint_dimensions(second)
    from .pose_utils import footprint_containment_fraction

    return footprint_containment_fraction(
        (float(first_xy[0]), float(first_xy[1])),
        float(first.footprint_yaw_rad),
        l1,
        w1,
        outer_center_xy=(float(second_xy[0]), float(second_xy[1])),
        outer_yaw_rad=float(second.footprint_yaw_rad),
        outer_length_m=l2,
        outer_width_m=w2,
    )


class SkillSceneSession:
    """Persistent manipulation scene session with explicit freshness/version rules."""

    def __init__(self, config: Any, scene_config: Any | None = None) -> None:
        self.config = config
        self.scene_config = scene_config
        self.access: Any | None = None
        self._explicit_hint_ids: set[str] = set()
        self.graph: SceneGraphModel | None = None
        self.scene_version = 0
        self.reset_generation = 0
        self.observation_id = ""
        self.freshness = ""
        self.planning_usable = False
        self.fresh_ids: set[str] = set()
        self.invalidated_ids: set[str] = set()
        self.carried_over_ids: set[str] = set()
        self.known_nodes: dict[str, ObjectNodeModel] = {}
        self.provenance: dict[str, dict[str, Any]] = {}
        self.interaction_epoch = 0
        self.observations_accepted = 0
        self.initialized = False
        self.unexpected_changes: list[dict[str, Any]] = []
        self.relocation_associations: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.last_failure_code = ""

    # ------------------------------------------------------------------ events
    def _event(self, kind: str, **detail: Any) -> None:
        self.events.append({"kind": str(kind), "monotonic_s": time.monotonic(), **detail})
        self.events = self.events[-128:]

    @property
    def has_graph(self) -> bool:
        return self.graph is not None

    # --------------------------------------------------------------- install
    def install_initial_graph(self, graph: SceneGraphModel) -> tuple[bool, OutcomeCode, str]:
        if not isinstance(graph, SceneGraphModel):
            return False, OutcomeCode.SCENE_NOT_USABLE, "scene graph model is required"
        metadata = graph.metadata
        if metadata.source_mode == "offline_artifact_replay":
            return (
                False,
                OutcomeCode.SCENE_NOT_USABLE,
                "offline recorded scene graphs are not authoritative live manipulation scenes",
            )
        if not bool(metadata.planning_usable):
            self.last_failure_code = "PLANNING_NOT_USABLE"
            return False, OutcomeCode.SCENE_NOT_USABLE, "scene graph is not planning usable"
        if metadata.scene_freshness not in self.config.scene.allowed_freshness:
            self.last_failure_code = f"FRESHNESS_{metadata.scene_freshness}"
            return (
                False,
                OutcomeCode.STALE_SCENE,
                f"scene freshness {metadata.scene_freshness} is not usable for manipulation",
            )
        self.graph = graph.model_copy(deep=True)
        self.scene_version = int(metadata.scene_version)
        self.reset_generation = int(metadata.reset_generation)
        self.observation_id = str(metadata.observation_id)
        self.freshness = str(metadata.scene_freshness)
        self.planning_usable = True
        self.fresh_ids = {node.object_id for node in graph.objects}
        self.invalidated_ids = set()
        self.carried_over_ids = set()
        self.known_nodes = {node.object_id: node.model_copy(deep=True) for node in graph.objects}
        self.provenance = {
            node.object_id: {
                "observed_epoch": 0,
                "observed_scene_version": int(metadata.scene_version),
                "observation_id": str(metadata.observation_id),
                "source": "initial_inventory",
                "fresh": True,
            }
            for node in graph.objects
        }
        self.interaction_epoch = 0
        self.observations_accepted += 1
        self.initialized = True
        self.unexpected_changes = []
        self._event(
            "initial_graph_installed",
            scene_version=self.scene_version,
            object_count=len(graph.objects),
            observation_id=self.observation_id,
        )
        return True, OutcomeCode.SUCCESS, "scene graph installed"

    # ------------------------------------------------------------ invalidation
    def invalidate_objects(self, object_ids: Sequence[str], reason: str) -> None:
        ids = [str(v) for v in object_ids if str(v)]
        if not ids:
            return
        self.interaction_epoch += 1
        for object_id in ids:
            self.invalidated_ids.add(object_id)
            self.fresh_ids.discard(object_id)
            self.carried_over_ids.discard(object_id)
            if object_id in self.provenance:
                self.provenance[object_id]["fresh"] = False
                self.provenance[object_id]["invalidated_reason"] = str(reason)
                self.provenance[object_id]["invalidated_epoch"] = self.interaction_epoch
        self._event(
            "objects_invalidated",
            object_ids=ids,
            reason=str(reason),
            interaction_epoch=self.interaction_epoch,
        )

    def invalidate_scene(self, reason: str) -> None:
        self.invalidate_objects(
            [node.object_id for node in (self.graph.objects if self.graph else [])],
            reason,
        )

    # ---------------------------------------------------------------- queries
    def is_fresh(self, object_id: str) -> bool:
        return str(object_id) in self.fresh_ids and str(object_id) not in self.invalidated_ids

    def get_known_node(self, object_id: str) -> ObjectNodeModel | None:
        return self.known_nodes.get(str(object_id))

    def get_graph_node(
        self, object_id: str, *, require_fresh: bool = True
    ) -> tuple[ObjectNodeModel | None, OutcomeCode, str]:
        if self.graph is None:
            return None, OutcomeCode.SCENE_NOT_USABLE, "no scene graph is available"
        if str(object_id) in self.invalidated_ids:
            return (
                None,
                OutcomeCode.STALE_SCENE,
                f"object {object_id} geometry was invalidated by physical interaction; re-observe first",
            )
        if require_fresh and not self.is_fresh(object_id):
            return (
                None,
                OutcomeCode.STALE_SCENE,
                f"object {object_id} is not part of a current fresh observation",
            )
        node = self.graph.object_by_id(str(object_id))
        if node is None:
            return None, OutcomeCode.OBJECT_NOT_FOUND, f"object {object_id} not in current scene"
        return node, OutcomeCode.SUCCESS, ""

    def latest_node_ids(self, *, fresh_only: bool = False) -> list[str]:
        if self.graph is None:
            return []
        ids = []
        for node in self.graph.objects:
            if node.object_id in self.invalidated_ids:
                continue
            if fresh_only and node.object_id not in self.fresh_ids:
                continue
            ids.append(node.object_id)
        return sorted(ids)

    # --------------------------------------------------------------- relations
    def _base_from_world(self) -> RigidTransform:
        if self.scene_config is not None:
            coords = self.scene_config.coordinates
            base_pose = RigidTransform.from_pose(
                coords.robot_base_translation_m,
                coords.robot_base_orientation_xyzw,
                source_frame=coords.robot_base_frame,
                target_frame=coords.scene_frame,
            )
            return base_pose.inverse()
        return RigidTransform.identity("world", "panda_link0")

    def _recompute_relations(self, graph: SceneGraphModel) -> SceneGraphModel:
        if self.scene_config is None:
            return graph
        spatial_objects = [_node_to_spatial(node) for node in graph.objects]
        result = compute_spatial_relations(
            spatial_objects,
            transform_base_from_world=self._base_from_world(),
            config=self.scene_config.spatial,
        )
        from embodied_scene.graph import SpatialRelationModel

        relations = [
            SpatialRelationModel(
                subject_id=edge.subject_id,
                predicate=edge.predicate,
                object_id=edge.object_id,
                confidence=float(edge.confidence),
                status=edge.status,
                evidence=dict(edge.evidence),
            )
            for edge in result.relations
        ]
        metadata = graph.metadata.model_copy(
            update={
                "relation_summary": dict(result.summary),
                "metadata": {**dict(graph.metadata.metadata), "relations_recomputed": True},
            }
        )
        return graph.model_copy(update={"relations": relations, "metadata": metadata})

    def find_relation(
        self,
        subject_id: str,
        predicate: str,
        object_id: str,
        *,
        allow_uncertain: bool = False,
    ) -> dict[str, Any] | None:
        if self.graph is None:
            return None
        for relation in self.graph.relations:
            if (
                relation.subject_id == subject_id
                and relation.predicate == predicate
                and relation.object_id == object_id
            ):
                if relation.status == "ASSERTED" or (
                    allow_uncertain and relation.status == "UNCERTAIN"
                ):
                    return relation.model_dump(mode="json")
        return None

    # --------------------------------------------------------------- planning
    def planning_graph(
        self,
        *,
        exclude_object_ids: Sequence[str] = (),
        marked_uncertain: bool = True,
    ) -> SceneGraphModel:
        if self.graph is None:
            raise RuntimeError("no scene graph installed")
        excluded = set(str(v) for v in exclude_object_ids) | set(self.invalidated_ids)
        nodes: list[ObjectNodeModel] = []
        for node in self.graph.objects:
            if node.object_id in excluded:
                continue
            copied = node.model_copy(deep=True)
            if node.object_id in self.carried_over_ids:
                pad = float(self.config.scene.composite_carried_over_padding_m)
                copied.position_uncertainty_m = [
                    float(v) + pad for v in copied.position_uncertainty_m
                ]
                copied.dimension_uncertainty_m = [
                    float(v) + pad for v in copied.dimension_uncertainty_m
                ]
                if "composite_carried_over_observation" not in copied.flags:
                    copied.flags = sorted(
                        set(copied.flags) | {"composite_carried_over_observation"}
                    )
            nodes.append(copied)
        known_ids = {node.object_id for node in nodes}
        relations = [
            rel
            for rel in self.graph.relations
            if rel.subject_id in known_ids and rel.object_id in known_ids
        ]
        metadata = self.graph.metadata.model_copy(
            update={
                "metadata": {
                    **dict(self.graph.metadata.metadata),
                    "composite_scene": bool(self.carried_over_ids),
                    "fresh_object_ids": sorted(self.fresh_ids & known_ids),
                    "carried_over_object_ids": sorted(self.carried_over_ids & known_ids),
                    "withheld_object_ids": sorted(excluded),
                    "session_observation_id": self.observation_id,
                }
            }
        )
        return SceneGraphModel(
            schema_version=self.graph.schema_version,
            scene_id=self.graph.scene_id,
            metadata=metadata,
            objects=nodes,
            relations=relations,
            abstentions=list(self.graph.abstentions),
        )

    # ---------------------------------------------------------------- refresh
    def build_relocation_hints(
        self,
        hints: Sequence[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for item in hints or ():
            if not isinstance(item, dict):
                continue
            object_id = str(item.get("persistent_id") or item.get("object_id") or "")
            if not object_id:
                continue
            center = item.get("expected_center_xyz")
            if center is None:
                center = item.get("expected_center_m")
            if not isinstance(center, (list, tuple)) or len(center) != 3:
                continue
            label = str(item.get("expected_label", "") or "")
            color = str(item.get("expected_color", "") or "")
            normalized.append(
                {
                    "persistent_id": object_id,
                    "expected_center_xyz": [float(v) for v in center],
                    "radius_m": float(item.get("radius_m", 0.16)),
                    "expected_label": label,
                    "expected_color": color,
                    "min_geometry_quality": float(item.get("min_geometry_quality", 0.25)),
                }
            )
        return normalized

    def refresh(
        self,
        *,
        reason: str,
        mode: str | None = None,
        query_object_ids: Sequence[str] = (),
        extra_queries: Sequence[str] = (),
        relocation_hints: Sequence[dict[str, Any]] = (),
        cancel: CancelToken | None = None,
        timeout_s: float | None = None,
        expected_manipulated_ids: Sequence[str] = (),
    ) -> SceneRefreshResult:
        started = time.perf_counter()
        if self.access is None:
            return SceneRefreshResult(
                success=False,
                outcome=OutcomeCode.SCENE_NOT_USABLE,
                message="scene access backend not configured",
            )
        requested_mode = str(mode or self.config.scene.default_refresh_mode).upper()
        if requested_mode not in ("INVENTORY", "TARGETED"):
            return SceneRefreshResult(
                success=False,
                outcome=OutcomeCode.STALE_SCENE,
                message=f"unsupported scene refresh mode {requested_mode!r}",
            )
        queries: list[str] = []
        for object_id in query_object_ids:
            node = self.known_nodes.get(str(object_id))
            if node is None:
                continue
            phrase = target_query_phrase(node)
            if phrase and phrase not in queries:
                queries.append(phrase)
        for phrase in extra_queries:
            text = str(phrase).strip().lower()
            if text and text not in queries:
                queries.append(text)
        queries = queries[: int(self.config.scene.query_max_objects) + len(extra_queries)]
        if requested_mode == "TARGETED" and not queries:
            requested_mode = "INVENTORY"
        hints = self.build_relocation_hints(relocation_hints)
        explicit_ids = {str(item["persistent_id"]) for item in hints}
        # Preserve persistent identities of already-known objects across long
        # CPU-inference observation gaps when they remain near their expected
        # pose, unless an explicit relocation hint supersedes them.
        for object_id, node in sorted(self.known_nodes.items()):
            if object_id in explicit_ids:
                continue
            if object_id in self.invalidated_ids:
                continue
            uncertainty = max(float(v) for v in getattr(node, "position_uncertainty_m", (0.0,)))
            hints.append(
                {
                    "persistent_id": object_id,
                    "expected_center_xyz": [float(v) for v in node.position_m],
                    "radius_m": max(
                        float(self.config.scene.relocation_id_radius_m) + 2.0 * uncertainty,
                        0.040,
                    ),
                    "expected_label": str(node.label),
                    "expected_color": str(node.color),
                    "min_geometry_quality": 0.15,
                }
            )
        hint_json = json.dumps({"relocation_hints": hints}, sort_keys=True) if hints else ""
        outcome = self.access.refresh(
            reason=str(reason),
            mode=requested_mode,
            queries=tuple(queries),
            manipulation_hint_json=hint_json,
            cancel=cancel,
            timeout_s=float(timeout_s or self.config.timeouts.scene_refresh_timeout_s),
        )
        timings = {"scene_refresh_wall_s": float(time.perf_counter() - started)}
        if cancel is not None and cancel.is_cancelled:
            return SceneRefreshResult(
                success=False,
                outcome=OutcomeCode.CANCELLED,
                message=f"scene refresh cancelled: {cancel.reason}",
                timings_s=timings,
            )
        if outcome.cancelled:
            return SceneRefreshResult(
                success=False,
                outcome=OutcomeCode.CANCELLED,
                message=outcome.message or "scene refresh cancelled",
                timings_s=timings,
            )
        if outcome.timed_out:
            return SceneRefreshResult(
                success=False,
                outcome=OutcomeCode.TIMEOUT,
                message=outcome.message or "scene refresh timed out",
                timings_s=timings,
            )
        if not outcome.success or outcome.graph is None:
            failure = str(outcome.failure_code or outcome.completion_status or "REFRESH_FAILED")
            if failure in ("STALE_OBSERVATION", "RESET_INVALIDATED", "STALE_SCENE"):
                mapped = (
                    OutcomeCode.RESET_INVALIDATED
                    if failure == "RESET_INVALIDATED"
                    else OutcomeCode.STALE_SCENE
                )
            elif failure in ("CANCELLED", "CANCELED"):
                mapped = OutcomeCode.CANCELLED
            elif failure in ("TIMEOUT", "PERCEPTION_TIMEOUT"):
                mapped = OutcomeCode.TIMEOUT
            elif failure in ("SCENE_STATUS_CHANGED", "SCENE_CHANGED"):
                mapped = OutcomeCode.SCENE_CHANGED
            else:
                mapped = OutcomeCode.SCENE_NOT_USABLE
            return SceneRefreshResult(
                success=False,
                outcome=mapped,
                message=f"scene refresh failed ({failure}): {outcome.message}",
                metadata=dict(outcome.metadata or {}),
                timings_s=timings,
            )
        try:
            graph = (
                outcome.graph
                if isinstance(outcome.graph, SceneGraphModel)
                else SceneGraphModel.from_json(str(outcome.graph))
            )
        except Exception as exc:  # noqa: BLE001
            return SceneRefreshResult(
                success=False,
                outcome=OutcomeCode.SCENE_NOT_USABLE,
                message=f"invalid refreshed scene graph: {exc}",
                timings_s=timings,
            )
        return self._merge_refreshed_graph(
            graph,
            requested_mode=requested_mode,
            queries=queries,
            reason=reason,
            expected_manipulated_ids=expected_manipulated_ids,
            timings=timings,
        )

    def _merge_refreshed_graph(
        self,
        fresh_graph: SceneGraphModel,
        *,
        requested_mode: str,
        queries: Sequence[str],
        reason: str,
        expected_manipulated_ids: Sequence[str],
        timings: dict[str, float],
    ) -> SceneRefreshResult:
        metadata = fresh_graph.metadata
        if metadata.source_mode == "offline_artifact_replay":
            return SceneRefreshResult(
                success=False,
                outcome=OutcomeCode.SCENE_NOT_USABLE,
                message="offline scene replay cannot be used for live manipulation",
                timings_s=timings,
            )
        if not bool(metadata.planning_usable):
            return SceneRefreshResult(
                success=False,
                outcome=OutcomeCode.SCENE_NOT_USABLE,
                message="refreshed scene graph is not planning usable",
                scene_version=int(metadata.scene_version),
                reset_generation=int(metadata.reset_generation),
                observation_id=str(metadata.observation_id),
                timings_s=timings,
            )
        if metadata.scene_freshness not in self.config.scene.allowed_freshness:
            return SceneRefreshResult(
                success=False,
                outcome=OutcomeCode.STALE_SCENE,
                message=f"refreshed scene freshness {metadata.scene_freshness} is not usable",
                scene_version=int(metadata.scene_version),
                reset_generation=int(metadata.reset_generation),
                observation_id=str(metadata.observation_id),
                timings_s=timings,
            )
        if (
            self.initialized
            and self.config.scene.reject_reset_generation_change
            and int(metadata.reset_generation) != int(self.reset_generation)
        ):
            self._event(
                "reset_generation_changed",
                previous=self.reset_generation,
                current=int(metadata.reset_generation),
            )
            self.graph = None
            self.initialized = False
            self.fresh_ids.clear()
            self.invalidated_ids.clear()
            self.carried_over_ids.clear()
            return SceneRefreshResult(
                success=False,
                outcome=OutcomeCode.RESET_INVALIDATED,
                message=(
                    f"scene reset generation changed {self.reset_generation}->"
                    f"{int(metadata.reset_generation)} during skill execution"
                ),
                scene_version=int(metadata.scene_version),
                reset_generation=int(metadata.reset_generation),
                observation_id=str(metadata.observation_id),
                timings_s=timings,
            )
        if self.initialized and int(metadata.scene_version) <= int(self.scene_version):
            return SceneRefreshResult(
                success=False,
                outcome=OutcomeCode.STALE_SCENE,
                message=(
                    f"scene version did not advance: current {self.scene_version}, "
                    f"received {int(metadata.scene_version)}"
                ),
                scene_version=int(metadata.scene_version),
                reset_generation=int(metadata.reset_generation),
                observation_id=str(metadata.observation_id),
                timings_s=timings,
            )
        new_epoch = self.interaction_epoch + 1
        expected_manipulated = set(str(v) for v in expected_manipulated_ids)
        unexpected: list[dict[str, Any]] = []
        if not self.initialized or requested_mode == "INVENTORY":
            # Full inventory replaces prior geometry completely.
            merged_nodes = [node.model_copy(deep=True) for node in fresh_graph.objects]
            fresh_ids = {node.object_id for node in merged_nodes}
            carried_ids: set[str] = set()
            # Newly observed objects are fresh and no longer invalidated.
            invalidated_after = set(self.invalidated_ids) - fresh_ids
        else:
            previous_nodes = {
                node.object_id: node for node in (self.graph.objects if self.graph else [])
            }
            fresh_nodes = {
                node.object_id: node.model_copy(deep=True) for node in fresh_graph.objects
            }
            fresh_ids = set()
            kept_old: dict[str, ObjectNodeModel] = {}
            for object_id, node in previous_nodes.items():
                if object_id in self.invalidated_ids:
                    continue
                if object_id in fresh_nodes:
                    fresh_ids.add(object_id)
                    continue
                kept_old[object_id] = node.model_copy(deep=True)
            # Merge non-unknown fresh nodes and unknown obstacles that do not
            # duplicate a kept semantic/visual node.
            merged_map: dict[str, ObjectNodeModel] = {}
            for object_id, node in kept_old.items():
                merged_map[object_id] = node
            for object_id, node in fresh_nodes.items():
                if node.node_kind == NODE_KIND_UNKNOWN_OBSTACLE:
                    duplicate = False
                    for _old_id, old_node in kept_old.items():
                        if old_node.node_kind == NODE_KIND_UNKNOWN_OBSTACLE:
                            continue
                        distance = float(
                            np.linalg.norm(node_center_array(node) - node_center_array(old_node))
                        )
                        if distance <= 0.12:
                            duplicate = True
                            break
                    if duplicate:
                        continue
                merged_map[object_id] = node
                fresh_ids.add(object_id)
            # Detect unexpected motion of non-manipulated tracked objects.
            for object_id in sorted(fresh_nodes):
                if object_id not in previous_nodes:
                    continue
                if object_id in expected_manipulated:
                    continue
                old = previous_nodes[object_id]
                new = fresh_nodes[object_id]
                if old.node_kind != new.node_kind:
                    continue
                displacement = float(
                    np.linalg.norm(node_center_array(new) - node_center_array(old))
                )
                threshold = float(self.config.scene.unexpected_motion_threshold_m)
                if displacement > threshold:
                    change = {
                        "object_id": object_id,
                        "old_center_m": [float(v) for v in old.position_m],
                        "new_center_m": [float(v) for v in new.position_m],
                        "displacement_m": float(displacement),
                        "threshold_m": threshold,
                    }
                    unexpected.append(change)
            merged_nodes = list(merged_map.values())
            carried_ids = {oid for oid in merged_map if oid not in fresh_ids} & set(kept_old)
            invalidated_after = set(self.invalidated_ids) - fresh_ids
        # Annotate kept semantic nodes with carried-over flags.
        for node in merged_nodes:
            if node.object_id in fresh_ids:
                continue
            if "composite_carried_over_observation" not in node.flags:
                node.flags = sorted(set(node.flags) | {"composite_carried_over_observation"})
        merged_nodes.sort(key=lambda item: item.object_id)
        known_ids = {node.object_id for node in merged_nodes}
        relations = [
            rel
            for rel in fresh_graph.relations
            if rel.subject_id in known_ids and rel.object_id in known_ids
        ]
        if requested_mode == "TARGETED" and self.graph is not None:
            old_ids = {n.object_id for n in merged_nodes}
            existing_pairs = {(r.subject_id, r.predicate, r.object_id) for r in relations}
            for rel in self.graph.relations:
                key = (rel.subject_id, rel.predicate, rel.object_id)
                if key in existing_pairs:
                    continue
                if rel.subject_id in old_ids and rel.object_id in old_ids:
                    relations.append(rel.model_copy(deep=True))
                    existing_pairs.add(key)
        merged_metadata_dict = {
            **dict(self.graph.metadata.metadata if self.graph is not None else {}),
            **dict(metadata.metadata),
            "composite_scene": bool(carried_ids) or requested_mode == "TARGETED",
            "fresh_object_ids": sorted(fresh_ids),
            "carried_over_object_ids": sorted(carried_ids),
            "invalidated_object_ids": sorted(invalidated_after),
            "requested_mode": requested_mode,
            "requested_queries": list(queries),
            "session_interaction_epoch": int(new_epoch),
            "unexpected_changes": list(unexpected),
        }
        warnings = list(metadata.warnings)
        if requested_mode == "TARGETED":
            warnings.append(
                "targeted refresh merged with carried-over environment geometry; "
                "carried-over objects are explicitly marked with added uncertainty"
            )
        metadata_updated = SceneMetadataModel(
            **{
                **metadata.model_dump(),
                "warnings": warnings[-64:],
                "metadata": merged_metadata_dict,
            }
        )
        merged_graph = SceneGraphModel(
            schema_version=fresh_graph.schema_version,
            scene_id=fresh_graph.scene_id,
            metadata=metadata_updated,
            objects=merged_nodes,
            relations=relations,
            abstentions=list(fresh_graph.abstentions),
        )
        merged_graph = self._recompute_relations(merged_graph)
        self.graph = merged_graph
        self.scene_version = int(metadata.scene_version)
        self.reset_generation = int(metadata.reset_generation)
        self.observation_id = str(metadata.observation_id)
        self.freshness = str(metadata.scene_freshness)
        self.planning_usable = bool(metadata.planning_usable)
        self.fresh_ids = set(fresh_ids)
        self.invalidated_ids = set(invalidated_after)
        self.carried_over_ids = set(carried_ids)
        self.interaction_epoch = new_epoch
        self.initialized = True
        for node in merged_nodes:
            self.known_nodes[node.object_id] = node.model_copy(deep=True)
            self.provenance[node.object_id] = {
                "observed_epoch": new_epoch
                if node.object_id in fresh_ids
                else (self.provenance.get(node.object_id, {}).get("observed_epoch", 0)),
                "observed_scene_version": (
                    self.scene_version
                    if node.object_id in fresh_ids
                    else self.provenance.get(node.object_id, {}).get("observed_scene_version", 0)
                ),
                "observation_id": (
                    self.observation_id
                    if node.object_id in fresh_ids
                    else self.provenance.get(node.object_id, {}).get("observation_id", "")
                ),
                "source": "fresh_targeted_update"
                if node.object_id in fresh_ids
                else ("carried_over_prior_observation"),
                "fresh": node.object_id in fresh_ids,
            }
        self.observations_accepted += 1
        self.unexpected_changes.extend(unexpected)
        self._event(
            "scene_refreshed",
            reason=reason,
            mode=requested_mode,
            queries=list(queries),
            scene_version=self.scene_version,
            observation_id=self.observation_id,
            fresh_count=len(fresh_ids),
            carried_over_count=len(carried_ids),
            unexpected_changes=len(unexpected),
        )
        if unexpected and bool(self.config.scene.reject_unexpected_object_motion):
            return SceneRefreshResult(
                success=False,
                outcome=OutcomeCode.SCENE_CHANGED,
                message=(
                    "unexpected motion detected for non-manipulated object(s): "
                    + ", ".join(item["object_id"] for item in unexpected)
                ),
                scene_version=self.scene_version,
                reset_generation=self.reset_generation,
                observation_id=self.observation_id,
                fresh_object_ids=sorted(fresh_ids),
                carried_over_object_ids=sorted(carried_ids),
                unexpected_changes=list(unexpected),
                metadata=merged_metadata_dict,
                timings_s=timings,
            )
        return SceneRefreshResult(
            success=True,
            outcome=OutcomeCode.SUCCESS,
            message="scene refreshed",
            scene_version=self.scene_version,
            reset_generation=self.reset_generation,
            observation_id=self.observation_id,
            fresh_object_ids=sorted(fresh_ids),
            carried_over_object_ids=sorted(carried_ids),
            unexpected_changes=list(unexpected),
            metadata=merged_metadata_dict,
            timings_s=timings,
        )

    # ------------------------------------------------------------ association
    def associate_relocated_node(
        self,
        expected_object_id: str,
        *,
        expected_center_xyz: Sequence[float],
        expected_label: str = "",
        expected_color: str = "",
        radius_m: float | None = None,
        require_fresh: bool = True,
    ) -> RelocationAssociation:
        if self.graph is None:
            return RelocationAssociation(
                matched=False, message="no current scene graph; cannot associate object identity"
            )
        expected_center = np.asarray([float(v) for v in expected_center_xyz], dtype=float)
        if expected_center.shape != (3,) or not np.isfinite(expected_center).all():
            return RelocationAssociation(matched=False, message="invalid expected center")
        exact = self.graph.object_by_id(str(expected_object_id))
        if exact is not None and exact.node_kind == "semantic_object":
            if not require_fresh or self.is_fresh(exact.object_id):
                if node_identity_matches(
                    exact,
                    expected_label=expected_label,
                    expected_color=expected_color,
                ):
                    distance = float(np.linalg.norm(node_center_array(exact) - expected_center))
                    gate = float(
                        radius_m
                        if radius_m is not None
                        else self.config.scene.relocation_id_radius_m
                        + max(float(v) for v in exact.position_uncertainty_m)
                    )
                    if distance <= max(gate, 0.08):
                        return RelocationAssociation(
                            matched=True,
                            node_id=exact.object_id,
                            node=exact,
                            basis="persistent_id",
                            distance_m=distance,
                            identity_confidence=float(exact.identity_confidence),
                            message="persistent identity confirmed at expected relocated pose",
                        )
        search_radius = float(
            radius_m if radius_m is not None else self.config.scene.relocation_match_radius_m
        )
        candidates: list[tuple[float, ObjectNodeModel]] = []
        for node in self.graph.objects:
            if node.node_kind != "semantic_object":
                continue
            if require_fresh and not self.is_fresh(node.object_id):
                continue
            if not node_identity_matches(
                node,
                expected_label=expected_label,
                expected_color=expected_color,
            ):
                continue
            distance = float(np.linalg.norm(node_center_array(node) - expected_center))
            uncertainty = max(float(v) for v in node.position_uncertainty_m)
            if distance <= search_radius + uncertainty:
                candidates.append((distance, node))
        candidates.sort(key=lambda item: (item[0], item[1].object_id))
        if not candidates:
            self.relocation_associations.append(
                {
                    "expected_object_id": expected_object_id,
                    "matched": False,
                    "reason": "no compatible fresh observation near expected pose",
                }
            )
            return RelocationAssociation(
                matched=False,
                message="no fresh compatible observation near expected relocated pose",
            )
        best_distance, best_node = candidates[0]
        ambiguous = False
        if len(candidates) > 1:
            second_distance = candidates[1][0]
            ambiguity_band = max(0.020, 0.25 * max(best_distance, 1e-9))
            ambiguous = (second_distance - best_distance) <= ambiguity_band
        if ambiguous:
            ids = [node.object_id for _, node in candidates[:4]]
            self.relocation_associations.append(
                {
                    "expected_object_id": expected_object_id,
                    "matched": False,
                    "ambiguous": True,
                    "candidate_ids": ids,
                }
            )
            return RelocationAssociation(
                matched=False,
                ambiguous=True,
                candidate_ids=ids,
                message=(
                    f"relocation association ambiguous between {', '.join(ids)} "
                    f"for expected object {expected_object_id}"
                ),
            )
        association = RelocationAssociation(
            matched=True,
            node_id=best_node.object_id,
            node=best_node,
            basis="unique_spatial_relocation_association",
            distance_m=best_distance,
            identity_confidence=float(best_node.identity_confidence) * 0.75,
            message=(
                f"unique fresh observation {best_node.object_id} associated to "
                f"{expected_object_id} by spatial relocation evidence"
            ),
        )
        self.relocation_associations.append(
            {"expected_object_id": expected_object_id, **association.as_dict()}
        )
        return association

    def as_dict(self) -> dict[str, Any]:
        return {
            "initialized": bool(self.initialized),
            "scene_version": int(self.scene_version),
            "reset_generation": int(self.reset_generation),
            "observation_id": self.observation_id,
            "freshness": self.freshness,
            "planning_usable": bool(self.planning_usable),
            "fresh_object_ids": sorted(self.fresh_ids),
            "invalidated_object_ids": sorted(self.invalidated_ids),
            "carried_over_object_ids": sorted(self.carried_over_ids),
            "interaction_epoch": int(self.interaction_epoch),
            "observations_accepted": int(self.observations_accepted),
            "unexpected_changes": list(self.unexpected_changes[-16:]),
            "relocation_associations": list(self.relocation_associations[-16:]),
            "events": list(self.events[-32:]),
        }

    def clone_for_planning(self) -> SkillSceneSession:
        copy_session = SkillSceneSession(self.config, self.scene_config)
        copy_session.graph = copy.deepcopy(self.graph)
        copy_session.scene_version = self.scene_version
        copy_session.reset_generation = self.reset_generation
        copy_session.observation_id = self.observation_id
        copy_session.freshness = self.freshness
        copy_session.planning_usable = self.planning_usable
        copy_session.fresh_ids = set(self.fresh_ids)
        copy_session.invalidated_ids = set(self.invalidated_ids)
        copy_session.carried_over_ids = set(self.carried_over_ids)
        copy_session.known_nodes = dict(self.known_nodes)
        copy_session.provenance = copy.deepcopy(self.provenance)
        copy_session.initialized = self.initialized
        return copy_session
