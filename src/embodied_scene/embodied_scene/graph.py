"""Typed, validated scene graph representation and compact planner view."""

from __future__ import annotations

import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .relations import ASSERTED, RELATION_PREDICATES

SCHEMA_VERSION = "1.0"
NODE_KIND_SEMANTIC = "semantic_object"
NODE_KIND_UNKNOWN_OBSTACLE = "unknown_obstacle"
NODE_KIND_VISUAL_REGION = "visual_region"

FRESHNESS_CURRENT = "CURRENT"
FRESHNESS_STABLE_AGED = "STABLE_AGED"
FRESHNESS_STALE = "STALE"
FRESHNESS_RESET_INVALIDATED = "RESET_INVALIDATED"
FRESHNESS_TF_UNAVAILABLE = "TF_UNAVAILABLE"


def _finite(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class InteriorGeometryModel(_Model):
    valid: bool
    shape: str = ""
    center_xy: list[float] = Field(default_factory=lambda: [0.0, 0.0], min_length=2, max_length=2)
    yaw_rad: float = 0.0
    inner_length_m: float = 0.0
    inner_width_m: float = 0.0
    inner_radius_m: float = 0.0
    floor_height_m: float = 0.0
    rim_height_m: float = 0.0
    wall_thickness_m: float = 0.0
    bottom_thickness_m: float = 0.0
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: str = ""
    flags: list[str] = Field(default_factory=list)

    @field_validator("center_xy")
    @classmethod
    def _finite_center(cls, value: list[float]) -> list[float]:
        return [_finite(v, "interior.center_xy") for v in value]

    @field_validator(
        "yaw_rad",
        "inner_length_m",
        "inner_width_m",
        "inner_radius_m",
        "floor_height_m",
        "rim_height_m",
        "wall_thickness_m",
        "bottom_thickness_m",
    )
    @classmethod
    def _finite_scalars(cls, value: float) -> float:
        return _finite(value, "interior scalar")


class ObjectNodeModel(_Model):
    object_id: str = Field(min_length=1, max_length=128)
    frame_local_detection_ids: list[str] = Field(default_factory=list)
    label: str
    aliases: list[str] = Field(default_factory=list)
    color: str = "unknown"
    color_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    color_unknown: bool = True
    color_ambiguous: bool = False
    node_kind: Literal["semantic_object", "unknown_obstacle", "visual_region"] = NODE_KIND_SEMANTIC
    is_unknown_obstacle: bool = False
    position_m: list[float] = Field(min_length=3, max_length=3)
    orientation_xyzw: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 1.0], min_length=4, max_length=4
    )
    frame_id: str = "world"
    yaw_rad: float = 0.0
    yaw_observable: bool = False
    yaw_period_rad: float = 0.0
    size_m: list[float] = Field(min_length=3, max_length=3)
    shape: str = "unknown"
    footprint_center_xy: list[float] = Field(
        default_factory=lambda: [0.0, 0.0], min_length=2, max_length=2
    )
    footprint_yaw_rad: float = 0.0
    footprint_length_m: float = 0.0
    footprint_width_m: float = 0.0
    footprint_area_m2: float = 0.0
    volume_m3: float = 0.0
    geometry_valid: bool = True
    geometry_quality: float = Field(default=0.0, ge=0.0, le=1.0)
    geometry_rejection_reasons: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    semantic_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    identity_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    position_uncertainty_m: list[float] = Field(
        default_factory=lambda: [0.01, 0.01, 0.01], min_length=3, max_length=3
    )
    dimension_uncertainty_m: list[float] = Field(
        default_factory=lambda: [0.01, 0.01, 0.01], min_length=3, max_length=3
    )
    partial_observation: bool = False
    occlusion_boundary_fraction: float = 0.0
    visibility_state: str = "VISIBLE"
    tracking_state: str = "TENTATIVE"
    persistent_id: str = ""
    source_observation_id: str = ""
    timestamp_s: float = 0.0
    last_seen_timestamp_s: float = 0.0
    highest_measurement_timestamp_s: float = 0.0
    support_surface: str = "unknown"
    support_height_m: float = 0.0
    candidate_graspable_width_m: float = 0.0
    manipulation_eligible: bool = False
    collision_relevant: bool = True
    interior: InteriorGeometryModel | None = None
    measured_quantities: dict[str, Any] = Field(default_factory=dict)
    inferred_quantities: dict[str, Any] = Field(default_factory=dict)
    point_cloud_sample_m: list[list[float]] = Field(default_factory=list)
    manipulation_ineligibility_reasons: list[str] = Field(default_factory=list)
    point_count: int = 0
    point_cloud_summary: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_node(self) -> ObjectNodeModel:
        import re

        if not re.match(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$", self.object_id):
            raise ValueError(f"invalid object_id {self.object_id!r}")
        if not self.persistent_id:
            object.__setattr__(self, "persistent_id", self.object_id)
        if self.persistent_id != self.object_id:
            raise ValueError("object_id must equal persistent_id for scene-level identity")
        for name in (
            "position_m",
            "orientation_xyzw",
            "size_m",
            "footprint_center_xy",
            "position_uncertainty_m",
            "dimension_uncertainty_m",
        ):
            values = getattr(self, name)
            for value in values:
                _finite(value, name)
        if any(v < 0.0 for v in self.size_m):
            raise ValueError("size_m must be non-negative")
        if any(v < 0.0 for v in self.position_uncertainty_m) or any(
            v < 0.0 for v in self.dimension_uncertainty_m
        ):
            raise ValueError("uncertainty values must be non-negative")
        if len(self.point_cloud_sample_m) > 512:
            raise ValueError("point_cloud_sample_m exceeds bounded sample size")
        for point in self.point_cloud_sample_m:
            if len(point) != 3:
                raise ValueError("point_cloud_sample_m entries must be [x, y, z]")
            for value in point:
                _finite(value, "point_cloud_sample_m")
        norm = math.sqrt(sum(float(v) * float(v) for v in self.orientation_xyzw))
        if norm <= 1e-12:
            raise ValueError("orientation_xyzw must be non-zero")
        for name in (
            "yaw_rad",
            "yaw_period_rad",
            "footprint_yaw_rad",
            "footprint_length_m",
            "footprint_width_m",
            "footprint_area_m2",
            "volume_m3",
            "occlusion_boundary_fraction",
            "timestamp_s",
            "last_seen_timestamp_s",
            "highest_measurement_timestamp_s",
            "support_height_m",
            "candidate_graspable_width_m",
        ):
            _finite(float(getattr(self, name)), name)
        return self

    def compact_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "label": self.label,
            "aliases": sorted(set(self.aliases)),
            "color": self.color if not self.color_unknown else "unknown",
            "node_kind": self.node_kind,
            "position_m": [round(float(v), 4) for v in self.position_m],
            "size_m": [round(float(v), 4) for v in self.size_m],
            "shape": self.shape,
            "yaw_rad": round(float(self.yaw_rad), 4) if self.yaw_observable else None,
            "geometry_valid": self.geometry_valid,
            "geometry_quality": round(float(self.geometry_quality), 3),
            "semantic_confidence": round(float(self.semantic_confidence), 3),
            "identity_confidence": round(float(self.identity_confidence), 3),
            "position_uncertainty_m": [round(float(v), 4) for v in self.position_uncertainty_m],
            "dimension_uncertainty_m": [round(float(v), 4) for v in self.dimension_uncertainty_m],
            "partial_observation": self.partial_observation,
            "visibility_state": self.visibility_state,
            "tracking_state": self.tracking_state,
            "support_surface": self.support_surface,
            "collision_relevant": self.collision_relevant,
            "manipulation_eligible": self.manipulation_eligible,
        }


class SpatialRelationModel(_Model):
    subject_id: str = Field(min_length=1)
    predicate: str
    object_id: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal["ASSERTED", "UNCERTAIN", "UNKNOWN"] = ASSERTED
    evidence: dict[str, Any] = Field(default_factory=dict)

    @field_validator("predicate")
    @classmethod
    def _valid_predicate(cls, value: str) -> str:
        if value not in RELATION_PREDICATES:
            raise ValueError(f"unsupported spatial predicate {value!r}")
        return value

    def compact_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "predicate": self.predicate,
            "object_id": self.object_id,
            "status": self.status,
            "confidence": round(float(self.confidence), 3),
        }


class TablePlaneModel(_Model):
    valid: bool
    status: str
    normal_world: list[float] = Field(min_length=3, max_length=3)
    point_world: list[float] = Field(min_length=3, max_length=3)
    offset_m: float = 0.0
    table_top_z_m: float = 0.0
    inlier_count: int = 0
    candidate_count: int = 0
    inlier_ratio: float = 0.0
    rms_residual_m: float = 0.0
    p90_residual_m: float = 0.0
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: str = "none"
    prior_consistent: bool = False
    prior_checks: dict[str, Any] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)
    timing_s: float = 0.0

    @field_validator("normal_world", "point_world")
    @classmethod
    def _finite_vectors(cls, value: list[float]) -> list[float]:
        return [_finite(v, "table plane vector") for v in value]

    @field_validator(
        "offset_m",
        "table_top_z_m",
        "inlier_ratio",
        "rms_residual_m",
        "p90_residual_m",
    )
    @classmethod
    def _finite_numbers(cls, value: float) -> float:
        return _finite(value, "table plane scalar")


class SceneMetadataModel(_Model):
    schema_version: str = SCHEMA_VERSION
    scene_id: str = Field(min_length=1)
    scene_version: int = Field(ge=0)
    reset_generation: int = Field(ge=0)
    observation_id: str = ""
    observation_timestamp_s: float = 0.0
    completion_timestamp_s: float = 0.0
    observation_age_sim_s: float | None = None
    observation_age_wall_s: float | None = None
    frame_id: str = "world"
    robot_base_frame: str = "panda_link0"
    scene_freshness: str = FRESHNESS_CURRENT
    planning_usable: bool = False
    scene_quality: str = "UNKNOWN"
    processing_status: str = "FAILED"
    source_mode: str = "live_ros"
    config_hash: str = ""
    perception_config_hash: str = ""
    observation_identity_verified: bool = False
    calibration_verified: bool = False
    transform_provenance: str = ""
    table_plane: TablePlaneModel | None = None
    obstacle_discovery_summary: dict[str, Any] = Field(default_factory=dict)
    relation_summary: dict[str, Any] = Field(default_factory=dict)
    tracking_summary: dict[str, Any] = Field(default_factory=dict)
    rejected_detections: list[dict[str, Any]] = Field(default_factory=list)
    stage_timings_s: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("observation_timestamp_s", "completion_timestamp_s")
    @classmethod
    def _finite_time(cls, value: float) -> float:
        return _finite(value, "timestamp")


class SceneGraphModel(_Model):
    schema_version: str = SCHEMA_VERSION
    scene_id: str = Field(min_length=1)
    metadata: SceneMetadataModel
    objects: list[ObjectNodeModel] = Field(default_factory=list)
    relations: list[SpatialRelationModel] = Field(default_factory=list)
    abstentions: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_graph(self) -> SceneGraphModel:
        ids = [obj.object_id for obj in self.objects]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate object_id in scene graph")
        known = set(ids)
        for relation in self.relations:
            if relation.subject_id not in known or relation.object_id not in known:
                raise ValueError(
                    f"relation {relation.subject_id}->{relation.object_id} references unknown node"
                )
        return self

    def object_by_id(self, object_id: str) -> ObjectNodeModel | None:
        for obj in self.objects:
            if obj.object_id == object_id:
                return obj
        return None

    def canonical_json(self, *, compact: bool = False) -> str:
        payload = self.model_dump(mode="json")
        payload["objects"] = sorted(payload["objects"], key=lambda item: item["object_id"])
        payload["relations"] = sorted(
            payload["relations"],
            key=lambda item: (item["subject_id"], item["predicate"], item["object_id"]),
        )
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":") if compact else None,
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, text: str) -> SceneGraphModel:
        return cls.model_validate_json(text)

    def to_llm_view(self) -> dict[str, Any]:
        """Compact deterministic scene representation for future language planning."""

        return {
            "scene_id": self.scene_id,
            "scene_version": int(self.metadata.scene_version),
            "reset_generation": int(self.metadata.reset_generation),
            "frame_id": self.metadata.frame_id,
            "robot_base_frame": self.metadata.robot_base_frame,
            "freshness": self.metadata.scene_freshness,
            "planning_usable": bool(self.metadata.planning_usable),
            "scene_quality": self.metadata.scene_quality,
            "processing_status": self.metadata.processing_status,
            "warnings": list(self.metadata.warnings),
            "objects": [
                obj.compact_dict() for obj in sorted(self.objects, key=lambda o: o.object_id)
            ],
            "relations": [
                rel.compact_dict()
                for rel in sorted(
                    self.relations,
                    key=lambda r: (r.subject_id, r.predicate, r.object_id),
                )
            ],
            "abstentions": sorted(
                self.abstentions,
                key=lambda item: (
                    str(item.get("subject_id", "")),
                    str(item.get("predicate", "")),
                    str(item.get("object_id", "")),
                ),
            ),
            "notes": [
                "Positions/sizes in meters; robot base +x forward, +y left, +z up.",
                "in_front_of means closer to the robot; uncertain/partial geometry carries explicit uncertainty.",
                "Unknown obstacles come from depth occupancy without a semantic label.",
            ],
        }

    def to_llm_json(self) -> str:
        return json.dumps(
            self.to_llm_view(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
