"""Synthetic scene graph and fake LLM helpers for deterministic planning tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from embodied_scene.graph import (
    InteriorGeometryModel,
    ObjectNodeModel,
    SceneGraphModel,
    SceneMetadataModel,
    SpatialRelationModel,
    TablePlaneModel,
)
from embodied_task_planning.llm_client import LlmError, LlmResponse, ModelIdentity

ROOT = Path(__file__).resolve().parents[1]


def make_node(
    object_id: str,
    *,
    label: str = "cube",
    color: str = "red",
    shape: str = "box",
    position: tuple[float, float, float] = (0.45, 0.0, 0.285),
    size: tuple[float, float, float] = (0.05, 0.05, 0.05),
    yaw: float = 0.0,
    node_kind: str = "semantic_object",
    aliases: list[str] | None = None,
    color_unknown: bool = False,
    color_ambiguous: bool = False,
    visibility_state: str = "VISIBLE",
    tracking_state: str = "CONFIRMED",
    geometry_valid: bool = True,
    geometry_quality: float = 0.95,
    partial_observation: bool = False,
    manipulation_eligible: bool = True,
    support_surface: str = "table",
    interior: InteriorGeometryModel | None = None,
    is_unknown_obstacle: bool = False,
    uncertainty: float = 0.004,
) -> ObjectNodeModel:
    length, width, height = size
    if aliases is None:
        aliases = [label, label.replace("_", " ")]
    payload: dict[str, Any] = {
        "object_id": object_id,
        "label": label,
        "aliases": aliases,
        "color": "unknown" if color_unknown else color,
        "color_confidence": 0.0 if color_unknown else 0.95,
        "color_unknown": bool(color_unknown),
        "color_ambiguous": bool(color_ambiguous),
        "node_kind": node_kind,
        "is_unknown_obstacle": bool(is_unknown_obstacle),
        "position_m": [float(v) for v in position],
        "orientation_xyzw": [0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)],
        "frame_id": "world",
        "yaw_rad": float(yaw),
        "yaw_observable": shape in ("box", "elongated"),
        "yaw_period_rad": math.pi / 2.0 if shape == "box" and label == "cube" else math.pi,
        "size_m": [float(length), float(width), float(height)],
        "shape": shape,
        "footprint_center_xy": [float(position[0]), float(position[1])],
        "footprint_yaw_rad": float(yaw),
        "footprint_length_m": float(length),
        "footprint_width_m": float(width),
        "footprint_area_m2": float(length * width),
        "volume_m3": float(length * width * height),
        "geometry_valid": bool(geometry_valid),
        "geometry_quality": float(geometry_quality),
        "semantic_confidence": 0.95,
        "identity_confidence": 0.95,
        "position_uncertainty_m": [uncertainty, uncertainty, uncertainty],
        "dimension_uncertainty_m": [uncertainty, uncertainty, uncertainty],
        "partial_observation": bool(partial_observation),
        "visibility_state": visibility_state,
        "tracking_state": tracking_state,
        "source_observation_id": "obs-test",
        "timestamp_s": 1.0,
        "last_seen_timestamp_s": 1.0,
        "highest_measurement_timestamp_s": 1.0,
        "support_surface": support_surface,
        "support_height_m": float(height),
        "candidate_graspable_width_m": float(min(length, width)),
        "manipulation_eligible": bool(manipulation_eligible),
        "collision_relevant": True,
        "interior": interior,
        "measured_quantities": {"top_height_above_support_m": float(height)},
        "inferred_quantities": {"support_surface": support_surface},
        "point_count": 128,
        "point_cloud_summary": {"valid": True, "valid_depth_fraction": 1.0},
    }
    return ObjectNodeModel.model_validate(payload)


def box_interior(
    center: tuple[float, float],
    *,
    length: float = 0.18,
    width: float = 0.18,
    floor_height: float = 0.008,
    rim_height: float = 0.08,
) -> InteriorGeometryModel:
    return InteriorGeometryModel(
        valid=True,
        shape="box",
        center_xy=[float(center[0]), float(center[1])],
        yaw_rad=0.0,
        inner_length_m=length,
        inner_width_m=width,
        floor_height_m=floor_height,
        rim_height_m=rim_height,
        wall_thickness_m=0.007,
        bottom_thickness_m=0.007,
        confidence=0.85,
        source="test_fixture",
    )


def cylinder_interior(
    center: tuple[float, float],
    *,
    radius: float = 0.055,
    floor_height: float = 0.006,
    rim_height: float = 0.08,
) -> InteriorGeometryModel:
    return InteriorGeometryModel(
        valid=True,
        shape="cylinder",
        center_xy=[float(center[0]), float(center[1])],
        yaw_rad=0.0,
        inner_radius_m=radius,
        floor_height_m=floor_height,
        rim_height_m=rim_height,
        wall_thickness_m=0.006,
        bottom_thickness_m=0.006,
        confidence=0.85,
        source="test_fixture",
    )


def make_container(
    object_id: str,
    *,
    color: str = "blue",
    position: tuple[float, float, float] = (0.55, 0.25, 0.30),
    size: tuple[float, float, float] = (0.18, 0.18, 0.08),
    interior: InteriorGeometryModel | None = None,
    **updates: Any,
) -> ObjectNodeModel:
    if interior is None:
        interior = box_interior((position[0], position[1]))
    return make_node(
        object_id,
        label="container",
        aliases=["container", "bin"],
        color=color,
        shape="container",
        position=position,
        size=size,
        interior=interior,
        **updates,
    )


def make_region(
    object_id: str,
    *,
    color: str = "green",
    position: tuple[float, float, float] = (0.45, -0.20, 0.262),
    size: tuple[float, float, float] = (0.12, 0.12, 0.004),
    **updates: Any,
) -> ObjectNodeModel:
    return make_node(
        object_id,
        label="marked_region",
        aliases=["marked region", "marked_region", "target region"],
        color=color,
        shape="visual_region",
        node_kind="visual_region",
        position=position,
        size=size,
        manipulation_eligible=False,
        support_surface="table",
        **updates,
    )


def rel(
    subject: str,
    predicate: str,
    obj: str,
    *,
    status: str = "ASSERTED",
    confidence: float = 0.9,
) -> SpatialRelationModel:
    return SpatialRelationModel(
        subject_id=subject,
        predicate=predicate,
        object_id=obj,
        confidence=confidence,
        status=status,
        evidence={"source": "test_fixture"},
    )


def make_graph(
    objects: list[ObjectNodeModel],
    *,
    relations: list[SpatialRelationModel] | None = None,
    scene_id: str = "planning-test-scene",
    version: int = 1,
    generation: int = 0,
    freshness: str = "CURRENT",
    planning_usable: bool = True,
    source_mode: str = "synthetic_fixture",
    observation_age_sim_s: float = 0.0,
    observation_age_wall_s: float = 0.0,
) -> SceneGraphModel:
    table = TablePlaneModel(
        valid=True,
        status="VALID",
        normal_world=[0.0, 0.0, 1.0],
        point_world=[0.45, 0.0, 0.26],
        offset_m=0.26,
        table_top_z_m=0.26,
        inlier_count=1000,
        candidate_count=1200,
        inlier_ratio=0.9,
        rms_residual_m=0.0003,
        p90_residual_m=0.0005,
        confidence=0.99,
        source="unit_test",
        prior_consistent=True,
    )
    metadata = SceneMetadataModel(
        scene_id=scene_id,
        scene_version=version,
        reset_generation=generation,
        observation_id=f"obs-{version}-{generation}",
        observation_timestamp_s=1.0,
        completion_timestamp_s=1.0,
        observation_age_sim_s=observation_age_sim_s,
        observation_age_wall_s=observation_age_wall_s,
        frame_id="world",
        robot_base_frame="panda_link0",
        scene_freshness=freshness,
        planning_usable=planning_usable,
        scene_quality="NOMINAL" if planning_usable else "INVALID",
        processing_status="OK" if planning_usable else "FAILED",
        source_mode=source_mode,
        observation_identity_verified=True,
        calibration_verified=True,
        table_plane=table,
    )
    return SceneGraphModel(
        scene_id=scene_id,
        metadata=metadata,
        objects=list(objects),
        relations=list(relations or []),
        abstentions=[],
    )


class FakeLlmClient:
    """Deterministic fake client for tests; never a real-model measurement."""

    def __init__(
        self,
        responses: list[str | dict[str, Any] | LlmError] | None = None,
        *,
        identity: ModelIdentity | None = None,
        identity_error: LlmError | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []
        self.identity = identity or ModelIdentity(
            name="fake:test",
            digest="a" * 64,
            parameter_size="1B",
            quantization="Q4_K_M",
            family="fake",
            size_bytes=123456789,
            context_length=4096,
            endpoint="http://127.0.0.1:11434",
            capabilities=["completion"],
        )
        self.identity_error = identity_error
        self.delay_s = float(delay_s)

    def model_identity(self, *, refresh: bool = False) -> ModelIdentity:
        if self.identity_error is not None:
            raise self.identity_error
        return self.identity

    def chat_structured(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        *,
        timeout_s: float | None = None,
        cancel: Any = None,
        keep_alive: str | None = None,
        num_predict: int | None = None,
    ) -> LlmResponse:
        self.calls.append(
            {
                "messages": messages,
                "schema": schema,
                "timeout_s": timeout_s,
                "keep_alive": keep_alive,
                "num_predict": num_predict,
            }
        )
        if not self.responses:
            raise LlmError("INVALID_RESPONSE", "fake client has no queued response")
        item = self.responses.pop(0)
        if isinstance(item, LlmError):
            if self.delay_s > 0.0:
                import time

                time.sleep(self.delay_s)
            raise item
        payload = item if isinstance(item, str) else json.dumps(item, sort_keys=True)
        if self.delay_s > 0.0:
            import time

            remaining = self.delay_s
            while remaining > 0.0:
                if cancel is not None and hasattr(cancel, "is_set") and cancel.is_set():
                    raise LlmError("CANCELLED", "fake generation cancelled")
                step = min(0.02, remaining)
                time.sleep(step)
                remaining -= step
        return LlmResponse(
            content=payload,
            model=self.identity.name,
            digest=self.identity.digest,
            done_reason="stop",
            wall_latency_s=0.01,
            load_latency_s=0.0,
            prompt_tokens=100,
            output_tokens=40,
        )


def plan_payload(
    *,
    status: str = "PLAN",
    objective: str = "test objective",
    steps: list[dict[str, Any]] | None = None,
    goal_predicates: list[dict[str, Any]] | None = None,
    constraints: list[dict[str, Any]] | None = None,
    ambiguities: list[dict[str, Any]] | None = None,
    reasons: list[str] | None = None,
    perception_queries: list[str] | None = None,
    scene_version: int = 1,
    reset_generation: int = 0,
) -> dict[str, Any]:
    return {
        "status": status,
        "objective": objective,
        "ambiguities": list(ambiguities or []),
        "steps": list(steps or []),
        "goal_predicates": list(goal_predicates or []),
        "constraints": list(constraints or []),
        "reasons": list(reasons or []),
        "perception_queries": list(perception_queries or []),
        "scene_version": int(scene_version),
        "reset_generation": int(reset_generation),
    }
