"""Strict Pydantic schemas for symbolic task planning and referring expressions."""

from __future__ import annotations

import json
import math
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class PlanStatus(StrEnum):
    PLAN = "PLAN"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    PERCEPTION_NEEDED = "PERCEPTION_NEEDED"
    INFEASIBLE = "INFEASIBLE"
    PLANNING_FAILED = "PLANNING_FAILED"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


def _finite_list(values: list[float], name: str) -> list[float]:
    result: list[float] = []
    for value in values:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        result.append(number)
    return result


class PoseSpecModel(_Strict):
    """TCP/target pose (only accepted in plans when grounded; raw LLM poses are rejected)."""

    position_m: list[float] = Field(min_length=3, max_length=3)
    orientation_xyzw: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 1.0], min_length=4, max_length=4
    )
    frame_id: str = "world"

    @field_validator("position_m", "orientation_xyzw")
    @classmethod
    def _finite(cls, value: list[float]) -> list[float]:
        return _finite_list(value, "pose component")

    @model_validator(mode="after")
    def _quaternion(self) -> PoseSpecModel:
        norm = math.sqrt(sum(float(v) * float(v) for v in self.orientation_xyzw))
        if norm <= 1e-12:
            raise ValueError("orientation_xyzw must be non-zero")
        return self


class ContainerDestinationModel(_Strict):
    kind: Literal["container"] = "container"
    container_object_id: str = Field(min_length=1, max_length=128)


class RegionDestinationModel(_Strict):
    kind: Literal["marked_region"] = "marked_region"
    region_object_id: str = Field(min_length=1, max_length=128)


class SupportDestinationModel(_Strict):
    kind: Literal["support_object"] = "support_object"
    support_object_id: str = Field(min_length=1, max_length=128)


class RelativeDestinationModel(_Strict):
    kind: Literal["relative_object"] = "relative_object"
    reference_object_id: str = Field(min_length=1, max_length=128)
    relation: Literal["left_of", "right_of", "in_front_of", "behind", "near"]
    gap_m: float | None = Field(default=None, ge=0.0, le=0.5)


class TableDestinationModel(_Strict):
    kind: Literal["table_pose"] = "table_pose"
    pose: PoseSpecModel


PlanDestination = Annotated[
    ContainerDestinationModel
    | RegionDestinationModel
    | SupportDestinationModel
    | RelativeDestinationModel
    | TableDestinationModel,
    Field(discriminator="kind"),
]


class GraspStepParameters(_Strict):
    target_object_id: str = Field(min_length=1, max_length=128)


class PickStepParameters(_Strict):
    target_object_id: str = Field(min_length=1, max_length=128)


class PlaceStepParameters(_Strict):
    destination: PlanDestination


class StackStepParameters(_Strict):
    support_object_id: str = Field(min_length=1, max_length=128)


class PushStepParameters(_Strict):
    target_object_id: str = Field(min_length=1, max_length=128)
    destination_object_id: str = Field(min_length=1, max_length=128)


class EmptyParameters(_Strict):
    pass


class ReachStepParameters(_Strict):
    target_pose: PoseSpecModel


class GraspStep(_Strict):
    skill: Literal["grasp"]
    parameters: GraspStepParameters


class PickStep(_Strict):
    skill: Literal["pick"]
    parameters: PickStepParameters


class PlaceStep(_Strict):
    skill: Literal["place"]
    parameters: PlaceStepParameters


class StackStep(_Strict):
    skill: Literal["stack"]
    parameters: StackStepParameters


class PushStep(_Strict):
    skill: Literal["push"]
    parameters: PushStepParameters


class ReleaseStep(_Strict):
    skill: Literal["release"]
    parameters: EmptyParameters = Field(default_factory=EmptyParameters)


class RetreatStep(_Strict):
    skill: Literal["retreat"]
    parameters: EmptyParameters = Field(default_factory=EmptyParameters)


class MoveHomeStep(_Strict):
    skill: Literal["move_home"]
    parameters: EmptyParameters = Field(default_factory=EmptyParameters)


class MoveToPerceptionPoseStep(_Strict):
    skill: Literal["move_to_perception_pose"]
    parameters: EmptyParameters = Field(default_factory=EmptyParameters)


class ReachStep(_Strict):
    skill: Literal["reach"]
    parameters: ReachStepParameters


PlanStep = Annotated[
    GraspStep
    | PickStep
    | PlaceStep
    | StackStep
    | PushStep
    | ReleaseStep
    | RetreatStep
    | MoveHomeStep
    | MoveToPerceptionPoseStep
    | ReachStep,
    Field(discriminator="skill"),
]


class AmbiguityModel(_Strict):
    kind: Literal[
        "multiple_matches",
        "missing_object",
        "uncertain_observation",
        "underspecified_destination",
        "unsafe_or_unsupported",
        "contradictory_constraints",
        "infeasible_geometry",
        "other",
    ]
    description: str = Field(min_length=1, max_length=400)
    reference: str = Field(default="", max_length=240)
    candidate_object_ids: list[str] = Field(default_factory=list, max_length=32)
    question: str = Field(default="", max_length=400)


class GoalPredicateModel(_Strict):
    predicate: Literal[
        "inside",
        "in_region",
        "on_top_of",
        "relative",
        "holding",
        "gripper_empty",
        "ordered_by_size",
    ]
    subject_ids: list[str] = Field(default_factory=list, max_length=32)
    object_id: str = Field(default="", max_length=128)
    relation: Literal["left_of", "right_of", "in_front_of", "behind", "near"] | None = None
    order: Literal["ascending", "descending"] | None = None
    arrangement: Literal["left_to_right", "stack_bottom_to_top"] | None = None


ConstraintKind = Literal[
    "do_not_move",
    "move_all_matching",
    "preserve_relation",
    "place_in_container",
    "order_by_size",
    "stack_order",
    "prohibit_destination",
]


class DoNotMoveConstraint(_Strict):
    kind: Literal["do_not_move"]
    object_ids: list[str] = Field(min_length=1, max_length=32)


class MoveAllMatchingConstraint(_Strict):
    kind: Literal["move_all_matching"]
    object_ids: list[str] = Field(min_length=1, max_length=16)
    category: str | None = Field(default=None, max_length=48)
    color: str | None = Field(default=None, max_length=32)


class PreserveRelationConstraint(_Strict):
    kind: Literal["preserve_relation"]
    subject_id: str = Field(min_length=1, max_length=128)
    relation: Literal["left_of", "right_of", "in_front_of", "behind", "near"]
    object_id: str = Field(min_length=1, max_length=128)


class PlaceInContainerConstraint(_Strict):
    kind: Literal["place_in_container"]
    object_ids: list[str] = Field(min_length=1, max_length=32)
    object_id: str = Field(min_length=1, max_length=128)


class OrderBySizeConstraint(_Strict):
    kind: Literal["order_by_size"]
    object_ids: list[str] = Field(min_length=1, max_length=32)
    order: Literal["ascending", "descending"]
    arrangement: Literal["left_to_right", "stack_bottom_to_top"]


class StackOrderConstraint(_Strict):
    kind: Literal["stack_order"]
    object_ids: list[str] = Field(min_length=1, max_length=32)
    order: Literal["ascending", "descending"]
    arrangement: Literal["left_to_right", "stack_bottom_to_top"]


class ProhibitDestinationConstraint(_Strict):
    kind: Literal["prohibit_destination"]
    object_ids: list[str] = Field(min_length=1, max_length=32)


ConstraintModel = Annotated[
    DoNotMoveConstraint
    | MoveAllMatchingConstraint
    | PreserveRelationConstraint
    | PlaceInContainerConstraint
    | OrderBySizeConstraint
    | StackOrderConstraint
    | ProhibitDestinationConstraint,
    Field(discriminator="kind"),
]


def make_constraint(kind: str, **fields: Any) -> ConstraintModel:
    mapping: dict[str, type[BaseModel]] = {
        "do_not_move": DoNotMoveConstraint,
        "move_all_matching": MoveAllMatchingConstraint,
        "preserve_relation": PreserveRelationConstraint,
        "place_in_container": PlaceInContainerConstraint,
        "order_by_size": OrderBySizeConstraint,
        "stack_order": StackOrderConstraint,
        "prohibit_destination": ProhibitDestinationConstraint,
    }
    if kind not in mapping:
        raise ValueError(f"unsupported constraint kind {kind!r}")
    model_cls = mapping[kind]
    allowed = set(model_cls.model_fields)
    payload = {key: value for key, value in fields.items() if key in allowed}
    payload["kind"] = kind
    return model_cls.model_validate(payload)  # type: ignore[return-value]


class LlmPlanModel(_Strict):
    """Schema-constrained symbolic plan returned by the local LLM."""

    status: Literal["PLAN", "NEEDS_CLARIFICATION", "PERCEPTION_NEEDED", "INFEASIBLE"]
    objective: str = Field(min_length=1, max_length=400)
    ambiguities: list[AmbiguityModel] = Field(default_factory=list, max_length=16)
    steps: list[PlanStep] = Field(default_factory=list, max_length=32)
    goal_predicates: list[GoalPredicateModel] = Field(default_factory=list, max_length=32)
    constraints: list[ConstraintModel] = Field(default_factory=list, max_length=16)
    reasons: list[str] = Field(default_factory=list, max_length=32)
    perception_queries: list[str] = Field(default_factory=list, max_length=24)
    scene_version: int = Field(ge=0)
    reset_generation: int = Field(ge=0)

    @field_validator("reasons", "perception_queries")
    @classmethod
    def _bounded_strings(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            text = str(item).strip()
            if len(text) > 400:
                raise ValueError("plan text field exceeds 400 characters")
            if text:
                cleaned.append(text)
        return cleaned

    @model_validator(mode="after")
    def _status_invariants(self) -> LlmPlanModel:
        if self.status == "PLAN":
            if not self.steps:
                raise ValueError("PLAN status requires at least one catalog step")
            if self.ambiguities:
                raise ValueError("PLAN status must not contain unresolved ambiguities")
        else:
            if self.steps:
                raise ValueError("non-PLAN status must not contain executable steps")
        if self.status == "NEEDS_CLARIFICATION" and not self.ambiguities:
            raise ValueError("NEEDS_CLARIFICATION requires at least one ambiguity entry")
        if self.status == "PERCEPTION_NEEDED" and not self.perception_queries:
            raise ValueError("PERCEPTION_NEEDED requires at least one perception query")
        if self.status == "INFEASIBLE" and not self.reasons:
            raise ValueError("INFEASIBLE requires at least one reason")
        return self


class ExtractedReferenceModel(_Strict):
    role: Literal["target", "destination", "reference", "protected", "obstruction_target"]
    phrase: str = Field(min_length=1, max_length=200)
    category: str | None = Field(default=None, max_length=64)
    color: str | None = Field(default=None, max_length=32)
    size: Literal["smallest", "largest"] | None = None
    spatial_relation: (
        Literal["left_of", "right_of", "in_front_of", "behind", "near", "on_top_of", "inside"]
        | None
    ) = None
    spatial_reference: str | None = Field(default=None, max_length=200)
    quantifier: Literal["unique", "all", "any", "one", "count"] = "unique"
    count: int | None = Field(default=None, ge=1, le=16)
    destination_kind: (
        Literal["container", "support_object", "relative_object", "marked_region"] | None
    ) = None
    obstruction_target: str | None = Field(default=None, max_length=200)


class ExtractionConstraintModel(_Strict):
    kind: ConstraintKind
    object_phrases: list[str] = Field(default_factory=list, max_length=16)
    destination_phrase: str = Field(default="", max_length=200)
    relation: Literal["left_of", "right_of", "in_front_of", "behind", "near"] | None = None
    order: Literal["ascending", "descending"] | None = None
    arrangement: Literal["left_to_right", "stack_bottom_to_top"] | None = None
    category: str | None = Field(default=None, max_length=64)
    color: str | None = Field(default=None, max_length=32)


class LlmExtractionModel(_Strict):
    status: Literal["EXTRACTED", "NEEDS_CLARIFICATION", "INFEASIBLE"] = "EXTRACTED"
    intent_family: str = Field(min_length=1, max_length=64)
    references: list[ExtractedReferenceModel] = Field(default_factory=list, max_length=16)
    constraints: list[ExtractionConstraintModel] = Field(default_factory=list, max_length=16)
    reasons: list[str] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def _status_invariants(self) -> LlmExtractionModel:
        if self.status != "EXTRACTED" and not self.reasons:
            raise ValueError("non-EXTRACTED status requires at least one reason")
        return self


class PlanValidationErrorModel(_Strict):
    code: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=400)
    step_index: int | None = None
    object_id: str = ""
    repairable: bool = True


class ValidationReportModel(_Strict):
    valid: bool = False
    expected_status: str = ""
    errors: list[PlanValidationErrorModel] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    catalog_hash: str = ""
    prompt_version: str = ""
    deterministic_guard: dict[str, Any] = Field(default_factory=dict)


class ModelIdentityModel(_Strict):
    name: str = ""
    digest: str = ""
    parameter_size: str = ""
    quantization: str = ""
    family: str = ""
    size_bytes: int = 0
    context_length: int = 0
    endpoint: str = ""


class GenerationStatsModel(_Strict):
    llm_called: bool = False
    total_calls: int = 0
    schema_valid_first: bool = False
    semantic_valid_first: bool = False
    semantic_valid_final: bool = False
    repair_count: int = 0
    repair_success: bool = False
    prompt_tokens: int = 0
    output_tokens: int = 0
    truncated_responses: int = 0
    generation_failures: int = 0
    model_load_latency_s: float = 0.0
    generation_latency_s: float = 0.0
    repair_latency_s: float = 0.0
    validation_latency_s: float = 0.0
    end_to_end_latency_s: float = 0.0
    attempts: list[dict[str, Any]] = Field(default_factory=list)
    deterministic_fallback_used: bool = False


class PlanResultModel(_Strict):
    schema_version: int = 1
    request_id: str = ""
    trace_id: str = ""
    mode: str = "PLAN"
    status: PlanStatus
    objective: str = ""
    ambiguities: list[AmbiguityModel] = Field(default_factory=list)
    steps: list[PlanStep] = Field(default_factory=list)
    goal_predicates: list[GoalPredicateModel] = Field(default_factory=list)
    constraints: list[ConstraintModel] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    perception_queries: list[str] = Field(default_factory=list)
    references: list[dict[str, Any]] = Field(default_factory=list)
    resolution: dict[str, Any] = Field(default_factory=dict)
    scene_id: str = ""
    scene_version: int = 0
    reset_generation: int = 0
    scene_source_mode: str = ""
    holding_state_source: str = "default_empty_assumption"
    model_identity: ModelIdentityModel = Field(default_factory=ModelIdentityModel)
    prompt_version: str = ""
    catalog_hash: str = ""
    config_hash: str = ""
    validation_report: ValidationReportModel = Field(default_factory=ValidationReportModel)
    generation: GenerationStatsModel = Field(default_factory=GenerationStatsModel)
    error_code: str = ""
    error_message: str = ""

    def canonical_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
        )


class ExtractionResultModel(_Strict):
    schema_version: int = 1
    request_id: str = ""
    trace_id: str = ""
    mode: str = "EXTRACT_QUERIES"
    status: str = "EXTRACTED"
    resolution_status: str = ""
    intent_family: str = ""
    references: list[ExtractedReferenceModel] = Field(default_factory=list)
    resolved_references: list[dict[str, Any]] = Field(default_factory=list)
    constraints: list[ConstraintModel] = Field(default_factory=list)
    perception_queries: list[str] = Field(default_factory=list)
    ambiguities: list[AmbiguityModel] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    requires_perception: bool = False
    scene_id: str = ""
    scene_version: int = 0
    reset_generation: int = 0
    scene_source_mode: str = ""
    model_identity: ModelIdentityModel = Field(default_factory=ModelIdentityModel)
    prompt_version: str = ""
    catalog_hash: str = ""
    config_hash: str = ""
    validation_report: ValidationReportModel = Field(default_factory=ValidationReportModel)
    generation: GenerationStatsModel = Field(default_factory=GenerationStatsModel)
    error_code: str = ""
    error_message: str = ""

    def canonical_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
        )


def extraction_json_schema() -> dict[str, Any]:
    return LlmExtractionModel.model_json_schema()


def plan_json_schema(
    allowed_skills: set[str] | None = None,
    allowed_destinations: set[str] | None = None,
) -> dict[str, Any]:
    schema = LlmPlanModel.model_json_schema()
    schema["required"] = [
        "status",
        "objective",
        "ambiguities",
        "steps",
        "goal_predicates",
        "constraints",
        "reasons",
        "perception_queries",
        "scene_version",
        "reset_generation",
    ]
    # The LLM is invoked only for deterministically grounded, coarsely feasible
    # requests. Ambiguity/clarification/infeasibility are decided by the
    # independent guard before generation, so constrain the generation schema
    # to executable PLAN outputs.
    properties = schema.get("properties", {})
    properties["status"] = {"const": "PLAN"}
    properties["ambiguities"] = {"type": "array", "maxItems": 0}
    properties["perception_queries"] = {"type": "array", "maxItems": 0}
    defs = schema.get("$defs", {})
    # Raw pose/table_pose coordinates are never exposed to the LLM schema.
    place_params = defs.get("PlaceStepParameters", {})
    destination = place_params.get("properties", {}).get("destination")
    if isinstance(destination, dict):
        mapping = destination.get("discriminator", {}).get("mapping", {})
        mapping.pop("table_pose", None)
        if allowed_destinations is not None:
            for kind in list(mapping):
                if kind not in allowed_destinations:
                    mapping.pop(kind, None)
        destination["oneOf"] = [
            item
            for item in destination.get("oneOf", [])
            if item.get("$ref") != "#/$defs/TableDestinationModel"
            and (allowed_destinations is None or item.get("$ref") in set(mapping.values()))
        ]
        for kind, ref in (
            (
                "container",
                "ContainerDestinationModel",
            ),
            (
                "marked_region",
                "RegionDestinationModel",
            ),
            ("support_object", "SupportDestinationModel"),
            (
                "relative_object",
                "RelativeDestinationModel",
            ),
        ):
            if kind in mapping and isinstance(defs.get(ref), dict):
                required = list(defs[ref].get("required", []))
                if "kind" not in required:
                    required.insert(0, "kind")
                defs[ref]["required"] = required
    steps_schema = properties.get("steps", {})
    items = steps_schema.get("items") if isinstance(steps_schema, dict) else None
    if isinstance(items, dict):
        mapping = items.get("discriminator", {}).get("mapping", {})
        allowed = set(allowed_skills) if allowed_skills is not None else set(mapping)
        allowed.discard("reach")
        for skill in list(mapping):
            if skill not in allowed:
                mapping.pop(skill, None)
        items["oneOf"] = [
            item
            for item in items.get("oneOf", [])
            if str(item.get("$ref", "")).replace("#/$defs/", "").replace("Step", "").lower()
            in {name.lower() for name in allowed}
            or any(mapping.get(skill) == item.get("$ref") for skill in allowed)
        ]
        # Robustly filter by explicit mapping values.
        allowed_refs = set(mapping.values())
        items["oneOf"] = [
            item for item in items.get("oneOf", []) if item.get("$ref") in allowed_refs
        ]
    required_by_def = {
        "AmbiguityModel": [
            "kind",
            "description",
            "reference",
            "candidate_object_ids",
            "question",
        ],
        "GoalPredicateModel": [
            "predicate",
            "subject_ids",
            "object_id",
            "relation",
            "order",
            "arrangement",
        ],
    }
    for name, fields in required_by_def.items():
        if isinstance(defs.get(name), dict):
            defs[name]["required"] = fields
    return schema


def parse_llm_plan(raw: str | dict[str, Any]) -> LlmPlanModel:
    if isinstance(raw, str):
        return LlmPlanModel.model_validate_json(raw)
    return LlmPlanModel.model_validate(raw)


__all__ = [
    "AmbiguityModel",
    "ConstraintModel",
    "ExtractionConstraintModel",
    "ExtractedReferenceModel",
    "ExtractionResultModel",
    "GenerationStatsModel",
    "GoalPredicateModel",
    "LlmExtractionModel",
    "LlmPlanModel",
    "ModelIdentityModel",
    "PlanResultModel",
    "PlanStatus",
    "PlanStep",
    "PlanValidationErrorModel",
    "ValidationReportModel",
    "extraction_json_schema",
    "make_constraint",
    "parse_llm_plan",
    "plan_json_schema",
]
