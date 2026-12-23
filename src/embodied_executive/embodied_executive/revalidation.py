"""Runtime scene/plan/step revalidation and holding-state reconciliation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from embodied_scene.graph import SceneGraphModel
from embodied_skills.eligibility import target_query_phrase
from embodied_skills.registry import SKILLS as SKILL_REGISTRY
from embodied_task_planning.configuration import load_planning_config
from embodied_task_planning.instruction import analyze_instruction, ground_instruction
from embodied_task_planning.planner import PlanningService
from embodied_task_planning.schemas import LlmPlanModel, PlanStep
from embodied_task_planning.symbolic_state import (
    HoldingInfo,
    HoldingKind,
    SymbolicState,
    parse_holding_state,
)
from embodied_task_planning.validator import (
    PlanValidationResult,
    scene_graph_errors,
    validate_plan,
    validate_step_preconditions,
)

from .models import ExecutionContext


@dataclass
class ValidationResources:
    planning_service: PlanningService
    planning_config: Any
    validation_context: Any
    catalog: Any
    config_dir: Path


def build_validation_resources(config: Any) -> ValidationResources:
    config_path = Path(config.config_path)
    base = config_path.parent
    planning_path = base / config.files.planning_config_file
    planning_config = load_planning_config(
        base, config_file=planning_path if planning_path.is_file() else None
    )
    service = PlanningService(
        config=planning_config,
        trace_enabled=False,
        write_traces=False,
    )
    return ValidationResources(
        planning_service=service,
        planning_config=planning_config,
        validation_context=service.context,
        catalog=service.catalog,
        config_dir=base,
    )


@dataclass
class PlanValidationOutcome:
    valid: bool
    errors: list[dict[str, Any]] = field(default_factory=list)
    plan_model: LlmPlanModel | None = None
    grounded: Any = None
    holding_info: HoldingInfo | None = None
    symbolic_state: SymbolicState | None = None
    validation_report: dict[str, Any] = field(default_factory=dict)
    warning: str = ""


def holdings_active(holding_state: dict[str, Any] | None) -> bool:
    if not isinstance(holding_state, dict):
        return False
    state = str(holding_state.get("state", "") or "").upper()
    return state in ("VERIFIED_HELD", "PROVISIONALLY_HELD", "CANDIDATE", "UNCERTAIN")


def holding_is_certain_empty(holding_state: dict[str, Any] | None) -> bool:
    if not isinstance(holding_state, dict):
        return False
    state = str(holding_state.get("state", "") or "").upper()
    return state in ("EMPTY", "RELEASED", "LOST")


def parse_holding_payload(
    payload: str | dict[str, Any] | None,
) -> tuple[HoldingInfo, Any, str]:
    try:
        info, snapshot = parse_holding_state(payload)
        return info, snapshot, ""
    except ValueError as exc:
        return (
            HoldingInfo(kind=HoldingKind.UNKNOWN, state_label="INVALID", source="invalid"),
            None,
            str(exc),
        )


def reconcile_holding_state(
    context: ExecutionContext,
    holding_state: dict[str, Any] | str | None,
    *,
    source: str,
    reset_generation: int | None = None,
) -> tuple[bool, dict[str, Any], str]:
    """Validate and store the skill-server holding state into the task context."""

    if isinstance(holding_state, str):
        try:
            payload: dict[str, Any] = json.loads(holding_state)
        except json.JSONDecodeError as exc:
            return False, dict(context.holding_state), f"invalid holding state JSON: {exc}"
    elif isinstance(holding_state, dict):
        payload = dict(holding_state)
    else:
        return False, dict(context.holding_state), "holding state payload missing"
    info, _snapshot, error = parse_holding_payload(payload)
    if error:
        context.warnings.append(f"invalid holding state from {source}: {error}")
        return False, payload, error
    if reset_generation is not None and context.extra.get("scene_initialized"):
        if int(reset_generation) != int(context.reset_generation):
            return (
                False,
                payload,
                f"skill reset generation {reset_generation} differs from task reset generation "
                f"{context.reset_generation}",
            )
    previous = str(context.holding_state.get("state", "") or "")
    context.holding_state = payload
    context.holding_state_source = str(source)
    context.holding_state_updated_wall = time.monotonic()
    context.observed_state["holding_state"] = {
        "state": info.state_label,
        "kind": info.kind.value,
        "object_id": info.object_id,
        "source": source,
    }
    if previous and previous != str(payload.get("state", "")):
        context.observed_state["holding_transition"] = {
            "from": previous,
            "to": str(payload.get("state", "")),
            "object_id": str(payload.get("object_id", "") or ""),
        }
    return True, payload, ""


def snapshot_scene_baseline(
    graph: SceneGraphModel, *, protected_ids: set[str] | None = None
) -> dict[str, Any]:
    objects: dict[str, Any] = {}
    protected = protected_ids or set()
    for node in graph.objects:
        objects[node.object_id] = {
            "label": node.label,
            "color": node.color,
            "position_m": [float(v) for v in node.position_m],
            "size_m": [float(v) for v in node.size_m],
            "protected": node.object_id in protected,
            "node_kind": node.node_kind,
        }
    return {
        "scene_id": str(graph.scene_id),
        "scene_version": int(graph.metadata.scene_version),
        "reset_generation": int(graph.metadata.reset_generation),
        "observation_id": str(graph.metadata.observation_id),
        "objects": objects,
    }


def protected_ids_from_context(context: ExecutionContext) -> set[str]:
    ids: set[str] = set()
    for constraint in context.constraints:
        if constraint.kind == "do_not_move":
            ids.update(str(v) for v in constraint.object_ids)
    return ids


def prohibited_ids_from_context(context: ExecutionContext) -> set[str]:
    ids: set[str] = set()
    for constraint in context.constraints:
        if constraint.kind == "prohibit_destination":
            ids.update(str(v) for v in constraint.object_ids)
    return ids


def adopt_scene(
    context: ExecutionContext,
    graph: SceneGraphModel,
    *,
    received_wall_monotonic: float | None = None,
    received_sim_s: float | None = None,
    source: str = "scene",
    capture_baseline: bool = False,
) -> None:
    previous_version = int(context.scene_version)
    context.scene_graph = graph
    context.scene_version = int(graph.metadata.scene_version)
    context.reset_generation = int(graph.metadata.reset_generation)
    context.observation_id = str(graph.metadata.observation_id)
    context.scene_received_wall = float(
        time.monotonic() if received_wall_monotonic is None else received_wall_monotonic
    )
    context.scene_received_sim = (
        float(received_sim_s) if received_sim_s is not None else context.scene_received_sim
    )
    context.extra["scene_initialized"] = True
    context.extra["scene_source"] = source
    if capture_baseline or not context.initial_scene_snapshot:
        protected = protected_ids_from_context(context) if context.constraints else set()
        context.initial_scene_snapshot = snapshot_scene_baseline(graph, protected_ids=protected)
        context.initial_observation_id = str(graph.metadata.observation_id)
        context.initial_scene_version = int(graph.metadata.scene_version)
    context.observed_state.update(
        {
            "scene_id": str(graph.scene_id),
            "scene_version": int(graph.metadata.scene_version),
            "reset_generation": int(graph.metadata.reset_generation),
            "observation_id": str(graph.metadata.observation_id),
            "scene_freshness": str(graph.metadata.scene_freshness),
            "planning_usable": bool(graph.metadata.planning_usable),
            "object_count": len(graph.objects),
            "previous_scene_version": previous_version,
        }
    )


@dataclass(frozen=True)
class SceneUsability:
    usable: bool
    code: str = ""
    message: str = ""
    freshness: str = ""
    age_sim_s: float | None = None
    age_wall_s: float | None = None


def scene_usability(
    graph: SceneGraphModel | None,
    context: ExecutionContext,
    config: Any,
    *,
    now_wall: float | None = None,
    now_sim_s: float | None = None,
) -> SceneUsability:
    if graph is None:
        return SceneUsability(False, "SCENE_NOT_AVAILABLE", "no scene graph available")
    metadata = graph.metadata
    freshness = str(metadata.scene_freshness or "UNKNOWN").upper()
    if freshness not in set(config.options.allowed_scene_freshness):
        return SceneUsability(False, "STALE_SCENE", f"scene freshness {freshness} is not usable")
    if config.options.require_planning_usable and not bool(metadata.planning_usable):
        return SceneUsability(
            False, "SCENE_NOT_USABLE", f"scene graph is not planning usable ({freshness})"
        )
    if (
        config.options.reject_recorded_scene
        and str(metadata.source_mode or "") == "offline_artifact_replay"
    ):
        return SceneUsability(False, "SCENE_NOT_LIVE", "offline scene replay rejected")
    if context.extra.get("scene_initialized"):
        if int(metadata.reset_generation) != int(context.reset_generation):
            return SceneUsability(
                False,
                "RESET_INVALIDATED",
                f"scene reset generation changed {context.reset_generation}->"
                f"{int(metadata.reset_generation)}",
            )
        if int(metadata.scene_version) < int(context.scene_version):
            return SceneUsability(
                False,
                "STALE_SCENE",
                f"scene version regressed {metadata.scene_version} < {context.scene_version}",
            )
    wall_age = float(metadata.observation_age_wall_s or 0.0)
    sim_age = float(metadata.observation_age_sim_s or 0.0)
    current_wall = time.monotonic() if now_wall is None else float(now_wall)
    if context.scene_received_wall is not None and context.scene_graph is not None:
        if (
            str(graph.scene_id) == str(context.scene_graph.scene_id)
            and int(metadata.scene_version) == int(context.scene_version)
            and str(metadata.observation_id) == str(context.observation_id)
        ):
            wall_age += max(0.0, current_wall - float(context.scene_received_wall))
        else:
            wall_age = float(metadata.observation_age_wall_s or 0.0)
    if now_sim_s is not None and context.scene_received_sim is not None:
        if context.scene_graph is graph or (
            context.scene_graph is not None
            and int(metadata.scene_version) == int(context.scene_version)
        ):
            sim_age += max(0.0, float(now_sim_s) - float(context.scene_received_sim))
    if (
        config.options.max_scene_observation_age_wall_s > 0.0
        and wall_age > config.options.max_scene_observation_age_wall_s
    ):
        return SceneUsability(
            False,
            "STALE_SCENE",
            f"scene observation wall age {wall_age:.1f} s exceeds planning limit "
            f"{config.options.max_scene_observation_age_wall_s:.1f} s",
            freshness=freshness,
            age_sim_s=sim_age,
            age_wall_s=wall_age,
        )
    if (
        config.options.max_scene_observation_age_sim_s > 0.0
        and sim_age > config.options.max_scene_observation_age_sim_s
    ):
        return SceneUsability(
            False,
            "STALE_SCENE",
            f"scene observation simulation age {sim_age:.1f} s exceeds planning limit "
            f"{config.options.max_scene_observation_age_sim_s:.1f} s",
            freshness=freshness,
            age_sim_s=sim_age,
            age_wall_s=wall_age,
        )
    return SceneUsability(True, "", "", freshness=freshness, age_sim_s=sim_age, age_wall_s=wall_age)


def plan_model_from_public(plan_public: dict[str, Any]) -> LlmPlanModel:
    fields = (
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
    )
    payload = {key: plan_public.get(key) for key in fields if key in plan_public}
    return LlmPlanModel.model_validate(payload)


def validate_plan_deterministic(
    resources: ValidationResources,
    context: ExecutionContext,
    *,
    plan_public: dict[str, Any],
    plan_json_raw: str,
    graph: SceneGraphModel,
    holding_state: dict[str, Any],
) -> PlanValidationOutcome:
    """Independently validate a planner result against the current scene/state."""

    errors: list[dict[str, Any]] = []

    def add(code: str, message: str, step_index: int | None = None, object_id: str = "") -> None:
        errors.append(
            {
                "code": str(code),
                "message": str(message)[:400],
                "step_index": step_index,
                "object_id": str(object_id or ""),
            }
        )

    if not str(plan_json_raw or "").strip() or not isinstance(plan_public, dict):
        add("INVALID_PLAN", "planner outcome PLAN did not include a validated plan payload")
        return PlanValidationOutcome(valid=False, errors=errors)
    try:
        plan = plan_model_from_public(plan_public)
    except (ValidationError, ValueError, TypeError) as exc:
        add("INVALID_PLAN", f"plan payload failed strict schema validation: {exc}")
        return PlanValidationOutcome(valid=False, errors=errors)
    if plan.status != "PLAN":
        add("INVALID_PLAN", f"plan status must be PLAN for execution; got {plan.status}")
        return PlanValidationOutcome(valid=False, errors=errors, plan_model=plan)
    try:
        canonical_str = json.dumps(plan.model_dump(mode="json"), sort_keys=True)
    except Exception as exc:  # noqa: BLE001
        add("INVALID_PLAN", f"plan could not be serialized safely: {exc}")
        return PlanValidationOutcome(valid=False, errors=errors, plan_model=plan)
    if "target_pose" in canonical_str or "joint_positions" in canonical_str:
        add("INVALID_PLAN", "plan payload contains raw pose/joint control fields")
        return PlanValidationOutcome(valid=False, errors=errors, plan_model=plan)
    scene_errors = scene_graph_errors(
        graph,
        resources.planning_config,
        allow_recorded_scene=not context.config.options.reject_recorded_scene,
    )
    if scene_errors:
        for error in scene_errors:
            add(error.code, error.message, error.step_index, error.object_id)
        return PlanValidationOutcome(
            valid=False,
            errors=errors,
            plan_model=plan,
            validation_report={"valid": False, "errors": errors, "source": "scene_graph"},
        )
    parsed = analyze_instruction(context.instruction, config=resources.planning_config)
    grounded = ground_instruction(parsed, graph, resources.planning_config)
    if parsed.unsafe_reasons or parsed.parse_failed:
        add("INVALID_PLAN", "instruction failed deterministic safety/parse guard")
        return PlanValidationOutcome(
            valid=False,
            errors=errors,
            plan_model=plan,
            grounded=grounded,
            validation_report={"valid": False, "errors": errors, "source": "instruction_guard"},
        )
    if grounded.expected_status != "PLAN":
        code = {
            "INFEASIBLE": "GROUNDED_INFEASIBLE",
            "NEEDS_CLARIFICATION": "GROUNDED_NEEDS_CLARIFICATION",
            "PERCEPTION_NEEDED": "GROUNDED_PERCEPTION_NEEDED",
        }.get(grounded.expected_status, "INVALID_PLAN")
        add(
            code,
            f"deterministic grounding expects {grounded.expected_status} "
            f"({'; '.join(grounded.reasons[:2]) or 'ambiguity/infeasibility'}); "
            "an executable plan is not acceptable",
        )
        return PlanValidationOutcome(
            valid=False,
            errors=errors,
            plan_model=plan,
            grounded=grounded,
            validation_report={"valid": False, "errors": errors, "source": "grounding_guard"},
        )
    holding_info, held_snapshot, holding_error = parse_holding_payload(holding_state)
    if holding_error:
        add("HOLDING_STATE_MISMATCH", holding_error)
        return PlanValidationOutcome(
            valid=False,
            errors=errors,
            plan_model=plan,
            grounded=grounded,
            holding_info=holding_info,
        )
    symbolic = SymbolicState.from_graph(
        graph, holding_info, held_snapshot, resources.planning_config
    )
    validation: PlanValidationResult = validate_plan(
        plan, grounded, symbolic, resources.validation_context
    )
    if not validation.valid:
        for error in validation.errors:
            add(error.code, error.message, error.step_index, error.object_id)
    if plan.scene_version != int(graph.metadata.scene_version):
        add(
            "SCENE_VERSION_MISMATCH",
            f"plan scene_version {plan.scene_version} != observed {graph.metadata.scene_version}",
        )
    if plan.reset_generation != int(graph.metadata.reset_generation):
        add(
            "RESET_GENERATION_MISMATCH",
            f"plan reset_generation {plan.reset_generation} != observed "
            f"{graph.metadata.reset_generation}",
        )
    return PlanValidationOutcome(
        valid=not errors,
        errors=errors,
        plan_model=plan,
        grounded=grounded,
        holding_info=holding_info,
        symbolic_state=symbolic,
        validation_report=validation.report.model_dump(mode="json"),
    )


def validate_step_runtime(
    resources: ValidationResources,
    context: ExecutionContext,
    *,
    step: PlanStep,
    step_index: int,
    graph: SceneGraphModel,
    holding_state: dict[str, Any],
) -> list[dict[str, Any]]:
    """Validate one step against the current scene and holding state."""

    errors: list[dict[str, Any]] = []
    if resources.catalog.entry(str(step.skill)) is None:
        return [
            {
                "code": "UNKNOWN_SKILL",
                "message": f"step {step_index} skill {step.skill!r} is not in the catalog",
                "step_index": step_index,
                "object_id": "",
            }
        ]
    scene_errors = scene_graph_errors(
        graph,
        resources.planning_config,
        allow_recorded_scene=not context.config.options.reject_recorded_scene,
    )
    for error in scene_errors:
        errors.append(error.model_dump(mode="json"))
    holding_info, held_snapshot, holding_error = parse_holding_payload(holding_state)
    if holding_error:
        errors.append(
            {
                "code": "HOLDING_STATE_MISMATCH",
                "message": holding_error,
                "step_index": step_index,
                "object_id": "",
            }
        )
    symbolic = SymbolicState.from_graph(
        graph, holding_info, held_snapshot, resources.planning_config
    )
    if not scene_errors and not holding_error:
        step_errors = validate_step_preconditions(
            step,
            symbolic,
            resources.validation_context,
            step_index=step_index,
            protected_ids=protected_ids_from_context(context),
            prohibited_ids=prohibited_ids_from_context(context),
        )
        for error in step_errors:
            errors.append(error.model_dump(mode="json"))
    if not errors:
        skill = SKILL_REGISTRY.get(str(step.skill))
        if skill is None:
            errors.append(
                {
                    "code": "UNKNOWN_SKILL",
                    "message": f"skill registry has no implementation for {step.skill!r}",
                    "step_index": step_index,
                    "object_id": "",
                }
            )
        else:
            try:
                payload = step.parameters.model_dump(mode="json")
                skill.validate_params(payload)
            except (ValidationError, ValueError, TypeError) as exc:
                errors.append(
                    {
                        "code": "INVALID_PARAMETERS",
                        "message": f"step parameters failed skill schema validation: {exc}",
                        "step_index": step_index,
                        "object_id": "",
                    }
                )
    return errors


def step_object_ids(step: PlanStep) -> list[str]:
    ids: list[str] = []
    params = step.parameters
    for attr in ("target_object_id", "support_object_id"):
        value = getattr(params, attr, None)
        if value:
            ids.append(str(value))
    destination = getattr(params, "destination", None)
    if destination is not None:
        for attr in (
            "container_object_id",
            "region_object_id",
            "support_object_id",
            "reference_object_id",
        ):
            value = getattr(destination, attr, None)
            if value:
                ids.append(str(value))
    return ids


def step_queries(context: ExecutionContext, step: PlanStep | None) -> tuple[str, ...]:
    queries: list[str] = []
    node_ids: list[str] = []
    if step is not None:
        node_ids.extend(step_object_ids(step))
    if holdings_active(context.holding_state):
        held = str(context.holding_state.get("object_id", "") or "")
        if held:
            node_ids.append(held)
    if context.scene_graph is not None:
        for object_id in node_ids:
            node = context.scene_graph.object_by_id(object_id)
            if node is not None:
                phrase = target_query_phrase(node)
                if phrase and phrase not in queries:
                    queries.append(phrase)
    return tuple(queries[:8])


def step_query_object_ids(step: PlanStep | None) -> list[str]:
    return step_object_ids(step) if step is not None else []


def remaining_plan_json(
    context: ExecutionContext,
    steps: list[PlanStep],
    *,
    graph: SceneGraphModel,
) -> str:
    payload = {
        "status": "PLAN",
        "objective": (context.objective or context.instruction)[:390] or "remaining objective",
        "ambiguities": [],
        "steps": [step.model_dump(mode="json") for step in steps],
        "goal_predicates": [goal.model_dump(mode="json") for goal in context.goal_predicates],
        "constraints": [constraint.model_dump(mode="json") for constraint in context.constraints],
        "reasons": [
            f"executive remaining plan after {len(context.completed_step_indices)} completed step(s)"
        ],
        "perception_queries": [],
        "scene_version": int(graph.metadata.scene_version),
        "reset_generation": int(graph.metadata.reset_generation),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def replan_failure_context(
    context: ExecutionContext,
    *,
    failure_code: str,
    failure_message: str,
    step_index: int | None,
    extra: dict[str, Any] | None = None,
) -> str:
    completed = []
    for index in context.completed_step_indices:
        record = context.step_records.get(index)
        completed.append(
            {
                "step_index": int(index),
                "skill": record.skill if record else "",
                "parameters": record.parameters if record else {},
                "outcome": record.final_outcome if record else "COMPLETED",
            }
        )
    payload = {
        "executive_replan": True,
        "instruction": context.instruction,
        "objective": context.objective,
        "completed_steps": completed,
        "remaining_steps_attempted": [
            step.model_dump(mode="json") for step in context.remaining_steps
        ],
        "failure": {
            "code": str(failure_code),
            "message": str(failure_message)[:400],
            "step_index": step_index,
        },
        "observed_scene_version": int(context.scene_version),
        "observed_reset_generation": int(context.reset_generation),
        "actual_holding_state": dict(context.holding_state),
        "preserved_constraints": [
            constraint.model_dump(mode="json") for constraint in context.constraints
        ],
        "preserved_goal_predicates": [
            goal.model_dump(mode="json") for goal in context.goal_predicates
        ],
        "attempted_grasps": [item.model_dump(mode="json") for item in context.attempted_grasps],
        "notes": (
            "Preserve the original objective and all constraints. Already completed steps must "
            "not be repeated. Produce a symbolically valid remaining plan for the current "
            "observed scene and actual holding state."
        ),
    }
    if extra:
        payload["extra"] = extra
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)[:4000]


def result_replan_summary(context: ExecutionContext) -> dict[str, Any]:
    return {
        "completed_step_indices": list(context.completed_step_indices),
        "remaining_step_count": len(context.remaining_steps),
        "holding_state": dict(context.holding_state),
        "scene_version": int(context.scene_version),
        "reset_generation": int(context.reset_generation),
    }


__all__ = [
    "PlanValidationOutcome",
    "SceneUsability",
    "ValidationResources",
    "adopt_scene",
    "build_validation_resources",
    "holding_is_certain_empty",
    "holdings_active",
    "parse_holding_payload",
    "plan_model_from_public",
    "prohibited_ids_from_context",
    "protected_ids_from_context",
    "merge_scene_graph",
    "reconcile_holding_state",
    "remaining_plan_json",
    "replan_failure_context",
    "result_replan_summary",
    "scene_usability",
    "snapshot_scene_baseline",
    "step_object_ids",
    "step_queries",
    "step_query_object_ids",
    "validate_plan_deterministic",
    "validate_step_runtime",
]


def _node_to_spatial_object(node: Any) -> Any:
    from embodied_scene.objects import InteriorGeometry
    from embodied_scene.relations import SpatialObject

    interior = None
    if getattr(node, "interior", None) is not None:
        model = node.interior
        interior = InteriorGeometry(
            valid=bool(model.valid),
            shape=str(model.shape),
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
            source=str(model.source),
            flags=list(model.flags),
        )
    measured = dict(getattr(node, "measured_quantities", {}) or {})
    pos = [float(v) for v in node.position_m]
    size = [float(v) for v in node.size_m]
    support_z = float(metadata_support_z(node, pos[2], size[2]))
    top_height = measured.get("top_height_above_support_m", pos[2] - support_z + 0.5 * size[2])
    bottom_height = measured.get(
        "bottom_height_above_support_m", pos[2] - support_z - 0.5 * size[2]
    )
    return SpatialObject(
        object_id=node.object_id,
        label=str(node.label),
        shape=str(node.shape),
        center_xyz=(pos[0], pos[1], pos[2]),
        size_xyz=(size[0], size[1], size[2]),
        footprint_center_xy=(
            float(node.footprint_center_xy[0]),
            float(node.footprint_center_xy[1]),
        ),
        footprint_yaw_rad=float(node.footprint_yaw_rad),
        footprint_length_m=float(node.footprint_length_m),
        footprint_width_m=float(node.footprint_width_m),
        top_height_m=float(top_height),
        bottom_height_m=float(bottom_height),
        support_surface=str(node.support_surface),
        geometry_valid=bool(node.geometry_valid),
        geometry_quality=float(node.geometry_quality),
        partial_observation=bool(node.partial_observation),
        is_unknown_obstacle=bool(node.is_unknown_obstacle),
        is_visual_region=str(node.node_kind) == "visual_region",
        collision_relevant=bool(node.collision_relevant),
        interior=interior,
        volume_m3=float(node.volume_m3),
        support_plane_z_at_center_m=float(support_z),
    )


def metadata_support_z(node: Any, z: float, height: float) -> float:
    metadata = dict(getattr(node, "metadata", {}) or {})
    if "support_plane_z_at_center_m" in metadata:
        try:
            return float(metadata["support_plane_z_at_center_m"])
        except (TypeError, ValueError):
            pass
    return float(z) - 0.5 * float(height)


def merge_scene_graph(
    previous: SceneGraphModel | None,
    fresh: SceneGraphModel,
    *,
    mode: str,
    scene_config: Any | None = None,
) -> SceneGraphModel:
    """Merge a targeted observation into the prior composite scene graph.

    Fresh observations replace matching persistent IDs. Previously observed
    objects absent from the targeted view are retained conservatively and
    tagged ``composite_carried_over_observation``. Full inventory updates
    replace the prior graph completely.
    """

    if previous is None or str(mode).upper() == "INVENTORY":
        return fresh
    fresh_ids = {node.object_id for node in fresh.objects}
    merged_nodes = [node.model_copy(deep=True) for node in fresh.objects]
    carried_ids: list[str] = []
    for old in previous.objects:
        if old.object_id in fresh_ids:
            continue
        carried = old.model_copy(deep=True)
        flags = set(carried.flags)
        flags.add("composite_carried_over_observation")
        carried.flags = sorted(flags)
        carried.position_uncertainty_m = [float(v) + 0.005 for v in carried.position_uncertainty_m]
        carried.dimension_uncertainty_m = [
            float(v) + 0.0025 for v in carried.dimension_uncertainty_m
        ]
        merged_nodes.append(carried)
        carried_ids.append(carried.object_id)
    merged_nodes.sort(key=lambda item: item.object_id)
    known_ids = {node.object_id for node in merged_nodes}
    relations = [
        rel.model_copy(deep=True)
        for rel in fresh.relations
        if rel.subject_id in known_ids and rel.object_id in known_ids
    ]
    seen = {(r.subject_id, r.predicate, r.object_id) for r in relations}
    for rel in previous.relations:
        key = (rel.subject_id, rel.predicate, rel.object_id)
        if key in seen:
            continue
        if rel.subject_id in known_ids and rel.object_id in known_ids:
            relations.append(rel.model_copy(deep=True))
            seen.add(key)
    metadata_payload = {
        **dict(previous.metadata.metadata),
        **dict(fresh.metadata.metadata),
        "composite_scene": True,
        "fresh_object_ids": sorted(fresh_ids),
        "carried_over_object_ids": sorted(carried_ids),
        "merged_observation_id": str(fresh.metadata.observation_id),
    }
    warnings = list(fresh.metadata.warnings)
    if carried_ids:
        warnings.append(
            "targeted observation merged with carried-over objects marked "
            "composite_carried_over_observation"
        )
    metadata = fresh.metadata.model_copy(
        update={
            "warnings": warnings[-64:],
            "metadata": metadata_payload,
        }
    )
    merged = SceneGraphModel(
        schema_version=fresh.schema_version,
        scene_id=fresh.scene_id,
        metadata=metadata,
        objects=merged_nodes,
        relations=relations,
        abstentions=list(fresh.abstentions),
    )
    if scene_config is not None:
        try:
            from embodied_scene.geometry import RigidTransform
            from embodied_scene.graph import SpatialRelationModel
            from embodied_scene.relations import compute_spatial_relations

            spatial_objects = [_node_to_spatial_object(node) for node in merged_nodes]
            result = compute_spatial_relations(
                spatial_objects,
                transform_base_from_world=RigidTransform.identity("world", "panda_link0"),
                config=scene_config.spatial,
            )
            relation_models = [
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
            metadata = metadata.model_copy(
                update={
                    "relation_summary": dict(result.summary),
                    "metadata": {**dict(metadata.metadata), "relations_recomputed": True},
                }
            )
            merged = merged.model_copy(update={"relations": relation_models, "metadata": metadata})
        except Exception:  # noqa: BLE001
            pass
    return merged
