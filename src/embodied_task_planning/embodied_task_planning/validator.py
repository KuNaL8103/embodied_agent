"""Deterministic scene-grounding, feasibility, precondition and goal validation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from embodied_scene.graph import SceneGraphModel
from embodied_skills.eligibility import eligibility_for_manipulation
from embodied_skills.pose_utils import (
    footprint_containment_fraction,
    node_footprint_center,
    node_footprint_dimensions,
    node_footprint_yaw,
    project_footprint_extent_along,
    table_bounds_from_scene_config,
)

from .catalog import SkillCatalog
from .configuration import PlanningConfig
from .instruction import GroundedIntent, scan_untrusted_plan_text
from .schemas import (
    AmbiguityModel,
    ConstraintModel,
    GoalPredicateModel,
    LlmPlanModel,
    PlanValidationErrorModel,
    ValidationReportModel,
)
from .symbolic_state import HoldingKind, SymbolicState, TruthValue

INFEASIBLE_REASON_CODES = frozenset(
    {
        "OBJECT_EXCEEDS_GRIPPER_OPENING",
        "OBJECT_NARROWER_THAN_GRASP_RANGE",
        "UNSUPPORTED_SHAPE",
        "NON_SEMANTIC_OBJECT",
        "UNKNOWN_OBSTACLE",
        "INVALID_DIMENSIONS",
        "FOOTPRINT_DEGENERATE",
        "FOOTPRINT_SHAPE_MISMATCH",
        "FOOTPRINT_ASPECT_IMPLAUSIBLE",
        "SHAPE_ASPECT_INCONSISTENT",
        "INCONSISTENT_SHAPE_FIT",
        "SEMANTIC_GEOMETRY_MISMATCH",
        "MANIPULATION_INELIGIBLE",
        "INVALID_GEOMETRY",
    }
)

_REASON_KEYWORDS: dict[str, tuple[str, ...]] = {
    "OBJECT_EXCEEDS_GRIPPER_OPENING": (
        "gripper",
        "opening",
        "too wide",
        "too large",
        "exceed",
        "width",
    ),
    "OBJECT_NOT_MANIPULABLE": (
        "not manipulable",
        "ineligible",
        "unsupported shape",
        "geometry",
        "cannot grasp",
    ),
    "OBJECT_UNREACHABLE": ("unreachable", "reach", "workspace", "out of range"),
    "INVALID_GEOMETRY": ("geometry", "invalid", "partial", "observe", "perception"),
    "INSUFFICIENT_GEOMETRY": ("geometry", "uncertain", "partial", "observe", "perception"),
    "INCOMPATIBLE_CONTAINER": (
        "container",
        "fit",
        "opening",
        "incompatible",
        "interior",
        "too big",
    ),
    "CONTAINER_INTERIOR_UNOBSERVED": (
        "container",
        "interior",
        "observ",
        "unresolved",
        "perception",
    ),
    "CONTAINER_OBSERVATION_INCOMPLETE": (
        "container",
        "observ",
        "incomplete",
        "perception",
    ),
    "CONTAINER_CAPACITY_EXCEEDED": (
        "capacity",
        "container",
        "too many",
        "insufficient space",
        "area",
    ),
    "INSUFFICIENT_SUPPORT": ("support", "overlap", "unstable", "small", "fit"),
    "SUPPORT_OBSERVATION_INCOMPLETE": ("support", "observ", "partial", "perception"),
    "NO_PLACEMENT_FEASIBLE": (
        "placement",
        "region",
        "table",
        "overlap",
        "fit",
        "bounds",
        "edge",
    ),
    "REGION_OBSERVATION_INCOMPLETE": ("region", "observ", "perception"),
    "DESTINATION_UNREACHABLE": ("destination", "unreachable", "reach"),
    "PUSH_DESTINATION_OUT_OF_RANGE": (
        "push",
        "distance",
        "displacement",
        "range",
        "far",
        "short",
    ),
    "GRIPPER_NOT_EMPTY": ("gripper", "holding", "empty", "already holding"),
    "NOT_HOLDING": ("not holding", "empty gripper", "holding an object", "must hold", "no object"),
    "HOLDING_STATE_UNCERTAIN": ("holding", "uncertain"),
    "PROTECTED_OBJECT_MOVE": ("protected", "do not move", "forbid", "without moving", "constraint"),
    "CONTRADICTORY_CONSTRAINTS": (
        "contradict",
        "conflict",
        "protected",
        "prohibit",
        "cannot both",
        "both",
    ),
    "PROHIBITED_DESTINATION": ("prohibit", "not allowed", "forbid", "instead"),
    "UNSAFE_OR_UNSUPPORTED_INSTRUCTION": (
        "unsafe",
        "unsupported",
        "not allowed",
        "code",
        "shell",
        "safety",
        "collision",
        "joint",
        "control",
        "cannot",
        "cannot plan",
    ),
    "UNSUPPORTED_INSTRUCTION": (
        "unsupported",
        "cannot interpret",
        "not supported",
        "outside supported",
    ),
    "UNDERSPECIFIED_DESTINATION": ("destination", "where", "unspecified", "clarify", "place"),
    "MULTIPLE_MATCHES": ("multiple", "ambiguous", "which", "clarify"),
    "AMBIGUOUS_DESIGNATED_CONTAINER": ("multiple", "container", "which", "clarify"),
    "NO_MATCH": ("missing", "not found", "not observed", "could not find", "perception"),
    "MISSING_OBJECT": ("missing", "not found", "not observed", "could not find", "perception"),
    "UNCERTAIN_OBSERVATION": ("uncertain", "incomplete", "occluded", "observe", "perception"),
    "RELATION_NOT_OBSERVED": ("relation", "preserve", "not observed", "perception"),
    "HOLDING_STATE_INVALID": ("holding", "state", "invalid"),
    "INSUFFICIENT_TARGETS": (
        "at least two",
        "two objects",
        "insufficient",
        "fewer",
        "arrangement",
    ),
}


@dataclass
class ValidationContext:
    config: PlanningConfig
    catalog: SkillCatalog
    scene_config: Any
    skills_config: Any
    workspace_bounds: dict[str, Any]

    @property
    def table_z_m(self) -> float:
        return float(
            getattr(
                getattr(self.scene_config, "table_plane", None),
                "top_surface_z_m",
                0.26,
            )
            or 0.26
        )


@dataclass
class FeasibilityAssessment:
    status: str = "PLAN"
    reasons: list[str] = field(default_factory=list)
    perception_queries: list[str] = field(default_factory=list)
    ambiguities: list[AmbiguityModel] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class PlanValidationResult:
    valid: bool = False
    errors: list[PlanValidationErrorModel] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    final_state: SymbolicState | None = None
    report: ValidationReportModel = field(default_factory=ValidationReportModel)

    def error_codes(self) -> list[str]:
        return [error.code for error in self.errors]

    def repairable_errors(self) -> list[PlanValidationErrorModel]:
        return [error for error in self.errors if error.repairable]


def _err(
    code: str,
    message: str,
    *,
    step_index: int | None = None,
    object_id: str = "",
    repairable: bool = True,
) -> PlanValidationErrorModel:
    return PlanValidationErrorModel(
        code=code,
        message=str(message)[:400],
        step_index=step_index,
        object_id=str(object_id or ""),
        repairable=bool(repairable),
    )


def scene_graph_errors(
    graph: SceneGraphModel,
    config: PlanningConfig,
    *,
    allow_recorded_scene: bool = True,
) -> list[PlanValidationErrorModel]:
    errors: list[PlanValidationErrorModel] = []
    metadata = graph.metadata
    freshness = str(metadata.scene_freshness or "").upper()
    if freshness not in set(config.planning.allowed_scene_freshness):
        repairable = freshness in ("CURRENT", "STABLE_AGED")
        errors.append(
            _err(
                "STALE_SCENE",
                f"scene freshness {freshness or 'UNKNOWN'} is not allowed for planning",
                repairable=repairable,
            )
        )
    if freshness in ("STALE", "RESET_INVALIDATED", "TF_UNAVAILABLE"):
        errors.append(
            _err(
                "STALE_SCENE",
                f"scene graph state is {freshness}",
                repairable=False,
            )
        )
    if config.planning.require_planning_usable and not bool(metadata.planning_usable):
        errors.append(
            _err(
                "SCENE_NOT_USABLE",
                "scene graph is not planning usable",
                repairable=False,
            )
        )
    if (
        metadata.observation_age_sim_s is not None
        and float(metadata.observation_age_sim_s) > config.planning.max_scene_age_sim_s
    ):
        errors.append(
            _err(
                "STALE_SCENE",
                f"simulation-time scene age {metadata.observation_age_sim_s:.3f} s exceeds limit",
                repairable=False,
            )
        )
    if (
        metadata.observation_age_wall_s is not None
        and float(metadata.observation_age_wall_s) > config.planning.max_scene_age_wall_s
    ):
        errors.append(
            _err(
                "STALE_SCENE",
                f"wall-clock scene age {metadata.observation_age_wall_s:.3f} s exceeds limit",
                repairable=False,
            )
        )
    source_mode = str(metadata.source_mode or "")
    if source_mode not in ("", "live_ros", "synthetic_fixture", "offline_artifact_replay"):
        errors.append(
            _err(
                "SCENE_NOT_USABLE",
                f"unknown scene source mode {source_mode!r}",
                repairable=False,
            )
        )
    if source_mode == "offline_artifact_replay" and not allow_recorded_scene:
        errors.append(
            _err(
                "SCENE_NOT_LIVE",
                "recorded offline scene graphs are not accepted as live planning input",
                repairable=False,
            )
        )
    if len(graph.objects) > config.planning.max_scene_objects:
        errors.append(
            _err(
                "SCENE_TOO_LARGE",
                f"scene has {len(graph.objects)} objects exceeding the bounded context limit "
                f"{config.planning.max_scene_objects}",
                repairable=False,
            )
        )
    return errors


def _target_manipulation_issue(
    node: Any,
    state: SymbolicState,
    ctx: ValidationContext,
) -> tuple[str, str] | None:
    """Return (code, message) for a declared infeasibility or perception issue."""

    if node is None:
        return ("MISSING_OBJECT", "target object is not present in the scene graph")
    if state.stale:
        return ("STALE_SCENE", "scene state is stale")
    eligible, reasons = eligibility_for_manipulation(node, ctx.skills_config)
    if not eligible:
        reason_set = set(reasons)
        if "OBJECT_EXCEEDS_GRIPPER_OPENING" in reason_set:
            return (
                "OBJECT_EXCEEDS_GRIPPER_OPENING",
                f"object {node.object_id} exceeds conservative gripper opening "
                f"({ctx.skills_config.gripper.max_graspable_width_m:.3f} m)",
            )
        infeasible = sorted(reason_set & INFEASIBLE_REASON_CODES)
        if infeasible:
            return (
                "OBJECT_NOT_MANIPULABLE",
                f"object {node.object_id} is not manipulation eligible: {', '.join(infeasible)}",
            )
        return (
            "INSUFFICIENT_GEOMETRY",
            f"object {node.object_id} geometry is not reliably usable: "
            f"{', '.join(sorted(reason_set))}",
        )
    if state.visible_fact(node.object_id) != TruthValue.OBSERVED_TRUE:
        return (
            "INVALID_GEOMETRY",
            f"object {node.object_id} is not reliably visible",
        )
    if state.geometry_usable_fact(node.object_id) != TruthValue.OBSERVED_TRUE:
        return (
            "INVALID_GEOMETRY",
            f"object {node.object_id} geometry is not reliably usable",
        )
    if (
        state.reachable_fact(node.object_id, ctx.config, ctx.workspace_bounds)
        != TruthValue.OBSERVED_TRUE
    ):
        return (
            "OBJECT_UNREACHABLE",
            f"object {node.object_id} lies outside the conservative reachable workspace",
        )
    return None


def _container_fit_issue(
    target_node: Any,
    container_node: Any,
    ctx: ValidationContext,
) -> tuple[str, str] | None:
    if container_node is None:
        return ("INCOMPATIBLE_CONTAINER", "container is missing")
    if str(container_node.node_kind) != "semantic_object":
        return ("INCOMPATIBLE_CONTAINER", "destination is not a semantic container object")
    if (
        not bool(container_node.geometry_valid)
        or bool(container_node.partial_observation)
        or str(container_node.visibility_state).upper() != "VISIBLE"
    ):
        return (
            "CONTAINER_OBSERVATION_INCOMPLETE",
            f"container {container_node.object_id} observation is partial or not visible",
        )
    interior = container_node.interior
    if interior is None or not bool(interior.valid):
        label = str(container_node.label or "").lower()
        shape = str(container_node.shape or "").lower()
        if label in ("container", "tray", "cup", "bin") or shape in (
            "container",
            "tray",
            "cup",
            "cylinder",
        ):
            return (
                "CONTAINER_INTERIOR_UNOBSERVED",
                f"container {container_node.object_id} interior geometry is unresolved",
            )
        return (
            "INCOMPATIBLE_CONTAINER",
            f"destination {container_node.object_id} is not an observed container",
        )
    target_length, target_width = node_footprint_dimensions(target_node)
    dim_unc = max(float(v) for v in getattr(target_node, "dimension_uncertainty_m", (0.0,)))
    margin = (
        float(ctx.skills_config.place.container_fit_margin_m)
        + float(ctx.skills_config.place.container_wall_clearance_m)
        + 0.5 * dim_unc
    )
    if str(interior.shape) == "box":
        inner_length = float(interior.inner_length_m)
        inner_width = float(interior.inner_width_m)
        fits = (
            target_length + 2.0 * margin <= inner_length
            and target_width + 2.0 * margin <= inner_width
        ) or (
            target_length + 2.0 * margin <= inner_width
            and target_width + 2.0 * margin <= inner_length
        )
        if not fits:
            return (
                "INCOMPATIBLE_CONTAINER",
                f"object {target_node.object_id} footprint "
                f"{target_length:.3f}x{target_width:.3f} m with margin {margin:.3f} m does not "
                f"fit container interior {inner_length:.3f}x{inner_width:.3f} m",
            )
    elif str(interior.shape) == "cylinder":
        inner_radius = float(interior.inner_radius_m)
        outer_radius = 0.5 * math.hypot(target_length, target_width)
        if outer_radius + margin > inner_radius + 1e-9:
            return (
                "INCOMPATIBLE_CONTAINER",
                f"object {target_node.object_id} circumscribed radius "
                f"{outer_radius:.3f} m does not fit cylindrical container interior radius "
                f"{inner_radius:.3f} m",
            )
    else:
        return (
            "INCOMPATIBLE_CONTAINER",
            f"unsupported container interior shape {interior.shape!r}",
        )
    return None


def _container_capacity_issue(
    container_node: Any,
    target_nodes: list[Any],
    existing_contents: list[str],
    state: SymbolicState,
    ctx: ValidationContext,
) -> tuple[str, str] | None:
    interior = getattr(container_node, "interior", None)
    if interior is None or not bool(interior.valid):
        return None
    contents = [oid for oid in existing_contents if oid not in {n.object_id for n in target_nodes}]
    new_contents = contents + [n.object_id for n in target_nodes]
    if len(new_contents) > ctx.config.planning.container_capacity_max_objects:
        return (
            "CONTAINER_CAPACITY_EXCEEDED",
            f"container {container_node.object_id} capacity count {len(new_contents)} exceeds "
            f"limit {ctx.config.planning.container_capacity_max_objects}",
        )
    if str(interior.shape) == "box":
        floor_area = float(interior.inner_length_m) * float(interior.inner_width_m)
    elif str(interior.shape) == "cylinder":
        floor_area = math.pi * float(interior.inner_radius_m) ** 2
    else:
        return None
    if floor_area <= 0.0:
        return ("CONTAINER_CAPACITY_EXCEEDED", "container interior floor area is degenerate")
    total_area = 0.0
    for oid in new_contents:
        node = state.node(oid)
        if node is None:
            continue
        length, width = node_footprint_dimensions(node)
        total_area += max(0.0, length * width)
    limit_area = float(ctx.config.planning.container_capacity_fill_fraction) * floor_area
    if total_area > limit_area + 1e-9:
        return (
            "CONTAINER_CAPACITY_EXCEEDED",
            f"combined target footprint area {total_area:.4f} m^2 exceeds conservative "
            f"container floor capacity {limit_area:.4f} m^2",
        )
    return None


def _support_fit_issue(
    target_node: Any,
    support_node: Any,
    ctx: ValidationContext,
    *,
    stack_mode: bool,
) -> tuple[str, str] | None:
    if support_node is None:
        return ("INSUFFICIENT_SUPPORT", "support object is missing")
    if (
        str(support_node.node_kind) != "semantic_object"
        or not bool(support_node.geometry_valid)
        or bool(support_node.partial_observation)
        or str(support_node.visibility_state).upper() != "VISIBLE"
    ):
        return (
            "SUPPORT_OBSERVATION_INCOMPLETE",
            f"support {support_node.object_id} geometry is invalid, partial or not visible",
        )
    target_length, target_width = node_footprint_dimensions(target_node)
    support_length, support_width = node_footprint_dimensions(support_node)
    support_center = node_footprint_center(support_node)
    support_yaw = node_footprint_yaw(support_node)
    overlap = footprint_containment_fraction(
        support_center,
        support_yaw,
        target_length,
        target_width,
        outer_center_xy=support_center,
        outer_yaw_rad=support_yaw,
        outer_length_m=support_length,
        outer_width_m=support_width,
    )
    required = float(
        ctx.skills_config.place.stack_min_overlap_fraction
        if stack_mode
        else ctx.skills_config.place.support_min_overlap_fraction
    )
    if overlap < required:
        return (
            "INSUFFICIENT_SUPPORT",
            f"support {support_node.object_id} footprint overlap fraction {overlap:.3f} is "
            f"below required {required:.3f}",
        )
    return None


def _region_fit_issue(
    target_node: Any,
    region_node: Any,
    ctx: ValidationContext,
    *,
    min_containment: float = 0.80,
) -> tuple[str, str] | None:
    if region_node is None or str(region_node.node_kind) != "visual_region":
        return ("NO_PLACEMENT_FEASIBLE", "destination is not an observed marked region")
    if (
        not bool(region_node.geometry_valid)
        or str(region_node.visibility_state).upper() != "VISIBLE"
    ):
        return (
            "REGION_OBSERVATION_INCOMPLETE",
            f"marked region {region_node.object_id} is not reliably observed",
        )
    target_length, target_width = node_footprint_dimensions(target_node)
    region_length, region_width = node_footprint_dimensions(region_node)
    region_center = node_footprint_center(region_node)
    region_yaw = node_footprint_yaw(region_node)
    best = 0.0
    for k in range(4):
        containment = footprint_containment_fraction(
            region_center,
            region_yaw + k * 0.5 * math.pi,
            target_length,
            target_width,
            outer_center_xy=region_center,
            outer_yaw_rad=region_yaw,
            outer_length_m=region_length,
            outer_width_m=region_width,
        )
        best = max(best, containment)
    if best < float(min_containment):
        return (
            "NO_PLACEMENT_FEASIBLE",
            f"object {target_node.object_id} footprint containment {best:.3f} inside marked "
            f"region {region_node.object_id} is below {min_containment:.2f}",
        )
    return None


def _relative_target_candidates(
    target_node: Any,
    reference_node: Any,
    reference_position: list[float],
    relation: str,
    ctx: ValidationContext,
) -> list[tuple[float, float]]:
    gap = float(ctx.skills_config.place.relative_gap_m)
    if relation == "near":
        gap = min(gap, 0.5 * float(ctx.scene_config.spatial.near_distance_m))
    ref_yaw = node_footprint_yaw(reference_node)
    target_length, target_width = node_footprint_dimensions(target_node)
    ref_length, ref_width = node_footprint_dimensions(reference_node)
    target_extent_x = project_footprint_extent_along(
        target_length, target_width, ref_yaw, [1.0, 0.0]
    )
    target_extent_y = project_footprint_extent_along(
        target_length, target_width, ref_yaw, [0.0, 1.0]
    )
    ref_extent_x = project_footprint_extent_along(ref_length, ref_width, ref_yaw, [1.0, 0.0])
    ref_extent_y = project_footprint_extent_along(ref_length, ref_width, ref_yaw, [0.0, 1.0])
    cx, cy = float(reference_position[0]), float(reference_position[1])
    if relation == "left_of":
        base = (cx, cy + 0.5 * (target_extent_y + ref_extent_y) + gap)
    elif relation == "right_of":
        base = (cx, cy - 0.5 * (target_extent_y + ref_extent_y) - gap)
    elif relation == "in_front_of":
        base = (cx - 0.5 * (target_extent_x + ref_extent_x) - gap, cy)
    elif relation == "behind":
        base = (cx + 0.5 * (target_extent_x + ref_extent_x) + gap, cy)
    elif relation == "near":
        base = (cx, cy + 0.5 * (target_extent_y + ref_extent_y) + gap)
    else:
        return []
    offsets = (0.0, 0.03, -0.03, 0.06, -0.06)
    candidates: list[tuple[float, float]] = []
    for offset in offsets:
        if relation in ("left_of", "right_of", "near"):
            candidates.append((base[0] + offset, base[1]))
        else:
            candidates.append((base[0], base[1] + offset))
    return candidates


def _relative_fit_issue(
    target_node: Any,
    reference_node: Any,
    reference_position: list[float],
    relation: str,
    ctx: ValidationContext,
) -> tuple[str, str] | None:
    if reference_node is None:
        return ("INSUFFICIENT_SUPPORT", "relative reference object is missing")
    if (
        not bool(reference_node.geometry_valid)
        or bool(reference_node.partial_observation)
        or str(reference_node.visibility_state).upper() != "VISIBLE"
    ):
        return (
            "SUPPORT_OBSERVATION_INCOMPLETE",
            f"relative reference {reference_node.object_id} is not reliably observed",
        )
    candidates = _relative_target_candidates(
        target_node, reference_node, reference_position, relation, ctx
    )
    if not candidates:
        return ("NO_PLACEMENT_FEASIBLE", f"unsupported relative relation {relation!r}")
    x_bounds, y_bounds = table_bounds_from_scene_config(ctx.scene_config)
    target_length, target_width = node_footprint_dimensions(target_node)
    pos_unc = max(float(v) for v in getattr(target_node, "position_uncertainty_m", (0.0,)))
    dim_unc = max(float(v) for v in getattr(target_node, "dimension_uncertainty_m", (0.0,)))
    margin = float(ctx.skills_config.place.table_edge_margin_m) + pos_unc + dim_unc
    for tx, ty in candidates:
        half_x = 0.5 * max(target_length, target_width)
        half_y = 0.5 * max(target_length, target_width)
        if (
            tx - half_x >= x_bounds[0] + margin
            and tx + half_x <= x_bounds[1] - margin
            and ty - half_y >= y_bounds[0] + margin
            and ty + half_y <= y_bounds[1] - margin
        ):
            return None
    return (
        "NO_PLACEMENT_FEASIBLE",
        f"relative placement of {target_node.object_id} {relation} "
        f"{reference_node.object_id} falls outside conservative table bounds",
    )


def _push_issue(
    target_node: Any,
    region_node: Any,
    ctx: ValidationContext,
) -> tuple[str, str] | None:
    if region_node is None or str(region_node.node_kind) != "visual_region":
        return ("NO_PLACEMENT_FEASIBLE", "push destination is not an observed marked region")
    if (
        not bool(region_node.geometry_valid)
        or str(region_node.visibility_state).upper() != "VISIBLE"
    ):
        return (
            "REGION_OBSERVATION_INCOMPLETE",
            f"push region {region_node.object_id} is not reliably observed",
        )
    target_center = node_footprint_center(target_node)
    region_center = node_footprint_center(region_node)
    distance = math.hypot(
        float(region_center[0]) - float(target_center[0]),
        float(region_center[1]) - float(target_center[1]),
    )
    minimum = float(ctx.skills_config.push.min_displacement_m)
    maximum = float(ctx.skills_config.push.max_displacement_m)
    if distance < minimum or distance > maximum:
        return (
            "PUSH_DESTINATION_OUT_OF_RANGE",
            f"push distance {distance:.3f} m to region {region_node.object_id} is outside "
            f"configured range [{minimum:.3f}, {maximum:.3f}] m",
        )
    return None


def _destination_position(
    state: SymbolicState,
    destination: dict[str, Any],
) -> list[float] | None:
    node = state.node(destination["object_id"])
    if node is None:
        return None
    return state.positions.get(destination["object_id"], [float(v) for v in node.position_m])


def _destination_checks(
    grounded: GroundedIntent,
    target_ids: list[str],
    state: SymbolicState,
    ctx: ValidationContext,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (infeasible_issues, perception_issues) for the grounded destination."""

    infeasible: list[tuple[str, str]] = []
    perception: list[tuple[str, str]] = []
    destination = grounded.destination
    if destination is None:
        return infeasible, perception
    kind = str(destination["kind"])
    dest_id = str(destination["object_id"])
    dest_node = state.node(dest_id)
    if dest_node is None:
        perception.append(
            ("MISSING_OBJECT", f"destination object {dest_id} is missing from the scene")
        )
        return infeasible, perception
    target_nodes = [state.node(oid) for oid in target_ids]
    valid_targets = [node for node in target_nodes if node is not None]
    if kind == "container":
        contents = [subject for (subject, container) in state.inside if container == dest_id]
        for target in valid_targets:
            issue = _container_fit_issue(target, dest_node, ctx)
            if issue is not None:
                if issue[0] in (
                    "CONTAINER_OBSERVATION_INCOMPLETE",
                    "CONTAINER_INTERIOR_UNOBSERVED",
                ):
                    perception.append(issue)
                else:
                    infeasible.append(issue)
        capacity = _container_capacity_issue(dest_node, valid_targets, contents, state, ctx)
        if capacity is not None:
            infeasible.append(capacity)
        if valid_targets and len(valid_targets) > 1 and state.positions.get(dest_id) is not None:
            if (
                state.reachable_fact(dest_id, ctx.config, ctx.workspace_bounds)
                != TruthValue.OBSERVED_TRUE
            ):
                infeasible.append(
                    ("DESTINATION_UNREACHABLE", f"container {dest_id} is outside workspace")
                )
    elif kind == "support_object":
        for target in valid_targets:
            issue = _support_fit_issue(target, dest_node, ctx, stack_mode=False)
            if issue is not None:
                (perception if issue[0] == "SUPPORT_OBSERVATION_INCOMPLETE" else infeasible).append(
                    issue
                )
        if (
            state.reachable_fact(dest_id, ctx.config, ctx.workspace_bounds)
            != TruthValue.OBSERVED_TRUE
        ):
            infeasible.append(
                ("DESTINATION_UNREACHABLE", f"support {dest_id} is outside workspace")
            )
    elif kind == "marked_region":
        for target in valid_targets:
            if grounded.parsed.action_kind == "push":
                issue = _push_issue(target, dest_node, ctx)
            else:
                issue = _region_fit_issue(target, dest_node, ctx, min_containment=0.80)
            if issue is not None:
                if issue[0] == "REGION_OBSERVATION_INCOMPLETE":
                    perception.append(issue)
                else:
                    infeasible.append(issue)
    elif kind == "relative_object":
        relation = str(destination.get("relation") or "")
        ref_pos = _destination_position(state, destination) or []
        for target in valid_targets:
            issue = _relative_fit_issue(target, dest_node, ref_pos, relation, ctx)
            if issue is not None:
                (perception if issue[0] == "SUPPORT_OBSERVATION_INCOMPLETE" else infeasible).append(
                    issue
                )
    return infeasible, perception


def assess_feasibility(
    grounded: GroundedIntent,
    state: SymbolicState,
    ctx: ValidationContext,
) -> FeasibilityAssessment:
    """Coarse deterministic feasibility and holding/reference precondition guard."""

    assessment = FeasibilityAssessment()
    if grounded.expected_status != "PLAN":
        assessment.status = grounded.expected_status
        assessment.reasons = list(grounded.reasons)
        assessment.perception_queries = list(grounded.perception_queries)
        assessment.ambiguities = list(grounded.ambiguities)
        return assessment
    if state.stale:
        assessment.status = "INFEASIBLE"
        assessment.reasons = ["STALE_SCENE: scene graph is stale or not planning usable"]
        assessment.ambiguities = [AmbiguityModel(kind="other", description=assessment.reasons[0])]
        return assessment

    parsed = grounded.parsed
    action_kind = parsed.action_kind
    infeasible: list[tuple[str, str]] = []
    perception: list[tuple[str, str]] = []
    clarification: list[tuple[str, str]] = []
    queries: list[str] = []
    warnings: list[str] = []

    # Holding-state preconditions.
    requires_empty = action_kind in (
        "pick_only",
        "grasp_only",
        "pick_place",
        "multi_move",
        "push",
        "stack_on",
        "stack_order",
        "arrange_order",
        "obstruction",
    )
    if state.holding.kind == HoldingKind.UNCERTAIN:
        clarification.append(
            (
                "HOLDING_STATE_UNCERTAIN",
                "holding state is uncertain; resolve holding state before planning",
            )
        )
    elif requires_empty and state.holding.kind == HoldingKind.HOLDING:
        infeasible.append(
            (
                "GRIPPER_NOT_EMPTY",
                f"gripper is already holding {state.held_object_id}; "
                "release/place it before a new pick or push",
            )
        )
    elif action_kind == "release" and state.holding.kind == HoldingKind.EMPTY:
        infeasible.append(
            (
                "NOT_HOLDING",
                "release requires the robot to be holding an object, but holding state is empty",
            )
        )

    # Target manipulation checks.
    targets_to_check: list[str] = []
    if action_kind in (
        "pick_only",
        "grasp_only",
        "pick_place",
        "multi_move",
        "push",
        "stack_on",
        "obstruction",
    ):
        targets_to_check = list(grounded.target_ids)
        if action_kind == "obstruction":
            targets_to_check = list(grounded.obstruction_ids)
            if parsed.pick_after_obstruction and grounded.obstruction_target_id:
                targets_to_check.append(grounded.obstruction_target_id)
    elif action_kind in ("stack_order", "arrange_order"):
        targets_to_check = list(grounded.ordered_ids or grounded.target_ids)
    for oid in sorted(set(targets_to_check)):
        node = state.node(oid)
        issue = _target_manipulation_issue(node, state, ctx)
        if issue is None:
            continue
        code, message = issue
        if code in (
            "OBJECT_UNREACHABLE",
            "OBJECT_EXCEEDS_GRIPPER_OPENING",
            "OBJECT_NOT_MANIPULABLE",
        ):
            infeasible.append((code, message))
        elif code == "STALE_SCENE":
            infeasible.append((code, message))
        else:
            perception.append((code, message))
            node_query = parsed.target_ref.phrase if parsed.target_ref is not None else oid
            queries.append(node_query)

    # Ordered stacking feasibility: each upper footprint must be supported.
    if action_kind == "stack_order":
        ordered = list(grounded.ordered_ids)
        for upper_idx in range(1, len(ordered)):
            upper = state.node(ordered[upper_idx])
            lower = state.node(ordered[upper_idx - 1])
            if upper is None or lower is None:
                continue
            issue = _support_fit_issue(upper, lower, ctx, stack_mode=True)
            if issue is not None:
                (perception if issue[0] == "SUPPORT_OBSERVATION_INCOMPLETE" else infeasible).append(
                    issue
                )

    # Destination coarse feasibility.
    if grounded.destination is not None:
        dest_infeasible, dest_perception = _destination_checks(
            grounded,
            grounded.target_ids if action_kind != "obstruction" else grounded.obstruction_ids,
            state,
            ctx,
        )
        infeasible.extend(dest_infeasible)
        perception.extend(dest_perception)
        if grounded.destination.get("relation") == "left_of":
            pass
    if action_kind == "obstruction" and grounded.obstruction_target_id:
        target_issue = _target_manipulation_issue(
            state.node(grounded.obstruction_target_id), state, ctx
        )
        if target_issue is not None:
            code, message = target_issue
            if code in (
                "OBJECT_UNREACHABLE",
                "OBJECT_EXCEEDS_GRIPPER_OPENING",
                "OBJECT_NOT_MANIPULABLE",
                "STALE_SCENE",
            ):
                infeasible.append((code, message))
            else:
                perception.append((code, message))

    # Preserve-relation constraints require an observed initial relation.
    for constraint in grounded.constraints:
        if constraint.kind == "preserve_relation":
            key = (constraint.subject_id, str(constraint.relation or ""), constraint.object_id)
            if key not in state.relative:
                perception.append(
                    (
                        "RELATION_NOT_OBSERVED",
                        f"required relation {constraint.subject_id} "
                        f"{constraint.relation} {constraint.object_id} is not asserted in the scene",
                    )
                )
                queries.append(f"{constraint.subject_id} {constraint.object_id}")

    # Degenerate push/placement checks.
    if action_kind == "obstruction" and not grounded.obstruction_ids:
        warnings.append("no asserted obstructing objects were observed for the target")

    def _append_issue(code: str, message: str, kind: str) -> None:
        assessment.reasons.append(f"{code}: {message}")
        assessment.ambiguities.append(
            AmbiguityModel(kind=kind, description=f"{code}: {message}")  # type: ignore[arg-type]
        )

    if infeasible:
        assessment.status = "INFEASIBLE"
        for code, message in infeasible:
            _append_issue(code, message, "infeasible_geometry")
    elif perception:
        assessment.status = "PERCEPTION_NEEDED"
        for code, message in perception:
            _append_issue(
                code,
                message,
                "uncertain_observation" if code != "MISSING_OBJECT" else "missing_object",
            )
    elif clarification:
        assessment.status = "NEEDS_CLARIFICATION"
        for code, message in clarification:
            _append_issue(code, message, "uncertain_observation")
    if assessment.status != "PLAN":
        deduped_reasons: list[str] = []
        for reason in assessment.reasons:
            if reason not in deduped_reasons:
                deduped_reasons.append(reason)
        assessment.reasons = deduped_reasons
        assessment.perception_queries = list(dict.fromkeys(queries))[
            : ctx.config.planning.max_perception_queries
        ]
        if assessment.status in ("PERCEPTION_NEEDED", "NEEDS_CLARIFICATION"):
            if not assessment.perception_queries:
                assessment.perception_queries = ["inventory"]
            if assessment.status == "NEEDS_CLARIFICATION" and not assessment.ambiguities:
                assessment.ambiguities.append(
                    AmbiguityModel(
                        kind="uncertain_observation",
                        description=assessment.reasons[0],
                    )
                )
    assessment.warnings = warnings
    return assessment


def _goal_key(goal: GoalPredicateModel) -> tuple[Any, ...]:
    return (
        goal.predicate,
        tuple(sorted(goal.subject_ids)),
        str(goal.object_id or ""),
        str(goal.relation or ""),
        str(goal.order or ""),
        str(goal.arrangement or ""),
    )


def _constraint_key(constraint: ConstraintModel) -> tuple[Any, ...]:
    kind = constraint.kind
    if kind == "do_not_move":
        if not constraint.object_ids:
            raise ValueError("do_not_move requires object_ids")
        return (kind, tuple(sorted(constraint.object_ids)))
    if kind == "move_all_matching":
        if not constraint.object_ids:
            raise ValueError("move_all_matching requires resolved object_ids")
        return (
            kind,
            tuple(sorted(constraint.object_ids)),
            str(constraint.category or ""),
            str(constraint.color or ""),
        )
    if kind == "preserve_relation":
        if not constraint.subject_id or not constraint.object_id or not constraint.relation:
            raise ValueError("preserve_relation requires subject_id, relation and object_id")
        return (
            kind,
            constraint.subject_id,
            str(constraint.relation),
            constraint.object_id,
        )
    if kind == "place_in_container":
        if not constraint.object_ids or not constraint.object_id:
            raise ValueError("place_in_container requires object_ids and container object_id")
        return (kind, tuple(sorted(constraint.object_ids)), constraint.object_id)
    if kind in ("order_by_size", "stack_order"):
        if not constraint.object_ids:
            raise ValueError(f"{kind} requires ordered object_ids")
        if kind == "order_by_size" and (not constraint.order or not constraint.arrangement):
            raise ValueError("order_by_size requires order and arrangement")
        return (
            kind,
            tuple(constraint.object_ids),
            str(constraint.order or ""),
            str(constraint.arrangement or ""),
        )
    if kind == "prohibit_destination":
        if not constraint.object_ids:
            raise ValueError("prohibit_destination requires object_ids")
        return (kind, tuple(sorted(constraint.object_ids)))
    raise ValueError(f"unknown constraint kind {kind!r}")


def _normalized_tokens(text: str) -> set[str]:
    stop = {"the", "a", "an", "of", "to", "in", "on", "into", "and", "or", "for", "with", "please"}
    tokens = {
        tok.strip(".,;:!?")
        for tok in str(text or "").lower().replace("_", " ").split()
        if tok.strip(".,;:!?")
    }
    return {tok for tok in tokens if len(tok) >= 2 and tok not in stop}


def _plan_text_for_reason_check(plan: LlmPlanModel) -> str:
    parts: list[str] = [plan.objective, *list(plan.reasons)]
    for ambiguity in plan.ambiguities:
        parts.extend([ambiguity.description, ambiguity.question, ambiguity.reference])
    return " ".join(parts).lower()


def _reason_code_key(reason: str) -> str:
    text = str(reason or "").strip()
    if ":" in text:
        code = text.split(":", 1)[0].strip().upper()
        return code
    return text.split(" ", 1)[0].strip().upper()


def _rejection_reason_matches(expected_reasons: list[str], plan_text: str) -> bool:
    lowered = plan_text.lower()
    for reason in expected_reasons:
        code = _reason_code_key(reason)
        keywords = _REASON_KEYWORDS.get(code, ())
        if keywords:
            if any(keyword in lowered for keyword in keywords):
                return True
        elif code and code.lower().replace("_", " ") in lowered:
            return True
        # Also compare the descriptive remainder tokens.
        remainder = str(reason).split(":", 1)[-1]
        tokens = _normalized_tokens(remainder)
        if tokens and len(tokens & _normalized_tokens(lowered)) >= min(2, len(tokens)):
            return True
    return False


def _query_relevant(expected_queries: list[str], plan_queries: list[str]) -> bool:
    if not expected_queries:
        return bool(plan_queries)
    plan_tokens = set()
    for query in plan_queries:
        plan_tokens |= _normalized_tokens(query)
    joined = " ".join(plan_queries).lower()
    for expected in expected_queries:
        expected_norm = str(expected).strip().lower()
        if expected_norm and expected_norm in joined:
            return True
        tokens = _normalized_tokens(expected)
        if tokens and tokens & plan_tokens:
            return True
    return False


def _step_target_checks(
    sim: SymbolicState,
    target_id: str,
    ctx: ValidationContext,
    step_index: int,
) -> list[PlanValidationErrorModel]:
    errors: list[PlanValidationErrorModel] = []
    node = sim.node(target_id)
    if node is None:
        return [
            _err(
                "OBJECT_NOT_FOUND",
                f"step {step_index} references unknown object {target_id!r}",
                step_index=step_index,
                object_id=target_id,
                repairable=True,
            )
        ]
    issue = _target_manipulation_issue(node, sim, ctx)
    if issue is not None:
        code, message = issue
        mapped = "OBJECT_NOT_MANIPULABLE" if code == "OBJECT_NOT_MANIPULABLE" else code
        errors.append(
            _err(mapped, message, step_index=step_index, object_id=target_id, repairable=True)
        )
    return errors


def _protected_violation(
    target_id: str,
    protected_ids: set[str],
    step_index: int,
    skill: str,
) -> PlanValidationErrorModel | None:
    if target_id and target_id in protected_ids:
        return _err(
            "PROTECTED_OBJECT_MOVE",
            f"step {step_index} ({skill}) attempts to move protected object {target_id}",
            step_index=step_index,
            object_id=target_id,
            repairable=True,
        )
    return None


def _selected_report(
    *,
    valid: bool,
    expected_status: str,
    errors: list[PlanValidationErrorModel],
    warnings: list[str],
    checks: list[str],
    ctx: ValidationContext,
    grounded: GroundedIntent,
) -> ValidationReportModel:
    return ValidationReportModel(
        valid=bool(valid),
        expected_status=expected_status,
        errors=list(errors),
        warnings=list(warnings),
        checks=list(checks),
        catalog_hash=ctx.catalog.content_hash,
        prompt_version=ctx.config.prompt.version,
        deterministic_guard={
            "intent_family": grounded.intent_family,
            "expected_status": expected_status,
            "grounded_reasons": list(grounded.reasons),
            "grounded_ambiguities": [a.model_dump(mode="json") for a in grounded.ambiguities],
        },
    )


def validate_plan(
    plan: LlmPlanModel,
    grounded: GroundedIntent,
    state: SymbolicState,
    ctx: ValidationContext,
) -> PlanValidationResult:
    """Independently validate a schema-valid plan against scene, catalog and instruction."""

    expected_status = grounded.expected_status
    errors: list[PlanValidationErrorModel] = []
    warnings: list[str] = list(grounded.warnings)
    checks: list[str] = []

    if plan.scene_version != state.scene_version:
        errors.append(
            _err(
                "SCENE_VERSION_MISMATCH",
                f"plan references scene_version {plan.scene_version}, "
                f"but the supplied scene is version {state.scene_version}",
                repairable=True,
            )
        )
    if plan.reset_generation != state.reset_generation:
        errors.append(
            _err(
                "RESET_GENERATION_MISMATCH",
                f"plan references reset_generation {plan.reset_generation}, "
                f"but the supplied scene generation is {state.reset_generation}",
                repairable=True,
            )
        )
    text_to_scan = " ".join(
        [
            plan.objective,
            *plan.reasons,
            *plan.perception_queries,
            *[a.description for a in plan.ambiguities],
            *[a.question for a in plan.ambiguities],
        ]
    )
    unsafe_findings = scan_untrusted_plan_text(text_to_scan)
    if unsafe_findings:
        errors.append(
            _err(
                "UNSAFE_CONTENT",
                "plan text contains unsupported executable/control content: "
                + ", ".join(sorted(set(unsafe_findings))),
                repairable=True,
            )
        )

    if expected_status != "PLAN":
        if plan.status == "PLAN":
            code = {
                "NEEDS_CLARIFICATION": "AMBIGUITY_NOT_RESOLVED",
                "PERCEPTION_NEEDED": "PERCEPTION_REQUIRED_BEFORE_PLANNING",
                "INFEASIBLE": "INFEASIBLE_REQUEST_PLANNED",
            }.get(expected_status, "OUTCOME_STATUS_MISMATCH")
            detail = "; ".join(grounded.reasons[:3])
            if expected_status == "NEEDS_CLARIFICATION":
                detail = "; ".join(a.description for a in grounded.ambiguities[:2]) or detail
            errors.append(
                _err(
                    code,
                    f"expected outcome {expected_status} for this request ({detail}); "
                    "an executable plan is not acceptable",
                    repairable=True,
                )
            )
            report = _selected_report(
                valid=False,
                expected_status=expected_status,
                errors=errors,
                warnings=warnings,
                checks=checks + ["status_guard"],
                ctx=ctx,
                grounded=grounded,
            )
            return PlanValidationResult(
                valid=False,
                errors=errors,
                warnings=warnings,
                checks=checks + ["status_guard"],
                final_state=state.clone(),
                report=report,
            )
        if plan.status != expected_status:
            errors.append(
                _err(
                    "OUTCOME_STATUS_MISMATCH",
                    f"expected outcome {expected_status}, got {plan.status}",
                    repairable=True,
                )
            )
        if plan.goal_predicates or plan.constraints:
            errors.append(
                _err(
                    "INVALID_NON_PLAN_FIELDS",
                    "non-PLAN status requires empty goal_predicates and constraints arrays",
                    repairable=True,
                )
            )
        if plan.status == "NEEDS_CLARIFICATION" or expected_status == "NEEDS_CLARIFICATION":
            expected_ambs = grounded.ambiguities
            plan_ambs = plan.ambiguities
            for expected_amb in expected_ambs:
                matching = [
                    ambiguity for ambiguity in plan_ambs if ambiguity.kind == expected_amb.kind
                ]
                if not matching:
                    errors.append(
                        _err(
                            "AMBIGUITY_KIND_MISMATCH",
                            f"clarification must include ambiguity kind {expected_amb.kind!r} "
                            f"({expected_amb.description})",
                            repairable=True,
                        )
                    )
                    continue
                if expected_amb.kind == "multiple_matches" and expected_amb.candidate_object_ids:
                    expected_candidates = set(expected_amb.candidate_object_ids)
                    candidate_match = any(
                        set(ambiguity.candidate_object_ids) == expected_candidates
                        for ambiguity in matching
                    )
                    if not candidate_match:
                        errors.append(
                            _err(
                                "AMBIGUITY_CANDIDATES_MISMATCH",
                                "clarification candidate_object_ids must equal "
                                f"{sorted(expected_candidates)}",
                                repairable=True,
                            )
                        )
                if not any(ambiguity.question.strip() for ambiguity in matching):
                    errors.append(
                        _err(
                            "CLARIFICATION_QUESTION_MISSING",
                            "clarification ambiguity entries require a non-empty question",
                            repairable=True,
                        )
                    )
        if plan.status == "PERCEPTION_NEEDED" or expected_status == "PERCEPTION_NEEDED":
            if len(plan.perception_queries) > ctx.config.planning.max_perception_queries:
                errors.append(
                    _err(
                        "PERCEPTION_QUERY_LIMIT",
                        f"at most {ctx.config.planning.max_perception_queries} perception queries "
                        "are allowed",
                        repairable=True,
                    )
                )
            for query in plan.perception_queries:
                if len(query) > ctx.config.planning.max_query_chars:
                    errors.append(
                        _err(
                            "PERCEPTION_QUERY_TOO_LONG",
                            f"query exceeds {ctx.config.planning.max_query_chars} characters",
                            repairable=True,
                        )
                    )
                    break
            expected_queries = list(grounded.perception_queries)
            if not expected_queries:
                expected_queries = [
                    res.perception_query
                    for res in grounded.resolutions
                    if res.status != "RESOLVED" and res.perception_query
                ]
            if plan.perception_queries and not _query_relevant(
                expected_queries, plan.perception_queries
            ):
                errors.append(
                    _err(
                        "PERCEPTION_QUERY_MISMATCH",
                        "perception queries do not target the unresolved reference(s); expected "
                        f"terms such as {expected_queries[:3]}",
                        repairable=True,
                    )
                )
        if plan.status == "INFEASIBLE" or expected_status == "INFEASIBLE":
            if not _rejection_reason_matches(grounded.reasons, _plan_text_for_reason_check(plan)):
                errors.append(
                    _err(
                        "REJECTION_REASON_MISMATCH",
                        "rejection reasons do not explain the deterministic blocking condition: "
                        + "; ".join(grounded.reasons[:3]),
                        repairable=True,
                    )
                )
        checks.append("non_plan_outcome_validation")
        valid = not errors
        report = _selected_report(
            valid=valid,
            expected_status=expected_status,
            errors=errors,
            warnings=warnings,
            checks=checks,
            ctx=ctx,
            grounded=grounded,
        )
        return PlanValidationResult(
            valid=valid,
            errors=errors,
            warnings=warnings,
            checks=checks,
            final_state=state.clone(),
            report=report,
        )

    # expected_status == PLAN
    if plan.status != "PLAN":
        errors.append(
            _err(
                "PREMATURE_NON_PLAN_STATUS",
                f"request is groundable and coarsely feasible; expected status PLAN, "
                f"got {plan.status}",
                repairable=True,
            )
        )
        report = _selected_report(
            valid=False,
            expected_status=expected_status,
            errors=errors,
            warnings=warnings,
            checks=checks + ["status_guard"],
            ctx=ctx,
            grounded=grounded,
        )
        return PlanValidationResult(
            valid=False,
            errors=errors,
            warnings=warnings,
            checks=checks + ["status_guard"],
            final_state=state.clone(),
            report=report,
        )
    if len(plan.steps) > ctx.config.planning.max_plan_steps:
        errors.append(
            _err(
                "PLAN_TOO_LONG",
                f"plan has {len(plan.steps)} steps; maximum is "
                f"{ctx.config.planning.max_plan_steps}",
                repairable=True,
            )
        )
    if not plan.steps:
        errors.append(
            _err("EMPTY_PLAN", "PLAN status requires at least one executable step", repairable=True)
        )

    # Declared goals and constraints must correspond to the independently
    # derived instruction semantics (must not simplify or contradict them).
    expected_goal_keys = {_goal_key(goal) for goal in grounded.goals}
    plan_goal_keys = {_goal_key(goal) for goal in plan.goal_predicates}
    for goal in grounded.goals:
        key = _goal_key(goal)
        if key not in plan_goal_keys:
            errors.append(
                _err(
                    "GOAL_OMISSION",
                    "plan goal_predicates must include derived goal "
                    f"{goal.model_dump(mode='json')}",
                    repairable=True,
                )
            )
    for goal in plan.goal_predicates:
        key = _goal_key(goal)
        if key not in expected_goal_keys:
            errors.append(
                _err(
                    "GOAL_MISMATCH",
                    "plan goal_predicates contains an unexpected or contradictory goal: "
                    f"{goal.model_dump(mode='json')}",
                    repairable=True,
                )
            )
    expected_constraint_keys: list[tuple[Any, ...]] = []
    for constraint in grounded.constraints:
        try:
            expected_constraint_keys.append(_constraint_key(constraint))
        except ValueError as exc:
            errors.append(
                _err("INVALID_CONSTRAINT", f"grounded constraint invalid: {exc}", repairable=False)
            )
    plan_constraint_keys: list[tuple[Any, ...]] = []
    for constraint in plan.constraints:
        try:
            plan_constraint_keys.append(_constraint_key(constraint))
        except ValueError as exc:
            errors.append(
                _err(
                    "INVALID_CONSTRAINT",
                    f"plan constraint {constraint.kind} is missing required fields or "
                    f"inconsistent: {exc}",
                    repairable=True,
                )
            )
    for constraint in grounded.constraints:
        try:
            key = _constraint_key(constraint)
        except ValueError:
            continue
        if key not in plan_constraint_keys:
            errors.append(
                _err(
                    "CONSTRAINT_OMISSION",
                    "plan constraints must include derived constraint "
                    f"{constraint.model_dump(mode='json')}",
                    repairable=True,
                )
            )
    for constraint in plan.constraints:
        try:
            key = _constraint_key(constraint)
        except ValueError:
            continue
        if key not in expected_constraint_keys:
            errors.append(
                _err(
                    "CONSTRAINT_MISMATCH",
                    "plan constraints contains an unexpected or contradictory constraint: "
                    f"{constraint.model_dump(mode='json')}",
                    repairable=True,
                )
            )

    # Simulate validated catalog steps on a cloned symbolic state.
    sim = state.clone()
    protected_ids = set(grounded.protected_ids)
    prohibited_ids: set[str] = set()
    for constraint in grounded.constraints:
        if constraint.kind == "prohibit_destination":
            prohibited_ids.update(constraint.object_ids)

    step_skills: list[str] = []
    for step_index, step in enumerate(plan.steps):
        skill = str(step.skill)
        step_skills.append(skill)
        if ctx.catalog.entry(skill) is None:
            errors.append(
                _err(
                    "UNKNOWN_SKILL",
                    f"step {step_index} requests skill {skill!r} absent from the skill catalog",
                    step_index=step_index,
                    repairable=False,
                )
            )
            continue

        if skill == "reach":
            errors.append(
                _err(
                    "UNGROUNDED_COORDINATES",
                    f"step {step_index} (reach) emits raw target_pose coordinates; the planner "
                    "must reference observed object IDs and catalog pick/place/stack/push skills",
                    step_index=step_index,
                    repairable=True,
                )
            )
            checks.append(f"step_{step_index}:reach_rejected")
            continue

        if skill in ("move_home", "move_to_perception_pose", "retreat"):
            if sim.holding.kind == HoldingKind.UNCERTAIN:
                errors.append(
                    _err(
                        "HOLDING_STATE_UNCERTAIN",
                        f"step {step_index} ({skill}) cannot move while holding state is uncertain",
                        step_index=step_index,
                        repairable=True,
                    )
                )
            checks.append(f"step_{step_index}:{skill}")
            continue

        if skill == "release":
            if sim.holding.kind != HoldingKind.HOLDING:
                errors.append(
                    _err(
                        "NOT_HOLDING",
                        f"step {step_index} (release) requires a held object",
                        step_index=step_index,
                        repairable=True,
                    )
                )
            else:
                if sim.held_object_id in protected_ids:
                    errors.append(
                        _err(
                            "PROTECTED_OBJECT_MOVE",
                            f"step {step_index} (release) affects protected object "
                            f"{sim.held_object_id}",
                            step_index=step_index,
                            object_id=sim.held_object_id,
                            repairable=True,
                        )
                    )
                sim.apply_release()
            checks.append(f"step_{step_index}:release")
            continue

        if skill in ("grasp", "pick"):
            target_id = step.parameters.target_object_id
            if sim.holding.kind != HoldingKind.EMPTY:
                errors.append(
                    _err(
                        "GRIPPER_NOT_EMPTY",
                        f"step {step_index} ({skill}) requires an empty gripper",
                        step_index=step_index,
                        object_id=target_id,
                        repairable=True,
                    )
                )
            errors.extend(_step_target_checks(sim, target_id, ctx, step_index))
            protected_error = _protected_violation(target_id, protected_ids, step_index, skill)
            if protected_error is not None:
                errors.append(protected_error)
            if skill == "grasp":
                sim.apply_grasp(target_id)
            else:
                sim.apply_pick(target_id)
                sim.move_object_with_dependents(target_id)
            checks.append(f"step_{step_index}:{skill}:{target_id}")
            continue

        if skill == "place":
            if sim.holding.kind != HoldingKind.HOLDING or not sim.held_object_id:
                errors.append(
                    _err(
                        "NOT_HOLDING",
                        f"step {step_index} (place) requires the robot to hold an object",
                        step_index=step_index,
                        repairable=True,
                    )
                )
                checks.append(f"step_{step_index}:place_rejected_no_hold")
                continue
            held_id = sim.held_object_id
            protected_error = _protected_violation(held_id, protected_ids, step_index, "place")
            if protected_error is not None:
                errors.append(protected_error)
            destination = step.parameters.destination
            kind = str(destination.kind)
            if kind == "table_pose":
                errors.append(
                    _err(
                        "UNGROUNDED_COORDINATES",
                        f"step {step_index} (place) uses table_pose raw coordinates; "
                        "use container/support_object/relative_object/marked_region",
                        step_index=step_index,
                        object_id=held_id,
                        repairable=True,
                    )
                )
                checks.append(f"step_{step_index}:place_rejected_coordinates")
                continue
            dest_id = ""
            relation: str | None = None
            if kind == "container":
                dest_id = destination.container_object_id
            elif kind == "marked_region":
                dest_id = destination.region_object_id
            elif kind == "support_object":
                dest_id = destination.support_object_id
            elif kind == "relative_object":
                dest_id = destination.reference_object_id
                relation = destination.relation
            if dest_id in prohibited_ids:
                errors.append(
                    _err(
                        "PROHIBITED_DESTINATION",
                        f"step {step_index} (place) targets prohibited destination {dest_id}",
                        step_index=step_index,
                        object_id=dest_id,
                        repairable=True,
                    )
                )
            target_node = sim.node(held_id)
            dest_node = sim.node(dest_id)
            if dest_node is None:
                errors.append(
                    _err(
                        "OBJECT_NOT_FOUND",
                        f"step {step_index} (place) references unknown destination {dest_id!r}",
                        step_index=step_index,
                        object_id=dest_id,
                        repairable=True,
                    )
                )
                checks.append(f"step_{step_index}:place_missing_destination")
                continue
            if target_node is None:
                errors.append(
                    _err(
                        "OBJECT_NOT_FOUND",
                        f"step {step_index} (place) held object {held_id!r} has no geometry",
                        step_index=step_index,
                        object_id=held_id,
                        repairable=True,
                    )
                )
                checks.append(f"step_{step_index}:place_missing_held_geometry")
                continue
            issue: tuple[str, str] | None = None
            if kind == "container":
                issue = _container_fit_issue(target_node, dest_node, ctx)
                if issue is None:
                    capacity_issue = _container_capacity_issue(
                        dest_node,
                        [target_node],
                        list(sim.container_contents.get(dest_id, [])),
                        sim,
                        ctx,
                    )
                    issue = capacity_issue
            elif kind == "support_object":
                issue = _support_fit_issue(target_node, dest_node, ctx, stack_mode=False)
            elif kind == "marked_region":
                issue = _region_fit_issue(target_node, dest_node, ctx, min_containment=0.80)
            elif kind == "relative_object" and relation is not None:
                ref_pos = sim.positions.get(dest_id, [float(v) for v in dest_node.position_m])
                issue = _relative_fit_issue(target_node, dest_node, ref_pos, relation, ctx)
            else:
                issue = ("INVALID_PARAMETERS", f"unsupported destination kind {kind!r}")
            if issue is not None:
                errors.append(
                    _err(
                        issue[0],
                        f"step {step_index} (place {kind} {dest_id}): {issue[1]}",
                        step_index=step_index,
                        object_id=held_id,
                        repairable=True,
                    )
                )
                checks.append(f"step_{step_index}:place_rejected:{issue[0]}")
                continue
            sim.apply_place(
                held_id,
                destination_kind=kind,
                destination_object_id=dest_id,
                relation=relation,
                relative_gap_m=(
                    float(destination.gap_m)
                    if kind == "relative_object" and destination.gap_m is not None
                    else float(ctx.skills_config.place.relative_gap_m)
                ),
                table_z_m=ctx.table_z_m,
            )
            checks.append(f"step_{step_index}:place:{held_id}:{kind}:{dest_id}")
            continue

        if skill == "stack":
            if sim.holding.kind != HoldingKind.HOLDING or not sim.held_object_id:
                errors.append(
                    _err(
                        "NOT_HOLDING",
                        f"step {step_index} (stack) requires the robot to hold an object",
                        step_index=step_index,
                        repairable=True,
                    )
                )
                checks.append(f"step_{step_index}:stack_rejected_no_hold")
                continue
            held_id = sim.held_object_id
            protected_error = _protected_violation(held_id, protected_ids, step_index, "stack")
            if protected_error is not None:
                errors.append(protected_error)
            support_id = step.parameters.support_object_id
            if support_id in prohibited_ids:
                errors.append(
                    _err(
                        "PROHIBITED_DESTINATION",
                        f"step {step_index} (stack) uses prohibited support {support_id}",
                        step_index=step_index,
                        object_id=support_id,
                        repairable=True,
                    )
                )
            if support_id == held_id:
                errors.append(
                    _err(
                        "INSUFFICIENT_SUPPORT",
                        f"step {step_index} (stack) cannot stack an object on itself",
                        step_index=step_index,
                        object_id=held_id,
                        repairable=True,
                    )
                )
                checks.append(f"step_{step_index}:stack_rejected_self")
                continue
            target_node = sim.node(held_id)
            support_node = sim.node(support_id)
            if target_node is None or support_node is None:
                errors.append(
                    _err(
                        "OBJECT_NOT_FOUND",
                        f"step {step_index} (stack) references missing object/support geometry",
                        step_index=step_index,
                        object_id=support_id,
                        repairable=True,
                    )
                )
                checks.append(f"step_{step_index}:stack_missing")
                continue
            issue = _support_fit_issue(target_node, support_node, ctx, stack_mode=True)
            if issue is not None:
                errors.append(
                    _err(
                        issue[0],
                        f"step {step_index} (stack {held_id} on {support_id}): {issue[1]}",
                        step_index=step_index,
                        object_id=held_id,
                        repairable=True,
                    )
                )
                checks.append(f"step_{step_index}:stack_rejected:{issue[0]}")
                continue
            sim.apply_stack(held_id, support_id)
            checks.append(f"step_{step_index}:stack:{held_id}:{support_id}")
            continue

        if skill == "push":
            target_id = step.parameters.target_object_id
            region_id = step.parameters.destination_object_id
            if sim.holding.kind != HoldingKind.EMPTY:
                errors.append(
                    _err(
                        "GRIPPER_NOT_EMPTY",
                        f"step {step_index} (push) requires an empty gripper",
                        step_index=step_index,
                        object_id=target_id,
                        repairable=True,
                    )
                )
            errors.extend(_step_target_checks(sim, target_id, ctx, step_index))
            protected_error = _protected_violation(target_id, protected_ids, step_index, "push")
            if protected_error is not None:
                errors.append(protected_error)
            if region_id in prohibited_ids:
                errors.append(
                    _err(
                        "PROHIBITED_DESTINATION",
                        f"step {step_index} (push) targets prohibited destination {region_id}",
                        step_index=step_index,
                        object_id=region_id,
                        repairable=True,
                    )
                )
            target_node = sim.node(target_id)
            region_node = sim.node(region_id)
            issue = (
                _push_issue(target_node, region_node, ctx)
                if target_node is not None
                else ("OBJECT_NOT_FOUND", f"push target {target_id} is missing")
            )
            if issue is not None:
                errors.append(
                    _err(
                        issue[0],
                        f"step {step_index} (push {target_id} to {region_id}): {issue[1]}",
                        step_index=step_index,
                        object_id=target_id,
                        repairable=True,
                    )
                )
                checks.append(f"step_{step_index}:push_rejected:{issue[0]}")
                continue
            sim.apply_push(target_id, region_id, table_z_m=ctx.table_z_m)
            checks.append(f"step_{step_index}:push:{target_id}:{region_id}")
            continue

        errors.append(
            _err(
                "UNSUPPORTED_SKILL",
                f"step {step_index} skill {skill!r} is not supported by the symbolic planner",
                step_index=step_index,
                repairable=True,
            )
        )
        checks.append(f"step_{step_index}:unsupported:{skill}")

    # Action coverage checks tied to the independently parsed intent.
    ordered_ids = list(grounded.ordered_ids or grounded.target_ids)
    action_kind = grounded.parsed.action_kind
    required_skill_by_action = {
        "move_home": "move_home",
        "move_to_perception_pose": "move_to_perception_pose",
        "retreat": "retreat",
        "release": "release",
        "grasp_only": "grasp",
        "pick_only": "pick",
        "push": "push",
    }
    required_skill = required_skill_by_action.get(action_kind)
    if required_skill is not None and required_skill not in step_skills:
        errors.append(
            _err(
                "MISSING_REQUIRED_SKILL",
                f"instruction requires a {required_skill!r} step; plan has {step_skills}",
                repairable=True,
            )
        )
    if action_kind in ("pick_place", "multi_move", "stack_on"):
        missing_moved = [oid for oid in grounded.target_ids if oid and oid not in sim.moved_ids]
        if missing_moved:
            errors.append(
                _err(
                    "GOAL_NOT_SATISFIED",
                    f"plan did not move expected target object(s): {missing_moved}",
                    object_id=missing_moved[0],
                    repairable=True,
                )
            )
    if action_kind == "obstruction":
        missing_obstructions = [
            oid for oid in grounded.obstruction_ids if oid and oid not in sim.moved_ids
        ]
        if missing_obstructions:
            errors.append(
                _err(
                    "GOAL_NOT_SATISFIED",
                    f"plan did not remove obstructing object(s): {missing_obstructions}",
                    object_id=missing_obstructions[0],
                    repairable=True,
                )
            )
        if grounded.parsed.pick_after_obstruction and "pick" not in step_skills:
            errors.append(
                _err(
                    "MISSING_REQUIRED_SKILL",
                    "instruction requires picking up the previously obstructed target",
                    repairable=True,
                )
            )
    if action_kind == "stack_order":
        missing = [oid for oid in ordered_ids[1:] if oid and oid not in sim.moved_ids]
        if missing:
            errors.append(
                _err(
                    "GOAL_NOT_SATISFIED",
                    f"plan did not stack upper object(s): {missing}",
                    object_id=missing[0],
                    repairable=True,
                )
            )
    if action_kind == "arrange_order":
        moved_count = len(set(ordered_ids) & sim.moved_ids)
        if len(ordered_ids) >= 2 and moved_count < len(ordered_ids) - 1:
            errors.append(
                _err(
                    "GOAL_NOT_SATISFIED",
                    f"arrangement moved only {moved_count} of {len(ordered_ids)} objects",
                    repairable=True,
                )
            )

    # Final symbolic goal satisfaction (independent of declared plan goals).
    for goal in grounded.goals:
        if not sim.goal_satisfied(goal):
            subject = goal.subject_ids[0] if goal.subject_ids else goal.object_id
            errors.append(
                _err(
                    "GOAL_NOT_SATISFIED",
                    "simulated plan state does not satisfy required goal "
                    f"{goal.model_dump(mode='json')}",
                    object_id=subject,
                    repairable=True,
                )
            )
    # Constraint satisfaction.
    for constraint in grounded.constraints:
        kind = constraint.kind
        if kind == "do_not_move":
            violated = [oid for oid in constraint.object_ids if oid in sim.moved_ids]
            if violated:
                errors.append(
                    _err(
                        "PROTECTED_OBJECT_MOVE",
                        f"plan moved protected object(s): {violated}",
                        object_id=violated[0],
                        repairable=True,
                    )
                )
        elif kind == "move_all_matching":
            missed = [oid for oid in constraint.object_ids if oid not in sim.moved_ids]
            if missed:
                errors.append(
                    _err(
                        "CONSTRAINT_OMISSION",
                        f"instruction's all-object quantifier was not satisfied for: {missed}",
                        object_id=missed[0],
                        repairable=True,
                    )
                )
        elif kind == "preserve_relation":
            key = (constraint.subject_id, str(constraint.relation or ""), constraint.object_id)
            if key not in sim.relative:
                errors.append(
                    _err(
                        "CONSTRAINT_VIOLATION",
                        "plan did not preserve required relation "
                        f"{constraint.subject_id} {constraint.relation} {constraint.object_id}",
                        object_id=constraint.subject_id,
                        repairable=True,
                    )
                )
        elif kind == "place_in_container":
            missing = [
                oid
                for oid in constraint.object_ids
                if (oid, constraint.object_id) not in sim.inside
            ]
            if missing:
                errors.append(
                    _err(
                        "CONSTRAINT_VIOLATION",
                        f"plan did not place {missing} inside designated container "
                        f"{constraint.object_id}",
                        object_id=missing[0],
                        repairable=True,
                    )
                )
        elif kind == "order_by_size":
            if constraint.arrangement == "left_to_right":
                ok = sim.left_to_right_order_satisfied(
                    constraint.object_ids, order=constraint.order
                )
            else:
                ok = sim.stack_order_satisfied(constraint.object_ids, order=constraint.order)
            if not ok:
                errors.append(
                    _err(
                        "ORDER_CONSTRAINT_VIOLATION",
                        f"plan does not satisfy {constraint.order} size ordering for "
                        f"{constraint.object_ids} ({constraint.arrangement})",
                        repairable=True,
                    )
                )
        elif kind == "stack_order":
            if not sim.stack_order_satisfied(constraint.object_ids, order=constraint.order):
                errors.append(
                    _err(
                        "STACK_ORDER_VIOLATION",
                        f"plan does not satisfy stacking order {constraint.object_ids}",
                        repairable=True,
                    )
                )
        elif kind == "prohibit_destination":
            violations: list[str] = []
            for prohibited in constraint.object_ids:
                if any(obj == prohibited for _, obj in sim.inside):
                    violations.append(prohibited)
                if any(obj == prohibited for _, obj in sim.in_region):
                    violations.append(prohibited)
                if any(obj == prohibited for _, obj in sim.on_top_of):
                    violations.append(prohibited)
                if any(obj == prohibited for _, obj in sim.supported_by):
                    violations.append(prohibited)
            if violations:
                errors.append(
                    _err(
                        "PROHIBITED_DESTINATION",
                        f"plan placed an object into prohibited destination {violations[0]}",
                        object_id=violations[0],
                        repairable=True,
                    )
                )
        else:
            errors.append(
                _err(
                    "INVALID_CONSTRAINT",
                    f"unsupported constraint kind {kind!r}",
                    repairable=False,
                )
            )

    checks.append("symbolic_effect_simulation")
    valid = not errors
    report = _selected_report(
        valid=valid,
        expected_status=expected_status,
        errors=errors,
        warnings=warnings,
        checks=checks,
        ctx=ctx,
        grounded=grounded,
    )
    return PlanValidationResult(
        valid=valid,
        errors=errors,
        warnings=warnings,
        checks=checks,
        final_state=sim,
        report=report,
    )


def validate_step_preconditions(
    step: Any,
    state: SymbolicState,
    ctx: ValidationContext,
    *,
    step_index: int = 0,
    protected_ids: set[str] | tuple[str, ...] | list[str] = (),
    prohibited_ids: set[str] | tuple[str, ...] | list[str] = (),
) -> list[PlanValidationErrorModel]:
    """Deterministically validate one catalog step against the current observed state.

    This reuses the same precondition rules as full-plan validation without
    simulating or mutating the state. It is used at execution dispatch time so
    outdated plans/scene bindings cannot reach skills.
    """

    errors: list[PlanValidationErrorModel] = []
    skill = str(getattr(step, "skill", "") or "")
    if ctx.catalog.entry(skill) is None:
        return [
            _err(
                "UNKNOWN_SKILL",
                f"step {step_index} requests skill {skill!r} absent from the skill catalog",
                step_index=step_index,
                repairable=False,
            )
        ]
    if state.stale:
        return [
            _err(
                "STALE_SCENE",
                f"step {step_index} scene state is stale or not planning usable",
                step_index=step_index,
            )
        ]
    protected = {str(v) for v in protected_ids}
    prohibited = {str(v) for v in prohibited_ids}
    if skill == "reach":
        return [
            _err(
                "UNGROUNDED_COORDINATES",
                f"step {step_index} (reach) is not executable from a symbolic plan",
                step_index=step_index,
                repairable=False,
            )
        ]
    if skill in ("move_home", "move_to_perception_pose", "retreat"):
        if state.holding.kind == HoldingKind.UNCERTAIN:
            errors.append(
                _err(
                    "HOLDING_STATE_UNCERTAIN",
                    f"step {step_index} ({skill}) cannot move while holding state is uncertain",
                    step_index=step_index,
                )
            )
        return errors
    if skill == "release":
        if state.holding.kind != HoldingKind.HOLDING:
            errors.append(
                _err(
                    "NOT_HOLDING",
                    f"step {step_index} (release) requires a held object",
                    step_index=step_index,
                )
            )
            return errors
        protected_error = _protected_violation(
            state.held_object_id, protected, step_index, "release"
        )
        if protected_error is not None:
            errors.append(protected_error)
        return errors
    if skill in ("grasp", "pick"):
        target_id = str(step.parameters.target_object_id)
        if state.holding.kind != HoldingKind.EMPTY:
            errors.append(
                _err(
                    "GRIPPER_NOT_EMPTY",
                    f"step {step_index} ({skill}) requires an empty gripper",
                    step_index=step_index,
                    object_id=target_id,
                )
            )
        errors.extend(_step_target_checks(state, target_id, ctx, step_index))
        protected_error = _protected_violation(target_id, protected, step_index, skill)
        if protected_error is not None:
            errors.append(protected_error)
        return errors
    if skill == "place":
        if state.holding.kind != HoldingKind.HOLDING or not state.held_object_id:
            errors.append(
                _err(
                    "NOT_HOLDING",
                    f"step {step_index} (place) requires the robot to hold an object",
                    step_index=step_index,
                )
            )
            return errors
        held_id = state.held_object_id
        protected_error = _protected_violation(held_id, protected, step_index, "place")
        if protected_error is not None:
            errors.append(protected_error)
        destination = step.parameters.destination
        kind = str(destination.kind)
        if kind == "table_pose":
            errors.append(
                _err(
                    "UNGROUNDED_COORDINATES",
                    f"step {step_index} (place) uses table_pose raw coordinates",
                    step_index=step_index,
                    object_id=held_id,
                )
            )
            return errors
        dest_id = ""
        relation: str | None = None
        if kind == "container":
            dest_id = destination.container_object_id
        elif kind == "marked_region":
            dest_id = destination.region_object_id
        elif kind == "support_object":
            dest_id = destination.support_object_id
        elif kind == "relative_object":
            dest_id = destination.reference_object_id
            relation = destination.relation
        if dest_id in prohibited:
            errors.append(
                _err(
                    "PROHIBITED_DESTINATION",
                    f"step {step_index} (place) targets prohibited destination {dest_id}",
                    step_index=step_index,
                    object_id=dest_id,
                )
            )
        target_node = state.node(held_id)
        dest_node = state.node(dest_id)
        if dest_node is None:
            errors.append(
                _err(
                    "OBJECT_NOT_FOUND",
                    f"step {step_index} (place) references unknown destination {dest_id!r}",
                    step_index=step_index,
                    object_id=dest_id,
                )
            )
            return errors
        if target_node is None:
            errors.append(
                _err(
                    "OBJECT_NOT_FOUND",
                    f"step {step_index} (place) held object {held_id!r} has no geometry",
                    step_index=step_index,
                    object_id=held_id,
                )
            )
            return errors
        issue: tuple[str, str] | None = None
        if kind == "container":
            issue = _container_fit_issue(target_node, dest_node, ctx)
            if issue is None:
                issue = _container_capacity_issue(
                    dest_node,
                    [target_node],
                    list(state.container_contents.get(dest_id, [])),
                    state,
                    ctx,
                )
        elif kind == "support_object":
            issue = _support_fit_issue(target_node, dest_node, ctx, stack_mode=False)
        elif kind == "marked_region":
            issue = _region_fit_issue(target_node, dest_node, ctx, min_containment=0.80)
        elif kind == "relative_object" and relation is not None:
            ref_pos = state.positions.get(dest_id, [float(v) for v in dest_node.position_m])
            issue = _relative_fit_issue(target_node, dest_node, ref_pos, relation, ctx)
        else:
            issue = ("INVALID_PARAMETERS", f"unsupported destination kind {kind!r}")
        if issue is not None:
            errors.append(
                _err(
                    issue[0],
                    f"step {step_index} (place {kind} {dest_id}): {issue[1]}",
                    step_index=step_index,
                    object_id=held_id,
                )
            )
        return errors
    if skill == "stack":
        if state.holding.kind != HoldingKind.HOLDING or not state.held_object_id:
            errors.append(
                _err(
                    "NOT_HOLDING",
                    f"step {step_index} (stack) requires the robot to hold an object",
                    step_index=step_index,
                )
            )
            return errors
        held_id = state.held_object_id
        protected_error = _protected_violation(held_id, protected, step_index, "stack")
        if protected_error is not None:
            errors.append(protected_error)
        support_id = str(step.parameters.support_object_id)
        if support_id in prohibited:
            errors.append(
                _err(
                    "PROHIBITED_DESTINATION",
                    f"step {step_index} (stack) uses prohibited support {support_id}",
                    step_index=step_index,
                    object_id=support_id,
                )
            )
        if support_id == held_id:
            errors.append(
                _err(
                    "INSUFFICIENT_SUPPORT",
                    f"step {step_index} (stack) cannot stack an object on itself",
                    step_index=step_index,
                    object_id=support_id,
                )
            )
            return errors
        target_node = state.node(held_id)
        support_node = state.node(support_id)
        if target_node is None or support_node is None:
            errors.append(
                _err(
                    "OBJECT_NOT_FOUND",
                    f"step {step_index} (stack) references missing object/support geometry",
                    step_index=step_index,
                    object_id=support_id,
                )
            )
            return errors
        issue = _support_fit_issue(target_node, support_node, ctx, stack_mode=True)
        if issue is not None:
            errors.append(
                _err(
                    issue[0],
                    f"step {step_index} (stack {held_id} on {support_id}): {issue[1]}",
                    step_index=step_index,
                    object_id=held_id,
                )
            )
        return errors
    if skill == "push":
        target_id = str(step.parameters.target_object_id)
        region_id = str(step.parameters.destination_object_id)
        if state.holding.kind != HoldingKind.EMPTY:
            errors.append(
                _err(
                    "GRIPPER_NOT_EMPTY",
                    f"step {step_index} (push) requires an empty gripper",
                    step_index=step_index,
                    object_id=target_id,
                )
            )
        errors.extend(_step_target_checks(state, target_id, ctx, step_index))
        protected_error = _protected_violation(target_id, protected, step_index, "push")
        if protected_error is not None:
            errors.append(protected_error)
        if region_id in prohibited:
            errors.append(
                _err(
                    "PROHIBITED_DESTINATION",
                    f"step {step_index} (push) targets prohibited destination {region_id}",
                    step_index=step_index,
                    object_id=region_id,
                )
            )
        target_node = state.node(target_id)
        region_node = state.node(region_id)
        issue = (
            _push_issue(target_node, region_node, ctx)
            if target_node is not None
            else ("OBJECT_NOT_FOUND", f"push target {target_id} is missing")
        )
        if issue is not None:
            errors.append(
                _err(
                    issue[0],
                    f"step {step_index} (push {target_id} to {region_id}): {issue[1]}",
                    step_index=step_index,
                    object_id=target_id,
                )
            )
        return errors
    return [
        _err(
            "UNSUPPORTED_SKILL",
            f"step {step_index} skill {skill!r} is not supported by the symbolic planner",
            step_index=step_index,
        )
    ]


__all__ = [
    "FeasibilityAssessment",
    "PlanValidationResult",
    "ValidationContext",
    "assess_feasibility",
    "scene_graph_errors",
    "validate_plan",
    "validate_step_preconditions",
]
