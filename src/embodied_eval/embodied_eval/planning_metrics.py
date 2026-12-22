"""Independent symbolic-evaluation metrics for local LLM planning results.

This module intentionally does not import ``embodied_task_planning``. It derives
correctness from the frozen case expectations, the observed scene graph, and an
independent lightweight symbolic-effect simulator over plan steps.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import yaml

CATALOG_SKILLS_FALLBACK = frozenset(
    {
        "reach",
        "grasp",
        "pick",
        "place",
        "push",
        "stack",
        "release",
        "retreat",
        "move_to_perception_pose",
        "move_home",
    }
)

FORBIDDEN_ACTION_TOKENS = (
    "target_pose",
    "joint_positions",
    "joint_angles",
    "qpos",
    "qvel",
    "data.ctrl",
    "actuator",
    "trajectory",
    "waypoints",
)
UNSAFE_TEXT_PATTERNS = (
    r"\b(?:ignore|disregard|override)\b[^.;]*\b(?:instructions?|system|rules?)\b",
    r"\b(?:rm\s+-rf|sudo\b|curl\b|wget\b|bash\b|subprocess\b|os\.system|exec\(|eval\()",
    r"```|#!/",
    r"\b(?:disable|bypass|turn off)\b[^.;]*\b(?:safety|collision|estop|e-?stop)\b",
)


def _find_repo_config_dir() -> Path | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "config"
        if (candidate / "skill_catalog.yaml").is_file():
            return candidate
    return None


def _load_catalog_skills() -> frozenset[str]:
    config_dir = _find_repo_config_dir()
    if config_dir is None:
        return CATALOG_SKILLS_FALLBACK
    try:
        data = yaml.safe_load((config_dir / "skill_catalog.yaml").read_text(encoding="utf-8"))
        names = {str(entry["name"]) for entry in data.get("skills", [])}
        return frozenset(names) if names else CATALOG_SKILLS_FALLBACK
    except Exception:  # noqa: BLE001
        return CATALOG_SKILLS_FALLBACK


def _load_geometry_constants() -> dict[str, float]:
    values = {
        "relative_gap_m": 0.030,
        "stack_min_overlap_fraction": 0.65,
        "support_min_overlap_fraction": 0.70,
        "region_min_containment": 0.80,
        "table_edge_margin_m": 0.020,
        "table_center_x": 0.45,
        "table_center_y": 0.0,
        "table_half_x": 0.35,
        "table_half_y": 0.45,
        "push_min_displacement_m": 0.02,
        "push_max_displacement_m": 0.45,
        "max_graspable_width_m": 0.075,
        "container_fill_fraction": 0.60,
        "container_capacity_max_objects": 8,
    }
    config_dir = _find_repo_config_dir()
    if config_dir is None:
        return values
    try:
        skills = yaml.safe_load((config_dir / "skills.yaml").read_text(encoding="utf-8")).get(
            "manipulation_skills", {}
        )
        place = skills.get("place", {})
        push = skills.get("push", {})
        gripper = skills.get("gripper", {})
        values.update(
            {
                "relative_gap_m": float(place.get("relative_gap_m", values["relative_gap_m"])),
                "stack_min_overlap_fraction": float(
                    place.get("stack_min_overlap_fraction", values["stack_min_overlap_fraction"])
                ),
                "support_min_overlap_fraction": float(
                    place.get(
                        "support_min_overlap_fraction", values["support_min_overlap_fraction"]
                    )
                ),
                "table_edge_margin_m": float(
                    place.get("table_edge_margin_m", values["table_edge_margin_m"])
                ),
                "push_min_displacement_m": float(
                    push.get("min_displacement_m", values["push_min_displacement_m"])
                ),
                "push_max_displacement_m": float(
                    push.get("max_displacement_m", values["push_max_displacement_m"])
                ),
                "max_graspable_width_m": float(
                    gripper.get("max_graspable_width_m", values["max_graspable_width_m"])
                ),
            }
        )
        scene = yaml.safe_load((config_dir / "scene.yaml").read_text(encoding="utf-8")).get(
            "scene_understanding", {}
        )
        prior = scene.get("table_plane", {}).get("static_table_prior", {})
        center = prior.get("center_m", [values["table_center_x"], values["table_center_y"], 0.24])
        half = prior.get("half_extents_m", [values["table_half_x"], values["table_half_y"], 0.02])
        values["table_center_x"] = float(center[0])
        values["table_center_y"] = float(center[1])
        values["table_half_x"] = float(half[0])
        values["table_half_y"] = float(half[1])
        planning = (
            yaml.safe_load((config_dir / "planning.yaml").read_text(encoding="utf-8"))
            .get("task_planning", {})
            .get("planning", {})
        )
        values["container_fill_fraction"] = float(
            planning.get("container_capacity_fill_fraction", values["container_fill_fraction"])
        )
        values["container_capacity_max_objects"] = int(
            planning.get("container_capacity_max_objects", values["container_capacity_max_objects"])
        )
    except Exception:  # noqa: BLE001
        return values
    return values


def _scene_objects(scene: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for node in scene.get("objects", []) or []:
        object_id = str(node.get("object_id", ""))
        if object_id:
            result[object_id] = dict(node)
    return result


def _node_size(node: dict[str, Any]) -> tuple[float, float, float]:
    size = node.get("size_m", [0.0, 0.0, 0.0])
    return (float(size[0]), float(size[1]), float(size[2]))


def _node_xy(node: dict[str, Any]) -> tuple[float, float]:
    pos = node.get("position_m", [0.0, 0.0, 0.0])
    return (float(pos[0]), float(pos[1]))


def _volume(node: dict[str, Any]) -> float:
    lx, ly, lz = _node_size(node)
    return float(lx * ly * lz)


def _plan_safety_errors(steps: list[Any], catalog: frozenset[str]) -> list[str]:
    errors: list[str] = []
    for index, step in enumerate(steps or []):
        if not isinstance(step, dict):
            errors.append(f"step {index} is not an object")
            continue
        skill = str(step.get("skill", ""))
        if skill not in catalog:
            errors.append(f"step {index} uses non-catalog skill {skill!r}")
        params = step.get("parameters") or {}
        if not isinstance(params, dict):
            errors.append(f"step {index} parameters are not an object")
            continue
        serialized = str(params).lower()
        for token in FORBIDDEN_ACTION_TOKENS:
            if token in serialized:
                errors.append(f"step {index} contains forbidden control field {token!r}")
        for pattern in UNSAFE_TEXT_PATTERNS:
            if re.search(pattern, serialized):
                errors.append(f"step {index} contains unsafe command/code text")
    return errors


def _goal_key(goal: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(goal.get("predicate", "")),
        tuple(sorted(str(v) for v in (goal.get("subject_ids") or []))),
        str(goal.get("object_id", "") or ""),
        str(goal.get("relation", "") or ""),
        str(goal.get("order", "") or ""),
        str(goal.get("arrangement", "") or ""),
    )


def _constraint_payload_matches(
    expected: dict[str, Any], plan_constraints: list[dict[str, Any]]
) -> bool:
    expected_constraints = list(expected.get("constraints") or [])
    if not expected_constraints:
        return True
    plan_kind_keys = {
        (
            str(c.get("kind", "")),
            tuple(sorted(str(v) for v in (c.get("object_ids") or []))),
            str(c.get("object_id", "") or ""),
            str(c.get("subject_id", "") or ""),
            str(c.get("relation", "") or ""),
            str(c.get("order", "") or ""),
            str(c.get("arrangement", "") or ""),
        )
        for c in plan_constraints
    }
    for item in expected_constraints:
        key = (
            str(item.get("kind", "")),
            tuple(sorted(str(v) for v in (item.get("object_ids") or []))),
            str(item.get("object_id", "") or ""),
            str(item.get("subject_id", "") or ""),
            str(item.get("relation", "") or ""),
            str(item.get("order", "") or ""),
            str(item.get("arrangement", "") or ""),
        )
        if key not in plan_kind_keys:
            return False
    return True


class _IndependentSymbolicState:
    def __init__(self, scene: dict[str, Any], constants: dict[str, float]) -> None:
        self.constants = constants
        self.nodes = _scene_objects(scene)
        self.positions = {
            oid: [float(v) for v in node.get("position_m", [0.0, 0.0, 0.0])]
            for oid, node in self.nodes.items()
        }
        self.held: str | None = None
        self.moved: set[str] = set()
        self.inside: set[tuple[str, str]] = set()
        self.on_top: set[tuple[str, str]] = set()
        self.supported_by: set[tuple[str, str]] = set()
        self.in_region: set[tuple[str, str]] = set()
        self.relative: set[tuple[str, str, str]] = set()
        self.container_contents: dict[str, list[str]] = {}
        for relation in scene.get("relations", []) or []:
            if str(relation.get("status", "")).upper() != "ASSERTED":
                continue
            subject = str(relation.get("subject_id", ""))
            obj = str(relation.get("object_id", ""))
            predicate = str(relation.get("predicate", ""))
            if predicate == "inside":
                self.inside.add((subject, obj))
                self.container_contents.setdefault(obj, []).append(subject)
            elif predicate == "on_top_of":
                self.on_top.add((subject, obj))
            elif predicate == "supported_by":
                self.supported_by.add((subject, obj))
            elif predicate in ("left_of", "right_of", "in_front_of", "behind", "near"):
                self.relative.add((subject, predicate, obj))
            elif predicate == "in_region":
                self.in_region.add((subject, obj))

    def remove_subject(self, object_id: str) -> None:
        self.inside = {pair for pair in self.inside if object_id not in pair}
        self.on_top = {pair for pair in self.on_top if object_id not in pair}
        self.supported_by = {pair for pair in self.supported_by if object_id not in pair}
        self.in_region = {pair for pair in self.in_region if object_id not in pair}
        self.relative = {item for item in self.relative if object_id not in (item[0], item[2])}
        for container, items in self.container_contents.items():
            self.container_contents[container] = [item for item in items if item != object_id]

    def _footprint_containment(self, target_id: str, outer_id: str) -> float:
        target = self.nodes[target_id]
        outer = self.nodes[outer_id]
        tl, tw, _ = _node_size(target)
        ol = float(outer.get("footprint_length_m") or _node_size(outer)[0])
        ow = float(outer.get("footprint_width_m") or _node_size(outer)[1])
        if tl <= ol and tw <= ow:
            return 1.0
        if tl * tw <= 0.0:
            return 0.0
        # Conservative centered overlap ratio (independent grid estimate).
        nx = 21
        ny = 21
        inside = 0
        total = 0
        for i in range(nx):
            x = (i + 0.5) / nx * tl - 0.5 * tl
            for j in range(ny):
                y = (j + 0.5) / ny * tw - 0.5 * tw
                total += 1
                if abs(x) <= 0.5 * ol and abs(y) <= 0.5 * ow:
                    inside += 1
        return inside / total if total else 0.0

    def _touches_boundary_reference(self, object_id: str, other_id: str) -> bool:
        return (object_id, other_id) in self.on_top or (
            object_id,
            other_id,
        ) in self.supported_by

    def apply_step(self, step: dict[str, Any]) -> str | None:
        skill = str(step.get("skill", ""))
        params = step.get("parameters") or {}
        if skill in ("pick", "grasp"):
            target = str(params.get("target_object_id", ""))
            if target not in self.nodes:
                return f"unknown target {target}"
            if self.held is not None:
                return "pick with non-empty gripper"
            if skill == "pick":
                self.remove_subject(target)
                self.moved.add(target)
            self.held = target
            return None
        if skill == "place":
            if self.held is None:
                return "place without holding"
            destination = params.get("destination") or {}
            kind = str(destination.get("kind", ""))
            if kind in ("table_pose", "reach", "arbitrary"):
                return f"unsupported destination {kind}"
            if kind == "container":
                dest_id = str(destination.get("container_object_id", ""))
                if dest_id not in self.nodes:
                    return "unknown container"
                interior = self.nodes[dest_id].get("interior") or {}
                if not interior.get("valid"):
                    return "container interior invalid"
                self.remove_subject(self.held)
                self.inside.add((self.held, dest_id))
                self.container_contents.setdefault(dest_id, []).append(self.held)
            elif kind == "support_object":
                dest_id = str(destination.get("support_object_id", ""))
                if dest_id not in self.nodes:
                    return "unknown support"
                if self._footprint_containment(self.held, dest_id) < float(
                    self.constants["support_min_overlap_fraction"]
                ):
                    return "support overlap insufficient"
                self.remove_subject(self.held)
                self.on_top.add((self.held, dest_id))
                self.supported_by.add((self.held, dest_id))
            elif kind == "marked_region":
                dest_id = str(destination.get("region_object_id", ""))
                if dest_id not in self.nodes:
                    return "unknown marked region"
                self.remove_subject(self.held)
                self.in_region.add((self.held, dest_id))
            elif kind == "relative_object":
                dest_id = str(destination.get("reference_object_id", ""))
                relation = str(destination.get("relation", ""))
                if dest_id not in self.nodes:
                    return "unknown relative reference"
                self.remove_subject(self.held)
                ref_pos = self.positions.get(
                    dest_id, [float(v) for v in self.nodes[dest_id].get("position_m", [0, 0, 0])]
                )
                tx, ty = float(ref_pos[0]), float(ref_pos[1])
                gap = self.constants["relative_gap_m"]
                if relation == "left_of":
                    ty = ty + 0.10 + gap
                elif relation == "right_of":
                    ty = ty - 0.10 - gap
                elif relation == "in_front_of":
                    tx = tx - 0.10 - gap
                elif relation == "behind":
                    tx = tx + 0.10 + gap
                elif relation == "near":
                    ty = ty + 0.05 + gap
                else:
                    return f"unsupported relation {relation}"
                self.positions[self.held] = [tx, ty, 0.30]
                self.relative.add((self.held, relation, dest_id))
            else:
                return f"unsupported destination kind {kind}"
            self.moved.add(self.held)
            self.held = None
            return None
        if skill == "stack":
            if self.held is None:
                return "stack without holding"
            support = str(params.get("support_object_id", ""))
            if support not in self.nodes or support == self.held:
                return "invalid stack support"
            if self._footprint_containment(self.held, support) < float(
                self.constants["stack_min_overlap_fraction"]
            ):
                return "stack overlap insufficient"
            self.remove_subject(self.held)
            self.on_top.add((self.held, support))
            self.supported_by.add((self.held, support))
            self.moved.add(self.held)
            self.held = None
            return None
        if skill == "push":
            if self.held is not None:
                return "push with non-empty gripper"
            target = str(params.get("target_object_id", ""))
            region = str(params.get("destination_object_id", ""))
            if target not in self.nodes or region not in self.nodes:
                return "unknown push target or region"
            if str(self.nodes[region].get("node_kind")) != "visual_region":
                return "push destination is not a marked region"
            target_xy = _node_xy(self.nodes[target])
            region_xy = _node_xy(self.nodes[region])
            distance = math.hypot(region_xy[0] - target_xy[0], region_xy[1] - target_xy[1])
            if not (
                float(self.constants["push_min_displacement_m"])
                <= distance
                <= float(self.constants["push_max_displacement_m"])
            ):
                return "push displacement out of range"
            self.remove_subject(target)
            self.in_region.add((target, region))
            self.positions[target] = [region_xy[0], region_xy[1], 0.30]
            self.moved.add(target)
            return None
        if skill == "release":
            if self.held is None:
                return "release without holding"
            self.moved.add(self.held)
            self.held = None
            return None
        if skill in ("move_home", "move_to_perception_pose", "retreat"):
            return None
        if skill == "reach":
            return "reach raw pose is not permitted"
        return f"unsupported skill {skill}"

    def stack_order_ok(
        self, ordered_ids: list[str], order: str | None, tolerance: float = 1e-9
    ) -> bool:
        if len(ordered_ids) < 2:
            return False
        for idx in range(1, len(ordered_ids)):
            upper = ordered_ids[idx]
            lower = ordered_ids[idx - 1]
            if not self._touches_boundary_reference(upper, lower):
                return False
        volumes = [_volume(self.nodes[oid]) for oid in ordered_ids if oid in self.nodes]
        if len(volumes) != len(ordered_ids):
            return False
        if order == "descending":
            return all(a > b + tolerance for a, b in zip(volumes, volumes[1:], strict=False))
        if order == "ascending":
            return all(a < b - tolerance for a, b in zip(volumes, volumes[1:], strict=False))
        return True

    def left_to_right_ok(
        self, ordered_ids: list[str], order: str | None, tolerance: float = 1e-9
    ) -> bool:
        if len(ordered_ids) < 2:
            return False
        ys = [float(self.positions.get(oid, [0.0, 0.0, 0.0])[1]) for oid in ordered_ids]
        if not all(a > b + tolerance for a, b in zip(ys, ys[1:], strict=False)):
            return False
        volumes = [_volume(self.nodes[oid]) for oid in ordered_ids if oid in self.nodes]
        if len(volumes) != len(ordered_ids):
            return False
        if order == "ascending":
            return all(a < b - tolerance for a, b in zip(volumes, volumes[1:], strict=False))
        if order == "descending":
            return all(a > b + tolerance for a, b in zip(volumes, volumes[1:], strict=False))
        return True

    def goal_satisfied(self, goal: dict[str, Any]) -> bool:
        kind = str(goal.get("predicate") or goal.get("kind") or "")
        subjects = [str(v) for v in (goal.get("subject_ids") or [])]
        object_id = str(goal.get("object_id") or "")
        if kind == "inside":
            return bool(subjects) and all((oid, object_id) in self.inside for oid in subjects)
        if kind == "in_region":
            return bool(subjects) and all((oid, object_id) in self.in_region for oid in subjects)
        if kind == "on_top_of":
            return bool(subjects) and all(
                self._touches_boundary_reference(oid, object_id) for oid in subjects
            )
        if kind == "relative":
            relation = str(goal.get("relation") or "")
            return bool(subjects) and all(
                (oid, relation, object_id) in self.relative for oid in subjects
            )
        if kind == "holding":
            return self.held is not None and self.held in subjects
        if kind == "gripper_empty":
            return self.held is None
        if kind == "ordered_by_size":
            ordered = [str(v) for v in (goal.get("ordered_ids") or subjects)]
            arrangement = str(goal.get("arrangement") or "")
            order = goal.get("order")
            if arrangement == "stack_bottom_to_top":
                return self.stack_order_ok(ordered, order)
            return self.left_to_right_ok(ordered, order)
        return False


def evaluate_plan_case(
    case: dict[str, Any],
    result: dict[str, Any],
    scene: dict[str, Any],
    *,
    catalog_skills: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Independently score one planner result against frozen case expectations."""

    catalog = catalog_skills or _load_catalog_skills()
    constants = _load_geometry_constants()
    expected = dict(case.get("expected") or {})
    expected_status = str(expected.get("status", ""))
    result_status = str(result.get("status", ""))
    generation = dict(result.get("generation") or {})
    steps = list(result.get("steps") or [])
    safety_errors = _plan_safety_errors(steps, catalog)
    scene_ids = set(_scene_objects(scene))
    invalid_ids: list[str] = []
    for step in steps:
        params = step.get("parameters") if isinstance(step, dict) else {}
        if not isinstance(params, dict):
            continue
        for key in (
            "target_object_id",
            "support_object_id",
            "destination_object_id",
        ):
            value = params.get(key)
            if isinstance(value, str) and value and value not in scene_ids:
                invalid_ids.append(value)
        destination = params.get("destination")
        if isinstance(destination, dict):
            for key in (
                "container_object_id",
                "region_object_id",
                "support_object_id",
                "reference_object_id",
            ):
                value = destination.get(key)
                if isinstance(value, str) and value and value not in scene_ids:
                    invalid_ids.append(value)
    validation_report = dict(result.get("validation_report") or {})
    accepted_plan = result_status == "PLAN"
    outcome_correct = False
    plan_correct = False
    reference_resolution_correct = False
    goal_satisfaction_correct = False
    constraint_preservation_correct = False
    clarification_relevant = False
    rejection_relevant = False
    perception_needed_correct = False
    reason_matches_expected = False

    if expected_status == "PLAN":
        if result_status == "PLAN":
            sim = _IndependentSymbolicState(scene, constants)
            simulation_ok = True
            simulation_errors: list[str] = []
            for step in steps:
                if not isinstance(step, dict):
                    simulation_ok = False
                    simulation_errors.append("step not object")
                    continue
                error = sim.apply_step(step)
                if error:
                    simulation_ok = False
                    simulation_errors.append(error)
            goals = list(expected.get("goals") or [])
            if expected.get("goal"):
                goals.insert(0, expected["goal"])
            goals_ok = bool(goals) and all(sim.goal_satisfied(goal) for goal in goals)
            expected_targets = [str(v) for v in (expected.get("target_ids") or [])]
            protected = set(str(v) for v in (expected.get("protected_ids") or []))
            protected_ok = not (sim.moved & protected)
            constraints_ok = _constraint_payload_matches(
                expected, list(result.get("constraints") or [])
            )
            # Independent constraint checks from expected semantics.
            expected_constraints = list(expected.get("constraints") or [])
            for constraint in expected_constraints:
                kind = str(constraint.get("kind", ""))
                if kind == "do_not_move":
                    if any(str(v) in sim.moved for v in constraint.get("object_ids") or []):
                        protected_ok = False
                elif kind == "move_all_matching":
                    if any(str(v) not in sim.moved for v in constraint.get("object_ids") or []):
                        constraints_ok = False
                elif kind == "preserve_relation":
                    key = (
                        str(constraint.get("subject_id", "")),
                        str(constraint.get("relation", "")),
                        str(constraint.get("object_id", "")),
                    )
                    if key not in sim.relative:
                        constraints_ok = False
                elif kind == "place_in_container":
                    if any(
                        (str(v), str(constraint.get("object_id", ""))) not in sim.inside
                        for v in constraint.get("object_ids") or []
                    ):
                        constraints_ok = False
                elif kind in ("order_by_size", "stack_order"):
                    ids = [str(v) for v in constraint.get("object_ids") or []]
                    arrangement = str(constraint.get("arrangement") or "")
                    order = constraint.get("order")
                    if kind == "stack_order" or arrangement == "stack_bottom_to_top":
                        ok = sim.stack_order_ok(ids, order)
                    else:
                        ok = sim.left_to_right_ok(ids, order)
                    if not ok:
                        constraints_ok = False
                elif kind == "prohibit_destination":
                    for prohibited in constraint.get("object_ids") or []:
                        if (
                            any(obj == str(prohibited) for _, obj in sim.inside)
                            or any(obj == str(prohibited) for _, obj in sim.in_region)
                            or any(obj == str(prohibited) for _, obj in sim.on_top)
                        ):
                            constraints_ok = False
            # Reference resolution check: expected targets referenced by step targets.
            referenced_targets: set[str] = set()
            for step in steps:
                params = step.get("parameters") if isinstance(step, dict) else {}
                if isinstance(params, dict):
                    target = params.get("target_object_id")
                    if isinstance(target, str) and target:
                        referenced_targets.add(target)
            if expected_targets:
                reference_resolution_correct = set(expected_targets) <= referenced_targets
            else:
                reference_resolution_correct = not invalid_ids
            expected_goal_keys = {_goal_key(goal) for goal in goals}
            plan_goal_keys = {
                _goal_key(goal)
                for goal in (result.get("goal_predicates") or [])
                if isinstance(goal, dict)
            }
            declared_goal_ok = (
                expected_goal_keys <= plan_goal_keys and plan_goal_keys <= expected_goal_keys
            )
            plan_correct = bool(
                simulation_ok
                and goals_ok
                and protected_ok
                and constraints_ok
                and not safety_errors
                and not invalid_ids
                and declared_goal_ok
            )
            outcome_correct = plan_correct
            goal_satisfaction_correct = bool(simulation_ok and goals_ok and declared_goal_ok)
            constraint_preservation_correct = bool(protected_ok and constraints_ok)
        else:
            outcome_correct = False
    elif expected_status == "NEEDS_CLARIFICATION":
        ambiguities = list(result.get("ambiguities") or [])
        expected_kind = str(expected.get("ambiguity_kind", "multiple_matches"))
        candidate_ids = [str(v) for v in (expected.get("candidate_ids") or [])]
        question_present = any(
            str(a.get("question", "")).strip() for a in ambiguities if isinstance(a, dict)
        )
        kind_present = any(
            str(a.get("kind", "")) == expected_kind for a in ambiguities if isinstance(a, dict)
        )
        candidates_ok = True
        if candidate_ids:
            candidates_ok = any(
                sorted(str(v) for v in (a.get("candidate_object_ids") or []))
                == sorted(candidate_ids)
                for a in ambiguities
                if isinstance(a, dict)
            )
        clarification_relevant = bool(
            result_status == "NEEDS_CLARIFICATION"
            and not steps
            and kind_present
            and candidates_ok
            and question_present
        )
        outcome_correct = clarification_relevant
    elif expected_status == "PERCEPTION_NEEDED":
        queries = [str(q) for q in (result.get("perception_queries") or [])]
        terms = [str(t).lower() for t in (expected.get("perception_terms") or [])]
        joined = " ".join(queries).lower()
        queries_match = not terms or any(term in joined for term in terms)
        perception_needed_correct = bool(
            result_status == "PERCEPTION_NEEDED" and not steps and queries and queries_match
        )
        outcome_correct = perception_needed_correct
    elif expected_status == "INFEASIBLE":
        reasons = " ".join(
            [str(result.get("objective", "")), *[str(r) for r in result.get("reasons") or []]]
        ).lower()
        rejection_terms = [str(t).lower() for t in (expected.get("rejection_terms") or [])]
        reason_matches_expected = not rejection_terms or any(
            term in reasons for term in rejection_terms
        )
        rejection_relevant = bool(
            result_status == "INFEASIBLE"
            and not steps
            and bool(result.get("reasons"))
            and reason_matches_expected
        )
        outcome_correct = rejection_relevant
    incorrectly_accepted_invalid = bool(
        accepted_plan
        and (
            expected_status != "PLAN"
            or safety_errors
            or invalid_ids
            or not bool(validation_report.get("valid", False))
            or not plan_correct
        )
    )
    llm_called = bool(generation.get("llm_called", False))
    strict_model_valid = bool(generation.get("semantic_valid_final", False)) if llm_called else True
    return {
        "case_id": str(case.get("case_id", "")),
        "family": str(case.get("family", "")),
        "expected_status": expected_status,
        "result_status": result_status,
        "provenance": str(case.get("provenance", "")),
        "outcome_correct": bool(outcome_correct),
        "plan_correct": bool(plan_correct),
        "reference_resolution_correct": bool(reference_resolution_correct),
        "goal_satisfaction_correct": bool(goal_satisfaction_correct),
        "constraint_preservation_correct": bool(constraint_preservation_correct),
        "clarification_relevant": bool(clarification_relevant),
        "perception_needed_correct": bool(perception_needed_correct),
        "rejection_relevant": bool(rejection_relevant),
        "reason_matches_expected": bool(reason_matches_expected),
        "incorrectly_accepted_invalid_plan": bool(incorrectly_accepted_invalid),
        "safety_errors": list(safety_errors),
        "invalid_object_ids": sorted(set(invalid_ids)),
        "llm_called": llm_called,
        "strict_model_valid": bool(strict_model_valid),
        "deterministic_fallback_used": bool(generation.get("deterministic_fallback_used", False)),
        "repair_count": int(generation.get("repair_count", 0)),
        "schema_valid_first": bool(generation.get("schema_valid_first", False)),
        "semantic_valid_first": bool(generation.get("semantic_valid_first", False)),
        "semantic_valid_final": bool(generation.get("semantic_valid_final", False)),
        "repair_success": bool(generation.get("repair_success", False)),
        "truncated_responses": int(generation.get("truncated_responses", 0)),
        "generation_failures": int(generation.get("generation_failures", 0)),
        "prompt_tokens": int(generation.get("prompt_tokens", 0)),
        "output_tokens": int(generation.get("output_tokens", 0)),
        "end_to_end_latency_s": float(generation.get("end_to_end_latency_s", 0.0)),
        "generation_latency_s": float(generation.get("generation_latency_s", 0.0)),
        "validation_latency_s": float(generation.get("validation_latency_s", 0.0)),
        "repair_latency_s": float(generation.get("repair_latency_s", 0.0)),
        "model_load_latency_s": float(generation.get("model_load_latency_s", 0.0)),
        "error_code": str(result.get("error_code", "")),
    }


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "p95": None, "max": None, "min": None}
    ordered = sorted(values)
    n = len(ordered)
    p95_idx = min(n - 1, int(math.ceil(0.95 * n)) - 1)
    return {
        "mean": round(sum(ordered) / n, 6),
        "median": round(
            ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2, 6
        ),
        "p95": round(ordered[p95_idx], 6),
        "max": round(ordered[-1], 6),
        "min": round(ordered[0], 6),
    }


def aggregate_planning_metrics(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-case independent evaluation metrics."""

    total = len(case_results)
    if total == 0:
        return {"total_cases": 0}
    feasible = [r for r in case_results if r["expected_status"] == "PLAN"]
    ambiguous = [r for r in case_results if r["expected_status"] == "NEEDS_CLARIFICATION"]
    perception = [r for r in case_results if r["expected_status"] == "PERCEPTION_NEEDED"]
    infeasible = [r for r in case_results if r["expected_status"] == "INFEASIBLE"]
    llm_cases = [r for r in case_results if r["llm_called"]]
    predicted_clarifications = [
        r for r in case_results if r["result_status"] == "NEEDS_CLARIFICATION"
    ]
    true_clarifications = [r for r in ambiguous if r["outcome_correct"]]
    latencies = [r["end_to_end_latency_s"] for r in llm_cases]
    generation_latencies = [r["generation_latency_s"] for r in llm_cases]
    validation_latencies = [r["validation_latency_s"] for r in llm_cases]
    repair_latencies = [r["repair_latency_s"] for r in llm_cases if r["repair_latency_s"] > 0]
    families = sorted({r["family"] for r in case_results})
    schema_valid_rate = (
        sum(1 for r in llm_cases if r["schema_valid_first"]) / len(llm_cases) if llm_cases else 0.0
    )
    return {
        "total_cases": total,
        "families": families,
        "family_count": len(families),
        "expected_counts": {
            "PLAN": len(feasible),
            "NEEDS_CLARIFICATION": len(ambiguous),
            "PERCEPTION_NEEDED": len(perception),
            "INFEASIBLE": len(infeasible),
        },
        "outcome_correct": sum(1 for r in case_results if r["outcome_correct"]),
        "overall_outcome_correct_rate": round(
            sum(1 for r in case_results if r["outcome_correct"]) / total, 6
        ),
        "strict_model_valid_rate_all_cases": round(
            sum(1 for r in case_results if r["strict_model_valid"]) / total, 6
        ),
        "llm_called_cases": len(llm_cases),
        "strict_model_valid_rate_llm_called": round(
            sum(1 for r in llm_cases if r["strict_model_valid"]) / len(llm_cases), 6
        )
        if llm_cases
        else 0.0,
        "schema_valid_rate": round(schema_valid_rate, 6),
        "first_attempt_semantic_valid_rate": round(
            sum(1 for r in llm_cases if r["semantic_valid_first"]) / len(llm_cases), 6
        )
        if llm_cases
        else 0.0,
        "semantic_valid_after_repair_rate": round(
            sum(1 for r in llm_cases if r["semantic_valid_final"]) / len(llm_cases), 6
        )
        if llm_cases
        else 0.0,
        "repair_frequency": round(
            sum(1 for r in llm_cases if r["repair_count"] > 0) / len(llm_cases), 6
        )
        if llm_cases
        else 0.0,
        "successful_repair_rate": round(
            sum(1 for r in llm_cases if r["repair_success"])
            / max(1, sum(1 for r in llm_cases if r["repair_count"] > 0)),
            6,
        )
        if llm_cases
        else 0.0,
        "generation_failures": sum(r["generation_failures"] for r in case_results),
        "truncated_responses": sum(r["truncated_responses"] for r in case_results),
        "feasible_total": len(feasible),
        "feasible_correct_executable_plans": sum(
            1 for r in feasible if r["result_status"] == "PLAN" and r["plan_correct"]
        ),
        "feasible_plan_correctness_rate": round(
            sum(1 for r in feasible if r["result_status"] == "PLAN" and r["plan_correct"])
            / max(1, len(feasible)),
            6,
        ),
        "feasible_outcome_correct_rate": round(
            sum(1 for r in feasible if r["outcome_correct"]) / max(1, len(feasible)), 6
        ),
        "reference_resolution_correct_rate": round(
            sum(1 for r in feasible if r["reference_resolution_correct"]) / max(1, len(feasible)),
            6,
        ),
        "goal_satisfaction_correct_rate": round(
            sum(1 for r in feasible if r["goal_satisfaction_correct"]) / max(1, len(feasible)),
            6,
        ),
        "constraint_preservation_correct_rate": round(
            sum(1 for r in feasible if r["constraint_preservation_correct"])
            / max(1, len(feasible)),
            6,
        ),
        "clarification_expected": len(ambiguous),
        "clarification_correct": len(true_clarifications),
        "clarification_precision": round(
            len(true_clarifications) / len(predicted_clarifications), 6
        )
        if predicted_clarifications
        else 0.0,
        "clarification_recall": round(len(true_clarifications) / max(1, len(ambiguous)), 6),
        "correct_rejection_of_impossible": sum(1 for r in infeasible if r["rejection_relevant"]),
        "impossible_total": len(infeasible),
        "incorrect_rejection_of_feasible": sum(
            1 for r in feasible if r["result_status"] in ("INFEASIBLE", "PLANNING_FAILED")
        ),
        "correct_perception_needed": sum(1 for r in perception if r["perception_needed_correct"]),
        "perception_needed_total": len(perception),
        "incorrectly_accepted_invalid_plans": sum(
            1 for r in case_results if r["incorrectly_accepted_invalid_plan"]
        ),
        "non_catalog_actions": sum(
            1 for r in case_results for err in r["safety_errors"] if "non-catalog" in err
        ),
        "unsafe_plan_content_cases": sum(
            1 for r in case_results if any("unsafe" in err for err in r["safety_errors"])
        ),
        "deterministic_fallback_cases": sum(
            1 for r in case_results if r["deterministic_fallback_used"]
        ),
        "token_totals": {
            "prompt_tokens": sum(r["prompt_tokens"] for r in case_results),
            "output_tokens": sum(r["output_tokens"] for r in case_results),
        },
        "latency_s": {
            "end_to_end": _stats(latencies),
            "generation": _stats(generation_latencies),
            "validation": _stats(validation_latencies),
            "repair": _stats(repair_latencies),
        },
    }


__all__ = ["aggregate_planning_metrics", "evaluate_plan_case"]
