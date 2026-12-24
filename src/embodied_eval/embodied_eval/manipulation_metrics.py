"""Independent evaluator-only physical checks for live manipulation families.

This module is part of the privileged evaluation boundary (D7).  It consumes
evaluator snapshots produced from the evaluation-only ground-truth service and
returns deterministic physical pass/fail evidence; it must never be imported by
autonomous manipulation packages.
"""

from __future__ import annotations

import math
from typing import Any

DEFAULT_TOLERANCES: dict[str, dict[str, float]] = {
    "container_pick_place": {
        "min_lift_m": 0.05,
        "min_transport_m": 0.05,
        "container_xy_tolerance_m": 0.010,
        "container_floor_lower_m": 0.015,
        "container_floor_upper_m": 0.040,
        "max_settle_drift_m": 0.012,
        "max_other_displacement_m": 0.030,
        "max_speed_m_s": 0.05,
    },
    "region_placement": {
        "min_lift_m": 0.05,
        "min_transport_m": 0.05,
        "container_xy_tolerance_m": 0.010,
        "max_settle_drift_m": 0.012,
        "max_other_displacement_m": 0.030,
        "max_speed_m_s": 0.05,
    },
    "relative_placement": {
        "relation_tolerance_m": 0.005,
        "near_distance_m": 0.16,
        "min_target_displacement_m": 0.030,
        "same_table_z_tolerance_m": 0.10,
        "max_settle_drift_m": 0.012,
        "max_reference_displacement_m": 0.020,
        "max_other_displacement_m": 0.030,
        "max_speed_m_s": 0.05,
    },
    "two_block_stack": {
        "z_support_tolerance_m": 0.020,
        "min_footprint_overlap_fraction": 0.50,
        "max_tilt_rad": 0.35,
        "min_target_displacement_m": 0.020,
        "max_settle_drift_m": 0.012,
        "max_support_displacement_m": 0.020,
        "max_other_displacement_m": 0.030,
        "max_speed_m_s": 0.05,
    },
    "three_block_stack": {
        "z_support_tolerance_m": 0.020,
        "min_footprint_overlap_fraction": 0.50,
        "max_tilt_rad": 0.35,
        "min_target_displacement_m": 0.020,
        "max_settle_drift_m": 0.012,
        "max_support_displacement_m": 0.020,
        "max_other_displacement_m": 0.030,
        "max_speed_m_s": 0.05,
    },
    "push_region": {
        "min_displacement_m": 0.020,
        "region_tolerance_m": 0.005,
        "max_lateral_deviation_m": 0.050,
        "max_other_displacement_m": 0.030,
        "max_settle_drift_m": 0.012,
        "max_speed_m_s": 0.05,
    },
    "grasp_slip_stress": {
        "max_final_lift_m": 0.040,
        "max_final_horizontal_drift_m": 0.050,
        "max_settle_drift_m": 0.012,
        "max_speed_m_s": 0.05,
    },
}


class EvaluationError(ValueError):
    """Structured evaluator input/selection error."""


def _vec3(value: Any, *, name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise EvaluationError(f"{name} must have three components")
    out = [float(v) for v in value]
    if not all(math.isfinite(v) for v in out):
        raise EvaluationError(f"{name} contains non-finite values")
    return out


def _quat_xyzw(value: Any) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return [0.0, 0.0, 0.0, 1.0]
    q = [float(v) for v in value]
    if not all(math.isfinite(v) for v in q):
        return [0.0, 0.0, 0.0, 1.0]
    norm = math.sqrt(sum(v * v for v in q))
    if norm <= 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [v / norm for v in q]


def _yaw(q: list[float]) -> float:
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _tilt(q: list[float]) -> float:
    x, y, z, w = q
    # World z component of the body's local z axis.
    z_world = 1.0 - 2.0 * (x * x + y * y)
    return float(math.acos(max(-1.0, min(1.0, z_world))))


def _object_map(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if not isinstance(snapshot, dict):
        raise EvaluationError("snapshot must be a mapping")
    if not bool(snapshot.get("success", False)):
        raise EvaluationError(f"ground-truth snapshot unavailable: {snapshot.get('message', '')}")
    result: dict[str, dict[str, Any]] = {}
    for obj in snapshot.get("objects", []) or []:
        if not isinstance(obj, dict) or not obj.get("object_id"):
            continue
        pose = obj.get("pose") if isinstance(obj.get("pose"), dict) else {}
        position = _vec3(
            pose.get("position_m", [0.0, 0.0, 0.0]), name=f"{obj['object_id']}.position_m"
        )
        orientation = _quat_xyzw(pose.get("orientation_xyzw", [0.0, 0.0, 0.0, 1.0]))
        geometry = dict(obj.get("geometry", {}) or {})
        velocity = dict(obj.get("velocity", {}) or {})
        label = str(obj.get("label", "")).replace(" ", "_").lower()
        result[str(obj["object_id"])] = {
            **obj,
            "object_id": str(obj["object_id"]),
            "label": label,
            "category": str(obj.get("category", "")).lower(),
            "color": str(obj.get("color", "")).lower(),
            "position_m": position,
            "orientation_xyzw": orientation,
            "geometry": geometry,
            "velocity": velocity,
            "static": bool(obj.get("static", False)),
        }
    return result


def select_ground_truth_object(
    snapshot: dict[str, Any], selector: dict[str, Any]
) -> dict[str, Any]:
    objects = list(_object_map(snapshot).values())
    category = str(selector.get("category", "") or "").lower()
    color = str(selector.get("color", "") or "").lower()
    label_contains = str(selector.get("label_contains", "") or "").lower().replace("_", " ")
    require_static = selector.get("static")
    candidates = []
    for obj in objects:
        if category and obj["category"] != category:
            continue
        if color and obj["color"] != color:
            continue
        if label_contains and label_contains not in obj["label"].replace("_", " "):
            continue
        if require_static is not None and bool(obj["static"]) != bool(require_static):
            continue
        candidates.append(obj)
    if len(candidates) != 1:
        raise EvaluationError(
            f"expected exactly one ground-truth object for selector {selector!r}, "
            f"matched {[item['object_id'] for item in candidates]}"
        )
    return candidates[0]


def select_ground_truth_region(
    snapshot: dict[str, Any], selector: dict[str, Any]
) -> dict[str, Any]:
    regions = [
        dict(item) for item in (snapshot.get("target_regions", []) or []) if isinstance(item, dict)
    ]
    color = str(selector.get("color", "") or "").lower()
    name_contains = str(selector.get("name_contains", "") or "").lower()
    candidates = []
    for region in regions:
        region_color = str(region.get("color_name", region.get("color", "")) or "").lower()
        region_name = str(region.get("name", "") or "").lower()
        if color and region_color != color:
            continue
        if name_contains and name_contains not in region_name:
            continue
        candidates.append(region)
    if len(candidates) != 1:
        raise EvaluationError(
            f"expected exactly one ground-truth region for selector {selector!r}, "
            f"matched {[item.get('name') for item in candidates]}"
        )
    region = candidates[0]
    center = region.get("center_m", [0.0, 0.0, 0.0])
    if len(center) < 2:
        raise EvaluationError("target region center_m must have at least two components")
    size = region.get("size_m", [0.0, 0.0])
    if len(size) < 2 or float(size[0]) <= 0.0 or float(size[1]) <= 0.0:
        raise EvaluationError("target region size_m must be positive")
    return {
        **region,
        "center_xy": [float(center[0]), float(center[1])],
        "size_xy": [float(size[0]), float(size[1])],
    }


def _object_extents(obj: dict[str, Any]) -> list[float]:
    geometry = obj.get("geometry", {})
    kind = str(geometry.get("kind", "")).lower()
    if kind in ("box", "open_box", "tray", "obstacle"):
        size = geometry.get("size")
        if isinstance(size, (list, tuple)) and len(size) == 3:
            return [float(size[0]), float(size[1]), float(size[2])]
    if kind in ("cylinder", "hollow_cup"):
        radius = float(geometry.get("radius", geometry.get("outer_radius", 0.0)))
        height = float(geometry.get("height", 0.0))
        if radius > 0.0 and height > 0.0:
            return [2.0 * radius, 2.0 * radius, height]
    if kind == "sphere":
        radius = float(geometry.get("radius", 0.0))
        if radius > 0.0:
            return [2.0 * radius, 2.0 * radius, 2.0 * radius]
    raise EvaluationError(
        f"unsupported or incomplete geometry for evaluator object {obj.get('object_id')}: {geometry!r}"
    )


def _footprint_corners(obj: dict[str, Any]) -> list[tuple[float, float]]:
    ex, ey, _ = _object_extents(obj)
    hx, hy = ex / 2.0, ey / 2.0
    angle = _yaw(obj["orientation_xyzw"])
    ca, sa = math.cos(angle), math.sin(angle)
    x, y = obj["position_m"][0], obj["position_m"][1]
    corners = []
    for sx, sy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
        corners.append((x + sx * ca - sy * sa, y + sx * sa + sy * ca))
    return corners


def _half_extent_y(obj: dict[str, Any]) -> float:
    corners = _footprint_corners(obj)
    ys = [p[1] for p in corners]
    return 0.5 * (max(ys) - min(ys))


def _half_extent_x(obj: dict[str, Any]) -> float:
    corners = _footprint_corners(obj)
    xs = [p[0] for p in corners]
    return 0.5 * (max(xs) - min(xs))


def _relative_relation_satisfied(
    target: dict[str, Any],
    reference: dict[str, Any],
    relation: str,
    tolerance: float,
    *,
    near_distance_m: float = 0.16,
) -> bool:
    tx, ty = float(target["position_m"][0]), float(target["position_m"][1])
    rx, ry = float(reference["position_m"][0]), float(reference["position_m"][1])
    normalized = str(relation or "left_of").lower()
    if normalized == "left_of":
        return ty - _half_extent_y(target) >= ry + _half_extent_y(reference) - tolerance
    if normalized == "right_of":
        return ty + _half_extent_y(target) <= ry - _half_extent_y(reference) + tolerance
    if normalized == "in_front_of":
        # D9: +x is forward/away from the robot, so "in front of" is closer to the robot.
        return tx + _half_extent_x(target) <= rx - _half_extent_x(reference) + tolerance
    if normalized == "behind":
        return tx - _half_extent_x(target) >= rx + _half_extent_x(reference) - tolerance
    if normalized == "near":
        return math.hypot(tx - rx, ty - ry) <= near_distance_m + tolerance
    raise EvaluationError(f"unsupported relative relation {relation!r}")


def _stack_pair_satisfied(
    upper: dict[str, Any],
    lower: dict[str, Any],
    *,
    z_tolerance: float,
    min_overlap: float,
    max_tilt: float,
) -> bool:
    upper_h = _object_extents(upper)[2]
    lower_h = _object_extents(lower)[2]
    upper_bottom = float(upper["position_m"][2]) - upper_h / 2.0
    lower_top = float(lower["position_m"][2]) + lower_h / 2.0
    overlap = _footprint_overlap_fraction(upper, lower)
    upper_tilt = _tilt(upper["orientation_xyzw"])
    lower_tilt = _tilt(lower["orientation_xyzw"])
    return bool(
        abs(upper_bottom - lower_top) <= z_tolerance
        and float(upper["position_m"][2]) > float(lower["position_m"][2])
        and overlap >= min_overlap
        and max(upper_tilt, lower_tilt) <= max_tilt
    )


def _finalize_checks(
    result: dict[str, Any],
    checks: dict[str, bool],
    failures: list[str],
    *,
    initial_goal_satisfied: bool,
    required_state_change_observed: bool,
) -> None:
    # Goal satisfaction is evaluated independently from motion/validity guard
    # checks so an invalid/pre-satisfied benchmark case still reports whether
    # the final state met the geometric goal predicates.
    goal_check_names = {
        "inside_container_xy",
        "on_container_floor",
        "inside_marked_region_xy",
        "left_of_relationship",
        "right_of_relationship",
        "in_front_of_relationship",
        "behind_relationship",
        "near_relationship",
        "relation_satisfied",
        "target_on_support_supported",
        "target_on_support_footprint_overlap",
        "target_on_support_upright",
        "second_target_on_target_supported",
        "second_target_on_target_footprint_overlap",
        "second_target_on_target_upright",
        "stacking_order_preserved",
        "final_region_containment",
    }
    present_goal_checks = [bool(value) for key, value in checks.items() if key in goal_check_names]
    final_goal_satisfied = bool(present_goal_checks) and all(present_goal_checks)
    _check(
        checks,
        failures,
        "goal_not_pre_satisfied",
        not initial_goal_satisfied,
        "goal already satisfied at initial snapshot (pre_satisfied_goal)",
    )
    _check(
        checks,
        failures,
        "required_state_change_observed",
        bool(required_state_change_observed),
        "no required physical state change observed",
    )
    result["metrics"].update(
        {
            "initial_goal_satisfied": bool(initial_goal_satisfied),
            "pre_satisfied_goal": bool(initial_goal_satisfied),
            "required_state_change_observed": bool(required_state_change_observed),
            "final_goal_satisfied": bool(final_goal_satisfied),
        }
    )
    result["final_goal_satisfied"] = bool(final_goal_satisfied)
    result["pre_satisfied_goal"] = bool(initial_goal_satisfied)
    result["required_state_change_observed"] = bool(required_state_change_observed)
    result["success"] = bool(all(bool(value) for value in checks.values()))


def _polygon_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    area = 0.0
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        area += point[0] * next_point[1] - next_point[0] * point[1]
    return abs(area) * 0.5


def _clip_polygon(
    subject: list[tuple[float, float]], clip: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    def inside(point: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> bool:
        return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]) >= -1e-12

    def intersection(
        p1: tuple[float, float],
        p2: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> tuple[float, float]:
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = a
        x4, y4 = b
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) <= 1e-15:
            return p2
        px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
        py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
        return (px, py)

    output = list(subject)
    clip_oriented = clip
    if _signed_area(clip_oriented) < 0:
        clip_oriented = list(reversed(clip_oriented))
    for index, a in enumerate(clip_oriented):
        b = clip_oriented[(index + 1) % len(clip_oriented)]
        current = output
        output = []
        if not current:
            break
        previous = current[-1]
        for point in current:
            if inside(point, a, b):
                if not inside(previous, a, b):
                    output.append(intersection(previous, point, a, b))
                output.append(point)
            elif inside(previous, a, b):
                output.append(intersection(previous, point, a, b))
            previous = point
    return output


def _signed_area(points: list[tuple[float, float]]) -> float:
    area = 0.0
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        area += point[0] * next_point[1] - next_point[0] * point[1]
    return area * 0.5


def _footprint_overlap_fraction(upper: dict[str, Any], lower: dict[str, Any]) -> float:
    upper_poly = _footprint_corners(upper)
    lower_poly = _footprint_corners(lower)
    intersection = _clip_polygon(upper_poly, lower_poly)
    intersection_area = _polygon_area(intersection)
    upper_area = _polygon_area(upper_poly)
    lower_area = _polygon_area(lower_poly)
    denominator = min(upper_area, lower_area)
    return float(intersection_area / denominator) if denominator > 0.0 else 0.0


def _horizontal_distance(a: dict[str, Any] | list[float], b: dict[str, Any] | list[float]) -> float:
    pa = a["position_m"] if isinstance(a, dict) else a
    pb = b["position_m"] if isinstance(b, dict) else b
    return float(math.hypot(pa[0] - pb[0], pa[1] - pb[1]))


def _distance(a: list[float], b: list[float]) -> float:
    return float(math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b, strict=False))))


def _max_speed(obj: dict[str, Any]) -> float:
    velocity = obj.get("velocity", {}) if isinstance(obj.get("velocity"), dict) else {}
    linear = velocity.get("linear_m_s", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0]
    angular = velocity.get("angular_rad_s", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0]
    lin = math.sqrt(sum(float(v) ** 2 for v in linear)) if len(linear) >= 3 else 0.0
    ang = math.sqrt(sum(float(v) ** 2 for v in angular)) if len(angular) >= 3 else 0.0
    return float(max(lin, ang * 0.1))


def _check(
    checks: dict[str, Any],
    failures: list[str],
    name: str,
    condition: bool,
    detail: str = "",
) -> bool:
    checks[name] = bool(condition)
    if not condition and detail:
        failures.append(f"{name}: {detail}")
    return bool(condition)


def _other_displacements(
    initial: dict[str, dict[str, Any]],
    final: dict[str, dict[str, Any]],
    excluded_ids: set[str],
) -> dict[str, float]:
    out: dict[str, float] = {}
    for object_id, before in initial.items():
        if object_id in excluded_ids or bool(before.get("static", False)):
            continue
        after = final.get(object_id)
        if after is None:
            continue
        out[object_id] = _distance(before["position_m"], after["position_m"])
    return out


def _target_trace_max_z(samples: list[dict[str, Any]] | None, object_id: str) -> float | None:
    if not samples:
        return None
    maximum: float | None = None
    for sample in samples:
        try:
            objects = _object_map(sample)
        except EvaluationError:
            continue
        obj = objects.get(object_id)
        if obj is not None:
            z = float(obj["position_m"][2])
            maximum = z if maximum is None else max(maximum, z)
    return maximum


def _settle_checks(
    checks: dict[str, Any],
    failures: list[str],
    *,
    final: dict[str, dict[str, Any]],
    settled: dict[str, dict[str, Any]] | None,
    watched_ids: list[str],
    max_drift_m: float,
    max_speed_m_s: float,
    prefix: str = "",
) -> None:
    if settled is None:
        _check(
            checks,
            failures,
            f"{prefix}settled_snapshot_available",
            False,
            "missing settled snapshot",
        )
        return
    drifts: dict[str, float] = {}
    speeds: dict[str, float] = {}
    for object_id in watched_ids:
        if object_id not in final or object_id not in settled:
            continue
        drifts[object_id] = _distance(
            final[object_id]["position_m"], settled[object_id]["position_m"]
        )
        speeds[object_id] = _max_speed(settled[object_id])
    checks[f"{prefix}settled_drift_m"] = drifts
    checks[f"{prefix}settled_speeds"] = speeds
    drift_ok = bool(drifts) and max(drifts.values()) <= max_drift_m
    speed_ok = all(value <= max_speed_m_s for value in speeds.values())
    if not drift_ok:
        failures.append(f"{prefix}settle drift {drifts} exceeds {max_drift_m} m")
    if not speed_ok:
        failures.append(f"{prefix}settled speed {speeds} exceeds {max_speed_m_s}")
    checks[f"{prefix}stable_after_settling"] = bool(drift_ok and speed_ok)


def _base_result(
    family: str, selectors: dict[str, Any], tolerances: dict[str, float]
) -> dict[str, Any]:
    return {
        "evaluator": "embodied_eval.manipulation_metrics",
        "family": family,
        "selectors": selectors,
        "tolerances": dict(tolerances),
        "checks": {},
        "metrics": {},
        "failures": [],
        "success": False,
    }


def _prepare(case: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float]]:
    family = str(case.get("family", case.get("kind", "")))
    evaluation = case.get("evaluation", {}) if isinstance(case.get("evaluation"), dict) else {}
    selectors = dict(evaluation.get("selectors", {}) or {})
    tolerances = dict(DEFAULT_TOLERANCES.get(family, {}))
    tolerances.update(
        {str(k): float(v) for k, v in (evaluation.get("tolerances", {}) or {}).items()}
    )
    if not tolerances:
        raise EvaluationError(f"unsupported evaluation family {family!r}")
    return selectors, tolerances


def evaluate_episode(
    case: dict[str, Any],
    *,
    initial_snapshot: dict[str, Any],
    final_snapshot: dict[str, Any],
    settled_snapshot: dict[str, Any] | None = None,
    sample_trace: list[dict[str, Any]] | None = None,
    skill_results: list[dict[str, Any]] | None = None,
    safety: dict[str, Any] | None = None,
) -> dict[str, Any]:
    family = str(case.get("family", case.get("kind", "")))
    if family == "pick_place_container":
        family = "container_pick_place"
    elif family == "pick_place_region":
        family = "region_placement"
    try:
        selectors, tolerances = _prepare({**case, "family": family})
        initial = _object_map(initial_snapshot)
        final = _object_map(final_snapshot)
        settled = _object_map(settled_snapshot) if settled_snapshot is not None else None
        result = _base_result(family, selectors, tolerances)
        checks = result["checks"]
        failures = result["failures"]
        initial_generation = int(initial_snapshot.get("reset_generation", 0))
        final_generation = int(final_snapshot.get("reset_generation", 0))
        generation_ok = initial_generation == final_generation and (
            settled_snapshot is None
            or int(settled_snapshot.get("reset_generation", 0)) == final_generation
        )
        _check(
            checks,
            failures,
            "reset_generation_consistent",
            generation_ok,
            "reset generation changed",
        )
        safety_nominal: bool | None = None
        if safety is not None:
            state = str(safety.get("state", ""))
            estop = bool(safety.get("estop_engaged", False))
            safety_nominal = state == "NOMINAL" and not estop
            _check(
                checks, failures, "safety_nominal", safety_nominal, f"state={state} estop={estop}"
            )

        if family in ("container_pick_place", "region_placement"):
            is_container = family == "container_pick_place"
            target_before = select_ground_truth_object(initial_snapshot, selectors["target"])
            target_after = select_ground_truth_object(final_snapshot, selectors["target"])
            target_id = target_before["object_id"]
            if target_after["object_id"] != target_id:
                raise EvaluationError("target identity changed in ground truth")
            target_final = final.get(target_id) or target_after
            max_z = _target_trace_max_z(sample_trace, target_id)
            lift_m = None if max_z is None else max_z - float(target_before["position_m"][2])
            result["metrics"].update(
                {
                    "target_object_id": target_id,
                    "initial_position_m": target_before["position_m"],
                    "final_position_m": target_final["position_m"],
                    "max_observed_z_m": max_z,
                    "max_lift_m": lift_m,
                    "horizontal_transport_m": _horizontal_distance(target_before, target_final),
                }
            )
            lift_ok = lift_m is not None and lift_m >= tolerances["min_lift_m"]
            _check(
                checks,
                failures,
                "physically_lifted",
                lift_ok,
                f"max observed lift {lift_m!r} m < {tolerances['min_lift_m']} m",
            )
            transport_ok = (
                _horizontal_distance(target_before, target_final) >= tolerances["min_transport_m"]
            )
            _check(
                checks,
                failures,
                "transported",
                transport_ok,
                "target did not move enough horizontally",
            )
            required_state_change_observed = bool(lift_ok and transport_ok)
            dest_selector = selectors.get("destination", {})
            initial_goal_satisfied = False
            if is_container:
                container = select_ground_truth_object(initial_snapshot, dest_selector)
                container_id = container["object_id"]
                container_final = final.get(container_id) or container
                extents = _object_extents(container_final)
                wall = float(container_final["geometry"].get("wall_thickness", 0.0))
                half_x = extents[0] / 2.0 - wall
                half_y = extents[1] / 2.0 - wall
                dx = float(target_final["position_m"][0]) - float(container_final["position_m"][0])
                dy = float(target_final["position_m"][1]) - float(container_final["position_m"][1])
                corners = _footprint_corners(target_final)
                container_x = float(container_final["position_m"][0])
                container_y = float(container_final["position_m"][1])
                tol = float(tolerances["container_xy_tolerance_m"])
                corners_inside = all(
                    abs(px - container_x) <= half_x + tol and abs(py - container_y) <= half_y + tol
                    for px, py in corners
                )
                center_inside = abs(dx) <= half_x + tol and abs(dy) <= half_y + tol
                _check(
                    checks,
                    failures,
                    "inside_container_xy",
                    bool(corners_inside and center_inside),
                    f"target not inside container interior: dx={dx:.4f} dy={dy:.4f}",
                )
                floor_z = float(container_final["position_m"][2]) - extents[2] / 2.0 + wall
                target_h = _object_extents(target_final)[2]
                target_bottom = float(target_final["position_m"][2]) - target_h / 2.0
                floor_ok = (
                    floor_z - float(tolerances["container_floor_lower_m"])
                    <= target_bottom
                    <= floor_z + float(tolerances["container_floor_upper_m"])
                )
                _check(
                    checks,
                    failures,
                    "on_container_floor",
                    floor_ok,
                    f"target bottom {target_bottom:.4f} m vs floor {floor_z:.4f} m",
                )
                # Initial-state goal satisfaction (detect pre-satisfied/trivial case).
                before_corners = _footprint_corners(target_before)
                before_cx = float(container["position_m"][0])
                before_cy = float(container["position_m"][1])
                before_inside = all(
                    abs(px - before_cx) <= half_x + tol and abs(py - before_cy) <= half_y + tol
                    for px, py in before_corners
                ) and (
                    abs(float(target_before["position_m"][0]) - before_cx) <= half_x + tol
                    and abs(float(target_before["position_m"][1]) - before_cy) <= half_y + tol
                )
                before_bottom = (
                    float(target_before["position_m"][2]) - _object_extents(target_before)[2] / 2.0
                )
                before_floor_ok = (
                    floor_z - float(tolerances["container_floor_lower_m"])
                    <= before_bottom
                    <= floor_z + float(tolerances["container_floor_upper_m"])
                )
                initial_goal_satisfied = bool(before_inside and before_floor_ok)
                result["metrics"].update(
                    {
                        "container_object_id": container_id,
                        "container_floor_z_m": floor_z,
                        "target_bottom_z_m": target_bottom,
                        "container_delta_xy_m": [dx, dy],
                        "initial_inside_container_xy": bool(before_inside),
                        "initial_on_container_floor": bool(before_floor_ok),
                    }
                )
                watched = [target_id]
            else:
                region = select_ground_truth_region(initial_snapshot, dest_selector)
                region_center = region["center_xy"]
                region_size = region["size_xy"]
                dx = float(target_final["position_m"][0]) - region_center[0]
                dy = float(target_final["position_m"][1]) - region_center[1]
                tol = float(tolerances["container_xy_tolerance_m"])
                inside = (
                    abs(dx) <= region_size[0] / 2.0 + tol and abs(dy) <= region_size[1] / 2.0 + tol
                )
                _check(
                    checks,
                    failures,
                    "inside_marked_region_xy",
                    inside,
                    f"target not inside region: dx={dx:.4f} dy={dy:.4f}",
                )
                initial_inside = (
                    abs(float(target_before["position_m"][0]) - region_center[0])
                    <= region_size[0] / 2.0 + tol
                    and abs(float(target_before["position_m"][1]) - region_center[1])
                    <= region_size[1] / 2.0 + tol
                )
                initial_goal_satisfied = bool(initial_inside)
                result["metrics"].update(
                    {
                        "region_name": region.get("name", ""),
                        "region_center_xy_m": region_center,
                        "region_size_xy_m": region_size,
                        "region_delta_xy_m": [dx, dy],
                        "initial_inside_marked_region_xy": bool(initial_inside),
                    }
                )
                watched = [target_id]
            watched_all = [target_id]
            _settle_checks(
                checks,
                failures,
                final=final,
                settled=settled,
                watched_ids=watched_all,
                max_drift_m=float(tolerances["max_settle_drift_m"]),
                max_speed_m_s=float(tolerances["max_speed_m_s"]),
            )
            others = _other_displacements(
                initial, final, {target_id} | ({container_id} if is_container else set())
            )
            result["metrics"]["other_displacements_m"] = others
            max_other = max(others.values(), default=0.0)
            _check(
                checks,
                failures,
                "no_unintended_other_movement",
                max_other <= float(tolerances["max_other_displacement_m"]),
                f"other object moved {max_other:.4f} m",
            )
            _finalize_checks(
                result,
                checks,
                failures,
                initial_goal_satisfied=initial_goal_satisfied,
                required_state_change_observed=required_state_change_observed,
            )

        elif family == "relative_placement":
            target_before = select_ground_truth_object(initial_snapshot, selectors["target"])
            reference_before = select_ground_truth_object(initial_snapshot, selectors["reference"])
            target_id = target_before["object_id"]
            reference_id = reference_before["object_id"]
            target_final = final.get(target_id)
            reference_final = final.get(reference_id)
            if target_final is None or reference_final is None:
                raise EvaluationError("target or reference missing from final ground truth")
            relation = str(
                (case.get("evaluation", {}) or {}).get("relation", "left_of") or "left_of"
            ).lower()
            relation_tol = float(tolerances["relation_tolerance_m"])
            near_distance = float(tolerances.get("near_distance_m", 0.16))
            relation_ok = _relative_relation_satisfied(
                target_final,
                reference_final,
                relation,
                relation_tol,
                near_distance_m=near_distance,
            )
            initial_relation_ok = _relative_relation_satisfied(
                target_before,
                reference_before,
                relation,
                relation_tol,
                near_distance_m=near_distance,
            )
            target_disp = _distance(target_before["position_m"], target_final["position_m"])
            target_moved = target_disp >= float(tolerances.get("min_target_displacement_m", 0.030))
            same_table = abs(
                float(target_final["position_m"][2]) - float(reference_final["position_m"][2])
            ) <= float(tolerances["same_table_z_tolerance_m"])
            reference_disp = _distance(
                reference_before["position_m"], reference_final["position_m"]
            )
            others = _other_displacements(initial, final, {target_id, reference_id})
            max_other = max(others.values(), default=0.0)
            result["metrics"].update(
                {
                    "target_object_id": target_id,
                    "reference_object_id": reference_id,
                    "relation": relation,
                    "initial_relation_satisfied": bool(initial_relation_ok),
                    "initial_target_position_m": target_before["position_m"],
                    "final_target_position_m": target_final["position_m"],
                    "final_reference_position_m": reference_final["position_m"],
                    "target_displacement_m": target_disp,
                    "delta_xy_m": [
                        float(target_final["position_m"][0])
                        - float(reference_final["position_m"][0]),
                        float(target_final["position_m"][1])
                        - float(reference_final["position_m"][1]),
                    ],
                    "target_half_extent_y_m": _half_extent_y(target_final),
                    "reference_half_extent_y_m": _half_extent_y(reference_final),
                    "reference_displacement_m": reference_disp,
                    "other_displacements_m": others,
                }
            )
            _check(
                checks,
                failures,
                f"{relation}_relationship",
                relation_ok,
                f"relation {relation} not satisfied: target={target_final['position_m']} "
                f"reference={reference_final['position_m']}",
            )
            if relation != "left_of":
                checks["relation_satisfied"] = bool(relation_ok)
            else:
                checks["relation_satisfied"] = bool(relation_ok)
            _check(
                checks,
                failures,
                "target_moved",
                target_moved,
                f"target moved {target_disp:.4f} m < minimum",
            )
            _check(checks, failures, "same_table_level", same_table, "target/reference z differ")
            _check(
                checks,
                failures,
                "reference_not_moved",
                reference_disp <= float(tolerances["max_reference_displacement_m"]),
                f"reference moved {reference_disp:.4f} m",
            )
            _check(
                checks,
                failures,
                "no_unintended_other_movement",
                max_other <= float(tolerances["max_other_displacement_m"]),
                f"other object moved {max_other:.4f} m",
            )
            _settle_checks(
                checks,
                failures,
                final=final,
                settled=settled,
                watched_ids=[target_id, reference_id],
                max_drift_m=float(tolerances["max_settle_drift_m"]),
                max_speed_m_s=float(tolerances["max_speed_m_s"]),
            )
            _finalize_checks(
                result,
                checks,
                failures,
                initial_goal_satisfied=bool(initial_relation_ok),
                required_state_change_observed=bool(target_moved),
            )

        elif family in ("two_block_stack", "three_block_stack"):
            target_before = select_ground_truth_object(initial_snapshot, selectors["target"])
            support_before = select_ground_truth_object(initial_snapshot, selectors["support"])
            target_id = target_before["object_id"]
            support_id = support_before["object_id"]
            target_final = final.get(target_id)
            support_final = final.get(support_id)
            if target_final is None or support_final is None:
                raise EvaluationError("stack target/support missing from final ground truth")
            selected = {
                "target": target_id,
                "support": support_id,
            }
            stack_pairs: list[tuple[str, str, str]] = [("target_on_support", target_id, support_id)]
            watched = [target_id, support_id]
            others_exclude = {target_id, support_id}
            initial_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = [
                (target_before, support_before)
            ]
            if family == "three_block_stack":
                second_before = select_ground_truth_object(
                    initial_snapshot, selectors["second_target"]
                )
                second_id = second_before["object_id"]
                second_final = final.get(second_id)
                if second_final is None:
                    raise EvaluationError("second stack target missing from final ground truth")
                selected["second_target"] = second_id
                # Stacking order: yellow on red, red on green.
                stack_pairs.append(("second_target_on_target", second_id, target_id))
                initial_pairs.append((second_before, target_before))
                watched.append(second_id)
                others_exclude.add(second_id)
            initial_goal_satisfied = all(
                _stack_pair_satisfied(
                    upper,
                    lower,
                    z_tolerance=float(tolerances["z_support_tolerance_m"]),
                    min_overlap=float(tolerances["min_footprint_overlap_fraction"]),
                    max_tilt=float(tolerances["max_tilt_rad"]),
                )
                for upper, lower in initial_pairs
            )
            if family == "three_block_stack":
                initial_goal_satisfied = bool(
                    initial_goal_satisfied
                    and float(support_before["position_m"][2])
                    < float(target_before["position_m"][2])
                    < float(second_before["position_m"][2])
                )
            min_target_disp = float(tolerances.get("min_target_displacement_m", 0.020))
            target_displacement = _distance(target_before["position_m"], target_final["position_m"])
            required_state_change_observed = target_displacement >= min_target_disp
            if family == "three_block_stack":
                second_displacement = _distance(
                    second_before["position_m"], second_final["position_m"]
                )
                required_state_change_observed = bool(
                    required_state_change_observed and second_displacement >= min_target_disp
                )
            support_disp = _distance(support_before["position_m"], support_final["position_m"])
            _check(
                checks,
                failures,
                "support_not_displaced",
                support_disp <= float(tolerances["max_support_displacement_m"]),
                f"support moved {support_disp:.4f} m",
            )
            for name, upper_id, lower_id in stack_pairs:
                upper = final[upper_id]
                lower = final[lower_id]
                upper_h = _object_extents(upper)[2]
                lower_h = _object_extents(lower)[2]
                upper_bottom = float(upper["position_m"][2]) - upper_h / 2.0
                lower_top = float(lower["position_m"][2]) + lower_h / 2.0
                z_gap = upper_bottom - lower_top
                overlap = _footprint_overlap_fraction(upper, lower)
                upper_tilt = _tilt(upper["orientation_xyzw"])
                lower_tilt = _tilt(lower["orientation_xyzw"])
                upper_above = float(upper["position_m"][2]) > float(lower["position_m"][2])
                _check(
                    checks,
                    failures,
                    f"{name}_supported",
                    abs(z_gap) <= float(tolerances["z_support_tolerance_m"]) and upper_above,
                    f"upper_bottom={upper_bottom:.4f}, lower_top={lower_top:.4f}, gap={z_gap:.4f}",
                )
                _check(
                    checks,
                    failures,
                    f"{name}_footprint_overlap",
                    overlap >= float(tolerances["min_footprint_overlap_fraction"]),
                    f"overlap fraction {overlap:.3f}",
                )
                _check(
                    checks,
                    failures,
                    f"{name}_upright",
                    max(upper_tilt, lower_tilt) <= float(tolerances["max_tilt_rad"]),
                    f"tilt upper={upper_tilt:.3f} lower={lower_tilt:.3f}",
                )
                result["metrics"][f"{name}_z_gap_m"] = z_gap
                result["metrics"][f"{name}_overlap_fraction"] = overlap
            if family == "three_block_stack":
                yellow_z = float(final[selected["second_target"]]["position_m"][2])
                red_z = float(final[selected["target"]]["position_m"][2])
                green_z = float(final[selected["support"]]["position_m"][2])
                _check(
                    checks,
                    failures,
                    "stacking_order_preserved",
                    green_z < red_z < yellow_z,
                    f"z order green={green_z:.4f} red={red_z:.4f} yellow={yellow_z:.4f}",
                )
            result["metrics"].update(
                {
                    "selected_object_ids": selected,
                    "final_centers_m": {oid: final[oid]["position_m"] for oid in watched},
                    "support_displacement_m": support_disp,
                    "target_displacement_m": target_displacement,
                }
            )
            _settle_checks(
                checks,
                failures,
                final=final,
                settled=settled,
                watched_ids=watched,
                max_drift_m=float(tolerances["max_settle_drift_m"]),
                max_speed_m_s=float(tolerances["max_speed_m_s"]),
            )
            others = _other_displacements(initial, final, others_exclude)
            max_other = max(others.values(), default=0.0)
            result["metrics"]["other_displacements_m"] = others
            _check(
                checks,
                failures,
                "no_unintended_other_movement",
                max_other <= float(tolerances["max_other_displacement_m"]),
                f"other object moved {max_other:.4f} m",
            )
            _finalize_checks(
                result,
                checks,
                failures,
                initial_goal_satisfied=bool(initial_goal_satisfied),
                required_state_change_observed=bool(required_state_change_observed),
            )

        elif family == "push_region":
            target_before = select_ground_truth_object(initial_snapshot, selectors["target"])
            target_id = target_before["object_id"]
            target_final = final.get(target_id)
            if target_final is None:
                raise EvaluationError("push target missing from final ground truth")
            region = select_ground_truth_region(initial_snapshot, selectors["destination"])
            initial_center = target_before["position_m"]
            final_center = target_final["position_m"]
            region_center = region["center_xy"]
            region_size = region["size_xy"]
            displacement = _distance(initial_center, final_center)
            region_tol = float(tolerances["region_tolerance_m"])
            inside = (
                abs(float(final_center[0]) - region_center[0]) <= region_size[0] / 2.0 + region_tol
                and abs(float(final_center[1]) - region_center[1])
                <= region_size[1] / 2.0 + region_tol
            )
            initial_inside = (
                abs(float(initial_center[0]) - region_center[0])
                <= region_size[0] / 2.0 + region_tol
                and abs(float(initial_center[1]) - region_center[1])
                <= region_size[1] / 2.0 + region_tol
            )
            # Lateral deviation from the ideal line initial -> region center.
            dx = region_center[0] - float(initial_center[0])
            dy = region_center[1] - float(initial_center[1])
            length = math.hypot(dx, dy)
            if length > 1e-9:
                lateral = (
                    abs(
                        dx * (float(final_center[1]) - float(initial_center[1]))
                        - dy * (float(final_center[0]) - float(initial_center[0]))
                    )
                    / length
                )
            else:
                lateral = 0.0
            others = _other_displacements(initial, final, {target_id})
            max_other = max(others.values(), default=0.0)
            result["metrics"].update(
                {
                    "target_object_id": target_id,
                    "initial_center_m": initial_center,
                    "final_center_m": final_center,
                    "displacement_m": displacement,
                    "region_name": region.get("name", ""),
                    "region_center_xy_m": region_center,
                    "region_size_xy_m": region_size,
                    "lateral_deviation_m": lateral,
                    "initial_inside_marked_region_xy": bool(initial_inside),
                    "other_displacements_m": others,
                }
            )
            _check(
                checks,
                failures,
                "target_displaced",
                displacement >= float(tolerances["min_displacement_m"]),
                f"displacement {displacement:.4f} m below minimum",
            )
            _check(
                checks,
                failures,
                "final_region_containment",
                inside,
                f"final center {final_center[:2]} outside region",
            )
            _check(
                checks,
                failures,
                "lateral_deviation",
                lateral <= float(tolerances["max_lateral_deviation_m"]),
                f"lateral deviation {lateral:.4f} m",
            )
            _check(
                checks,
                failures,
                "no_unintended_other_movement",
                max_other <= float(tolerances["max_other_displacement_m"]),
                f"other object moved {max_other:.4f} m",
            )
            _settle_checks(
                checks,
                failures,
                final=final,
                settled=settled,
                watched_ids=[target_id],
                max_drift_m=float(tolerances["max_settle_drift_m"]),
                max_speed_m_s=float(tolerances["max_speed_m_s"]),
            )
            _finalize_checks(
                result,
                checks,
                failures,
                initial_goal_satisfied=bool(initial_inside),
                required_state_change_observed=bool(
                    displacement >= float(tolerances["min_displacement_m"])
                ),
            )

        elif family == "grasp_slip_stress":
            target_before = select_ground_truth_object(initial_snapshot, selectors["target"])
            target_id = target_before["object_id"]
            target_final = final.get(target_id)
            if target_final is None:
                raise EvaluationError("slip target missing from final ground truth")
            vertical_change = float(target_final["position_m"][2]) - float(
                target_before["position_m"][2]
            )
            horizontal_change = _horizontal_distance(target_before, target_final)
            max_z = _target_trace_max_z(sample_trace, target_id)
            max_height_change = (
                None if max_z is None else max_z - float(target_before["position_m"][2])
            )
            results = list(skill_results or [])
            detected_slip = any(
                str(item.get("outcome", "")).upper() == "GRASP_SLIP"
                and not bool(item.get("success", False))
                for item in results
            )
            reported_success = any(bool(item.get("success", False)) for item in results)
            genuine_physical_slip = vertical_change <= float(
                tolerances["max_final_lift_m"]
            ) and horizontal_change <= float(tolerances["max_final_horizontal_drift_m"])
            outcome_matches = detected_slip and not reported_success
            result["metrics"].update(
                {
                    "target_object_id": target_id,
                    "assigned_effort_n": float(
                        case.get("evaluation", {}).get("assigned_effort_n", 0.2)
                    ),
                    "initial_center_m": target_before["position_m"],
                    "final_center_m": target_final["position_m"],
                    "vertical_change_m": vertical_change,
                    "horizontal_change_m": horizontal_change,
                    "max_height_change_m": max_height_change,
                    "detected_slip": detected_slip,
                    "reported_success": reported_success,
                    "reported_outcome_matches_physical_slip": outcome_matches,
                }
            )
            _check(
                checks,
                failures,
                "genuine_physical_slip",
                genuine_physical_slip,
                f"object was physically lifted/translated: dz={vertical_change:.4f}, dxy={horizontal_change:.4f}",
            )
            _check(
                checks,
                failures,
                "autonomous_skill_detected_slip",
                detected_slip,
                "skill did not report GRASP_SLIP",
            )
            _check(
                checks,
                failures,
                "reported_outcome_consistent",
                outcome_matches,
                f"detected={detected_slip}, reported_success={reported_success}",
            )
            _settle_checks(
                checks,
                failures,
                final=final,
                settled=settled,
                watched_ids=[target_id],
                max_drift_m=float(tolerances["max_settle_drift_m"]),
                max_speed_m_s=float(tolerances["max_speed_m_s"]),
            )
            result["final_goal_satisfied"] = bool(all(bool(v) for v in checks.values()))
            result["pre_satisfied_goal"] = False
            result["required_state_change_observed"] = bool(genuine_physical_slip)
            result["initial_goal_satisfied"] = False
            result["metrics"].update(
                {
                    "pre_satisfied_goal": False,
                    "required_state_change_observed": bool(genuine_physical_slip),
                    "final_goal_satisfied": bool(all(bool(v) for v in checks.values())),
                    "initial_goal_satisfied": False,
                }
            )
            result["success"] = all(bool(value) for value in checks.values())
        else:
            raise EvaluationError(f"unsupported manipulation evaluation family {family!r}")
        return result
    except Exception as exc:  # noqa: BLE001
        return {
            "evaluator": "embodied_eval.manipulation_metrics",
            "family": family,
            "success": False,
            "error": f"{type(exc).__name__}: {exc}",
            "checks": {},
            "metrics": {},
            "failures": [f"evaluation_error: {type(exc).__name__}: {exc}"],
            "tolerances": {},
            "selectors": {},
            "final_goal_satisfied": False,
            "pre_satisfied_goal": False,
            "required_state_change_observed": False,
            "initial_goal_satisfied": None,
        }
