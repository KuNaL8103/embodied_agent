"""Independent final-goal and postcondition verification from observed scene graphs."""

from __future__ import annotations

import json
import math
from typing import Any

from embodied_scene.graph import SceneGraphModel
from embodied_skills.pose_utils import (
    footprint_containment_fraction,
    node_footprint_center,
    node_footprint_dimensions,
)

from .models import (
    ExecutionContext,
    GoalVerificationResultModel,
    VerificationItemModel,
    VerificationStatus,
)

_TOL = 1e-6


def _holding_fields(holding_state: dict[str, Any]) -> dict[str, Any]:
    raw = holding_state if isinstance(holding_state, dict) else {}
    return {
        "state": str(raw.get("state", "UNKNOWN") or "UNKNOWN").upper(),
        "object_id": str(raw.get("object_id", "") or ""),
        "attachment_active": bool(raw.get("attachment_active", False)),
        "visual_confirmation": bool(raw.get("visual_confirmation", False)),
        "proprioceptive_confirmation": bool(raw.get("proprioceptive_confirmation", False)),
        "verification_mode": str(raw.get("verification_mode", "") or ""),
    }


def _holding_status(holding: dict[str, Any]) -> str:
    state = holding["state"]
    if state in ("VERIFIED_HELD", "PROVISIONALLY_HELD"):
        return "holding"
    if state in ("CANDIDATE", "UNCERTAIN"):
        return "uncertain"
    if state in ("EMPTY", "RELEASED", "LOST"):
        return "empty"
    return "unknown"


def _node(graph: SceneGraphModel, object_id: str) -> Any:
    return graph.object_by_id(str(object_id))


def _node_fresh_usable(node: Any, min_quality: float) -> tuple[bool, str]:
    if node is None:
        return False, "object not observed in scene graph"
    flags = {str(v).lower() for v in getattr(node, "flags", [])}
    if "composite_carried_over_observation" in flags:
        return False, "carried-over observation is not fresh"
    if not bool(node.geometry_valid):
        return False, "geometry invalid"
    if bool(node.partial_observation):
        return False, "partial observation"
    if str(node.visibility_state).upper() not in ("VISIBLE", ""):
        return False, f"visibility {node.visibility_state}"
    if float(node.geometry_quality) < float(min_quality):
        return False, f"geometry quality {node.geometry_quality:.2f} below {min_quality:.2f}"
    return True, ""


def _relation_status(graph: SceneGraphModel, subject: str, predicate: str, obj: str) -> str:
    for relation in graph.relations:
        if (
            relation.subject_id == subject
            and relation.predicate == predicate
            and relation.object_id == obj
        ):
            status = str(relation.status).upper()
            if status == "ASSERTED":
                return "asserted"
            if status == "UNCERTAIN":
                return "uncertain"
            return "unknown"
    return "absent"


def _container_inside_geometry(
    target: Any, container: Any, *, min_fraction: float, tolerance_m: float
) -> tuple[bool, str, dict[str, Any]]:
    interior = getattr(container, "interior", None)
    ok, reason = _node_fresh_usable(target, 0.0)
    if not ok:
        return False, f"target {reason}", {}
    ok_c, reason_c = _node_fresh_usable(container, 0.0)
    if not ok_c:
        return False, f"container {reason_c}", {}
    evidence: dict[str, Any] = {
        "target_position_m": [float(v) for v in target.position_m],
        "container_position_m": [float(v) for v in container.position_m],
        "interior_valid": bool(interior is not None and getattr(interior, "valid", False)),
    }
    if interior is None or not bool(getattr(interior, "valid", False)):
        return False, "container interior geometry unavailable", evidence
    cx, cy = (float(interior.center_xy[0]), float(interior.center_xy[1]))
    target_center = node_footprint_center(target)
    target_l, target_w = node_footprint_dimensions(target)
    if str(interior.shape) == "box":
        inner_l = float(interior.inner_length_m)
        inner_w = float(interior.inner_width_m)
        if inner_l <= 0 or inner_w <= 0:
            return False, "invalid container interior dimensions", evidence
        containment = footprint_containment_fraction(
            (float(target_center[0]), float(target_center[1])),
            0.0,
            target_l,
            target_w,
            outer_center_xy=(cx, cy),
            outer_yaw_rad=float(interior.yaw_rad),
            outer_length_m=inner_l,
            outer_width_m=inner_w,
        )
        evidence["containment_fraction"] = round(float(containment), 4)
        if containment < min_fraction:
            return (
                False,
                f"observed containment {containment:.2f} below required {min_fraction:.2f}",
                evidence,
            )
    elif str(interior.shape) == "cylinder":
        radius = 0.5 * math.hypot(target_l, target_w)
        distance = math.hypot(float(target_center[0]) - cx, float(target_center[1]) - cy)
        evidence["center_distance_m"] = round(float(distance), 4)
        evidence["inner_radius_m"] = round(float(interior.inner_radius_m), 4)
        if distance + radius > float(interior.inner_radius_m) + tolerance_m:
            return False, "target footprint extends outside cylindrical container", evidence
    else:
        return False, f"unsupported interior shape {interior.shape!r}", evidence
    # Vertical check: bottom should be near/below rim (resting inside/at floor).
    target_bottom = float(target.position_m[2]) - 0.5 * float(target.size_m[2])
    container_bottom = float(container.position_m[2]) - 0.5 * float(container.size_m[2])
    floor_z = container_bottom + float(interior.floor_height_m)
    rim_z = container_bottom + float(interior.rim_height_m)
    evidence["target_bottom_z_m"] = round(target_bottom, 4)
    evidence["container_floor_z_m"] = round(floor_z, 4)
    if target_bottom > rim_z + tolerance_m:
        return False, "target is above container rim", evidence
    if target_bottom < floor_z - max(0.05, tolerance_m):
        return False, "target is below container floor", evidence
    return True, "", evidence


def _region_contains(
    target: Any, region: Any, *, min_fraction: float
) -> tuple[bool, str, dict[str, Any]]:
    ok, reason = _node_fresh_usable(target, 0.0)
    if not ok:
        return False, f"target {reason}", {}
    ok_r, reason_r = _node_fresh_usable(region, 0.0)
    if not ok_r:
        return False, f"region {reason_r}", {}
    if str(region.node_kind) != "visual_region":
        return False, f"destination {region.object_id} is not a visual region", {}
    target_l, target_w = node_footprint_dimensions(target)
    region_l, region_w = node_footprint_dimensions(region)
    region_center = node_footprint_center(region)
    region_yaw = float(getattr(region, "footprint_yaw_rad", 0.0) or 0.0)
    target_center = node_footprint_center(target)
    best = footprint_containment_fraction(
        (float(target_center[0]), float(target_center[1])),
        float(getattr(target, "footprint_yaw_rad", 0.0) or 0.0),
        target_l,
        target_w,
        outer_center_xy=(float(region_center[0]), float(region_center[1])),
        outer_yaw_rad=region_yaw,
        outer_length_m=region_l,
        outer_width_m=region_w,
    )
    evidence = {"containment_fraction": round(float(best), 4)}
    if best < float(min_fraction):
        return (
            False,
            f"observed target containment {best:.2f} below required {min_fraction:.2f}",
            evidence,
        )
    return True, "", evidence


def _support_geometry(
    target: Any,
    support: Any,
    *,
    min_overlap: float,
    height_tolerance: float,
) -> tuple[bool, str, dict[str, Any]]:
    ok_t, reason_t = _node_fresh_usable(target, 0.0)
    if not ok_t:
        return False, f"target {reason_t}", {}
    ok_s, reason_s = _node_fresh_usable(support, 0.0)
    if not ok_s:
        return False, f"support {reason_s}", {}
    target_l, target_w = node_footprint_dimensions(target)
    support_l, support_w = node_footprint_dimensions(support)
    overlap = footprint_containment_fraction(
        tuple(node_footprint_center(target)),
        float(getattr(target, "footprint_yaw_rad", 0.0) or 0.0),
        target_l,
        target_w,
        outer_center_xy=tuple(node_footprint_center(support)),
        outer_yaw_rad=float(getattr(support, "footprint_yaw_rad", 0.0) or 0.0),
        outer_length_m=support_l,
        outer_width_m=support_w,
    )
    target_bottom = float(target.position_m[2]) - 0.5 * float(target.size_m[2])
    support_top = float(support.position_m[2]) + 0.5 * float(support.size_m[2])
    gap = target_bottom - support_top
    evidence = {
        "footprint_overlap_fraction": round(float(overlap), 4),
        "vertical_gap_m": round(float(gap), 4),
        "support_top_z_m": round(support_top, 4),
        "target_bottom_z_m": round(target_bottom, 4),
    }
    if overlap < float(min_overlap):
        return False, f"footprint overlap {overlap:.2f} below {min_overlap:.2f}", evidence
    if abs(gap) > float(height_tolerance) + 0.02:
        return False, f"vertical support gap {gap:.3f} m outside tolerance", evidence
    return True, "", evidence


def _relative_geometry(
    subject: Any,
    reference: Any,
    relation: str,
    *,
    tolerance_m: float,
) -> tuple[bool, str, dict[str, Any]]:
    ok_s, reason_s = _node_fresh_usable(subject, 0.0)
    if not ok_s:
        return False, f"subject {reason_s}", {}
    ok_r, reason_r = _node_fresh_usable(reference, 0.0)
    if not ok_r:
        return False, f"reference {reason_r}", {}
    sx, sy = float(subject.position_m[0]), float(subject.position_m[1])
    rx, ry = float(reference.position_m[0]), float(reference.position_m[1])
    tol = float(tolerance_m)
    if relation == "left_of":
        satisfied = sy > ry + tol
        detail = f"subject y {sy:.3f} vs reference y {ry:.3f} (+{tol:.3f})"
    elif relation == "right_of":
        satisfied = sy < ry - tol
        detail = f"subject y {sy:.3f} vs reference y {ry:.3f} (-{tol:.3f})"
    elif relation == "in_front_of":
        satisfied = sx < rx - tol
        detail = f"subject x {sx:.3f} vs reference x {rx:.3f} (-{tol:.3f})"
    elif relation == "behind":
        satisfied = sx > rx + tol
        detail = f"subject x {sx:.3f} vs reference x {rx:.3f} (+{tol:.3f})"
    elif relation == "near":
        distance = math.hypot(sx - rx, sy - ry)
        satisfied = distance <= max(0.08, tol * 4.0)
        detail = f"distance {distance:.3f} m"
    else:
        return False, f"unsupported relation {relation!r}", {}
    evidence = {
        "subject_xy_m": [sx, sy],
        "reference_xy_m": [rx, ry],
        "relation": relation,
        "detail": detail,
    }
    if not satisfied:
        return False, detail, evidence
    return True, "", evidence


def _verify_relation_item(
    graph: SceneGraphModel,
    subject_ids: list[str],
    target_id: str,
    *,
    relation: str,
    config: Any,
) -> VerificationItemModel:
    name = f"{relation}({','.join(subject_ids)}->{target_id})"
    if not subject_ids or not target_id:
        return VerificationItemModel(
            kind="goal",
            name=name,
            status="UNCERTAIN",
            satisfied=None,
            message="goal predicate has no subject or destination",
        )
    target = _node(graph, target_id)
    if target is None:
        return VerificationItemModel(
            kind="goal",
            name=name,
            status="UNCERTAIN",
            satisfied=None,
            message=f"destination {target_id} not observed in fresh scene graph",
            evidence={"subject_ids": subject_ids, "object_id": target_id},
        )
    results: list[VerificationItemModel] = []
    for subject_id in subject_ids:
        subject = _node(graph, subject_id)
        if subject is None:
            results.append(
                VerificationItemModel(
                    kind="goal",
                    name=f"{relation}({subject_id}->{target_id})",
                    status="UNCERTAIN",
                    satisfied=None,
                    message=f"subject {subject_id} not observed in fresh scene graph",
                )
            )
            continue
        if relation == "inside":
            rel = _relation_status(graph, subject_id, "inside", target_id)
            evidence: dict[str, Any] = {"relation_status": rel}
            if rel == "asserted":
                results.append(
                    VerificationItemModel(
                        kind="goal",
                        name=f"inside({subject_id}->{target_id})",
                        status="VERIFIED",
                        satisfied=True,
                        message="observed inside relation asserted",
                        evidence=evidence,
                    )
                )
                continue
            if rel == "uncertain":
                results.append(
                    VerificationItemModel(
                        kind="goal",
                        name=f"inside({subject_id}->{target_id})",
                        status="UNCERTAIN",
                        satisfied=None,
                        message="observed inside relation uncertain",
                        evidence=evidence,
                    )
                )
                continue
            ok, message, geom = _container_inside_geometry(
                subject,
                target,
                min_fraction=float(config.verification.container_inside_min_fraction),
                tolerance_m=float(config.verification.relationship_tolerance_m),
            )
            evidence.update(geom)
            results.append(
                VerificationItemModel(
                    kind="goal",
                    name=f"inside({subject_id}->{target_id})",
                    status="VERIFIED" if ok else "FAILED",
                    satisfied=bool(ok),
                    message=message or "observed geometric containment verified",
                    evidence=evidence,
                )
            )
        elif relation == "in_region":
            rel = _relation_status(graph, subject_id, "in_region", target_id)
            evidence = {"relation_status": rel}
            if rel == "asserted":
                results.append(
                    VerificationItemModel(
                        kind="goal",
                        name=f"in_region({subject_id}->{target_id})",
                        status="VERIFIED",
                        satisfied=True,
                        message="observed region relation asserted",
                        evidence=evidence,
                    )
                )
                continue
            ok, message, geom = _region_contains(
                subject,
                target,
                min_fraction=float(config.verification.region_containment_min_fraction),
            )
            evidence.update(geom)
            results.append(
                VerificationItemModel(
                    kind="goal",
                    name=f"in_region({subject_id}->{target_id})",
                    status="VERIFIED" if ok else "FAILED",
                    satisfied=bool(ok),
                    message=message or "observed geometric region containment verified",
                    evidence=evidence,
                )
            )
        elif relation == "on_top_of":
            statuses = {
                _relation_status(graph, subject_id, pred, target_id)
                for pred in ("on_top_of", "supported_by")
            }
            evidence = {"relation_status": sorted(statuses)}
            if "asserted" in statuses:
                results.append(
                    VerificationItemModel(
                        kind="goal",
                        name=f"on_top_of({subject_id}->{target_id})",
                        status="VERIFIED",
                        satisfied=True,
                        message="observed support relation asserted",
                        evidence=evidence,
                    )
                )
                continue
            if statuses == {"uncertain"}:
                results.append(
                    VerificationItemModel(
                        kind="goal",
                        name=f"on_top_of({subject_id}->{target_id})",
                        status="UNCERTAIN",
                        satisfied=None,
                        message="observed support relation uncertain",
                        evidence=evidence,
                    )
                )
                continue
            ok, message, geom = _support_geometry(
                subject,
                target,
                min_overlap=float(config.verification.support_overlap_min_fraction),
                height_tolerance=float(config.verification.stack_height_tolerance_m),
            )
            evidence.update(geom)
            results.append(
                VerificationItemModel(
                    kind="goal",
                    name=f"on_top_of({subject_id}->{target_id})",
                    status="VERIFIED" if ok else "FAILED",
                    satisfied=bool(ok),
                    message=message or "observed geometric support verified",
                    evidence=evidence,
                )
            )
        else:
            rel = _relation_status(graph, subject_id, relation, target_id)
            evidence = {"relation_status": rel}
            if rel == "asserted":
                results.append(
                    VerificationItemModel(
                        kind="goal",
                        name=f"{relation}({subject_id}->{target_id})",
                        status="VERIFIED",
                        satisfied=True,
                        message="observed spatial relation asserted",
                        evidence=evidence,
                    )
                )
                continue
            if rel == "uncertain":
                results.append(
                    VerificationItemModel(
                        kind="goal",
                        name=f"{relation}({subject_id}->{target_id})",
                        status="UNCERTAIN",
                        satisfied=None,
                        message="observed spatial relation uncertain",
                        evidence=evidence,
                    )
                )
                continue
            ok, message, geom = _relative_geometry(
                subject,
                target,
                relation,
                tolerance_m=float(config.verification.relationship_tolerance_m),
            )
            evidence.update(geom)
            results.append(
                VerificationItemModel(
                    kind="goal",
                    name=f"{relation}({subject_id}->{target_id})",
                    status="VERIFIED" if ok else "FAILED",
                    satisfied=bool(ok),
                    message=message or "observed geometric relation verified",
                    evidence=evidence,
                )
            )
    if len(results) == 1:
        return results[0]
    statuses = {item.status for item in results}
    if "FAILED" in statuses:
        status = "FAILED"
    elif "UNCERTAIN" in statuses:
        status = "UNCERTAIN"
    else:
        status = "VERIFIED"
    return VerificationItemModel(
        kind="goal",
        name=name,
        status=status,
        satisfied=status == "VERIFIED",
        message=f"{len(results)} subject checks: {sorted(statuses)}",
        evidence={"subjects": [item.model_dump(mode="json") for item in results]},
    )


def _verify_ordered_by_size(
    graph: SceneGraphModel,
    subject_ids: list[str],
    *,
    order: str | None,
    arrangement: str | None,
    config: Any,
) -> VerificationItemModel:
    name = f"ordered_by_size({','.join(subject_ids)},{order},{arrangement})"
    if len(subject_ids) < 2:
        return VerificationItemModel(
            kind="goal",
            name=name,
            status="UNCERTAIN",
            satisfied=None,
            message="ordered_by_size requires at least two observed objects",
        )
    nodes = [_node(graph, oid) for oid in subject_ids]
    missing = [oid for oid, node in zip(subject_ids, nodes, strict=False) if node is None]
    if missing:
        return VerificationItemModel(
            kind="goal",
            name=name,
            status="UNCERTAIN",
            satisfied=None,
            message=f"objects not observed in fresh scene: {missing}",
            evidence={"missing": missing},
        )
    for oid, node in zip(subject_ids, nodes, strict=False):
        ok, reason = _node_fresh_usable(node, 0.0)
        if not ok:
            return VerificationItemModel(
                kind="goal",
                name=name,
                status="UNCERTAIN",
                satisfied=None,
                message=f"{oid}: {reason}",
            )
    volumes = [float(n.size_m[0] * n.size_m[1] * n.size_m[2]) for n in nodes]
    ascending = all(volumes[i] < volumes[i + 1] - _TOL for i in range(len(volumes) - 1))
    descending = all(volumes[i] > volumes[i + 1] + _TOL for i in range(len(volumes) - 1))
    order_ok = ascending if order == "ascending" else descending
    evidence: dict[str, Any] = {
        "volumes_m3": [round(v, 8) for v in volumes],
        "order": order,
        "arrangement": arrangement,
    }
    if not order_ok:
        return VerificationItemModel(
            kind="goal",
            name=name,
            status="FAILED",
            satisfied=False,
            message=f"observed size order does not match {order}",
            evidence=evidence,
        )
    if arrangement == "left_to_right":
        ys = [float(n.position_m[1]) for n in nodes]
        tol = max(0.005, float(config.verification.relationship_tolerance_m) * 0.25)
        ok = all(ys[i] > ys[i + 1] - tol for i in range(len(ys) - 1))
        evidence["y_positions_m"] = [round(v, 4) for v in ys]
        if not ok:
            return VerificationItemModel(
                kind="goal",
                name=name,
                status="FAILED",
                satisfied=False,
                message="observed left-to-right arrangement not satisfied",
                evidence=evidence,
            )
    elif arrangement == "stack_bottom_to_top":
        if len(nodes) >= 2:
            z_values = [float(n.position_m[2]) for n in nodes]
            evidence["z_positions_m"] = [round(v, 4) for v in z_values]
            for index in range(len(nodes) - 1):
                lower = nodes[index]
                upper = nodes[index + 1]
                relation_ok = (
                    _relation_status(graph, upper.object_id, "on_top_of", lower.object_id)
                    == "asserted"
                    or _relation_status(graph, upper.object_id, "supported_by", lower.object_id)
                    == "asserted"
                )
                geom_ok, _, _ = _support_geometry(
                    upper,
                    lower,
                    min_overlap=float(config.verification.support_overlap_min_fraction),
                    height_tolerance=float(config.verification.stack_height_tolerance_m),
                )
                if not (relation_ok or geom_ok):
                    return VerificationItemModel(
                        kind="goal",
                        name=name,
                        status="FAILED",
                        satisfied=False,
                        message=f"{subject_ids[index + 1]} not observed supported by "
                        f"{subject_ids[index]}",
                        evidence=evidence,
                    )
    else:
        return VerificationItemModel(
            kind="goal",
            name=name,
            status="UNCERTAIN",
            satisfied=None,
            message=f"unsupported arrangement {arrangement!r}",
            evidence=evidence,
        )
    return VerificationItemModel(
        kind="goal",
        name=name,
        status="VERIFIED",
        satisfied=True,
        message="observed size order and arrangement verified",
        evidence=evidence,
    )


def _verify_goal_predicate(
    graph: SceneGraphModel,
    goal: Any,
    *,
    holding: dict[str, Any],
    config: Any,
) -> VerificationItemModel:
    predicate = str(goal.predicate)
    if predicate == "inside":
        return _verify_relation_item(
            graph, list(goal.subject_ids), str(goal.object_id), relation="inside", config=config
        )
    if predicate == "in_region":
        return _verify_relation_item(
            graph, list(goal.subject_ids), str(goal.object_id), relation="in_region", config=config
        )
    if predicate == "on_top_of":
        return _verify_relation_item(
            graph, list(goal.subject_ids), str(goal.object_id), relation="on_top_of", config=config
        )
    if predicate == "relative":
        relation = str(goal.relation or "")
        return _verify_relation_item(
            graph,
            list(goal.subject_ids),
            str(goal.object_id),
            relation=relation,
            config=config,
        )
    if predicate == "holding":
        status = _holding_status(holding)
        satisfied = status == "holding" and holding["object_id"] in set(goal.subject_ids)
        if status in ("uncertain", "unknown"):
            item_status = "UNCERTAIN"
            message = f"holding state {holding['state']} is uncertain"
        elif satisfied:
            item_status = "VERIFIED"
            message = f"holding state {holding['state']} for {holding['object_id']}"
        else:
            item_status = "FAILED"
            message = (
                f"holding state {holding['state']} object {holding['object_id'] or 'none'} "
                f"does not match {goal.subject_ids}"
            )
        return VerificationItemModel(
            kind="goal",
            name=f"holding({','.join(goal.subject_ids)})",
            status=item_status,
            satisfied=satisfied if item_status != "UNCERTAIN" else None,
            message=message,
            evidence={"holding": holding},
        )
    if predicate == "gripper_empty":
        status = _holding_status(holding)
        if status in ("uncertain", "unknown"):
            return VerificationItemModel(
                kind="goal",
                name="gripper_empty",
                status="UNCERTAIN",
                satisfied=None,
                message=f"holding state {holding['state']} is uncertain",
                evidence={"holding": holding},
            )
        satisfied = status == "empty" and not bool(holding.get("attachment_active", False))
        return VerificationItemModel(
            kind="goal",
            name="gripper_empty",
            status="VERIFIED" if satisfied else "FAILED",
            satisfied=satisfied,
            message=f"holding state {holding['state']}",
            evidence={"holding": holding},
        )
    if predicate == "ordered_by_size":
        return _verify_ordered_by_size(
            graph,
            list(goal.subject_ids),
            order=goal.order,
            arrangement=goal.arrangement,
            config=config,
        )
    return VerificationItemModel(
        kind="goal",
        name=predicate,
        status="UNCERTAIN",
        satisfied=None,
        message=f"unsupported goal predicate {predicate!r}",
    )


def _baseline_position(context: ExecutionContext, object_id: str) -> list[float] | None:
    entry = (context.initial_scene_snapshot.get("objects") or {}).get(str(object_id))
    if isinstance(entry, dict) and entry.get("position_m"):
        return [float(v) for v in entry["position_m"]]
    return None


def _verify_constraint(
    graph: SceneGraphModel,
    constraint: Any,
    *,
    context: ExecutionContext,
    holding: dict[str, Any],
    config: Any,
) -> VerificationItemModel:
    kind = str(constraint.kind)
    name = f"{kind}({constraint.model_dump(mode='json')})"
    if kind == "do_not_move":
        items: list[VerificationItemModel] = []
        tol = float(config.verification.protected_object_displacement_tolerance_m)
        for object_id in constraint.object_ids:
            node = _node(graph, object_id)
            baseline = _baseline_position(context, object_id)
            if baseline is None:
                items.append(
                    VerificationItemModel(
                        kind="constraint",
                        name=f"do_not_move:{object_id}",
                        status="UNCERTAIN",
                        satisfied=None,
                        message="no initial baseline observation for protected object",
                    )
                )
                continue
            if node is None:
                items.append(
                    VerificationItemModel(
                        kind="constraint",
                        name=f"do_not_move:{object_id}",
                        status="UNCERTAIN",
                        satisfied=None,
                        message="protected object not observed in final scene; cannot claim stationary",
                    )
                )
                continue
            ok, reason = _node_fresh_usable(node, 0.0)
            if not ok:
                items.append(
                    VerificationItemModel(
                        kind="constraint",
                        name=f"do_not_move:{object_id}",
                        status="UNCERTAIN",
                        satisfied=None,
                        message=f"protected object observation unusable: {reason}",
                    )
                )
                continue
            displacement = math.dist(
                [float(v) for v in node.position_m], [float(v) for v in baseline]
            )
            satisfied = displacement <= tol
            items.append(
                VerificationItemModel(
                    kind="constraint",
                    name=f"do_not_move:{object_id}",
                    status="VERIFIED" if satisfied else "FAILED",
                    satisfied=satisfied,
                    message=(
                        f"obs displacement {displacement:.4f} m within {tol:.3f} m"
                        if satisfied
                        else f"protected object displaced {displacement:.4f} m > {tol:.3f} m"
                    ),
                    evidence={
                        "initial_position_m": baseline,
                        "final_position_m": [float(v) for v in node.position_m],
                        "displacement_m": round(float(displacement), 5),
                    },
                )
            )
        return _combine_items(name, "constraint", items)
    if kind == "place_in_container":
        return _verify_relation_item(
            graph,
            list(constraint.object_ids),
            str(constraint.object_id),
            relation="inside",
            config=config,
        )
    if kind == "preserve_relation":
        return _verify_relation_item(
            graph,
            [str(constraint.subject_id)],
            str(constraint.object_id),
            relation=str(constraint.relation),
            config=config,
        )
    if kind == "move_all_matching":
        items = []
        tolerance = 0.02
        for object_id in constraint.object_ids:
            node = _node(graph, object_id)
            baseline = _baseline_position(context, object_id)
            if node is None or baseline is None:
                items.append(
                    VerificationItemModel(
                        kind="constraint",
                        name=f"move_all_matching:{object_id}",
                        status="UNCERTAIN",
                        satisfied=None,
                        message="object or initial baseline not observed",
                    )
                )
                continue
            displacement = math.dist(
                [float(v) for v in node.position_m], [float(v) for v in baseline]
            )
            moved = displacement > tolerance
            items.append(
                VerificationItemModel(
                    kind="constraint",
                    name=f"move_all_matching:{object_id}",
                    status="VERIFIED" if moved else "FAILED",
                    satisfied=moved,
                    message=f"observed displacement {displacement:.4f} m",
                    evidence={"displacement_m": round(float(displacement), 5)},
                )
            )
        return _combine_items(name, "constraint", items)
    if kind in ("order_by_size", "stack_order"):
        return _verify_ordered_by_size(
            graph,
            list(constraint.object_ids),
            order=constraint.order,
            arrangement=constraint.arrangement,
            config=config,
        )
    if kind == "prohibit_destination":
        violations: list[dict[str, Any]] = []
        for prohibited_id in constraint.object_ids:
            for relation in graph.relations:
                if (
                    relation.object_id == prohibited_id
                    and relation.predicate in ("inside", "on_top_of", "supported_by", "in_region")
                    and str(relation.status).upper() == "ASSERTED"
                ):
                    violations.append(
                        {
                            "subject_id": relation.subject_id,
                            "predicate": relation.predicate,
                            "object_id": relation.object_id,
                        }
                    )
        if violations:
            return VerificationItemModel(
                kind="constraint",
                name=name,
                status="FAILED",
                satisfied=False,
                message=f"observed object(s) in prohibited destination: {violations}",
                evidence={"violations": violations},
            )
        return VerificationItemModel(
            kind="constraint",
            name=name,
            status="VERIFIED",
            satisfied=True,
            message="no observed object in prohibited destination",
            evidence={"prohibited_ids": list(constraint.object_ids)},
        )
    return VerificationItemModel(
        kind="constraint",
        name=name,
        status="UNCERTAIN",
        satisfied=None,
        message=f"unsupported constraint kind {kind!r}",
    )


def _combine_items(
    name: str, kind: str, items: list[VerificationItemModel]
) -> VerificationItemModel:
    if not items:
        return VerificationItemModel(
            kind=kind, name=name, status="UNCERTAIN", satisfied=None, message="no item checks"
        )
    statuses = {item.status for item in items}
    if "FAILED" in statuses:
        status = "FAILED"
    elif "UNCERTAIN" in statuses:
        status = "UNCERTAIN"
    else:
        status = "VERIFIED"
    return VerificationItemModel(
        kind=kind,
        name=name,
        status=status,
        satisfied=status == "VERIFIED",
        message=f"{len(items)} checks; statuses={sorted(statuses)}",
        evidence={"items": [item.model_dump(mode="json") for item in items]},
    )


def verify_goal(
    context: ExecutionContext,
    graph: SceneGraphModel | None,
    *,
    closed_loop_verification: bool,
    config: Any,
    holding_state: dict[str, Any] | None = None,
) -> GoalVerificationResultModel:
    """Independently evaluate the original goal predicates and constraints."""

    holding = _holding_fields(context.holding_state if holding_state is None else holding_state)
    if not closed_loop_verification:
        return GoalVerificationResultModel(
            status=VerificationStatus.SKIPPED_UNVERIFIED,
            verified=False,
            skipped=True,
            message=(
                "closed_loop_verification disabled: final goal verification and optional "
                "corrective re-observation were skipped; outcome is unverified"
            ),
            holding_state=holding,
        )
    if graph is None:
        return GoalVerificationResultModel(
            status=VerificationStatus.UNCERTAIN,
            verified=False,
            message="no fresh scene observation available for goal verification",
            holding_state=holding,
        )
    metadata = graph.metadata
    freshness = str(metadata.scene_freshness or "UNKNOWN").upper()
    allowed = set(config.options.allowed_scene_freshness)
    if freshness not in allowed or not bool(metadata.planning_usable):
        return GoalVerificationResultModel(
            status=VerificationStatus.UNCERTAIN,
            verified=False,
            message=(
                f"final scene observation is not usable for verification "
                f"(freshness={freshness}, planning_usable={metadata.planning_usable})"
            ),
            observed_scene_id=str(graph.scene_id),
            observed_scene_version=int(metadata.scene_version),
            observation_id=str(metadata.observation_id),
            reset_generation=int(metadata.reset_generation),
            freshness=freshness,
            holding_state=holding,
        )
    if int(metadata.reset_generation) != int(context.reset_generation):
        return GoalVerificationResultModel(
            status=VerificationStatus.UNCERTAIN,
            verified=False,
            message=(
                f"final scene reset generation {metadata.reset_generation} differs from task "
                f"generation {context.reset_generation}"
            ),
            observed_scene_id=str(graph.scene_id),
            observed_scene_version=int(metadata.scene_version),
            observation_id=str(metadata.observation_id),
            reset_generation=int(metadata.reset_generation),
            freshness=freshness,
            holding_state=holding,
        )
    predicate_items = [
        _verify_goal_predicate(graph, goal, holding=holding, config=config)
        for goal in context.goal_predicates
    ]
    constraint_items = [
        _verify_constraint(graph, constraint, context=context, holding=holding, config=config)
        for constraint in context.constraints
    ]
    warnings: list[str] = []
    if not predicate_items and not constraint_items:
        steps_verified = bool(context.remaining_steps) is False and not context.failed_step_indices
        postconditions_ok = (
            all(
                str(record.postcondition_status) not in ("FAILED", "UNCERTAIN", "")
                for record in context.step_records.values()
            )
            if context.step_records
            else False
        )
        verified = bool(steps_verified and postconditions_ok)
        implicit = VerificationItemModel(
            kind="goal",
            name="implicit_completed_step_effects",
            status="VERIFIED" if verified else "UNCERTAIN",
            satisfied=verified if verified else None,
            message=(
                "no explicit goal predicates; verified through completed step postconditions"
                if verified
                else "no explicit goal predicates and step postconditions are not fully verified"
            ),
        )
        predicate_items.append(implicit)
    all_items = predicate_items + constraint_items
    statuses = {item.status for item in all_items if item is not None}
    if "FAILED" in statuses:
        status = VerificationStatus.FAILED
        verified = False
        message = "observed physical state does not satisfy the requested goal/constraints"
    elif "UNCERTAIN" in statuses or not all_items:
        status = VerificationStatus.UNCERTAIN
        verified = False
        message = "goal verification is uncertain or inconclusive with current observations"
        warnings.append("uncertain observations are not reported as verified success")
    else:
        status = VerificationStatus.VERIFIED
        verified = True
        message = "all goal predicates and constraints verified from fresh observations"
    return GoalVerificationResultModel(
        status=status,
        verified=verified,
        skipped=False,
        message=message,
        observed_scene_id=str(graph.scene_id),
        observed_scene_version=int(metadata.scene_version),
        observation_id=str(metadata.observation_id),
        reset_generation=int(metadata.reset_generation),
        freshness=freshness,
        holding_state=holding,
        predicates=predicate_items,
        constraints=constraint_items,
        warnings=warnings,
    )


def verify_step_postcondition(
    context: ExecutionContext,
    *,
    step: Any,
    step_index: int,
    skill_outcome: Any,
    graph: SceneGraphModel | None,
    closed_loop_verification: bool,
    config: Any,
) -> dict[str, Any]:
    """Verify a completed skill's physical postcondition from observations/state."""

    if not closed_loop_verification:
        return {
            "status": "SKIPPED_UNVERIFIED",
            "verified": False,
            "skipped": True,
            "skill": str(getattr(step, "skill", "")),
            "message": "closed_loop_verification disabled; postcondition unverified",
        }
    skill = str(getattr(step, "skill", ""))
    holding = _holding_fields(context.holding_state)
    hold_status = _holding_status(holding)
    outcome_code = str(getattr(skill_outcome, "outcome", "") or "")
    result: dict[str, Any] = {
        "status": "UNCERTAIN",
        "verified": False,
        "skill": skill,
        "skill_outcome": outcome_code,
        "holding": holding,
        "scene_version": int(graph.metadata.scene_version) if graph is not None else 0,
        "observation_id": str(graph.metadata.observation_id) if graph is not None else "",
    }
    if graph is None:
        result["message"] = "no current scene observation for postcondition verification"
        return result
    metadata = graph.metadata
    if str(metadata.scene_freshness).upper() not in set(
        config.options.allowed_scene_freshness
    ) or not bool(metadata.planning_usable):
        result["message"] = "scene observation not usable for postcondition verification"
        return result

    def finish(status: str, message: str, **extra: Any) -> dict[str, Any]:
        result.update({"status": status, "verified": status == "VERIFIED", "message": message})
        if extra:
            result["evidence"] = extra
        return result

    if skill == "pick":
        target_id = str(step.parameters.target_object_id)
        if hold_status == "holding" and holding["object_id"] == target_id:
            if holding["state"] != "VERIFIED_HELD":
                return finish(
                    "UNCERTAIN",
                    f"pick holding state {holding['state']} is not verified held",
                    holding=holding,
                )
            if not holding["attachment_active"]:
                return finish(
                    "UNCERTAIN", "pick holding state lacks active attachment flag", holding=holding
                )
            if not (holding["visual_confirmation"] or holding["proprioceptive_confirmation"]):
                return finish(
                    "UNCERTAIN",
                    "pick holding state lacks visual/proprioceptive confirmation evidence",
                    holding=holding,
                )
            node = _node(graph, target_id)
            baseline = _baseline_position(context, target_id)
            record = context.step_record(step_index)
            graph_updated_after_skill = int(metadata.scene_version) > int(
                record.scene_version_before
            )
            if graph_updated_after_skill and node is not None and baseline is not None:
                flags = {str(v).lower() for v in getattr(node, "flags", [])}
                carried_over = "composite_carried_over_observation" in flags
                if not carried_over and not bool(node.partial_observation):
                    dz = float(node.position_m[2]) - float(baseline[2])
                    if dz < float(config.verification.lift_min_vertical_m) * 0.5:
                        return finish(
                            "FAILED",
                            f"fresh observation shows target still near original height "
                            f"(dz={dz:.4f} m) despite held state",
                            observed_z=float(node.position_m[2]),
                            baseline_z=float(baseline[2]),
                        )
            return finish(
                "VERIFIED",
                (
                    "verified held state with proprioceptive lift/contact evidence"
                    if not graph_updated_after_skill
                    else "verified held state with lift/contact evidence"
                ),
                holding=holding,
                proprioceptive_only=not graph_updated_after_skill,
                final_observation_id=str(metadata.observation_id),
            )
        return finish(
            "FAILED",
            f"pick expected VERIFIED_HELD for {target_id}, got {holding}",
            holding=holding,
        )
    if skill == "grasp":
        target_id = str(step.parameters.target_object_id)
        if (
            hold_status == "holding"
            and holding["object_id"] == target_id
            and holding["state"] in ("PROVISIONALLY_HELD", "VERIFIED_HELD")
        ):
            return finish("VERIFIED", f"grasp holding state {holding['state']}", holding=holding)
        return finish("FAILED", f"grasp expected provisional hold, got {holding}", holding=holding)
    if skill in ("place", "stack"):
        held_id = str(holding.get("object_id") or "")
        if not held_id:
            record = context.step_record(step_index)
            held_id = str(record.holding_state_before.get("object_id", "") or "")
        target_id = held_id
        if not target_id:
            target_id = str(context.holding_state.get("object_id", "") or "")
        if hold_status == "holding":
            return finish(
                "FAILED",
                f"{skill} finished but holding state is still {holding['state']}",
                holding=holding,
            )
        if hold_status not in ("empty",):
            return finish(
                "UNCERTAIN",
                f"{skill} holding state {holding['state']} is uncertain",
                holding=holding,
            )
        if not target_id:
            candidates = [
                str(item.get("object_id", "") or "")
                for item in [dict(context.observed_state.get("holding_state", {}))]
                if item.get("object_id")
            ]
            if candidates:
                target_id = candidates[0]
        if skill == "stack":
            support_id = str(step.parameters.support_object_id)
            destination_kind = "support_object"
            destination_id = support_id
            relation = None
        else:
            destination = step.parameters.destination
            destination_kind = str(destination.kind)
            if destination_kind == "container":
                destination_id = str(destination.container_object_id)
                relation = None
            elif destination_kind == "marked_region":
                destination_id = str(destination.region_object_id)
                relation = None
            elif destination_kind == "support_object":
                destination_id = str(destination.support_object_id)
                relation = None
            else:
                destination_id = str(destination.reference_object_id)
                relation = str(destination.relation)
        if not target_id:
            return finish(
                "UNCERTAIN",
                f"{skill} postcondition cannot identify placed object",
                holding=holding,
            )
        if destination_kind == "container":
            item = _verify_relation_item(
                graph, [target_id], destination_id, relation="inside", config=config
            )
        elif destination_kind == "marked_region":
            item = _verify_relation_item(
                graph, [target_id], destination_id, relation="in_region", config=config
            )
        elif destination_kind == "support_object":
            item = _verify_relation_item(
                graph, [target_id], destination_id, relation="on_top_of", config=config
            )
        else:
            item = _verify_relation_item(
                graph,
                [target_id],
                destination_id,
                relation=str(relation or "near"),
                config=config,
            )
        if item.status == "VERIFIED":
            return finish(
                "VERIFIED",
                f"{skill} observed placement verified",
                relation_check=item.model_dump(mode="json"),
                holding=holding,
            )
        if item.status == "UNCERTAIN":
            return finish(
                "UNCERTAIN",
                f"{skill} placement observation uncertain: {item.message}",
                relation_check=item.model_dump(mode="json"),
                holding=holding,
            )
        return finish(
            "FAILED",
            f"{skill} observed placement failed: {item.message}",
            relation_check=item.model_dump(mode="json"),
            holding=holding,
        )
    if skill == "push":
        target_id = str(step.parameters.target_object_id)
        region_id = str(step.parameters.destination_object_id)
        item = _verify_relation_item(
            graph, [target_id], region_id, relation="in_region", config=config
        )
        baseline = _baseline_position(context, target_id)
        node = _node(graph, target_id)
        if baseline is not None and node is not None:
            displacement = math.dist(
                [float(v) for v in node.position_m], [float(v) for v in baseline]
            )
        else:
            displacement = None
        if item.status == "VERIFIED":
            return finish(
                "VERIFIED",
                "push observed target in destination region",
                displacement_m=displacement,
                relation_check=item.model_dump(mode="json"),
            )
        if item.status == "UNCERTAIN":
            return finish(
                "UNCERTAIN",
                f"push postcondition uncertain: {item.message}",
                displacement_m=displacement,
            )
        return finish(
            "FAILED",
            f"push target not observed in destination region: {item.message}",
            displacement_m=displacement,
        )
    if skill == "release":
        if hold_status in ("uncertain", "unknown"):
            return finish(
                "UNCERTAIN", f"holding state {holding['state']} uncertain", holding=holding
            )
        if hold_status == "empty" and not bool(holding.get("attachment_active", False)):
            return finish("VERIFIED", f"release consistent holding state {holding['state']}")
        return finish("FAILED", f"release left holding state {holding['state']}", holding=holding)
    if skill in ("move_home", "move_to_perception_pose", "retreat", "reach"):
        if hold_status in ("uncertain", "unknown"):
            return finish("UNCERTAIN", f"holding state {holding['state']} uncertain after {skill}")
        return finish(
            "VERIFIED", f"{skill} completed with consistent holding state", holding=holding
        )
    return finish("UNCERTAIN", f"unsupported skill {skill!r} postcondition verification")


def parse_holding_state_text(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(str(raw or "{}"))
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


__all__ = ["parse_holding_state_text", "verify_goal", "verify_step_postcondition"]
