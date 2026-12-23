"""Place, stack, release and push skills."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from embodied_motion.collision_objects import CarriedObjectAttachment, CollisionObject
from embodied_motion.planning_types import Pose, compose_pose

from .context import CancelToken, Deadline, SkillContext
from .holding import conservative_collision_for_node
from .placement import PlacementPlan, compute_place_plan, symmetry_orientation_offsets
from .pose_utils import (
    footprint_containment_fraction,
    node_bottom_z,
    node_footprint_center,
    node_footprint_dimensions,
    node_footprint_yaw,
    node_top_z,
    point_in_footprint,
    pose_error,
    pose_from_components,
    pose_from_spec,
    project_footprint_extent_along,
    quaternion_from_yaw,
    spec_from_pose,
    table_plane_z_at,
)
from .scene_state import RelocationAssociation
from .skill_base import Skill, SkillGuards, _StageBook
from .skill_helpers import (
    current_snapshot_valid,
    execute_planned_motion,
    refresh_scene_with_budget,
    resolve_fresh_node,
    scene_available,
    sleep_sim_with_budget,
    sync_motion_scene,
)
from .skills_grasp import _empty_holding_allowed
from .types import (
    ContainerDestination,
    DestinationSpec,
    HoldingState,
    OutcomeCode,
    PlaceParams,
    PushParams,
    RegionDestination,
    RelativeDestination,
    ReleaseParams,
    SkillResultModel,
    StackParams,
    SupportDestination,
)


def _held_context(
    context: SkillContext,
    requested_object_id: str | None,
) -> tuple[Any | None, Pose | None, CarriedObjectAttachment | None, OutcomeCode, str]:
    state = context.holding.state
    if state is HoldingState.UNCERTAIN:
        return (
            None,
            None,
            None,
            OutcomeCode.INVALID_STATE,
            "holding state is UNCERTAIN; re-observe or explicitly reset before motion",
        )
    if state not in (HoldingState.PROVISIONALLY_HELD, HoldingState.VERIFIED_HELD):
        return (
            None,
            None,
            None,
            OutcomeCode.INVALID_STATE,
            f"robot is not holding an object (state {state.value})",
        )
    if not context.holding.attachment_active:
        return (
            None,
            None,
            None,
            OutcomeCode.INVALID_STATE,
            "holding state has no active conservative attachment",
        )
    pair = context.holding.require_attachment()
    if pair is None:
        return None, None, None, OutcomeCode.INVALID_STATE, "carried attachment unavailable"
    obj, pose_in_tcp = pair
    held_id = str(context.holding.object_id)
    if requested_object_id and str(requested_object_id) != held_id:
        return (
            None,
            None,
            None,
            OutcomeCode.INVALID_PARAMETERS,
            f"requested held object {requested_object_id!r} does not match held {held_id!r}",
        )
    snapshot = context.holding.record.node_snapshot
    if snapshot is None:
        return None, None, None, OutcomeCode.INVALID_STATE, "held node snapshot unavailable"
    from embodied_scene.graph import ObjectNodeModel

    try:
        node = ObjectNodeModel.model_validate(snapshot)
    except Exception as exc:  # noqa: BLE001
        return (
            None,
            None,
            None,
            OutcomeCode.INVALID_STATE,
            f"held node snapshot invalid: {exc}",
        )
    return node, pose_in_tcp, CarriedObjectAttachment(obj, pose_in_tcp), OutcomeCode.SUCCESS, ""


def _destination_object_id(destination: DestinationSpec) -> str:
    if isinstance(destination, RegionDestination):
        return str(destination.region_object_id)
    if isinstance(destination, ContainerDestination):
        return str(destination.container_object_id)
    if isinstance(destination, SupportDestination):
        return str(destination.support_object_id)
    if isinstance(destination, RelativeDestination):
        return str(destination.reference_object_id)
    return ""


def _current_object_center(
    context: SkillContext, pose_in_tcp: Pose
) -> tuple[np.ndarray | None, Pose | None]:
    snapshot, outcome, message = current_snapshot_valid(context)
    if snapshot is None:
        return None, None
    tcp = context.motion.forward_kinematics(snapshot.arm_q, float(snapshot.gripper_width_m))
    object_pose = compose_pose(tcp, pose_in_tcp)
    return np.asarray(object_pose.position, dtype=float), tcp


def _reservation_hint_for_node(node: Any, *, radius_m: float) -> dict[str, Any]:
    return {
        "persistent_id": str(node.object_id),
        "expected_center_xyz": [float(v) for v in node.position_m],
        "radius_m": float(radius_m),
        "expected_label": str(node.label),
        "expected_color": str(node.color),
        "min_geometry_quality": 0.20,
    }


def _fresh_visited_node(
    context: SkillContext,
    object_id: str,
    *,
    expected_center: list[float] | None = None,
    expected_label: str = "",
    expected_color: str = "",
    radius_m: float | None = None,
) -> tuple[Any | None, RelocationAssociation]:
    node, outcome, message = context.scene.get_graph_node(object_id, require_fresh=True)
    if node is not None:
        return node, RelocationAssociation(
            matched=True,
            node_id=node.object_id,
            node=node,
            basis="persistent_id",
            message="fresh persistent node present",
        )
    known = context.scene.get_known_node(object_id)
    center = (
        expected_center
        if expected_center is not None
        else ([float(v) for v in known.position_m] if known is not None else None)
    )
    if center is None:
        return None, RelocationAssociation(matched=False, message=message)
    association = context.scene.associate_relocated_node(
        object_id,
        expected_center_xyz=center,
        expected_label=expected_label or (str(known.label) if known is not None else ""),
        expected_color=expected_color or (str(known.color) if known is not None else ""),
        radius_m=radius_m,
        require_fresh=True,
    )
    if association.matched:
        return association.node, association
    return None, association


def _fresh_or_carried_node(
    context: SkillContext,
    object_id: str,
    *,
    expected_center: list[float] | None = None,
    expected_label: str = "",
    expected_color: str = "",
    radius_m: float | None = None,
) -> tuple[Any | None, RelocationAssociation, bool]:
    """Prefer a fresh destination observation, else reuse carried-over geometry.

    Stacked/pushed targets can occlude their support or reference in the fresh
    post-action targeted view. In that case unchanged destination geometry
    already present in the freshness-validated scene session is reused and
    explicitly labeled carried-over in verification evidence; the manipulated
    target itself must still be freshly observed.
    """
    node, association = _fresh_visited_node(
        context,
        object_id,
        expected_center=expected_center,
        expected_label=expected_label,
        expected_color=expected_color,
        radius_m=radius_m,
    )
    if node is not None:
        return node, association, True
    if str(object_id) in context.scene.invalidated_ids:
        return None, association, False
    known, _, _ = context.scene.get_graph_node(str(object_id), require_fresh=False)
    if known is None or not bool(getattr(known, "geometry_valid", False)):
        return None, association, False
    carried = RelocationAssociation(
        matched=True,
        node_id=str(object_id),
        node=known,
        basis="carried_over_prior_observation",
        message=(
            "destination was not freshly detected in the targeted verification view; "
            "prior freshness-validated geometry reused explicitly as carried-over"
        ),
    )
    return known, carried, False


def _make_settled_collision_object(
    context: SkillContext,
    held_node: Any,
    *,
    settled_center: list[float],
    settled_yaw: float,
) -> CollisionObject:
    node = held_node.model_copy(deep=True)
    node.position_m = [float(v) for v in settled_center]
    node.orientation_xyzw = list(quaternion_from_yaw(settled_yaw))
    node.footprint_yaw_rad = float(settled_yaw)
    obj = conservative_collision_for_node(
        node,
        padding_m=float(context.config.scene.carried_extra_padding_m),
        uncertainty_scale=float(context.config.scene.carried_uncertainty_scale),
    )
    metadata = dict(obj.metadata)
    metadata.update(
        {
            "representation": "planned_settled_object_for_retreat",
            "scene_node_id": str(held_node.object_id),
        }
    )
    return CollisionObject(
        object_id=obj.object_id,
        geometry_type=obj.geometry_type,
        position_m=obj.position_m,
        orientation_xyzw=obj.orientation_xyzw,
        size_m=obj.size_m,
        radius_m=obj.radius_m,
        height_m=obj.height_m,
        frame_id=obj.frame_id,
        padding_m=obj.padding_m,
        uncertainty_m=obj.uncertainty_m,
        timestamp_s=obj.timestamp_s,
        source=obj.source,
        metadata=metadata,
    )


def _execute_place_sequence(
    skill: Skill,
    context: SkillContext,
    params: Any,
    *,
    destination: DestinationSpec,
    held_object_id: str | None,
    stack_mode: bool,
    book: _StageBook,
    cancel: CancelToken,
    deadline: Deadline,
) -> SkillResultModel:
    details: dict[str, Any] = {
        "destination_kind": str(getattr(destination, "kind", "")),
        "destination": (
            destination.model_dump(mode="json")
            if hasattr(destination, "model_dump")
            else dict(destination)
        ),
        "stack_mode": bool(stack_mode),
    }
    ok_scene, outcome_scene, message_scene = scene_available(context)
    if not ok_scene:
        return skill._result(
            context,
            outcome=outcome_scene,
            message=message_scene,
            stage_book=book,
            details=details,
        )
    ok_safety, outcome_safety, message_safety, safety_before = skill._safety_gate(context)
    details["safety_before"] = safety_before
    if not ok_safety:
        return skill._result(
            context,
            outcome=outcome_safety,
            message=message_safety,
            stage_book=book,
            details=details,
        )
    held_node, pose_in_tcp, attachment, outcome_held, message_held = _held_context(
        context, held_object_id
    )
    if (
        held_node is None
        or pose_in_tcp is None
        or attachment is None
        or outcome_held is not OutcomeCode.SUCCESS
    ):
        return skill._result(
            context, outcome=outcome_held, message=message_held, stage_book=book, details=details
        )
    held_id = str(held_node.object_id)
    details["held_object_id"] = held_id
    details["held_state_before"] = context.holding.state.value
    snapshot_start, outcome_snap, message_snap = current_snapshot_valid(context)
    if snapshot_start is None:
        return skill._result(
            context, outcome=outcome_snap, message=message_snap, stage_book=book, details=details
        )
    current_tcp_start = context.motion.forward_kinematics(
        snapshot_start.arm_q, float(snapshot_start.gripper_width_m)
    )
    destination_id = _destination_object_id(destination)
    details["destination_object_id"] = destination_id

    def ensure_destination_fresh_stage() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
        if not destination_id:
            return True, OutcomeCode.SUCCESS, "", {}
        node, get_outcome, get_message = context.scene.get_graph_node(
            destination_id, require_fresh=True
        )
        if node is not None:
            return True, OutcomeCode.SUCCESS, "", {"refreshed": False, "node_id": node.object_id}
        current_center, _ = _current_object_center(context, pose_in_tcp)
        hints = []
        if current_center is not None:
            hints.append(
                {
                    "persistent_id": held_id,
                    "expected_center_xyz": [float(v) for v in current_center],
                    "radius_m": 0.25,
                    "expected_label": str(held_node.label),
                    "expected_color": str(held_node.color),
                    "min_geometry_quality": 0.15,
                }
            )
        refresh = refresh_scene_with_budget(
            context,
            reason="place_destination_freshness_refresh",
            mode="TARGETED",
            query_object_ids=[destination_id],
            relocation_hints=hints,
            expected_manipulated_ids=[],
            cancel=cancel,
            deadline=deadline,
        )
        info = {
            "refreshed": True,
            "success": refresh.success,
            "outcome": refresh.outcome.value,
            "message": refresh.message,
            "scene_version": refresh.scene_version,
            "fresh_object_ids": list(refresh.fresh_object_ids),
        }
        if not refresh.success:
            return False, refresh.outcome, refresh.message, info
        node, get_outcome, get_message = context.scene.get_graph_node(
            destination_id, require_fresh=True
        )
        if node is None:
            return (
                False,
                OutcomeCode.STALE_SCENE,
                f"destination {destination_id} was not observed freshly after refresh: {get_message}",
                info,
            )
        return True, OutcomeCode.SUCCESS, "", info

    if destination_id:
        refreshed, refresh_error = skill._run_stage(
            context,
            book,
            "validate_destination_freshness",
            ensure_destination_fresh_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.06,
            target_object_id=held_id,
        )
        if refresh_error is not None:
            return refresh_error
        ok_ref, ref_outcome, ref_message, ref_info = refreshed
        details["destination_freshness"] = ref_info
        if not ok_ref:
            if ref_outcome in (
                OutcomeCode.ESTOPPED,
                OutcomeCode.CANCELLED,
                OutcomeCode.TIMEOUT,
                OutcomeCode.RESET_INVALIDATED,
                OutcomeCode.SCENE_CHANGED,
            ):
                return skill._result(
                    context,
                    outcome=ref_outcome,
                    message=ref_message,
                    stage_book=book,
                    details=details,
                )
            return skill._result(
                context,
                outcome=OutcomeCode.STALE_SCENE,
                message=ref_message,
                stage_book=book,
                details=details,
            )

    # Capture destination geometry snapshots before further interaction.
    destination_known_before = (
        context.scene.get_known_node(destination_id) if destination_id else None
    )
    scene_cfg = context.scene.scene_config or context.motion.scene_cfg
    place_plan: PlacementPlan = compute_place_plan(
        session=context.scene,
        held_node=held_node,
        pose_in_tcp=pose_in_tcp,
        grasp_tcp_pose=current_tcp_start,
        destination=destination,
        config=context.config,
        scene_cfg=scene_cfg,
        params=params if isinstance(params, PlaceParams) else None,
        stack_mode=bool(stack_mode),
    )
    details["placement_plan"] = place_plan.as_dict()
    if (
        not place_plan.success
        or place_plan.target_tcp_pose is None
        or place_plan.pre_place_tcp_pose is None
    ):
        return skill._result(
            context,
            outcome=place_plan.outcome,
            message=place_plan.message,
            stage_book=book,
            details=details,
        )
    target_object_center = np.asarray(place_plan.target_object_center_world, dtype=float)
    settled_center = target_object_center.copy()
    settled_center[2] -= float(place_plan.release_gap_m)
    target_tcp_pose = pose_from_spec(place_plan.target_tcp_pose)
    pre_place_pose = pose_from_spec(place_plan.pre_place_tcp_pose)
    details["expected_settled_center_m"] = [float(v) for v in settled_center]
    details["expected_object_yaw_rad"] = float(place_plan.target_object_yaw_rad)
    details["verification_object_ids"] = list(place_plan.verification_object_ids)

    snapshot_before_transport, outcome_st, message_st = current_snapshot_valid(context)
    if snapshot_before_transport is None:
        return skill._result(
            context, outcome=outcome_st, message=message_st, stage_book=book, details=details
        )
    measured_width = float(snapshot_before_transport.gripper_width_m)

    def select_placement_orientation_stage() -> dict[str, Any]:
        base_offsets = symmetry_orientation_offsets(held_node)
        # Only orientations other than the plan default need collision relief;
        # skip extra work when the object has no symmetry or only one offset.
        if len(base_offsets) <= 1:
            return {"offsets": list(base_offsets), "selected_offset_rad": 0.0, "tested": []}
        from embodied_scene.geometry import rotation_angle_between

        current_rotation = current_tcp_start.rotation_matrix()
        base_rotation = target_tcp_pose.rotation_matrix()

        def offset_rotation(offset: float) -> np.ndarray:
            c, s = math.cos(float(offset)), math.sin(float(offset))
            rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            return rz @ base_rotation

        def offset_delta(offset: float) -> float:
            return float(rotation_angle_between(current_rotation, offset_rotation(offset)))

        # Try symmetry-equivalent placement yaws in order of least wrist
        # rotation from the current carried pose: holding a grasp while
        # spinning the wrist a large angle can twist/slip smooth objects.
        offsets = tuple(
            sorted(
                (float(v) for v in base_offsets),
                key=lambda value: (round(offset_delta(value), 9), value),
            )
        )
        if isinstance(destination, ContainerDestination):
            carried_support_ids = [f"{destination.container_object_id}_bottom"]
            allow_carried_table = False
        elif isinstance(destination, SupportDestination):
            carried_support_ids = [str(destination.support_object_id)]
            allow_carried_table = False
        else:
            carried_support_ids = []
            allow_carried_table = True
        info, sync_outcome, sync_message = sync_motion_scene(
            context,
            exclude_object_ids=[held_id],
            carried=attachment,
            allowed_contact_target_id="",
            carried_contact_object_ids=carried_support_ids,
            allow_carried_table_contact=allow_carried_table,
            robot_snapshot=snapshot_before_transport,
        )
        if info is None:
            raise RuntimeError(f"scene sync failed ({sync_outcome.value}): {sync_message}")
        env_threshold = float(context.motion.motion_cfg.collision.environment_clearance_m)
        self_clearance = float(context.motion.motion_cfg.collision.self_clearance_m)
        margin_goal = max(env_threshold, self_clearance) + 0.003
        p_rel = pose_in_tcp.position
        base_yaw = float(place_plan.target_object_yaw_rad)
        standoff = float(context.config.place.pre_place_standoff_m)
        tested: list[dict[str, Any]] = []
        best: tuple[float, float, Pose, Pose, dict[str, Any]] | None = None
        for offset in offsets:
            rotation = offset_rotation(float(offset))
            delta_rad = offset_delta(float(offset))
            tcp_position = target_object_center - rotation @ np.asarray(p_rel, dtype=float)
            target_spec = pose_from_components(tcp_position, rotation, frame_id="world")
            target_pose = pose_from_spec(target_spec)
            pre_spec = pose_from_components(
                tcp_position + np.array([0.0, 0.0, standoff], dtype=float),
                rotation,
                frame_id="world",
            )
            remaining = max(0.2, deadline.remaining_s())
            ik = context.motion.solve_ik_pose(
                target_pose,
                seed=snapshot_before_transport.arm_q,
                gripper_width_m=measured_width,
                timeout_s=min(remaining, float(context.config.timeouts.ik_timeout_s)),
                check_collision=True,
            )
            ok = bool(ik.get("success")) and bool(ik.get("collision_valid", False))
            clearance = (
                float(ik.get("min_clearance_m")) if ik.get("min_clearance_m") is not None else None
            )
            environment_clearance = (
                float(ik.get("environment_clearance_m"))
                if ik.get("environment_clearance_m") is not None
                else clearance
            )
            record = {
                "offset_rad": float(offset),
                "rotation_delta_rad": float(delta_rad),
                "target_object_yaw_rad": float(base_yaw + offset),
                "target_tcp_pose": target_spec.model_dump(mode="json"),
                "pre_place_tcp_pose": pre_spec.model_dump(mode="json"),
                "feasible": bool(ok),
                "min_clearance_m": clearance,
                "environment_clearance_m": environment_clearance,
                "violating_pair": ik.get("violating_pair"),
                "message": str(ik.get("message") or ""),
            }
            tested.append(record)
            if ok and environment_clearance is not None:
                if best is None or environment_clearance > best[0]:
                    best = (
                        environment_clearance,
                        float(offset),
                        target_pose,
                        pose_from_spec(pre_spec),
                        record,
                    )
                if environment_clearance >= margin_goal:
                    break
        result: dict[str, Any] = {
            "offsets": [float(v) for v in offsets],
            "selected_offset_rad": 0.0,
            "selected_feasible": False,
            "min_clearance_m": None,
            "tested": tested,
        }
        if best is not None:
            clearance, offset, target_pose, pre_pose, record = best
            place_plan.target_tcp_pose = spec_from_pose(target_pose)
            place_plan.pre_place_tcp_pose = spec_from_pose(pre_pose)
            place_plan.target_object_yaw_rad = float(base_yaw + offset)
            result.update(
                {
                    "selected_offset_rad": float(offset),
                    "selected_feasible": True,
                    "min_clearance_m": float(clearance),
                    "selected_target_object_yaw_rad": float(place_plan.target_object_yaw_rad),
                    "selected_target_tcp_pose": record["target_tcp_pose"],
                }
            )
        return result

    orientation_selection, orientation_error = skill._run_stage(
        context,
        book,
        "select_placement_orientation",
        select_placement_orientation_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.10,
        target_object_id=held_id,
    )
    if orientation_error is not None:
        return orientation_error
    details["orientation_selection"] = orientation_selection
    details["placement_plan"] = place_plan.as_dict()
    target_tcp_pose = pose_from_spec(place_plan.target_tcp_pose)
    pre_place_pose = pose_from_spec(place_plan.pre_place_tcp_pose)
    details["expected_object_yaw_rad"] = float(place_plan.target_object_yaw_rad)

    def plan_transport_stage() -> dict[str, Any]:
        info, sync_outcome, sync_message = sync_motion_scene(
            context,
            exclude_object_ids=[held_id],
            carried=attachment,
            allowed_contact_target_id="",
            robot_snapshot=snapshot_before_transport,
        )
        if info is None:
            return {
                "success": False,
                "outcome": sync_outcome,
                "message": sync_message,
                "planned": None,
                "sync": None,
            }
        remaining = max(0.2, deadline.remaining_s())
        planned = context.motion.plan_joint(
            start_q=snapshot_before_transport.arm_q,
            goal_pose=pre_place_pose,
            frame_id=place_plan.pre_place_tcp_pose.frame_id,
            gripper_width_m=measured_width,
            timeout_s=min(remaining, float(context.config.timeouts.planning_timeout_s)),
            prefer_direct=True,
        )
        return {
            "success": planned.success,
            "outcome": planned.outcome,
            "message": f"transport planning failed: {planned.message}",
            "planned": planned,
            "sync": info,
        }

    transport_plan, transport_plan_error = skill._run_stage(
        context,
        book,
        "plan_transport",
        plan_transport_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.20,
        target_object_id=held_id,
    )
    if transport_plan_error is not None:
        return transport_plan_error
    details["transport_plan"] = {
        "success": transport_plan["success"],
        "sync": transport_plan["sync"],
        "planned": (
            transport_plan["planned"].as_dict()
            if transport_plan.get("planned") is not None
            else None
        ),
    }
    if not transport_plan["success"]:
        return skill._result(
            context,
            outcome=transport_plan["outcome"],
            message=transport_plan["message"],
            stage_book=book,
            details=details,
        )

    def execute_transport_stage() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
        ok_exec, outcome_exec, message_exec, result = execute_planned_motion(
            context,
            transport_plan["planned"],
            gripper_width_m=measured_width,
            cancel=cancel,
            deadline=deadline,
        )
        return (
            ok_exec,
            outcome_exec,
            message_exec,
            result.as_dict() if result is not None else {},
        )

    transport_exec, transport_exec_error = skill._run_stage(
        context,
        book,
        "execute_transport",
        execute_transport_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.35,
        target_object_id=held_id,
    )
    if transport_exec_error is not None:
        return transport_exec_error
    ok_transport, transport_outcome, transport_message, transport_execution = transport_exec
    details["transport_execution"] = transport_execution
    if not ok_transport:
        if transport_outcome in (
            OutcomeCode.CANCELLED,
            OutcomeCode.ESTOPPED,
            OutcomeCode.COLLISION_EVENT,
            OutcomeCode.EXECUTION_FAILED,
            OutcomeCode.TIMEOUT,
        ):
            context.holding.mark_uncertain(
                f"transport interrupted ({transport_outcome.value}): {transport_message}"
            )
        return skill._result(
            context,
            outcome=transport_outcome,
            message=transport_message,
            stage_book=book,
            details=details,
        )
    snapshot_at_preplace, outcome_pre, message_pre = current_snapshot_valid(context)
    if snapshot_at_preplace is None:
        context.holding.mark_uncertain("robot state unavailable before place descent")
        return skill._result(
            context, outcome=outcome_pre, message=message_pre, stage_book=book, details=details
        )
    width_transport = context.holding.record_width(float(snapshot_at_preplace.gripper_width_m))
    details["transport_width_monitoring"] = width_transport
    if width_transport["slipped"]:
        context.holding.mark_slip("gripper width changed during transport")
        return skill._result(
            context,
            outcome=OutcomeCode.GRASP_SLIP,
            message="grasp slip detected during transport; placement aborted before release",
            stage_book=book,
            details=details,
        )

    def plan_descent_stage() -> Any:
        if isinstance(destination, ContainerDestination):
            carried_support_ids = [f"{destination.container_object_id}_bottom"]
            allow_carried_table = False
        elif isinstance(destination, SupportDestination):
            carried_support_ids = [str(destination.support_object_id)]
            allow_carried_table = False
        else:
            carried_support_ids = []
            allow_carried_table = True
        info, sync_outcome, sync_message = sync_motion_scene(
            context,
            exclude_object_ids=[held_id],
            carried=attachment,
            allowed_contact_target_id="",
            carried_contact_object_ids=carried_support_ids,
            allow_carried_table_contact=allow_carried_table,
            robot_snapshot=snapshot_at_preplace,
        )
        if info is None:
            raise RuntimeError(f"scene sync failed ({sync_outcome.value}): {sync_message}")
        descent_attempts: list[dict[str, Any]] = []
        cart = context.motion.plan_cartesian(
            target_tcp_pose,
            start_q=snapshot_at_preplace.arm_q,
            gripper_width_m=float(snapshot_at_preplace.gripper_width_m),
            timeout_s=min(
                max(0.2, deadline.remaining_s()),
                float(context.config.timeouts.planning_timeout_s),
            ),
            translation_step_m=float(context.config.grasp.approach_translation_step_m),
            orientation_step_rad=float(context.config.grasp.approach_orientation_step_rad),
            max_joint_step_rad=float(context.config.grasp.approach_max_joint_step_rad),
            frame_id=place_plan.target_tcp_pose.frame_id,
        )
        descent_attempts.append(cart.as_dict())
        if cart.success:
            details["descent_attempts"] = descent_attempts
            return cart
        if deadline.remaining_s() > 0.5:
            rrt = context.motion.plan_joint(
                start_q=snapshot_at_preplace.arm_q,
                goal_pose=target_tcp_pose,
                frame_id=place_plan.target_tcp_pose.frame_id,
                gripper_width_m=float(snapshot_at_preplace.gripper_width_m),
                timeout_s=min(
                    max(0.2, deadline.remaining_s()),
                    float(context.config.timeouts.planning_timeout_s),
                ),
                prefer_direct=False,
            )
            descent_attempts.append(rrt.as_dict())
            details["descent_attempts"] = descent_attempts
            if rrt.success:
                return rrt
        details["descent_attempts"] = descent_attempts
        return cart

    descent_plan, descent_plan_error = skill._run_stage(
        context,
        book,
        "plan_place_descent",
        plan_descent_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.50,
        target_object_id=held_id,
    )
    if descent_plan_error is not None:
        return descent_plan_error
    details["descent_plan"] = descent_plan.as_dict()
    if not descent_plan.success:
        return skill._result(
            context,
            outcome=descent_plan.outcome,
            message=f"place descent planning failed: {descent_plan.message}",
            stage_book=book,
            details=details,
        )

    def execute_descent_stage() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
        ok_exec, outcome_exec, message_exec, result = execute_planned_motion(
            context,
            descent_plan,
            gripper_width_m=float(snapshot_at_preplace.gripper_width_m),
            cancel=cancel,
            deadline=deadline,
        )
        return (
            ok_exec,
            outcome_exec,
            message_exec,
            result.as_dict() if result is not None else {},
        )

    descent_exec, descent_exec_error = skill._run_stage(
        context,
        book,
        "execute_place_descent",
        execute_descent_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.58,
        target_object_id=held_id,
    )
    if descent_exec_error is not None:
        return descent_exec_error
    ok_descent, descent_outcome, descent_message, descent_execution = descent_exec
    details["descent_execution"] = descent_execution
    if not ok_descent:
        if descent_outcome in (
            OutcomeCode.CANCELLED,
            OutcomeCode.ESTOPPED,
            OutcomeCode.COLLISION_EVENT,
            OutcomeCode.EXECUTION_FAILED,
            OutcomeCode.TIMEOUT,
        ):
            context.holding.mark_uncertain(
                f"placement descent interrupted ({descent_outcome.value}): {descent_message}"
            )
        return skill._result(
            context,
            outcome=descent_outcome,
            message=descent_message,
            stage_book=book,
            details=details,
        )
    snapshot_at_place, outcome_place_state, message_place_state = current_snapshot_valid(context)
    if snapshot_at_place is None:
        context.holding.mark_uncertain("robot state unavailable at place pose")
        return skill._result(
            context,
            outcome=outcome_place_state,
            message=message_place_state,
            stage_book=book,
            details=details,
        )
    width_descent = context.holding.record_width(float(snapshot_at_place.gripper_width_m))
    details["descent_width_monitoring"] = width_descent
    if width_descent["slipped"]:
        context.holding.mark_slip("gripper width changed during placement descent")
        return skill._result(
            context,
            outcome=OutcomeCode.GRASP_SLIP,
            message="grasp slip detected during placement descent",
            stage_book=book,
            details=details,
        )
    tcp_at_place = context.motion.forward_kinematics(
        snapshot_at_place.arm_q, float(snapshot_at_place.gripper_width_m)
    )
    place_pos_err, place_ori_err = pose_error(tcp_at_place, target_tcp_pose)
    details["place_pose_check"] = {
        "position_error_m": float(place_pos_err),
        "orientation_error_rad": float(place_ori_err),
        "tcp_pose": spec_from_pose(tcp_at_place).model_dump(mode="json"),
    }
    if place_pos_err > 0.015 or place_ori_err > 0.08:
        return skill._result(
            context,
            outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
            message=(
                f"place TCP pose outside tolerance before release: "
                f"{place_pos_err:.4f} m / {place_ori_err:.4f} rad"
            ),
            stage_book=book,
            details=details,
        )
    # Release the object with physical gripper control. For containers the
    # opening is bounded so the open fingers retain the planning clearance to
    # the observed container walls while still releasing the object.
    measured_closed_width = float(snapshot_at_place.gripper_width_m)
    release_open_width = float(context.config.gripper.open_width_m)
    if isinstance(destination, ContainerDestination):
        container_node, _, _ = context.scene.get_graph_node(
            str(destination.container_object_id), require_fresh=False
        )
        interior = getattr(container_node, "interior", None) if container_node is not None else None
        if interior is None or not bool(getattr(interior, "valid", False)):
            return skill._result(
                context,
                outcome=OutcomeCode.INCOMPATIBLE_CONTAINER,
                message="container interior unavailable when computing release opening",
                stage_book=book,
                details=details,
            )
        if interior.shape == "cylinder":
            min_inner = 2.0 * float(interior.inner_radius_m)
        else:
            min_inner = min(float(interior.inner_length_m), float(interior.inner_width_m))
        container_unc = max(float(v) for v in container_node.dimension_uncertainty_m)
        wall_pad = float(scene_cfg.collision.default_padding_m) + (
            container_unc * float(scene_cfg.collision.uncertainty_padding_scale)
        )
        required_clearance = max(
            float(context.config.place.container_wall_clearance_m),
            float(context.motion.motion_cfg.collision.environment_clearance_m) + 0.001,
        )
        allowed_open = max(
            0.0,
            min_inner
            - 2.0
            * (
                float(wall_pad)
                + float(context.config.gripper.finger_outer_extent_m)
                + float(required_clearance)
            ),
        )
        desired_open = min(
            float(context.config.gripper.open_width_m),
            measured_closed_width + float(context.config.place.release_width_increment_m),
        )
        release_open_width = float(min(desired_open, allowed_open))
        details["container_release_opening"] = {
            "min_inner_dimension_m": float(min_inner),
            "wall_padding_m": float(wall_pad),
            "required_clearance_m": float(required_clearance),
            "allowed_max_open_width_m": float(allowed_open),
            "desired_open_width_m": float(desired_open),
            "selected_open_width_m": float(release_open_width),
            "measured_closed_width_m": float(measured_closed_width),
        }
        if release_open_width < measured_closed_width + float(
            context.config.place.release_min_width_increment_m
        ):
            return skill._result(
                context,
                outcome=OutcomeCode.INCOMPATIBLE_CONTAINER,
                message=(
                    "container interior cannot accommodate required gripper release opening "
                    "while retaining wall clearance"
                ),
                stage_book=book,
                details=details,
            )

    def open_gripper_release_stage() -> dict[str, Any]:
        feedback = context.motion.command_gripper(
            release_open_width,
            max_effort_n=0.0,
            cancel=cancel,
            timeout_s=min(
                max(0.5, deadline.remaining_s()),
                float(context.config.timeouts.gripper_timeout_s),
            ),
        )
        snapshot = context.robot_snapshot()
        if feedback.accepted and feedback.status in ("reached", "stalled"):
            # The action result is published before the corresponding joint-state
            # sample is necessarily processed by this node's monitor callback.
            # Wait boundedly for an updated measured width so release verification
            # is based on the post-command sampling instant, not the stale closed
            # width (host scheduling pauses can widen that publication gap).
            wait_deadline = time.monotonic() + 3.0
            min_increment = float(context.config.place.release_min_measured_increment_m)
            while time.monotonic() < wait_deadline:
                if (
                    snapshot.valid
                    and snapshot.gripper_width_m > measured_closed_width + min_increment
                ):
                    break
                time.sleep(0.02)
                snapshot = context.robot_snapshot()
        return {
            "feedback": feedback.as_dict(),
            "measured_width_m": float(snapshot.gripper_width_m) if snapshot.valid else None,
        }

    release_state, release_error = skill._run_stage(
        context,
        book,
        "release_object",
        open_gripper_release_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.68,
        target_object_id=held_id,
    )
    if release_error is not None:
        context.holding.mark_uncertain("exception during release")
        return release_error
    release_feedback = release_state["feedback"]
    measured_release_width = release_state.get("measured_width_m")
    details["release"] = {
        "feedback": release_feedback,
        "measured_width_m": measured_release_width,
        "commanded_open_width_m": release_open_width,
        "previous_width_m": measured_closed_width,
    }
    if release_feedback.get("cancelled"):
        context.holding.mark_uncertain("cancelled while releasing object")
        return skill._result(
            context,
            outcome=OutcomeCode.CANCELLED,
            message=f"cancelled during release: {cancel.reason}",
            stage_book=book,
            details=details,
        )
    if release_feedback.get("estopped"):
        context.holding.mark_uncertain("e-stop during release")
        return skill._result(
            context,
            outcome=OutcomeCode.ESTOPPED,
            message="e-stop while opening gripper during placement",
            stage_book=book,
            details=details,
        )
    if release_feedback.get("timed_out"):
        context.holding.mark_uncertain("release gripper command timed out")
        return skill._result(
            context,
            outcome=OutcomeCode.TIMEOUT,
            message="release gripper command timed out",
            stage_book=book,
            details=details,
        )
    if (
        measured_release_width is None
        or not release_feedback.get("accepted")
        or release_feedback.get("status") not in ("reached", "stalled")
        or measured_release_width
        <= measured_closed_width + float(context.config.place.release_min_measured_increment_m)
    ):
        context.holding.mark_uncertain(
            "release gripper did not open sufficiently to confirm physical release"
        )
        return skill._result(
            context,
            outcome=OutcomeCode.GRIPPER_FAULT,
            message=(
                f"gripper failed to open enough for release: measured {measured_release_width}"
            ),
            stage_book=book,
            details=details,
        )
    settled_pose_dict = {
        "position_m": [float(v) for v in settled_center],
        "orientation_xyzw": list(quaternion_from_yaw(float(place_plan.target_object_yaw_rad))),
        "frame_id": "world",
    }
    context.holding.mark_released(
        object_id=held_id,
        measured_width_m=float(measured_release_width),
        last_world_pose=settled_pose_dict,
        reason="gripper opened at validated placement pose",
    )
    context.scene.invalidate_objects([held_id], "placement release invalidated target geometry")
    details["holding_transition"] = "HELD->RELEASED"
    details["settled_pose"] = settled_pose_dict
    # Retreat vertically with conservative predicted-object attachment and a
    # narrow finger-target allowed-contact policy.
    predicted_object = _make_settled_collision_object(
        context,
        held_node,
        settled_center=[float(v) for v in settled_center],
        settled_yaw=float(place_plan.target_object_yaw_rad),
    )
    retreat_distance = (
        float(params.retreat_distance_m)
        if getattr(params, "retreat_distance_m", None) is not None
        else float(context.config.place.post_release_retreat_m)
    )
    snapshot_after_release, outcome_rel, message_rel = current_snapshot_valid(context)
    if snapshot_after_release is None:
        return skill._result(
            context,
            outcome=outcome_rel,
            message=message_rel + " (object released)",
            stage_book=book,
            details=details,
        )
    tcp_after_release = context.motion.forward_kinematics(
        snapshot_after_release.arm_q, float(snapshot_after_release.gripper_width_m)
    )
    retreat_position = np.asarray(tcp_after_release.position_m, dtype=float) + np.array(
        [0.0, 0.0, retreat_distance], dtype=float
    )
    retreat_pose = Pose.from_matrix(retreat_position, tcp_after_release.rotation_matrix())
    details["retreat"] = {
        "distance_m": float(retreat_distance),
        "target_pose": spec_from_pose(retreat_pose).model_dump(mode="json"),
    }

    def plan_retreat_stage() -> dict[str, Any]:
        retreat_contact_targets: list[str] = []
        if isinstance(destination, SupportDestination):
            # After opening around an object just placed on a support surface,
            # the widened finger pads can remain within the conservative
            # environment clearance of that supporting block even though the
            # retreat moves vertically away from it. Allow only the narrow
            # gripper links to be near the support during this upward retreat.
            retreat_contact_targets.append(str(destination.support_object_id))
        info, sync_outcome, sync_message = sync_motion_scene(
            context,
            exclude_object_ids=[held_id],
            carried=None,
            extra_objects=[predicted_object],
            allowed_contact_target_id=held_id,
            allowed_contact_target_ids=retreat_contact_targets,
            allowed_contact_links=context.config.motion.arm_allowed_contact_links,
            robot_snapshot=snapshot_after_release,
        )
        if info is None:
            return {
                "success": False,
                "outcome": sync_outcome,
                "message": sync_message,
                "planned": None,
                "sync": None,
            }
        cart = context.motion.plan_cartesian(
            retreat_pose,
            start_q=snapshot_after_release.arm_q,
            gripper_width_m=float(snapshot_after_release.gripper_width_m),
            timeout_s=min(
                max(0.2, deadline.remaining_s()),
                float(context.config.timeouts.planning_timeout_s),
            ),
            translation_step_m=float(context.config.retreat.translation_step_m),
            max_joint_step_rad=float(context.config.retreat.max_joint_step_rad),
        )
        if cart.success:
            return {
                "success": True,
                "outcome": OutcomeCode.SUCCESS,
                "message": "retreat planned",
                "planned": cart,
                "sync": info,
            }
        attempts = [cart.as_dict()]
        if deadline.remaining_s() > 0.4:
            rrt = context.motion.plan_joint(
                start_q=snapshot_after_release.arm_q,
                goal_pose=retreat_pose,
                gripper_width_m=float(snapshot_after_release.gripper_width_m),
                timeout_s=min(
                    max(0.2, deadline.remaining_s()),
                    float(context.config.timeouts.planning_timeout_s),
                ),
                prefer_direct=False,
            )
            attempts.append(rrt.as_dict())
            if rrt.success:
                return {
                    "success": True,
                    "outcome": OutcomeCode.SUCCESS,
                    "message": "retreat planned with collision-aware fallback",
                    "planned": rrt,
                    "sync": info,
                    "attempts": attempts,
                }
        return {
            "success": False,
            "outcome": OutcomeCode.RETREAT_UNSAFE,
            "message": f"safe post-release retreat failed: {cart.message}",
            "planned": None,
            "sync": info,
            "attempts": attempts,
        }

    retreat_plan, retreat_plan_error = skill._run_stage(
        context,
        book,
        "plan_post_release_retreat",
        plan_retreat_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.74,
        target_object_id=held_id,
    )
    if retreat_plan_error is not None:
        return retreat_plan_error
    details["retreat"]["plan"] = {
        "success": retreat_plan["success"],
        "sync": retreat_plan.get("sync"),
        "message": retreat_plan.get("message", ""),
    }
    if not retreat_plan["success"]:
        return skill._result(
            context,
            outcome=retreat_plan["outcome"],
            message=retreat_plan["message"],
            stage_book=book,
            details={**details, "object_released": True},
        )

    def execute_retreat_stage() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
        ok_exec, outcome_exec, message_exec, result = execute_planned_motion(
            context,
            retreat_plan["planned"],
            gripper_width_m=float(snapshot_after_release.gripper_width_m),
            cancel=cancel,
            deadline=deadline,
        )
        return (
            ok_exec,
            outcome_exec,
            message_exec,
            result.as_dict() if result is not None else {},
        )

    retreat_exec, retreat_exec_error = skill._run_stage(
        context,
        book,
        "execute_post_release_retreat",
        execute_retreat_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.78,
        target_object_id=held_id,
    )
    if retreat_exec_error is not None:
        return retreat_exec_error
    ok_retreat, retreat_outcome, retreat_message, retreat_execution = retreat_exec
    details["retreat"]["execution"] = retreat_execution
    if not ok_retreat:
        return skill._result(
            context,
            outcome=retreat_outcome,
            message=retreat_message,
            stage_book=book,
            details={**details, "object_released": True},
        )
    snapshot_after_retreat, outcome_ar, message_ar = current_snapshot_valid(context)
    if snapshot_after_retreat is None:
        return skill._result(
            context,
            outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
            message=message_ar,
            stage_book=book,
            details={**details, "object_released": True},
        )
    tcp_after_retreat = context.motion.forward_kinematics(
        snapshot_after_retreat.arm_q, float(snapshot_after_retreat.gripper_width_m)
    )
    actual_retreat = float(tcp_after_retreat.position_m[2] - tcp_after_release.position_m[2])
    details["retreat"]["actual_vertical_retreat_m"] = actual_retreat
    if actual_retreat < 0.7 * retreat_distance:
        return skill._result(
            context,
            outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
            message=f"post-release retreat displacement {actual_retreat:.4f} m below expected",
            stage_book=book,
            details={**details, "object_released": True},
        )
    settle_s = (
        float(params.settle_time_s)
        if getattr(params, "settle_time_s", None) is not None
        else float(context.config.timeouts.settle_time_s)
    )

    def settle_stage() -> tuple[bool, OutcomeCode, str]:
        return sleep_sim_with_budget(context, settle_s, cancel=cancel, deadline=deadline)

    settled, settle_error = skill._run_stage(
        context,
        book,
        "settle_after_release",
        settle_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.82,
        target_object_id=held_id,
    )
    if settle_error is not None:
        return settle_error
    ok_settle, settle_outcome, settle_message = settled
    if not ok_settle:
        return skill._result(
            context,
            outcome=settle_outcome,
            message=settle_message,
            stage_book=book,
            details={**details, "object_released": True},
        )

    query_ids: list[str] = [held_id]
    for item in list(place_plan.verification_object_ids):
        if item not in query_ids:
            query_ids.append(str(item))
    for item in getattr(params, "verification_extra_object_ids", []) or []:
        if str(item) not in query_ids:
            query_ids.append(str(item))
    query_ids = query_ids[: int(context.config.scene.query_max_objects)]
    relocation_hints: list[dict[str, Any]] = [
        {
            "persistent_id": held_id,
            "expected_center_xyz": [float(v) for v in settled_center],
            "radius_m": float(context.config.place.verification_radius_m),
            "expected_label": str(held_node.label),
            "expected_color": str(held_node.color),
            "min_geometry_quality": 0.20,
        }
    ]

    def post_refresh_stage() -> Any:
        return refresh_scene_with_budget(
            context,
            reason=(
                "stack_post_placement_verification"
                if stack_mode
                else "place_post_placement_verification"
            ),
            mode="TARGETED",
            query_object_ids=query_ids,
            relocation_hints=relocation_hints,
            expected_manipulated_ids=[held_id],
            cancel=cancel,
            deadline=deadline,
        )

    refresh, refresh_error = skill._run_stage(
        context,
        book,
        "post_placement_refresh",
        post_refresh_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.88,
        target_object_id=held_id,
    )
    if refresh_error is not None:
        return refresh_error
    details["post_refresh"] = {
        "success": refresh.success,
        "outcome": refresh.outcome.value,
        "message": refresh.message,
        "scene_version": refresh.scene_version,
        "fresh_object_ids": list(refresh.fresh_object_ids),
        "carried_over_object_ids": list(refresh.carried_over_object_ids),
        "unexpected_changes": list(refresh.unexpected_changes),
    }
    if not refresh.success:
        mapped = refresh.outcome
        if mapped in (
            OutcomeCode.ESTOPPED,
            OutcomeCode.CANCELLED,
            OutcomeCode.TIMEOUT,
            OutcomeCode.RESET_INVALIDATED,
            OutcomeCode.SCENE_CHANGED,
        ):
            return skill._result(
                context,
                outcome=mapped,
                message=refresh.message,
                stage_book=book,
                details={**details, "object_released": True},
            )
        return skill._result(
            context,
            outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
            message=f"post-placement scene refresh unavailable: {refresh.message}",
            stage_book=book,
            details={**details, "object_released": True},
        )
    # Verify target and destination from fresh observations only.
    verification: dict[str, Any] = {
        "expected_settled_center_m": [float(v) for v in settled_center],
        "position_tolerance_m": float(context.config.place.position_tolerance_m),
        "height_tolerance_m": float(
            context.config.place.stack_verification_height_tolerance_m
            if stack_mode
            else context.config.place.height_tolerance_m
        ),
    }
    details["placement_verification"] = verification
    association = context.scene.associate_relocated_node(
        held_id,
        expected_center_xyz=[float(v) for v in settled_center],
        expected_label=str(held_node.label),
        expected_color=str(held_node.color),
        radius_m=float(context.config.place.verification_radius_m),
        require_fresh=True,
    )
    verification["target_association"] = association.as_dict()
    if association.ambiguous:
        return skill._result(
            context,
            outcome=OutcomeCode.IDENTITY_UNCERTAIN,
            message=association.message,
            stage_book=book,
            details={**details, "object_released": True},
        )
    if not association.matched or association.node is None:
        # Distinguish an observed but displaced target from an unobserved target.
        observed = context.scene.associate_relocated_node(
            held_id,
            expected_center_xyz=[float(v) for v in settled_center],
            expected_label=str(held_node.label),
            expected_color=str(held_node.color),
            radius_m=0.35,
            require_fresh=True,
        )
        verification["wide_target_association"] = observed.as_dict()
        if observed.matched and observed.node is not None:
            actual_center = np.asarray(observed.node.position_m, dtype=float)
            error = float(np.linalg.norm(actual_center - settled_center))
            return skill._result(
                context,
                outcome=OutcomeCode.OBJECT_MOVED
                if observed.basis == "persistent_id"
                else OutcomeCode.PLACE_UNSTABLE,
                message=(f"placed object observed {error:.4f} m from expected settled center"),
                stage_book=book,
                details={**details, "object_released": True},
            )
        return skill._result(
            context,
            outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
            message="placed object not observed freshly after release and settling",
            stage_book=book,
            details={**details, "object_released": True},
        )
    fresh_target = association.node
    observed_target_id = str(fresh_target.object_id)
    actual_center = np.asarray(fresh_target.position_m, dtype=float)
    xy_error = float(np.linalg.norm(actual_center[:2] - settled_center[:2]))
    height_error = float(actual_center[2] - settled_center[2])
    verification.update(
        {
            "observed_target_id": observed_target_id,
            "actual_center_m": [float(v) for v in actual_center],
            "xy_error_m": xy_error,
            "height_error_m": height_error,
            "target_partial_observation": bool(fresh_target.partial_observation),
            "target_geometry_valid": bool(fresh_target.geometry_valid),
        }
    )
    if not bool(fresh_target.geometry_valid) or bool(fresh_target.partial_observation):
        return skill._result(
            context,
            outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
            message="placed object observation is partial or geometrically invalid",
            stage_book=book,
            details={**details, "object_released": True},
        )
    if xy_error > float(context.config.place.position_tolerance_m):
        return skill._result(
            context,
            outcome=OutcomeCode.PLACE_UNSTABLE,
            message=(
                f"placed object horizontal error {xy_error:.4f} m exceeds tolerance "
                f"{context.config.place.position_tolerance_m:.4f} m"
            ),
            stage_book=book,
            details={**details, "object_released": True},
        )
    height_tolerance = float(
        context.config.place.stack_verification_height_tolerance_m
        if stack_mode
        else context.config.place.height_tolerance_m
    )
    if abs(height_error) > max(height_tolerance, 0.03 if stack_mode else height_tolerance):
        return skill._result(
            context,
            outcome=OutcomeCode.PLACE_UNSTABLE,
            message=(
                f"placed object height error {height_error:.4f} m exceeds tolerance "
                f"{height_tolerance:.4f} m"
            ),
            stage_book=book,
            details={**details, "object_released": True},
        )
    # Shape/orientation collapse check relative to held snapshot dimensions.
    held_h = float(held_node.size_m[2])
    fresh_h = float(fresh_target.size_m[2])
    if abs(fresh_h - held_h) > 0.025:
        return skill._result(
            context,
            outcome=OutcomeCode.PLACE_UNSTABLE,
            message=(
                f"placed object observed height {fresh_h:.4f} m differs from held height "
                f"{held_h:.4f} m (possible tip/collapse)"
            ),
            stage_book=book,
            details={**details, "object_released": True},
        )
    relation_evidence: dict[str, Any] = {}
    verified_relation = True
    failure_outcome = OutcomeCode.PLACE_UNSTABLE
    failure_message = ""
    destination_kind = str(getattr(destination, "kind", ""))
    if isinstance(destination, ContainerDestination):
        container_node, container_assoc, container_fresh = _fresh_or_carried_node(
            context,
            str(destination.container_object_id),
            expected_label=str(destination_known_before.label) if destination_known_before else "",
            expected_color=str(destination_known_before.color) if destination_known_before else "",
            radius_m=float(context.config.scene.relocation_id_radius_m) + 0.03,
        )
        verification["container_association"] = container_assoc.as_dict()
        verification["container_fresh"] = bool(container_fresh)
        if container_node is None:
            verification["failure"] = "container not freshly observed"
            return skill._result(
                context,
                outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                message="container not freshly observed for placement verification",
                stage_book=book,
                details={**details, "object_released": True},
            )
        interior = container_node.interior
        if interior is None or not bool(interior.valid):
            return skill._result(
                context,
                outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                message="container interior geometry unavailable during verification",
                stage_book=book,
                details={**details, "object_released": True},
            )
        target_l, target_w = node_footprint_dimensions(fresh_target)
        target_center_xy = node_footprint_center(fresh_target)
        target_yaw = node_footprint_yaw(fresh_target)
        if interior.shape == "cylinder":
            radial = float(
                np.linalg.norm(
                    np.asarray(target_center_xy) - np.asarray(interior.center_xy, dtype=float)
                )
            )
            circum_radius = 0.5 * math.hypot(target_l, target_w)
            inside_xy = radial + circum_radius <= float(interior.inner_radius_m) + 0.005
            containment_fraction = 1.0 if inside_xy else 0.0
        else:
            containment_fraction = footprint_containment_fraction(
                target_center_xy,
                target_yaw,
                target_l,
                target_w,
                outer_center_xy=(float(interior.center_xy[0]), float(interior.center_xy[1])),
                outer_yaw_rad=float(interior.yaw_rad),
                outer_length_m=float(interior.inner_length_m),
                outer_width_m=float(interior.inner_width_m),
            )
            inside_xy = containment_fraction >= float(
                context.config.place.container_containment_min_fraction
            )
        support_z = table_plane_z_at(context.scene.graph, node_footprint_center(container_node))
        if support_z is None:
            support_z = node_bottom_z(container_node)
        floor_world = float(support_z) + float(interior.floor_height_m)
        rim_world = float(support_z) + float(interior.rim_height_m)
        target_bottom = node_bottom_z(fresh_target)
        target_top = node_top_z(fresh_target)
        vertical_ok = bool(
            target_bottom >= floor_world - 0.025
            and target_bottom <= rim_world - float(scene_cfg.spatial.inside_below_rim_min_m)
            and target_top <= rim_world + 0.05
        )
        relation = context.scene.find_relation(
            observed_target_id,
            "inside",
            str(container_node.object_id),
            allow_uncertain=True,
        )
        relation_evidence["inside"] = relation
        verification["container_containment"] = {
            "containment_fraction": float(containment_fraction),
            "inside_xy": bool(inside_xy),
            "vertical_ok": bool(vertical_ok),
            "target_bottom_world_z_m": float(target_bottom),
            "floor_world_z_m": float(floor_world),
            "rim_world_z_m": float(rim_world),
            "relation_status": relation.get("status") if relation else None,
        }
        if not (inside_xy and vertical_ok):
            verified_relation = False
            failure_outcome = OutcomeCode.PLACE_UNSTABLE
            failure_message = (
                "placed object is not physically contained inside observed container interior"
            )
        elif relation is None or relation.get("status") != "ASSERTED":
            verified_relation = False
            failure_outcome = OutcomeCode.VERIFICATION_INCONCLUSIVE
            failure_message = "inside relation not asserted from fresh observations"
    elif isinstance(destination, SupportDestination):
        support_id = str(destination.support_object_id)
        support_expected_center = (
            [float(v) for v in destination_known_before.position_m]
            if destination_known_before is not None
            else None
        )
        support_node, support_assoc, support_fresh = _fresh_or_carried_node(
            context,
            support_id,
            expected_center=support_expected_center,
            expected_label=str(destination_known_before.label) if destination_known_before else "",
            expected_color=str(destination_known_before.color) if destination_known_before else "",
            radius_m=0.05,
        )
        verification["support_association"] = support_assoc.as_dict()
        verification["support_fresh"] = bool(support_fresh)
        if support_node is None:
            return skill._result(
                context,
                outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                message="support object not freshly observed for placement verification",
                stage_book=book,
                details={**details, "object_released": True},
            )
        support_moved = 0.0
        if support_expected_center is not None:
            support_moved = float(
                np.linalg.norm(
                    np.asarray(support_node.position_m, dtype=float)
                    - np.asarray(support_expected_center, dtype=float)
                )
            )
        support_bottom = node_bottom_z(fresh_target)
        support_top = node_top_z(support_node)
        vertical_gap = float(support_bottom - support_top)
        target_l, target_w = node_footprint_dimensions(fresh_target)
        support_l, support_w = node_footprint_dimensions(support_node)
        overlap = footprint_containment_fraction(
            node_footprint_center(fresh_target),
            node_footprint_yaw(fresh_target),
            target_l,
            target_w,
            outer_center_xy=node_footprint_center(support_node),
            outer_yaw_rad=node_footprint_yaw(support_node),
            outer_length_m=support_l,
            outer_width_m=support_w,
        )
        center_offset = float(
            np.linalg.norm(
                np.asarray(node_footprint_center(fresh_target), dtype=float)
                - np.asarray(node_footprint_center(support_node), dtype=float)
            )
        )
        com_inside = point_in_footprint(
            node_footprint_center(fresh_target),
            center_xy=node_footprint_center(support_node),
            yaw_rad=node_footprint_yaw(support_node),
            length_m=support_l,
            width_m=support_w,
            margin_m=-float(context.config.place.stack_com_margin_m),
        )
        height_gap_limit = float(
            context.config.place.stack_verification_height_tolerance_m
            if stack_mode
            else context.config.place.support_height_tolerance_m
        )
        required_overlap = float(
            context.config.place.stack_min_overlap_fraction
            if stack_mode
            else context.config.place.support_min_overlap_fraction
        )
        relation_on_top = context.scene.find_relation(
            observed_target_id, "on_top_of", str(support_node.object_id), allow_uncertain=True
        )
        relation_supported = context.scene.find_relation(
            observed_target_id,
            "supported_by",
            str(support_node.object_id),
            allow_uncertain=True,
        )
        relation_evidence["on_top_of"] = relation_on_top
        relation_evidence["supported_by"] = relation_supported
        geometry_stable = bool(
            abs(vertical_gap) <= height_gap_limit
            and overlap >= required_overlap
            and com_inside
            and center_offset <= float(context.config.place.stack_max_center_offset_m)
            and support_moved <= float(context.config.scene.unexpected_motion_threshold_m)
        )
        verification["support_verification"] = {
            "vertical_gap_m": float(vertical_gap),
            "height_gap_limit_m": float(height_gap_limit),
            "overlap_fraction": float(overlap),
            "required_overlap_fraction": float(required_overlap),
            "center_offset_m": float(center_offset),
            "com_inside_support": bool(com_inside),
            "support_moved_m": float(support_moved),
            "on_top_of_status": relation_on_top.get("status") if relation_on_top else None,
            "supported_by_status": (
                relation_supported.get("status") if relation_supported else None
            ),
        }
        if not geometry_stable:
            verified_relation = False
            failure_outcome = OutcomeCode.PLACE_UNSTABLE
            failure_message = (
                "stack/placement support geometry, overlap or stability verification failed"
            )
        elif (
            relation_on_top is None
            or relation_supported is None
            or relation_on_top.get("status") != "ASSERTED"
            or relation_supported.get("status") != "ASSERTED"
        ):
            verified_relation = False
            failure_outcome = OutcomeCode.VERIFICATION_INCONCLUSIVE
            failure_message = (
                "on_top_of/supported_by relations not asserted from fresh observations"
            )
    elif isinstance(destination, RelativeDestination):
        reference_id = str(destination.reference_object_id)
        ref_node, ref_assoc, ref_fresh = _fresh_or_carried_node(
            context,
            reference_id,
            expected_label=str(destination_known_before.label) if destination_known_before else "",
            expected_color=str(destination_known_before.color) if destination_known_before else "",
            radius_m=float(context.config.scene.relocation_id_radius_m) + 0.03,
        )
        verification["reference_association"] = ref_assoc.as_dict()
        verification["reference_fresh"] = bool(ref_fresh)
        if ref_node is None:
            return skill._result(
                context,
                outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                message="relative reference object not freshly observed",
                stage_book=book,
                details={**details, "object_released": True},
            )
        relation = context.scene.find_relation(
            observed_target_id,
            str(destination.relation),
            str(ref_node.object_id),
            allow_uncertain=True,
        )
        relation_evidence[str(destination.relation)] = relation
        delta = np.asarray(fresh_target.position_m[:2], dtype=float) - np.asarray(
            ref_node.position_m[:2], dtype=float
        )
        verification["relative_verification"] = {
            "required_relation": str(destination.relation),
            "delta_xy_m": [float(delta[0]), float(delta[1])],
            "relation_status": relation.get("status") if relation else None,
        }
        if relation is None or relation.get("status") != "ASSERTED":
            verified_relation = False
            failure_outcome = OutcomeCode.VERIFICATION_INCONCLUSIVE
            failure_message = f"relative placement relation {destination.relation!r} not asserted from fresh geometry"
    elif isinstance(destination, RegionDestination):
        region_node, region_assoc, region_fresh = _fresh_or_carried_node(
            context,
            str(destination.region_object_id),
            expected_label="marked region",
            radius_m=float(context.config.scene.relocation_id_radius_m) + 0.03,
        )
        verification["region_association"] = region_assoc.as_dict()
        verification["region_fresh"] = bool(region_fresh)
        if region_node is None:
            return skill._result(
                context,
                outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                message="marked region not freshly observed for verification",
                stage_book=book,
                details={**details, "object_released": True},
            )
        target_l, target_w = node_footprint_dimensions(fresh_target)
        region_l, region_w = node_footprint_dimensions(region_node)
        containment = footprint_containment_fraction(
            node_footprint_center(fresh_target),
            node_footprint_yaw(fresh_target),
            target_l,
            target_w,
            outer_center_xy=node_footprint_center(region_node),
            outer_yaw_rad=node_footprint_yaw(region_node),
            outer_length_m=region_l,
            outer_width_m=region_w,
        )
        verification["region_verification"] = {"containment_fraction": float(containment)}
        if containment < 0.80:
            verified_relation = False
            failure_outcome = OutcomeCode.PLACE_UNSTABLE
            failure_message = "placed object is not contained in observed marked region"
    details["relations"] = relation_evidence
    if not verified_relation:
        return skill._result(
            context,
            outcome=failure_outcome,
            message=failure_message,
            stage_book=book,
            details={**details, "object_released": True},
        )
    effects_verified = [f"placed({held_id}, {destination_kind})", "gripper_empty"]
    if isinstance(destination, ContainerDestination):
        effects_verified.append(f"inside({held_id}, {destination.container_object_id})")
    elif isinstance(destination, SupportDestination):
        effects_verified.append(f"on_top_of({held_id}, {destination.support_object_id})")
        effects_verified.append(f"supported_by({held_id}, {destination.support_object_id})")
    elif isinstance(destination, RelativeDestination):
        effects_verified.append(
            f"{destination.relation}({held_id}, {destination.reference_object_id})"
        )
    elif isinstance(destination, RegionDestination):
        effects_verified.append(f"in_region({held_id}, {destination.region_object_id})")
    if association.basis != "persistent_id":
        verification["identity_note"] = (
            "persistent ID was not preserved by tracking; unique spatial relocation "
            "association was used explicitly"
        )
    context.emit_progress("verify_placement", 1.0, held_id, "SUCCEEDED")
    return skill._result(
        context,
        outcome=OutcomeCode.SUCCESS,
        message=(f"{destination_kind} placement verified from fresh observation"),
        stage_book=book,
        details={**details, "final_scene_version": context.scene.scene_version},
        effects={
            "verified": effects_verified,
            "declared": list(skill.effects),
            "object_id": held_id,
            "observed_object_id": observed_target_id,
            "identity_basis": association.basis,
            "destination_kind": destination_kind,
            "placement_verification": verification,
            "relations": relation_evidence,
            "object_released": True,
            "holding_state": context.holding.state.value,
        },
    )


class PlaceSkill(Skill):
    name = "place"
    description = (
        "Transport a verified or provisionally held object with conservative attached geometry, "
        "validate a typed placement destination, descend, release physically, retreat safely and "
        "verify placement from fresh targeted observation."
    )
    parameters_model = PlaceParams
    preconditions = [
        "robot is holding a named object with consistent attachment state",
        "destination typed geometry is freshly observed and sufficiently bounded",
        "conservative fit/stability/clearance checks pass",
        "collision-aware transport, descent and retreat plans exist",
        "safety state is NOMINAL",
    ]
    effects = [
        "gripper_empty",
        "placed(object_id, destination)",
        "applicable inside/on_top_of/supported_by/relative relation verified",
    ]
    outcome_codes = [
        OutcomeCode.SUCCESS,
        OutcomeCode.OBJECT_MOVED,
        OutcomeCode.STALE_SCENE,
        OutcomeCode.SCENE_NOT_USABLE,
        OutcomeCode.SCENE_CHANGED,
        OutcomeCode.RESET_INVALIDATED,
        OutcomeCode.PLACE_UNSTABLE,
        OutcomeCode.GRASP_SLIP,
        OutcomeCode.NO_PLACEMENT_FEASIBLE,
        OutcomeCode.INCOMPATIBLE_CONTAINER,
        OutcomeCode.INSUFFICIENT_SUPPORT,
        OutcomeCode.DESTINATION_UNREACHABLE,
        OutcomeCode.UNREACHABLE,
        OutcomeCode.COLLISION_EVENT,
        OutcomeCode.MOTION_PLAN_FAILED,
        OutcomeCode.RETREAT_UNSAFE,
        OutcomeCode.GRIPPER_FAULT,
        OutcomeCode.VERIFICATION_INCONCLUSIVE,
        OutcomeCode.IDENTITY_UNCERTAIN,
        OutcomeCode.CANCELLED,
        OutcomeCode.TIMEOUT,
        OutcomeCode.ESTOPPED,
        OutcomeCode.INVALID_STATE,
        OutcomeCode.INVALID_PARAMETERS,
    ]
    required_observations = [
        "held-object state and rigid attachment transform",
        "fresh destination geometry or configured table/region",
        "fresh robot/joint/gripper state",
        "post-release fresh observation of placed object and destination",
    ]
    limitations = [
        "Release gap accounts for conservative carried-object clearance and falls physically.",
        "Placement verification uses perception estimates and explicit relations, not privileged state.",
    ]

    def execute(
        self,
        params: PlaceParams,
        context: SkillContext,
        *,
        guard: SkillGuards | None = None,
        cancel: CancelToken,
        deadline: Deadline,
    ) -> SkillResultModel:
        book = _StageBook()
        started = self._start_skill(
            context,
            params,
            guard,
            book,
            target_object_id=params.held_object_id or context.holding.object_id,
        )
        if started is not None:
            return started
        destination = params.destination
        stack_like = isinstance(destination, SupportDestination)
        return _execute_place_sequence(
            self,
            context,
            params,
            destination=destination,
            held_object_id=params.held_object_id,
            stack_mode=stack_like,
            book=book,
            cancel=cancel,
            deadline=deadline,
        )


class StackSkill(Skill):
    name = "stack"
    description = (
        "Place a held object on top of an observed support object after conservative support "
        "height/overlap/center-of-mass feasibility checks and verify on_top_of and supported_by "
        "relations after physical settling."
    )
    parameters_model = StackParams
    preconditions = [
        "robot is holding a named object with consistent attachment",
        "support object is freshly observed, visible, valid and sufficiently supported",
        "conservative footprint overlap and center-of-mass projection stability checks pass",
        "collision-aware transport, descent and retreat plans exist",
        "safety state is NOMINAL",
    ]
    effects = [
        "on_top_of(object_id, support_object_id)",
        "supported_by(object_id, support_object_id)",
        "gripper_empty",
    ]
    outcome_codes = PlaceSkill.outcome_codes
    required_observations = PlaceSkill.required_observations
    limitations = [
        "Stack stability is a conservative geometric proxy verified after settling; not a certified structural analysis.",
    ]

    def execute(
        self,
        params: StackParams,
        context: SkillContext,
        *,
        guard: SkillGuards | None = None,
        cancel: CancelToken,
        deadline: Deadline,
    ) -> SkillResultModel:
        book = _StageBook()
        started = self._start_skill(
            context,
            params,
            guard,
            book,
            target_object_id=params.held_object_id or context.holding.object_id,
        )
        if started is not None:
            return started
        destination = SupportDestination(
            support_object_id=params.support_object_id,
            align_yaw=params.align_yaw,
        )
        return _execute_place_sequence(
            self,
            context,
            params,
            destination=destination,
            held_object_id=params.held_object_id,
            stack_mode=True,
            book=book,
            cancel=cancel,
            deadline=deadline,
        )


class ReleaseSkill(Skill):
    name = "release"
    description = (
        "Open the gripper physically, update holding state only from measured execution evidence "
        "and invalidate affected geometry without claiming final object placement."
    )
    parameters_model = ReleaseParams
    preconditions = [
        "robot is holding or provisionally holding an attached object",
        "safety state is NOMINAL and no emergency stop is latched",
        "gripper command can be issued through the controller",
    ]
    effects = ["released(object_id)", "gripper_empty", "final_position_not_confirmed"]
    outcome_codes = [
        OutcomeCode.SUCCESS,
        OutcomeCode.GRIPPER_FAULT,
        OutcomeCode.GRASP_SLIP,
        OutcomeCode.CANCELLED,
        OutcomeCode.TIMEOUT,
        OutcomeCode.ESTOPPED,
        OutcomeCode.SAFETY_NOT_NOMINAL,
        OutcomeCode.INVALID_STATE,
        OutcomeCode.INVALID_PARAMETERS,
    ]
    required_observations = ["holding state and attachment", "fresh gripper/robot state", "safety"]
    limitations = [
        "Does not confirm final object position; callers must request fresh observation.",
    ]

    def execute(
        self,
        params: ReleaseParams,
        context: SkillContext,
        *,
        guard: SkillGuards | None = None,
        cancel: CancelToken,
        deadline: Deadline,
    ) -> SkillResultModel:
        book = _StageBook()
        started = self._start_skill(
            context,
            params,
            guard,
            book,
            target_object_id=params.held_object_id or context.holding.object_id,
        )
        if started is not None:
            return started
        state = context.holding.state
        if state not in (
            HoldingState.PROVISIONALLY_HELD,
            HoldingState.VERIFIED_HELD,
            HoldingState.UNCERTAIN,
        ):
            return self._result(
                context,
                outcome=OutcomeCode.INVALID_STATE,
                message=f"no held object to release (state {state.value})",
                stage_book=book,
            )
        held_id = str(context.holding.object_id)
        if params.held_object_id and str(params.held_object_id) != held_id:
            return self._result(
                context,
                outcome=OutcomeCode.INVALID_PARAMETERS,
                message=(
                    f"requested release object {params.held_object_id!r} does not match held {held_id!r}"
                ),
                stage_book=book,
            )
        ok_safety, safety_outcome, safety_message, safety = self._safety_gate(context)
        if not ok_safety:
            return self._result(
                context,
                outcome=safety_outcome,
                message=safety_message,
                stage_book=book,
                details={"safety": safety},
            )
        snapshot, snapshot_outcome, snapshot_message = current_snapshot_valid(context)
        if snapshot is None:
            return self._result(
                context,
                outcome=snapshot_outcome,
                message=snapshot_message,
                stage_book=book,
            )
        open_width = (
            float(params.open_width_m)
            if params.open_width_m is not None
            else float(context.config.gripper.open_width_m)
        )
        previous_width = float(snapshot.gripper_width_m)

        def release_stage() -> dict[str, Any]:
            feedback = context.motion.command_gripper(
                open_width,
                max_effort_n=0.0,
                cancel=cancel,
                timeout_s=min(
                    max(0.5, deadline.remaining_s()),
                    float(context.config.timeouts.gripper_timeout_s),
                ),
            )
            after = context.robot_snapshot()
            return {
                "feedback": feedback.as_dict(),
                "measured_width_m": float(after.gripper_width_m) if after.valid else None,
            }

        released, release_error = self._run_stage(
            context,
            book,
            "open_gripper",
            release_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.5,
            target_object_id=held_id,
        )
        if release_error is not None:
            return release_error
        feedback = released["feedback"]
        measured = released["measured_width_m"]
        details = {"release": {**released, "previous_width_m": previous_width}}
        if feedback.get("cancelled"):
            context.holding.mark_uncertain("cancelled while opening gripper for release")
            return self._result(
                context,
                outcome=OutcomeCode.CANCELLED,
                message=f"cancelled during release: {cancel.reason}",
                stage_book=book,
                details=details,
            )
        if feedback.get("estopped"):
            context.holding.mark_uncertain("e-stop during release")
            return self._result(
                context,
                outcome=OutcomeCode.ESTOPPED,
                message="e-stop while opening gripper",
                stage_book=book,
                details=details,
            )
        if feedback.get("timed_out"):
            context.holding.mark_uncertain("release command timed out")
            return self._result(
                context,
                outcome=OutcomeCode.TIMEOUT,
                message="release gripper command timed out",
                stage_book=book,
                details=details,
            )
        if (
            measured is None
            or not feedback.get("accepted")
            or feedback.get("status") not in ("reached", "stalled")
            or measured < float(context.config.gripper.release_min_width_m)
        ):
            context.holding.mark_uncertain("release gripper did not open sufficiently")
            return self._result(
                context,
                outcome=OutcomeCode.GRIPPER_FAULT,
                message=f"gripper did not open for release (measured width {measured})",
                stage_book=book,
                details=details,
            )
        tcp_pose = context.tcp_pose()
        pose_in_tcp = context.holding.pose_in_tcp_pose()
        last_pose = None
        if tcp_pose is not None and pose_in_tcp is not None:
            object_pose = compose_pose(tcp_pose, pose_in_tcp)
            last_pose = {
                "position_m": [float(v) for v in object_pose.position_m],
                "orientation_xyzw": [float(v) for v in object_pose.orientation_xyzw],
                "frame_id": "world",
            }
        context.holding.mark_released(
            object_id=held_id,
            measured_width_m=float(measured),
            last_world_pose=last_pose,
            reason="release skill opened gripper; final position unconfirmed",
        )
        context.scene.invalidate_objects([held_id], "release opened gripper; geometry invalidated")
        return self._result(
            context,
            outcome=OutcomeCode.SUCCESS,
            message="gripper opened; object released but final position not confirmed",
            stage_book=book,
            details=details,
            effects={
                "verified": [f"released({held_id})", "gripper_empty"],
                "declared": list(self.effects),
                "object_id": held_id,
                "final_position_confirmed": False,
                "last_known_world_pose": last_pose,
            },
        )


class PushSkill(Skill):
    name = "push"
    description = (
        "Push an observed object along a validated support-surface corridor using a closed "
        "gripper configuration, monitor safety/tracking and verify resulting displacement from "
        "fresh targeted observation."
    )
    parameters_model = PushParams
    preconditions = [
        "target object exists in fresh perception-derived geometry",
        "push direction/destination and corridor lie on the observed support surface and avoid other objects",
        "closed-gripper pushing configuration reaches the contact face without unintended collision",
        "safety state is NOMINAL and gripper is empty",
    ]
    effects = [
        "pushed(target_object_id, displacement_m)",
        "in_region(target_object_id, region_id) when destination region verified",
    ]
    outcome_codes = [
        OutcomeCode.SUCCESS,
        OutcomeCode.PUSH_UNSAFE,
        OutcomeCode.PUSH_UNSATISFIED,
        OutcomeCode.INSUFFICIENT_GEOMETRY,
        OutcomeCode.OBJECT_NOT_FOUND,
        OutcomeCode.STALE_SCENE,
        OutcomeCode.SCENE_NOT_USABLE,
        OutcomeCode.SCENE_CHANGED,
        OutcomeCode.RESET_INVALIDATED,
        OutcomeCode.UNREACHABLE,
        OutcomeCode.COLLISION_EVENT,
        OutcomeCode.MOTION_PLAN_FAILED,
        OutcomeCode.RETREAT_UNSAFE,
        OutcomeCode.GRIPPER_FAULT,
        OutcomeCode.VERIFICATION_INCONCLUSIVE,
        OutcomeCode.IDENTITY_UNCERTAIN,
        OutcomeCode.CANCELLED,
        OutcomeCode.TIMEOUT,
        OutcomeCode.ESTOPPED,
        OutcomeCode.SAFETY_NOT_NOMINAL,
        OutcomeCode.INVALID_STATE,
        OutcomeCode.INVALID_PARAMETERS,
    ]
    required_observations = [
        "fresh target geometry and support plane",
        "fresh corridor/neighbor geometry",
        "fresh robot/gripper and safety state",
        "post-push fresh targeted observation",
    ]
    limitations = [
        "Pushing relies on friction/contact physics; displacement tolerance is not a certified contact model.",
        "Gripper stays closed during pushing; object pose/rotation may change.",
    ]

    def execute(
        self,
        params: PushParams,
        context: SkillContext,
        *,
        guard: SkillGuards | None = None,
        cancel: CancelToken,
        deadline: Deadline,
    ) -> SkillResultModel:
        book = _StageBook()
        started = self._start_skill(
            context,
            params,
            guard,
            book,
            target_object_id=params.target_object_id,
        )
        if started is not None:
            return started
        details: dict[str, Any] = {"target_object_id": str(params.target_object_id)}
        node, ok, outcome, message = resolve_fresh_node(
            context, params.target_object_id, require_fresh=True
        )
        if not ok or node is None:
            return self._result(
                context, outcome=outcome, message=message, stage_book=book, details=details
            )
        if (
            str(node.node_kind) != "semantic_object"
            or not bool(node.geometry_valid)
            or bool(node.is_unknown_obstacle)
            or bool(node.partial_observation)
            or str(node.visibility_state) != "VISIBLE"
            or str(node.support_surface) in ("", "unknown")
            or str(node.shape).lower() not in ("box", "cylinder", "sphere", "cup", "elongated")
        ):
            return self._result(
                context,
                outcome=OutcomeCode.INSUFFICIENT_GEOMETRY,
                message="push target geometry is invalid, partial, unknown or unsupported",
                stage_book=book,
                details=details,
            )
        ok_empty, empty_message = _empty_holding_allowed(context)
        if not ok_empty:
            return self._result(
                context,
                outcome=OutcomeCode.INVALID_STATE,
                message=empty_message,
                stage_book=book,
                details=details,
            )
        ok_safety, safety_outcome, safety_message, safety = self._safety_gate(context)
        details["safety_before"] = safety
        if not ok_safety:
            return self._result(
                context,
                outcome=safety_outcome,
                message=safety_message,
                stage_book=book,
                details=details,
            )
        snapshot, snapshot_outcome, snapshot_message = current_snapshot_valid(context)
        if snapshot is None:
            return self._result(
                context,
                outcome=snapshot_outcome,
                message=snapshot_message,
                stage_book=book,
                details=details,
            )
        scene_cfg = context.scene.scene_config or context.motion.scene_cfg
        # Resolve direction and requested displacement.
        start_xy = np.asarray(node_footprint_center(node), dtype=float)
        push_dir: np.ndarray | None = None
        goal_xy: np.ndarray | None = None
        region_node = None
        if params.destination_object_id:
            region_node, ok_r, outcome_r, message_r = resolve_fresh_node(
                context, params.destination_object_id, require_fresh=True
            )
            if not ok_r or region_node is None:
                return self._result(
                    context,
                    outcome=outcome_r,
                    message=message_r,
                    stage_book=book,
                    details=details,
                )
            goal_xy = np.asarray(node_footprint_center(region_node), dtype=float)
        elif params.destination_xy is not None:
            goal_xy = np.asarray([float(v) for v in params.destination_xy], dtype=float)
        if goal_xy is not None:
            delta = goal_xy - start_xy
            dist = float(np.linalg.norm(delta))
            if dist <= 1e-6:
                return self._result(
                    context,
                    outcome=OutcomeCode.INVALID_PARAMETERS,
                    message="push destination equals target center",
                    stage_book=book,
                    details=details,
                )
            push_dir = delta / dist
            displacement = dist
            if params.direction_xy is not None and params.displacement_m is not None:
                supplied = np.asarray(params.direction_xy, dtype=float)
                supplied = supplied / max(float(np.linalg.norm(supplied)), 1e-9)
                if float(np.dot(supplied, push_dir)) < 0.7:
                    return self._result(
                        context,
                        outcome=OutcomeCode.INVALID_PARAMETERS,
                        message="direction_xy conflicts with destination direction",
                        stage_book=book,
                        details=details,
                    )
        else:
            direction = np.asarray(params.direction_xy, dtype=float)
            push_dir = direction / max(float(np.linalg.norm(direction)), 1e-9)
            displacement = float(params.displacement_m)
            goal_xy = start_xy + push_dir * displacement
        displacement = float(displacement)
        assert push_dir is not None and goal_xy is not None
        push_cfg = context.config.push
        if displacement < float(push_cfg.min_displacement_m) or displacement > float(
            push_cfg.max_displacement_m
        ):
            return self._result(
                context,
                outcome=OutcomeCode.INVALID_PARAMETERS,
                message=(
                    f"push displacement {displacement:.4f} m outside configured range "
                    f"[{push_cfg.min_displacement_m}, {push_cfg.max_displacement_m}]"
                ),
                stage_book=book,
                details=details,
            )
        lengths = node_footprint_dimensions(node)
        target_length, target_width = lengths
        target_yaw = node_footprint_yaw(node)
        table_z = table_plane_z_at(context.scene.graph, (float(start_xy[0]), float(start_xy[1])))
        if table_z is None:
            table_z = node_bottom_z(node)
        pad_half_vertical = float(context.config.gripper.finger_pad_vertical_half_extent_m)
        contact_height = min(
            float(node_top_z(node)) - 0.005,
            max(
                float(table_z) + float(push_cfg.contact_height_above_support_m),
                float(table_z) + pad_half_vertical + 0.015,
                float(table_z) + float(push_cfg.min_contact_height_above_support_m),
            ),
        )
        pad_bottom = contact_height - pad_half_vertical
        overlap_height = min(contact_height + pad_half_vertical, float(node_top_z(node))) - max(
            pad_bottom, float(node_bottom_z(node))
        )
        if overlap_height < 0.008:
            return self._result(
                context,
                outcome=OutcomeCode.INSUFFICIENT_GEOMETRY,
                message=(
                    f"closed-gripper pad vertical overlap {overlap_height:.4f} m with target is "
                    "insufficient for safe pushing"
                ),
                stage_book=book,
                details={
                    **details,
                    "contact_height_m": float(contact_height),
                    "pad_bottom_m": float(pad_bottom),
                },
            )
        # Choose yaw so closed gripper tool extent is minimal along push direction.
        yaw = float(math.atan2(-push_dir[0], push_dir[1]))
        rotation = np.column_stack(
            [
                np.array([-math.sin(yaw), math.cos(yaw), 0.0]),
                np.array([math.cos(yaw), math.sin(yaw), 0.0]),
                np.array([0.0, 0.0, -1.0]),
            ]
        )
        tool_half_x = float(push_cfg.tool_half_extent_x_m)
        tool_half_y = float(push_cfg.tool_half_extent_y_m)
        object_half_along_d = 0.5 * project_footprint_extent_along(
            target_length, target_width, target_yaw, push_dir
        )
        contact_gap = float(push_cfg.contact_gap_m) + float(push_cfg.tool_contact_gap_m)
        orientation_candidates = (
            ("min_tool_extent_yaw", rotation),
            (
                "min_tool_extent_yaw_flipped",
                rotation @ np.diag([-1.0, -1.0, 1.0]),
            ),
        )
        evaluated_orientations: list[dict[str, Any]] = []
        selected_orientation: dict[str, Any] | None = None
        seed_q = np.asarray(snapshot.arm_q, dtype=float)
        for orientation_name, candidate_rotation in orientation_candidates:
            x_axis = candidate_rotation[:, 0]
            y_axis = candidate_rotation[:, 1]
            tool_extent_along_d = float(
                tool_half_x * abs(float(np.dot(x_axis[:2], push_dir)))
                + tool_half_y * abs(float(np.dot(y_axis[:2], push_dir)))
            )
            candidate_contact_xy = start_xy - push_dir * (
                object_half_along_d + tool_extent_along_d + contact_gap
            )
            candidate_end_xy = candidate_contact_xy + push_dir * displacement
            candidate_contact_center = np.array(
                [candidate_contact_xy[0], candidate_contact_xy[1], contact_height]
            )
            candidate_pre_center = np.array(
                [
                    candidate_contact_xy[0],
                    candidate_contact_xy[1],
                    contact_height + float(push_cfg.approach_gap_m),
                ]
            )
            candidate_end_center = np.array(
                [candidate_end_xy[0], candidate_end_xy[1], contact_height]
            )
            candidate_pre = pose_from_components(
                candidate_pre_center, candidate_rotation, frame_id="world"
            )
            candidate_contact = pose_from_components(
                candidate_contact_center, candidate_rotation, frame_id="world"
            )
            candidate_end = pose_from_components(
                candidate_end_center, candidate_rotation, frame_id="world"
            )
            ik_margins: list[float] = []
            ik_ok = True
            for probe_pose in (candidate_contact, candidate_end):
                try:
                    ik = context.motion.ik_solver.solve(
                        pose_from_spec(probe_pose),
                        seed_q,
                        frame_id="world",
                        gripper_width_m=float(push_cfg.gripper_width_m),
                        number_of_restarts=3,
                        timeout_s=1.0,
                    )
                except Exception:  # noqa: BLE001
                    ik = None
                if ik is None or not ik.success or ik.solution is None:
                    ik_ok = False
                    ik_margins.append(-1.0)
                else:
                    ik_margins.append(float(context.motion.joint_limit_margin(ik.solution)))
            score = min(ik_margins) if ik_ok else -1.0
            candidate_record = {
                "name": orientation_name,
                "score": float(score),
                "ik_ok": bool(ik_ok),
                "ik_joint_limit_margins": [float(v) for v in ik_margins],
                "tool_extent_along_push_m": float(tool_extent_along_d),
                "contact_xy_m": [float(v) for v in candidate_contact_xy],
            }
            evaluated_orientations.append(candidate_record)
            if selected_orientation is None or score > float(selected_orientation["score"]):
                selected_orientation = {
                    **candidate_record,
                    "rotation": candidate_rotation,
                    "tool_extent_along_d": tool_extent_along_d,
                    "contact_xy": candidate_contact_xy,
                    "end_xy": candidate_end_xy,
                    "pre_pose": candidate_pre,
                    "contact_pose": candidate_contact,
                    "end_pose": candidate_end,
                    "end_center": candidate_end_center,
                }
        assert selected_orientation is not None
        rotation = selected_orientation["rotation"]
        tool_extent_along_d = float(selected_orientation["tool_extent_along_d"])
        pre_contact_pose = selected_orientation["pre_pose"]
        contact_pose = selected_orientation["contact_pose"]
        push_end_pose = selected_orientation["end_pose"]
        push_end_center = selected_orientation["end_center"]
        details["push_orientation_selection"] = {
            "selected_name": str(selected_orientation["name"]),
            "selected_score": float(selected_orientation["score"]),
            "candidates": [
                {key: value for key, value in item.items() if key != "rotation"}
                for item in evaluated_orientations
            ],
        }
        retreat_center = push_end_center - np.array([push_dir[0], push_dir[1], 0.0]) * float(
            push_cfg.retreat_distance_m
        )
        retreat_pose = pose_from_components(retreat_center, rotation, frame_id="world")
        expected_final_xy = start_xy + push_dir * displacement
        details["push_plan"] = {
            "start_xy_m": [float(v) for v in start_xy],
            "goal_xy_m": [float(v) for v in goal_xy],
            "expected_final_xy_m": [float(v) for v in expected_final_xy],
            "direction_xy": [float(v) for v in push_dir],
            "requested_displacement_m": displacement,
            "contact_height_m": float(contact_height),
            "tool_extent_along_push_m": float(tool_extent_along_d),
            "object_half_extent_along_push_m": float(object_half_along_d),
            "contact_gap_m": float(contact_gap),
            "orientation_name": str(selected_orientation["name"]),
            "pre_contact_pose": pre_contact_pose.model_dump(mode="json"),
            "contact_pose": contact_pose.model_dump(mode="json"),
            "push_end_pose": push_end_pose.model_dump(mode="json"),
            "retreat_pose": retreat_pose.model_dump(mode="json"),
            "region_object_id": params.destination_object_id or "",
        }
        # Validate support surface corridor and neighbor clearance.
        (xmin, xmax), (ymin, ymax) = (
            (
                float(scene_cfg.table_plane.center_m[0])
                - float(scene_cfg.table_plane.half_extents_m[0]),
                float(scene_cfg.table_plane.center_m[0])
                + float(scene_cfg.table_plane.half_extents_m[0]),
            ),
            (
                float(scene_cfg.table_plane.center_m[1])
                - float(scene_cfg.table_plane.half_extents_m[1]),
                float(scene_cfg.table_plane.center_m[1])
                + float(scene_cfg.table_plane.half_extents_m[1]),
            ),
        )
        corridor_margin = float(push_cfg.corridor_margin_m)
        corridor_ok = True
        corridor_failures: list[str] = []
        for fraction in np.linspace(0.0, 1.0, 9):
            center_f = start_xy + (goal_xy - start_xy) * float(fraction)
            from .pose_utils import footprint_corners

            corners = footprint_corners(
                (float(center_f[0]), float(center_f[1])),
                target_yaw,
                target_length,
                target_width,
            )
            if (
                np.any(corners[:, 0] < xmin + corridor_margin)
                or np.any(corners[:, 0] > xmax - corridor_margin)
                or np.any(corners[:, 1] < ymin + corridor_margin)
                or np.any(corners[:, 1] > ymax - corridor_margin)
            ):
                corridor_ok = False
                corridor_failures.append("support_boundary_exceeded")
                break
        neighbor_conflicts: list[dict[str, Any]] = []
        for other in context.scene.graph.objects:
            if (
                other.object_id == node.object_id
                or other.object_id in context.scene.invalidated_ids
            ):
                continue
            if str(other.node_kind) == "visual_region":
                continue
            other_l, other_w = node_footprint_dimensions(other)
            if other_l <= 0.0 or other_w <= 0.0:
                continue
            # Check swept target footprint against other footprint over corridor.
            min_overlap = 0.0
            for fraction in np.linspace(0.0, 1.0, 11):
                c = start_xy + (goal_xy - start_xy) * float(fraction)
                overlap = footprint_containment_fraction(
                    (float(c[0]), float(c[1])),
                    target_yaw,
                    target_length,
                    target_width,
                    outer_center_xy=node_footprint_center(other),
                    outer_yaw_rad=node_footprint_yaw(other),
                    outer_length_m=other_l + 2.0 * corridor_margin,
                    outer_width_m=other_w + 2.0 * corridor_margin,
                )
                min_overlap = max(min_overlap, float(overlap))
            if min_overlap > 0.05:
                neighbor_conflicts.append(
                    {
                        "object_id": other.object_id,
                        "node_kind": other.node_kind,
                        "swept_overlap_fraction": float(min_overlap),
                    }
                )
        if neighbor_conflicts:
            corridor_ok = False
            corridor_failures.append("neighbor_in_push_corridor")
        region_goal_containment = None
        if region_node is not None:
            region_l, region_w = node_footprint_dimensions(region_node)
            region_goal_containment = footprint_containment_fraction(
                (float(goal_xy[0]), float(goal_xy[1])),
                target_yaw,
                target_length,
                target_width,
                outer_center_xy=node_footprint_center(region_node),
                outer_yaw_rad=node_footprint_yaw(region_node),
                outer_length_m=region_l,
                outer_width_m=region_w,
            )
            if region_goal_containment < 0.80:
                corridor_failures.append("goal_not_contained_in_marked_region")
                corridor_ok = False
        details["corridor_validation"] = {
            "valid": bool(corridor_ok),
            "failures": corridor_failures,
            "bounds_m": {
                "x": [float(xmin), float(xmax)],
                "y": [float(ymin), float(ymax)],
            },
            "corridor_margin_m": float(corridor_margin),
            "neighbor_conflicts": neighbor_conflicts,
            "region_goal_containment_fraction": region_goal_containment,
        }
        if not corridor_ok:
            return self._result(
                context,
                outcome=OutcomeCode.PUSH_UNSAFE,
                message="push corridor rejected: " + ", ".join(corridor_failures),
                stage_book=book,
                details=details,
            )

        # Close gripper to a narrow fixed pushing configuration.
        push_gripper_width = float(push_cfg.gripper_width_m)

        def close_gripper_stage() -> dict[str, Any]:
            feedback = context.motion.command_gripper(
                push_gripper_width,
                max_effort_n=0.0,
                cancel=cancel,
                timeout_s=min(
                    max(0.5, deadline.remaining_s()),
                    float(context.config.timeouts.gripper_timeout_s),
                ),
            )
            after = context.robot_snapshot()
            return {
                "feedback": feedback.as_dict(),
                "measured_width_m": float(after.gripper_width_m) if after.valid else None,
            }

        closed, close_error = self._run_stage(
            context,
            book,
            "close_gripper_for_push",
            close_gripper_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.12,
            target_object_id=str(node.object_id),
        )
        if close_error is not None:
            return close_error
        close_fb = closed["feedback"]
        details["closed_gripper"] = closed
        if close_fb.get("cancelled"):
            return self._result(
                context,
                outcome=OutcomeCode.CANCELLED,
                message="cancelled while closing gripper for push",
                stage_book=book,
                details=details,
            )
        if close_fb.get("estopped"):
            return self._result(
                context,
                outcome=OutcomeCode.ESTOPPED,
                message="e-stop while closing gripper for push",
                stage_book=book,
                details=details,
            )
        if close_fb.get("timed_out"):
            return self._result(
                context,
                outcome=OutcomeCode.TIMEOUT,
                message="gripper close timed out before push",
                stage_book=book,
                details=details,
            )
        if (
            not close_fb.get("accepted")
            or close_fb.get("status") not in ("reached", "stalled")
            or closed.get("measured_width_m") is None
            or abs(float(closed["measured_width_m"]) - push_gripper_width) > 0.006
        ):
            return self._result(
                context,
                outcome=OutcomeCode.GRIPPER_FAULT,
                message="gripper did not reach narrow pushing configuration",
                stage_book=book,
                details=details,
            )
        snapshot_closed, outcome_closed, message_closed = current_snapshot_valid(context)
        if snapshot_closed is None:
            return self._result(
                context,
                outcome=outcome_closed,
                message=message_closed,
                stage_book=book,
                details=details,
            )
        closed_width = float(snapshot_closed.gripper_width_m)

        def plan_precontact_stage() -> dict[str, Any]:
            info, sync_outcome, sync_message = sync_motion_scene(
                context,
                carried=None,
                allowed_contact_target_id=str(node.object_id),
                allowed_contact_links=context.config.motion.arm_allowed_contact_links,
                robot_snapshot=snapshot_closed,
            )
            if info is None:
                return {
                    "success": False,
                    "outcome": sync_outcome,
                    "message": sync_message,
                    "planned": None,
                    "sync": None,
                }
            planned = context.motion.plan_joint(
                start_q=snapshot_closed.arm_q,
                goal_pose=pose_from_spec(pre_contact_pose),
                gripper_width_m=closed_width,
                timeout_s=min(
                    max(0.2, deadline.remaining_s()),
                    float(push_cfg.pre_contact_planning_timeout_s),
                ),
                prefer_direct=True,
            )
            return {
                "success": planned.success,
                "outcome": planned.outcome,
                "message": f"pre-contact planning failed: {planned.message}",
                "planned": planned,
                "sync": info,
            }

        pre_plan, pre_plan_error = self._run_stage(
            context,
            book,
            "plan_pre_contact_push_pose",
            plan_precontact_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.22,
            target_object_id=str(node.object_id),
        )
        if pre_plan_error is not None:
            return pre_plan_error
        details["pre_contact_plan"] = {
            "success": pre_plan["success"],
            "sync": pre_plan.get("sync"),
            "planned": pre_plan["planned"].as_dict() if pre_plan.get("planned") else None,
        }
        if not pre_plan["success"]:
            return self._result(
                context,
                outcome=pre_plan["outcome"],
                message=pre_plan["message"],
                stage_book=book,
                details=details,
            )

        def exec_pre() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
            ok_e, outcome_e, message_e, result = execute_planned_motion(
                context,
                pre_plan["planned"],
                gripper_width_m=closed_width,
                cancel=cancel,
                deadline=deadline,
            )
            return ok_e, outcome_e, message_e, result.as_dict() if result is not None else {}

        pre_exec, pre_exec_error = self._run_stage(
            context,
            book,
            "execute_pre_contact_push_pose",
            exec_pre,
            cancel=cancel,
            deadline=deadline,
            progress=0.34,
            target_object_id=str(node.object_id),
        )
        if pre_exec_error is not None:
            return pre_exec_error
        ok_pre, pre_outcome, pre_message, pre_execution = pre_exec
        details["pre_contact_execution"] = pre_execution
        if not ok_pre:
            return self._result(
                context,
                outcome=pre_outcome,
                message=pre_message,
                stage_book=book,
                details=details,
            )
        snapshot_pre_contact, outcome_prec, message_prec = current_snapshot_valid(context)
        if snapshot_pre_contact is None:
            return self._result(
                context,
                outcome=outcome_prec,
                message=message_prec,
                stage_book=book,
                details=details,
            )

        def plan_contact_approach_stage() -> Any:
            info, sync_outcome, sync_message = sync_motion_scene(
                context,
                carried=None,
                allowed_contact_target_id=str(node.object_id),
                allowed_contact_links=context.config.motion.arm_allowed_contact_links,
                robot_snapshot=snapshot_pre_contact,
            )
            if info is None:
                raise RuntimeError(f"scene sync failed ({sync_outcome.value}): {sync_message}")
            approach_timeout = min(
                max(0.2, deadline.remaining_s()),
                float(push_cfg.pre_contact_planning_timeout_s),
            )
            cart = context.motion.plan_cartesian(
                pose_from_spec(contact_pose),
                start_q=snapshot_pre_contact.arm_q,
                gripper_width_m=closed_width,
                timeout_s=approach_timeout,
                translation_step_m=float(context.config.grasp.approach_translation_step_m),
                orientation_step_rad=float(context.config.grasp.approach_orientation_step_rad),
                max_joint_step_rad=float(context.config.grasp.approach_max_joint_step_rad),
            )
            if cart.success or deadline.remaining_s() <= 0.4:
                return cart
            fallback = context.motion.plan_joint(
                start_q=snapshot_pre_contact.arm_q,
                goal_pose=pose_from_spec(contact_pose),
                gripper_width_m=closed_width,
                timeout_s=min(
                    max(0.2, deadline.remaining_s()),
                    float(push_cfg.pre_contact_planning_timeout_s),
                ),
                seed=int(context.config.motion.rrt_seed),
                prefer_direct=True,
            )
            return fallback if fallback.success else cart

        contact_plan, contact_plan_error = self._run_stage(
            context,
            book,
            "plan_push_contact_approach",
            plan_contact_approach_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.42,
            target_object_id=str(node.object_id),
        )
        if contact_plan_error is not None:
            return contact_plan_error
        details["contact_approach_plan"] = contact_plan.as_dict()
        if not contact_plan.success:
            return self._result(
                context,
                outcome=contact_plan.outcome,
                message=f"push contact approach planning failed: {contact_plan.message}",
                stage_book=book,
                details=details,
            )

        def exec_contact_stage() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
            ok_e, outcome_e, message_e, result = execute_planned_motion(
                context,
                contact_plan,
                gripper_width_m=closed_width,
                cancel=cancel,
                deadline=deadline,
            )
            return ok_e, outcome_e, message_e, result.as_dict() if result is not None else {}

        contact_exec, contact_exec_error = self._run_stage(
            context,
            book,
            "execute_push_contact_approach",
            exec_contact_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.50,
            target_object_id=str(node.object_id),
        )
        if contact_exec_error is not None:
            return contact_exec_error
        ok_contact, contact_outcome, contact_message, contact_execution = contact_exec
        details["contact_approach_execution"] = contact_execution
        if not ok_contact:
            return self._result(
                context,
                outcome=contact_outcome,
                message=contact_message,
                stage_book=book,
                details=details,
            )
        snapshot_at_contact, outcome_atc, message_atc = current_snapshot_valid(context)
        if snapshot_at_contact is None:
            return self._result(
                context,
                outcome=outcome_atc,
                message=message_atc,
                stage_book=book,
                details=details,
            )

        def plan_push_stage() -> Any:
            info, sync_outcome, sync_message = sync_motion_scene(
                context,
                carried=None,
                allowed_contact_target_id=str(node.object_id),
                allowed_contact_links=context.config.motion.arm_allowed_contact_links,
                robot_snapshot=snapshot_at_contact,
            )
            if info is None:
                raise RuntimeError(f"scene sync failed ({sync_outcome.value}): {sync_message}")
            speed_scale = (
                float(params.speed_scale)
                if params.speed_scale is not None
                else float(push_cfg.speed_scale)
            )
            push_timeout = min(
                max(0.2, deadline.remaining_s()),
                float(push_cfg.push_planning_timeout_s),
            )
            push_plan = context.motion.plan_cartesian(
                pose_from_spec(push_end_pose),
                start_q=snapshot_at_contact.arm_q,
                gripper_width_m=closed_width,
                timeout_s=push_timeout,
                translation_step_m=float(context.config.grasp.approach_translation_step_m),
                orientation_step_rad=float(context.config.grasp.approach_orientation_step_rad),
                max_joint_step_rad=float(context.config.grasp.approach_max_joint_step_rad),
                speed_scale=speed_scale,
            )
            if push_plan.success or deadline.remaining_s() <= 0.4:
                return push_plan
            # A straight push is required physically; retry with finer
            # Cartesian spacing to avoid an IK branch jump near wrist limits
            # before reporting failure.
            finer = context.motion.plan_cartesian(
                pose_from_spec(push_end_pose),
                start_q=snapshot_at_contact.arm_q,
                gripper_width_m=closed_width,
                timeout_s=min(
                    max(0.2, deadline.remaining_s()),
                    float(push_cfg.push_planning_timeout_s),
                ),
                translation_step_m=0.5 * float(context.config.grasp.approach_translation_step_m),
                orientation_step_rad=float(context.config.grasp.approach_orientation_step_rad),
                max_joint_step_rad=float(context.config.grasp.approach_max_joint_step_rad),
                speed_scale=speed_scale,
            )
            return finer if finer.success else push_plan

        push_plan, push_plan_error = self._run_stage(
            context,
            book,
            "plan_push_motion",
            plan_push_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.58,
            target_object_id=str(node.object_id),
        )
        if push_plan_error is not None:
            return push_plan_error
        details["push_motion_plan"] = push_plan.as_dict()
        if not push_plan.success:
            return self._result(
                context,
                outcome=push_plan.outcome,
                message=f"push motion planning failed: {push_plan.message}",
                stage_book=book,
                details=details,
            )

        def exec_push_stage() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
            ok_e, outcome_e, message_e, result = execute_planned_motion(
                context,
                push_plan,
                gripper_width_m=closed_width,
                cancel=cancel,
                deadline=deadline,
            )
            return ok_e, outcome_e, message_e, result.as_dict() if result is not None else {}

        push_exec, push_exec_error = self._run_stage(
            context,
            book,
            "execute_push_motion",
            exec_push_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.68,
            target_object_id=str(node.object_id),
        )
        if push_exec_error is not None:
            return push_exec_error
        ok_push, push_outcome, push_message, push_execution = push_exec
        details["push_motion_execution"] = push_execution
        if not ok_push:
            return self._result(
                context,
                outcome=push_outcome,
                message=push_message,
                stage_book=book,
                details=details,
            )
        snapshot_after_push, outcome_ap, message_ap = current_snapshot_valid(context)
        if snapshot_after_push is None:
            return self._result(
                context,
                outcome=outcome_ap,
                message=message_ap,
                stage_book=book,
                details=details,
            )
        safety_after_push = context.safety_state()
        details["safety_after_push"] = safety_after_push.as_dict()
        if not safety_after_push.permits_motion:
            mapped = (
                OutcomeCode.ESTOPPED
                if safety_after_push.estop_engaged or safety_after_push.state == "ESTOP"
                else OutcomeCode.SAFETY_NOT_NOMINAL
            )
            return self._result(
                context,
                outcome=mapped,
                message=f"safety state {safety_after_push.state} not NOMINAL after push",
                stage_book=book,
                details=details,
            )

        def plan_retreat_stage() -> Any:
            info, sync_outcome, sync_message = sync_motion_scene(
                context,
                carried=None,
                allowed_contact_target_id=str(node.object_id),
                allowed_contact_links=context.config.motion.arm_allowed_contact_links,
                robot_snapshot=snapshot_after_push,
            )
            if info is None:
                raise RuntimeError(f"scene sync failed ({sync_outcome.value}): {sync_message}")
            return context.motion.plan_cartesian(
                pose_from_spec(retreat_pose),
                start_q=snapshot_after_push.arm_q,
                gripper_width_m=closed_width,
                timeout_s=min(
                    max(0.2, deadline.remaining_s()),
                    float(context.config.timeouts.planning_timeout_s),
                ),
                translation_step_m=float(context.config.retreat.translation_step_m),
                max_joint_step_rad=float(context.config.retreat.max_joint_step_rad),
            )

        retreat_plan, retreat_plan_error = self._run_stage(
            context,
            book,
            "plan_push_retreat",
            plan_retreat_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.76,
            target_object_id=str(node.object_id),
        )
        if retreat_plan_error is not None:
            return retreat_plan_error
        details["retreat_plan"] = retreat_plan.as_dict()
        if not retreat_plan.success:
            return self._result(
                context,
                outcome=OutcomeCode.RETREAT_UNSAFE,
                message=f"push retreat planning failed: {retreat_plan.message}",
                stage_book=book,
                details=details,
            )

        def exec_retreat_stage() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
            ok_e, outcome_e, message_e, result = execute_planned_motion(
                context,
                retreat_plan,
                gripper_width_m=closed_width,
                cancel=cancel,
                deadline=deadline,
            )
            return ok_e, outcome_e, message_e, result.as_dict() if result is not None else {}

        retreat_exec, retreat_exec_error = self._run_stage(
            context,
            book,
            "execute_push_retreat",
            exec_retreat_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.82,
            target_object_id=str(node.object_id),
        )
        if retreat_exec_error is not None:
            return retreat_exec_error
        ok_retreat, retreat_outcome, retreat_message, retreat_execution = retreat_exec
        details["retreat_execution"] = retreat_execution
        if not ok_retreat:
            return self._result(
                context,
                outcome=retreat_outcome,
                message=retreat_message,
                stage_book=book,
                details=details,
            )
        context.scene.invalidate_objects(
            [str(node.object_id)], "push completed; target geometry invalidated"
        )
        expected_final_center = np.array(
            [
                float(expected_final_xy[0]),
                float(expected_final_xy[1]),
                float(node.position_m[2]),
            ],
            dtype=float,
        )
        neighbor_query_ids: list[str] = []
        if region_node is not None:
            neighbor_query_ids.append(str(region_node.object_id))
        for other in context.scene.graph.objects:
            if (
                other.object_id == node.object_id
                or other.object_id in context.scene.invalidated_ids
            ):
                continue
            if str(other.node_kind) != "semantic_object":
                continue
            distance_to_path = float(np.linalg.norm(np.asarray(other.position_m[:2]) - start_xy))
            # Also include objects near the swept segment midpoint/end.
            for frac in (0.0, 0.5, 1.0):
                point = start_xy + (goal_xy - start_xy) * frac
                distance_to_path = min(
                    distance_to_path,
                    float(np.linalg.norm(np.asarray(other.position_m[:2]) - point)),
                )
            if distance_to_path <= 0.30:
                neighbor_query_ids.append(str(other.object_id))
        query_ids = [str(node.object_id)] + [
            q for q in neighbor_query_ids if q != str(node.object_id)
        ]
        query_ids = query_ids[: int(context.config.scene.query_max_objects)]
        details["verification_query_object_ids"] = query_ids
        relocation_hints = [
            {
                "persistent_id": str(node.object_id),
                "expected_center_xyz": [float(v) for v in expected_final_center],
                "radius_m": max(
                    float(push_cfg.position_tolerance_m) + float(push_cfg.lateral_tolerance_m),
                    0.12,
                ),
                "expected_label": str(node.label),
                "expected_color": str(node.color),
                "min_geometry_quality": 0.20,
            }
        ]
        baseline_centers = {
            str(other.object_id): [float(v) for v in other.position_m]
            for other in context.scene.graph.objects
            if other.object_id != node.object_id
        }

        def verify_refresh_stage() -> Any:
            return refresh_scene_with_budget(
                context,
                reason="push_post_execution_verification",
                mode="TARGETED",
                query_object_ids=query_ids,
                relocation_hints=relocation_hints,
                expected_manipulated_ids=[str(node.object_id)],
                cancel=cancel,
                deadline=deadline,
            )

        refresh, refresh_error = self._run_stage(
            context,
            book,
            "post_push_targeted_verification",
            verify_refresh_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.90,
            target_object_id=str(node.object_id),
        )
        if refresh_error is not None:
            return refresh_error
        details["post_refresh"] = {
            "success": refresh.success,
            "outcome": refresh.outcome.value,
            "message": refresh.message,
            "scene_version": refresh.scene_version,
            "fresh_object_ids": list(refresh.fresh_object_ids),
            "unexpected_changes": list(refresh.unexpected_changes),
        }
        refreshed_graph = context.scene.graph
        if refreshed_graph is not None:
            details["post_refresh_scene"] = {
                "observation_id": str(context.scene.observation_id),
                "scene_version": int(context.scene.scene_version),
                "fresh_object_ids": sorted(context.scene.fresh_ids),
                "carried_over_object_ids": sorted(context.scene.carried_over_ids),
                "invalidated_object_ids": sorted(context.scene.invalidated_ids),
                "processing_status": str(refreshed_graph.metadata.processing_status),
                "scene_freshness": str(refreshed_graph.metadata.scene_freshness),
                "objects": [
                    {
                        "object_id": str(item.object_id),
                        "label": str(item.label),
                        "color": str(item.color),
                        "shape": str(item.shape),
                        "node_kind": str(item.node_kind),
                        "position_m": [float(v) for v in item.position_m],
                        "size_m": [float(v) for v in item.size_m],
                        "geometry_valid": bool(item.geometry_valid),
                        "geometry_quality": float(item.geometry_quality),
                        "manipulation_eligible": bool(item.manipulation_eligible),
                        "ineligibility_reasons": list(item.manipulation_ineligibility_reasons),
                        "fresh": bool(item.object_id in context.scene.fresh_ids),
                    }
                    for item in refreshed_graph.objects
                ],
                "rejected_detections": [
                    {str(k): str(v) for k, v in item.items()}
                    for item in refreshed_graph.metadata.rejected_detections[:12]
                ],
                "abstentions": [dict(item) for item in refreshed_graph.abstentions[:12]],
            }
        if not refresh.success:
            mapped = refresh.outcome
            if mapped in (
                OutcomeCode.ESTOPPED,
                OutcomeCode.CANCELLED,
                OutcomeCode.TIMEOUT,
                OutcomeCode.RESET_INVALIDATED,
                OutcomeCode.SCENE_CHANGED,
            ):
                return self._result(
                    context,
                    outcome=mapped,
                    message=refresh.message,
                    stage_book=book,
                    details=details,
                )
            return self._result(
                context,
                outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                message=f"post-push scene refresh unavailable: {refresh.message}",
                stage_book=book,
                details=details,
            )
        association = context.scene.associate_relocated_node(
            str(node.object_id),
            expected_center_xyz=[float(v) for v in expected_final_center],
            expected_label=str(node.label),
            expected_color=str(node.color),
            radius_m=max(
                float(push_cfg.position_tolerance_m) + float(push_cfg.lateral_tolerance_m),
                0.12,
            ),
            require_fresh=True,
        )
        details["target_association"] = association.as_dict()
        if association.ambiguous:
            return self._result(
                context,
                outcome=OutcomeCode.IDENTITY_UNCERTAIN,
                message=association.message,
                stage_book=book,
                details=details,
            )
        if not association.matched or association.node is None:
            return self._result(
                context,
                outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                message="pushed target not observed freshly after retreat",
                stage_book=book,
                details=details,
            )
        fresh_target = association.node
        actual_center = np.asarray(fresh_target.position_m, dtype=float)
        actual_delta = actual_center[:2] - start_xy
        longitudinal = float(np.dot(actual_delta, push_dir))
        lateral = float(abs(np.dot(actual_delta, np.array([-push_dir[1], push_dir[0]]))))
        z_change = float(actual_center[2] - float(node.position_m[2]))
        position_tolerance = (
            float(params.position_tolerance_m)
            if params.position_tolerance_m is not None
            else float(push_cfg.position_tolerance_m)
        )
        lateral_tolerance = (
            float(params.lateral_tolerance_m)
            if params.lateral_tolerance_m is not None
            else float(push_cfg.lateral_tolerance_m)
        )
        verification: dict[str, Any] = {
            "observed_object_id": fresh_target.object_id,
            "actual_center_m": [float(v) for v in actual_center],
            "actual_displacement_m": float(longitudinal),
            "requested_displacement_m": float(displacement),
            "displacement_error_m": float(abs(longitudinal - displacement)),
            "lateral_deviation_m": float(lateral),
            "vertical_change_m": float(z_change),
            "position_tolerance_m": float(position_tolerance),
            "lateral_tolerance_m": float(lateral_tolerance),
            "fresh_partial_observation": bool(fresh_target.partial_observation),
        }
        details["push_verification"] = verification
        if not bool(fresh_target.geometry_valid) or bool(fresh_target.partial_observation):
            return self._result(
                context,
                outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                message="pushed target observation is partial or geometrically invalid",
                stage_book=book,
                details=details,
            )
        if abs(z_change) > 0.035:
            return self._result(
                context,
                outcome=OutcomeCode.PUSH_UNSATISFIED,
                message=f"pushed target vertical change {z_change:.4f} m indicates tip/lift",
                stage_book=book,
                details=details,
            )
        if abs(longitudinal - displacement) > position_tolerance or lateral > lateral_tolerance:
            return self._result(
                context,
                outcome=OutcomeCode.PUSH_UNSATISFIED,
                message=(
                    f"push displacement {longitudinal:.4f} m / lateral {lateral:.4f} m "
                    f"outside tolerances for requested {displacement:.4f} m"
                ),
                stage_book=book,
                details=details,
            )
        # Verify neighbor objects were not unintentionally moved.
        neighbor_checks: dict[str, Any] = {}
        moved_neighbors: list[str] = []
        for object_id, baseline in baseline_centers.items():
            if object_id not in refresh.fresh_object_ids:
                continue
            fresh_other = context.scene.graph.object_by_id(object_id)
            if fresh_other is None or fresh_other.node_kind != "semantic_object":
                continue
            movement = float(
                np.linalg.norm(
                    np.asarray(fresh_other.position_m, dtype=float)
                    - np.asarray(baseline, dtype=float)
                )
            )
            neighbor_checks[object_id] = float(movement)
            if movement > float(push_cfg.max_adjacent_object_motion_m):
                moved_neighbors.append(object_id)
        verification["neighbor_displacements_m"] = neighbor_checks
        if moved_neighbors:
            return self._result(
                context,
                outcome=OutcomeCode.SCENE_CHANGED,
                message="unintended neighbor movement detected: " + ", ".join(moved_neighbors),
                stage_book=book,
                details=details,
            )
        region_containment = None
        verified_region = False
        if params.destination_object_id:
            fresh_region, region_assoc, region_fresh = _fresh_or_carried_node(
                context,
                str(params.destination_object_id),
                expected_label=str(region_node.label) if region_node is not None else "",
                radius_m=float(context.config.scene.relocation_id_radius_m) + 0.03,
            )
            verification["region_association"] = region_assoc.as_dict()
            verification["region_fresh"] = bool(region_fresh)
            if fresh_region is None:
                return self._result(
                    context,
                    outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                    message="marked region not freshly observed for push verification",
                    stage_book=book,
                    details=details,
                )
            target_l, target_w = node_footprint_dimensions(fresh_target)
            region_l, region_w = node_footprint_dimensions(fresh_region)
            region_containment = footprint_containment_fraction(
                node_footprint_center(fresh_target),
                node_footprint_yaw(fresh_target),
                target_l,
                target_w,
                outer_center_xy=node_footprint_center(fresh_region),
                outer_yaw_rad=node_footprint_yaw(fresh_region),
                outer_length_m=region_l,
                outer_width_m=region_w,
            )
            verification["region_containment_fraction"] = float(region_containment)
            if region_containment < 0.80:
                return self._result(
                    context,
                    outcome=OutcomeCode.PUSH_UNSATISFIED,
                    message=(
                        f"pushed object region containment {region_containment:.3f} below 0.80"
                    ),
                    stage_book=book,
                    details=details,
                )
            verified_region = True
        effects_verified = [
            f"pushed({node.object_id}, displacement={longitudinal:.4f})",
            "gripper_empty",
        ]
        if verified_region and params.destination_object_id:
            effects_verified.append(f"in_region({node.object_id}, {params.destination_object_id})")
        context.emit_progress("verify_push", 1.0, str(node.object_id), "SUCCEEDED")
        return self._result(
            context,
            outcome=OutcomeCode.SUCCESS,
            message="push displacement verified from fresh observation",
            stage_book=book,
            details=details,
            effects={
                "verified": effects_verified,
                "declared": list(self.effects),
                "object_id": str(node.object_id),
                "displacement_m": float(longitudinal),
                "lateral_deviation_m": float(lateral),
                "region_containment_fraction": region_containment,
                "identity_basis": association.basis,
            },
        )
