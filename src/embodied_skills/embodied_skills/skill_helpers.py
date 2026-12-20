"""Shared execution helpers for staged skill implementations."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from embodied_motion.collision_objects import CarriedObjectAttachment
from embodied_motion.planning_types import ExecutionResult, ExecutionStatus

from .context import CancelToken, Deadline, RobotSnapshot
from .scene_state import SceneRefreshResult, SkillSceneSession
from .types import OutcomeCode


def scene_available(context: Any) -> tuple[bool, OutcomeCode, str]:
    session: SkillSceneSession = context.scene
    if not session.has_graph or not session.initialized:
        return False, OutcomeCode.SCENE_NOT_USABLE, "no initialized live scene graph"
    if not bool(session.planning_usable):
        return False, OutcomeCode.SCENE_NOT_USABLE, "scene graph is not planning usable"
    if session.freshness not in context.config.scene.allowed_freshness:
        return (
            False,
            OutcomeCode.STALE_SCENE,
            f"scene freshness {session.freshness} is not usable for manipulation",
        )
    return True, OutcomeCode.SUCCESS, ""


def resolve_fresh_node(
    context: Any,
    object_id: str,
    *,
    require_fresh: bool = True,
) -> tuple[Any | None, bool, OutcomeCode, str]:
    ok, outcome, message = scene_available(context)
    if not ok:
        return None, False, outcome, message
    node, outcome, message = context.scene.get_graph_node(
        str(object_id), require_fresh=require_fresh
    )
    if node is None:
        return None, False, outcome, message
    return node, True, OutcomeCode.SUCCESS, ""


def carrying_attachment(context: Any) -> tuple[CarriedObjectAttachment | None, str]:
    pair = context.holding.require_attachment()
    if pair is None:
        return None, ""
    obj, pose_in_tcp = pair
    return CarriedObjectAttachment(obj, pose_in_tcp), obj.object_id


def sync_motion_scene(
    context: Any,
    *,
    exclude_object_ids: Sequence[str] = (),
    carried: CarriedObjectAttachment | None = None,
    extra_objects: Sequence[Any] = (),
    allowed_contact_target_id: str = "",
    allowed_contact_target_ids: Sequence[str] = (),
    allowed_contact_links: Sequence[str] | None = None,
    carried_contact_object_ids: Sequence[str] = (),
    allow_carried_table_contact: bool = False,
    robot_snapshot: RobotSnapshot | None = None,
) -> tuple[dict[str, Any] | None, OutcomeCode, str]:
    try:
        info = context.motion.sync_scene(
            context.scene,
            exclude_object_ids=exclude_object_ids,
            carried=carried,
            extra_objects=extra_objects,
            allowed_contact_target_id=allowed_contact_target_id,
            allowed_contact_target_ids=allowed_contact_target_ids,
            allowed_contact_links=allowed_contact_links,
            carried_contact_object_ids=carried_contact_object_ids,
            allow_carried_table_contact=allow_carried_table_contact,
            robot_snapshot=robot_snapshot,
        )
        return info, OutcomeCode.SUCCESS, ""
    except Exception as exc:  # noqa: BLE001
        return (
            None,
            OutcomeCode.SCENE_NOT_USABLE,
            f"planning scene synchronization failed: {type(exc).__name__}: {exc}",
        )


def current_snapshot_valid(context: Any) -> tuple[RobotSnapshot | None, OutcomeCode, str]:
    snapshot = context.robot_snapshot()
    if not snapshot.valid or len(snapshot.arm_q) != 7:
        return (
            None,
            OutcomeCode.EXECUTION_FAILED,
            f"robot joint state unavailable or invalid: {snapshot.message}",
        )
    return snapshot, OutcomeCode.SUCCESS, ""


def refresh_scene_with_budget(
    context: Any,
    *,
    reason: str,
    mode: str | None,
    query_object_ids: Sequence[str] = (),
    extra_queries: Sequence[str] = (),
    relocation_hints: Sequence[dict[str, Any]] = (),
    expected_manipulated_ids: Sequence[str] = (),
    cancel: CancelToken,
    deadline: Deadline,
) -> SceneRefreshResult:
    remaining = deadline.remaining_s()
    if remaining <= 0.0:
        return SceneRefreshResult(
            success=False,
            outcome=OutcomeCode.TIMEOUT,
            message=f"no time remaining to refresh scene ({reason})",
        )
    timeout = min(
        remaining,
        float(context.config.timeouts.scene_refresh_timeout_s),
    )
    try:
        return context.scene.refresh(
            reason=str(reason),
            mode=mode,
            query_object_ids=tuple(query_object_ids),
            extra_queries=tuple(extra_queries),
            relocation_hints=tuple(relocation_hints),
            expected_manipulated_ids=tuple(expected_manipulated_ids),
            cancel=cancel,
            timeout_s=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        return SceneRefreshResult(
            success=False,
            outcome=OutcomeCode.SCENE_NOT_USABLE,
            message=f"scene refresh raised {type(exc).__name__}: {exc}",
        )


def execution_failure_outcome(result: ExecutionResult, context: Any) -> OutcomeCode:
    from .motion_backend import outcome_from_execution

    outcome = outcome_from_execution(result)
    if outcome is OutcomeCode.EXECUTION_FAILED:
        safety = context.safety_state()
        if safety.estop_engaged or safety.state == "ESTOP":
            return OutcomeCode.ESTOPPED
    return outcome


def wait_and_verify_safety(
    context: Any,
    *,
    outcome: OutcomeCode,
    message: str,
) -> tuple[OutcomeCode, str]:
    safety = context.safety_state()
    if safety.estop_engaged or safety.state == "ESTOP":
        return OutcomeCode.ESTOPPED, f"{message}; safety latched ESTOP"
    if outcome is OutcomeCode.SUCCESS and not safety.permits_motion:
        return (
            OutcomeCode.SAFETY_NOT_NOMINAL,
            f"{message}; safety state became {safety.state}",
        )
    return outcome, message


def sleep_sim_with_budget(
    context: Any,
    seconds: float,
    *,
    cancel: CancelToken,
    deadline: Deadline,
) -> tuple[bool, OutcomeCode, str]:
    duration = float(seconds)
    if duration <= 0.0:
        return True, OutcomeCode.SUCCESS, ""
    if deadline.expired():
        return False, OutcomeCode.TIMEOUT, "deadline exceeded before settling"
    capped = min(duration, max(0.0, deadline.remaining_s()))
    try:
        completed = context.transport.sleep_sim(capped, cancel=cancel)
    except Exception as exc:  # noqa: BLE001
        return False, OutcomeCode.EXECUTION_FAILED, f"settle wait failed: {exc}"
    if cancel.is_cancelled:
        return False, OutcomeCode.CANCELLED, f"cancelled during settle: {cancel.reason}"
    safety = context.safety_state()
    if safety.estop_engaged or safety.state == "ESTOP":
        return False, OutcomeCode.ESTOPPED, "safety latched ESTOP during settle"
    if not completed:
        return False, OutcomeCode.TIMEOUT, "settle wait timed out"
    return True, OutcomeCode.SUCCESS, ""


def execute_planned_motion(
    context: Any,
    planned: Any,
    *,
    gripper_width_m: float,
    cancel: CancelToken,
    deadline: Deadline,
) -> tuple[bool, OutcomeCode, str, ExecutionResult | None]:
    if planned is None or not getattr(planned, "success", False):
        if planned is None:
            return False, OutcomeCode.MOTION_PLAN_FAILED, "no planned motion available", None
        return (
            False,
            planned.outcome,
            f"{planned.backend} planning failed: {planned.message}",
            None,
        )
    remaining = deadline.remaining_s()
    if remaining <= 0.0:
        return False, OutcomeCode.TIMEOUT, "deadline exceeded before execution", None
    wall_timeout = min(
        remaining,
        max(
            5.0,
            float(planned.duration_s) + float(context.config.timeouts.execution_wall_margin_s),
        ),
    )
    result, outcome = context.motion.execute_planned(
        planned,
        gripper_width_m=float(gripper_width_m),
        cancel=cancel,
        timeout_s=wall_timeout,
    )
    outcome, message = wait_and_verify_safety(context, outcome=outcome, message=result.message)
    if result.outcome is ExecutionStatus.SUCCEEDED and outcome is not OutcomeCode.SUCCESS:
        return False, outcome, message, result
    if not result.success or outcome is not OutcomeCode.SUCCESS:
        return False, outcome, message, result
    return True, OutcomeCode.SUCCESS, result.message, result


def stage_started(book: Any, name: str) -> float:
    return time.perf_counter()


def map_plan_outcome(planned: Any) -> OutcomeCode:
    return planned.outcome if planned is not None else OutcomeCode.MOTION_PLAN_FAILED
