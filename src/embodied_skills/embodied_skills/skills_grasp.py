"""Grasp and pick skills with genuine physical contact and verified lifting."""

from __future__ import annotations

from typing import Any

import numpy as np

from embodied_motion.collision_objects import CarriedObjectAttachment
from embodied_motion.planning_types import Pose, compose_pose

from .context import CancelToken, Deadline, SkillContext
from .eligibility import eligibility_for_manipulation
from .grasp import GraspGenerationResult, generate_grasp_candidates
from .holding import conservative_collision_for_node, evaluate_grasp_contact
from .pose_utils import pose_error, pose_from_spec, spec_from_pose
from .scene_state import RelocationAssociation
from .skill_base import Skill, SkillGuards, _StageBook
from .skill_helpers import (
    current_snapshot_valid,
    execute_planned_motion,
    refresh_scene_with_budget,
    resolve_fresh_node,
    sync_motion_scene,
)
from .types import (
    GraspCandidateModel,
    GraspParams,
    HoldingState,
    OutcomeCode,
    PickParams,
    SkillResultModel,
)


def _empty_holding_allowed(context: SkillContext) -> tuple[bool, str]:
    state = context.holding.state
    if context.holding.attachment_active or state in (
        HoldingState.PROVISIONALLY_HELD,
        HoldingState.VERIFIED_HELD,
        HoldingState.UNCERTAIN,
    ):
        return (
            False,
            f"gripper is not empty (holding state {state.value}); release or reset before grasping",
        )
    if state not in (HoldingState.EMPTY, HoldingState.RELEASED, HoldingState.LOST):
        return False, f"holding state {state.value} is not empty"
    return True, ""


def _controlled_retract_holding(context: SkillContext, reason: str) -> None:
    if context.holding.state is HoldingState.CANDIDATE:
        context.holding.reset_empty(reason)
    elif context.holding.attachment_active:
        context.holding.mark_uncertain(reason)


def acquire_grasp(
    skill: Skill,
    context: SkillContext,
    params: GraspParams,
    *,
    target_object_id: str,
    book: _StageBook,
    cancel: CancelToken,
    deadline: Deadline,
) -> tuple[bool, OutcomeCode, str, dict[str, Any], GraspCandidateModel | None]:
    details: dict[str, Any] = {
        "target_object_id": str(target_object_id),
        "candidate_ranked_alternatives": [],
    }
    node, ok, outcome, message = resolve_fresh_node(context, target_object_id, require_fresh=True)
    if not ok or node is None:
        return False, outcome, message, details, None
    details["target_node_summary"] = {
        "object_id": node.object_id,
        "label": node.label,
        "color": node.color,
        "shape": node.shape,
        "size_m": [float(v) for v in node.size_m],
        "position_m": [float(v) for v in node.position_m],
        "geometry_quality": float(node.geometry_quality),
        "position_uncertainty_m": [float(v) for v in node.position_uncertainty_m],
        "dimension_uncertainty_m": [float(v) for v in node.dimension_uncertainty_m],
        "support_surface": node.support_surface,
        "tracking_state": node.tracking_state,
        "visibility_state": node.visibility_state,
        "manipulation_eligible": bool(node.manipulation_eligible),
        "manipulation_ineligibility_reasons": list(node.manipulation_ineligibility_reasons),
    }
    eligible, reasons = eligibility_for_manipulation(node, context.config)
    details["eligibility_reasons"] = list(reasons)
    if not eligible:
        return (
            False,
            OutcomeCode.INSUFFICIENT_GEOMETRY,
            "target geometry is not manipulation-eligible: " + ", ".join(reasons),
            details,
            None,
        )
    ok_empty, empty_message = _empty_holding_allowed(context)
    if not ok_empty:
        return False, OutcomeCode.INVALID_STATE, empty_message, details, None
    ok_safety, outcome_safety, message_safety, safety_before = skill._safety_gate(context)
    details["safety_before"] = safety_before
    if not ok_safety:
        return False, outcome_safety, message_safety, details, None
    snapshot, outcome_snap, message_snap = current_snapshot_valid(context)
    if snapshot is None:
        return False, outcome_snap, message_snap, details, None
    details["start_scene_version"] = int(context.scene.scene_version)
    details["start_reset_generation"] = int(context.scene.reset_generation)

    def generate_stage() -> tuple[GraspGenerationResult, dict[str, Any], OutcomeCode, str]:
        info, sync_outcome, sync_message = sync_motion_scene(
            context,
            carried=None,
            allowed_contact_target_id=str(node.object_id),
            allowed_contact_links=context.config.motion.arm_allowed_contact_links,
            robot_snapshot=snapshot,
        )
        if info is None:
            return (
                GraspGenerationResult(
                    success=False,
                    outcome=sync_outcome,
                    message=sync_message,
                ),
                {},
                sync_outcome,
                sync_message,
            )
        remaining = deadline.remaining_s()
        if remaining <= 0.0:
            return (
                GraspGenerationResult(
                    success=False,
                    outcome=OutcomeCode.TIMEOUT,
                    message="no time remaining for grasp synthesis",
                ),
                info,
                OutcomeCode.TIMEOUT,
                "no time remaining for grasp synthesis",
            )
        result = generate_grasp_candidates(
            node,
            context.scene.graph,
            context.config,
            validator=context.motion,
            scene_version=int(context.scene.scene_version),
            timeout_s=min(
                remaining,
                max(
                    float(context.config.timeouts.planning_timeout_s) * 2.0,
                    float(context.config.timeouts.planning_timeout_s) * 4.0,
                ),
            ),
            max_candidates=params.max_candidates,
        )
        return result, info, OutcomeCode.SUCCESS, result.message

    stage_output, stage_error = skill._run_stage(
        context,
        book,
        "generate_and_filter_grasps",
        generate_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.20,
        target_object_id=str(node.object_id),
    )
    if stage_error is not None:
        return False, stage_error.outcome, stage_error.message, details, None
    generation, sync_info, sync_outcome, sync_message = stage_output
    details["sync_scene"] = sync_info
    details["grasp_generation"] = generation.as_dict()
    details["geometry_evidence"] = dict(generation.geometry_evidence)
    details["ranked_candidates"] = [
        candidate.model_dump(mode="json") for candidate in generation.candidates
    ]
    details["candidate_ranked_alternatives"] = [
        {
            "candidate_id": c.candidate_id,
            "score": float(c.score),
            "family": c.family,
            "opening_m": float(c.opening_m),
        }
        for c in generation.candidates
    ]
    details["rejected_candidates"] = [
        candidate.model_dump(mode="json") for candidate in generation.rejected_candidates
    ]
    if sync_outcome is not OutcomeCode.SUCCESS and not generation.success:
        return False, sync_outcome, sync_message, details, None
    if not generation.success:
        return False, generation.outcome, generation.message, details, None
    feasible = generation.feasible_candidates
    selected_index = int(params.candidate_index)
    if selected_index < 0:
        selected_index = 0
    if selected_index >= len(feasible):
        return (
            False,
            OutcomeCode.INVALID_PARAMETERS,
            f"grasp candidate index {selected_index} out of range for {len(feasible)} feasible candidates",
            details,
            None,
        )
    candidate = feasible[selected_index]
    details["selected_candidate_index"] = selected_index
    details["selected_candidate"] = candidate.model_dump(mode="json")
    details["selected_candidate_id"] = candidate.candidate_id
    open_command = (
        float(params.open_width_m)
        if params.open_width_m is not None
        else float(candidate.opening_m)
    )
    if open_command <= 0.0 or open_command > float(context.config.gripper.max_width_m) + 1e-9:
        return (
            False,
            OutcomeCode.INVALID_PARAMETERS,
            f"open_width_m {open_command} outside gripper range",
            details,
            None,
        )
    required_gap = float(candidate.predicted_width_m) + 2.0 * float(
        context.config.gripper.min_approach_side_clearance_m
    )
    available_gap = open_command + float(context.config.gripper.closed_pad_gap_m)
    if available_gap + 1e-9 < required_gap:
        return (
            False,
            OutcomeCode.INVALID_PARAMETERS,
            "requested open width is too narrow for the selected grasp width",
            details,
            None,
        )

    def open_gripper_stage() -> dict[str, Any]:
        feedback = context.motion.command_gripper(
            open_command,
            max_effort_n=0.0,
            cancel=cancel,
            timeout_s=min(
                max(0.5, deadline.remaining_s()),
                float(context.config.timeouts.gripper_timeout_s),
            ),
        )
        return feedback.as_dict()

    open_feedback, open_error = skill._run_stage(
        context,
        book,
        "open_gripper",
        open_gripper_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.30,
        target_object_id=str(node.object_id),
    )
    if open_error is not None:
        return False, open_error.outcome, open_error.message, details, None
    details["gripper_open"] = open_feedback
    if open_feedback.get("cancelled"):
        return False, OutcomeCode.CANCELLED, "cancelled while opening gripper", details, None
    if open_feedback.get("estopped"):
        return False, OutcomeCode.ESTOPPED, "e-stop during gripper opening", details, None
    if open_feedback.get("timed_out"):
        return False, OutcomeCode.TIMEOUT, "gripper open command timed out", details, None
    if not open_feedback.get("accepted") or open_feedback.get("status") not in (
        "reached",
        "stalled",
    ):
        return (
            False,
            OutcomeCode.GRIPPER_FAULT,
            f"gripper open failed: {open_feedback.get('status')} {open_feedback.get('error_string')}",
            details,
            None,
        )
    snapshot_open, outcome_open, message_open = current_snapshot_valid(context)
    if snapshot_open is None:
        return False, outcome_open, message_open, details, None
    if abs(float(snapshot_open.gripper_width_m) - open_command) > float(
        context.config.gripper.open_tolerance_m
    ):
        return (
            False,
            OutcomeCode.GRIPPER_FAULT,
            "measured gripper opening does not match commanded opening",
            details,
            None,
        )
    context.holding.begin_candidate(
        node=node,
        candidate=candidate,
        scene_version=int(context.scene.scene_version),
        reset_generation=int(context.scene.reset_generation),
    )

    def plan_pregrasp_stage() -> Any:
        info, sync_outcome, sync_message = sync_motion_scene(
            context,
            carried=None,
            allowed_contact_target_id=str(node.object_id),
            allowed_contact_links=context.config.motion.arm_allowed_contact_links,
            robot_snapshot=snapshot_open,
        )
        if info is None:
            raise RuntimeError(f"scene sync failed ({sync_outcome.value}): {sync_message}")
        pre_pose = pose_from_spec(candidate.pregrasp_pose)
        remaining = max(0.2, deadline.remaining_s())
        return context.motion.plan_joint(
            start_q=snapshot_open.arm_q,
            goal_pose=pre_pose,
            frame_id=candidate.pregrasp_pose.frame_id,
            gripper_width_m=open_command,
            timeout_s=min(remaining, float(context.config.timeouts.planning_timeout_s)),
            prefer_direct=True,
        )

    pre_plan, pre_plan_error = skill._run_stage(
        context,
        book,
        "plan_pregrasp_motion",
        plan_pregrasp_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.38,
        target_object_id=str(node.object_id),
    )
    if pre_plan_error is not None:
        _controlled_retract_holding(context, "pre-grasp planning exception")
        return False, pre_plan_error.outcome, pre_plan_error.message, details, None
    details["pregrasp_plan"] = pre_plan.as_dict()
    if not pre_plan.success:
        _controlled_retract_holding(context, "pre-grasp planning failed before contact")
        return (
            False,
            pre_plan.outcome,
            f"pre-grasp planning failed: {pre_plan.message}",
            details,
            None,
        )

    def execute_pregrasp_stage() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
        ok_exec, outcome_exec, message_exec, result = execute_planned_motion(
            context,
            pre_plan,
            gripper_width_m=open_command,
            cancel=cancel,
            deadline=deadline,
        )
        return (
            ok_exec,
            outcome_exec,
            message_exec,
            result.as_dict() if result is not None else {},
        )

    pre_exec, pre_exec_error = skill._run_stage(
        context,
        book,
        "execute_pregrasp_motion",
        execute_pregrasp_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.50,
        target_object_id=str(node.object_id),
    )
    if pre_exec_error is not None:
        _controlled_retract_holding(context, "pre-grasp execution exception")
        return False, pre_exec_error.outcome, pre_exec_error.message, details, None
    ok_pre, pre_outcome, pre_message, pre_execution = pre_exec
    details["pregrasp_execution"] = pre_execution
    if not ok_pre:
        _controlled_retract_holding(context, f"pre-grasp execution failed: {pre_message}")
        return False, pre_outcome, pre_message, details, None
    snapshot_pre, outcome_pre, message_pre = current_snapshot_valid(context)
    if snapshot_pre is None:
        _controlled_retract_holding(context, "robot state unavailable after pre-grasp")
        return False, outcome_pre, message_pre, details, None

    def plan_approach_stage() -> Any:
        info, sync_outcome, sync_message = sync_motion_scene(
            context,
            carried=None,
            allowed_contact_target_id=str(node.object_id),
            allowed_contact_links=context.config.motion.arm_allowed_contact_links,
            robot_snapshot=snapshot_pre,
        )
        if info is None:
            raise RuntimeError(f"scene sync failed ({sync_outcome.value}): {sync_message}")
        approach_pose = pose_from_spec(candidate.grasp_pose)
        plan_timeout = min(
            max(0.2, deadline.remaining_s()),
            float(context.config.timeouts.planning_timeout_s),
        )
        cart = context.motion.plan_cartesian(
            approach_pose,
            start_q=snapshot_pre.arm_q,
            gripper_width_m=open_command,
            timeout_s=plan_timeout,
            translation_step_m=float(context.config.grasp.approach_translation_step_m),
            orientation_step_rad=float(context.config.grasp.approach_orientation_step_rad),
            max_joint_step_rad=float(context.config.grasp.approach_max_joint_step_rad),
            frame_id=candidate.grasp_pose.frame_id,
        )
        if cart.success:
            return cart
        # A straight Cartesian approach can hit a deterministic IK branch
        # discontinuity near singular configurations; fall back to a collision-
        # aware joint-space plan to the same approach pose.
        if deadline.remaining_s() > 0.4:
            fallback = context.motion.plan_joint(
                start_q=snapshot_pre.arm_q,
                goal_pose=approach_pose,
                frame_id=candidate.grasp_pose.frame_id,
                gripper_width_m=open_command,
                timeout_s=min(
                    max(0.2, deadline.remaining_s()),
                    float(context.config.timeouts.planning_timeout_s),
                ),
                seed=int(context.config.motion.rrt_seed),
                prefer_direct=False,
            )
            if fallback.success:
                return fallback
        return cart

    approach_plan, approach_plan_error = skill._run_stage(
        context,
        book,
        "plan_cartesian_approach",
        plan_approach_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.58,
        target_object_id=str(node.object_id),
    )
    if approach_plan_error is not None:
        _controlled_retract_holding(context, "approach planning exception")
        return False, approach_plan_error.outcome, approach_plan_error.message, details, None
    details["approach_plan"] = approach_plan.as_dict()
    if not approach_plan.success:
        _controlled_retract_holding(context, "Cartesian approach planning failed")
        return (
            False,
            approach_plan.outcome,
            f"Cartesian approach planning failed: {approach_plan.message}",
            details,
            None,
        )

    def execute_approach_stage() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
        ok_exec, outcome_exec, message_exec, result = execute_planned_motion(
            context,
            approach_plan,
            gripper_width_m=open_command,
            cancel=cancel,
            deadline=deadline,
        )
        return (
            ok_exec,
            outcome_exec,
            message_exec,
            result.as_dict() if result is not None else {},
        )

    approach_exec, approach_exec_error = skill._run_stage(
        context,
        book,
        "execute_cartesian_approach",
        execute_approach_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.68,
        target_object_id=str(node.object_id),
    )
    if approach_exec_error is not None:
        _controlled_retract_holding(context, "approach execution exception")
        return False, approach_exec_error.outcome, approach_exec_error.message, details, None
    ok_approach, approach_outcome, approach_message, approach_execution = approach_exec
    details["approach_execution"] = approach_execution
    if not ok_approach:
        _controlled_retract_holding(context, f"approach execution failed: {approach_message}")
        return False, approach_outcome, approach_message, details, None
    snapshot_grasp, outcome_g, message_g = current_snapshot_valid(context)
    if snapshot_grasp is None:
        _controlled_retract_holding(context, "robot state unavailable at grasp pose")
        return False, outcome_g, message_g, details, None
    planned_grasp_pose = pose_from_spec(candidate.grasp_pose)
    measured_tcp = context.motion.forward_kinematics(
        snapshot_grasp.arm_q, float(snapshot_grasp.gripper_width_m)
    )
    pos_err, ori_err = pose_error(measured_tcp, planned_grasp_pose)
    details["approach_pose_check"] = {
        "position_error_m": float(pos_err),
        "orientation_error_rad": float(ori_err),
    }
    if pos_err > 0.015 or ori_err > 0.08:
        _controlled_retract_holding(context, "approach pose outside tolerance before closing")
        return (
            False,
            OutcomeCode.VERIFICATION_INCONCLUSIVE,
            f"approach pose error too large before closing: {pos_err:.4f} m / {ori_err:.4f} rad",
            details,
            None,
        )

    close_effort = (
        float(params.close_max_effort_n)
        if params.close_max_effort_n is not None
        else float(context.config.gripper.close_max_effort_n)
    )

    def close_gripper_stage() -> dict[str, Any]:
        feedback = context.motion.command_gripper(
            float(context.config.gripper.close_position_m),
            max_effort_n=close_effort,
            cancel=cancel,
            timeout_s=min(
                max(0.5, deadline.remaining_s()),
                float(context.config.timeouts.gripper_timeout_s),
            ),
        )
        return feedback.as_dict()

    close_feedback, close_error = skill._run_stage(
        context,
        book,
        "close_gripper",
        close_gripper_stage,
        cancel=cancel,
        deadline=deadline,
        progress=0.78,
        target_object_id=str(node.object_id),
    )
    if close_error is not None:
        context.holding.mark_uncertain("gripper close stage exception")
        return False, close_error.outcome, close_error.message, details, None
    details["gripper_close"] = close_feedback
    if close_feedback.get("cancelled"):
        context.holding.mark_uncertain("cancelled while closing gripper")
        return (
            False,
            OutcomeCode.CANCELLED,
            f"cancelled while closing gripper: {cancel.reason}",
            details,
            None,
        )
    if close_feedback.get("estopped"):
        context.holding.mark_uncertain("e-stop while closing gripper")
        return False, OutcomeCode.ESTOPPED, "e-stop while closing gripper", details, None
    if close_feedback.get("timed_out"):
        context.holding.mark_uncertain("gripper close command timed out")
        return False, OutcomeCode.TIMEOUT, "gripper close command timed out", details, None
    snapshot_close, outcome_c, message_c = current_snapshot_valid(context)
    if snapshot_close is None:
        context.holding.mark_uncertain("robot state unavailable after gripper close")
        return False, outcome_c, message_c, details, None
    measured_width = float(snapshot_close.gripper_width_m)
    if not close_feedback.get("accepted") or close_feedback.get("status") not in (
        "reached",
        "stalled",
        "completed_no_contact",
    ):
        context.holding.mark_uncertain(
            f"gripper close ended with status {close_feedback.get('status')}"
        )
        return (
            False,
            OutcomeCode.GRIPPER_FAULT,
            f"gripper close failed: {close_feedback.get('status')} "
            f"{close_feedback.get('error_string', '')}",
            details,
            None,
        )
    classification = evaluate_grasp_contact(
        expected_label=str(node.label),
        predicted_object_width_m=float(candidate.predicted_width_m),
        measured_width_m=measured_width,
        effort_n=float(close_feedback.get("effort_n", 0.0) or 0.0),
        stalled=bool(close_feedback.get("stalled", False)),
        contact_evidence=bool(close_feedback.get("contact_evidence", False)),
        config=context.config,
    )
    details["grasp_contact"] = classification
    kind = classification["classification"]
    if kind == "closed_without_object":
        context.holding.reset_empty("gripper closed without object contact")
        return (
            False,
            OutcomeCode.GRASP_NO_CONTACT,
            "gripper closed fully without contact evidence",
            details,
            None,
        )
    if kind != "contact_consistent_with_expected_width":
        context.holding.mark_uncertain(
            f"grasp contact inconclusive ({kind}): {classification['reason']}"
        )
        return (
            False,
            OutcomeCode.GRASP_UNCERTAIN,
            f"grasp contact inconclusive: {kind}: {classification['reason']}",
            details,
            None,
        )
    measured_tcp_after_close = context.motion.forward_kinematics(
        snapshot_close.arm_q, measured_width
    )
    context.holding.provisional_grasp(
        node=node,
        candidate=candidate,
        tcp_pose=measured_tcp_after_close,
        measured_width_m=measured_width,
        effort_n=float(close_feedback.get("effort_n", 0.0) or 0.0),
        contact_evidence=bool(classification["contact_evidence"]),
        classification=classification,
        scene_version=int(context.scene.scene_version),
        reset_generation=int(context.scene.reset_generation),
    )
    context.scene.invalidate_objects(
        [str(node.object_id)], "grasp established provisional contact; geometry invalidated"
    )
    details["holding_transition"] = "CANDIDATE->PROVISIONALLY_HELD"
    return (
        True,
        OutcomeCode.SUCCESS,
        "provisional grasp established with contact evidence",
        details,
        candidate,
    )


class GraspSkill(Skill):
    name = "grasp"
    description = (
        "Synthesize and rank perception-derived parallel-jaw grasp candidates, plan a "
        "collision-aware pre-grasp and Cartesian approach, close the gripper physically and "
        "establish a provisional grasp only from contact evidence."
    )
    parameters_model = GraspParams
    preconditions = [
        "target persistent object ID exists in a fresh planning-usable scene",
        "target geometry is manipulation-eligible and fits the verified gripper opening",
        "gripper is empty and holding state is consistent",
        "safety state is NOMINAL and no emergency stop is latched",
        "at least one grasp candidate passes IK, collision, approach and retreat filters",
    ]
    effects = [
        "provisional_contact_grasp(target_object_id) on verified physical contact evidence",
    ]
    outcome_codes = [
        OutcomeCode.SUCCESS,
        OutcomeCode.NO_GRASP_FEASIBLE,
        OutcomeCode.GRASP_NO_CONTACT,
        OutcomeCode.GRASP_UNCERTAIN,
        OutcomeCode.INSUFFICIENT_GEOMETRY,
        OutcomeCode.UNREACHABLE,
        OutcomeCode.COLLISION_EVENT,
        OutcomeCode.MOTION_PLAN_FAILED,
        OutcomeCode.OBJECT_NOT_FOUND,
        OutcomeCode.STALE_SCENE,
        OutcomeCode.SCENE_NOT_USABLE,
        OutcomeCode.GRIPPER_FAULT,
        OutcomeCode.CANCELLED,
        OutcomeCode.TIMEOUT,
        OutcomeCode.ESTOPPED,
        OutcomeCode.SAFETY_NOT_NOMINAL,
        OutcomeCode.INVALID_STATE,
        OutcomeCode.INVALID_PARAMETERS,
    ]
    required_observations = [
        "fresh scene graph containing the target persistent object ID",
        "instance point-cloud sample and estimated oriented geometry",
        "fresh robot joint/gripper feedback",
        "safety status",
    ]
    limitations = [
        "Grasp score is an explainable heuristic, not a certified force-closure proof.",
        "Does not clear emergency-stop latches or retry automatically.",
    ]

    def execute(
        self,
        params: GraspParams,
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
        selected_index = (
            int(guard.grasp_candidate_index)
            if guard is not None and int(guard.grasp_candidate_index) >= 0
            else int(params.candidate_index)
        )
        effective_params = params.model_copy(update={"candidate_index": selected_index})
        acquired, outcome, message, details, candidate = acquire_grasp(
            self,
            context,
            effective_params,
            target_object_id=params.target_object_id,
            book=book,
            cancel=cancel,
            deadline=deadline,
        )
        if not acquired or candidate is None:
            return self._result(
                context,
                outcome=outcome,
                message=message,
                stage_book=book,
                details=details,
            )
        return self._result(
            context,
            outcome=OutcomeCode.SUCCESS,
            message=message,
            stage_book=book,
            details=details,
            effects={
                "verified": ["provisional_contact_grasp"],
                "declared": list(self.effects),
                "object_id": str(params.target_object_id),
                "candidate_id": candidate.candidate_id,
                "candidate_score": float(candidate.score),
                "force_closure_certified": False,
                "contact": details.get("grasp_contact"),
            },
        )


class PickSkill(Skill):
    name = "pick"
    description = (
        "Compose physical grasp acquisition, collision-aware lifting with carried-object "
        "representation, gripper-width stability monitoring and targeted visual/proprioceptive "
        "verification before reporting a verified held object."
    )
    parameters_model = PickParams
    preconditions = [
        "target object exists in fresh perception-derived geometry and is manipulation-eligible",
        "gripper is empty and safety is NOMINAL",
        "feasible grasp candidate passes IK, collision and approach/retreat filters",
        "lift pose is feasible with conservative attached-object collision geometry",
    ]
    effects = [
        "holding(target_object_id)",
        "target_lifted_and_not_confirmed_at_former_support(target_object_id)",
    ]
    outcome_codes = GraspSkill.outcome_codes + [
        OutcomeCode.GRASP_SLIP,
        OutcomeCode.GRASP_UNCERTAIN,
        OutcomeCode.LIFT_INSUFFICIENT,
        OutcomeCode.VERIFICATION_INCONCLUSIVE,
        OutcomeCode.IDENTITY_UNCERTAIN,
        OutcomeCode.SCENE_CHANGED,
        OutcomeCode.RESET_INVALIDATED,
    ]
    required_observations = GraspSkill.required_observations + [
        "post-lift targeted observation of target when visible",
        "measured gripper width and effort after lift",
    ]
    limitations = [
        "Held-object visual confirmation may be occluded by the gripper; proprioceptive evidence is labeled explicitly.",
        "No autonomous retry or alternative-grasp loop (reserved for the future executive).",
    ]

    def execute(
        self,
        params: PickParams,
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
        selected_index = (
            int(guard.grasp_candidate_index)
            if guard is not None and int(guard.grasp_candidate_index) >= 0
            else int(params.candidate_index)
        )
        effective_params = params.model_copy(update={"candidate_index": selected_index})
        acquired, outcome, message, details, candidate = acquire_grasp(
            self,
            context,
            effective_params,
            target_object_id=params.target_object_id,
            book=book,
            cancel=cancel,
            deadline=deadline,
        )
        if not acquired or candidate is None:
            return self._result(
                context,
                outcome=outcome,
                message=message,
                stage_book=book,
                details=details,
            )
        node_snapshot = context.holding.record.node_snapshot
        if node_snapshot is None:
            context.holding.mark_uncertain("holding node snapshot missing before lift")
            return self._result(
                context,
                outcome=OutcomeCode.INVALID_STATE,
                message="holding node snapshot missing before lift",
                stage_book=book,
                details=details,
            )
        attachment_pair = context.holding.require_attachment()
        if attachment_pair is None:
            context.holding.mark_uncertain("carried attachment missing before lift")
            return self._result(
                context,
                outcome=OutcomeCode.INVALID_STATE,
                message="carried attachment missing before lift",
                stage_book=book,
                details=details,
            )
        carried_obj, pose_in_tcp = attachment_pair
        attachment = CarriedObjectAttachment(carried_obj, pose_in_tcp)
        lift_height = (
            float(params.lift_height_m)
            if params.lift_height_m is not None
            else float(context.config.pick.lift_height_m)
        )
        snapshot_before_lift, outcome_s, message_s = current_snapshot_valid(context)
        if snapshot_before_lift is None:
            context.holding.mark_uncertain("robot state unavailable before lift")
            return self._result(
                context,
                outcome=outcome_s,
                message=message_s,
                stage_book=book,
                details=details,
            )
        tcp_before_lift = context.motion.forward_kinematics(
            snapshot_before_lift.arm_q, float(snapshot_before_lift.gripper_width_m)
        )
        breakaway_height = min(float(context.config.pick.breakaway_height_m), float(lift_height))
        breakaway_position = np.asarray(tcp_before_lift.position_m, dtype=float) + np.array(
            [0.0, 0.0, breakaway_height], dtype=float
        )
        breakaway_pose = Pose.from_matrix(breakaway_position, tcp_before_lift.rotation_matrix())
        lift_position = np.asarray(tcp_before_lift.position_m, dtype=float) + np.array(
            [0.0, 0.0, lift_height], dtype=float
        )
        lift_pose = Pose.from_matrix(lift_position, tcp_before_lift.rotation_matrix())
        details["lift"] = {
            "requested_height_m": float(lift_height),
            "breakaway_height_m": float(breakaway_height),
            "tcp_before_lift": spec_from_pose(tcp_before_lift).model_dump(mode="json"),
            "breakaway_pose": spec_from_pose(breakaway_pose).model_dump(mode="json"),
            "target_lift_pose": spec_from_pose(lift_pose).model_dump(mode="json"),
        }

        # Phase 1: short straight vertical breakaway while the object is still
        # supported by the table. The original observed object remains the
        # planning obstacle with only finger-target contact allowed; attaching
        # the carried geometry before separation would necessarily violate the
        # 12 mm carried-table clearance at the initial on-table pose.
        def plan_breakaway_stage() -> dict[str, Any]:
            from embodied_scene.graph import ObjectNodeModel

            node_model = ObjectNodeModel.model_validate(node_snapshot)
            scene_cfg = context.scene.scene_config or context.motion.scene_cfg
            world_object = conservative_collision_for_node(
                node_model,
                padding_m=float(scene_cfg.collision.default_padding_m),
                uncertainty_scale=1.0,
            )
            info, sync_outcome, sync_message = sync_motion_scene(
                context,
                exclude_object_ids=[str(params.target_object_id)],
                carried=None,
                extra_objects=[world_object],
                allowed_contact_target_id=str(params.target_object_id),
                allowed_contact_links=context.config.motion.arm_allowed_contact_links,
                robot_snapshot=snapshot_before_lift,
            )
            if info is None:
                return {
                    "success": False,
                    "outcome": sync_outcome,
                    "message": sync_message,
                    "planned": None,
                    "sync": None,
                }
            measured_width = float(snapshot_before_lift.gripper_width_m)
            planned = context.motion.plan_cartesian(
                breakaway_pose,
                start_q=snapshot_before_lift.arm_q,
                gripper_width_m=measured_width,
                timeout_s=min(
                    max(0.2, deadline.remaining_s()),
                    float(context.config.timeouts.planning_timeout_s),
                ),
                translation_step_m=float(context.config.grasp.approach_translation_step_m),
                orientation_step_rad=float(context.config.grasp.approach_orientation_step_rad),
                max_joint_step_rad=float(context.config.grasp.approach_max_joint_step_rad),
            )
            return {
                "success": planned.success,
                "outcome": planned.outcome,
                "message": (
                    f"breakaway lift planning failed: {planned.message}"
                    if not planned.success
                    else "breakaway lift planned"
                ),
                "planned": planned,
                "sync": info,
            }

        breakaway_plan, breakaway_plan_error = self._run_stage(
            context,
            book,
            "plan_breakaway_lift",
            plan_breakaway_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.82,
            target_object_id=str(params.target_object_id),
        )
        if breakaway_plan_error is not None:
            return breakaway_plan_error
        details["lift"]["breakaway_plan"] = {
            "success": breakaway_plan["success"],
            "sync": breakaway_plan.get("sync"),
            "planned": (
                breakaway_plan["planned"].as_dict()
                if breakaway_plan.get("planned") is not None
                else None
            ),
        }
        if not breakaway_plan["success"]:
            return self._result(
                context,
                outcome=breakaway_plan["outcome"],
                message=breakaway_plan["message"],
                stage_book=book,
                details=details,
            )

        def execute_breakaway_stage() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
            ok_exec, outcome_exec, message_exec, result = execute_planned_motion(
                context,
                breakaway_plan["planned"],
                gripper_width_m=float(snapshot_before_lift.gripper_width_m),
                cancel=cancel,
                deadline=deadline,
            )
            return (
                ok_exec,
                outcome_exec,
                message_exec,
                result.as_dict() if result is not None else {},
            )

        breakaway_exec, breakaway_exec_error = self._run_stage(
            context,
            book,
            "execute_breakaway_lift",
            execute_breakaway_stage,
            cancel=cancel,
            deadline=deadline,
            progress=0.84,
            target_object_id=str(params.target_object_id),
        )
        if breakaway_exec_error is not None:
            return breakaway_exec_error
        ok_break, break_outcome, break_message, break_execution = breakaway_exec
        details["lift"]["breakaway_execution"] = break_execution
        if not ok_break:
            if break_outcome in (
                OutcomeCode.CANCELLED,
                OutcomeCode.ESTOPPED,
                OutcomeCode.COLLISION_EVENT,
                OutcomeCode.EXECUTION_FAILED,
                OutcomeCode.TIMEOUT,
            ):
                context.holding.mark_uncertain(
                    f"breakaway lift interrupted ({break_outcome.value}): {break_message}"
                )
            return self._result(
                context,
                outcome=break_outcome,
                message=break_message,
                stage_book=book,
                details=details,
            )
        snapshot_lift_start, outcome_ls, message_ls = current_snapshot_valid(context)
        if snapshot_lift_start is None:
            context.holding.mark_uncertain("robot state unavailable after breakaway lift")
            return self._result(
                context,
                outcome=outcome_ls,
                message=message_ls,
                stage_book=book,
                details=details,
            )
        tcp_lift_start = context.motion.forward_kinematics(
            snapshot_lift_start.arm_q, float(snapshot_lift_start.gripper_width_m)
        )
        breakaway_actual = float(tcp_lift_start.position_m[2] - tcp_before_lift.position_m[2])
        details["lift"]["breakaway_actual_m"] = breakaway_actual
        if breakaway_actual < 0.5 * breakaway_height:
            context.holding.mark_uncertain(f"breakaway lift moved only {breakaway_actual:.4f} m")
            return self._result(
                context,
                outcome=OutcomeCode.LIFT_INSUFFICIENT,
                message=(
                    f"breakaway lift displacement {breakaway_actual:.4f} m below expected "
                    f"{breakaway_height:.4f} m"
                ),
                stage_book=book,
                details=details,
            )
        remaining_lift_height = float(lift_height - breakaway_height)
        if remaining_lift_height <= 0.002:
            snapshot_after_lift = snapshot_lift_start
        else:
            width_lift_start = float(snapshot_lift_start.gripper_width_m)

            def plan_lift_stage() -> dict[str, Any]:
                info, sync_outcome, sync_message = sync_motion_scene(
                    context,
                    exclude_object_ids=[str(params.target_object_id)],
                    carried=attachment,
                    allowed_contact_target_id="",
                    robot_snapshot=snapshot_lift_start,
                )
                if info is None:
                    return {
                        "success": False,
                        "outcome": sync_outcome,
                        "message": sync_message,
                        "planned": None,
                    }
                remaining = max(0.2, deadline.remaining_s())
                cart = context.motion.plan_cartesian(
                    lift_pose,
                    start_q=snapshot_lift_start.arm_q,
                    gripper_width_m=width_lift_start,
                    timeout_s=min(remaining, float(context.config.timeouts.planning_timeout_s)),
                    translation_step_m=float(context.config.grasp.approach_translation_step_m),
                    orientation_step_rad=float(context.config.grasp.approach_orientation_step_rad),
                    max_joint_step_rad=float(context.config.grasp.approach_max_joint_step_rad),
                )
                if cart.success:
                    return {
                        "success": True,
                        "outcome": OutcomeCode.SUCCESS,
                        "message": "Cartesian lift planned",
                        "planned": cart,
                        "sync": info,
                        "attempts": [cart.as_dict()],
                    }
                attempts = [cart.as_dict()]
                if deadline.remaining_s() > 0.5:
                    rrt = context.motion.plan_joint(
                        start_q=snapshot_lift_start.arm_q,
                        goal_pose=lift_pose,
                        gripper_width_m=width_lift_start,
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
                            "message": "collision-aware lift planned with RRT fallback",
                            "planned": rrt,
                            "sync": info,
                            "attempts": attempts,
                        }
                return {
                    "success": False,
                    "outcome": cart.outcome,
                    "message": f"lift planning failed: {cart.message}",
                    "planned": None,
                    "sync": info,
                    "attempts": attempts,
                }

            lift_plan, lift_plan_error = self._run_stage(
                context,
                book,
                "plan_collision_aware_lift",
                plan_lift_stage,
                cancel=cancel,
                deadline=deadline,
                progress=0.86,
                target_object_id=str(params.target_object_id),
            )
            if lift_plan_error is not None:
                return lift_plan_error
            details["lift"]["planning"] = {
                "success": lift_plan["success"],
                "attempts": lift_plan.get("attempts", []),
            }
            if not lift_plan["success"]:
                return self._result(
                    context,
                    outcome=lift_plan["outcome"],
                    message=lift_plan["message"],
                    stage_book=book,
                    details=details,
                )

            def execute_lift_stage() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
                ok_exec, outcome_exec, message_exec, result = execute_planned_motion(
                    context,
                    lift_plan["planned"],
                    gripper_width_m=width_lift_start,
                    cancel=cancel,
                    deadline=deadline,
                )
                return (
                    ok_exec,
                    outcome_exec,
                    message_exec,
                    result.as_dict() if result is not None else {},
                )

            lift_exec, lift_exec_error = self._run_stage(
                context,
                book,
                "execute_collision_aware_lift",
                execute_lift_stage,
                cancel=cancel,
                deadline=deadline,
                progress=0.88,
                target_object_id=str(params.target_object_id),
            )
            if lift_exec_error is not None:
                return lift_exec_error
            ok_lift, lift_outcome, lift_message, lift_execution = lift_exec
            details["lift"]["execution"] = lift_execution
            if not ok_lift:
                if lift_outcome in (
                    OutcomeCode.CANCELLED,
                    OutcomeCode.ESTOPPED,
                    OutcomeCode.COLLISION_EVENT,
                    OutcomeCode.EXECUTION_FAILED,
                    OutcomeCode.TIMEOUT,
                ):
                    context.holding.mark_uncertain(
                        f"lift interrupted with {lift_outcome.value}: {lift_message}"
                    )
                return self._result(
                    context,
                    outcome=lift_outcome,
                    message=lift_message,
                    stage_book=book,
                    details=details,
                )
            snapshot_after_lift, outcome_a, message_a = current_snapshot_valid(context)
            if snapshot_after_lift is None:
                context.holding.mark_uncertain("robot state unavailable after lift")
                return self._result(
                    context,
                    outcome=outcome_a,
                    message=message_a,
                    stage_book=book,
                    details=details,
                )
        if snapshot_after_lift is None:
            snapshot_after_lift = snapshot_lift_start
        snapshot_after_lift, outcome_a, message_a = current_snapshot_valid(context)
        if snapshot_after_lift is None:
            context.holding.mark_uncertain("robot state unavailable after lift")
            return self._result(
                context,
                outcome=outcome_a,
                message=message_a,
                stage_book=book,
                details=details,
            )
        tcp_after_lift = context.motion.forward_kinematics(
            snapshot_after_lift.arm_q, float(snapshot_after_lift.gripper_width_m)
        )
        actual_tcp_lift = float(tcp_after_lift.position_m[2] - tcp_before_lift.position_m[2])
        width_report = context.holding.record_width(float(snapshot_after_lift.gripper_width_m))
        details["lift"]["actual_tcp_lift_m"] = actual_tcp_lift
        details["lift"]["width_monitoring"] = width_report
        details["lift"]["tcp_after_lift"] = spec_from_pose(tcp_after_lift).model_dump(mode="json")
        if width_report["slipped"]:
            context.holding.mark_slip(
                f"gripper width changed during lift: delta {width_report['delta_m']:.4f} m"
            )
            return self._result(
                context,
                outcome=OutcomeCode.GRASP_SLIP,
                message=(
                    f"grasp slip detected during lift: width changed by "
                    f"{width_report['delta_m']:.4f} m (limit {width_report['slip_limit_m']:.4f} m)"
                ),
                stage_book=book,
                details=details,
            )
        if actual_tcp_lift < float(context.config.pick.min_verified_lift_m):
            context.holding.mark_uncertain(
                f"lift height {actual_tcp_lift:.4f} m below verification minimum"
            )
            return self._result(
                context,
                outcome=OutcomeCode.LIFT_INSUFFICIENT,
                message=(
                    f"measured arm lift {actual_tcp_lift:.4f} m below minimum "
                    f"{context.config.pick.min_verified_lift_m:.4f} m"
                ),
                stage_book=book,
                details=details,
            )
        if not context.safety_state().permits_motion:
            safety = context.safety_state()
            outcome_safety = (
                OutcomeCode.ESTOPPED
                if safety.estop_engaged or safety.state == "ESTOP"
                else OutcomeCode.SAFETY_NOT_NOMINAL
            )
            return self._result(
                context,
                outcome=outcome_safety,
                message=f"safety state {safety.state} not NOMINAL after lift",
                stage_book=book,
                details={**details, "safety_after_lift": safety.as_dict()},
            )
        # Expected held object pose from measured TCP and rigid grasp attachment.
        expected_object_pose = compose_pose(tcp_after_lift, pose_in_tcp)
        expected_center = expected_object_pose.position
        original_center = np.asarray(node_snapshot["position_m"], dtype=float)
        details["verification_expected"] = {
            "expected_object_center_m": [float(v) for v in expected_center],
            "original_object_center_m": [float(v) for v in original_center],
            "proprioceptive_evidence": True,
        }
        proprioceptive_confirmed = bool(
            context.holding.state is HoldingState.PROVISIONALLY_HELD
            and actual_tcp_lift >= float(context.config.pick.min_verified_lift_m)
            and not width_report["slipped"]
            and float(snapshot_after_lift.gripper_width_m)
            > float(context.config.gripper.min_grasp_width_m)
        )
        visual_confirmation = False
        verification_mode = "proprioceptive_only"
        verification_node = None
        verification_details: dict[str, Any] = {}
        if params.visual_verification:
            label = str(node_snapshot.get("label", ""))
            color = str(node_snapshot.get("color", ""))
            hint = {
                "persistent_id": str(params.target_object_id),
                "expected_center_xyz": [float(v) for v in expected_center],
                "radius_m": float(context.config.pick.verification_radius_m),
                "expected_label": label,
                "expected_color": color,
                "min_geometry_quality": 0.20,
            }
            query_ids = [str(params.target_object_id)] + [
                str(v) for v in params.verification_extra_object_ids
            ]

            def visual_verify_stage() -> Any:
                return refresh_scene_with_budget(
                    context,
                    reason="pick_post_lift_verification",
                    mode="TARGETED",
                    query_object_ids=query_ids,
                    relocation_hints=[hint],
                    expected_manipulated_ids=[str(params.target_object_id)],
                    cancel=cancel,
                    deadline=deadline,
                )

            refresh, refresh_error = self._run_stage(
                context,
                book,
                "post_lift_targeted_verification",
                visual_verify_stage,
                cancel=cancel,
                deadline=deadline,
                progress=0.94,
                target_object_id=str(params.target_object_id),
            )
            if refresh_error is not None:
                return refresh_error
            verification_details["refresh"] = {
                "success": refresh.success,
                "outcome": refresh.outcome.value,
                "scene_version": refresh.scene_version,
                "fresh_object_ids": list(refresh.fresh_object_ids),
                "carried_over_object_ids": list(refresh.carried_over_object_ids),
            }
            if not refresh.success:
                if refresh.outcome in (OutcomeCode.ESTOPPED, OutcomeCode.CANCELLED):
                    if refresh.outcome is OutcomeCode.ESTOPPED:
                        context.holding.mark_uncertain("e-stop during pick verification")
                    return self._result(
                        context,
                        outcome=refresh.outcome,
                        message=refresh.message,
                        stage_book=book,
                        details={**details, "visual_verification": verification_details},
                    )
                if refresh.outcome is OutcomeCode.TIMEOUT:
                    return self._result(
                        context,
                        outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                        message="pick verification timed out: " + refresh.message,
                        stage_book=book,
                        details={**details, "visual_verification": verification_details},
                    )
                if refresh.outcome is OutcomeCode.SCENE_CHANGED:
                    return self._result(
                        context,
                        outcome=OutcomeCode.SCENE_CHANGED,
                        message=refresh.message,
                        stage_book=book,
                        details={**details, "visual_verification": verification_details},
                    )
                if refresh.outcome is OutcomeCode.RESET_INVALIDATED:
                    context.holding.reset_empty("reset generation changed during pick verification")
                    return self._result(
                        context,
                        outcome=OutcomeCode.RESET_INVALIDATED,
                        message=refresh.message,
                        stage_book=book,
                        details={**details, "visual_verification": verification_details},
                    )
                return self._result(
                    context,
                    outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                    message="pick verification observation unavailable: " + refresh.message,
                    stage_book=book,
                    details={**details, "visual_verification": verification_details},
                )
            association: RelocationAssociation = context.scene.associate_relocated_node(
                str(params.target_object_id),
                expected_center_xyz=[float(v) for v in expected_center],
                expected_label=label,
                expected_color=color,
                radius_m=float(context.config.pick.verification_radius_m),
                require_fresh=True,
            )
            verification_details["association"] = association.as_dict()
            if association.ambiguous:
                context.holding.mark_uncertain(
                    "visual association ambiguous after lift: " + association.message
                )
                return self._result(
                    context,
                    outcome=OutcomeCode.IDENTITY_UNCERTAIN,
                    message=association.message,
                    stage_book=book,
                    details={**details, "visual_verification": verification_details},
                )
            if association.matched and association.node is not None:
                verification_node = association.node
                fresh_center = np.asarray(verification_node.position_m, dtype=float)
                xy_error = float(np.linalg.norm(fresh_center[:2] - expected_center[:2]))
                z_error = float(abs(fresh_center[2] - expected_center[2]))
                vertical_lift = float(fresh_center[2] - original_center[2])
                verification_details.update(
                    {
                        "fresh_center_m": [float(v) for v in fresh_center],
                        "xy_error_to_expected_m": xy_error,
                        "z_error_to_expected_m": z_error,
                        "observed_vertical_lift_m": vertical_lift,
                        "fresh_partial_observation": bool(verification_node.partial_observation),
                    }
                )
                if vertical_lift < float(
                    context.config.pick.min_verified_lift_m
                ) and z_error > float(context.config.pick.visual_height_tolerance_m):
                    context.holding.mark_slip(
                        "visual observation shows target near original height after lift"
                    )
                    return self._result(
                        context,
                        outcome=OutcomeCode.GRASP_SLIP,
                        message=(
                            "visual verification indicates the object was not lifted "
                            f"(vertical change {vertical_lift:.4f} m)"
                        ),
                        stage_book=book,
                        details={**details, "visual_verification": verification_details},
                    )
                if (
                    xy_error > float(context.config.pick.visual_xy_tolerance_m)
                    or z_error > float(context.config.pick.visual_height_tolerance_m)
                    or vertical_lift < float(context.config.pick.min_verified_lift_m)
                ):
                    context.holding.mark_uncertain(
                        "visual observation inconsistent with expected held object pose"
                    )
                    return self._result(
                        context,
                        outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                        message="visual target pose inconsistent with held-object prediction",
                        stage_book=book,
                        details={**details, "visual_verification": verification_details},
                    )
                visual_confirmation = True
                verification_mode = "visual_and_proprioceptive"
            else:
                observed_mismatch, _, _ = context.scene.get_graph_node(
                    str(params.target_object_id), require_fresh=True
                )
                if (
                    observed_mismatch is not None
                    and bool(observed_mismatch.geometry_valid)
                    and not bool(observed_mismatch.partial_observation)
                ):
                    observed_center = np.asarray(observed_mismatch.position_m, dtype=float)
                    observed_xy_error = float(
                        np.linalg.norm(observed_center[:2] - expected_center[:2])
                    )
                    observed_z_error = float(abs(observed_center[2] - expected_center[2]))
                    observed_vertical_lift = float(observed_center[2] - original_center[2])
                    verification_details["observed_mismatch"] = {
                        "node_id": observed_mismatch.object_id,
                        "center_m": [float(v) for v in observed_center],
                        "vertical_lift_m": observed_vertical_lift,
                        "xy_error_to_expected_m": observed_xy_error,
                        "z_error_to_expected_m": observed_z_error,
                    }
                    if (
                        observed_vertical_lift < float(context.config.pick.min_verified_lift_m)
                        or observed_xy_error > float(context.config.pick.visual_xy_tolerance_m)
                        or observed_z_error > float(context.config.pick.visual_height_tolerance_m)
                    ):
                        context.holding.mark_slip(
                            "fresh observation shows target did not follow lifted grasp"
                        )
                        return self._result(
                            context,
                            outcome=OutcomeCode.GRASP_SLIP,
                            message=(
                                "visual verification shows target at an inconsistent pose "
                                f"(vertical change {observed_vertical_lift:.4f} m, "
                                f"xy error {observed_xy_error:.4f} m, "
                                f"z error {observed_z_error:.4f} m)"
                            ),
                            stage_book=book,
                            details={**details, "visual_verification": verification_details},
                        )
                if not proprioceptive_confirmed:
                    context.holding.mark_uncertain(
                        "target not observed after lift and proprioceptive evidence insufficient"
                    )
                    return self._result(
                        context,
                        outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                        message="target not visually observed and proprioceptive evidence insufficient",
                        stage_book=book,
                        details={**details, "visual_verification": verification_details},
                    )
                verification_mode = "proprioceptive_only_target_occluded_or_undetected"
                verification_details["note"] = (
                    "target not detected in targeted post-lift observation; explicitly "
                    "reporting proprioceptive-only evidence"
                )
        else:
            verification_details["note"] = "visual verification disabled by request"
        details["visual_verification"] = verification_details
        if not proprioceptive_confirmed and not visual_confirmation:
            context.holding.mark_uncertain("no combined verification evidence after lift")
            return self._result(
                context,
                outcome=OutcomeCode.VERIFICATION_INCONCLUSIVE,
                message="no sufficient verification evidence after lift",
                stage_book=book,
                details=details,
            )
        context.holding.mark_verified_held(
            visual_confirmation=visual_confirmation,
            proprioceptive_confirmation=proprioceptive_confirmed,
            verification_mode=verification_mode,
            reason="lift, width stability and targeted observation verification completed",
        )
        details["holding_transition"] = "PROVISIONALLY_HELD->VERIFIED_HELD"
        details["verification_mode"] = verification_mode
        details["visual_confirmation"] = bool(visual_confirmation)
        details["proprioceptive_confirmation"] = bool(proprioceptive_confirmed)
        effects_verified = [
            f"holding({params.target_object_id})",
            f"lifted({params.target_object_id})",
            f"not_at_former_support({params.target_object_id})",
        ]
        return self._result(
            context,
            outcome=OutcomeCode.SUCCESS,
            message=(
                "pick verified with visual and proprioceptive evidence"
                if visual_confirmation
                else "pick verified with proprioceptive evidence (visual confirmation unavailable)"
            ),
            stage_book=book,
            details=details,
            effects={
                "verified": effects_verified,
                "declared": list(self.effects),
                "object_id": str(params.target_object_id),
                "candidate_id": candidate.candidate_id,
                "verification_mode": verification_mode,
                "visual_confirmation": bool(visual_confirmation),
                "proprioceptive_confirmation": bool(proprioceptive_confirmed),
                "verified_object_id": (
                    verification_node.object_id
                    if verification_node is not None
                    else str(params.target_object_id)
                ),
                "identity_basis": (
                    verification_details.get("association", {}).get("basis", "")
                    if visual_confirmation
                    else "proprioceptive_contact_and_lift"
                ),
            },
        )
