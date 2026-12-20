"""Reach, home/perception pose movement and safe retreat skills."""

from __future__ import annotations

from typing import Any

import numpy as np

from embodied_motion.collision_objects import CollisionObject

from .context import CancelToken, Deadline, SkillContext
from .holding import conservative_collision_for_node
from .pose_utils import (
    pose_error,
    pose_from_components,
    pose_from_spec,
    spec_from_pose,
)
from .skill_base import Skill, SkillGuards, _StageBook
from .skill_helpers import (
    carrying_attachment,
    current_snapshot_valid,
    execute_planned_motion,
    scene_available,
    sync_motion_scene,
)
from .types import (
    HoldingState,
    MoveHomeParams,
    MoveToPerceptionPoseParams,
    OutcomeCode,
    ReachParams,
    RetreatParams,
    SkillResultModel,
)


def _holding_blocks_motion(context: SkillContext) -> tuple[bool, str]:
    state = context.holding.state
    if state is HoldingState.UNCERTAIN:
        return True, "holding state is UNCERTAIN; motion is not permitted before re-observation"
    if state is HoldingState.CANDIDATE:
        return True, "grasp candidate state without consistent attachment; motion rejected"
    return False, ""


class ReachSkill(Skill):
    name = "reach"
    description = (
        "Move the Panda TCP to a validated target pose using IK, collision-aware motion "
        "planning, TOPPRA timing and existing trajectory execution."
    )
    parameters_model = ReachParams
    preconditions = [
        "target pose is finite and expressed in a supported frame",
        "scene graph is present and planning usable with allowed freshness",
        "safety state is NOMINAL and no emergency stop is latched",
        "robot joint state is fresh and valid",
        "no uncertain holding state blocks motion",
    ]
    effects = ["robot_tcp_at_target_pose(target_pose)"]
    outcome_codes = [
        OutcomeCode.SUCCESS,
        OutcomeCode.UNREACHABLE,
        OutcomeCode.COLLISION_EVENT,
        OutcomeCode.MOTION_PLAN_FAILED,
        OutcomeCode.STALE_SCENE,
        OutcomeCode.SCENE_NOT_USABLE,
        OutcomeCode.CANCELLED,
        OutcomeCode.TIMEOUT,
        OutcomeCode.ESTOPPED,
        OutcomeCode.SAFETY_NOT_NOMINAL,
        OutcomeCode.VERIFICATION_INCONCLUSIVE,
        OutcomeCode.INVALID_PARAMETERS,
        OutcomeCode.INVALID_STATE,
    ]
    required_observations = ["current scene graph version", "fresh joint state", "safety status"]
    limitations = [
        "Uses the observed scene approximation for collision checking; not hardware-certified.",
        "Execution success requires final measured FK pose within tolerance, not just trajectory sent.",
    ]

    def execute(
        self,
        params: ReachParams,
        context: SkillContext,
        *,
        guard: SkillGuards | None = None,
        cancel: CancelToken,
        deadline: Deadline,
    ) -> SkillResultModel:
        book = _StageBook()
        started = self._start_skill(
            context, params, guard, book, target_object_id="", trace_params=True
        )
        if started is not None:
            return started
        supported_frames = tuple(context.motion.motion_cfg.supported_pose_frames)
        if params.target_pose.frame_id not in supported_frames:
            return self._result(
                context,
                outcome=OutcomeCode.INVALID_PARAMETERS,
                message=(
                    f"unsupported target frame {params.target_pose.frame_id!r}; "
                    f"supported: {', '.join(supported_frames)}"
                ),
                stage_book=book,
            )
        target_pose = pose_from_spec(params.target_pose)
        state: dict[str, Any] = {}

        def preconditions() -> tuple[bool, OutcomeCode, str]:
            ok, outcome, message = scene_available(context)
            if not ok:
                return False, outcome, message
            ok, outcome, message, safety = self._safety_gate(context)
            state["safety_before"] = safety
            if not ok:
                return False, outcome, message
            snapshot, outcome, message = current_snapshot_valid(context)
            if snapshot is None:
                return False, outcome, message
            blocked, reason = _holding_blocks_motion(context)
            if blocked:
                return False, OutcomeCode.INVALID_STATE, reason
            state["snapshot"] = snapshot
            position_tol = (
                float(params.position_tolerance_m)
                if params.position_tolerance_m is not None
                else float(context.config.reach.position_tolerance_m)
            )
            orientation_tol = (
                float(params.orientation_tolerance_rad)
                if params.orientation_tolerance_rad is not None
                else float(context.config.reach.orientation_tolerance_rad)
            )
            state["position_tolerance_m"] = position_tol
            state["orientation_tolerance_rad"] = orientation_tol
            return True, OutcomeCode.SUCCESS, ""

        ok, outcome, message = preconditions()
        if not ok:
            self._record_failure(context, "validate_preconditions", message)
            return self._result(
                context, outcome=outcome, message=message, stage_book=book, details=state
            )

        def sync_scene() -> tuple[dict[str, Any], OutcomeCode, str]:
            carried, held_id = carrying_attachment(context)
            info, outcome, message = sync_motion_scene(
                context,
                exclude_object_ids=([held_id] if carried is not None else []),
                carried=carried,
                allowed_contact_target_id="",
                robot_snapshot=state["snapshot"],
            )
            if info is None:
                return {}, outcome, message
            return info, OutcomeCode.SUCCESS, ""

        info, sync_error = self._run_stage(
            context,
            book,
            "sync_planning_scene",
            sync_scene,
            cancel=cancel,
            deadline=deadline,
            progress=0.15,
        )
        if sync_error is not None:
            return sync_error
        sync_info, sync_outcome, sync_message = info
        if sync_outcome is not OutcomeCode.SUCCESS:
            return self._result(
                context,
                outcome=sync_outcome,
                message=sync_message,
                stage_book=book,
                details={"sync": state},
            )
        state["sync_scene"] = sync_info

        def plan_motion() -> Any:
            remaining = min(
                max(0.2, deadline.remaining_s()),
                float(context.config.timeouts.planning_timeout_s),
            )
            return context.motion.plan_joint(
                start_q=state["snapshot"].arm_q,
                goal_pose=target_pose,
                frame_id=params.target_pose.frame_id,
                gripper_width_m=float(state["snapshot"].gripper_width_m),
                timeout_s=remaining,
                prefer_direct=True,
            )

        planned, plan_error = self._run_stage(
            context,
            book,
            "plan_reach",
            plan_motion,
            cancel=cancel,
            deadline=deadline,
            progress=0.35,
        )
        if plan_error is not None:
            return plan_error
        state["plan"] = planned.as_dict()
        if not planned.success:
            return self._result(
                context,
                outcome=planned.outcome,
                message=f"reach planning failed: {planned.message}",
                stage_book=book,
                details=state,
            )

        def execute_reach() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
            ok_exec, outcome_exec, message_exec, result = execute_planned_motion(
                context,
                planned,
                gripper_width_m=float(state["snapshot"].gripper_width_m),
                cancel=cancel,
                deadline=deadline,
            )
            return (
                ok_exec,
                outcome_exec,
                message_exec,
                result.as_dict() if result is not None else {},
            )

        executed, exec_error = self._run_stage(
            context,
            book,
            "execute_reach",
            execute_reach,
            cancel=cancel,
            deadline=deadline,
            progress=0.70,
        )
        if exec_error is not None:
            return exec_error
        ok_exec, outcome_exec, message_exec, execution_dict = executed
        state["execution"] = execution_dict
        if not ok_exec:
            return self._result(
                context,
                outcome=outcome_exec,
                message=message_exec,
                stage_book=book,
                details=state,
            )

        def verify_reach() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
            snapshot, snapshot_outcome, snapshot_message = current_snapshot_valid(context)
            if snapshot is None:
                return False, snapshot_outcome, snapshot_message, {}
            final_tcp = context.motion.forward_kinematics(
                snapshot.arm_q, float(snapshot.gripper_width_m)
            )
            position_error, orientation_error = pose_error(final_tcp, target_pose)
            detail = {
                "final_tcp_pose": spec_from_pose(final_tcp).model_dump(mode="json"),
                "position_error_m": float(position_error),
                "orientation_error_rad": float(orientation_error),
                "position_tolerance_m": float(state["position_tolerance_m"]),
                "orientation_tolerance_rad": float(state["orientation_tolerance_rad"]),
                "safety_after": context.safety_state().as_dict(),
            }
            valid = bool(
                position_error <= float(state["position_tolerance_m"])
                and orientation_error <= float(state["orientation_tolerance_rad"])
            )
            if not valid:
                return (
                    False,
                    OutcomeCode.VERIFICATION_INCONCLUSIVE,
                    f"final TCP pose outside tolerance: {position_error:.4f} m / "
                    f"{orientation_error:.4f} rad",
                    detail,
                )
            safety_ok, safety_outcome, safety_message, _ = self._safety_gate(context)
            if not safety_ok:
                return False, safety_outcome, safety_message, detail
            return True, OutcomeCode.SUCCESS, "reach verified at target pose", detail

        verified, verify_error = self._run_stage(
            context,
            book,
            "verify_reach",
            verify_reach,
            cancel=cancel,
            deadline=deadline,
            progress=0.95,
        )
        if verify_error is not None:
            return verify_error
        ok_verify, verify_outcome, verify_message, verify_detail = verified
        state["verification"] = verify_detail
        if not ok_verify:
            return self._result(
                context,
                outcome=verify_outcome,
                message=verify_message,
                stage_book=book,
                details=state,
            )
        context.emit_progress("verify_reach", 1.0, "", "SUCCEEDED")
        return self._result(
            context,
            outcome=OutcomeCode.SUCCESS,
            message=verify_message,
            stage_book=book,
            details=state,
            effects={
                "verified": ["robot_tcp_at_target_pose"],
                "declared": list(self.effects),
                "target_pose": state["verification"]["final_tcp_pose"],
            },
        )


class MoveHomeSkill(Skill):
    name = "move_home"
    description = (
        "Move the robot to the configured home joint configuration through collision-checked "
        "planning, timing and trajectory execution."
    )
    parameters_model = MoveHomeParams
    preconditions = [
        "scene graph is planning usable",
        "safety state is NOMINAL",
        "fresh valid robot joint state",
        "home configuration is collision-free in the current planning scene",
    ]
    effects = ["robot_at_home"]
    outcome_codes = [
        OutcomeCode.SUCCESS,
        OutcomeCode.COLLISION_EVENT,
        OutcomeCode.UNREACHABLE,
        OutcomeCode.MOTION_PLAN_FAILED,
        OutcomeCode.STALE_SCENE,
        OutcomeCode.SCENE_NOT_USABLE,
        OutcomeCode.CANCELLED,
        OutcomeCode.TIMEOUT,
        OutcomeCode.ESTOPPED,
        OutcomeCode.SAFETY_NOT_NOMINAL,
        OutcomeCode.VERIFICATION_INCONCLUSIVE,
        OutcomeCode.INVALID_STATE,
    ]
    required_observations = ["current scene graph", "fresh joint state", "safety status"]
    limitations = [
        "Home motion is fully collision-checked; nominal naming is not used as a bypass."
    ]

    def execute(
        self,
        params: MoveHomeParams,
        context: SkillContext,
        *,
        guard: SkillGuards | None = None,
        cancel: CancelToken,
        deadline: Deadline,
    ) -> SkillResultModel:
        return _execute_configured_pose_skill(
            self,
            context,
            params,
            target_q=np.asarray(context.config.poses.home_arm_rad, dtype=float),
            pose_key="home",
            cancel=cancel,
            deadline=deadline,
            guard=guard,
            effect_name="robot_at_home",
        )


class MoveToPerceptionPoseSkill(Skill):
    name = "move_to_perception_pose"
    description = (
        "Move the robot to the configured perception-support pose through collision-aware "
        "planning while accounting for carried geometry and observed obstacles."
    )
    parameters_model = MoveToPerceptionPoseParams
    preconditions = [
        "scene graph is planning usable",
        "safety state is NOMINAL",
        "fresh valid robot joint state",
        "perception pose is collision-free with current carried-object geometry",
    ]
    effects = ["robot_at_perception_pose"]
    outcome_codes = MoveHomeSkill.outcome_codes
    required_observations = ["current scene graph", "fresh joint state", "safety status"]
    limitations = [
        "Positioning the arm does not itself trigger foundation-model inference; callers request observations.",
    ]

    def execute(
        self,
        params: MoveToPerceptionPoseParams,
        context: SkillContext,
        *,
        guard: SkillGuards | None = None,
        cancel: CancelToken,
        deadline: Deadline,
    ) -> SkillResultModel:
        return _execute_configured_pose_skill(
            self,
            context,
            params,
            target_q=np.asarray(context.config.poses.perception_arm_rad, dtype=float),
            pose_key="perception",
            cancel=cancel,
            deadline=deadline,
            guard=guard,
            effect_name="robot_at_perception_pose",
        )


def _execute_configured_pose_skill(
    skill: Skill,
    context: SkillContext,
    params: Any,
    *,
    target_q: np.ndarray,
    pose_key: str,
    cancel: CancelToken,
    deadline: Deadline,
    guard: SkillGuards | None,
    effect_name: str,
) -> SkillResultModel:
    book = _StageBook()
    started = skill._start_skill(context, params, guard, book, target_object_id="")
    if started is not None:
        return started
    if target_q.shape != (7,) or not np.isfinite(target_q).all():
        return skill._result(
            context,
            outcome=OutcomeCode.INVALID_STATE,
            message=f"configured {pose_key} pose is invalid",
            stage_book=book,
        )
    tolerance = (
        float(params.position_tolerance_rad)
        if getattr(params, "position_tolerance_rad", None) is not None
        else 0.03
    )
    state: dict[str, Any] = {"pose_key": pose_key, "target_arm_rad": [float(v) for v in target_q]}

    def preconditions() -> tuple[bool, OutcomeCode, str]:
        ok, outcome, message = scene_available(context)
        if not ok:
            return False, outcome, message
        ok, outcome, message, safety = skill._safety_gate(context)
        state["safety_before"] = safety
        if not ok:
            return False, outcome, message
        snapshot, outcome, message = current_snapshot_valid(context)
        if snapshot is None:
            return False, outcome, message
        blocked, reason = _holding_blocks_motion(context)
        if blocked:
            return False, OutcomeCode.INVALID_STATE, reason
        state["snapshot"] = snapshot
        return True, OutcomeCode.SUCCESS, ""

    ok, outcome, message = preconditions()
    if not ok:
        skill._record_failure(context, "validate_preconditions", message)
        return skill._result(
            context, outcome=outcome, message=message, stage_book=book, details=state
        )

    def sync_scene() -> tuple[dict[str, Any], OutcomeCode, str]:
        carried, held_id = carrying_attachment(context)
        info, sync_outcome, sync_message = sync_motion_scene(
            context,
            exclude_object_ids=([held_id] if carried is not None else []),
            carried=carried,
            allowed_contact_target_id="",
            robot_snapshot=state["snapshot"],
        )
        if info is None:
            return {}, sync_outcome, sync_message
        return info, OutcomeCode.SUCCESS, ""

    info, sync_error = skill._run_stage(
        context,
        book,
        "sync_planning_scene",
        sync_scene,
        cancel=cancel,
        deadline=deadline,
        progress=0.15,
    )
    if sync_error is not None:
        return sync_error
    sync_info, sync_outcome, sync_message = info
    if sync_outcome is not OutcomeCode.SUCCESS:
        return skill._result(
            context, outcome=sync_outcome, message=sync_message, stage_book=book, details=state
        )
    state["sync_scene"] = sync_info

    difference = float(np.max(np.abs(np.asarray(state["snapshot"].arm_q) - target_q)))

    def validate_or_plan() -> Any:
        if difference <= tolerance:
            # Still validate both current and nominal goal collision states;
            # never bypass collision checking for a nominal pose.
            width = float(state["snapshot"].gripper_width_m)
            current_check = context.motion.scene.check_state(
                state["snapshot"].arm_q, gripper_width_m=width
            )
            goal_check = context.motion.scene.check_state(target_q, gripper_width_m=width)
            if not current_check.valid:
                return {
                    "success": False,
                    "outcome": OutcomeCode.COLLISION_EVENT,
                    "message": (f"current state is in collision: {current_check.violating_pair}"),
                    "details": {
                        "current_check": current_check.as_dict(),
                        "goal_check": goal_check.as_dict(),
                        "already_within_tolerance": True,
                    },
                    "already_at_pose": False,
                }
            if not goal_check.valid:
                return {
                    "success": False,
                    "outcome": OutcomeCode.COLLISION_EVENT,
                    "message": f"configured {pose_key} pose is in collision: {goal_check.violating_pair}",
                    "details": {
                        "current_check": current_check.as_dict(),
                        "goal_check": goal_check.as_dict(),
                        "already_within_tolerance": True,
                    },
                    "already_at_pose": False,
                }
            return {
                "success": True,
                "message": f"already within tolerance of configured {pose_key} pose; state validated",
                "already_at_pose": True,
                "details": {
                    "current_check": current_check.as_dict(),
                    "goal_check": goal_check.as_dict(),
                },
            }
        remaining = min(
            max(0.2, deadline.remaining_s()),
            float(context.config.timeouts.planning_timeout_s),
        )
        planned = context.motion.plan_joint(
            start_q=state["snapshot"].arm_q,
            goal_q=target_q,
            gripper_width_m=float(state["snapshot"].gripper_width_m),
            timeout_s=remaining,
            prefer_direct=True,
        )
        return {
            "success": planned.success,
            "outcome": planned.outcome,
            "message": f"planning to configured {pose_key} pose failed: {planned.message}",
            "already_at_pose": False,
            "planned": planned,
            "details": planned.as_dict(),
        }

    plan_payload, plan_error = skill._run_stage(
        context,
        book,
        f"plan_to_{pose_key}_pose",
        validate_or_plan,
        cancel=cancel,
        deadline=deadline,
        progress=0.40,
    )
    if plan_error is not None:
        return plan_error
    state["planning"] = plan_payload["details"]
    if not plan_payload["success"]:
        return skill._result(
            context,
            outcome=plan_payload["outcome"],
            message=plan_payload["message"],
            stage_book=book,
            details=state,
        )
    if not plan_payload["already_at_pose"]:
        planned = plan_payload["planned"]

        def execute_move() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
            ok_exec, outcome_exec, message_exec, result = execute_planned_motion(
                context,
                planned,
                gripper_width_m=float(state["snapshot"].gripper_width_m),
                cancel=cancel,
                deadline=deadline,
            )
            return (
                ok_exec,
                outcome_exec,
                message_exec,
                result.as_dict() if result is not None else {},
            )

        executed, exec_error = skill._run_stage(
            context,
            book,
            f"execute_to_{pose_key}_pose",
            execute_move,
            cancel=cancel,
            deadline=deadline,
            progress=0.72,
        )
        if exec_error is not None:
            return exec_error
        ok_exec, outcome_exec, message_exec, execution_dict = executed
        state["execution"] = execution_dict
        if not ok_exec:
            return skill._result(
                context,
                outcome=outcome_exec,
                message=message_exec,
                stage_book=book,
                details=state,
            )

    def verify_final() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
        snapshot, outcome_final, message_final = current_snapshot_valid(context)
        if snapshot is None:
            return False, outcome_final, message_final, {}
        final_error = float(np.max(np.abs(np.asarray(snapshot.arm_q) - target_q)))
        detail = {
            "final_arm_rad": [float(v) for v in snapshot.arm_q],
            "max_joint_error_rad": float(final_error),
            "tolerance_rad": float(tolerance),
        }
        if final_error > tolerance:
            return (
                False,
                OutcomeCode.VERIFICATION_INCONCLUSIVE,
                f"final pose error {final_error:.4f} rad exceeds tolerance {tolerance:.4f}",
                detail,
            )
        safety = context.safety_state()
        detail["safety_after"] = safety.as_dict()
        if safety.estop_engaged or safety.state == "ESTOP":
            return False, OutcomeCode.ESTOPPED, "safety latched ESTOP during movement", detail
        if not safety.permits_motion:
            return (
                False,
                OutcomeCode.SAFETY_NOT_NOMINAL,
                f"safety state {safety.state} not NOMINAL after movement",
                detail,
            )
        return True, OutcomeCode.SUCCESS, f"verified at configured {pose_key} pose", detail

    verified, verify_error = skill._run_stage(
        context,
        book,
        f"verify_{pose_key}_pose",
        verify_final,
        cancel=cancel,
        deadline=deadline,
        progress=0.95,
    )
    if verify_error is not None:
        return verify_error
    ok_verify, verify_outcome, verify_message, verify_detail = verified
    state["verification"] = verify_detail
    if not ok_verify:
        return skill._result(
            context, outcome=verify_outcome, message=verify_message, stage_book=book, details=state
        )
    return skill._result(
        context,
        outcome=OutcomeCode.SUCCESS,
        message=verify_message,
        stage_book=book,
        details=state,
        effects={
            "verified": [effect_name],
            "declared": list(skill.effects),
            "pose_key": pose_key,
            "final_arm_rad": verify_detail.get("final_arm_rad", []),
        },
    )


class RetreatSkill(Skill):
    name = "retreat"
    description = (
        "Safely retreat from a contact or manipulation configuration using validated straight-line "
        "motion where possible and collision-aware planning where necessary."
    )
    parameters_model = RetreatParams
    preconditions = [
        "safety state is NOMINAL and no emergency stop is latched",
        "scene graph is planning usable",
        "holding state is consistent (uncertain holding state blocks motion)",
        "current carried or released object geometry is represented conservatively",
    ]
    effects = ["robot_tcp_retreated(distance_m)"]
    outcome_codes = [
        OutcomeCode.SUCCESS,
        OutcomeCode.ESTOPPED,
        OutcomeCode.CANCELLED,
        OutcomeCode.TIMEOUT,
        OutcomeCode.RETREAT_UNSAFE,
        OutcomeCode.COLLISION_EVENT,
        OutcomeCode.MOTION_PLAN_FAILED,
        OutcomeCode.STALE_SCENE,
        OutcomeCode.SCENE_NOT_USABLE,
        OutcomeCode.INVALID_STATE,
        OutcomeCode.SAFETY_NOT_NOMINAL,
        OutcomeCode.VERIFICATION_INCONCLUSIVE,
    ]
    required_observations = ["current scene graph", "fresh joint state", "safety status"]
    limitations = [
        "Retreat is not executed automatically after emergency stop.",
        "Released-object geometry is represented from the last known holding transform until re-observation.",
    ]

    def execute(
        self,
        params: RetreatParams,
        context: SkillContext,
        *,
        guard: SkillGuards | None = None,
        cancel: CancelToken,
        deadline: Deadline,
    ) -> SkillResultModel:
        book = _StageBook()
        started = self._start_skill(context, params, guard, book, target_object_id="")
        if started is not None:
            return started
        state: dict[str, Any] = {}

        def preconditions() -> tuple[bool, OutcomeCode, str]:
            ok, outcome, message = scene_available(context)
            if not ok:
                return False, outcome, message
            ok, outcome, message, safety = self._safety_gate(context)
            state["safety_before"] = safety
            if not ok:
                return False, outcome, message
            snapshot, outcome, message = current_snapshot_valid(context)
            if snapshot is None:
                return False, outcome, message
            blocked, reason = _holding_blocks_motion(context)
            if blocked:
                return False, OutcomeCode.INVALID_STATE, reason
            tcp = context.motion.forward_kinematics(snapshot.arm_q, float(snapshot.gripper_width_m))
            state["snapshot"] = snapshot
            state["tcp_before"] = spec_from_pose(tcp).model_dump(mode="json")
            distance = (
                float(params.distance_m)
                if params.distance_m is not None
                else float(context.config.retreat.default_distance_m)
            )
            if params.direction == "up":
                direction = np.array([0.0, 0.0, 1.0], dtype=float)
            elif params.direction in ("back", "along_tool_z"):
                direction = -tcp.rotation_matrix()[:, 2]
                norm = float(np.linalg.norm(direction))
                if norm <= 1e-9:
                    return False, OutcomeCode.INVALID_STATE, "tool axis is degenerate"
                direction = direction / norm
            else:
                return (
                    False,
                    OutcomeCode.INVALID_PARAMETERS,
                    f"unknown retreat direction {params.direction!r}",
                )
            target_position = np.asarray(tcp.position_m, dtype=float) + direction * distance
            target_pose = pose_from_components(
                target_position, tcp.rotation_matrix(), frame_id="world"
            )
            state["distance_m"] = float(distance)
            state["direction"] = [float(v) for v in direction]
            state["target_tcp_pose"] = target_pose.model_dump(mode="json")
            state["tcp_before_pose"] = tcp
            state["target_tcp_pose_obj"] = target_pose
            return True, OutcomeCode.SUCCESS, ""

        ok, outcome, message = preconditions()
        if not ok:
            self._record_failure(context, "validate_preconditions", message)
            return self._result(
                context, outcome=outcome, message=message, stage_book=book, details=state
            )

        def prepare_scene() -> tuple[dict[str, Any], OutcomeCode, str]:
            carried, held_id = carrying_attachment(context)
            extra_objects: list[CollisionObject] = []
            exclude_ids: list[str] = []
            allowed_target = ""
            holding = context.holding
            if carried is not None:
                exclude_ids.append(held_id)
            elif holding.state is HoldingState.RELEASED and holding.record.node_snapshot:
                last_pose = holding.record.last_known_world_pose
                node_snapshot = holding.record.node_snapshot
                if last_pose and node_snapshot:
                    from embodied_scene.graph import ObjectNodeModel

                    node = ObjectNodeModel.model_validate(node_snapshot)
                    node.position_m = [
                        float(v) for v in last_pose.get("position_m", node.position_m)
                    ]
                    node.orientation_xyzw = [
                        float(v) for v in last_pose.get("orientation_xyzw", node.orientation_xyzw)
                    ]
                    predicted = conservative_collision_for_node(
                        node,
                        padding_m=float(context.config.scene.carried_extra_padding_m),
                        uncertainty_scale=float(context.config.scene.carried_uncertainty_scale),
                    )
                    extra_objects.append(predicted)
                    exclude_ids.append(str(node.object_id))
                    allowed_target = str(node.object_id)
            info, sync_outcome, sync_message = sync_motion_scene(
                context,
                exclude_object_ids=exclude_ids,
                carried=carried,
                extra_objects=extra_objects,
                allowed_contact_target_id=allowed_target,
                robot_snapshot=state["snapshot"],
            )
            if info is None:
                return {}, sync_outcome, sync_message
            return info, OutcomeCode.SUCCESS, ""

        info, scene_error = self._run_stage(
            context,
            book,
            "prepare_safe_planning_scene",
            prepare_scene,
            cancel=cancel,
            deadline=deadline,
            progress=0.2,
        )
        if scene_error is not None:
            return scene_error
        sync_info, sync_outcome, sync_message = info
        if sync_outcome is not OutcomeCode.SUCCESS:
            return self._result(
                context, outcome=sync_outcome, message=sync_message, stage_book=book, details=state
            )
        state["sync_scene"] = sync_info

        def plan_retreat() -> dict[str, Any]:
            targets = state["target_tcp_pose_obj"]
            remaining = max(0.2, deadline.remaining_s())
            cart_timeout = min(remaining, float(context.config.timeouts.planning_timeout_s))
            cart = context.motion.plan_cartesian(
                pose_from_spec(targets),
                start_q=state["snapshot"].arm_q,
                gripper_width_m=float(state["snapshot"].gripper_width_m),
                timeout_s=cart_timeout,
                translation_step_m=float(context.config.retreat.translation_step_m),
                max_joint_step_rad=float(context.config.retreat.max_joint_step_rad),
            )
            if cart.success:
                return {"planned": cart, "backend_attempts": [cart.as_dict()]}
            attempts = [cart.as_dict()]
            if deadline.remaining_s() <= 0.4:
                return {
                    "planned": cart,
                    "backend_attempts": attempts,
                    "message": "Cartesian retreat failed and no time remained for alternate planning",
                }
            remaining = max(0.2, deadline.remaining_s())
            rrt = context.motion.plan_joint(
                start_q=state["snapshot"].arm_q,
                goal_pose=pose_from_spec(targets),
                gripper_width_m=float(state["snapshot"].gripper_width_m),
                timeout_s=min(remaining, float(context.config.timeouts.planning_timeout_s)),
                prefer_direct=False,
            )
            attempts.append(rrt.as_dict())
            return {"planned": rrt if rrt.success else cart, "backend_attempts": attempts}

        plan_info, plan_error = self._run_stage(
            context,
            book,
            "plan_retreat",
            plan_retreat,
            cancel=cancel,
            deadline=deadline,
            progress=0.45,
        )
        if plan_error is not None:
            return plan_error
        planned = plan_info["planned"]
        state["planning"] = {
            "attempts": plan_info["backend_attempts"],
            "selected": planned.as_dict(),
        }
        if not planned.success:
            outcome_plan = (
                OutcomeCode.TIMEOUT
                if planned.outcome is OutcomeCode.TIMEOUT
                else (
                    OutcomeCode.COLLISION_EVENT
                    if planned.outcome is OutcomeCode.COLLISION_EVENT
                    else OutcomeCode.RETREAT_UNSAFE
                )
            )
            return self._result(
                context,
                outcome=outcome_plan,
                message=f"retreat planning failed: {planned.message}",
                stage_book=book,
                details=state,
            )

        def execute_retreat() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
            ok_exec, outcome_exec, message_exec, result = execute_planned_motion(
                context,
                planned,
                gripper_width_m=float(state["snapshot"].gripper_width_m),
                cancel=cancel,
                deadline=deadline,
            )
            return (
                ok_exec,
                outcome_exec,
                message_exec,
                result.as_dict() if result is not None else {},
            )

        executed, exec_error = self._run_stage(
            context,
            book,
            "execute_retreat",
            execute_retreat,
            cancel=cancel,
            deadline=deadline,
            progress=0.75,
        )
        if exec_error is not None:
            return exec_error
        ok_exec, outcome_exec, message_exec, execution_dict = executed
        state["execution"] = execution_dict
        if not ok_exec:
            if context.holding.attachment_active and outcome_exec in (
                OutcomeCode.CANCELLED,
                OutcomeCode.ESTOPPED,
                OutcomeCode.COLLISION_EVENT,
                OutcomeCode.EXECUTION_FAILED,
            ):
                context.holding.mark_uncertain(
                    f"retreat interrupted with {outcome_exec.value}: {message_exec}"
                )
            return self._result(
                context,
                outcome=outcome_exec,
                message=message_exec,
                stage_book=book,
                details=state,
            )

        def verify_retreat() -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
            snapshot, outcome_snap, message_snap = current_snapshot_valid(context)
            if snapshot is None:
                return False, outcome_snap, message_snap, {}
            final_tcp = context.motion.forward_kinematics(
                snapshot.arm_q, float(snapshot.gripper_width_m)
            )
            before = pose_from_spec(state["tcp_before_pose"])
            displacement = np.asarray(final_tcp.position_m) - np.asarray(before.position_m)
            achieved = float(np.dot(displacement, np.asarray(state["direction"])))
            detail = {
                "final_tcp_pose": spec_from_pose(final_tcp).model_dump(mode="json"),
                "achieved_retreat_m": achieved,
                "requested_distance_m": float(state["distance_m"]),
                "safety_after": context.safety_state().as_dict(),
            }
            if achieved < 0.7 * float(state["distance_m"]):
                return (
                    False,
                    OutcomeCode.VERIFICATION_INCONCLUSIVE,
                    f"retreat displacement {achieved:.4f} m below expected {state['distance_m']}",
                    detail,
                )
            safety = context.safety_state()
            if safety.estop_engaged or safety.state == "ESTOP":
                return False, OutcomeCode.ESTOPPED, "safety latched ESTOP during retreat", detail
            if not safety.permits_motion:
                return (
                    False,
                    OutcomeCode.SAFETY_NOT_NOMINAL,
                    f"safety state {safety.state} not NOMINAL after retreat",
                    detail,
                )
            return True, OutcomeCode.SUCCESS, "retreat verified", detail

        verified, verify_error = self._run_stage(
            context,
            book,
            "verify_retreat",
            verify_retreat,
            cancel=cancel,
            deadline=deadline,
            progress=0.95,
        )
        if verify_error is not None:
            return verify_error
        ok_verify, verify_outcome, verify_message, verify_detail = verified
        state["verification"] = verify_detail
        if not ok_verify:
            return self._result(
                context,
                outcome=verify_outcome,
                message=verify_message,
                stage_book=book,
                details=state,
            )
        return self._result(
            context,
            outcome=OutcomeCode.SUCCESS,
            message=verify_message,
            stage_book=book,
            details=state,
            effects={
                "verified": ["robot_tcp_retreated"],
                "declared": list(self.effects),
                "distance_m": float(state["distance_m"]),
                "final_tcp_pose": verify_detail["final_tcp_pose"],
            },
        )
