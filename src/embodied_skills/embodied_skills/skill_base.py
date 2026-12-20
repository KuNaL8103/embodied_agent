"""Base skill abstraction, staged execution, guards and structured outcomes."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, ClassVar

from pydantic import BaseModel

from .context import CancelToken, Deadline, SkillContext
from .types import OutcomeCode, SkillMetadataModel, SkillParams, SkillResultModel

RECOVERY_HINTS: dict[OutcomeCode, list[str]] = {
    OutcomeCode.NO_GRASP_FEASIBLE: [
        "request_alternate_grasp_candidate",
        "refresh_target_observation",
        "report_insufficient_geometry",
    ],
    OutcomeCode.GRASP_NO_CONTACT: [
        "open_gripper",
        "refresh_target_observation",
        "request_alternate_grasp_candidate",
    ],
    OutcomeCode.GRASP_SLIP: [
        "stop_transport",
        "mark_holding_lost",
        "refresh_affected_scene",
        "request_reobservation_before_retry",
    ],
    OutcomeCode.GRASP_UNCERTAIN: [
        "stop_motion",
        "refresh_target_observation",
        "reject_unverified_grasp",
    ],
    OutcomeCode.MOTION_PLAN_FAILED: [
        "refresh_scene_geometry",
        "request_alternate_goal_or_grasp",
    ],
    OutcomeCode.UNREACHABLE: ["request_alternate_grasp_candidate", "choose_reachable_pose"],
    OutcomeCode.COLLISION_EVENT: [
        "stop_motion",
        "refresh_scene_geometry",
        "request_collision_free_plan",
    ],
    OutcomeCode.OBJECT_NOT_FOUND: ["refresh_scene_inventory", "report_missing_object"],
    OutcomeCode.OBJECT_MOVED: ["refresh_affected_scene", "revalidate_target_pose"],
    OutcomeCode.STALE_SCENE: ["refresh_targeted_scene", "validate_scene_version"],
    OutcomeCode.SCENE_CHANGED: ["refresh_full_inventory", "validate_unintended_changes"],
    OutcomeCode.RESET_INVALIDATED: ["reinitialize_scene_session", "clear_holding_state"],
    OutcomeCode.PLACE_UNSTABLE: [
        "refresh_placed_object_and_support",
        "request_supported_destination",
    ],
    OutcomeCode.TIMEOUT: ["preserve_current_state", "retry_with_bounded_budget_after_review"],
    OutcomeCode.CANCELLED: ["hold_current_state", "reobserve_before_resuming"],
    OutcomeCode.ESTOPPED: [
        "do_not_clear_estop_automatically",
        "require_explicit_reset_procedure",
    ],
    OutcomeCode.INVALID_PARAMETERS: ["correct_parameters_against_skill_catalog"],
    OutcomeCode.UNKNOWN_SKILL: ["request_supported_catalog_skill"],
    OutcomeCode.BUSY: ["wait_for_active_skill_completion"],
    OutcomeCode.INVALID_STATE: ["validate_holding_and_scene_preconditions"],
    OutcomeCode.INSUFFICIENT_GEOMETRY: [
        "refresh_target_observation",
        "request_clearer_view_or_alternate_object",
    ],
    OutcomeCode.INCOMPATIBLE_CONTAINER: ["choose_larger_observed_container"],
    OutcomeCode.INSUFFICIENT_SUPPORT: ["choose_larger_observed_support_object"],
    OutcomeCode.NO_PLACEMENT_FEASIBLE: ["choose_clear_destination"],
    OutcomeCode.DESTINATION_UNREACHABLE: ["choose_reachable_destination"],
    OutcomeCode.SCENE_NOT_USABLE: ["refresh_scene_inventory"],
    OutcomeCode.GRIPPER_FAULT: ["stop_motion", "hold_current_state", "reobserve_gripper_state"],
    OutcomeCode.EXECUTION_FAILED: ["stop_motion", "refresh_robot_and_scene_state"],
    OutcomeCode.VERIFICATION_INCONCLUSIVE: ["refresh_targeted_scene", "do_not_claim_success"],
    OutcomeCode.PUSH_UNSAFE: ["choose_clear_push_corridor", "refresh_scene_geometry"],
    OutcomeCode.PUSH_UNSATISFIED: ["refresh_pushed_object", "adjust_push_destination"],
    OutcomeCode.IDENTITY_UNCERTAIN: ["refresh_targeted_scene", "reject_ambiguous_identity"],
    OutcomeCode.RETREAT_UNSAFE: ["stop_motion", "request_collision_free_retreat_plan"],
    OutcomeCode.LIFT_INSUFFICIENT: ["refresh_held_object", "stop_transport", "verify_grasp"],
    OutcomeCode.SAFETY_NOT_NOMINAL: ["stop_motion", "require_explicit_safety_review"],
    OutcomeCode.SUCCESS: [],
}


@dataclass(frozen=True)
class SkillGuards:
    expected_scene_version: int = 0
    require_reset_generation: bool = False
    expected_reset_generation: int = 0
    grasp_candidate_index: int = -1


@dataclass
class _StageBook:
    timings_s: dict[str, float] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    failed_stage: str = ""
    progress: float = 0.0


class Skill:
    """Reusable staged manipulation skill with ROS-independent execution."""

    name: ClassVar[str] = "skill"
    description: ClassVar[str] = "Base skill"
    parameters_model: ClassVar[type[BaseModel]] = SkillParams
    preconditions: ClassVar[list[str]] = []
    effects: ClassVar[list[str]] = []
    outcome_codes: ClassVar[list[OutcomeCode]] = [OutcomeCode.SUCCESS]
    required_observations: ClassVar[list[str]] = []
    limitations: ClassVar[list[str]] = []

    def metadata(self) -> SkillMetadataModel:
        schema = self.parameters_model.model_json_schema()
        return SkillMetadataModel(
            name=self.name,
            description=self.description,
            parameters_model=self.parameters_model.__name__,
            preconditions=list(self.preconditions),
            effects=list(self.effects),
            outcomes=[code.value for code in self.outcome_codes],
            required_observations=list(self.required_observations),
            limitations=list(self.limitations),
            parameters_schema=schema,
        )

    def validate_params(self, payload: Any) -> Any:
        if isinstance(payload, self.parameters_model):
            return payload
        return self.parameters_model.model_validate(payload)

    # ------------------------------------------------------------- utilities
    def _result(
        self,
        context: SkillContext,
        *,
        outcome: OutcomeCode,
        message: str,
        stage_book: _StageBook | None = None,
        details: dict[str, Any] | None = None,
        effects: dict[str, Any] | None = None,
    ) -> SkillResultModel:
        book = stage_book or _StageBook()
        holder = getattr(context, "holding", None)
        holding_state = holder.as_dict() if holder is not None else {}
        session = getattr(context, "scene", None)
        trace = getattr(context, "trace", None)
        trace_id = str(getattr(trace, "trace_id", "") or "")
        trace_path = str(getattr(trace, "path_string", "") or "")
        return SkillResultModel(
            skill_name=self.name,
            outcome=outcome,
            success=outcome is OutcomeCode.SUCCESS,
            message=str(message),
            details=dict(details or {}),
            holding_state=holding_state,
            scene_version=int(getattr(session, "scene_version", 0) or 0),
            reset_generation=int(getattr(session, "reset_generation", 0) or 0),
            effects=dict(effects or {"verified": [], "declared": list(self.effects)}),
            trace_id=trace_id,
            trace_path=trace_path,
            stage_timings_s={k: float(v) for k, v in book.timings_s.items()},
            final_observation_id=str(getattr(session, "observation_id", "") or ""),
            recovery_hints=list(RECOVERY_HINTS.get(outcome, [])),
        )

    def _start_skill(
        self,
        context: SkillContext,
        params: Any,
        guards: SkillGuards | None,
        book: _StageBook,
        *,
        target_object_id: str = "",
        trace_params: bool = True,
    ) -> SkillResultModel | None:
        trace = getattr(context, "trace", None)
        if trace is not None:
            trace.write(
                {
                    "event": "skill_started",
                    "skill": self.name,
                    "parameters": (
                        params.model_dump(mode="json") if hasattr(params, "model_dump") else params
                    ),
                    "guards": guards.__dict__ if guards is not None else {},
                    "target_object_id": target_object_id,
                }
            )
        session = context.scene
        if guards is not None and int(guards.expected_scene_version) > 0:
            if int(session.scene_version) != int(guards.expected_scene_version):
                return self._result(
                    context,
                    outcome=OutcomeCode.STALE_SCENE,
                    message=(
                        f"expected scene version {guards.expected_scene_version}, "
                        f"loaded version {session.scene_version}"
                    ),
                    stage_book=book,
                    details={"expected_scene_version": int(guards.expected_scene_version)},
                )
        if guards is not None and guards.require_reset_generation:
            current_generation = int(getattr(context.scene, "reset_generation", 0) or 0)
            if bool(getattr(context.scene, "initialized", False)) and current_generation != int(
                guards.expected_reset_generation
            ):
                return self._result(
                    context,
                    outcome=OutcomeCode.RESET_INVALIDATED,
                    message=(
                        f"expected reset generation {guards.expected_reset_generation}, "
                        f"scene session uses {current_generation}"
                    ),
                    stage_book=book,
                )
        return None

    def _guard_failure(
        self,
        context: SkillContext,
        book: _StageBook,
        *,
        phase: str,
        cancel: CancelToken,
        deadline: Deadline,
        target_object_id: str = "",
    ) -> SkillResultModel | None:
        if cancel.is_cancelled:
            context.emit_progress(
                phase, book.progress, target_object_id, "CANCELLED", cancel.reason
            )
            self._record_failure(context, phase, "CANCELLED")
            return self._result(
                context,
                outcome=OutcomeCode.CANCELLED,
                message=f"cancelled: {cancel.reason}",
                stage_book=book,
            )
        if deadline.expired():
            context.emit_progress(phase, book.progress, target_object_id, "TIMEOUT", "deadline")
            self._record_failure(context, phase, "TIMEOUT")
            return self._result(
                context,
                outcome=OutcomeCode.TIMEOUT,
                message=f"skill deadline exceeded during {phase}",
                stage_book=book,
            )
        return None

    def _record_failure(self, context: SkillContext, phase: str, reason: str) -> None:
        trace = getattr(context, "trace", None)
        if trace is not None:
            trace.stage(phase, "failed", reason=str(reason))

    def _run_stage(
        self,
        context: SkillContext,
        book: _StageBook,
        name: str,
        fn: Any,
        *,
        cancel: CancelToken,
        deadline: Deadline,
        progress: float,
        target_object_id: str = "",
        failure_context: str = "",
    ) -> tuple[Any, SkillResultModel | None]:
        guard = self._guard_failure(
            context,
            book,
            phase=name,
            cancel=cancel,
            deadline=deadline,
            target_object_id=target_object_id,
        )
        if guard is not None:
            return None, guard
        started = time.perf_counter()
        context.emit_progress(name, progress, target_object_id, "RUNNING", failure_context)
        trace = getattr(context, "trace", None)
        if trace is not None:
            trace.stage(name, "started", progress=float(progress))
        try:
            value = fn()
        except Exception as exc:  # noqa: BLE001
            elapsed = float(time.perf_counter() - started)
            book.timings_s[name] = elapsed
            book.order.append(name)
            book.failed_stage = name
            self._record_failure(context, name, f"exception: {type(exc).__name__}: {exc}")
            return None, self._result(
                context,
                outcome=OutcomeCode.EXECUTION_FAILED,
                message=f"stage {name} raised {type(exc).__name__}: {exc}",
                stage_book=book,
                details={"exception": f"{type(exc).__name__}: {exc}"},
            )
        elapsed = float(time.perf_counter() - started)
        book.timings_s[name] = elapsed
        book.order.append(name)
        book.progress = max(book.progress, float(progress))
        if trace is not None:
            trace.stage(name, "completed", duration_s=elapsed)
        return value, None

    def _safety_gate(
        self,
        context: SkillContext,
        *,
        estop_outcome: OutcomeCode = OutcomeCode.ESTOPPED,
    ) -> tuple[bool, OutcomeCode, str, dict[str, Any]]:
        safety = context.safety_state()
        info = safety.as_dict()
        if safety.estop_engaged or safety.state == "ESTOP":
            return False, estop_outcome, "safety state is latched ESTOP", info
        if not safety.permits_motion:
            return (
                False,
                OutcomeCode.SAFETY_NOT_NOMINAL,
                f"safety state is {safety.state}; motion not permitted",
                info,
            )
        return True, OutcomeCode.SUCCESS, "", info

    def execute(
        self,
        params: Any,
        context: SkillContext,
        *,
        guard: SkillGuards | None = None,
        cancel: CancelToken | None = None,
        timeout_s: float | None = None,
    ) -> SkillResultModel:
        raise NotImplementedError

    def run(
        self,
        payload: Any,
        context: SkillContext,
        *,
        guards: SkillGuards | None = None,
        cancel: CancelToken | None = None,
        timeout_s: float | None = None,
    ) -> SkillResultModel:
        try:
            params = self.validate_params(payload)
        except Exception as exc:  # noqa: BLE001
            book = _StageBook()
            return self._result(
                context,
                outcome=OutcomeCode.INVALID_PARAMETERS,
                message=f"invalid parameters for skill {self.name}: {exc}",
                stage_book=book,
                details={"validation_error": str(exc)},
            )
        token = cancel or CancelToken()
        requested_timeout = (
            float(timeout_s)
            if timeout_s is not None and float(timeout_s) > 0.0
            else float(
                getattr(params, "timeout_s", None)
                or getattr(context.config.timeouts, "default_skill_timeout_s", 240.0)
            )
        )
        requested_timeout = min(
            requested_timeout,
            float(context.config.timeouts.max_skill_timeout_s),
        )
        deadline = Deadline(requested_timeout)
        result = self.execute(
            params,
            context,
            guard=guards,
            cancel=token,
            deadline=deadline,
        )
        trace = getattr(context, "trace", None)
        if trace is not None:
            trace.write_result(result.model_dump(mode="json"))
            trace.close()
        return result
