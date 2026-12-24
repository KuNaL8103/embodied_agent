"""ROS-independent instruction execution driver and behavior-tree runtime."""

from __future__ import annotations

import json
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import py_trees

from embodied_task_planning.symbolic_state import SymbolicState

from .adapters import BaseOperation, CompletedOperation, PlannerCallRequest, SkillCallRequest
from .behavior import BehaviorRuntime, build_task_tree
from .blackboard import TaskBlackboard
from .configuration import ExecutiveConfig
from .goal_verification import verify_goal, verify_step_postcondition
from .models import (
    AttemptedGraspModel,
    BudgetTracker,
    ClarificationModel,
    ExecutionContext,
    ExecutionResultModel,
    FeedbackModel,
    GoalVerificationResultModel,
    PlanCallOutcome,
    RecoveryAction,
    SafetySnapshot,
    SceneCallOutcome,
    SkillCallOutcome,
    SkillStateOutcome,
    StepAttemptModel,
    TaskOutcomeStatus,
    TaskStage,
    VerificationStatus,
    parse_execution_options,
)
from .recovery import RecoveryEngine
from .revalidation import (
    ValidationResources,
    adopt_scene,
    build_validation_resources,
    holdings_active,
    merge_scene_graph,
    parse_holding_payload,
    protected_ids_from_context,
    reconcile_holding_state,
    remaining_plan_json,
    replan_failure_context,
    scene_usability,
    snapshot_scene_baseline,
    validate_plan_deterministic,
    validate_step_runtime,
)
from .trace import ExecutiveTraceWriter


def _utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def _wall_deadline_exceeded(context: Any) -> bool:
    return bool(context.budget.wall_deadline_exceeded(time.monotonic()))


@dataclass
class InstructionInput:
    instruction: str = ""
    instruction_id: str = ""
    allow_clarification_request: bool = True
    resource_profile: str = ""
    execution_options_json: str = ""
    timeout_s: float = 0.0


@dataclass
class _PendingDispatch:
    request_id: str = ""
    step_index: int = -1
    candidate_index: int = -1
    mode: str = ""
    planned_steps: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class InstructionExecution(BehaviorRuntime):
    """State machine + py_trees runtime for one instruction; one task per instance."""

    def __init__(
        self,
        *,
        config: ExecutiveConfig,
        planner: Any,
        scene: Any,
        skill: Any,
        safety: Any,
        request: InstructionInput,
        resources: ValidationResources | None = None,
        trace_root: Path | str | None = None,
    ) -> None:
        self.config = config
        self.planner = planner
        self.scene = scene
        self.skill = skill
        self.safety = safety
        self.request = request
        self.resources = resources or build_validation_resources(config)
        self.recovery_engine = RecoveryEngine(config)
        self.task_id = f"task-{_utc_stamp()}-{uuid.uuid4().hex[:8]}"
        self.instruction_id = (
            str(request.instruction_id or "").strip() or f"instr-{uuid.uuid4().hex[:10]}"
        )
        self.trace_id = f"exec-{_utc_stamp()}-{uuid.uuid4().hex[:10]}"
        root_dir = (
            Path(trace_root) if trace_root is not None else Path(config.config_path).parent.parent
        )
        self.trace = ExecutiveTraceWriter(
            enabled=bool(config.tracing.enabled),
            directory=config.tracing.directory,
            snapshot_directory=config.tracing.snapshot_directory,
            root_dir=root_dir,
            trace_id=self.trace_id,
            task_id=self.task_id,
            instruction_id=self.instruction_id,
            metadata={
                "instruction": str(request.instruction)[:400],
                "config_hash": config.config_hash,
                "planner_engine": "executive_behavior_tree",
            },
        )
        self.context: ExecutionContext | None = None
        self.blackboard: TaskBlackboard | None = None
        self.stage = TaskStage.VALIDATING_INSTRUCTION
        self._stage_started = time.monotonic()
        self._result: ExecutionResultModel | None = None
        self._tree: Any | None = None
        self._plan_sequence: Any | None = None
        self._tree_status: Any | None = None
        self._awaiting_cleanup = False
        self._cleanup_started: float | None = None
        self._stage_op: BaseOperation | None = None
        self._stage_op_kind = ""
        self._stage_op_info: dict[str, Any] = {}
        self._observe_then: str = ""
        self._goal_phase = ""
        self._goal_refresh_attempts = 0
        self._goal_queries: tuple[str, ...] = ()
        self._plan_retry_after: float | None = None
        self._pending_final: tuple[TaskOutcomeStatus, str, str] | None = None
        self._plan_attempts = 0
        self._extract_attempts = 0
        self._prereq_attempts = 0
        self._invalid_tokens: set[str] = set()
        self._active_ops: dict[str, BaseOperation] = {}
        self._cancel_lock = threading.Lock()
        self._cancel_requested = False
        self._cancel_reason = ""
        self._cancel_requested_monotonic: float | None = None
        self._feedback = FeedbackModel(
            state="RUNNING",
            stage=self.stage,
            task_id=self.task_id,
            instruction_id=self.instruction_id,
            message="validating instruction",
        )
        self._feedback_version = 0
        self.latest_snapshot_text = ""
        self.latest_snapshot_json: dict[str, Any] = {}
        self._plan_record: dict[str, Any] = {}
        self._planner_trace_ids: list[str] = []
        self._model_ids: list[str] = []
        self._initial_observation_timing_s = 0.0

    # ------------------------------------------------------------- public API
    @property
    def result(self) -> ExecutionResultModel | None:
        return self._result

    @property
    def finished(self) -> bool:
        return self._result is not None

    @property
    def feedback(self) -> FeedbackModel:
        return self._feedback.model_copy(deep=True)

    @property
    def feedback_version(self) -> int:
        return self._feedback_version

    def request_cancel(self, reason: str = "cancelled by client") -> None:
        with self._cancel_lock:
            if self._result is not None:
                return
            if not self._cancel_requested:
                self._cancel_requested = True
                self._cancel_reason = str(reason or "cancelled by client")
                self._cancel_requested_monotonic = time.monotonic()

    def cancel_requested(self) -> bool:
        with self._cancel_lock:
            return bool(self._cancel_requested)

    def snapshot_service_payload(self, task_id: str = "") -> dict[str, Any]:
        if task_id and str(task_id) != self.task_id:
            return {
                "available": False,
                "task_id": str(task_id),
                "message": "no snapshot for requested task id",
            }
        return {
            "available": bool(self.latest_snapshot_json),
            "task_id": self.task_id,
            "tree_status": str(self.latest_snapshot_json.get("tree_status", "")),
            "snapshot_text": self.latest_snapshot_text,
            "snapshot_json": _json_dumps(self.latest_snapshot_json),
            "context_json": _json_dumps(
                self.context.public_context_summary() if self.context is not None else {}
            ),
            "trace_id": self.trace_id,
            "message": "behavior-tree snapshot",
        }

    # ------------------------------------------------------------ main driver
    def tick(self) -> bool:
        """Advance non-blocking execution; returns True when a terminal result exists."""

        if self._result is not None:
            return True
        if self.context is not None:
            self._apply_cancel_request_if_any()
        if self._plan_retry_after is not None and self._stage_op is None:
            if time.monotonic() < self._plan_retry_after:
                return False
            self._plan_retry_after = None
            if self.stage is TaskStage.PLANNING:
                self._begin_plan()
        try:
            if self.context is None:
                self._tick_initialize()
            elif self.stage is TaskStage.FETCHING_SKILL_STATE:
                self._tick_skill_state()
            elif self.stage is TaskStage.OBSERVING and self._stage_op_kind == "prereq":
                self._tick_prereq_observation()
            elif self.stage is TaskStage.OBSERVING and self._stage_op_kind == "initial_fetch":
                self._tick_initial_fetch()
            elif self.stage is TaskStage.OBSERVING:
                self._tick_observe()
            elif self.stage is TaskStage.PLANNING:
                self._tick_plan()
            elif self.stage is TaskStage.BUILDING_BEHAVIOR_TREE:
                self._build_tree()
            elif self.stage is TaskStage.EXECUTING:
                self._tick_tree()
            elif self.stage is TaskStage.VERIFYING_GOAL:
                self._tick_goal_verification()
            elif self.stage is TaskStage.COMPLETED:
                return True
            else:
                self._fail_without_context(
                    TaskOutcomeStatus.FAILED, "INTERNAL_ERROR", f"unhandled stage {self.stage}"
                )
        except Exception as exc:  # noqa: BLE001
            self._handle_internal_exception(exc)
        return self._result is not None

    # ------------------------------------------------------------- utilities
    def now(self) -> float:
        return time.monotonic()

    def _set_stage(self, stage: TaskStage) -> None:
        context = self.context
        now = time.monotonic()
        if context is not None:
            elapsed = max(0.0, now - self._stage_started)
            previous = self._feedback.stage
            if previous is not None:
                key = f"stage_{str(previous.value).lower()}_wall_s"
                context.add_timing(key, elapsed)
        self.stage = stage
        self._stage_started = now
        if context is not None:
            context.extra["stage"] = stage.value
        self._emit_feedback(stage=stage)

    def _apply_cancel_request_if_any(self) -> None:
        with self._cancel_lock:
            requested = bool(self._cancel_requested)
            reason = self._cancel_reason
            requested_at = self._cancel_requested_monotonic
        context = self.context
        if context is None or not requested:
            return
        if context.cancelled:
            return
        now = time.monotonic()
        context.cancelled = True
        context.cancel_reason = reason
        context.cancel_request_monotonic = requested_at
        context.cancel_metrics.update(
            {
                "cancel_request_received_monotonic": requested_at,
                "cancel_processed_monotonic": now,
                "cancel_request_to_processed_s": (
                    None if requested_at is None else round(max(0.0, now - requested_at), 4)
                ),
            }
        )
        # Cancel any stage-level (pre-tree) operation promptly.
        if self._stage_op is not None and not self._stage_op.done:
            if not self._stage_op.cancel_requested:
                self._stage_op.cancel("task cancelled")
                context.cancel_metrics["active_action_cancel_requested_monotonic"] = now
        self.trace_event(
            context,
            "cancellation_requested",
            details={"reason": reason, "cancel_processed_monotonic": now},
        )
        self._emit_feedback(stage=self.stage)

    def _poll_operation(
        self,
        operation: BaseOperation,
        *,
        cancel_timeout_s: float | None = None,
    ) -> str:
        context = self.context
        assert context is not None
        timeout = (
            float(self.config.budgets.action_cancel_timeout_s)
            if cancel_timeout_s is None
            else float(cancel_timeout_s)
        )
        now = time.monotonic()
        if context.cancelled:
            if not operation.cancel_requested:
                operation.cancel(context.cancel_reason or "cancelled")
                context.cancel_metrics["active_action_cancel_requested_monotonic"] = now
            if operation.poll(now):
                self._record_cancel_outcome(operation, cancelled=True)
                return "cancelled"
            if (
                operation.cancel_requested_monotonic is not None
                and now - operation.cancel_requested_monotonic > timeout
            ):
                self.discard_late_result(context, operation)
                return "cancelled"
            return "running"
        if operation.poll(now):
            if operation.cancel_requested:
                if operation.cancel_reason == "operation deadline exceeded":
                    self._record_cancel_outcome(operation, cancelled=False, timed_out=True)
                    return "timeout"
                if operation.cancel_reason == "task deadline exceeded":
                    self._record_cancel_outcome(operation, cancelled=True)
                    return "cancelled"
            return "done"
        if operation.deadline_exceeded(now):
            if not operation.cancel_requested:
                operation.cancel("operation deadline exceeded")
                context.cancel_metrics["last_timeout_cancel_request_monotonic"] = now
            if operation.poll(now):
                self._record_cancel_outcome(operation, cancelled=False, timed_out=True)
                return "timeout"
            if (
                operation.cancel_requested_monotonic is not None
                and now - operation.cancel_requested_monotonic > timeout
            ):
                self.discard_late_result(context, operation)
                return "timeout"
            return "running"
        if context.budget.wall_deadline_exceeded(now):
            if not operation.cancel_requested:
                operation.cancel("task deadline exceeded")
            if operation.poll(now):
                self._record_cancel_outcome(operation, cancelled=True)
                return "cancelled"
            if (
                operation.cancel_requested_monotonic is not None
                and now - operation.cancel_requested_monotonic > timeout
            ):
                self.discard_late_result(context, operation)
                return "cancelled"
        return "running"

    def _record_cancel_outcome(
        self, operation: BaseOperation, *, cancelled: bool = False, timed_out: bool = False
    ) -> None:
        context = self.context
        if context is None:
            return
        outcome = operation.outcome()
        if outcome.cancel_ack_s is not None:
            context.cancel_metrics["active_action_cancel_ack_s"] = round(
                float(outcome.cancel_ack_s), 4
            )
        if outcome.cancel_result_s is not None:
            context.cancel_metrics["active_action_cancel_result_s"] = round(
                float(outcome.cancel_result_s), 4
            )
        if outcome.cancel_ack_s is not None and context.cancel_request_monotonic is not None:
            context.cancel_metrics["end_to_end_cancel_to_result_s"] = round(
                max(0.0, time.monotonic() - float(context.cancel_request_monotonic)), 4
            )

    def _handle_internal_exception(self, exc: Exception) -> None:
        import traceback

        if self.context is not None:
            self.trace_event(
                self.context,
                "internal_error",
                details={
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-2000:],
                },
            )
            self.set_failure(
                self.context,
                code="INTERNAL_ERROR",
                message=f"executive internal error: {type(exc).__name__}: {exc}",
            )
            self._finalize(
                TaskOutcomeStatus.FAILED,
                "INTERNAL_ERROR",
                f"internal error: {type(exc).__name__}: {exc}",
            )
        else:
            self._fail_without_context(
                TaskOutcomeStatus.FAILED,
                "INTERNAL_ERROR",
                f"internal error: {type(exc).__name__}: {exc}",
            )

    # ---------------------------------------------------------- runtime ports
    def safety_snapshot(self) -> SafetySnapshot:
        snapshot = self.safety.snapshot()
        return snapshot

    def update_clock(self, context: ExecutionContext) -> None:
        now = time.monotonic()
        sim_time = self.safety.sim_time_s()
        context.budget.update_clock(now, sim_time)
        if context.started_sim_s is None and sim_time is not None:
            context.started_sim_s = float(sim_time)

    def trace_event(
        self,
        context: ExecutionContext,
        event_type: str,
        *,
        node_path: str = "",
        bt_status: str = "",
        details: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        sim_time = self.safety.sim_time_s()
        payload = dict(kwargs)
        self.trace.write_event(
            event_type,
            node_path=node_path,
            bt_status=bt_status or str(getattr(self._tree, "status", "") or ""),
            stage=str(payload.pop("stage", context.extra.get("stage", self.stage.value))),
            skill=str(payload.pop("skill", context.current_skill)),
            outcome=str(payload.pop("outcome", "")),
            scene_version=int(payload.pop("scene_version", context.scene_version)),
            reset_generation=int(payload.pop("reset_generation", context.reset_generation)),
            recovery_action=str(payload.pop("recovery_action", "")),
            retry_count=payload.pop("retry_count", None),
            budget=payload.pop("budget", context.budget.snapshot()),
            validation_errors=payload.pop("validation_errors", []),
            safety=payload.pop("safety", context.safety_state.as_dict()),
            goal_verification=payload.pop(
                "goal_verification",
                (
                    context.final_goal_verification.model_dump(mode="json")
                    if context.final_goal_verification.status != VerificationStatus.UNCERTAIN
                    else {}
                ),
            ),
            sim_time_s=sim_time,
            details={**payload, **(details or {})},
        )

    def record_snapshot(
        self,
        context: ExecutionContext,
        name: str,
        tree: Any | None = None,
    ) -> str:
        target = tree if tree is not None else self._tree
        if target is not None:
            try:
                text = py_trees.display.unicode_tree(root=target, show_status=True)
            except Exception:  # noqa: BLE001
                text = self.latest_snapshot_text
        else:
            text = "behavior tree not yet constructed"
        self.latest_snapshot_text = text
        payload = {
            "task_id": context.task_id,
            "instruction_id": context.instruction_id,
            "stage": self.stage.value,
            "tree_status": str(getattr(target, "status", "") or ""),
            "snapshot_name": name,
            "tree_text": text,
            "context": context.public_context_summary(),
        }
        self.latest_snapshot_json = payload
        if self.trace.enabled:
            self.trace.write_snapshot(name, text)
            self.trace.write_json("snapshot.json", payload)
        if self.blackboard is not None:
            self.blackboard.mirror_context(context)
        return text

    def emit_feedback(self, context: ExecutionContext) -> None:
        self._emit_feedback()

    def _emit_feedback(
        self,
        *,
        stage: TaskStage | None = None,
        state: str | None = None,
        message: str | None = None,
    ) -> None:
        context = self.context
        progress = self._feedback.progress
        current_skill = ""
        step_index = -1
        failure_reason = ""
        recovery = ""
        if context is not None:
            current_skill = str(context.current_skill or "")
            step_index = int(context.current_step_index)
            failure_reason = str(context.failure_code or "")
            recovery = str(context.extra.get("active_recovery_action", "") or "")
            planned = max(
                1, int(context.extra.get("planned_steps", len(context.initial_plan_steps)))
            )
            completed = len(context.completed_step_indices)
            if self.stage in (TaskStage.EXECUTING, TaskStage.RECOVERING):
                progress = min(0.95, 0.2 + 0.7 * completed / planned)
            elif self.stage is TaskStage.VERIFYING_GOAL:
                progress = 0.95
            elif self.stage is TaskStage.PLANNING:
                progress = max(progress, 0.1)
            elif self.stage in (TaskStage.OBSERVING, TaskStage.BUILDING_BEHAVIOR_TREE):
                progress = max(progress, 0.15)
        if state is None:
            state = (
                "RECOVERING"
                if recovery
                else ("COMPLETED" if self._result is not None else "RUNNING")
            )
        self._feedback = FeedbackModel(
            state=state,
            stage=stage or self.stage,
            bt_status=str(getattr(self._tree, "status", "") or ""),
            current_skill=current_skill,
            step_index=step_index,
            recovery_action=recovery,
            progress=float(max(0.0, min(1.0, progress))),
            failure_reason=failure_reason,
            message=message if message is not None else self._feedback.message,
            task_id=self.task_id,
            instruction_id=self.instruction_id,
        )
        self._feedback_version += 1

    def register_active_operation(
        self, context: ExecutionContext, operation: BaseOperation
    ) -> None:
        self._active_ops[operation.token] = operation
        context.extra["active_operation_token"] = operation.token
        context.extra["active_action_id"] = operation.action_id

    def clear_active_operation(self, context: ExecutionContext, operation: BaseOperation) -> None:
        self._active_ops.pop(operation.token, None)
        if context.extra.get("active_operation_token") == operation.token:
            context.extra["active_operation_token"] = ""
        self._record_cancel_outcome(operation)

    def discard_late_result(self, context: ExecutionContext, operation: BaseOperation) -> None:
        self._invalid_tokens.add(operation.token)
        self._active_ops[operation.token] = operation
        context.extra["late_results_discarded"] = (
            int(context.extra.get("late_results_discarded", 0)) + 1
        )
        context.increment("late_results_discarded")
        if self.stage is not TaskStage.COMPLETED:
            self.trace_event(
                context,
                "late_result_invalidated",
                details={"operation_token": operation.token, "action_id": operation.action_id},
            )

    def set_failure(
        self,
        context: ExecutionContext,
        *,
        code: str,
        message: str,
        step_index: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        previous_code = context.failure_code
        context.failure_code = str(code)
        context.failure_message = str(message)[:400]
        context.failure_step_index = step_index
        self.trace_event(
            context,
            "failure_detected",
            node_path="",
            outcome=str(code),
            skill=str(context.current_skill),
            details={
                "message": str(message)[:400],
                "step_index": step_index,
                "previous_code": previous_code,
                "failure_details": details or {},
            },
        )
        if step_index is not None and step_index >= 0 and step_index in context.step_records:
            context.step_records[step_index].failed = True
        self._emit_feedback(stage=self.stage, state="RUNNING")
        if previous_code != str(code):
            self.record_snapshot(
                context, f"failure_{code}_{step_index if step_index is not None else 'na'}"
            )

    # --------------------------------------------------------- initialization
    def _tick_initialize(self) -> None:
        instruction = str(self.request.instruction or "").strip()
        if not instruction:
            self._fail_without_context(
                TaskOutcomeStatus.FAILED, "INVALID_INSTRUCTION", "instruction must be non-empty"
            )
            return
        if len(instruction) > int(self.config.options.max_instruction_chars):
            self._fail_without_context(
                TaskOutcomeStatus.FAILED,
                "INVALID_INSTRUCTION",
                f"instruction length {len(instruction)} exceeds configured limit "
                f"{self.config.options.max_instruction_chars}",
            )
            return
        try:
            options = parse_execution_options(
                execution_options_json=self.request.execution_options_json,
                request_timeout_s=self.request.timeout_s,
                allow_clarification_request=self.request.allow_clarification_request,
                resource_profile=self.request.resource_profile,
                config=self.config,
            )
        except ValueError as exc:
            self._fail_without_context(TaskOutcomeStatus.FAILED, "INVALID_OPTIONS", str(exc))
            return
        snapshot = self.safety.snapshot()
        safety_code, safety_message = self._safety_gate_failure(snapshot)
        if safety_code:
            status = (
                TaskOutcomeStatus.ESTOPPED
                if safety_code == "ESTOPPED"
                else TaskOutcomeStatus.FAILED
            )
            self._fail_without_context(status, safety_code, safety_message)
            return
        started = time.monotonic()
        budget = BudgetTracker(
            self.config,
            now_wall=started,
            start_sim_s=self.safety.sim_time_s(),
            max_task_wall_s=options.max_task_wall_s,
        )
        context = ExecutionContext(
            task_id=self.task_id,
            instruction_id=self.instruction_id,
            instruction=instruction,
            config=self.config,
            options=options,
            budget=budget,
            started_wall_monotonic=started,
            started_sim_s=self.safety.sim_time_s(),
        )
        context.record_safety(snapshot)
        context.holding_state_source = "unknown"
        context.provenance = {
            "execution_engine": "py_trees_behavior_tree_executive",
            "config_hash": self.config.config_hash,
            "catalog_hash": self.resources.catalog.content_hash,
            "planner_config_hash": self.resources.planning_config.config_hash,
            "options": options.as_dict(),
        }
        self.context = context
        self.blackboard = TaskBlackboard(self.task_id, self.instruction_id)
        self.blackboard.mirror_context(context)
        self.trace_event(
            context,
            "instruction_validated",
            details={"options": options.as_dict(), "safety": snapshot.as_dict()},
        )
        self._set_stage(TaskStage.FETCHING_SKILL_STATE)
        self._stage_op = self.skill.start_state_query(
            request_id=f"{self.task_id}-state-initial",
            timeout_s=float(self.config.node.service_call_timeout_s),
        )
        self._stage_op_kind = "skill_state"
        self.register_active_operation(context, self._stage_op)
        snapshot_text = self.record_snapshot(context, "00_instruction_validated")
        _ = snapshot_text
        self._emit_feedback(message="querying skill server state")

    def _safety_gate_failure(self, snapshot: SafetySnapshot) -> tuple[str, str]:
        if snapshot.estop_engaged or snapshot.state == "ESTOP":
            return "ESTOPPED", f"emergency stop latched: {snapshot.message}"
        if not snapshot.fresh:
            return "SAFETY_STALE", "safety status is stale or unavailable"
        if snapshot.state != "NOMINAL" or snapshot.active_faults:
            return (
                "SAFETY_NOT_NOMINAL",
                f"safety state {snapshot.state} faults={list(snapshot.active_faults)}",
            )
        if self.config.options.require_safety_monitor_status and not snapshot.monitor_permits:
            if not snapshot.monitor_fresh:
                return "SAFETY_STALE", "independent safety monitor status is stale/unavailable"
            if snapshot.monitor_state == "ESTOP":
                return "ESTOPPED", "independent safety monitor reports emergency stop"
            return (
                "SAFETY_NOT_NOMINAL",
                f"independent safety monitor state {snapshot.monitor_state} "
                f"faults={list(snapshot.monitor_active_faults)}",
            )
        return "", ""

    # ----------------------------------------------------------- skill state
    def start_skill_state_query(self, context: ExecutionContext) -> BaseOperation:
        self._stage_op_kind = "skill_state"
        op = self.skill.start_state_query(
            request_id=f"{context.task_id}-state-{uuid.uuid4().hex[:6]}",
            timeout_s=float(self.config.node.service_call_timeout_s),
        )
        return op

    def _tick_skill_state(self) -> None:
        context = self.context
        assert context is not None
        operation = self._stage_op
        assert operation is not None
        state = self._poll_operation(operation)
        if state == "running":
            return
        self.clear_active_operation(context, operation)
        self._stage_op = None
        if state in ("cancelled", "timeout"):
            if context.cancelled:
                self._finalize(
                    TaskOutcomeStatus.CANCELLED,
                    "CANCELLED",
                    context.cancel_reason or "cancelled during skill-state query",
                )
            elif _wall_deadline_exceeded(context):
                self._finalize(
                    TaskOutcomeStatus.TIMEOUT,
                    "DEADLINE_EXCEEDED",
                    "task wall-clock deadline exceeded during skill-state query",
                )
            else:
                self._finalize(
                    TaskOutcomeStatus.TIMEOUT,
                    "TIMEOUT",
                    "skill-state query timed out",
                )
            return
        ok, error = self.finish_skill_state_query(context, operation)
        if not ok:
            if error.startswith("BUSY"):
                self._finalize(
                    TaskOutcomeStatus.FAILED,
                    "BUSY",
                    error,
                )
            else:
                self._finalize(
                    TaskOutcomeStatus.FAILED,
                    "SKILL_STATE_UNAVAILABLE",
                    error or "skill server state unavailable",
                )
            return
        # Fetch the currently published scene graph asynchronously before
        # deciding whether a new inventory observation is necessary.
        self._set_stage(TaskStage.OBSERVING)
        self._stage_op_kind = "initial_fetch"
        self._observe_then = "PLAN"
        self._stage_op = self.start_scene_fetch(context)
        self.register_active_operation(context, self._stage_op)
        self._emit_feedback(message="fetching current scene graph")

    def finish_skill_state_query(
        self, context: ExecutionContext, operation: BaseOperation
    ) -> tuple[bool, str]:
        operation_outcome = operation.outcome()
        if operation_outcome.cancelled:
            return False, "cancelled"
        if operation_outcome.timed_out:
            return False, "timed out querying skill state"
        if operation_outcome.error_code or operation_outcome.error_message:
            return (
                False,
                f"{operation_outcome.error_code}: {operation_outcome.error_message}",
            )
        value = operation_outcome.value
        if not isinstance(value, SkillStateOutcome):
            return False, "skill state query returned unexpected value"
        context.last_skill_state = value
        if not value.available:
            return False, value.message or "skill server reported state unavailable"
        if value.busy:
            return False, f"BUSY: skill server active skill {value.active_skill or 'unknown'}"
        ok, _payload, error = reconcile_holding_state(
            context,
            value.holding_state,
            source="skill_state_service",
            reset_generation=(
                value.reset_generation if context.extra.get("scene_initialized") else None
            ),
        )
        if not ok:
            return False, f"holding state reconciliation failed: {error}"
        context.extra["skill_state_scene_version"] = int(value.scene_version)
        self.trace_event(
            context,
            "skill_state_reconciled",
            details={
                "holding_state": value.holding_state.get("state", "UNKNOWN"),
                "scene_version": int(value.scene_version),
                "reset_generation": int(value.reset_generation),
            },
        )
        return True, ""

    # --------------------------------------------------------- scene helpers
    def sync_latest_scene(self, context: ExecutionContext, *, source: str = "scene_topic") -> bool:
        graph, _received = self.scene.latest_scene()
        if graph is None:
            return False
        metadata = graph.metadata
        if context.extra.get("scene_initialized") and int(metadata.reset_generation) != int(
            context.reset_generation
        ):
            context.extra["scene_reset_conflict"] = (
                f"latest scene reset generation {metadata.reset_generation} differs from task "
                f"generation {context.reset_generation}"
            )
            return False
        if context.scene_graph is not None:
            same_observation = str(metadata.observation_id) == str(context.observation_id) and int(
                metadata.scene_version
            ) <= int(context.scene_version)
            if same_observation:
                return False
            if int(metadata.scene_version) < int(context.scene_version):
                return False
            if str(metadata.observation_id) == str(context.observation_id) and int(
                metadata.scene_version
            ) == int(context.scene_version):
                return False
            merged = merge_scene_graph(
                context.scene_graph,
                graph,
                mode="TARGETED",
                scene_config=self.resources.planning_service.scene_config,
            )
            adopt_scene(
                context,
                merged,
                source=source,
                received_wall_monotonic=time.monotonic(),
                received_sim_s=self.safety.sim_time_s(),
            )
            context.extra["scene_reset_conflict"] = ""
            context.increment("scene_topic_updates")
            self.trace_event(
                context,
                "scene_synced_from_cache",
                scene_version=int(context.scene_version),
                details={
                    "source": source,
                    "observation_id": context.observation_id,
                    "object_count": len(merged.objects),
                },
            )
            return True
        adopt_scene(
            context,
            graph,
            source=source,
            received_wall_monotonic=time.monotonic(),
            received_sim_s=self.safety.sim_time_s(),
        )
        context.extra["scene_reset_conflict"] = ""
        context.increment("scene_topic_updates")
        self.trace_event(
            context,
            "scene_synced_from_cache",
            scene_version=int(context.scene_version),
            details={
                "source": source,
                "observation_id": context.observation_id,
                "object_count": len(graph.objects),
            },
        )
        return True

    def scene_usability(self, context: ExecutionContext) -> tuple[bool, str, str]:
        conflict = str(context.extra.get("scene_reset_conflict", "") or "")
        if conflict:
            return False, "RESET_INVALIDATED", conflict
        result = scene_usability(
            context.scene_graph,
            context,
            self.config,
            now_wall=time.monotonic(),
            now_sim_s=self.safety.sim_time_s(),
        )
        return result.usable, result.code, result.message

    def step_nodes_fresh(
        self, context: ExecutionContext, step: Any
    ) -> tuple[bool, list[str], list[str]]:
        graph = context.scene_graph
        if graph is None:
            return False, [], []
        skill = str(getattr(step, "skill", ""))
        params = step.parameters
        required: list[str] = []
        holding_active = holdings_active(context.holding_state)
        if skill in ("grasp", "pick"):
            required = [str(params.target_object_id)]
        elif skill == "place":
            destination = params.destination
            kind = str(destination.kind)
            if kind == "container":
                required = [str(destination.container_object_id)]
            elif kind == "marked_region":
                required = [str(destination.region_object_id)]
            elif kind == "support_object":
                required = [str(destination.support_object_id)]
            else:
                required = [str(destination.reference_object_id)]
            if holding_active:
                # The skill owns the carried session and performs a mandatory fresh
                # destination observation before release; carried dest geometry is
                # accepted here when structurally valid.
                missing = []
                stale = []
                for object_id in required:
                    node = graph.object_by_id(object_id)
                    if node is None:
                        missing.append(object_id)
                    elif not bool(node.geometry_valid) or str(
                        node.visibility_state
                    ).upper() not in ("VISIBLE", ""):
                        stale.append(object_id)
                return not missing and not stale, missing, stale
        elif skill == "stack":
            required = [str(params.support_object_id)]
            if holding_active:
                missing = []
                stale = []
                for object_id in required:
                    node = graph.object_by_id(object_id)
                    if node is None:
                        missing.append(object_id)
                    elif not bool(node.geometry_valid) or str(
                        node.visibility_state
                    ).upper() not in ("VISIBLE", ""):
                        stale.append(object_id)
                return not missing and not stale, missing, stale
        elif skill == "push":
            required = [str(params.target_object_id), str(params.destination_object_id)]
        elif skill in ("release", "retreat", "move_home", "move_to_perception_pose", "reach"):
            required = []
        missing = []
        stale = []
        for object_id in required:
            node = graph.object_by_id(object_id)
            if node is None:
                missing.append(object_id)
                continue
            flags = {str(v).lower() for v in getattr(node, "flags", [])}
            if "composite_carried_over_observation" in flags:
                stale.append(object_id)
                continue
            if (
                not bool(node.geometry_valid)
                or bool(node.partial_observation)
                or str(node.visibility_state).upper() not in ("VISIBLE", "")
            ):
                stale.append(object_id)
        return not missing and not stale, missing, stale

    def start_scene_fetch(self, context: ExecutionContext) -> BaseOperation:
        op = self.scene.start_fetch_graph(
            request_id=f"{context.task_id}-fetch-{uuid.uuid4().hex[:6]}",
            timeout_s=float(self.config.node.scene_fetch_timeout_s),
        )
        context.increment("scene_fetch_requests")
        return op

    def start_scene_update(
        self,
        context: ExecutionContext,
        *,
        mode: str,
        queries: tuple[str, ...],
        reason: str,
        timeout_s: float,
    ) -> BaseOperation:
        context.increment("scene_update_requests")
        context.increment("perception_requests")
        self._emit_feedback(message=f"requesting {mode.lower()} scene observation")
        return self.scene.start_update(
            reason=reason,
            mode=mode,
            queries=tuple(queries),
            manipulation_hint_json="",
            timeout_s=float(timeout_s),
            request_id=f"{context.task_id}-scene-{uuid.uuid4().hex[:6]}",
        )

    def finish_scene_operation(
        self,
        context: ExecutionContext,
        operation: BaseOperation,
        *,
        mode: str,
        queries: tuple[str, ...],
        source: str,
        adopt: bool = True,
    ) -> tuple[bool, str, str]:
        operation_outcome = operation.outcome()
        if operation.token in self._invalid_tokens:
            return False, "CANCELLED", "late operation result invalidated"
        if operation_outcome.cancelled:
            return False, "CANCELLED", "scene operation cancelled"
        if operation_outcome.timed_out:
            return False, "TIMEOUT", "scene operation timed out"
        if operation_outcome.error_code or operation_outcome.error_message:
            return (
                False,
                operation_outcome.error_code or "SCENE_OPERATION_FAILED",
                operation_outcome.error_message or "scene operation failed",
            )
        value = operation_outcome.value
        if not isinstance(value, SceneCallOutcome):
            return False, "SCENE_OPERATION_FAILED", "scene operation returned unexpected value"
        wall_s = max(float(value.wall_s), float(operation_outcome.wall_s))
        if mode == "SERVICE_FETCH":
            if not value.success or value.graph is None:
                return (
                    False,
                    value.failure_code or "SCENE_FETCH_FAILED",
                    value.message or "scene fetch failed",
                )
            fresh = value.graph
            if context.scene_graph is None:
                merged = fresh
            else:
                merged = merge_scene_graph(
                    context.scene_graph,
                    fresh,
                    mode="TARGETED",
                    scene_config=self.resources.planning_service.scene_config,
                )
            adopt_scene(
                context,
                merged,
                source=source,
                received_wall_monotonic=time.monotonic(),
                received_sim_s=self.safety.sim_time_s(),
            )
            context.add_timing("scene_fetch_wall_s", wall_s)
            usable, code, message = self.scene_usability(context)
            return usable, code, message
        if not value.success or value.graph is None:
            code = value.failure_code or value.completion_status or "SCENE_UPDATE_FAILED"
            message = value.message or "scene update failed"
            if code in ("CANCELLED", "CANCELED"):
                return False, "CANCELLED", message
            if code in ("TIMEOUT", "PERCEPTION_TIMEOUT"):
                return False, "TIMEOUT", message
            if code in ("STALE_OBSERVATION", "STALE_SCENE"):
                return False, "STALE_SCENE", message
            if code in ("RESET_INVALIDATED",):
                return False, "RESET_INVALIDATED", message
            return False, code, message
        fresh = value.graph
        metadata = fresh.metadata
        if str(metadata.source_mode or "") == "offline_artifact_replay":
            return False, "SCENE_NOT_LIVE", "offline scene replay rejected"
        if context.extra.get("scene_initialized") and int(metadata.reset_generation) != int(
            context.reset_generation
        ):
            return (
                False,
                "RESET_INVALIDATED",
                f"scene reset generation changed {context.reset_generation}->"
                f"{int(metadata.reset_generation)}",
            )
        if str(metadata.scene_freshness or "").upper() not in set(
            self.config.options.allowed_scene_freshness
        ) or not bool(metadata.planning_usable):
            return (
                False,
                "STALE_SCENE",
                f"fresh observation not usable: freshness={metadata.scene_freshness} "
                f"planning_usable={metadata.planning_usable}",
            )
        if adopt:
            merged = merge_scene_graph(
                context.scene_graph,
                fresh,
                mode=mode if mode in ("INVENTORY", "TARGETED") else "INVENTORY",
                scene_config=self.resources.planning_service.scene_config,
            )
            adopt_scene(
                context,
                merged,
                source=source,
                received_wall_monotonic=time.monotonic(),
                received_sim_s=self.safety.sim_time_s(),
            )
            context.extra["scene_reset_conflict"] = ""
        context.add_timing("scene_refresh_wall_s", wall_s)
        if source == "initial_observation":
            self._initial_observation_timing_s += wall_s
            context.add_timing("initial_observation_wall_s", wall_s)
            context.add_timing("scene_reconstruction_wall_s", wall_s)
        context.extra["last_scene_update_mode"] = mode
        context.extra["last_scene_queries"] = list(queries)
        context.extra["last_scene_source"] = source
        self.trace_event(
            context,
            "scene_observation_adopted",
            scene_version=int(context.scene_version),
            details={
                "mode": mode,
                "queries": list(queries),
                "source": source,
                "wall_s": round(wall_s, 4),
                "object_count": len(context.scene_graph.objects) if context.scene_graph else 0,
                "observation_id": context.observation_id,
                "objects": [
                    {
                        "object_id": str(node.object_id),
                        "label": str(node.label),
                        "color": str(node.color),
                        "node_kind": str(node.node_kind),
                        "shape": str(node.shape),
                        "position_m": [round(float(v), 4) for v in node.position_m[:3]],
                        "size_m": [round(float(v), 4) for v in node.size_m[:3]],
                        "geometry_valid": bool(node.geometry_valid),
                        "visibility_state": str(node.visibility_state),
                        "partial_observation": bool(node.partial_observation),
                        "manipulation_eligible": bool(node.manipulation_eligible),
                        "is_unknown_obstacle": bool(node.is_unknown_obstacle),
                        "flags": [str(v) for v in list(node.flags)[:12]],
                    }
                    for node in (context.scene_graph.objects if context.scene_graph else [])[:32]
                ],
            },
        )
        usable, code, message = self.scene_usability(context)
        return usable, code, message

    # ---------------------------------------------------- initial observation
    def _tick_initial_fetch(self) -> None:
        context = self.context
        assert context is not None
        operation = self._stage_op
        assert operation is not None
        state = self._poll_operation(operation)
        if state == "running":
            return
        self.clear_active_operation(context, operation)
        self._stage_op = None
        if state in ("cancelled", "timeout"):
            if context.cancelled:
                self._finalize(
                    TaskOutcomeStatus.CANCELLED,
                    "CANCELLED",
                    context.cancel_reason or "cancelled during scene fetch",
                )
            elif _wall_deadline_exceeded(context):
                self._finalize(
                    TaskOutcomeStatus.TIMEOUT,
                    "DEADLINE_EXCEEDED",
                    "task wall-clock deadline exceeded during scene graph fetch",
                )
            else:
                self._finalize(
                    TaskOutcomeStatus.TIMEOUT,
                    "TIMEOUT",
                    "scene graph fetch timed out",
                )
            return
        ok, _code, _message = self.finish_scene_operation(
            context,
            operation,
            mode="SERVICE_FETCH",
            queries=(),
            source="initial_scene_fetch",
            adopt=True,
        )
        if ok:
            usable, _code2, _message2 = self.scene_usability(context)
            if usable and context.scene_graph is not None:
                self._begin_plan()
                return
        self._pending_prereq_start()

    def _pending_prereq_start(self) -> None:
        self._set_stage(TaskStage.OBSERVING)
        self._stage_op_kind = "prereq"
        self._observe_then = "PLAN"
        self._prereq_attempts = 0
        self._start_prereq_observation()

    def _start_prereq_observation(self) -> None:
        context = self.context
        assert context is not None
        if context.budget.remaining("scene_refresh_requests") <= 0:
            self._finalize(
                TaskOutcomeStatus.PERCEPTION_NEEDED,
                "PERCEPTION_BUDGET_EXHAUSTED",
                "no usable scene observation and scene refresh budget is exhausted",
            )
            return
        if not context.budget.consume("scene_refresh_requests", action="initial_observation"):
            self._finalize(
                TaskOutcomeStatus.PERCEPTION_NEEDED,
                "PERCEPTION_BUDGET_EXHAUSTED",
                "scene refresh budget exhausted while acquiring initial observation",
            )
            return
        context.scene_refresh_attempts += 1
        self._prereq_attempts += 1
        timeout_s = min(
            float(self.config.budgets.scene_refresh_timeout_s),
            max(5.0, context.budget.remaining_wall_s() - 1.0),
        )
        self._stage_op = self.start_scene_update(
            context,
            mode="INVENTORY",
            queries=(),
            reason=f"executive_initial_observation_attempt_{self._prereq_attempts}",
            timeout_s=timeout_s,
        )
        self._stage_op_info = {"mode": "INVENTORY", "queries": ()}
        self.register_active_operation(context, self._stage_op)
        self.trace_event(
            context,
            "initial_observation_requested",
            details={"attempt": self._prereq_attempts, "mode": "INVENTORY"},
        )

    def _tick_prereq_observation(self) -> None:
        context = self.context
        assert context is not None
        operation = self._stage_op
        assert operation is not None
        state = self._poll_operation(operation)
        if state == "running":
            return
        self.clear_active_operation(context, operation)
        self._stage_op = None
        if state in ("cancelled", "timeout"):
            if context.cancelled:
                self._finalize(
                    TaskOutcomeStatus.CANCELLED,
                    "CANCELLED",
                    context.cancel_reason or "cancelled during initial observation",
                )
            elif _wall_deadline_exceeded(context):
                self._finalize(
                    TaskOutcomeStatus.TIMEOUT,
                    "DEADLINE_EXCEEDED",
                    "task wall-clock deadline exceeded during initial observation",
                )
            else:
                self._finalize(
                    TaskOutcomeStatus.TIMEOUT,
                    "TIMEOUT",
                    "initial observation timed out",
                )
            return
        ok, code, message = self.finish_scene_operation(
            context,
            operation,
            mode="INVENTORY",
            queries=(),
            source="initial_observation",
            adopt=True,
        )
        if not ok:
            if code == "RESET_INVALIDATED":
                self._finalize(TaskOutcomeStatus.SCENE_CHANGED, code, message)
                return
            if code == "CANCELLED":
                self._finalize(TaskOutcomeStatus.CANCELLED, code, message)
                return
            if (
                self._prereq_attempts < int(self.config.options.max_initial_observation_attempts)
                and context.budget.remaining("scene_refresh_requests") > 0
            ):
                context.warnings.append(
                    f"initial observation attempt {self._prereq_attempts} failed: {code}: {message}"
                )
                self._start_prereq_observation()
                return
            self._finalize(
                TaskOutcomeStatus.PERCEPTION_NEEDED,
                code or "PERCEPTION_UNAVAILABLE",
                f"unable to obtain usable initial observation: {message}",
            )
            return
        # Usable scene acquired.
        if context.extra.get("scene_reset_conflict"):
            self._finalize(
                TaskOutcomeStatus.SCENE_CHANGED,
                "RESET_INVALIDATED",
                str(context.extra.get("scene_reset_conflict")),
            )
            return
        self._begin_plan()

    # ---------------------------------------------------------- planning
    def _begin_plan(self) -> None:
        context = self.context
        assert context is not None
        self._set_stage(TaskStage.PLANNING)
        self._plan_attempts += 1
        if self._plan_attempts > int(self.config.options.max_planning_attempts) + 2:
            self._finalize(
                TaskOutcomeStatus.FAILED,
                "PLANNING_ATTEMPTS_EXHAUSTED",
                "planning attempt limit exceeded",
            )
            return
        context.increment("planner_requests")
        timeout_s = min(
            float(self.config.budgets.planning_timeout_s),
            max(2.0, context.budget.remaining_wall_s() - 1.0),
        )
        request = PlannerCallRequest(
            mode="PLAN",
            instruction=context.instruction,
            scene_graph_json=context.scene_graph.canonical_json(compact=True),
            holding_state_json=_json_dumps(context.holding_state),
            request_id=f"{context.task_id}-plan-{uuid.uuid4().hex[:6]}",
            expected_scene_version=int(context.scene_version),
            expected_reset_generation=int(context.reset_generation),
            require_reset_generation=True,
            allow_clarification_request=context.options.allow_clarification_request,
            timeout_s=timeout_s,
        )
        started = time.monotonic()
        self._stage_op = self.planner.start(request, timeout_s=timeout_s)
        self._stage_op_info = {"started": started, "timeout_s": timeout_s}
        self._stage_op_kind = "plan"
        self.register_active_operation(context, self._stage_op)
        self.trace_event(
            context,
            "planner_request_started",
            details={
                "mode": "PLAN",
                "request_id": request.request_id,
                "scene_version": int(context.scene_version),
            },
        )
        self._emit_feedback(message="generating symbolic plan")

    def _tick_plan(self) -> None:
        context = self.context
        assert context is not None
        operation = self._stage_op
        assert operation is not None
        state = self._poll_operation(operation)
        if state == "running":
            return
        self.clear_active_operation(context, operation)
        self._stage_op = None
        if state in ("cancelled", "timeout"):
            if context.cancelled:
                self._finalize(
                    TaskOutcomeStatus.CANCELLED,
                    "CANCELLED",
                    context.cancel_reason or "cancelled during planning",
                )
            elif _wall_deadline_exceeded(context):
                self._finalize(
                    TaskOutcomeStatus.TIMEOUT,
                    "DEADLINE_EXCEEDED",
                    "task wall-clock deadline exceeded during symbolic planning",
                )
            else:
                self._finalize(
                    TaskOutcomeStatus.TIMEOUT,
                    "REQUEST_TIMEOUT",
                    "symbolic planning timed out",
                )
            return
        outcome, error_code, error_message = self._extract_plan_outcome(operation)
        started = float(self._stage_op_info.get("started", time.monotonic()))
        elapsed = max(0.0, time.monotonic() - started)
        if outcome is not None:
            elapsed = max(elapsed, float(outcome.wall_s))
            context.add_timing("llm_planning_wall_s", elapsed)
            self._record_planner_outcome(context, outcome, stage="PLAN")
        if outcome is None:
            self._finalize(TaskOutcomeStatus.FAILED, error_code or "PLANNER_FAILED", error_message)
            return
        if outcome.cancelled or outcome.error_code == "CANCELLED":
            self._finalize(
                TaskOutcomeStatus.CANCELLED, "CANCELLED", outcome.error_message or "cancelled"
            )
            return
        if outcome.timed_out or outcome.error_code in ("REQUEST_TIMEOUT", "TIMEOUT"):
            self._finalize(
                TaskOutcomeStatus.TIMEOUT,
                outcome.error_code or "REQUEST_TIMEOUT",
                outcome.error_message or "symbolic planning timed out",
            )
            return
        if outcome.error_code:
            if self._retry_planning_error(
                "PLAN", outcome, outcome.error_code, outcome.error_message, elapsed
            ):
                return
            status = (
                TaskOutcomeStatus.SCENE_CHANGED
                if outcome.error_code == "SCENE_CHANGED"
                else TaskOutcomeStatus.FAILED
            )
            self._finalize(status, outcome.error_code, outcome.error_message)
            return
        if not outcome.success:
            self._finalize(
                TaskOutcomeStatus.FAILED,
                "PLANNING_FAILED",
                outcome.error_message or f"planning outcome {outcome.outcome}",
            )
            return
        status_out = str(outcome.outcome or "").upper()
        if status_out == "NEEDS_CLARIFICATION":
            question = self._clarification_question(outcome)
            self._finalize(
                TaskOutcomeStatus.NEEDS_CLARIFICATION,
                "",
                question or "instruction requires clarification",
                clarification=ClarificationModel(
                    question=question,
                    ambiguities=self._clarification_ambiguities(outcome),
                ),
            )
            return
        if status_out == "INFEASIBLE":
            self._finalize(
                TaskOutcomeStatus.INFEASIBLE,
                "",
                self._reasons_message(outcome) or "instruction infeasible",
            )
            return
        if status_out == "PERCEPTION_NEEDED":
            queries = self._planning_queries(outcome)
            attempts = int(context.extra.get("plan_perception_attempts", 0))
            max_obs = max(1, min(2, int(self.config.options.max_planning_attempts) - 1))
            if queries and attempts < max_obs:
                context.extra["plan_perception_attempts"] = attempts + 1
                if self._can_observe_then("PLAN", queries):
                    return
            self._finalize(
                TaskOutcomeStatus.PERCEPTION_NEEDED,
                "PERCEPTION_REQUIRED",
                "planner requires targeted perception that could not be satisfied"
                + (f": {', '.join(queries)}" if queries else ""),
            )
            return
        if status_out != "PLAN":
            self._finalize(
                TaskOutcomeStatus.FAILED,
                "PLANNING_FAILED",
                f"unexpected planning outcome {outcome.outcome!r}",
            )
            return
        # Independently validate the plan against the exact observed scene/state.
        validation_started = time.monotonic()
        validation = validate_plan_deterministic(
            self.resources,
            context,
            plan_public=dict(outcome.plan_public or {}),
            plan_json_raw=str(outcome.plan_json or ""),
            graph=context.scene_graph,
            holding_state=context.holding_state,
        )
        validation_elapsed = time.monotonic() - validation_started
        context.add_timing("plan_validation_wall_s", validation_elapsed)
        if not validation.valid or validation.plan_model is None:
            self.trace_event(
                context,
                "plan_rejected",
                outcome="INVALID_PLAN",
                validation_errors=validation.errors,
                details={
                    "planner_claimed_success": bool(outcome.success),
                    "repair_count": int(outcome.repair_count),
                },
            )
            first_code = str(validation.errors[0].get("code", "")) if validation.errors else ""
            first_message = (
                str(validation.errors[0].get("message", "")) if validation.errors else ""
            )
            if first_code == "GROUNDED_INFEASIBLE":
                self._finalize(
                    TaskOutcomeStatus.INFEASIBLE,
                    "INFEASIBLE",
                    first_message or "plan is deterministically infeasible in current scene",
                )
                return
            if first_code == "GROUNDED_NEEDS_CLARIFICATION":
                self._finalize(
                    TaskOutcomeStatus.NEEDS_CLARIFICATION,
                    "",
                    first_message or "instruction requires clarification",
                )
                return
            if first_code == "GROUNDED_PERCEPTION_NEEDED":
                self._finalize(
                    TaskOutcomeStatus.PERCEPTION_NEEDED,
                    "PERCEPTION_REQUIRED",
                    first_message or "perception required before planning",
                )
                return
            infeasible_codes = {
                "OBJECT_UNREACHABLE",
                "OBJECT_NOT_MANIPULABLE",
                "OBJECT_EXCEEDS_GRIPPER_OPENING",
                "INCOMPATIBLE_CONTAINER",
                "INSUFFICIENT_SUPPORT",
                "NO_PLACEMENT_FEASIBLE",
                "PROHIBITED_DESTINATION",
            }
            if first_code in infeasible_codes:
                self._finalize(
                    TaskOutcomeStatus.INFEASIBLE,
                    first_code,
                    first_message or f"plan infeasible: {first_code}",
                )
                return
            retries = int(context.extra.get("PLAN_validation_retries", 0))
            if retries < int(self.config.options.max_planning_attempts) - 1:
                context.extra["PLAN_validation_retries"] = retries + 1
                context.failure_code = "INVALID_PLAN"
                context.failure_message = (
                    validation.errors[0]["message"]
                    if validation.errors
                    else "invalid symbolic plan rejected deterministically"
                )
                self._plan_retry_after = time.monotonic() + max(
                    float(self.config.budgets.retry_backoff_s), 0.1
                )
                self._set_stage(TaskStage.PLANNING)
                if self._stage_op is None:
                    self._begin_plan()
                return
            message = (
                validation.errors[0]["message"]
                if validation.errors
                else "plan failed deterministic validation"
            )
            self._finalize(
                TaskOutcomeStatus.FAILED,
                "INVALID_PLAN",
                f"invalid plan rejected before execution: {message}",
            )
            return
        plan_model = validation.plan_model
        context.failure_code = ""
        context.failure_message = ""
        context.plan_model = plan_model
        context.plan_public = dict(outcome.plan_public or {})
        context.objective = str(
            plan_model.objective or (outcome.result_payload or {}).get("objective", "") or ""
        )[:400]
        context.goal_predicates = list(plan_model.goal_predicates)
        context.constraints = list(plan_model.constraints)
        context.initial_plan_steps = list(plan_model.steps)
        context.remaining_steps = list(plan_model.steps)
        context.step_base_index = 0
        context.extra["planned_steps"] = len(plan_model.steps)
        context.extra["plan_history"] = [
            {
                "kind": "initial",
                "plan": dict(outcome.plan_public or {}),
                "validation_report": validation.validation_report,
                "scene_version": int(context.scene_version),
                "reset_generation": int(context.reset_generation),
                "planner_trace_id": outcome.trace_id,
                "model_id": outcome.model_id,
                "repair_count": int(outcome.repair_count),
                "wall_s": round(float(outcome.wall_s), 4),
            }
        ]
        protected = protected_ids_from_context(context)
        context.initial_scene_snapshot = snapshot_scene_baseline(
            context.scene_graph, protected_ids=protected
        )
        context.initial_observation_id = str(context.observation_id)
        context.initial_scene_version = int(context.scene_version)
        self._plan_record = {
            "objective": context.objective,
            "steps": [step.model_dump(mode="json") for step in plan_model.steps],
            "goal_predicates": [g.model_dump(mode="json") for g in context.goal_predicates],
            "constraints": [c.model_dump(mode="json") for c in context.constraints],
            "scene_id": str(getattr(context.scene_graph, "scene_id", "")),
            "scene_version": int(context.scene_version),
            "reset_generation": int(context.reset_generation),
            "catalog_hash": self.resources.catalog.content_hash,
            "planner_public": dict(outcome.plan_public or {}),
            "validation_report": validation.validation_report,
        }
        self.trace_event(
            context,
            "symbolic_plan_validated",
            details={
                "step_count": len(plan_model.steps),
                "goal_count": len(context.goal_predicates),
                "constraint_count": len(context.constraints),
                "scene_version": int(context.scene_version),
                "repair_count": int(outcome.repair_count),
                "model_id": outcome.model_id,
                "validation_latency_s": round(validation_elapsed, 4),
            },
        )
        self._set_stage(TaskStage.BUILDING_BEHAVIOR_TREE)

    def _extract_plan_outcome(
        self, operation: BaseOperation
    ) -> tuple[PlanCallOutcome | None, str, str]:
        op_outcome = operation.outcome()
        if operation.token in self._invalid_tokens:
            return None, "CANCELLED", "late planner result invalidated"
        if op_outcome.error_code or op_outcome.error_message:
            return None, op_outcome.error_code, op_outcome.error_message
        value = op_outcome.value
        if not isinstance(value, PlanCallOutcome):
            return None, "PLANNER_FAILED", "planner call returned unexpected value"
        return value, "", ""

    def _record_planner_outcome(
        self, context: ExecutionContext, outcome: PlanCallOutcome, *, stage: str
    ) -> None:
        if outcome.model_id:
            context.provenance.setdefault("planner_models", [])
            if outcome.model_id not in context.provenance["planner_models"]:
                context.provenance["planner_models"].append(outcome.model_id)
            if outcome.model_id not in self._model_ids:
                self._model_ids.append(outcome.model_id)
        if outcome.trace_id:
            if outcome.trace_id not in self._planner_trace_ids:
                self._planner_trace_ids.append(outcome.trace_id)
        if outcome.llm_called:
            context.increment("llm_requests")
        if outcome.repair_count:
            context.planning_repair_count += int(outcome.repair_count)
            context.counts["planner_repair_attempts"] = int(
                context.counts.get("planner_repair_attempts", 0)
            ) + int(outcome.repair_count)
        repair_latency = 0.0
        if isinstance(outcome.timing, dict):
            try:
                repair_latency = float(outcome.timing.get("repair_latency_s", 0.0) or 0.0)
                validation_latency = float(outcome.timing.get("validation_latency_s", 0.0) or 0.0)
                context.add_timing("plan_validation_wall_s", validation_latency)
            except (TypeError, ValueError):
                pass
        if repair_latency > 0.0:
            context.add_timing("plan_repair_wall_s", repair_latency)
        self.trace_event(
            context,
            "planner_result",
            outcome=f"{stage}:{outcome.outcome}:{outcome.error_code}",
            details={
                "stage": stage,
                "success": outcome.success,
                "outcome": outcome.outcome,
                "error_code": outcome.error_code,
                "repair_count": int(outcome.repair_count),
                "llm_called": bool(outcome.llm_called),
                "model_id": outcome.model_id,
                "trace_id": outcome.trace_id,
                "wall_s": round(float(outcome.wall_s), 4),
            },
        )

    def _retry_planning_error(
        self,
        stage: str,
        outcome: PlanCallOutcome | None,
        error_code: str,
        error_message: str,
        elapsed: float,
    ) -> bool:
        context = self.context
        assert context is not None
        _ = (outcome, elapsed)
        code = str(error_code or "").upper()
        if code in (
            "STALE_SCENE",
            "SCENE_CHANGED",
            "SCENE_NOT_USABLE",
            "SCENE_NOT_LIVE",
            "SCENE_VERSION_MISMATCH",
            "SCENE_REFERENCE_MISMATCH",
        ):
            attempts = int(context.extra.get(f"{stage}_planning_retries", 0))
            if (
                attempts < int(self.config.options.max_planning_attempts) - 1
                and context.budget.remaining("scene_refresh_requests") > 0
            ):
                context.extra[f"{stage}_planning_retries"] = attempts + 1
                context.warnings.append(
                    f"planner {stage} rejected by scene guard ({code}); refreshing scene and retrying"
                )
                if self._can_observe_then("PLAN", ()):
                    return True
        return False

    def _can_observe_then(self, next_stage: str, queries: tuple[str, ...]) -> bool:
        context = self.context
        assert context is not None
        if context.budget.remaining("scene_refresh_requests") <= 0:
            return False
        if not context.budget.consume(
            "scene_refresh_requests", action=f"{next_stage.lower()}_observation"
        ):
            return False
        context.scene_refresh_attempts += 1
        query_list = tuple(str(q) for q in queries if str(q).strip())
        mode = "TARGETED" if query_list else "INVENTORY"
        timeout_s = min(
            float(self.config.budgets.scene_refresh_timeout_s),
            max(5.0, context.budget.remaining_wall_s() - 1.0),
        )
        self._set_stage(TaskStage.OBSERVING)
        self._stage_op_kind = "observe"
        self._observe_then = str(next_stage or "PLAN")
        self._stage_op = self.start_scene_update(
            context,
            mode=mode,
            queries=query_list,
            reason=(
                f"executive_{self._observe_then.lower()}_observation_attempt_"
                f"{context.scene_refresh_attempts}"
            ),
            timeout_s=timeout_s,
        )
        self._stage_op_info = {"mode": mode, "queries": query_list}
        self.register_active_operation(context, self._stage_op)
        self.trace_event(
            context,
            "scene_observation_requested",
            details={
                "mode": mode,
                "queries": list(query_list),
                "purpose": self._observe_then,
                "attempt": context.scene_refresh_attempts,
            },
        )
        return True

    def _start_followup_observe(self, next_stage: str, queries: tuple[str, ...]) -> bool:
        return self._can_observe_then(next_stage, queries)

    def _tick_observe(self) -> None:
        context = self.context
        assert context is not None
        operation = self._stage_op
        assert operation is not None
        state = self._poll_operation(operation)
        if state == "running":
            return
        self.clear_active_operation(context, operation)
        self._stage_op = None
        mode = str(self._stage_op_info.get("mode", "INVENTORY"))
        queries = tuple(self._stage_op_info.get("queries", ()))
        if state in ("cancelled", "timeout"):
            if context.cancelled:
                self._finalize(
                    TaskOutcomeStatus.CANCELLED,
                    "CANCELLED",
                    context.cancel_reason or "cancelled during observation",
                )
            elif _wall_deadline_exceeded(context):
                self._finalize(
                    TaskOutcomeStatus.TIMEOUT,
                    "DEADLINE_EXCEEDED",
                    "task wall-clock deadline exceeded during scene observation",
                )
            else:
                self._finalize(
                    TaskOutcomeStatus.TIMEOUT,
                    "TIMEOUT",
                    "scene observation timed out",
                )
            return
        ok, code, message = self.finish_scene_operation(
            context,
            operation,
            mode=mode,
            queries=queries,
            source="executive_observation",
            adopt=True,
        )
        if not ok:
            if code in ("CANCELLED",):
                self._finalize(TaskOutcomeStatus.CANCELLED, "CANCELLED", message)
                return
            if code == "RESET_INVALIDATED":
                self._finalize(TaskOutcomeStatus.SCENE_CHANGED, code, message)
                return
            self._finalize(
                TaskOutcomeStatus.PERCEPTION_NEEDED,
                code or "PERCEPTION_FAILED",
                f"targeted observation failed: {message}",
            )
            return
        self._begin_plan()

    def _reasons_message(self, outcome: PlanCallOutcome) -> str:
        payload = outcome.result_payload or {}
        reasons = payload.get("reasons") or []
        if isinstance(reasons, list) and reasons:
            return "; ".join(str(item) for item in reasons[:4])[:400]
        if outcome.error_message:
            return str(outcome.error_message)[:400]
        return str(outcome.outcome or "infeasible")

    def _clarification_question(self, outcome: PlanCallOutcome) -> str:
        clar = outcome.clarification or {}
        question = str(clar.get("question", "") or "").strip()
        if question:
            return question[:400]
        payload = outcome.result_payload or {}
        ambiguities = clar.get("ambiguities") or payload.get("ambiguities") or []
        if isinstance(ambiguities, list):
            for item in ambiguities:
                if isinstance(item, dict) and str(item.get("question", "")).strip():
                    return str(item["question"])[:400]
        return ""

    def _clarification_ambiguities(self, outcome: PlanCallOutcome) -> list[Any]:
        clar = outcome.clarification or {}
        raw = clar.get("ambiguities") or (outcome.result_payload or {}).get("ambiguities") or []
        parsed = []
        if isinstance(raw, list):
            from embodied_task_planning.schemas import AmbiguityModel

            for item in raw:
                try:
                    parsed.append(AmbiguityModel.model_validate(item))
                except Exception:  # noqa: BLE001
                    continue
        return parsed

    def _planning_queries(self, outcome: PlanCallOutcome) -> tuple[str, ...]:
        queries: list[str] = []
        for q in outcome.queries or ():
            text = str(q).strip()
            if text and text not in queries:
                queries.append(text)
        payload = outcome.result_payload or {}
        for q in payload.get("perception_queries") or []:
            text = str(q).strip()
            if text and text not in queries:
                queries.append(text)
        return tuple(queries[:12])

    # -------------------------------------------------------- behavior tree
    def _build_tree(self) -> None:
        context = self.context
        assert context is not None
        started = time.monotonic()
        if not context.remaining_steps:
            # Empty plan cannot reach execution due validation, but keep explicit.
            self._finalize(
                TaskOutcomeStatus.FAILED,
                "EMPTY_PLAN",
                "validated plan has no executable steps",
            )
            return
        base = int(context.step_base_index)
        if "pending_pairs" in context.extra and context.extra["pending_pairs"]:
            pending = list(context.extra["pending_pairs"])
        else:
            pending = [(base + i, step) for i, step in enumerate(context.remaining_steps)]
        tree, plan_sequence = build_task_tree(
            context=context,
            config=self.config,
            runtime=self,
            pending_steps=pending,
        )
        # Ensure every node is initialized for snapshot/reference.
        try:
            tree.setup()
        except Exception:  # noqa: BLE001
            pass
        elapsed = time.monotonic() - started
        self._tree = tree
        self._plan_sequence = plan_sequence
        self._tree_status = None
        context.bt_build_count += 1
        context.bt_build_total_s += elapsed
        context.add_timing("bt_construction_wall_s", elapsed)
        context.extra["pending_pairs"] = []
        self._set_stage(TaskStage.EXECUTING)
        self.record_snapshot(context, f"10_tree_built_{context.bt_build_count}")
        self.trace_event(
            context,
            "behavior_tree_built",
            bt_status=str(tree.status),
            details={
                "pending_steps": [
                    {"step_index": idx, "skill": str(step.skill)} for idx, step in pending
                ],
                "build_wall_s": round(elapsed, 4),
                "tree_build_count": context.bt_build_count,
            },
        )
        self._emit_feedback(
            stage=TaskStage.EXECUTING,
            message=f"executing plan with {len(pending)} step(s)",
        )

    def _tick_tree(self) -> None:
        context = self.context
        assert context is not None
        runtime_engine = self.recovery_engine
        _ = runtime_engine
        assert self._tree is not None
        self.update_clock(context)
        if self._awaiting_cleanup:
            self._continue_cleanup_and_finalize()
            return
        if self._tree_status is not None:
            self._handle_tree_terminal(self._tree_status)
            return
        started = time.monotonic()
        try:
            for _node in self._tree.tick():
                pass
            status = self._tree.status
        except Exception as exc:  # noqa: BLE001
            self.set_failure(
                context,
                code="INTERNAL_ERROR",
                message=f"behavior tree tick error: {type(exc).__name__}: {exc}",
            )
            status = py_trees.common.Status.FAILURE
        elapsed = time.monotonic() - started
        context.bt_tick_count += 1
        context.bt_tick_total_s += elapsed
        context.add_timing("bt_tick_processing_wall_s", elapsed)
        if context.bt_tick_count > int(self.config.budgets.max_bt_ticks):
            self.set_failure(
                context,
                code="DEADLINE_EXCEEDED",
                message="maximum behavior-tree tick budget exceeded",
            )
            status = py_trees.common.Status.FAILURE
        if status == py_trees.common.Status.RUNNING:
            context.failure_code = (
                context.failure_code if context.cancelled else context.failure_code
            )
            self._emit_feedback(
                stage=TaskStage.RECOVERING
                if context.extra.get("active_recovery_action")
                else TaskStage.EXECUTING
            )
            return
        self._tree_status = status
        self.trace_event(
            context,
            "behavior_tree_terminal",
            bt_status=str(status),
            details={
                "tree_status": str(status),
                "completed_steps": len(context.completed_step_indices),
                "plan_rebuild_requested": bool(context.plan_rebuild_requested),
                "failure_code": context.failure_code,
            },
        )
        self._handle_tree_terminal(status)

    def _handle_tree_terminal(self, status: Any) -> None:
        context = self.context
        assert context is not None
        if self._cancel_requested and not context.cancelled:
            self._apply_cancel_request_if_any()
        # Symbolic replan rebuilds the tree without resetting global budgets.
        if context.plan_rebuild_requested and not context.cancelled:
            context.plan_rebuild_requested = False
            context.failure_code = ""
            context.failure_message = ""
            context.failure_step_index = None
            self._tree = None
            self._tree_status = None
            context.extra["next_step_base"] = getattr(context, "step_base_index", 0)
            base = int(context.extra.get("next_step_base", 0))
            context.extra["pending_pairs"] = [
                (base + i, step) for i, step in enumerate(context.remaining_steps)
            ]
            self._set_stage(TaskStage.BUILDING_BEHAVIOR_TREE)
            self._emit_feedback(
                stage=TaskStage.BUILDING_BEHAVIOR_TREE,
                message="rebuilt behavior tree for repaired remaining plan",
            )
            self.trace_event(
                context,
                "behavior_tree_rebuild_requested",
                details={
                    "remaining_steps": [str(step.skill) for step in context.remaining_steps],
                    "reason": context.plan_rebuild_reason,
                },
            )
            return
        override = context.extra.get("task_outcome_override")
        if isinstance(override, dict):
            status_name = str(override.get("status", "FAILED")).upper()
            try:
                status_enum = TaskOutcomeStatus(status_name)
            except ValueError:
                status_enum = TaskOutcomeStatus.FAILED
            question = str(override.get("question", "") or "")
            self._finalize(
                status_enum,
                str(override.get("error_code", "") or ""),
                str(override.get("message", "") or question or status_name),
                clarification=(
                    ClarificationModel(question=question)
                    if status_enum is TaskOutcomeStatus.NEEDS_CLARIFICATION
                    else ClarificationModel()
                ),
            )
            return
        if context.cancelled:
            self._begin_or_continue_cleanup(
                TaskOutcomeStatus.CANCELLED,
                "CANCELLED",
                context.cancel_reason or "cancelled by client",
            )
            return
        if status == py_trees.common.Status.SUCCESS and not context.failure_code:
            self._begin_final_verification()
            return
        # Failure path: wait for cancelled/dangling operations before finalizing.
        failure_code = context.failure_code or "EXECUTION_FAILED"
        message = context.failure_message or f"execution failed ({failure_code})"
        if failure_code == "ESTOPPED" or context.safety_state.estop_engaged:
            outcome_status = TaskOutcomeStatus.ESTOPPED
        elif failure_code == "DEADLINE_EXCEEDED" or failure_code == "TIMEOUT":
            outcome_status = TaskOutcomeStatus.TIMEOUT
        elif failure_code == "CANCELLED":
            outcome_status = TaskOutcomeStatus.CANCELLED
        elif failure_code == "SCENE_CHANGED":
            outcome_status = TaskOutcomeStatus.SCENE_CHANGED
        else:
            outcome_status = TaskOutcomeStatus.FAILED
        self._begin_or_continue_cleanup(outcome_status, failure_code, message)

    def _begin_or_continue_cleanup(
        self, final_status: TaskOutcomeStatus, error_code: str, message: str
    ) -> None:
        self._pending_final = (final_status, error_code, message)
        self._cleanup_started = time.monotonic()
        self._awaiting_cleanup = True
        self._continue_cleanup_and_finalize()

    def _continue_cleanup_and_finalize(self) -> None:
        context = self.context
        assert context is not None
        now = time.monotonic()
        timeout = float(self.config.budgets.action_cancel_timeout_s)
        pending = [op for op in list(self._active_ops.values()) if not op.done]
        for op in pending:
            if not op.cancel_requested:
                op.cancel("task terminating")
        still_running = [op for op in pending if not op.poll(now)]
        if still_running:
            started = self._cleanup_started or now
            if now - started < timeout + 0.5:
                self.update_clock(context)
                return
            for op in still_running:
                self.discard_late_result(context, op)
                context.cancel_metrics["cancel_timeout_expired"] = True
        # Any operations that completed after cancellation are discarded.
        for token, op in list(self._active_ops.items()):
            if op.done:
                self._record_cancel_outcome(op)
                if op.cancel_requested or token in self._invalid_tokens or context.cancelled:
                    self.discard_late_result(context, op)
                self._active_ops.pop(token, None)
        context.extra["active_operation_token"] = ""
        final_status, error_code, message = self._pending_final
        self._awaiting_cleanup = False
        self._finalize(final_status, error_code, message)

    # ------------------------------------------------------- skill runtime
    def start_skill(
        self, context: ExecutionContext, *, step: Any, step_index: int
    ) -> tuple[BaseOperation, dict[str, Any]]:
        context.current_skill = str(step.skill)
        self.trace_event(
            context,
            "skill_dispatch_requested",
            skill=str(step.skill),
            details={"step_index": int(step_index)},
        )
        dispatch_margin = min(2.0, max(0.05, 0.1 * context.budget.task_wall_timeout_s))
        if context.budget.remaining_wall_s() <= dispatch_margin:
            self.set_failure(
                context,
                code="DEADLINE_EXCEEDED",
                message="insufficient task wall budget to dispatch skill",
                step_index=step_index,
            )
            return (
                CompletedOperation(
                    SkillCallOutcome(
                        success=False,
                        skill_name=str(step.skill),
                        outcome="TIMEOUT",
                        message="insufficient task wall budget to dispatch skill",
                        holding_state=dict(context.holding_state),
                    )
                ),
                {"error": "deadline"},
            )
        params = step.parameters.model_dump(mode="json")
        skill_name = str(step.skill)
        if (
            skill_name == "pick"
            and not bool(self.config.options.held_grasp_visual_verification)
            and "visual_verification" not in params
        ):
            # CPU-only execution relies on proprioceptive grasp verification and
            # fresh post-placement/final observations instead of a long held-grasp
            # visual check; the skill still enforces its full holding safety.
            params["visual_verification"] = False
        holding_active = holdings_active(context.holding_state)
        if holding_active and context.last_skill_scene_version > 0:
            expected_version = int(min(context.scene_version, context.last_skill_scene_version))
        else:
            expected_version = int(context.scene_version)
        candidate_index = -1
        if skill_name in ("grasp", "pick"):
            candidate_index = int(context.candidate_override.get(step_index, -1))
        target_id = ""
        reference_id = ""
        placement_relation = ""
        if skill_name in ("grasp", "pick", "push"):
            target_id = str(params.get("target_object_id", "") or "")
        elif skill_name in ("place", "stack", "release"):
            target_id = str(context.holding_state.get("object_id", "") or "")
        if skill_name == "stack":
            reference_id = str(params.get("support_object_id", "") or "")
        if skill_name == "place":
            destination = params.get("destination") or {}
            if isinstance(destination, dict):
                placement_relation = str(destination.get("kind", "") or "")
                for key in (
                    "container_object_id",
                    "region_object_id",
                    "support_object_id",
                    "reference_object_id",
                ):
                    if destination.get(key):
                        reference_id = str(destination[key])
                        break
                if placement_relation == "relative_object":
                    placement_relation = str(destination.get("relation", "") or "")
                elif placement_relation == "container":
                    placement_relation = "inside"
                elif placement_relation == "support_object":
                    placement_relation = "on_top_of"
        timeout_s = min(
            float(self.config.options.max_skill_timeout_s),
            max(1.0, context.budget.remaining_wall_s() - 0.5),
        )
        request = SkillCallRequest(
            step_index=int(step_index),
            skill_name=skill_name,
            parameters=dict(params),
            target_object_id=target_id,
            reference_object_id=reference_id,
            placement_relation=placement_relation,
            expected_scene_version=expected_version,
            expected_reset_generation=int(context.reset_generation),
            require_reset_generation=True,
            timeout_s=timeout_s,
            grasp_candidate_index=candidate_index,
            allow_scene_refresh=False,
            request_id=f"{context.task_id}-step{step_index}-{uuid.uuid4().hex[:6]}",
        )
        operation = self.skill.start_skill(request, timeout_s=timeout_s)
        context.increment("skill_dispatches")
        mode = "alternative_grasp" if candidate_index >= 0 else "initial"
        info = {
            "skill": skill_name,
            "parameters": params,
            "expected_scene_version": expected_version,
            "expected_reset_generation": int(context.reset_generation),
            "grasp_candidate_index": candidate_index,
            "timeout_s": timeout_s,
            "action_id": operation.action_id,
            "mode": mode,
        }
        context.extra.setdefault("dispatch_candidate_index", {})[str(step_index)] = candidate_index
        context.extra["active_action_id"] = operation.action_id
        return operation, info

    def finish_skill_operation(
        self, context: ExecutionContext, operation: BaseOperation, *, step: Any, step_index: int
    ) -> tuple[SkillCallOutcome | None, str, str]:
        op_outcome = operation.outcome()
        if operation.token in self._invalid_tokens:
            return None, "CANCELLED", "late skill result invalidated"
        if op_outcome.cancelled:
            context.cancel_metrics["active_action_cancel_result_s"] = (
                op_outcome.cancel_result_s
                if op_outcome.cancel_result_s is not None
                else context.cancel_metrics.get("active_action_cancel_result_s")
            )
            if op_outcome.cancel_ack_s is not None:
                context.cancel_metrics["active_action_cancel_ack_s"] = round(
                    float(op_outcome.cancel_ack_s), 4
                )
            return None, "CANCELLED", op_outcome.error_message or "skill action cancelled"
        if op_outcome.timed_out:
            return None, "TIMEOUT", op_outcome.error_message or "skill action timed out"
        if op_outcome.error_code or op_outcome.error_message:
            return None, op_outcome.error_code or "EXECUTION_FAILED", op_outcome.error_message
        value = op_outcome.value
        if not isinstance(value, SkillCallOutcome):
            return None, "EXECUTION_FAILED", "skill action returned unexpected result"
        skill_name = value.skill_name or str(step.skill)
        context.add_timing("skill_execution_wall_s", value.wall_s)
        context.add_timing(f"skill_{skill_name}_wall_s", value.wall_s)
        for key, number in (value.stage_timings or {}).items():
            try:
                context.add_timing(f"skill_stage_{key}_wall_s", float(number))
            except (TypeError, ValueError):
                continue
        ok_hold, _holding, hold_error = reconcile_holding_state(
            context,
            dict(value.holding_state or {}),
            source=f"skill:{skill_name}",
            reset_generation=(
                int(value.reset_generation)
                if context.extra.get("scene_initialized") and int(value.reset_generation) > 0
                else None
            ),
        )
        if not ok_hold:
            return None, "HOLDING_STATE_MISMATCH", hold_error
        if (
            context.extra.get("scene_initialized")
            and int(value.reset_generation) > 0
            and int(value.reset_generation) != int(context.reset_generation)
        ):
            return (
                None,
                "RESET_INVALIDATED",
                f"skill reset generation {value.reset_generation} != task "
                f"{context.reset_generation}",
            )
        if int(value.scene_version) > 0:
            context.last_skill_scene_version = int(value.scene_version)
        if value.final_observation_id:
            context.extra["last_skill_final_observation_id"] = value.final_observation_id
        if op_outcome.cancel_ack_s is not None:
            context.cancel_metrics["active_action_cancel_ack_s"] = round(
                float(op_outcome.cancel_ack_s), 4
            )
        if op_outcome.cancel_result_s is not None:
            context.cancel_metrics["active_action_cancel_result_s"] = round(
                float(op_outcome.cancel_result_s), 4
            )
        record = context.step_record(step_index)
        record.holding_state_after = dict(context.holding_state)
        candidate_used = int(
            context.extra.get("dispatch_candidate_index", {}).get(str(step_index), -1)
        )
        selected_index = None
        details = dict(value.details or {})
        if "selected_candidate_index" in details:
            try:
                selected_index = int(details["selected_candidate_index"])
            except (TypeError, ValueError):
                selected_index = None
        elif candidate_used >= 0:
            selected_index = candidate_used
        elif value.success and str(step.skill) in ("grasp", "pick"):
            selected_index = 0
        record.attempts.append(
            StepAttemptModel(
                attempt=len(record.attempts) + 1,
                kind="alternative_grasp" if candidate_used >= 0 else "initial",
                skill_outcome=str(value.outcome),
                success=bool(value.success),
                message=str(value.message)[:400],
                grasp_candidate_index=int(candidate_used),
                scene_version=int(value.scene_version),
                reset_generation=int(value.reset_generation),
                wall_s=float(value.wall_s),
                details={
                    "selected_candidate_index": selected_index,
                    "selected_candidate_id": str(details.get("selected_candidate_id", "") or ""),
                    "verification_mode": str(details.get("verification_mode", "") or ""),
                    "action_id": value.action_id or operation.action_id,
                    "cancel_ack_s": op_outcome.cancel_ack_s,
                    "cancel_result_s": op_outcome.cancel_result_s,
                },
            )
        )
        if str(step.skill) in ("grasp", "pick"):
            candidate_for_record = selected_index if selected_index is not None else candidate_used
            context.attempted_grasps.append(
                AttemptedGraspModel(
                    step_index=int(step_index),
                    object_id=str(getattr(step.parameters, "target_object_id", "") or ""),
                    candidate_index=int(candidate_for_record),
                    candidate_id=str(details.get("selected_candidate_id", "") or ""),
                    outcome=str(value.outcome),
                    detail=str(value.message)[:200],
                )
            )
        context.last_skill_outcome = value
        self._emit_feedback()
        return (
            value,
            "" if value.success else str(value.outcome),
            str(value.message),
        )

    def precondition_errors(
        self, context: ExecutionContext, step: Any, step_index: int
    ) -> list[dict[str, Any]]:
        errors: list[dict[str, Any]] = []
        info, _snapshot, error = parse_holding_payload(context.holding_state)
        if error:
            return [
                {
                    "code": "HOLDING_STATE_UNCERTAIN",
                    "message": f"holding state invalid: {error}",
                    "step_index": step_index,
                    "object_id": "",
                }
            ]
        from embodied_task_planning.symbolic_state import HoldingKind

        skill = str(getattr(step, "skill", ""))
        if skill in ("grasp", "pick", "push"):
            if info.kind is HoldingKind.UNCERTAIN or info.kind is HoldingKind.UNKNOWN:
                errors.append(
                    {
                        "code": "HOLDING_STATE_UNCERTAIN",
                        "message": f"{skill} blocked by uncertain holding state "
                        f"({info.state_label})",
                        "step_index": step_index,
                        "object_id": "",
                    }
                )
            elif info.kind is not HoldingKind.EMPTY:
                errors.append(
                    {
                        "code": "GRIPPER_NOT_EMPTY",
                        "message": f"{skill} requires an empty gripper; holding "
                        f"{info.state_label} {info.object_id}",
                        "step_index": step_index,
                        "object_id": info.object_id,
                    }
                )
        elif skill in ("place", "stack", "release"):
            if info.kind is HoldingKind.UNCERTAIN or info.kind is HoldingKind.UNKNOWN:
                errors.append(
                    {
                        "code": "HOLDING_STATE_UNCERTAIN",
                        "message": f"{skill} blocked by uncertain holding state "
                        f"({info.state_label})",
                        "step_index": step_index,
                        "object_id": info.object_id,
                    }
                )
            elif info.kind is not HoldingKind.HOLDING:
                errors.append(
                    {
                        "code": "NOT_HOLDING",
                        "message": f"{skill} requires a held object; state is {info.state_label}",
                        "step_index": step_index,
                        "object_id": "",
                    }
                )
        elif skill in ("move_home", "move_to_perception_pose", "retreat", "reach"):
            if info.kind is HoldingKind.UNCERTAIN or info.kind is HoldingKind.UNKNOWN:
                errors.append(
                    {
                        "code": "HOLDING_STATE_UNCERTAIN",
                        "message": f"{skill} blocked by uncertain holding state "
                        f"({info.state_label})",
                        "step_index": step_index,
                        "object_id": info.object_id,
                    }
                )
        # If a usable scene is available, also validate geometry/catalog bindings now.
        usable, _code, _message = self.scene_usability(context)
        if usable and context.scene_graph is not None:
            scene_errors = validate_step_runtime(
                self.resources,
                context,
                step=step,
                step_index=step_index,
                graph=context.scene_graph,
                holding_state=context.holding_state,
            )
            seen = {(e.get("code"), e.get("object_id")) for e in errors}
            for item in scene_errors:
                if (item.get("code"), item.get("object_id")) in seen:
                    continue
                errors.append(item)
        return errors

    def validate_step(
        self, context: ExecutionContext, step: Any, step_index: int
    ) -> tuple[list[dict[str, Any]], Any]:
        if context.scene_graph is None:
            return (
                [
                    {
                        "code": "SCENE_NOT_USABLE",
                        "message": "no scene graph available for step validation",
                        "step_index": step_index,
                        "object_id": "",
                    }
                ],
                None,
            )
        errors = validate_step_runtime(
            self.resources,
            context,
            step=step,
            step_index=step_index,
            graph=context.scene_graph,
            holding_state=context.holding_state,
        )
        # Protected-object drift check against the planning baseline.
        tolerance = float(self.config.verification.protected_object_displacement_tolerance_m)
        for protected_id in protected_ids_from_context(context):
            baseline = (context.initial_scene_snapshot.get("objects") or {}).get(protected_id)
            node = context.scene_graph.object_by_id(protected_id)
            if baseline is None or node is None:
                continue
            flags = {str(v).lower() for v in getattr(node, "flags", [])}
            if "composite_carried_over_observation" in flags:
                continue
            displacement = math.dist(
                [float(v) for v in node.position_m],
                [float(v) for v in baseline.get("position_m", node.position_m)],
            )
            if displacement > tolerance:
                errors.append(
                    {
                        "code": "CONSTRAINT_VIOLATED",
                        "message": f"protected object {protected_id} moved {displacement:.4f} m "
                        f"exceeding {tolerance:.3f} m",
                        "step_index": step_index,
                        "object_id": protected_id,
                    }
                )
        try:
            info, held_snapshot, _err = parse_holding_payload(context.holding_state)
            symbolic = SymbolicState.from_graph(
                context.scene_graph,
                info,
                held_snapshot,
                self.resources.planning_config,
            )
        except Exception:  # noqa: BLE001
            symbolic = None
        return errors, symbolic

    def prepare_step_snapshot(self, context: ExecutionContext, step: Any, step_index: int) -> None:
        record = context.step_record(step_index)
        record.step_index = int(step_index)
        record.skill = str(step.skill)
        record.parameters = step.parameters.model_dump(mode="json")
        record.scene_version_before = int(context.scene_version)
        record.scene_version_after = int(context.scene_version)
        record.reset_generation = int(context.reset_generation)
        record.holding_state_before = dict(context.holding_state)
        context.current_step_index = int(step_index)
        context.current_skill = str(step.skill)
        context.extra.setdefault("step_observation_before", {})[str(step_index)] = str(
            context.observation_id
        )
        context.extra.setdefault("step_started_wall", {})[str(step_index)] = time.monotonic()
        context.extra.setdefault("step_positions_before", {})[str(step_index)] = {
            node.object_id: [float(v) for v in node.position_m]
            for node in (context.scene_graph.objects if context.scene_graph else [])
        }
        self._emit_feedback(stage=TaskStage.EXECUTING)
        self.record_snapshot(context, f"20_step_{step_index}_{step.skill}_started")

    def verify_postcondition(
        self,
        context: ExecutionContext,
        *,
        step: Any,
        step_index: int,
        operation: BaseOperation | None = None,
    ) -> tuple[dict[str, Any], bool, str, str]:
        _ = operation
        outcome = context.last_skill_outcome
        result = verify_step_postcondition(
            context,
            step=step,
            step_index=step_index,
            skill_outcome=outcome,
            graph=context.scene_graph,
            closed_loop_verification=bool(context.options.closed_loop_verification),
            config=self.config,
        )
        status = str(result.get("status", "UNCERTAIN"))
        if status in ("VERIFIED", "SKIPPED_UNVERIFIED"):
            return result, True, "", ""
        skill = str(getattr(step, "skill", ""))
        if skill == "pick":
            code = "GRASP_SLIP" if status == "FAILED" else "VERIFICATION_INCONCLUSIVE"
        elif skill in ("place", "stack"):
            code = "PLACE_UNSTABLE" if status == "FAILED" else "VERIFICATION_INCONCLUSIVE"
        elif skill == "push":
            code = "PUSH_UNSATISFIED" if status == "FAILED" else "VERIFICATION_INCONCLUSIVE"
        else:
            code = "VERIFICATION_INCONCLUSIVE"
        message = str(result.get("message", "postcondition verification failed"))
        return result, False, code, message

    def finalize_step(
        self, context: ExecutionContext, step: Any, step_index: int, *, success: bool
    ) -> None:
        record = context.step_record(step_index)
        record.completed = bool(success)
        record.failed = not bool(success)
        record.final_outcome = "COMPLETED" if success else str(context.failure_code or "FAILED")
        record.scene_version_after = int(context.scene_version)
        record.reset_generation = int(context.reset_generation)
        record.holding_state_after = dict(context.holding_state)
        started = (context.extra.get("step_started_wall") or {}).get(str(step_index))
        if started is not None:
            record.wall_s = max(0.0, time.monotonic() - float(started))
        record.postcondition_status = str(
            context.last_postcondition.get("status", "")
            if context.last_postcondition
            else record.postcondition_status
        )
        record.postcondition_details = dict(
            context.last_postcondition or record.postcondition_details or {}
        )
        if success:
            if step_index not in context.completed_step_indices:
                context.completed_step_indices.append(int(step_index))
            # Remove this pending step from remaining plan.
            try:
                for index, pending in enumerate(context.remaining_steps):
                    if pending == step:
                        context.remaining_steps.pop(index)
                        break
            except ValueError:
                pass
            context.expected_symbolic_state["completed_steps"] = list(
                context.completed_step_indices
            )
            context.expected_symbolic_state["last_completed_skill"] = str(step.skill)
            context.observed_state["scene_version_after"] = int(context.scene_version)
            context.observed_state["holding_state_after"] = dict(context.holding_state)
            self.recovery_engine.mark_step_success(context, step_index)
            context.failure_code = ""
            context.failure_message = ""
            context.failure_step_index = None
            context.extra.pop("skill_succeeded_step", None)
            context.extra.pop("postcondition_failed_step", None)
            context.counts["completed_steps"] = len(context.completed_step_indices)
            self.trace_event(
                context,
                "step_completed",
                outcome="SUCCESS",
                skill=str(step.skill),
                details={
                    "step_index": int(step_index),
                    "wall_s": round(record.wall_s, 4),
                    "scene_version": int(context.scene_version),
                    "holding_state": context.holding_state.get("state", "UNKNOWN"),
                    "postcondition": record.postcondition_status,
                },
            )
            self.record_snapshot(context, f"30_step_{step_index}_{step.skill}_completed")
        else:
            if step_index not in context.failed_step_indices:
                context.failed_step_indices.append(int(step_index))
        context.current_skill = ""
        context.extra.pop("active_recovery_action", None)
        self._emit_feedback(stage=TaskStage.EXECUTING)

    # ------------------------------------------------------- symbolic replan
    def start_symbolic_replan(
        self,
        context: ExecutionContext,
        *,
        step_index: int,
        failure_code: str,
        failure_message: str,
    ) -> BaseOperation:
        self.sync_latest_scene(context, source="scene_topic_cache")
        usable, code, message = self.scene_usability(context)
        if not usable or context.scene_graph is None:
            return CompletedOperation(
                PlanCallOutcome(
                    success=False,
                    mode="REPAIR",
                    outcome="PLANNING_FAILED",
                    error_code=code or "SCENE_NOT_USABLE",
                    error_message=message or "no usable scene for symbolic replanning",
                )
            )
        context.increment("planner_requests")
        context.increment("symbolic_replan_requests")
        timeout_s = min(
            float(self.config.budgets.planning_timeout_s),
            max(2.0, context.budget.remaining_wall_s() - 1.0),
        )
        previous_plan = remaining_plan_json(
            context, context.remaining_steps, graph=context.scene_graph
        )
        failure_context = replan_failure_context(
            context,
            failure_code=failure_code,
            failure_message=failure_message,
            step_index=step_index,
        )
        request = PlannerCallRequest(
            mode="REPAIR",
            instruction=context.instruction,
            scene_graph_json=context.scene_graph.canonical_json(compact=True),
            holding_state_json=_json_dumps(context.holding_state),
            previous_plan_json=previous_plan,
            failure_context=failure_context,
            request_id=f"{context.task_id}-replan-{uuid.uuid4().hex[:6]}",
            expected_scene_version=int(context.scene_version),
            expected_reset_generation=int(context.reset_generation),
            require_reset_generation=True,
            allow_clarification_request=context.options.allow_clarification_request,
            timeout_s=timeout_s,
        )
        started = time.monotonic()
        operation = self.planner.start(request, timeout_s=timeout_s)
        context.extra["replan_request_info"] = {
            "started": started,
            "timeout_s": timeout_s,
            "failure_code": failure_code,
            "step_index": step_index,
        }
        self.trace_event(
            context,
            "symbolic_replan_requested",
            recovery_action="SYMBOLIC_REPLAN",
            details={
                "step_index": int(step_index),
                "failure_code": failure_code,
                "scene_version": int(context.scene_version),
                "holding_state": context.holding_state.get("state", "UNKNOWN"),
                "previous_plan_steps": len(context.remaining_steps),
            },
        )
        return operation

    def finish_symbolic_replan(
        self, context: ExecutionContext, operation: BaseOperation
    ) -> tuple[PlanCallOutcome | None, bool, str, str]:
        op_outcome = operation.outcome()
        if operation.token in self._invalid_tokens:
            return None, False, "CANCELLED", "late replan result invalidated"
        if op_outcome.cancelled:
            return None, False, "CANCELLED", "symbolic replan cancelled"
        if op_outcome.timed_out:
            return None, False, "TIMEOUT", "symbolic replan timed out"
        if op_outcome.error_code or op_outcome.error_message:
            return (
                None,
                False,
                op_outcome.error_code or "PLANNER_FAILED",
                op_outcome.error_message or "symbolic replan failed",
            )
        value = op_outcome.value
        if not isinstance(value, PlanCallOutcome):
            return None, False, "PLANNER_FAILED", "symbolic replan returned unexpected value"
        started = float(
            (context.extra.get("replan_request_info") or {}).get("started", time.monotonic())
        )
        elapsed = max(0.0, time.monotonic() - started, float(value.wall_s))
        context.add_timing("symbolic_replan_wall_s", elapsed)
        context.add_timing("llm_planning_wall_s", elapsed)
        self._record_planner_outcome(context, value, stage="REPAIR")
        if value.cancelled or value.error_code == "CANCELLED":
            return value, False, "CANCELLED", value.error_message or "symbolic replan cancelled"
        if value.timed_out or value.error_code in ("REQUEST_TIMEOUT", "TIMEOUT"):
            return value, False, "TIMEOUT", value.error_message or "symbolic replan timed out"
        if value.error_code:
            return value, False, value.error_code, value.error_message
        if not value.success:
            return (
                value,
                False,
                "PLANNING_FAILED",
                value.error_message or f"replan outcome {value.outcome}",
            )
        status_out = str(value.outcome or "").upper()
        if status_out == "NEEDS_CLARIFICATION":
            question = self._clarification_question(value)
            context.extra["task_outcome_override"] = {
                "status": "NEEDS_CLARIFICATION",
                "message": question or "replanning requires clarification",
                "question": question,
            }
            return value, False, "CLARIFICATION_REQUIRED", question
        if status_out == "INFEASIBLE":
            context.extra["task_outcome_override"] = {
                "status": "INFEASIBLE",
                "message": self._reasons_message(value) or "remaining objective is infeasible",
            }
            return value, False, "INFEASIBLE", self._reasons_message(value)
        if status_out == "PERCEPTION_NEEDED":
            queries = list(self._planning_queries(value))
            context.extra["task_outcome_override"] = {
                "status": "PERCEPTION_NEEDED",
                "message": "replanning requires updated targeted perception"
                + (f": {', '.join(queries)}" if queries else ""),
            }
            return value, False, "PERCEPTION_NEEDED", "perception required for replanning"
        if status_out != "PLAN":
            return value, False, "PLANNING_FAILED", f"unexpected replan outcome {status_out!r}"
        if context.scene_graph is None:
            return value, False, "SCENE_NOT_USABLE", "no scene for replan validation"
        validation = validate_plan_deterministic(
            self.resources,
            context,
            plan_public=dict(value.plan_public or {}),
            plan_json_raw=str(value.plan_json or ""),
            graph=context.scene_graph,
            holding_state=context.holding_state,
        )
        if not validation.valid or validation.plan_model is None:
            message = (
                validation.errors[0]["message"]
                if validation.errors
                else "repaired plan failed deterministic validation"
            )
            self.trace_event(
                context,
                "plan_rejected",
                outcome="INVALID_PLAN",
                validation_errors=validation.errors,
                details={"source": "symbolic_replan", "planner_claimed_success": True},
            )
            return value, False, "INVALID_PLAN", message
        new_steps = list(validation.plan_model.steps)
        if not new_steps:
            return value, False, "INVALID_PLAN", "repaired plan contains no remaining steps"
        # Never repeat a completed physical action blindly.
        completed_signatures = {
            (record.skill, _json_dumps(record.parameters))
            for record in context.step_records.values()
            if record.completed
        }
        for step in new_steps:
            signature = (str(step.skill), _json_dumps(step.parameters.model_dump(mode="json")))
            if signature in completed_signatures:
                return (
                    value,
                    False,
                    "INVALID_PLAN",
                    f"repaired plan repeats already completed step {step.skill}",
                )
        history = context.extra.setdefault("plan_history", [])
        history.append(
            {
                "kind": "symbolic_replan",
                "plan": dict(value.plan_public or {}),
                "validation_report": validation.validation_report,
                "scene_version": int(context.scene_version),
                "reset_generation": int(context.reset_generation),
                "planner_trace_id": value.trace_id,
                "model_id": value.model_id,
                "repair_count": int(value.repair_count),
                "wall_s": round(float(value.wall_s), 4),
                "remaining_steps": [step.model_dump(mode="json") for step in new_steps],
            }
        )
        context.remaining_steps = new_steps
        next_index = max(context.step_records.keys(), default=-1) + 1
        context.step_base_index = int(next_index)
        context.extra["next_step_base"] = int(next_index)
        context.extra["pending_pairs"] = []
        context.plan_rebuild_requested = True
        context.plan_rebuild_reason = "symbolic_replan"
        context.extra.pop("task_outcome_override", None)
        # Reconcile holding state from observed state; never clear actual held state.
        self.trace_event(
            context,
            "symbolic_replan_accepted",
            outcome="PLAN",
            recovery_action="SYMBOLIC_REPLAN",
            details={
                "new_step_count": len(new_steps),
                "next_step_base": next_index,
                "completed_steps": list(context.completed_step_indices),
                "scene_version": int(context.scene_version),
                "holding_state": context.holding_state.get("state", "UNKNOWN"),
            },
        )
        return value, True, "PLAN_REBUILT", "validated remaining plan rebuilt"

    # ------------------------------------------------------ safe termination
    def start_safe_termination(self, context: ExecutionContext, *, reason: str) -> BaseOperation:
        snapshot = self.safety_snapshot()
        context.record_safety(snapshot)
        base_result: dict[str, Any] = {
            "requested_reason": str(reason)[:400],
            "action": "skipped",
            "motion_executed": False,
            "reason": "",
            "holding_state": dict(context.holding_state),
            "safety_state": snapshot.as_dict(),
            "authorized_actions": list(self.config.termination.authorized_actions),
        }
        if snapshot.estop_engaged or snapshot.state == "ESTOP":
            base_result["reason"] = "emergency stop latched; no automatic motion permitted"
            return CompletedOperation(base_result)
        if self.config.termination.require_nominal_safety and (
            not snapshot.permits_motion
            or (self.config.options.require_safety_monitor_status and not snapshot.monitor_permits)
        ):
            base_result["reason"] = (
                f"safety state {snapshot.state} (monitor {snapshot.monitor_state}) "
                "does not permit termination motion"
            )
            return CompletedOperation(base_result)
        holding_active = holdings_active(context.holding_state)
        if self.config.termination.only_when_holding and not holding_active:
            base_result["reason"] = "termination motion policy only authorizes motion while holding"
            return CompletedOperation(base_result)
        authorized = list(self.config.termination.authorized_actions)
        if not authorized:
            base_result["reason"] = "no termination action authorized by policy"
            return CompletedOperation(base_result)
        action = ""
        if "retreat" in authorized:
            action = "retreat"
        elif "move_home" in authorized:
            action = "move_home"
        else:
            base_result["reason"] = f"no supported authorized termination action in {authorized}"
            return CompletedOperation(base_result)
        if context.budget.remaining_wall_s() < 5.0:
            base_result["reason"] = "insufficient remaining task budget for safe termination motion"
            return CompletedOperation(base_result)
        self.sync_latest_scene(context, source="scene_topic_cache")
        usable, code, message = self.scene_usability(context)
        if self.config.termination.require_fresh_scene and not usable:
            base_result["reason"] = (
                f"fresh valid planning scene unavailable for termination motion: {code} {message}"
            )
            return CompletedOperation(base_result)
        if context.scene_graph is None:
            base_result["reason"] = "no planning scene available for termination motion"
            return CompletedOperation(base_result)
        expected_version = int(context.scene_version)
        if holding_active and context.last_skill_scene_version > 0:
            expected_version = int(min(context.scene_version, context.last_skill_scene_version))
        timeout_s = min(
            90.0,
            float(self.config.options.max_skill_timeout_s),
            max(5.0, context.budget.remaining_wall_s() - 1.0),
        )
        request = SkillCallRequest(
            step_index=-1,
            skill_name=action,
            parameters={},
            target_object_id=str(context.holding_state.get("object_id", "") or ""),
            expected_scene_version=expected_version,
            expected_reset_generation=int(context.reset_generation),
            require_reset_generation=True,
            timeout_s=timeout_s,
            grasp_candidate_index=-1,
            allow_scene_refresh=False,
            request_id=f"{context.task_id}-safe-termination-{uuid.uuid4().hex[:6]}",
        )
        base_result["action"] = action
        context.extra["safe_termination_precheck"] = dict(base_result)
        self.trace_event(
            context,
            "safe_termination_motion_requested",
            recovery_action="SAFE_TERMINATE",
            details={
                "action": action,
                "holding_state": context.holding_state.get("state", "UNKNOWN"),
                "reason": reason,
            },
        )
        return self.skill.start_skill(request, timeout_s=timeout_s)

    def finish_safe_termination(
        self, context: ExecutionContext, operation: BaseOperation
    ) -> tuple[dict[str, Any], bool, str]:
        op_outcome = operation.outcome()
        value = op_outcome.value
        if isinstance(value, dict):
            return dict(value), True, str(value.get("reason", "skipped"))
        precheck = dict(context.extra.get("safe_termination_precheck") or {})
        result = {
            **precheck,
            "action": precheck.get("action", "unknown"),
            "motion_executed": False,
            "reason": "",
            "holding_state_after": dict(context.holding_state),
        }
        if operation.token in self._invalid_tokens or op_outcome.cancelled:
            result["reason"] = "termination motion cancelled/invalidated"
            return result, False, result["reason"]
        if op_outcome.timed_out:
            result["reason"] = "termination motion timed out"
            return result, False, result["reason"]
        if op_outcome.error_code or not isinstance(value, SkillCallOutcome):
            result["reason"] = (
                f"termination motion failed: {op_outcome.error_code} {op_outcome.error_message}"
            )
            return result, False, result["reason"]
        reconcile_holding_state(
            context,
            dict(value.holding_state or {}),
            source="safe_termination_skill",
            reset_generation=(
                int(value.reset_generation)
                if context.extra.get("scene_initialized") and int(value.reset_generation) > 0
                else None
            ),
        )
        context.add_timing("safe_termination_wall_s", value.wall_s)
        context.add_timing("skill_execution_wall_s", value.wall_s)
        result.update(
            {
                "motion_executed": bool(value.success and value.outcome == "SUCCESS"),
                "skill_outcome": str(value.outcome),
                "skill_message": str(value.message)[:400],
                "holding_state_after": dict(context.holding_state),
                "reason": (
                    "authorized safe retreat executed and verified"
                    if value.success
                    else f"authorized safe termination motion failed: {value.outcome} "
                    f"{value.message}"
                ),
            }
        )
        return result, bool(value.success), str(result["reason"])

    def finish_recovery_operation(
        self,
        context: ExecutionContext,
        operation: BaseOperation,
        *,
        action: RecoveryAction,
        decision: Any,
        step_index: int,
        step: Any,
        mode: str = "",
        queries: tuple[str, ...] = (),
    ) -> tuple[bool, str, dict[str, Any]]:
        _ = (context, operation, action, decision, step_index, step, mode, queries)
        return False, "not_used", {}

    # ----------------------------------------------------- final verification
    def _begin_final_verification(self) -> None:
        context = self.context
        assert context is not None
        self._set_stage(TaskStage.VERIFYING_GOAL)
        self._goal_phase = "prepare"
        self._goal_refresh_attempts = 0
        self._goal_queries = ()
        self._stage_op = None
        self._emit_feedback(message="verifying final physical goal")

    def _verification_object_ids(self, context: ExecutionContext) -> list[str]:
        ids: list[str] = []
        for goal in context.goal_predicates:
            ids.extend(str(v) for v in goal.subject_ids)
            if goal.object_id:
                ids.append(str(goal.object_id))
        for constraint in context.constraints:
            kind = constraint.kind
            if kind == "do_not_move" or kind == "move_all_matching":
                ids.extend(str(v) for v in constraint.object_ids)
            elif kind == "place_in_container":
                ids.extend(str(v) for v in constraint.object_ids)
                ids.append(str(constraint.object_id))
            elif kind == "preserve_relation":
                ids.append(str(constraint.subject_id))
                ids.append(str(constraint.object_id))
            elif kind in ("order_by_size", "stack_order"):
                ids.extend(str(v) for v in constraint.object_ids)
        for step in context.initial_plan_steps:
            from .revalidation import step_object_ids

            ids.extend(step_object_ids(step))
        if not ids:
            for step in context.initial_plan_steps:
                ids.extend(
                    str(getattr(step.parameters, attr, ""))
                    for attr in ("target_object_id", "support_object_id")
                    if getattr(step.parameters, attr, None)
                )
        ordered: list[str] = []
        for oid in ids:
            oid = str(oid or "")
            if oid and oid not in ordered:
                ordered.append(oid)
        return ordered

    def _verification_nodes_fresh(
        self, context: ExecutionContext, graph: Any, required_ids: list[str]
    ) -> tuple[bool, list[str]]:
        stale: list[str] = []
        for object_id in required_ids:
            node = graph.object_by_id(object_id)
            if node is None:
                stale.append(object_id)
                continue
            flags = {str(v).lower() for v in getattr(node, "flags", [])}
            if "composite_carried_over_observation" in flags:
                stale.append(object_id)
                continue
            if bool(getattr(node, "partial_observation", False)) or str(
                getattr(node, "visibility_state", "")
            ).upper() not in ("VISIBLE", ""):
                stale.append(object_id)
        return not stale, stale

    def _tick_goal_verification(self) -> None:
        context = self.context
        assert context is not None
        if not context.options.closed_loop_verification:
            context.final_goal_verification = verify_goal(
                context,
                context.scene_graph,
                closed_loop_verification=False,
                config=self.config,
            )
            context.warnings.append(
                "closed_loop_verification disabled: final result is labeled unverified"
            )
            self._finalize(
                TaskOutcomeStatus.SUCCESS,
                "",
                "task steps completed; final goal verification skipped by ablation (unverified)",
                goal_verification=context.final_goal_verification,
            )
            return
        if self._stage_op is not None:
            operation = self._stage_op
            state = self._poll_operation(operation)
            if state == "running":
                return
            self.clear_active_operation(context, operation)
            self._stage_op = None
            if state in ("cancelled", "timeout"):
                if context.cancelled:
                    self._finalize(
                        TaskOutcomeStatus.CANCELLED,
                        "CANCELLED",
                        context.cancel_reason or "cancelled during final verification",
                    )
                else:
                    self._goal_phase = "verify"
                if context.cancelled:
                    return
            else:
                if self._goal_phase == "refresh":
                    ok, code, message = self.finish_scene_operation(
                        context,
                        operation,
                        mode="TARGETED" if self._goal_queries else "INVENTORY",
                        queries=self._goal_queries,
                        source="final_goal_verification",
                        adopt=True,
                    )
                    if not ok:
                        context.warnings.append(
                            f"final verification observation failed: {code}: {message}"
                        )
                    self._goal_phase = "prepare"
                else:
                    self._goal_phase = "prepare"
        if self._goal_phase == "prepare":
            self.sync_latest_scene(context, source="scene_topic_cache")
            usable, code, message = self.scene_usability(context)
            if context.scene_graph is None or not usable:
                self._goal_phase = "verify"
                return
            required_ids = self._verification_object_ids(context)
            fresh, stale_ids = self._verification_nodes_fresh(
                context, context.scene_graph, required_ids
            )
            if fresh:
                self._goal_phase = "verify"
                return
            attempts = self._goal_refresh_attempts
            max_attempts = int(self.config.verification.max_final_refresh_attempts)
            if attempts >= max_attempts or context.budget.remaining("scene_refresh_requests") <= 0:
                context.warnings.append(
                    "final verification proceeding without fresh observation for: "
                    + ", ".join(stale_ids)
                )
                self._goal_phase = "verify"
                return
            queries: list[str] = []
            for object_id in required_ids:
                node = context.scene_graph.object_by_id(object_id)
                if node is None:
                    continue
                from embodied_skills.eligibility import target_query_phrase

                phrase = target_query_phrase(node)
                if phrase and phrase not in queries:
                    queries.append(phrase)
            # Query limit is enforced by scene/perception configuration; keep bounded.
            queries = queries[:8]
            if not context.budget.consume(
                "scene_refresh_requests", action="final_goal_verification_refresh"
            ):
                self._goal_phase = "verify"
                return
            context.scene_refresh_attempts += 1
            self._goal_refresh_attempts += 1
            self._goal_queries = tuple(queries)
            mode = "TARGETED" if queries else "INVENTORY"
            timeout_s = min(
                float(self.config.budgets.goal_verification_timeout_s),
                max(5.0, context.budget.remaining_wall_s() - 1.0),
            )
            self._goal_phase = "refresh"
            self._stage_op = self.start_scene_update(
                context,
                mode=mode,
                queries=self._goal_queries,
                reason="executive_final_goal_verification",
                timeout_s=timeout_s,
            )
            self.register_active_operation(context, self._stage_op)
            self.trace_event(
                context,
                "final_verification_observation_requested",
                details={
                    "attempt": self._goal_refresh_attempts,
                    "mode": mode,
                    "queries": list(self._goal_queries),
                    "stale_object_ids": stale_ids,
                    "required_object_ids": required_ids,
                },
            )
            return
        # verify phase
        verification_started = time.monotonic()
        verification = verify_goal(
            context,
            context.scene_graph,
            closed_loop_verification=True,
            config=self.config,
        )
        context.final_goal_verification = verification
        context.add_timing("goal_verification_wall_s", time.monotonic() - verification_started)
        self.trace_event(
            context,
            "final_goal_verification",
            outcome=str(verification.status),
            goal_verification=verification.model_dump(mode="json"),
            details={"message": verification.message},
        )
        self.record_snapshot(context, f"40_goal_verification_{verification.status}")
        if verification.status is VerificationStatus.VERIFIED and verification.verified:
            self._finalize(
                TaskOutcomeStatus.SUCCESS,
                "",
                "task completed and final physical goal verified from fresh observations",
                goal_verification=verification,
            )
            return
        if verification.status is VerificationStatus.FAILED:
            self._finalize(
                TaskOutcomeStatus.FAILED,
                "GOAL_VERIFICATION_FAILED",
                f"final goal not satisfied: {verification.message}",
                goal_verification=verification,
            )
            return
        self._finalize(
            TaskOutcomeStatus.FAILED,
            "GOAL_VERIFICATION_UNCERTAIN",
            f"final goal could not be verified: {verification.message}",
            goal_verification=verification,
        )

    # ------------------------------------------------------------- finalizing
    def _fail_without_context(
        self,
        status: TaskOutcomeStatus,
        error_code: str,
        message: str,
        *,
        clarification: ClarificationModel | None = None,
    ) -> None:
        now = time.monotonic()
        result = ExecutionResultModel(
            success=False,
            task_id=self.task_id,
            instruction_id=self.instruction_id,
            status=status,
            error_code=str(error_code),
            message=str(message)[:800],
            clarification=clarification or ClarificationModel(),
            timing={
                "total_instruction_wall_s": round(max(0.0, now - self._stage_started), 4),
                "instance": "pre_context_rejection",
            },
            trace_id=self.trace_id,
            trace_path=self.trace.path_string,
            provenance={
                "execution_engine": "py_trees_behavior_tree_executive",
                "config_hash": self.config.config_hash,
                "planner_config_hash": self.resources.planning_config.config_hash,
            },
            safety_outcome={
                "final_safety_state": self.safety.snapshot().as_dict(),
                "holding_state": {},
                "safe_termination": {
                    "action": "not_attempted",
                    "reason": "rejected before task context creation",
                },
            },
        )
        self.trace.write_event(
            "task_rejected",
            outcome=status.value,
            stage=TaskStage.VALIDATING_INSTRUCTION.value,
            details={"error_code": error_code, "message": message},
        )
        self.trace.write_json("result.json", result.model_dump(mode="json"))
        self.trace.close()
        self._result = result
        self.stage = TaskStage.COMPLETED
        self._emit_feedback(state="COMPLETED", stage=TaskStage.COMPLETED, message=message)

    def _finalize(
        self,
        status: TaskOutcomeStatus,
        error_code: str,
        message: str,
        *,
        clarification: ClarificationModel | None = None,
        goal_verification: GoalVerificationResultModel | None = None,
    ) -> None:
        context = self.context
        if context is None:
            self._fail_without_context(status, error_code, message, clarification=clarification)
            return
        if self._result is not None:
            return
        now = time.monotonic()
        if (
            status is TaskOutcomeStatus.TIMEOUT
            and str(error_code) == "TIMEOUT"
            and context.budget.wall_deadline_exceeded(now)
        ):
            error_code = "DEADLINE_EXCEEDED"
            message = message or "task wall-clock deadline exceeded"
        self._apply_cancel_request_if_any()
        # Mark an unfinished active step as failed.
        if context.current_step_index is not None and context.current_step_index >= 0:
            idx = int(context.current_step_index)
            if idx in context.step_records and not context.step_records[idx].completed:
                record = context.step_records[idx]
                record.failed = True
                record.final_outcome = str(error_code or context.failure_code or status.value)
                record.scene_version_after = int(context.scene_version)
                record.holding_state_after = dict(context.holding_state)
                if idx not in context.failed_step_indices:
                    context.failed_step_indices.append(idx)
        if goal_verification is None:
            if context.final_goal_verification.status is VerificationStatus.VERIFIED:
                goal_verification = context.final_goal_verification
            elif context.final_goal_verification.status is VerificationStatus.FAILED:
                goal_verification = context.final_goal_verification
            elif context.final_goal_verification.status is VerificationStatus.SKIPPED_UNVERIFIED:
                goal_verification = context.final_goal_verification
            else:
                goal_verification = GoalVerificationResultModel(
                    status=VerificationStatus.UNCERTAIN,
                    verified=False,
                    message=f"goal verification not performed before terminal status {status.value}",
                    observed_scene_id=str(getattr(context.scene_graph, "scene_id", "") or ""),
                    observed_scene_version=int(context.scene_version),
                    observation_id=str(context.observation_id),
                    reset_generation=int(context.reset_generation),
                    freshness=str(
                        getattr(
                            getattr(context.scene_graph, "metadata", None),
                            "scene_freshness",
                            "",
                        )
                        or ""
                    ),
                    holding_state={
                        "state": str(context.holding_state.get("state", "UNKNOWN")),
                        "object_id": str(context.holding_state.get("object_id", "") or ""),
                        "attachment_active": bool(
                            context.holding_state.get("attachment_active", False)
                        ),
                    },
                )
        else:
            context.final_goal_verification = goal_verification
        # Determine success: default path requires verified goal.
        success = bool(
            status is TaskOutcomeStatus.SUCCESS
            and (
                goal_verification.verified
                or (
                    goal_verification.status is VerificationStatus.SKIPPED_UNVERIFIED
                    and not context.options.closed_loop_verification
                )
            )
        )
        if status is TaskOutcomeStatus.SUCCESS and not success:
            status = TaskOutcomeStatus.FAILED
            error_code = error_code or "GOAL_VERIFICATION_FAILED"
            message = message or goal_verification.message
        # Timing metrics.
        total_wall = max(0.0, now - context.started_wall_monotonic)
        context.add_timing("total_instruction_wall_s", total_wall)
        if context.started_sim_s is not None and self.safety.sim_time_s() is not None:
            context.add_timing(
                "total_sim_time_s",
                max(0.0, float(self.safety.sim_time_s()) - float(context.started_sim_s)),
            )
        current_stage_elapsed = max(0.0, now - self._stage_started)
        context.add_timing(f"stage_{self.stage.value.lower()}_wall_s", current_stage_elapsed)
        # Counts and recovery stats.
        recovery_records = list(context.recovery_records)
        successful_recoveries = sum(
            1
            for record in recovery_records
            if record.success
            and record.action
            in (
                "RETRY",
                "REFRESH_SCENE_TARGETED",
                "REFRESH_SCENE_INVENTORY",
                "ALTERNATIVE_GRASP",
                "MOTION_REPLAN",
                "SYMBOLIC_REPLAN",
            )
        )
        timing_payload = {
            "wall_s": {
                "total_instruction_wall_s": round(
                    float(context.timings_s.get("total_instruction_wall_s", total_wall)), 4
                ),
                "extract_queries_wall_s": round(
                    float(context.timings_s.get("extract_queries_wall_s", 0.0)), 4
                ),
                "initial_observation_wall_s": round(
                    float(context.timings_s.get("initial_observation_wall_s", 0.0)), 4
                ),
                "scene_reconstruction_wall_s": round(
                    float(context.timings_s.get("scene_reconstruction_wall_s", 0.0)), 4
                ),
                "llm_planning_wall_s": round(
                    float(context.timings_s.get("llm_planning_wall_s", 0.0)), 4
                ),
                "plan_validation_wall_s": round(
                    float(context.timings_s.get("plan_validation_wall_s", 0.0)), 4
                ),
                "plan_repair_wall_s": round(
                    float(context.timings_s.get("plan_repair_wall_s", 0.0)), 4
                ),
                "symbolic_replan_wall_s": round(
                    float(context.timings_s.get("symbolic_replan_wall_s", 0.0)), 4
                ),
                "bt_construction_wall_s": round(
                    float(context.timings_s.get("bt_construction_wall_s", 0.0)), 4
                ),
                "bt_tick_processing_wall_s": round(
                    float(context.timings_s.get("bt_tick_processing_wall_s", 0.0)), 4
                ),
                "skill_execution_wall_s": round(
                    float(context.timings_s.get("skill_execution_wall_s", 0.0)), 4
                ),
                "scene_refresh_wall_s": round(
                    float(context.timings_s.get("scene_refresh_wall_s", 0.0)), 4
                ),
                "recovery_wall_s": round(
                    sum(
                        float(v)
                        for k, v in context.timings_s.items()
                        if k in ("symbolic_replan_wall_s", "safe_termination_wall_s")
                    ),
                    4,
                ),
                "goal_verification_wall_s": round(
                    float(context.timings_s.get("goal_verification_wall_s", 0.0)), 4
                ),
            },
            "stage_wall_s": dict(sorted(context.stage_timings_s.items())),
            "detail_wall_s": dict(sorted(context.timings_s.items())),
            "sim_time": {
                "start_sim_s": context.started_sim_s,
                "end_sim_s": self.safety.sim_time_s(),
                "elapsed_sim_s": context.sim_elapsed(),
            },
            "counts": {
                "planned_steps": int(
                    context.extra.get("planned_steps", len(context.initial_plan_steps))
                ),
                "executed_skill_dispatches": int(context.counts.get("skill_dispatches", 0)),
                "completed_steps": len(context.completed_step_indices),
                "failed_steps": sum(1 for record in context.step_records.values() if record.failed),
                "recovery_attempts": len(recovery_records),
                "successful_recoveries": int(successful_recoveries),
                "alternative_grasp_uses": int(context.counts.get("grasp_alternatives", 0)),
                "motion_replan_count": int(context.counts.get("motion_replans", 0)),
                "symbolic_replan_count": int(context.counts.get("symbolic_replans", 0)),
                "planner_requests": int(context.counts.get("planner_requests", 0)),
                "llm_requests": int(context.counts.get("llm_requests", 0)),
                "planner_repair_attempts": int(context.counts.get("planner_repair_attempts", 0)),
                "scene_update_requests": int(context.counts.get("scene_update_requests", 0)),
                "perception_requests": int(context.counts.get("perception_requests", 0)),
                "scene_fetch_requests": int(context.counts.get("scene_fetch_requests", 0)),
                "bt_build_count": int(context.bt_build_count),
                "bt_tick_count": int(context.bt_tick_count),
                "bt_tick_total_s": round(float(context.bt_tick_total_s), 4),
                "late_results_discarded": int(context.counts.get("late_results_discarded", 0)),
                "unexpected_safety_interruptions": sum(
                    1
                    for entry in context.safety_history
                    if str(entry.get("state", "")).upper() not in ("NOMINAL", "")
                ),
                "perception_pose_moves": int(context.perception_pose_moves),
            },
            "cancellation": dict(context.cancel_metrics),
            "budgets": context.budget.snapshot(now),
            "all_stage_timings_s": dict(sorted(context.stage_timings_s.items())),
        }
        if context.cancel_request_monotonic is not None:
            timing_payload["cancellation"]["end_to_end_task_cancel_latency_s"] = round(
                max(0.0, now - float(context.cancel_request_monotonic)), 4
            )
            timing_payload["cancellation"]["task_cancel_end_monotonic"] = now
            timing_payload["cancellation"]["task_cancel_request_monotonic"] = (
                context.cancel_request_monotonic
            )
        plan_payload = dict(self._plan_record)
        if context.extra.get("plan_history"):
            plan_payload = {
                **plan_payload,
                "plan_history": list(context.extra["plan_history"]),
                "final_remaining_steps": [
                    step.model_dump(mode="json") for step in context.remaining_steps
                ],
                "plan_replans": max(0, len(context.extra["plan_history"]) - 1),
            }
        plan_payload.update(
            {
                "planner_trace_ids": list(self._planner_trace_ids),
                "model_ids": list(self._model_ids),
                "planning_repair_count_total": int(context.planning_repair_count),
                "planning_attempts": int(self._plan_attempts),
                "extract_attempts": int(self._extract_attempts),
            }
        )
        result = ExecutionResultModel(
            success=success,
            task_id=context.task_id,
            instruction_id=context.instruction_id,
            status=status,
            error_code=str(error_code),
            message=str(message)[:1000],
            clarification=clarification or ClarificationModel(),
            plan=plan_payload,
            objective=context.objective,
            goal_predicates=list(context.goal_predicates),
            constraints=list(context.constraints),
            completed_steps=len(context.completed_step_indices),
            failed_steps=sum(1 for record in context.step_records.values() if record.failed),
            recovery_attempts=len(recovery_records),
            successful_recoveries=int(successful_recoveries),
            alternative_grasp_uses=int(context.counts.get("grasp_alternatives", 0)),
            motion_replan_count=int(context.counts.get("motion_replans", 0)),
            symbolic_replan_count=int(context.counts.get("symbolic_replans", 0)),
            step_records=[
                context.step_records[index] for index in sorted(context.step_records.keys())
            ],
            recovery_records=recovery_records,
            goal_verification=goal_verification,
            safety_outcome={
                "final_safety_state": context.safety_state.as_dict(),
                "holding_state": dict(context.holding_state),
                "holding_state_source": context.holding_state_source,
                "safe_termination": (
                    dict(context.safe_termination_result)
                    if context.safe_termination_result
                    else {
                        "action": "not_attempted",
                        "motion_executed": False,
                        "reason": "no terminal safe-termination action was required "
                        "or execution was stopped by the supervisor before recovery",
                        "holding_state": dict(context.holding_state),
                    }
                ),
                "safety_history": list(context.safety_history),
                "estop_auto_cleared": False,
            },
            timing=timing_payload,
            budgets=context.budget.snapshot(now),
            options=context.options.as_dict(),
            trace_id=self.trace_id,
            trace_path=self.trace.path_string,
            provenance={
                **dict(context.provenance),
                "held_out_seeds_used": False,
                "model_switching_performed": False,
            },
            warnings=list(dict.fromkeys(context.warnings))[:64],
        )
        self.trace_event(
            context,
            "task_completed",
            outcome=status.value,
            goal_verification=goal_verification.model_dump(mode="json"),
            details={
                "success": success,
                "error_code": error_code,
                "message": message,
                "completed_steps": result.completed_steps,
                "failed_steps": result.failed_steps,
                "recovery_attempts": result.recovery_attempts,
                "trace_id": self.trace_id,
            },
        )
        self.record_snapshot(context, f"99_final_{status.value}")
        if self.trace.enabled:
            self.trace.write_json("result.json", result.model_dump(mode="json"))
            self.trace.write_json("context_public.json", context.public_context_summary())
            self.trace.write_json(
                "step_records.json", [r.model_dump(mode="json") for r in result.step_records]
            )
            self.trace.write_json(
                "recovery_records.json", [r.model_dump(mode="json") for r in recovery_records]
            )
        self.trace.close()
        if self.blackboard is not None:
            snapshot = self.blackboard.public_snapshot()
            self.blackboard.clear()
            context.extra["blackboard_cleared"] = True
            _ = snapshot
        self._result = result
        self.stage = TaskStage.COMPLETED
        self._emit_feedback(
            state="COMPLETED",
            stage=TaskStage.COMPLETED,
            message=f"{status.value}: {message}",
        )


__all__ = ["InstructionExecution", "InstructionInput"]
