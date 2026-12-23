"""Typed execution models, budgets, context and result schemas for the executive."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from embodied_scene.graph import SceneGraphModel
from embodied_task_planning.schemas import (
    AmbiguityModel,
    ConstraintModel,
    GoalPredicateModel,
    LlmPlanModel,
    PlanStep,
)


class TaskOutcomeStatus(StrEnum):
    SUCCESS = "SUCCESS"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    INFEASIBLE = "INFEASIBLE"
    PERCEPTION_NEEDED = "PERCEPTION_NEEDED"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"
    ESTOPPED = "ESTOPPED"
    SCENE_CHANGED = "SCENE_CHANGED"


class TaskStage(StrEnum):
    IDLE = "IDLE"
    VALIDATING_INSTRUCTION = "VALIDATING_INSTRUCTION"
    FETCHING_SKILL_STATE = "FETCHING_SKILL_STATE"
    EXTRACTING_QUERIES = "EXTRACTING_QUERIES"
    OBSERVING = "OBSERVING"
    PLANNING = "PLANNING"
    BUILDING_BEHAVIOR_TREE = "BUILDING_BEHAVIOR_TREE"
    EXECUTING = "EXECUTING"
    RECOVERING = "RECOVERING"
    VERIFYING_GOAL = "VERIFYING_GOAL"
    COMPLETED = "COMPLETED"


class RecoveryAction(StrEnum):
    RETRY = "RETRY"
    REFRESH_SCENE_TARGETED = "REFRESH_SCENE_TARGETED"
    REFRESH_SCENE_INVENTORY = "REFRESH_SCENE_INVENTORY"
    ALTERNATIVE_GRASP = "ALTERNATIVE_GRASP"
    MOTION_REPLAN = "MOTION_REPLAN"
    SYMBOLIC_REPLAN = "SYMBOLIC_REPLAN"
    CLARIFY = "CLARIFY"
    SAFE_TERMINATE = "SAFE_TERMINATE"
    FAIL = "FAIL"


class VerificationStatus(StrEnum):
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    UNCERTAIN = "UNCERTAIN"
    SKIPPED_UNVERIFIED = "SKIPPED_UNVERIFIED"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ExecutionOptionsRequest(_Model):
    """Optional client overrides; safety/validation-disabling options are rejected."""

    recovery_enabled: bool | None = None
    closed_loop_verification: bool | None = None
    max_task_wall_s: float | None = None
    validator_enabled: bool | None = None
    resource_profile: str | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> ExecutionOptionsRequest:
        if self.max_task_wall_s is not None:
            if not math.isfinite(self.max_task_wall_s) or self.max_task_wall_s <= 0.0:
                raise ValueError("max_task_wall_s must be a positive finite number")
        if self.validator_enabled is False:
            raise ValueError(
                "validator_enabled=false is reserved and unsupported; unvalidated plans "
                "never reach robot execution"
            )
        if self.resource_profile is not None and not self.resource_profile.strip():
            raise ValueError("resource_profile must be non-empty when supplied")
        return self


@dataclass(frozen=True)
class EffectiveExecutionOptions:
    allow_clarification_request: bool
    recovery_enabled: bool
    closed_loop_verification: bool
    validator_enabled: bool
    max_task_wall_s: float
    resource_profile: str
    overrides: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "allow_clarification_request": bool(self.allow_clarification_request),
            "recovery_enabled": bool(self.recovery_enabled),
            "closed_loop_verification": bool(self.closed_loop_verification),
            "validator_enabled": True,
            "max_task_wall_s": float(self.max_task_wall_s),
            "resource_profile": self.resource_profile,
            "overrides": dict(self.overrides),
        }


def parse_execution_options(
    *,
    execution_options_json: str,
    request_timeout_s: float,
    allow_clarification_request: bool,
    resource_profile: str,
    config: Any,
) -> EffectiveExecutionOptions:
    """Parse and validate client overrides against the immutable config contract."""

    overrides: dict[str, Any] = {}
    raw = str(execution_options_json or "").strip()
    if raw:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"execution_options_json is not valid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("execution_options_json must encode a JSON object")
        try:
            parsed = ExecutionOptionsRequest.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(f"invalid execution options: {exc}") from exc
        overrides = {k: v for k, v in parsed.model_dump(mode="json").items() if v is not None}
    else:
        parsed = ExecutionOptionsRequest()
    requested_profile = str(
        parsed.resource_profile or resource_profile or config.options.default_resource_profile
    ).strip()
    if requested_profile not in config.options.allowed_resource_profiles:
        raise ValueError(
            f"resource profile {requested_profile!r} is unavailable or unverified; "
            f"allowed: {', '.join(config.options.allowed_resource_profiles)}"
        )
    timeout = float(request_timeout_s)
    if not math.isfinite(timeout) or timeout < 0.0:
        raise ValueError("timeout_s must be finite and >= 0")
    wall = (
        min(float(parsed.max_task_wall_s), float(config.budgets.task_wall_timeout_s))
        if parsed.max_task_wall_s is not None
        else float(config.budgets.task_wall_timeout_s)
    )
    if timeout > 0.0:
        wall = min(wall, timeout)
    if wall <= 0.0:
        raise ValueError("effective task wall timeout must be positive")
    return EffectiveExecutionOptions(
        allow_clarification_request=bool(allow_clarification_request),
        recovery_enabled=(
            bool(config.ablations.recovery_enabled)
            if parsed.recovery_enabled is None
            else bool(parsed.recovery_enabled)
        ),
        closed_loop_verification=(
            bool(config.ablations.closed_loop_verification)
            if parsed.closed_loop_verification is None
            else bool(parsed.closed_loop_verification)
        ),
        validator_enabled=True,
        max_task_wall_s=wall,
        resource_profile=requested_profile,
        overrides=overrides,
    )


@dataclass(frozen=True)
class SafetySnapshot:
    state: str = "UNKNOWN"
    estop_engaged: bool = False
    active_faults: tuple[str, ...] = ()
    message: str = ""
    age_s: float | None = None
    fresh: bool = False
    received_monotonic_s: float | None = None
    source: str = "unknown"
    monitor_state: str = "UNKNOWN"
    monitor_fresh: bool = False
    monitor_active_faults: tuple[str, ...] = ()
    monitor_age_s: float | None = None
    reset_generation: int | None = None
    sim_time_s: float | None = None

    @property
    def permits_motion(self) -> bool:
        return (
            self.fresh
            and self.state == "NOMINAL"
            and not self.estop_engaged
            and len(self.active_faults) == 0
        )

    @property
    def monitor_permits(self) -> bool:
        return (
            self.monitor_fresh
            and self.monitor_state in ("NOMINAL", "WARNING")
            and not self.monitor_active_faults
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "estop_engaged": bool(self.estop_engaged),
            "active_faults": list(self.active_faults),
            "message": self.message,
            "age_s": None if self.age_s is None else round(float(self.age_s), 4),
            "fresh": bool(self.fresh),
            "source": self.source,
            "monitor_state": self.monitor_state,
            "monitor_fresh": bool(self.monitor_fresh),
            "monitor_active_faults": list(self.monitor_active_faults),
            "monitor_age_s": (
                None if self.monitor_age_s is None else round(float(self.monitor_age_s), 4)
            ),
            "reset_generation": self.reset_generation,
            "sim_time_s": self.sim_time_s,
        }


@dataclass(frozen=True)
class SceneCallOutcome:
    success: bool
    graph: SceneGraphModel | None = None
    failure_code: str = ""
    completion_status: str = ""
    message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    wall_s: float = 0.0
    cancelled: bool = False
    timed_out: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "failure_code": self.failure_code,
            "completion_status": self.completion_status,
            "message": self.message,
            "wall_s": round(float(self.wall_s), 4),
            "cancelled": bool(self.cancelled),
            "timed_out": bool(self.timed_out),
            "scene_id": str(getattr(getattr(self.graph, "scene_id", None), "__str__", lambda: "")())
            if self.graph is not None
            else "",
            "scene_version": (
                int(self.graph.metadata.scene_version) if self.graph is not None else 0
            ),
        }


@dataclass(frozen=True)
class PlanCallOutcome:
    success: bool
    mode: str = ""
    outcome: str = ""
    error_code: str = ""
    error_message: str = ""
    plan_json: str = ""
    result_json: str = ""
    plan_public: dict[str, Any] = field(default_factory=dict)
    result_payload: dict[str, Any] = field(default_factory=dict)
    queries: tuple[str, ...] = ()
    clarification: dict[str, Any] = field(default_factory=dict)
    validation_report: dict[str, Any] = field(default_factory=dict)
    repair_count: int = 0
    model_id: str = ""
    timing: dict[str, Any] = field(default_factory=dict)
    trace_id: str = ""
    request_id: str = ""
    wall_s: float = 0.0
    cancelled: bool = False
    timed_out: bool = False
    llm_called: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "mode": self.mode,
            "outcome": self.outcome,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "repair_count": int(self.repair_count),
            "model_id": self.model_id,
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "wall_s": round(float(self.wall_s), 4),
            "cancelled": bool(self.cancelled),
            "timed_out": bool(self.timed_out),
            "llm_called": bool(self.llm_called),
            "queries": list(self.queries),
            "has_plan": bool(self.plan_json),
            "timing": dict(self.timing),
        }


@dataclass(frozen=True)
class SkillCallOutcome:
    success: bool
    skill_name: str = ""
    outcome: str = ""
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    holding_state: dict[str, Any] = field(default_factory=dict)
    scene_version: int = 0
    reset_generation: int = 0
    effects: dict[str, Any] = field(default_factory=dict)
    trace_id: str = ""
    trace_path: str = ""
    stage_timings: dict[str, Any] = field(default_factory=dict)
    final_observation_id: str = ""
    action_id: str = ""
    wall_s: float = 0.0
    cancelled: bool = False
    timed_out: bool = False
    cancel_ack_s: float | None = None
    cancel_result_s: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "skill_name": self.skill_name,
            "outcome": self.outcome,
            "message": self.message,
            "scene_version": int(self.scene_version),
            "reset_generation": int(self.reset_generation),
            "effects": dict(self.effects),
            "trace_id": self.trace_id,
            "trace_path": self.trace_path,
            "stage_timings": dict(self.stage_timings),
            "final_observation_id": self.final_observation_id,
            "action_id": self.action_id,
            "wall_s": round(float(self.wall_s), 4),
            "cancelled": bool(self.cancelled),
            "timed_out": bool(self.timed_out),
            "cancel_ack_s": self.cancel_ack_s,
            "cancel_result_s": self.cancel_result_s,
        }


@dataclass(frozen=True)
class SkillStateOutcome:
    available: bool
    holding_state: dict[str, Any] = field(default_factory=dict)
    scene_version: int = 0
    reset_generation: int = 0
    busy: bool = False
    active_skill: str = ""
    message: str = ""
    wall_s: float = 0.0
    error_code: str = ""


@dataclass(frozen=True)
class OperationOutcome:
    """Generic async operation terminal outcome with cancellation measurements."""

    done: bool = False
    value: Any = None
    cancelled: bool = False
    timed_out: bool = False
    error_code: str = ""
    error_message: str = ""
    cancel_ack_s: float | None = None
    cancel_result_s: float | None = None
    wall_s: float = 0.0


class BudgetTracker:
    """Global per-task budget counters; never reset when the behavior tree rebuilds."""

    LIMITS = (
        "executed_steps",
        "grasp_alternatives",
        "scene_refresh_requests",
        "motion_replans",
        "symbolic_replans",
        "recovery_actions",
        "retries",
    )

    def __init__(
        self,
        config: Any,
        *,
        now_wall: float | None = None,
        start_sim_s: float | None = None,
        max_task_wall_s: float | None = None,
    ) -> None:
        now = time.monotonic() if now_wall is None else float(now_wall)
        wall_limit = (
            float(max_task_wall_s)
            if max_task_wall_s is not None
            else float(config.budgets.task_wall_timeout_s)
        )
        self.limits = {
            "executed_steps": int(config.budgets.max_executed_steps),
            "grasp_alternatives": int(config.budgets.max_grasp_alternatives),
            "scene_refresh_requests": int(config.budgets.max_scene_refresh_requests),
            "motion_replans": int(config.budgets.max_motion_replans),
            "symbolic_replans": int(config.budgets.max_symbolic_replans),
            "recovery_actions": int(config.budgets.max_total_recovery_actions),
            "retries": None,  # per-step retries use max_retries_per_step
        }
        self.counts = {key: 0 for key in self.LIMITS}
        self.max_retries_per_step = int(config.budgets.max_retries_per_step)
        self.retries_per_step: dict[int, int] = {}
        self.action_counts: dict[str, int] = {}
        self.task_wall_timeout_s = wall_limit
        self.deadline_monotonic = now + wall_limit
        self.start_wall = now
        self.start_sim_s = start_sim_s
        self.sim_time_limit_s = float(config.budgets.task_sim_time_limit_s)
        self.last_sim_s = start_sim_s

    def update_clock(self, now_wall: float | None = None, now_sim_s: float | None = None) -> None:
        if now_sim_s is not None and math.isfinite(float(now_sim_s)):
            self.last_sim_s = float(now_sim_s)

    def remaining_wall_s(self, now_wall: float | None = None) -> float:
        now = time.monotonic() if now_wall is None else float(now_wall)
        return max(0.0, self.deadline_monotonic - now)

    def wall_deadline_exceeded(self, now_wall: float | None = None) -> bool:
        return self.remaining_wall_s(now_wall) <= 0.0

    def sim_deadline_exceeded(self) -> bool:
        if self.sim_time_limit_s <= 0.0 or self.start_sim_s is None or self.last_sim_s is None:
            return False
        return (self.last_sim_s - self.start_sim_s) > self.sim_time_limit_s

    def remaining(self, kind: str, step_index: int | None = None) -> int | None:
        if kind == "retries":
            if step_index is None:
                return self.max_retries_per_step
            return max(0, self.max_retries_per_step - self.retries_per_step.get(step_index, 0))
        limit = self.limits.get(kind)
        if limit is None:
            return None
        return max(0, int(limit) - int(self.counts.get(kind, 0)))

    def can_consume(self, kind: str, *, step_index: int | None = None, amount: int = 1) -> bool:
        remaining = self.remaining(kind, step_index)
        return remaining is not None and remaining >= amount

    def consume(
        self,
        kind: str,
        *,
        step_index: int | None = None,
        amount: int = 1,
        action: str = "",
    ) -> bool:
        if not self.can_consume(kind, step_index=step_index, amount=amount):
            return False
        if kind == "retries":
            if step_index is not None:
                self.retries_per_step[step_index] = self.retries_per_step.get(step_index, 0) + int(
                    amount
                )
            self.counts["retries"] = self.counts.get("retries", 0) + int(amount)
        else:
            self.counts[kind] = int(self.counts.get(kind, 0)) + int(amount)
        label = str(action or kind)
        self.action_counts[label] = self.action_counts.get(label, 0) + int(amount)
        return True

    def snapshot(self, now_wall: float | None = None) -> dict[str, Any]:
        now = time.monotonic() if now_wall is None else float(now_wall)
        return {
            "limits": {k: v for k, v in self.limits.items()},
            "counts": {k: int(v) for k, v in self.counts.items()},
            "remaining": {k: self.remaining(k) for k in self.LIMITS if k != "retries"},
            "max_retries_per_step": self.max_retries_per_step,
            "retries_per_step": {str(k): int(v) for k, v in sorted(self.retries_per_step.items())},
            "action_counts": dict(sorted(self.action_counts.items())),
            "task_wall_timeout_s": round(float(self.task_wall_timeout_s), 4),
            "wall_elapsed_s": round(max(0.0, now - self.start_wall), 4),
            "wall_remaining_s": round(self.remaining_wall_s(now), 4),
            "sim_time_limit_s": round(float(self.sim_time_limit_s), 4),
            "sim_time_elapsed_s": (
                None
                if self.start_sim_s is None or self.last_sim_s is None
                else round(float(self.last_sim_s - self.start_sim_s), 4)
            ),
        }


class AttemptedGraspModel(_Model):
    step_index: int = Field(ge=0)
    object_id: str = ""
    candidate_index: int = -1
    candidate_id: str = ""
    outcome: str = ""
    detail: str = ""


class RecoveryRecordModel(_Model):
    step_index: int | None = None
    failure_code: str = ""
    failure_message: str = ""
    action: str = ""
    attempt: int = Field(ge=0)
    success: bool = False
    reason: str = ""
    timestamp_wall_s: float = 0.0
    scene_version: int = 0
    reset_generation: int = 0
    details: dict[str, Any] = Field(default_factory=dict)


class StepAttemptModel(_Model):
    attempt: int = Field(ge=0)
    kind: str = ""
    skill_outcome: str = ""
    success: bool = False
    message: str = ""
    grasp_candidate_index: int = -1
    scene_version: int = 0
    reset_generation: int = 0
    wall_s: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class StepExecutionRecordModel(_Model):
    step_index: int = Field(ge=0)
    skill: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    completed: bool = False
    failed: bool = False
    final_outcome: str = ""
    attempts: list[StepAttemptModel] = Field(default_factory=list)
    recovery_actions: list[str] = Field(default_factory=list)
    scene_version_before: int = 0
    scene_version_after: int = 0
    reset_generation: int = 0
    holding_state_before: dict[str, Any] = Field(default_factory=dict)
    holding_state_after: dict[str, Any] = Field(default_factory=dict)
    postcondition_status: str = ""
    postcondition_details: dict[str, Any] = Field(default_factory=dict)
    wall_s: float = 0.0


class VerificationItemModel(_Model):
    kind: str = ""
    name: str = ""
    status: str = ""
    satisfied: bool | None = None
    message: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)


class GoalVerificationResultModel(_Model):
    status: VerificationStatus = VerificationStatus.UNCERTAIN
    verified: bool = False
    skipped: bool = False
    message: str = ""
    observed_scene_id: str = ""
    observed_scene_version: int = 0
    observation_id: str = ""
    reset_generation: int = 0
    freshness: str = ""
    holding_state: dict[str, Any] = Field(default_factory=dict)
    predicates: list[VerificationItemModel] = Field(default_factory=list)
    constraints: list[VerificationItemModel] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ClarificationModel(_Model):
    question: str = ""
    ambiguities: list[AmbiguityModel] = Field(default_factory=list)


class ExecutionResultModel(_Model):
    success: bool = False
    task_id: str = ""
    instruction_id: str = ""
    status: TaskOutcomeStatus = TaskOutcomeStatus.FAILED
    error_code: str = ""
    message: str = ""
    clarification: ClarificationModel = Field(default_factory=ClarificationModel)
    plan: dict[str, Any] = Field(default_factory=dict)
    objective: str = ""
    goal_predicates: list[GoalPredicateModel] = Field(default_factory=list)
    constraints: list[ConstraintModel] = Field(default_factory=list)
    completed_steps: int = 0
    failed_steps: int = 0
    recovery_attempts: int = 0
    successful_recoveries: int = 0
    alternative_grasp_uses: int = 0
    motion_replan_count: int = 0
    symbolic_replan_count: int = 0
    step_records: list[StepExecutionRecordModel] = Field(default_factory=list)
    recovery_records: list[RecoveryRecordModel] = Field(default_factory=list)
    goal_verification: GoalVerificationResultModel = Field(
        default_factory=GoalVerificationResultModel
    )
    safety_outcome: dict[str, Any] = Field(default_factory=dict)
    timing: dict[str, Any] = Field(default_factory=dict)
    budgets: dict[str, Any] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)
    trace_id: str = ""
    trace_path: str = ""
    provenance: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class FeedbackModel(_Model):
    state: str = "RUNNING"
    stage: TaskStage = TaskStage.IDLE
    bt_status: str = ""
    current_skill: str = ""
    step_index: int = -1
    recovery_action: str = ""
    progress: float = 0.0
    failure_reason: str = ""
    message: str = ""
    task_id: str = ""
    instruction_id: str = ""


@dataclass
class ExecutionContext:
    """Strongly isolated per-task blackboard/execution context."""

    task_id: str
    instruction_id: str
    instruction: str
    config: Any
    options: EffectiveExecutionOptions
    budget: BudgetTracker
    started_wall_monotonic: float
    started_sim_s: float | None = None
    plan_model: LlmPlanModel | None = None
    plan_public: dict[str, Any] = field(default_factory=dict)
    objective: str = ""
    goal_predicates: list[GoalPredicateModel] = field(default_factory=list)
    constraints: list[ConstraintModel] = field(default_factory=list)
    initial_plan_steps: list[PlanStep] = field(default_factory=list)
    remaining_steps: list[PlanStep] = field(default_factory=list)
    step_base_index: int = 0
    completed_step_indices: list[int] = field(default_factory=list)
    failed_step_indices: list[int] = field(default_factory=list)
    current_step_index: int = -1
    current_skill: str = ""
    step_records: dict[int, StepExecutionRecordModel] = field(default_factory=dict)
    step_attempts: int = 0
    holding_state: dict[str, Any] = field(default_factory=lambda: {"state": "EMPTY"})
    holding_state_source: str = "unknown"
    holding_state_updated_wall: float | None = None
    scene_graph: SceneGraphModel | None = None
    scene_version: int = 0
    reset_generation: int = 0
    observation_id: str = ""
    scene_received_wall: float | None = None
    scene_received_sim: float | None = None
    initial_scene_snapshot: dict[str, Any] = field(default_factory=dict)
    initial_observation_id: str = ""
    initial_scene_version: int = 0
    last_skill_scene_version: int = 0
    expected_symbolic_state: dict[str, Any] = field(default_factory=dict)
    observed_state: dict[str, Any] = field(default_factory=dict)
    extracted_references: list[dict[str, Any]] = field(default_factory=list)
    extraction_queries: list[str] = field(default_factory=list)
    attempted_grasps: list[AttemptedGraspModel] = field(default_factory=list)
    recovery_records: list[RecoveryRecordModel] = field(default_factory=list)
    recovery_step_offsets: dict[int, int] = field(default_factory=dict)
    planning_repair_count: int = 0
    planning_attempts_count: int = 0
    scene_refresh_attempts: int = 0
    perception_pose_moves: int = 0
    candidate_override: dict[int, int] = field(default_factory=dict)
    failure_code: str = ""
    failure_message: str = ""
    failure_step_index: int | None = None
    cancelled: bool = False
    cancel_reason: str = ""
    cancel_request_monotonic: float | None = None
    cancel_metrics: dict[str, Any] = field(default_factory=dict)
    safety_state: SafetySnapshot = field(default_factory=SafetySnapshot)
    safety_history: list[dict[str, Any]] = field(default_factory=list)
    timings_s: dict[str, float] = field(default_factory=dict)
    stage_timings_s: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    bt_tick_count: int = 0
    bt_tick_total_s: float = 0.0
    bt_build_count: int = 0
    bt_build_total_s: float = 0.0
    last_skill_outcome: SkillCallOutcome | None = None
    last_skill_state: SkillStateOutcome | None = None
    last_postcondition: dict[str, Any] = field(default_factory=dict)
    postcondition_results: list[dict[str, Any]] = field(default_factory=list)
    safe_termination_attempted: bool = False
    safe_termination_result: dict[str, Any] = field(default_factory=dict)
    plan_rebuild_requested: bool = False
    plan_rebuild_reason: str = ""
    final_goal_verification: GoalVerificationResultModel = field(
        default_factory=GoalVerificationResultModel
    )
    warnings: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    # ----------------------------------------------------------- bookkeeping
    def add_timing(self, key: str, seconds: float) -> None:
        self.timings_s[key] = round(self.timings_s.get(key, 0.0) + max(0.0, float(seconds)), 6)

    def increment(self, key: str, amount: int = 1) -> None:
        self.counts[key] = int(self.counts.get(key, 0)) + int(amount)

    def current_step(self) -> PlanStep | None:
        if 0 <= self.current_step_index < len(self.remaining_steps):
            return self.remaining_steps[self.current_step_index]
        return None

    def step_record(self, index: int) -> StepExecutionRecordModel:
        record = self.step_records.get(index)
        if record is None:
            step = self.remaining_steps[index] if 0 <= index < len(self.remaining_steps) else None
            record = StepExecutionRecordModel(
                step_index=int(index),
                skill=str(getattr(step, "skill", "") or ""),
                parameters=(
                    dict(step.parameters.model_dump(mode="json"))
                    if step is not None and hasattr(step.parameters, "model_dump")
                    else {}
                ),
            )
            self.step_records[index] = record
        return record

    def step_wall_elapsed(self, now: float | None = None) -> float:
        now_wall = time.monotonic() if now is None else float(now)
        return max(0.0, now_wall - self.started_wall_monotonic)

    def sim_elapsed(self, now_sim_s: float | None = None) -> float | None:
        if now_sim_s is not None:
            self.budget.update_clock(now_sim_s=now_sim_s)
        if self.started_sim_s is None or self.budget.last_sim_s is None:
            return None
        return round(max(0.0, float(self.budget.last_sim_s) - float(self.started_sim_s)), 4)

    def record_safety(self, snapshot: SafetySnapshot) -> None:
        self.safety_state = snapshot
        entry = snapshot.as_dict()
        if not self.safety_history or self.safety_history[-1].get("state") != entry.get("state"):
            self.safety_history.append(entry)
            self.safety_history = self.safety_history[-32:]

    def next_grasp_candidate(self, step_index: int) -> int:
        attempted = {
            int(item.candidate_index)
            for item in self.attempted_grasps
            if item.step_index == step_index and item.candidate_index >= 0
        }
        attempted.update(
            int(item.candidate_index)
            for item in self.attempted_grasps
            if item.step_index == step_index and item.candidate_index >= 0
        )
        override = self.candidate_override.get(step_index)
        if override is not None and override not in attempted:
            return override
        index = 0
        while index in attempted:
            index += 1
        return index

    def public_context_summary(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "instruction_id": self.instruction_id,
            "instruction": self.instruction[:400],
            "scene_id": str(self.scene_graph.scene_id) if self.scene_graph else "",
            "scene_version": int(self.scene_version),
            "reset_generation": int(self.reset_generation),
            "observation_id": self.observation_id,
            "current_step_index": int(self.current_step_index),
            "current_skill": self.current_skill,
            "completed_step_indices": list(self.completed_step_indices),
            "failed_step_indices": list(self.failed_step_indices),
            "remaining_step_count": len(self.remaining_steps),
            "holding_state": dict(self.holding_state),
            "budgets": self.budget.snapshot(),
            "recovery_count": len(self.recovery_records),
            "attempted_grasps": [item.model_dump(mode="json") for item in self.attempted_grasps],
            "failure_code": self.failure_code,
            "failure_message": self.failure_message[:400],
            "cancelled": bool(self.cancelled),
            "safety": self.safety_state.as_dict(),
            "timings_s": dict(self.timings_s),
            "counts": dict(self.counts),
            "goal_verification": self.final_goal_verification.model_dump(mode="json"),
            "warnings": list(self.warnings),
        }

    def final_remaining_steps_json(self) -> list[dict[str, Any]]:
        return [step.model_dump(mode="json") for step in self.remaining_steps]


__all__ = [
    "AttemptedGraspModel",
    "BudgetTracker",
    "ClarificationModel",
    "EffectiveExecutionOptions",
    "ExecutionContext",
    "ExecutionOptionsRequest",
    "ExecutionResultModel",
    "FeedbackModel",
    "GoalVerificationResultModel",
    "OperationOutcome",
    "PlanCallOutcome",
    "RecoveryAction",
    "RecoveryRecordModel",
    "SafetySnapshot",
    "SceneCallOutcome",
    "SkillCallOutcome",
    "SkillStateOutcome",
    "StepAttemptModel",
    "StepExecutionRecordModel",
    "TaskOutcomeStatus",
    "TaskStage",
    "VerificationItemModel",
    "VerificationStatus",
    "parse_execution_options",
]
