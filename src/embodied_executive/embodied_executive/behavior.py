"""py_trees behavior nodes and deterministic tree construction for task execution.

Tick/termination semantics
--------------------------
* Every behavior node is non-blocking: ``update()`` never waits on a ROS
  action/service. Asynchronous goals progress by polling futures on each tick
  and return ``RUNNING`` until a terminal result is observed.
* The root is a ``py_trees`` ``Parallel(SuccessOnAll)`` composing the
  execution branch and a global supervisor guard (safety, cancellation,
  deadline, reset generation). A guard failure stops the running branch and
  propagates ``INVALID`` termination, which cancels outstanding action goals.
* Each plan step is a memory ``Sequence`` subtree wrapped by a bounded
  ``RecoverySelectorBehavior`` that applies the configured ordered recovery
  policy. Per-step ``Timeout`` decorators bound skill dispatch wall time.
* On ``terminate`` any outstanding operation is cancelled and invalidated; late
  results can never re-enter a terminated step or advance another task.
"""

from __future__ import annotations

import json
import time
from typing import Any, Protocol

import py_trees
from py_trees import common
from py_trees.decorators import Decorator, Retry, Timeout

from .adapters import BaseOperation
from .models import (
    ExecutionContext,
    PlanCallOutcome,
    RecoveryAction,
    SafetySnapshot,
    SkillCallOutcome,
)
from .recovery import RecoveryDecision, RecoveryEngine
from .revalidation import step_queries

Status = common.Status


def _compact_skill_failure_diagnostics(details: Any) -> dict[str, Any]:
    """Bounded, public failure evidence from a catalog skill result."""

    if not isinstance(details, dict):
        return {}
    diagnostics: dict[str, Any] = {}
    placement = details.get("placement_plan")
    if isinstance(placement, dict):
        evidence = placement.get("evidence")
        if isinstance(evidence, dict):
            diagnostics["placement_outcome"] = str(placement.get("outcome", ""))
            for key in (
                "destination_object_id",
                "held_object_id",
                "occupied_region_check",
                "container_fit",
                "floor_world_z_m",
                "interior_source",
                "destination_freshness",
                "container_release_opening",
            ):
                if key in evidence:
                    diagnostics[key] = evidence[key]
    release = details.get("release")
    if isinstance(release, dict):
        diagnostics["release"] = {
            key: release[key]
            for key in (
                "measured_width_m",
                "commanded_open_width_m",
                "previous_width_m",
                "feedback",
            )
            if key in release
        }
    for key in (
        "destination_freshness",
        "destination_object_id",
        "failure_reason",
        "verification",
        "failure",
    ):
        if key not in diagnostics and key in details:
            value = details[key]
            if isinstance(value, (str, int, float, bool)) or value is None:
                diagnostics[key] = value
    try:
        text = json.dumps(diagnostics, sort_keys=True, allow_nan=False, default=str)
    except Exception:  # noqa: BLE001
        return {"unserializable": True}
    if len(text) > 6000:
        return {"truncated": True, "keys": sorted(diagnostics)}
    return diagnostics


class BehaviorRuntime(Protocol):
    """Services the behavior tree uses; implemented by the task executor."""

    recovery_engine: RecoveryEngine

    def now(self) -> float: ...

    def safety_snapshot(self) -> SafetySnapshot: ...

    def update_clock(self, context: ExecutionContext) -> None: ...

    def trace_event(
        self,
        context: ExecutionContext,
        event_type: str,
        *,
        node_path: str = "",
        bt_status: str = "",
        details: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None: ...

    def record_snapshot(
        self, context: ExecutionContext, name: str, tree: Any | None = None
    ) -> str: ...

    def sync_latest_scene(
        self, context: ExecutionContext, *, source: str = "scene_topic"
    ) -> bool: ...

    def scene_usability(self, context: ExecutionContext) -> tuple[bool, str, str]: ...

    def step_nodes_fresh(
        self, context: ExecutionContext, step: Any
    ) -> tuple[bool, list[str], list[str]]: ...

    def start_scene_fetch(self, context: ExecutionContext) -> BaseOperation: ...

    def start_scene_update(
        self,
        context: ExecutionContext,
        *,
        mode: str,
        queries: tuple[str, ...],
        reason: str,
        timeout_s: float,
    ) -> BaseOperation: ...

    def finish_scene_operation(
        self,
        context: ExecutionContext,
        operation: BaseOperation,
        *,
        mode: str,
        queries: tuple[str, ...],
        source: str,
        adopt: bool = True,
    ) -> tuple[bool, str, str]: ...

    def start_skill_state_query(self, context: ExecutionContext) -> BaseOperation: ...

    def finish_skill_state_query(
        self, context: ExecutionContext, operation: BaseOperation
    ) -> tuple[bool, str]: ...

    def precondition_errors(
        self, context: ExecutionContext, step: Any, step_index: int
    ) -> list[dict[str, Any]]: ...

    def start_skill(
        self, context: ExecutionContext, *, step: Any, step_index: int
    ) -> tuple[BaseOperation, dict[str, Any]]: ...

    def finish_skill_operation(
        self, context: ExecutionContext, operation: BaseOperation, *, step: Any, step_index: int
    ) -> tuple[SkillCallOutcome | None, str, str]: ...

    def validate_step(
        self, context: ExecutionContext, step: Any, step_index: int
    ) -> tuple[list[dict[str, Any]], Any]: ...

    def prepare_step_snapshot(
        self, context: ExecutionContext, step: Any, step_index: int
    ) -> None: ...

    def verify_postcondition(
        self,
        context: ExecutionContext,
        *,
        step: Any,
        step_index: int,
        operation: BaseOperation | None = None,
    ) -> tuple[dict[str, Any], bool, str, str]: ...

    def finalize_step(
        self, context: ExecutionContext, step: Any, step_index: int, *, success: bool
    ) -> None: ...

    def start_symbolic_replan(
        self, context: ExecutionContext, *, step_index: int, failure_code: str, failure_message: str
    ) -> BaseOperation: ...

    def finish_symbolic_replan(
        self, context: ExecutionContext, operation: BaseOperation
    ) -> tuple[PlanCallOutcome | None, bool, str, str]: ...

    def start_safe_termination(
        self, context: ExecutionContext, *, reason: str
    ) -> BaseOperation: ...

    def finish_safe_termination(
        self, context: ExecutionContext, operation: BaseOperation
    ) -> tuple[dict[str, Any], bool, str]: ...

    def finish_recovery_operation(
        self,
        context: ExecutionContext,
        operation: BaseOperation,
        *,
        action: RecoveryAction,
        decision: RecoveryDecision,
        step_index: int,
        step: Any,
        mode: str = "",
        queries: tuple[str, ...] = (),
    ) -> tuple[bool, str, dict[str, Any]]: ...

    def register_active_operation(
        self, context: ExecutionContext, operation: BaseOperation
    ) -> None: ...

    def clear_active_operation(
        self, context: ExecutionContext, operation: BaseOperation
    ) -> None: ...

    def set_failure(
        self,
        context: ExecutionContext,
        *,
        code: str,
        message: str,
        step_index: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None: ...

    def emit_feedback(self, context: ExecutionContext) -> None: ...

    def discard_late_result(self, context: ExecutionContext, operation: BaseOperation) -> None: ...


def _poll_operation_with_cancel(
    runtime: BehaviorRuntime,
    context: ExecutionContext,
    operation: BaseOperation,
    *,
    cancel_timeout_s: float,
) -> str:
    """Poll non-blockingly; manage cancellation and bounded cancellation timeout.

    Returns one of ``"running"``, ``"done"``, ``"cancelled"``, ``"timeout"``.
    """

    now = runtime.now()
    if context.cancelled or context.budget.wall_deadline_exceeded(now):
        if not operation.cancel_requested:
            reason = "cancelled" if context.cancelled else "task deadline exceeded"
            operation.cancel(reason)
        if operation.poll(now):
            return "cancelled" if context.cancelled else "timeout"
        if operation.cancel_requested_monotonic is not None:
            waited = now - operation.cancel_requested_monotonic
            if waited > cancel_timeout_s:
                runtime.discard_late_result(context, operation)
                return "cancelled" if context.cancelled else "timeout"
        return "running"
    if operation.poll(now):
        return "done"
    if operation.deadline_exceeded(now):
        if not operation.cancel_requested:
            operation.cancel("operation deadline exceeded")
        if operation.poll(now):
            return "timeout"
        if operation.cancel_requested_monotonic is not None:
            waited = now - operation.cancel_requested_monotonic
            if waited > cancel_timeout_s:
                runtime.discard_late_result(context, operation)
                return "timeout"
        return "running"
    return "running"


class CheckSafetyBehavior(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name: str,
        *,
        context: ExecutionContext,
        config: Any,
        runtime: BehaviorRuntime,
        step_index: int,
    ) -> None:
        super().__init__(name)
        self.context = context
        self.config = config
        self.runtime = runtime
        self.step_index = int(step_index)

    def update(self) -> Status:
        context = self.context
        runtime = self.runtime
        now = runtime.now()
        runtime.update_clock(context)
        if context.cancelled:
            runtime.set_failure(
                context,
                code="CANCELLED",
                message=context.cancel_reason or "cancelled",
                step_index=self.step_index,
            )
            return Status.FAILURE
        if context.budget.wall_deadline_exceeded(now) or context.budget.sim_deadline_exceeded():
            runtime.set_failure(
                context,
                code="DEADLINE_EXCEEDED",
                message="task deadline exceeded before step execution",
                step_index=self.step_index,
            )
            return Status.FAILURE
        snapshot = runtime.safety_snapshot()
        context.record_safety(snapshot)
        if snapshot.estop_engaged or snapshot.state == "ESTOP":
            runtime.set_failure(
                context,
                code="ESTOPPED",
                message=f"emergency stop latched: {snapshot.message}",
                step_index=self.step_index,
                details=snapshot.as_dict(),
            )
            return Status.FAILURE
        if not snapshot.fresh:
            runtime.set_failure(
                context,
                code="SAFETY_STALE",
                message="safety status is stale or unavailable",
                step_index=self.step_index,
                details=snapshot.as_dict(),
            )
            return Status.FAILURE
        if snapshot.state != "NOMINAL" or snapshot.active_faults:
            runtime.set_failure(
                context,
                code="SAFETY_NOT_NOMINAL",
                message=(f"safety state {snapshot.state} faults={list(snapshot.active_faults)}"),
                step_index=self.step_index,
                details=snapshot.as_dict(),
            )
            return Status.FAILURE
        if self.config.options.require_safety_monitor_status:
            if not snapshot.monitor_permits:
                if not snapshot.monitor_fresh:
                    code = "SAFETY_STALE"
                    message = "independent safety monitor status is stale or unavailable"
                elif snapshot.monitor_state == "ESTOP":
                    code = "ESTOPPED"
                    message = "independent safety monitor reports latched emergency stop"
                else:
                    code = "SAFETY_NOT_NOMINAL"
                    message = (
                        f"independent safety monitor state {snapshot.monitor_state} "
                        f"faults={list(snapshot.monitor_active_faults)}"
                    )
                runtime.set_failure(
                    context,
                    code=code,
                    message=message,
                    step_index=self.step_index,
                    details=snapshot.as_dict(),
                )
                return Status.FAILURE
        latest_generation = runtime.safety_snapshot().reset_generation
        if (
            latest_generation is not None
            and context.extra.get("scene_initialized")
            and int(latest_generation) != int(context.reset_generation)
        ):
            runtime.set_failure(
                context,
                code="RESET_INVALIDATED",
                message=(
                    f"simulator reset generation changed {context.reset_generation}->"
                    f"{latest_generation}"
                ),
                step_index=self.step_index,
            )
            return Status.FAILURE
        return Status.SUCCESS


class CheckPreconditionsBehavior(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name: str,
        *,
        context: ExecutionContext,
        config: Any,
        runtime: BehaviorRuntime,
        step: Any,
        step_index: int,
    ) -> None:
        super().__init__(name)
        self.context = context
        self.config = config
        self.runtime = runtime
        self.step = step
        self.step_index = int(step_index)
        self._operation: BaseOperation | None = None
        self._state_checked = False

    def initialise(self) -> None:
        self._operation = None
        self._state_checked = False

    def terminate(self, new_status: Status) -> None:
        if self._operation is not None and not self._operation.done:
            self._operation.cancel("precondition check terminated")
            self.runtime.discard_late_result(self.context, self._operation)
        self._operation = None

    def update(self) -> Status:
        context = self.context
        runtime = self.runtime
        if self._operation is None and not self._state_checked:
            self._operation = runtime.start_skill_state_query(context)
            runtime.register_active_operation(context, self._operation)
            return Status.RUNNING
        if self._operation is not None:
            state = _poll_operation_with_cancel(
                runtime,
                context,
                self._operation,
                cancel_timeout_s=float(self.config.budgets.action_cancel_timeout_s),
            )
            if state == "running":
                return Status.RUNNING
            if state in ("cancelled", "timeout"):
                context.cancelled = context.cancelled or state == "cancelled"
                runtime.set_failure(
                    context,
                    code="CANCELLED" if state == "cancelled" else "DEADLINE_EXCEEDED",
                    message="cancelled while querying skill holding state"
                    if state == "cancelled"
                    else "deadline while querying skill holding state",
                    step_index=self.step_index,
                )
                return Status.FAILURE
            ok, error = runtime.finish_skill_state_query(context, self._operation)
            runtime.clear_active_operation(context, self._operation)
            self._operation = None
            if not ok:
                if context.holding_state_source == "unknown":
                    runtime.set_failure(
                        context,
                        code="PRECONDITION_FAILED",
                        message=f"unable to reconcile holding state: {error}",
                        step_index=self.step_index,
                    )
                    return Status.FAILURE
                context.warnings.append(f"skill state query fallback: {error}")
            self._state_checked = True
        errors = runtime.precondition_errors(context, self.step, self.step_index)
        if errors:
            first = errors[0]
            raw_code = str(first.get("code", "PRECONDITION_FAILED"))
            code = _map_validation_code(raw_code)
            runtime.set_failure(
                context,
                code=code,
                message=str(first.get("message", "precondition failed")),
                step_index=self.step_index,
                details={"errors": errors},
            )
            return Status.FAILURE
        return Status.SUCCESS


def _map_validation_code(code: str) -> str:
    mapping = {
        "OBJECT_NOT_FOUND": "OBJECT_NOT_FOUND",
        "STALE_SCENE": "STALE_SCENE",
        "SCENE_CHANGED": "SCENE_CHANGED",
        "SCENE_NOT_USABLE": "SCENE_NOT_USABLE",
        "RESET_INVALIDATED": "RESET_INVALIDATED",
        "PROHIBITED_DESTINATION": "CONSTRAINT_VIOLATED",
        "PROTECTED_OBJECT_MOVE": "CONSTRAINT_VIOLATED",
        "CONSTRAINT_VIOLATION": "CONSTRAINT_VIOLATED",
        "HOLDING_STATE_UNCERTAIN": "INVALID_STATE",
        "INVALID_PARAMETERS": "INVALID_PARAMETERS",
        "UNKNOWN_SKILL": "UNKNOWN_SKILL",
        "GRIPPER_NOT_EMPTY": "INVALID_STATE",
        "NOT_HOLDING": "INVALID_STATE",
    }
    return mapping.get(str(code), "PRECONDITION_FAILED")


class CachedSceneFreshBehavior(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name: str,
        *,
        context: ExecutionContext,
        config: Any,
        runtime: BehaviorRuntime,
        step: Any,
    ) -> None:
        super().__init__(name)
        self.context = context
        self.config = config
        self.runtime = runtime
        self.step = step

    def update(self) -> Status:
        context = self.context
        runtime = self.runtime
        runtime.update_clock(context)
        runtime.sync_latest_scene(context, source="scene_topic_cache")
        usable, code, message = runtime.scene_usability(context)
        if not usable:
            context.extra["scene_issue"] = {"code": code, "message": message}
            return Status.FAILURE
        nodes_fresh, missing_ids, stale_ids = runtime.step_nodes_fresh(context, self.step)
        if not nodes_fresh:
            context.extra["scene_issue"] = {
                "code": "STALE_OBJECT_BINDINGS",
                "message": f"required step objects not freshly observed: "
                f"missing={missing_ids} stale={stale_ids}",
                "missing": missing_ids,
                "stale": stale_ids,
            }
            return Status.FAILURE
        context.extra["scene_issue"] = {}
        return Status.SUCCESS


class RefreshSceneBehavior(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name: str,
        *,
        context: ExecutionContext,
        config: Any,
        runtime: BehaviorRuntime,
        step: Any,
        step_index: int,
    ) -> None:
        super().__init__(name)
        self.context = context
        self.config = config
        self.runtime = runtime
        self.step = step
        self.step_index = int(step_index)
        self._operation: BaseOperation | None = None
        self._mode = ""
        self._queries: tuple[str, ...] = ()

    def initialise(self) -> None:
        self._operation = None
        self._mode = ""
        self._queries = ()

    def terminate(self, new_status: Status) -> None:
        if self._operation is not None and not self._operation.done:
            self._operation.cancel("scene refresh behavior terminated")
            self.runtime.discard_late_result(self.context, self._operation)
        self._operation = None

    def update(self) -> Status:
        context = self.context
        runtime = self.runtime
        if self._operation is None:
            if context.budget.remaining("scene_refresh_requests") <= 0:
                runtime.set_failure(
                    context,
                    code="STALE_SCENE",
                    message="scene refresh budget exhausted",
                    step_index=self.step_index,
                )
                return Status.FAILURE
            if not context.budget.consume("scene_refresh_requests", action="step_scene_refresh"):
                runtime.set_failure(
                    context,
                    code="STALE_SCENE",
                    message="scene refresh budget exhausted",
                    step_index=self.step_index,
                )
                return Status.FAILURE
            context.scene_refresh_attempts += 1
            issue = dict(context.extra.get("scene_issue") or {})
            queries = list(step_queries(context, self.step))
            extra_queries = list(issue.get("missing") or []) + list(issue.get("stale") or [])
            # Convert object ids to query phrases using current composite graph.
            if context.scene_graph is not None and extra_queries:
                for object_id in extra_queries:
                    node = context.scene_graph.object_by_id(str(object_id))
                    if node is not None:
                        from embodied_skills.eligibility import target_query_phrase

                        phrase = target_query_phrase(node)
                        if phrase and phrase not in queries:
                            queries.append(phrase)
            mode = "TARGETED" if queries else "INVENTORY"
            self._mode = mode
            self._queries = tuple(queries[:8])
            self._operation = runtime.start_scene_update(
                context,
                mode=mode,
                queries=self._queries,
                reason=f"executive_step_{self.step_index}_scene_refresh",
                timeout_s=min(
                    float(self.config.budgets.scene_refresh_timeout_s),
                    max(5.0, context.budget.remaining_wall_s() - 1.0),
                ),
            )
            runtime.register_active_operation(context, self._operation)
            context.extra["scene_refresh_requests"] = (
                int(context.extra.get("scene_refresh_requests", 0)) + 1
            )
            context.increment("scene_refresh_requests")
            runtime.trace_event(
                context,
                "scene_refresh_started",
                node_path=self.name,
                details={
                    "mode": mode,
                    "queries": list(self._queries),
                    "reason": f"step_{self.step_index}",
                    "trigger": issue,
                },
            )
            return Status.RUNNING
        state = _poll_operation_with_cancel(
            runtime,
            context,
            self._operation,
            cancel_timeout_s=float(self.config.budgets.action_cancel_timeout_s),
        )
        if state == "running":
            return Status.RUNNING
        operation = self._operation
        self._operation = None
        if state in ("cancelled", "timeout"):
            runtime.clear_active_operation(context, operation)
            context.cancelled = context.cancelled or state == "cancelled"
            timeout_code = (
                "DEADLINE_EXCEEDED"
                if context.budget.wall_deadline_exceeded(time.monotonic())
                else "TIMEOUT"
            )
            runtime.set_failure(
                context,
                code="CANCELLED" if state == "cancelled" else timeout_code,
                message="scene refresh cancelled"
                if state == "cancelled"
                else "scene refresh cancelled after timeout",
                step_index=self.step_index,
            )
            return Status.FAILURE
        ok, code, message = runtime.finish_scene_operation(
            context,
            operation,
            mode=self._mode,
            queries=self._queries,
            source="executive_step_refresh",
        )
        runtime.clear_active_operation(context, operation)
        if not ok:
            runtime.set_failure(
                context,
                code=_map_scene_failure(code),
                message=message,
                step_index=self.step_index,
                details={"failure_code": code},
            )
            return Status.FAILURE
        return Status.SUCCESS


def _map_scene_failure(code: str) -> str:
    upper = str(code or "").upper()
    if upper in ("STALE_SCENE", "STALE_OBSERVATION"):
        return "STALE_SCENE"
    if upper in ("SCENE_CHANGED", "OBSERVATION_IDENTITY_MISMATCH"):
        return "SCENE_CHANGED"
    if upper in ("RESET_INVALIDATED", "RESET_GENERATION_CHANGED"):
        return "RESET_INVALIDATED"
    if upper in ("CANCELLED", "CANCELED"):
        return "CANCELLED"
    if upper in ("TIMEOUT", "PERCEPTION_TIMEOUT"):
        return "TIMEOUT"
    if upper in ("SCENE_NOT_USABLE", "SCENE_NOT_LIVE", "SCENE_NOT_AVAILABLE"):
        return "SCENE_NOT_USABLE"
    return "SCENE_NOT_USABLE"


def build_ensure_fresh_scene(
    *,
    context: ExecutionContext,
    config: Any,
    runtime: BehaviorRuntime,
    step: Any,
    step_index: int,
) -> py_trees.behaviour.Behaviour:
    cached = CachedSceneFreshBehavior(
        f"check_cached_scene_{step_index}",
        context=context,
        config=config,
        runtime=runtime,
        step=step,
    )
    refresh = RefreshSceneBehavior(
        f"refresh_scene_{step_index}",
        context=context,
        config=config,
        runtime=runtime,
        step=step,
        step_index=step_index,
    )
    retry = Retry(
        name=f"refresh_scene_retry_{step_index}",
        child=refresh,
        num_failures=max(1, min(2, int(config.options.max_initial_observation_attempts))),
    )
    return py_trees.composites.Selector(
        name=f"ensure_fresh_scene_{step_index}",
        memory=True,
        children=[cached, retry],
    )


class ValidateStepBehavior(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name: str,
        *,
        context: ExecutionContext,
        config: Any,
        runtime: BehaviorRuntime,
        step: Any,
        step_index: int,
    ) -> None:
        super().__init__(name)
        self.context = context
        self.config = config
        self.runtime = runtime
        self.step = step
        self.step_index = int(step_index)
        self._validated = False

    def initialise(self) -> None:
        self._validated = False

    def update(self) -> Status:
        if self._validated:
            return Status.SUCCESS
        context = self.context
        runtime = self.runtime
        runtime.sync_latest_scene(context, source="scene_topic_cache")
        usable, code, message = runtime.scene_usability(context)
        if not usable:
            runtime.set_failure(
                context,
                code=_map_scene_failure(code),
                message=message,
                step_index=self.step_index,
            )
            return Status.FAILURE
        errors, _symbolic = runtime.validate_step(context, self.step, self.step_index)
        if errors:
            first = errors[0]
            runtime.set_failure(
                context,
                code=_map_validation_code(str(first.get("code", "REVALIDATION_FAILED"))),
                message=str(first.get("message", "step revalidation failed")),
                step_index=self.step_index,
                details={"errors": errors},
            )
            return Status.FAILURE
        runtime.prepare_step_snapshot(context, self.step, self.step_index)
        self._validated = True
        runtime.trace_event(
            context,
            "step_validated",
            node_path=self.name,
            skill=str(getattr(self.step, "skill", "")),
            details={"step_index": self.step_index},
        )
        return Status.SUCCESS


class ExecuteSkillBehavior(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name: str,
        *,
        context: ExecutionContext,
        config: Any,
        runtime: BehaviorRuntime,
        step: Any,
        step_index: int,
    ) -> None:
        super().__init__(name)
        self.context = context
        self.config = config
        self.runtime = runtime
        self.step = step
        self.step_index = int(step_index)
        self._operation: BaseOperation | None = None
        self._dispatched = False
        self._dispatch_info: dict[str, Any] = {}
        self._cancelled_for_cleanup = False

    def initialise(self) -> None:
        self._operation = None
        self._dispatched = False
        self._dispatch_info = {}
        self._cancelled_for_cleanup = False

    def terminate(self, new_status: Status) -> None:
        if self._operation is not None and not self._operation.done:
            if not self._operation.cancel_requested:
                self._operation.cancel("skill behavior terminated")
            self.runtime.discard_late_result(self.context, self._operation)
        self._operation = None

    def update(self) -> Status:
        context = self.context
        runtime = self.runtime
        if not self._dispatched:
            if context.cancelled:
                runtime.set_failure(
                    context,
                    code="CANCELLED",
                    message=context.cancel_reason or "cancelled before skill dispatch",
                    step_index=self.step_index,
                )
                return Status.FAILURE
            if not context.budget.consume("executed_steps", action="skill_dispatch"):
                runtime.set_failure(
                    context,
                    code="BUDGET_EXHAUSTED",
                    message="maximum executed skill step budget exhausted",
                    step_index=self.step_index,
                )
                return Status.FAILURE
            self._operation, self._dispatch_info = runtime.start_skill(
                context, step=self.step, step_index=self.step_index
            )
            runtime.register_active_operation(context, self._operation)
            self._dispatched = True
            self.context.extra["step_started_wall"] = {
                **dict(self.context.extra.get("step_started_wall") or {}),
                str(self.step_index): time.monotonic(),
            }
            runtime.emit_feedback(context)
            runtime.trace_event(
                context,
                "skill_dispatched",
                node_path=self.name,
                skill=str(getattr(self.step, "skill", "")),
                details={
                    "step_index": self.step_index,
                    "action_id": self._operation.action_id,
                    **self._dispatch_info,
                },
            )
            return Status.RUNNING
        assert self._operation is not None
        state = _poll_operation_with_cancel(
            runtime,
            context,
            self._operation,
            cancel_timeout_s=float(self.config.budgets.action_cancel_timeout_s),
        )
        if state == "running":
            return Status.RUNNING
        operation = self._operation
        self._operation = None
        if state in ("cancelled", "timeout"):
            runtime.clear_active_operation(context, operation)
            cancelled = context.cancelled or state == "cancelled"
            context.cancelled = context.cancelled or cancelled
            if cancelled:
                runtime.set_failure(
                    context,
                    code="CANCELLED",
                    message=context.cancel_reason or "skill cancelled",
                    step_index=self.step_index,
                )
            else:
                task_deadline = context.budget.wall_deadline_exceeded(time.monotonic())
                runtime.set_failure(
                    context,
                    code="DEADLINE_EXCEEDED" if task_deadline else "TIMEOUT",
                    message=(
                        "task deadline exceeded while skill was active"
                        if task_deadline
                        else "skill action timed out"
                    ),
                    step_index=self.step_index,
                )
            return Status.FAILURE
        outcome, error_code, error_message = runtime.finish_skill_operation(
            context, operation, step=self.step, step_index=self.step_index
        )
        runtime.clear_active_operation(context, operation)
        if outcome is None:
            runtime.set_failure(
                context,
                code=_map_validation_code(error_code or "EXECUTION_FAILED"),
                message=error_message or "skill action produced no result",
                step_index=self.step_index,
            )
            return Status.FAILURE
        runtime.emit_feedback(context)
        mode = self._dispatch_info.get("mode", "")
        if context.plan_rebuild_requested:
            return Status.FAILURE
        if outcome.success and outcome.outcome == "SUCCESS":
            context.extra["last_skill_outcome"] = outcome
            context.extra["skill_succeeded_step"] = int(self.step_index)
            context.extra["postcondition_failed_step"] = None
            runtime.trace_event(
                context,
                "skill_result",
                node_path=self.name,
                skill=outcome.skill_name or str(getattr(self.step, "skill", "")),
                outcome=outcome.outcome,
                details={
                    "step_index": self.step_index,
                    "mode": mode,
                    "wall_s": outcome.wall_s,
                    "scene_version": outcome.scene_version,
                    "reset_generation": outcome.reset_generation,
                },
            )
            return Status.SUCCESS
        failure_code = outcome.outcome or error_code or "EXECUTION_FAILED"
        if failure_code == "CANCELLED" or outcome.cancelled:
            context.cancelled = True
            failure_code = "CANCELLED"
        if outcome.timed_out:
            failure_code = "TIMEOUT"
        context.extra["last_skill_outcome"] = outcome
        runtime.trace_event(
            context,
            "skill_result",
            node_path=self.name,
            skill=outcome.skill_name or str(getattr(self.step, "skill", "")),
            outcome=outcome.outcome,
            details={
                "step_index": self.step_index,
                "success": False,
                "message": outcome.message,
                "wall_s": outcome.wall_s,
                "cancel_ack_s": outcome.cancel_ack_s,
                "cancel_result_s": outcome.cancel_result_s,
                "failure_diagnostics": _compact_skill_failure_diagnostics(outcome.details),
            },
        )
        runtime.set_failure(
            context,
            code=failure_code,
            message=outcome.message or error_message or f"skill outcome {failure_code}",
            step_index=self.step_index,
            details={
                "skill_outcome": outcome.outcome,
                "scene_version": outcome.scene_version,
                "reset_generation": outcome.reset_generation,
            },
        )
        return Status.FAILURE


class VerifyPostconditionsBehavior(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name: str,
        *,
        context: ExecutionContext,
        config: Any,
        runtime: BehaviorRuntime,
        step: Any,
        step_index: int,
    ) -> None:
        super().__init__(name)
        self.context = context
        self.config = config
        self.runtime = runtime
        self.step = step
        self.step_index = int(step_index)
        self._operation: BaseOperation | None = None
        self._mode = ""
        self._queries: tuple[str, ...] = ()
        self._refresh_used = False
        self._verify_attempted = False

    def initialise(self) -> None:
        self._operation = None
        self._mode = ""
        self._queries = ()
        self._refresh_used = False
        self._verify_attempted = False

    def terminate(self, new_status: Status) -> None:
        if self._operation is not None and not self._operation.done:
            self._operation.cancel("postcondition verification terminated")
            self.runtime.discard_late_result(self.context, self._operation)
        self._operation = None

    def update(self) -> Status:
        context = self.context
        config = self.config
        runtime = self.runtime
        if not context.options.closed_loop_verification:
            result, ok, code, message = runtime.verify_postcondition(
                context, step=self.step, step_index=self.step_index
            )
            context.last_postcondition = result
            record = context.step_record(self.step_index)
            record.postcondition_status = str(result.get("status", "SKIPPED_UNVERIFIED"))
            record.postcondition_details = dict(result)
            runtime.trace_event(
                context,
                "postcondition_skipped",
                node_path=self.name,
                skill=str(getattr(self.step, "skill", "")),
                details=result,
            )
            return Status.SUCCESS
        if self._operation is None and not self._verify_attempted:
            self._operation = runtime.start_scene_fetch(context)
            runtime.register_active_operation(context, self._operation)
            return Status.RUNNING
        if self._operation is not None:
            state = _poll_operation_with_cancel(
                runtime,
                context,
                self._operation,
                cancel_timeout_s=float(config.budgets.action_cancel_timeout_s),
            )
            if state == "running":
                return Status.RUNNING
            operation = self._operation
            self._operation = None
            if state in ("cancelled", "timeout"):
                runtime.clear_active_operation(context, operation)
                context.cancelled = context.cancelled or state == "cancelled"
                timeout_code = (
                    "DEADLINE_EXCEEDED"
                    if context.budget.wall_deadline_exceeded(time.monotonic())
                    else "TIMEOUT"
                )
                runtime.set_failure(
                    context,
                    code="CANCELLED" if state == "cancelled" else timeout_code,
                    message="postcondition observation cancelled/timed out",
                    step_index=self.step_index,
                )
                return Status.FAILURE
            ok_scene, code, message = runtime.finish_scene_operation(
                context,
                operation,
                mode=self._mode or "SERVICE_FETCH",
                queries=self._queries,
                source=("postcondition_fetch" if not self._mode else "postcondition_refresh"),
                adopt=True,
            )
            runtime.clear_active_operation(context, operation)
            if not ok_scene:
                # Keep latest known graph; verification will report uncertainty.
                context.warnings.append(f"postcondition scene fetch failed: {code} {message}")
        if self._verify_attempted:
            # scene fetch returned; verify below
            pass
        if not self._verify_attempted:
            record = context.step_record(self.step_index)
            scene_version = int(context.scene_version)
            observation_id = str(context.observation_id)
            fresh_for_step = scene_version > int(
                record.scene_version_before
            ) or observation_id != str(
                context.extra.get("step_observation_before", {}).get(
                    str(self.step_index), observation_id
                )
            )
            skill_name = str(getattr(self.step, "skill", ""))
            observation_skills = {"pick", "grasp", "place", "stack", "push"}
            last_skill_outcome = context.extra.get("last_skill_outcome")
            last_skill_details = (
                getattr(last_skill_outcome, "details", {}) if last_skill_outcome is not None else {}
            )
            if not isinstance(last_skill_details, dict):
                last_skill_details = {}
            verification_mode = str(last_skill_details.get("verification_mode", "")).lower()
            proprioceptive_pick_verified = bool(
                skill_name == "pick"
                and not bool(config.options.held_grasp_visual_verification)
                and last_skill_outcome is not None
                and bool(getattr(last_skill_outcome, "success", False))
                and str(getattr(last_skill_outcome, "outcome", "")) == "SUCCESS"
                and (not verification_mode or verification_mode.startswith("proprioceptive"))
                and not bool(last_skill_details.get("visual_confirmation", False))
            )
            if (
                skill_name in observation_skills
                and not fresh_for_step
                and not proprioceptive_pick_verified
                and not self._refresh_used
                and context.budget.remaining("scene_refresh_requests") > 0
            ):
                queries = step_queries(context, self.step)
                mode = "TARGETED" if queries else "INVENTORY"
                if not context.budget.consume(
                    "scene_refresh_requests", action="postcondition_scene_refresh"
                ):
                    self._verify_attempted = True
                else:
                    context.scene_refresh_attempts += 1
                    self._mode = mode
                    self._queries = queries
                    self._refresh_used = True
                    self._operation = runtime.start_scene_update(
                        context,
                        mode=mode,
                        queries=queries,
                        reason=f"executive_postcondition_{self.step_index}",
                        timeout_s=min(
                            float(config.budgets.scene_refresh_timeout_s),
                            max(5.0, context.budget.remaining_wall_s() - 1.0),
                        ),
                    )
                    runtime.register_active_operation(context, self._operation)
                    return Status.RUNNING
            if self._refresh_used and not self._verify_attempted:
                # first fetch happened before refresh; fetch/refresh result is already
                # processed through operation completion path below
                pass
            result, ok, code, message = runtime.verify_postcondition(
                context, step=self.step, step_index=self.step_index
            )
            context.last_postcondition = result
            record = context.step_record(self.step_index)
            record.postcondition_status = str(result.get("status", "UNCERTAIN"))
            record.postcondition_details = dict(result)
            self._verify_attempted = True
            runtime.trace_event(
                context,
                "postcondition_result",
                node_path=self.name,
                skill=skill_name,
                outcome=str(result.get("status", "")),
                details=result,
            )
            if result.get("status") == "VERIFIED":
                return Status.SUCCESS
            context.extra["postcondition_failed_step"] = int(self.step_index)
            runtime.set_failure(
                context,
                code=code or "VERIFICATION_INCONCLUSIVE",
                message=message or str(result.get("message", "postcondition not verified")),
                step_index=self.step_index,
                details=result,
            )
            return Status.FAILURE
        return Status.SUCCESS


class UpdateExecutionContextBehavior(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name: str,
        *,
        context: ExecutionContext,
        config: Any,
        runtime: BehaviorRuntime,
        step: Any,
        step_index: int,
    ) -> None:
        super().__init__(name)
        self.context = context
        self.config = config
        self.runtime = runtime
        self.step = step
        self.step_index = int(step_index)
        self._updated = False

    def initialise(self) -> None:
        self._updated = False

    def update(self) -> Status:
        if self._updated:
            return Status.SUCCESS
        self.runtime.finalize_step(self.context, self.step, self.step_index, success=True)
        self._updated = True
        return Status.SUCCESS


class RecoverySelectorBehavior(py_trees.behaviour.Behaviour):
    """Bounded recovery selector wrapping one step-attempt subtree."""

    def __init__(
        self,
        name: str,
        *,
        child: py_trees.behaviour.Behaviour,
        context: ExecutionContext,
        config: Any,
        runtime: BehaviorRuntime,
        step: Any,
        step_index: int,
    ) -> None:
        super().__init__(name)
        self._step_child = child
        self.children = [child]
        child.parent = self
        self.context = context
        self.config = config
        self.runtime = runtime
        self.step = step
        self.step_index = int(step_index)
        self._operation: BaseOperation | None = None
        self._decision: RecoveryDecision | None = None
        self._retry_after: float | None = None
        self._pending_refresh_mode = ""
        self._pending_refresh_queries: tuple[str, ...] = ()
        self._recovery_in_flight = False
        self._post_skill_failed = False

    def initialise(self) -> None:
        if self._step_child.status != Status.INVALID:
            self._step_child.stop(Status.INVALID)
        self._operation = None
        self._decision = None
        self._retry_after = None
        self._pending_refresh_mode = ""
        self._pending_refresh_queries = ()
        self._recovery_in_flight = False
        self.context.extra.pop("active_recovery_action", None)

    def terminate(self, new_status: Status) -> None:
        if self._operation is not None and not self._operation.done:
            self._operation.cancel("recovery selector terminated")
            self.runtime.discard_late_result(self.context, self._operation)
        self._operation = None
        self._recovery_in_flight = False
        self.context.extra.pop("active_recovery_action", None)
        if self._step_child.status == Status.RUNNING:
            self._step_child.stop(Status.INVALID)

    # ------------------------------------------------------------------ tick
    def update(
        self,
    ) -> Status:  # pragma: no cover - tick() is overridden for custom composite logic
        return Status.RUNNING

    def tick(self):
        if self.status != Status.RUNNING:
            self.initialise()
        yield from self._tick_body()
        if self.status != Status.RUNNING:
            self.stop(self.status)
        yield self

    def _tick_body(self) -> Any:
        context = self.context
        runtime = self.runtime
        if self._operation is not None:
            self._poll_recovery_operation()
            return
        if self._retry_after is not None:
            if runtime.now() < self._retry_after:
                self.status = Status.RUNNING
                return
            self._retry_after = None
        yield from self._step_child.tick()
        child_status = self._step_child.status
        if child_status == Status.RUNNING:
            self.status = Status.RUNNING
            return
        if child_status == Status.SUCCESS:
            runtime.recovery_engine.mark_step_success(context, self.step_index)
            self.status = Status.SUCCESS
            return
        # Child failed: check cancellation/rebuild first.
        if context.plan_rebuild_requested:
            self.status = Status.FAILURE
            return
        if context.cancelled:
            context.failure_code = "CANCELLED"
            context.failure_message = context.cancel_reason or "cancelled"
            self.status = Status.FAILURE
            return
        if not context.failure_code:
            runtime.set_failure(
                context,
                code="TIMEOUT",
                message="step attempt failed without typed failure (deadline/timeout)",
                step_index=self.step_index,
            )
        self._post_skill_failed = bool(
            context.extra.get("skill_succeeded_step") == self.step_index
            and context.extra.get("postcondition_failed_step") == self.step_index
        )
        self._choose_and_start_recovery()
        if self.status != Status.FAILURE:
            self.status = Status.RUNNING

    def _choose_and_start_recovery(self) -> None:
        context = self.context
        runtime = self.runtime
        config = self.config
        failure_code = context.failure_code or "EXECUTION_FAILED"
        failure_message = context.failure_message
        skill_name = str(getattr(self.step, "skill", ""))
        # A recovery attempt failed -> keep evaluating the chain until an action
        # starts or the chain terminates.
        while True:
            decision = runtime.recovery_engine.decide_step_recovery(
                context,
                step_index=self.step_index,
                skill_name=skill_name,
                failure_code=failure_code,
                failure_message=failure_message,
            )
            action = decision.action
            if action in (
                RecoveryAction.SAFE_TERMINATE,
                RecoveryAction.FAIL,
                RecoveryAction.CLARIFY,
            ):
                if action is RecoveryAction.CLARIFY:
                    context.extra["task_outcome_override"] = {
                        "status": "NEEDS_CLARIFICATION",
                        "message": "clarification required: " + failure_message,
                        "question": (
                            f"The instruction could not be completed safely ({failure_code}). "
                            f"Please clarify the intended object or destination."
                        ),
                        "ambiguities": [],
                    }
                    self.status = Status.FAILURE
                    return
                if action is RecoveryAction.FAIL:
                    self.status = Status.FAILURE
                    return
                # SAFE_TERMINATE executes explicitly gated termination policy.
                operation = runtime.start_safe_termination(
                    context, reason=f"{failure_code}: {failure_message}"
                )
                self._operation = operation
                self._decision = decision
                self._recovery_in_flight = True
                context.extra["active_recovery_action"] = action.value
                runtime.register_active_operation(context, operation)
                self._pending_refresh_mode = "SAFE_TERMINATE"
                runtime.trace_event(
                    context,
                    "recovery_started",
                    node_path=self.name,
                    skill=skill_name,
                    recovery_action=action.value,
                    details={
                        "step_index": self.step_index,
                        "failure_code": failure_code,
                        "failure_message": failure_message[:400],
                        "chain": list(decision.chain),
                        "reason": decision.reason,
                    },
                )
                return
            # Check global recovery action budget.
            if not context.budget.consume("recovery_actions", action=action.value):
                runtime.recovery_engine.record(
                    context,
                    step_index=self.step_index,
                    action=action.value,
                    failure_code=failure_code,
                    failure_message=failure_message,
                    success=False,
                    reason="global recovery action budget exhausted",
                )
                # Fall through to terminal safe termination next loop via engine
                # (decision now returns SAFE_TERMINATE when budget exhausted).
                # Guard against infinite loop if engine still returns actions.
                decision_next = runtime.recovery_engine.decide_step_recovery(
                    context,
                    step_index=self.step_index,
                    skill_name=skill_name,
                    failure_code=failure_code,
                    failure_message=failure_message,
                )
                if decision_next.action in (RecoveryAction.SAFE_TERMINATE, RecoveryAction.FAIL):
                    action = decision_next.action
                    if action is RecoveryAction.FAIL:
                        self.status = Status.FAILURE
                        return
                    operation = runtime.start_safe_termination(
                        context, reason=f"{failure_code}: {failure_message}"
                    )
                    self._operation = operation
                    self._decision = decision_next
                    self._recovery_in_flight = True
                    context.extra["active_recovery_action"] = action.value
                    runtime.register_active_operation(context, operation)
                    return
                self.status = Status.FAILURE
                return
            self._decision = decision
            context.extra["active_recovery_action"] = action.value
            runtime.trace_event(
                context,
                "recovery_started",
                node_path=self.name,
                skill=skill_name,
                recovery_action=action.value,
                details={
                    "step_index": self.step_index,
                    "failure_code": failure_code,
                    "chain": list(decision.chain),
                    "cursor": decision.cursor,
                    "reason": decision.reason,
                },
            )
            if action is RecoveryAction.RETRY:
                if not context.budget.consume(
                    "retries", step_index=self.step_index, action="step_retry"
                ):
                    runtime.recovery_engine.record(
                        context,
                        step_index=self.step_index,
                        action=action.value,
                        failure_code=failure_code,
                        failure_message=failure_message,
                        success=False,
                        reason="retry budget exhausted at dispatch",
                    )
                    context.extra.pop("active_recovery_action", None)
                    # Force next decision to move past the retry action.
                    runtime.recovery_engine.decide_step_recovery(
                        context,
                        step_index=self.step_index,
                        skill_name=skill_name,
                        failure_code=failure_code,
                        failure_message=failure_message,
                    )
                    continue
                if self._post_skill_failed:
                    result, reverified, code, message = runtime.verify_postcondition(
                        context, step=self.step, step_index=self.step_index
                    )
                    context.last_postcondition = result
                    record = context.step_record(self.step_index)
                    record.postcondition_status = str(result.get("status", "UNCERTAIN"))
                    record.postcondition_details = dict(result)
                    if reverified:
                        runtime.recovery_engine.record(
                            context,
                            step_index=self.step_index,
                            action=action.value,
                            failure_code=failure_code,
                            failure_message=failure_message,
                            success=True,
                            reason="re-verified postcondition after failure reconciliation",
                        )
                        context.extra.pop("active_recovery_action", None)
                        runtime.finalize_step(context, self.step, self.step_index, success=True)
                        context.extra.pop("skill_succeeded_step", None)
                        context.extra.pop("postcondition_failed_step", None)
                        self._post_skill_failed = False
                        if self._step_child.status != Status.INVALID:
                            self._step_child.stop(Status.INVALID)
                        self.status = Status.SUCCESS
                        return
                    runtime.recovery_engine.record(
                        context,
                        step_index=self.step_index,
                        action=action.value,
                        failure_code=failure_code,
                        failure_message=failure_message,
                        success=False,
                        reason=f"postcondition still not verified: {code}: {message}",
                    )
                    context.extra.pop("active_recovery_action", None)
                    context.failure_code = code or failure_code
                    context.failure_message = message or failure_message
                    failure_code = context.failure_code
                    failure_message = context.failure_message
                    continue
                runtime.recovery_engine.record(
                    context,
                    step_index=self.step_index,
                    action=action.value,
                    failure_code=failure_code,
                    failure_message=failure_message,
                    success=True,
                    reason="retry transient failure after holding-state reconciliation",
                )
                context.extra.pop("active_recovery_action", None)
                self._reset_step_child_for_retry()
                self._retry_after = runtime.now() + float(config.budgets.retry_backoff_s)
                return
            if action in (
                RecoveryAction.REFRESH_SCENE_TARGETED,
                RecoveryAction.REFRESH_SCENE_INVENTORY,
            ):
                if not context.budget.consume("scene_refresh_requests", action=action.value):
                    runtime.recovery_engine.record(
                        context,
                        step_index=self.step_index,
                        action=action.value,
                        failure_code=failure_code,
                        failure_message=failure_message,
                        success=False,
                        reason="scene refresh budget exhausted at dispatch",
                    )
                    context.extra.pop("active_recovery_action", None)
                    continue
                context.scene_refresh_attempts += 1
                queries = (
                    step_queries(context, self.step)
                    if action is RecoveryAction.REFRESH_SCENE_TARGETED
                    else ()
                )
                mode = (
                    "TARGETED"
                    if action is RecoveryAction.REFRESH_SCENE_TARGETED and queries
                    else "INVENTORY"
                )
                operation = runtime.start_scene_update(
                    context,
                    mode=mode,
                    queries=queries,
                    reason=f"recovery_{self.step_index}_{action.value.lower()}",
                    timeout_s=min(
                        float(config.budgets.scene_refresh_timeout_s),
                        max(5.0, context.budget.remaining_wall_s() - 1.0),
                    ),
                )
                context.increment("scene_refresh_requests")
                self._operation = operation
                self._pending_refresh_mode = mode
                self._pending_refresh_queries = queries
                self._recovery_in_flight = True
                runtime.register_active_operation(context, operation)
                return
            if action is RecoveryAction.ALTERNATIVE_GRASP:
                if not context.budget.consume("grasp_alternatives", action=action.value):
                    runtime.recovery_engine.record(
                        context,
                        step_index=self.step_index,
                        action=action.value,
                        failure_code=failure_code,
                        failure_message=failure_message,
                        success=False,
                        reason="alternative grasp budget exhausted at dispatch",
                    )
                    context.extra.pop("active_recovery_action", None)
                    continue
                context.increment("grasp_alternatives")
                if not context.budget.consume(
                    "retries", step_index=self.step_index, action="alternative_grasp"
                ):
                    runtime.recovery_engine.record(
                        context,
                        step_index=self.step_index,
                        action=action.value,
                        failure_code=failure_code,
                        failure_message=failure_message,
                        success=False,
                        reason="retry budget exhausted for alternative grasp",
                    )
                    context.extra.pop("active_recovery_action", None)
                    continue
                next_index = context.next_grasp_candidate(self.step_index)
                context.candidate_override[self.step_index] = int(next_index)
                runtime.recovery_engine.record(
                    context,
                    step_index=self.step_index,
                    action=action.value,
                    failure_code=failure_code,
                    failure_message=failure_message,
                    success=True,
                    reason=f"selected untried grasp candidate index {next_index}",
                    details={"candidate_index": int(next_index)},
                )
                context.extra.pop("active_recovery_action", None)
                self._operation = None
                self._recovery_in_flight = False
                self._reset_step_child_for_retry()
                return
            if action is RecoveryAction.MOTION_REPLAN:
                if not context.budget.consume("motion_replans", action=action.value):
                    runtime.recovery_engine.record(
                        context,
                        step_index=self.step_index,
                        action=action.value,
                        failure_code=failure_code,
                        failure_message=failure_message,
                        success=False,
                        reason="motion replan budget exhausted at dispatch",
                    )
                    context.extra.pop("active_recovery_action", None)
                    continue
                if not context.budget.consume(
                    "retries", step_index=self.step_index, action="motion_replan"
                ):
                    runtime.recovery_engine.record(
                        context,
                        step_index=self.step_index,
                        action=action.value,
                        failure_code=failure_code,
                        failure_message=failure_message,
                        success=False,
                        reason="retry budget exhausted for motion replan",
                    )
                    context.extra.pop("active_recovery_action", None)
                    continue
                context.increment("motion_replans")
                # Refresh collision-relevant scene when budget remains, then re-dispatch
                # through the deterministic skill motion planner.
                if context.budget.consume(
                    "scene_refresh_requests", action="motion_replan_scene_refresh"
                ):
                    context.scene_refresh_attempts += 1
                    queries = step_queries(context, self.step)
                    mode = "TARGETED" if queries else "INVENTORY"
                    operation = runtime.start_scene_update(
                        context,
                        mode=mode,
                        queries=queries,
                        reason=f"motion_replan_{self.step_index}",
                        timeout_s=min(
                            float(config.budgets.scene_refresh_timeout_s),
                            max(5.0, context.budget.remaining_wall_s() - 1.0),
                        ),
                    )
                    context.increment("scene_refresh_requests")
                    self._operation = operation
                    self._pending_refresh_mode = mode
                    self._pending_refresh_queries = queries
                    self._recovery_in_flight = True
                    runtime.register_active_operation(context, operation)
                    return
                runtime.recovery_engine.record(
                    context,
                    step_index=self.step_index,
                    action=action.value,
                    failure_code=failure_code,
                    failure_message=failure_message,
                    success=True,
                    reason="re-dispatch deterministic motion planner after failure",
                )
                context.extra.pop("active_recovery_action", None)
                self._reset_step_child_for_retry()
                return
            if action is RecoveryAction.SYMBOLIC_REPLAN:
                if not context.budget.consume("symbolic_replans", action=action.value):
                    runtime.recovery_engine.record(
                        context,
                        step_index=self.step_index,
                        action=action.value,
                        failure_code=failure_code,
                        failure_message=failure_message,
                        success=False,
                        reason="symbolic replan budget exhausted at dispatch",
                    )
                    context.extra.pop("active_recovery_action", None)
                    continue
                context.increment("symbolic_replans")
                operation = runtime.start_symbolic_replan(
                    context,
                    step_index=self.step_index,
                    failure_code=failure_code,
                    failure_message=failure_message,
                )
                self._operation = operation
                self._pending_refresh_mode = "SYMBOLIC_REPLAN"
                self._pending_refresh_queries = ()
                self._recovery_in_flight = True
                runtime.register_active_operation(context, operation)
                return
            # Unknown action -> fail safely.
            self.status = Status.FAILURE
            return

    def _poll_recovery_operation(self) -> Any:
        context = self.context
        runtime = self.runtime
        config = self.config
        operation = self._operation
        assert operation is not None
        state = _poll_operation_with_cancel(
            runtime,
            context,
            operation,
            cancel_timeout_s=float(config.budgets.action_cancel_timeout_s),
        )
        if state == "running":
            self.status = Status.RUNNING
            return
        self._operation = None
        self._recovery_in_flight = False
        runtime.clear_active_operation(context, operation)
        decision = self._decision
        action = decision.action if decision is not None else RecoveryAction.SAFE_TERMINATE
        failure_code = context.failure_code or "EXECUTION_FAILED"
        failure_message = context.failure_message
        if state in ("cancelled", "timeout"):
            context.cancelled = context.cancelled or state == "cancelled"
            if action in (RecoveryAction.SAFE_TERMINATE,):
                # Cancellation/estop gating: termination must not move the robot.
                pass
            if context.cancelled:
                context.failure_code = "CANCELLED"
                context.failure_message = context.cancel_reason or "cancelled during recovery"
            elif context.budget.wall_deadline_exceeded(time.monotonic()):
                context.failure_code = "DEADLINE_EXCEEDED"
                context.failure_message = "task wall-clock deadline exceeded during recovery"
            else:
                context.failure_code = "TIMEOUT"
                context.failure_message = "recovery operation timed out"
            context.extra.pop("active_recovery_action", None)
            runtime.recovery_engine.record(
                context,
                step_index=self.step_index,
                action=action.value,
                failure_code=failure_code,
                failure_message=failure_message,
                success=False,
                reason=f"recovery operation {state}",
            )
            self.status = Status.FAILURE
            return
        if action is RecoveryAction.SAFE_TERMINATE:
            result, ok, message = runtime.finish_safe_termination(context, operation)
            result = dict(result)
            result["termination_ok"] = bool(ok)
            context.safe_termination_result = result
            context.safe_termination_attempted = True
            context.extra.pop("active_recovery_action", None)
            runtime.trace_event(
                context,
                "safe_termination",
                node_path=self.name,
                recovery_action=action.value,
                details=result,
            )
            self.status = Status.FAILURE
            return
        if action is RecoveryAction.SYMBOLIC_REPLAN:
            outcome, ok, code, message = runtime.finish_symbolic_replan(context, operation)
            runtime.recovery_engine.record(
                context,
                step_index=self.step_index,
                action=action.value,
                failure_code=failure_code,
                failure_message=failure_message,
                success=bool(ok),
                reason=code if ok else f"{code}: {message}",
                details={"new_step_count": len(context.remaining_steps)} if ok else {},
            )
            context.extra.pop("active_recovery_action", None)
            if ok:
                self.status = Status.FAILURE  # driver rebuilds remaining tree
                return
            if context.extra.get("task_outcome_override"):
                self.status = Status.FAILURE
                return
            # Recovery action failed: continue chain selection.
            self._choose_and_start_recovery()
            if self.status == Status.FAILURE and self._operation is None:
                return
            self.status = Status.RUNNING
            return
        # Scene refresh / motion replan completion.
        if action in (
            RecoveryAction.REFRESH_SCENE_TARGETED,
            RecoveryAction.REFRESH_SCENE_INVENTORY,
            RecoveryAction.MOTION_REPLAN,
        ):
            ok_scene, code, message = runtime.finish_scene_operation(
                context,
                operation,
                mode=self._pending_refresh_mode,
                queries=self._pending_refresh_queries,
                source=f"recovery_{action.value.lower()}",
            )
            if not ok_scene:
                runtime.recovery_engine.record(
                    context,
                    step_index=self.step_index,
                    action=action.value,
                    failure_code=failure_code,
                    failure_message=failure_message,
                    success=False,
                    reason=f"{code}: {message}",
                )
                context.extra.pop("active_recovery_action", None)
                self._choose_and_start_recovery()
                if self._operation is None and self.status == Status.FAILURE:
                    return
                self.status = Status.RUNNING
                return
            if self._post_skill_failed:
                result, reverified, code, message = runtime.verify_postcondition(
                    context, step=self.step, step_index=self.step_index
                )
                context.last_postcondition = result
                record = context.step_record(self.step_index)
                record.postcondition_status = str(result.get("status", "UNCERTAIN"))
                record.postcondition_details = dict(result)
                if reverified:
                    runtime.recovery_engine.record(
                        context,
                        step_index=self.step_index,
                        action=action.value,
                        failure_code=failure_code,
                        failure_message=failure_message,
                        success=True,
                        reason="postcondition verified after scene refresh",
                        details={"scene_version": context.scene_version},
                    )
                    context.extra.pop("active_recovery_action", None)
                    runtime.finalize_step(context, self.step, self.step_index, success=True)
                    context.extra.pop("skill_succeeded_step", None)
                    context.extra.pop("postcondition_failed_step", None)
                    self._post_skill_failed = False
                    if self._step_child.status != Status.INVALID:
                        self._step_child.stop(Status.INVALID)
                    self.status = Status.SUCCESS
                    return
                runtime.recovery_engine.record(
                    context,
                    step_index=self.step_index,
                    action=action.value,
                    failure_code=failure_code,
                    failure_message=failure_message,
                    success=False,
                    reason=f"scene refreshed but postcondition still unverified: {code}: {message}",
                    details={"scene_version": context.scene_version},
                )
                context.extra.pop("active_recovery_action", None)
                context.failure_code = code or failure_code
                context.failure_message = message or failure_message
                self._choose_and_start_recovery()
                if self._operation is None and self.status == Status.FAILURE:
                    return
                self.status = Status.RUNNING
                return
            # Refresh succeeded; implicit re-dispatch consumes retry budget.
            if not context.budget.consume(
                "retries", step_index=self.step_index, action=action.value
            ):
                context.failure_code = "BUDGET_EXHAUSTED"
                context.failure_message = "retry budget exhausted after recovery refresh"
                runtime.recovery_engine.record(
                    context,
                    step_index=self.step_index,
                    action=action.value,
                    failure_code=failure_code,
                    failure_message=failure_message,
                    success=False,
                    reason=context.failure_message,
                )
                context.extra.pop("active_recovery_action", None)
                self._choose_and_start_recovery()
                if self._operation is None and self.status == Status.FAILURE:
                    return
                self.status = Status.RUNNING
                return
            runtime.recovery_engine.record(
                context,
                step_index=self.step_index,
                action=action.value,
                failure_code=failure_code,
                failure_message=failure_message,
                success=True,
                reason=(
                    "collision-relevant scene refreshed; re-dispatching deterministic motion planner"
                    if action is RecoveryAction.MOTION_REPLAN
                    else "targeted/inventory scene refreshed; retrying step against current state"
                ),
                details={"scene_version": context.scene_version},
            )
            context.extra.pop("active_recovery_action", None)
            self._reset_step_child_for_retry()
            self.status = Status.RUNNING
            return
        self.status = Status.FAILURE

    def _reset_step_child_for_retry(self) -> None:
        if self._step_child.status != Status.INVALID:
            self._step_child.stop(Status.INVALID)
        self._operation = None
        self._recovery_in_flight = False
        self._decision = None
        self.status = Status.RUNNING


class ExecutionStatusMirror(Decorator):
    """Mirror the wrapped execution status and record terminal visibility."""

    def __init__(
        self, name: str, *, child: py_trees.behaviour.Behaviour, context: ExecutionContext
    ) -> None:
        super().__init__(name=name, child=child)
        self.context = context

    def initialise(self) -> None:
        self.context.extra["execution_tree_terminal"] = False

    def update(self) -> Status:
        status = self.decorated.status
        self.context.extra["execution_tree_terminal"] = status in (
            Status.SUCCESS,
            Status.FAILURE,
        )
        return status


class GlobalGuardBehavior(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name: str,
        *,
        context: ExecutionContext,
        config: Any,
        runtime: BehaviorRuntime,
    ) -> None:
        super().__init__(name)
        self.context = context
        self.config = config
        self.runtime = runtime

    def update(self) -> Status:
        context = self.context
        runtime = self.runtime
        now = runtime.now()
        runtime.update_clock(context)
        if context.extra.get("execution_tree_terminal"):
            return Status.SUCCESS
        if context.cancelled:
            if not context.failure_code or context.failure_code != "CANCELLED":
                runtime.set_failure(
                    context,
                    code="CANCELLED",
                    message=context.cancel_reason or "cancelled by user",
                    step_index=context.current_step_index,
                )
            return Status.FAILURE
        if context.budget.wall_deadline_exceeded(now) or context.budget.sim_deadline_exceeded():
            runtime.set_failure(
                context,
                code="DEADLINE_EXCEEDED",
                message="task wall-clock or simulation deadline exceeded",
                step_index=context.current_step_index,
            )
            return Status.FAILURE
        snapshot = runtime.safety_snapshot()
        context.record_safety(snapshot)
        if snapshot.estop_engaged or snapshot.state == "ESTOP":
            runtime.set_failure(
                context,
                code="ESTOPPED",
                message=f"emergency stop latched: {snapshot.message}",
                step_index=context.current_step_index,
                details=snapshot.as_dict(),
            )
            return Status.FAILURE
        if not snapshot.fresh:
            runtime.set_failure(
                context,
                code="SAFETY_STALE",
                message="safety status is stale during execution",
                step_index=context.current_step_index,
                details=snapshot.as_dict(),
            )
            return Status.FAILURE
        if snapshot.state != "NOMINAL" or snapshot.active_faults:
            runtime.set_failure(
                context,
                code="SAFETY_NOT_NOMINAL",
                message=f"safety state {snapshot.state} faults={list(snapshot.active_faults)}",
                step_index=context.current_step_index,
                details=snapshot.as_dict(),
            )
            return Status.FAILURE
        if self.config.options.require_safety_monitor_status:
            if not snapshot.monitor_permits:
                code = (
                    "ESTOPPED"
                    if snapshot.monitor_state == "ESTOP"
                    else ("SAFETY_STALE" if not snapshot.monitor_fresh else "SAFETY_NOT_NOMINAL")
                )
                runtime.set_failure(
                    context,
                    code=code,
                    message=(
                        f"independent safety monitor state {snapshot.monitor_state} "
                        f"fresh={snapshot.monitor_fresh} faults={list(snapshot.monitor_active_faults)}"
                    ),
                    step_index=context.current_step_index,
                    details=snapshot.as_dict(),
                )
                return Status.FAILURE
        if snapshot.reset_generation is not None and context.extra.get("scene_initialized"):
            if int(snapshot.reset_generation) != int(context.reset_generation):
                runtime.set_failure(
                    context,
                    code="RESET_INVALIDATED",
                    message=(
                        f"simulator reset generation changed {context.reset_generation}->"
                        f"{snapshot.reset_generation}"
                    ),
                    step_index=context.current_step_index,
                )
                return Status.FAILURE
        return Status.RUNNING


def build_task_tree(
    *,
    context: ExecutionContext,
    config: Any,
    runtime: BehaviorRuntime,
    pending_steps: list[tuple[int, Any]],
) -> tuple[py_trees.behaviour.Behaviour, py_trees.composites.Sequence]:
    """Build the deterministic behavior tree from validated remaining steps."""

    step_children: list[py_trees.behaviour.Behaviour] = []
    for step_index, step in pending_steps:
        step_name = f"step_{step_index:02d}_{step.skill}"
        check_safety = CheckSafetyBehavior(
            f"check_safety_{step_index}",
            context=context,
            config=config,
            runtime=runtime,
            step_index=step_index,
        )
        check_preconditions = CheckPreconditionsBehavior(
            f"check_preconditions_{step_index}",
            context=context,
            config=config,
            runtime=runtime,
            step=step,
            step_index=step_index,
        )
        ensure_fresh = build_ensure_fresh_scene(
            context=context,
            config=config,
            runtime=runtime,
            step=step,
            step_index=step_index,
        )
        validate_step = ValidateStepBehavior(
            f"validate_step_{step_index}",
            context=context,
            config=config,
            runtime=runtime,
            step=step,
            step_index=step_index,
        )
        execute_skill = ExecuteSkillBehavior(
            f"execute_skill_{step_index}",
            context=context,
            config=config,
            runtime=runtime,
            step=step,
            step_index=step_index,
        )
        execute_timeout = Timeout(
            name=f"timeout_execute_skill_{step_index}",
            child=execute_skill,
            duration=float(config.options.max_skill_timeout_s)
            + float(config.budgets.action_cancel_timeout_s)
            + 2.0,
        )
        verify_post = VerifyPostconditionsBehavior(
            f"verify_postconditions_{step_index}",
            context=context,
            config=config,
            runtime=runtime,
            step=step,
            step_index=step_index,
        )
        update_ctx = UpdateExecutionContextBehavior(
            f"update_context_{step_index}",
            context=context,
            config=config,
            runtime=runtime,
            step=step,
            step_index=step_index,
        )
        step_sequence = py_trees.composites.Sequence(
            name=step_name,
            memory=True,
            children=[
                check_safety,
                check_preconditions,
                ensure_fresh,
                validate_step,
                execute_timeout,
                verify_post,
                update_ctx,
            ],
        )
        recovery = RecoverySelectorBehavior(
            f"recover_{step_name}",
            child=step_sequence,
            context=context,
            config=config,
            runtime=runtime,
            step=step,
            step_index=step_index,
        )
        step_children.append(recovery)
    plan_sequence = py_trees.composites.Sequence(
        name="plan_execution",
        memory=True,
        children=step_children,
    )
    mirror = ExecutionStatusMirror("execution_status_mirror", child=plan_sequence, context=context)
    guard = GlobalGuardBehavior(
        "global_supervisor_guard", context=context, config=config, runtime=runtime
    )
    root = py_trees.composites.Parallel(
        name="task_root_supervisor",
        policy=common.ParallelPolicy.SuccessOnAll(),
        children=[mirror, guard],
    )
    return root, plan_sequence


__all__ = [
    "BehaviorRuntime",
    "CachedSceneFreshBehavior",
    "CheckPreconditionsBehavior",
    "CheckSafetyBehavior",
    "ExecuteSkillBehavior",
    "ExecutionStatusMirror",
    "GlobalGuardBehavior",
    "RecoverySelectorBehavior",
    "RefreshSceneBehavior",
    "UpdateExecutionContextBehavior",
    "ValidateStepBehavior",
    "VerifyPostconditionsBehavior",
    "build_ensure_fresh_scene",
    "build_task_tree",
]
