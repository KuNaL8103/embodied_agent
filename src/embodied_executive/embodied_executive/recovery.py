"""Ordered failure-to-recovery policy mapping and bounded recovery selection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .models import ExecutionContext, RecoveryAction


@dataclass
class RecoveryDecision:
    action: RecoveryAction
    failure_code: str
    chain: tuple[str, ...]
    cursor: int
    reason: str
    terminal: bool = False
    repeatable: bool = False


class RecoveryEngine:
    """Deterministic policy engine; global budgets are never reset between trees."""

    REPEATABLE = frozenset({RecoveryAction.RETRY, RecoveryAction.ALTERNATIVE_GRASP})
    NON_REPEATABLE = frozenset(
        {
            RecoveryAction.REFRESH_SCENE_TARGETED,
            RecoveryAction.REFRESH_SCENE_INVENTORY,
            RecoveryAction.MOTION_REPLAN,
            RecoveryAction.SYMBOLIC_REPLAN,
            RecoveryAction.CLARIFY,
            RecoveryAction.SAFE_TERMINATE,
            RecoveryAction.FAIL,
        }
    )

    def __init__(self, config: Any) -> None:
        self.config = config

    def _state(self, context: ExecutionContext) -> dict[str, Any]:
        return context.extra.setdefault("recovery_state", {})

    def chain_for(self, failure_code: str) -> tuple[str, ...]:
        if failure_code in self.config.recovery.fatal_outcomes:
            return ("SAFE_TERMINATE",)
        return tuple(
            self.config.recovery.chains.get(failure_code, self.config.recovery.default_chain)
        )

    def is_fatal(self, failure_code: str) -> bool:
        return failure_code in self.config.recovery.fatal_outcomes

    def _applicable(
        self,
        action: RecoveryAction,
        *,
        context: ExecutionContext,
        step_index: int,
        skill_name: str,
        failure_code: str,
    ) -> tuple[bool, str]:
        if action is RecoveryAction.RETRY:
            if context.budget.remaining("retries", step_index) <= 0:
                return False, "retry budget exhausted"
            return True, ""
        if action in (
            RecoveryAction.REFRESH_SCENE_TARGETED,
            RecoveryAction.REFRESH_SCENE_INVENTORY,
        ):
            if context.budget.remaining("scene_refresh_requests") <= 0:
                return False, "scene refresh budget exhausted"
            return True, ""
        if action is RecoveryAction.ALTERNATIVE_GRASP:
            if skill_name not in ("grasp", "pick"):
                return False, f"alternative grasp is not applicable to {skill_name!r}"
            if context.budget.remaining("grasp_alternatives") <= 0:
                return False, "alternative grasp budget exhausted"
            if context.budget.remaining("retries", step_index) <= 0:
                return False, "retry budget exhausted for alternative grasp dispatch"
            return True, ""
        if action is RecoveryAction.MOTION_REPLAN:
            if context.budget.remaining("motion_replans") <= 0:
                return False, "motion replan budget exhausted"
            if context.budget.remaining("retries", step_index) <= 0:
                return False, "retry budget exhausted for motion replan dispatch"
            return True, ""
        if action is RecoveryAction.SYMBOLIC_REPLAN:
            if context.budget.remaining("symbolic_replans") <= 0:
                return False, "symbolic replan budget exhausted"
            return True, ""
        if action is RecoveryAction.CLARIFY:
            if not context.options.allow_clarification_request:
                return False, "clarification requests disabled for this request"
            if failure_code not in (
                "OBJECT_NOT_FOUND",
                "IDENTITY_UNCERTAIN",
                "REVALIDATION_FAILED",
            ):
                return False, f"clarification not meaningful for {failure_code}"
            return True, ""
        if action in (RecoveryAction.SAFE_TERMINATE, RecoveryAction.FAIL):
            return True, ""
        return False, f"unsupported recovery action {action}"

    def decide_step_recovery(
        self,
        context: ExecutionContext,
        *,
        step_index: int,
        skill_name: str,
        failure_code: str,
        failure_message: str = "",
    ) -> RecoveryDecision:
        chain = self.chain_for(failure_code)
        if not context.options.recovery_enabled:
            return RecoveryDecision(
                action=RecoveryAction.FAIL,
                failure_code=failure_code,
                chain=chain,
                cursor=0,
                reason="recovery_enabled=false; recoverable failures terminate without recovery",
                terminal=True,
            )
        if self.is_fatal(failure_code):
            return RecoveryDecision(
                action=RecoveryAction.SAFE_TERMINATE,
                failure_code=failure_code,
                chain=("SAFE_TERMINATE",),
                cursor=0,
                reason=f"fatal safety outcome {failure_code}: no unsafe automatic recovery",
                terminal=True,
            )
        state = self._state(context)
        key = str(step_index)
        entry = state.get(key)
        cursor = 0
        if isinstance(entry, dict) and entry.get("failure_code") == failure_code:
            cursor = int(entry.get("cursor", 0))
            last_action = str(entry.get("last_action", ""))
            if last_action and last_action in self.NON_REPEATABLE:
                cursor += 1
        # Skip inapplicable or exhausted actions in order.
        while cursor < len(chain):
            action = RecoveryAction(chain[cursor])
            if context.budget.remaining("recovery_actions") <= 0:
                return RecoveryDecision(
                    action=RecoveryAction.SAFE_TERMINATE,
                    failure_code=failure_code,
                    chain=chain,
                    cursor=cursor,
                    reason="global recovery action budget exhausted",
                    terminal=True,
                )
            applicable, why = self._applicable(
                action,
                context=context,
                step_index=step_index,
                skill_name=skill_name,
                failure_code=failure_code,
            )
            if not applicable:
                cursor += 1
                continue
            repeatable = action in self.REPEATABLE
            state[key] = {
                "failure_code": failure_code,
                "cursor": cursor if repeatable else cursor,
                "last_action": action.value,
                "failure_message": str(failure_message)[:400],
            }
            return RecoveryDecision(
                action=action,
                failure_code=failure_code,
                chain=chain,
                cursor=cursor,
                reason=why or f"policy chain {list(chain)} selected {action.value}",
                terminal=action in (RecoveryAction.SAFE_TERMINATE, RecoveryAction.FAIL),
                repeatable=repeatable,
            )
        # Chain exhausted -> explicit safe termination.
        return RecoveryDecision(
            action=RecoveryAction.SAFE_TERMINATE,
            failure_code=failure_code,
            chain=chain,
            cursor=len(chain),
            reason=f"recovery chain exhausted for {failure_code}",
            terminal=True,
        )

    def mark_step_success(self, context: ExecutionContext, step_index: int) -> None:
        self._state(context).pop(str(step_index), None)

    def record(
        self,
        context: ExecutionContext,
        *,
        step_index: int | None,
        action: str,
        failure_code: str,
        failure_message: str,
        success: bool,
        reason: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        from .models import RecoveryRecordModel

        attempt = (
            sum(
                1
                for record in context.recovery_records
                if record.step_index == step_index and record.action == action
            )
            + 1
        )
        context.recovery_records.append(
            RecoveryRecordModel(
                step_index=step_index,
                failure_code=str(failure_code),
                failure_message=str(failure_message)[:400],
                action=str(action),
                attempt=int(attempt),
                success=bool(success),
                reason=str(reason)[:400],
                timestamp_wall_s=time.monotonic(),
                scene_version=int(context.scene_version),
                reset_generation=int(context.reset_generation),
                details=dict(details or {}),
            )
        )


__all__ = ["RecoveryDecision", "RecoveryEngine"]
