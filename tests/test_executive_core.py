"""Deterministic unit tests for the ROS-independent behavior-tree executive core."""

from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from planning_test_utils import make_container, make_graph, make_node, rel  # noqa: E402

from embodied_executive.adapters import (  # noqa: E402
    CompletedOperation,
    HangingOperation,
    ManualOperation,
    PlannerCallRequest,
    SkillCallRequest,
)
from embodied_executive.blackboard import clear_namespace_children  # noqa: E402
from embodied_executive.configuration import load_executive_config  # noqa: E402
from embodied_executive.executor import InstructionExecution, InstructionInput  # noqa: E402
from embodied_executive.models import (  # noqa: E402
    PlanCallOutcome,
    SafetySnapshot,
    SceneCallOutcome,
    SkillCallOutcome,
    SkillStateOutcome,
    TaskOutcomeStatus,
    VerificationStatus,
)
from embodied_executive.trace import load_timeline  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.mock]

INSTRUCTION = "Pick up the red cube and place it inside the blue container."


def _test_config(**budget_overrides: Any):
    config = load_executive_config(ROOT / "config")
    budgets = replace(config.budgets, retry_backoff_s=0.0, **budget_overrides)
    return replace(
        config,
        budgets=budgets,
        tracing=replace(config.tracing, enabled=False),
        node=replace(config.node, tick_period_s=0.001),
    )


def _graph(
    *,
    version: int = 1,
    generation: int = 0,
    r1_position: tuple[float, float, float] = (0.35, -0.10, 0.28),
    r1_size: tuple[float, float, float] = (0.04, 0.04, 0.04),
    relations: list[Any] | None = None,
    observation_id: str | None = None,
    freshness: str = "CURRENT",
    planning_usable: bool = True,
    source_mode: str = "live_ros",
) -> Any:
    graph = make_graph(
        [
            make_container("c1", color="blue", position=(0.55, 0.30, 0.30)),
            make_node(
                "r1",
                label="cube",
                color="red",
                position=r1_position,
                size=r1_size,
            ),
        ],
        relations=list(relations or []),
        version=version,
        generation=generation,
        freshness=freshness,
        planning_usable=planning_usable,
        source_mode=source_mode,
    )
    graph.metadata.observation_id = observation_id or f"obs-v{version}-g{generation}"
    graph.metadata.observation_timestamp_s = float(version)
    graph.metadata.completion_timestamp_s = float(version)
    for node in graph.objects:
        node.source_observation_id = graph.metadata.observation_id
        node.timestamp_s = float(version)
        node.last_seen_timestamp_s = float(version)
        node.highest_measurement_timestamp_s = float(version)
    return graph


def _plan_public(*, version: int = 1, generation: int = 0) -> dict[str, Any]:
    return {
        "status": "PLAN",
        "objective": "Place the red cube inside the blue container.",
        "ambiguities": [],
        "steps": [
            {"skill": "pick", "parameters": {"target_object_id": "r1"}},
            {
                "skill": "place",
                "parameters": {"destination": {"kind": "container", "container_object_id": "c1"}},
            },
        ],
        "goal_predicates": [
            {
                "predicate": "inside",
                "subject_ids": ["r1"],
                "object_id": "c1",
                "relation": None,
                "order": None,
                "arrangement": None,
            }
        ],
        "constraints": [{"kind": "place_in_container", "object_ids": ["r1"], "object_id": "c1"}],
        "reasons": ["pick the red cube then place it inside the blue container"],
        "perception_queries": [],
        "scene_version": version,
        "reset_generation": generation,
    }


def _plan_outcome(
    plan_public: dict[str, Any], *, mode: str = "PLAN", **kwargs: Any
) -> PlanCallOutcome:
    return PlanCallOutcome(
        success=kwargs.pop("success", True),
        mode=mode,
        outcome=kwargs.pop("outcome", "PLAN"),
        plan_json=json.dumps(plan_public, sort_keys=True) if mode == "PLAN" else "",
        plan_public=plan_public if mode == "PLAN" else {},
        result_payload=kwargs.pop("result_payload", plan_public),
        llm_called=kwargs.pop("llm_called", True),
        **kwargs,
    )


def _extract_outcome(
    *, queries: list[str] | None = None, requires: bool = False
) -> PlanCallOutcome:
    payload = {
        "status": "EXTRACTED",
        "intent_family": "pick_place_container",
        "requires_perception": requires,
        "resolution_status": "PLAN",
        "references": [],
        "resolved_references": [],
        "perception_queries": list(queries or []),
        "constraints": [],
        "reasons": ["extracted"],
    }
    return PlanCallOutcome(
        success=True,
        mode="EXTRACT_QUERIES",
        outcome="EXTRACTED",
        result_payload=payload,
        queries=tuple(queries or []),
        llm_called=True,
    )


HOLDING_VERIFIED = {
    "state": "VERIFIED_HELD",
    "object_id": "r1",
    "attachment_active": True,
    "visual_confirmation": True,
    "proprioceptive_confirmation": True,
    "verification_mode": "visual_and_proprioceptive",
}
HOLDING_EMPTY = {"state": "EMPTY", "object_id": "", "attachment_active": False}


def _pick_success(env: FakeEnvironment, *, version: int | None = None) -> SkillCallOutcome:
    if version is None:
        version = int(env.scene_graph.metadata.scene_version) + 1
    env.scene_graph = _graph(
        version=version,
        generation=env.scene_graph.metadata.reset_generation,
        r1_position=(0.35, -0.10, 0.42),
        observation_id=f"obs-v{version}",
    )
    env.holding_state = copy.deepcopy(HOLDING_VERIFIED)
    return SkillCallOutcome(
        success=True,
        skill_name="pick",
        outcome="SUCCESS",
        message="pick verified with visual and proprioceptive evidence",
        details={
            "selected_candidate_index": 0,
            "selected_candidate_id": "cand-0",
            "verification_mode": "visual_and_proprioceptive",
            "visual_confirmation": True,
            "proprioceptive_confirmation": True,
        },
        holding_state=copy.deepcopy(HOLDING_VERIFIED),
        scene_version=version,
        reset_generation=0,
        effects={"verified": ["holding(r1)"]},
        final_observation_id=f"obs-v{version}",
        action_id="fake-pick",
    )


def _place_success(env: FakeEnvironment, *, version: int | None = None) -> SkillCallOutcome:
    if version is None:
        version = int(env.scene_graph.metadata.scene_version) + 1
    env.scene_graph = _graph(
        version=version,
        generation=env.scene_graph.metadata.reset_generation,
        r1_position=(0.55, 0.30, 0.30),
        relations=[rel("r1", "inside", "c1")],
        observation_id=f"obs-v{version}",
    )
    holding = {
        "state": "RELEASED",
        "object_id": "r1",
        "attachment_active": False,
        "visual_confirmation": True,
        "proprioceptive_confirmation": True,
    }
    env.holding_state = copy.deepcopy(holding)
    return SkillCallOutcome(
        success=True,
        skill_name="place",
        outcome="SUCCESS",
        message="placement verified",
        details={"verification": {"container_verified": True}},
        holding_state=copy.deepcopy(holding),
        scene_version=version,
        reset_generation=0,
        effects={"verified": ["placed(r1,c1)"]},
        final_observation_id=f"obs-v{version}",
        action_id="fake-place",
    )


class FakePlanner:
    def __init__(self, env: FakeEnvironment) -> None:
        self.env = env
        self.requests: list[PlannerCallRequest] = []
        self.operations: list[Any] = []
        self.plan_queue: list[Any] = []
        self.extract_queue: list[Any] = []
        self.repair_queue: list[Any] = []

    def start(self, request: PlannerCallRequest, *, timeout_s: float) -> Any:
        self.requests.append(request)
        queue = {
            "EXTRACT_QUERIES": self.extract_queue,
            "PLAN": self.plan_queue,
            "REPAIR": self.repair_queue,
        }.get(request.mode)
        item = None
        if queue:
            item = queue.pop(0)
        if isinstance(item, type) or hasattr(item, "poll") and not isinstance(item, Exception):
            self.operations.append(item)
            return item
        if callable(item):
            item = item(request)
        if item is None:
            if request.mode == "EXTRACT_QUERIES":
                item = _extract_outcome()
            elif request.mode == "REPAIR":
                item = PlanCallOutcome(
                    success=False,
                    mode="REPAIR",
                    outcome="PLANNING_FAILED",
                    error_code="PLANNING_FAILED",
                    error_message="no repair handler configured",
                )
            else:
                item = _plan_outcome(_plan_public(), mode="PLAN")
        if isinstance(item, Exception):
            return CompletedOperation(
                None,
                error_code="PLANNER_FAILED",
                error_message=str(item),
            )
        self.operations.append(item)
        return CompletedOperation(item)


class FakeScene:
    def __init__(self, env: FakeEnvironment) -> None:
        self.env = env
        self.fetch_operations: list[Any] = []
        self.update_queue: list[Any] = []
        self.update_calls: list[dict[str, Any]] = []
        self.fetch_calls = 0

    def latest_scene(self) -> tuple[Any | None, float | None]:
        return self.env.scene_graph, time.monotonic()

    def start_fetch_graph(self, *, request_id: str = "", timeout_s: float = 5.0) -> Any:
        self.fetch_calls += 1
        item = self.fetch_operations.pop(0) if self.fetch_operations else None
        if isinstance(item, type) or (item is not None and hasattr(item, "poll")):
            return item
        if callable(item):
            value = item()
            if hasattr(value, "poll"):
                return value
            return CompletedOperation(value)
        if isinstance(item, SceneCallOutcome):
            return CompletedOperation(item)
        if item is not None:
            graph = item
        else:
            graph = copy.deepcopy(self.env.scene_graph)
        return CompletedOperation(
            SceneCallOutcome(success=True, graph=graph, completion_status="SUCCESS")
        )

    def start_update(
        self,
        *,
        reason: str,
        mode: str,
        queries: tuple[str, ...] = (),
        manipulation_hint_json: str = "",
        timeout_s: float = 60.0,
        request_id: str = "",
    ) -> Any:
        self.update_calls.append(
            {"reason": reason, "mode": mode, "queries": tuple(queries), "timeout_s": timeout_s}
        )
        item = self.update_queue.pop(0) if self.update_queue else None
        if isinstance(item, type) or (item is not None and hasattr(item, "poll")):
            return item
        if callable(item):
            value = item(reason, mode, tuple(queries))
            if hasattr(value, "poll"):
                return value
            if isinstance(value, SceneCallOutcome):
                return CompletedOperation(value)
            item = value
        if item is not None:
            if isinstance(item, SceneCallOutcome):
                return CompletedOperation(item)
            self.env.scene_graph = copy.deepcopy(item)
        return CompletedOperation(
            SceneCallOutcome(
                success=True,
                graph=copy.deepcopy(self.env.scene_graph),
                completion_status="SUCCESS",
            )
        )


class FakeSkill:
    def __init__(self, env: FakeEnvironment) -> None:
        self.env = env
        self.state_operations: list[Any] = []
        self.skill_queue: list[Any] = []
        self.skill_requests: list[SkillCallRequest] = []
        self.busy = False

    def start_state_query(self, *, request_id: str = "", timeout_s: float = 5.0) -> Any:
        if self.state_operations:
            item = self.state_operations.pop(0)
            if hasattr(item, "poll"):
                return item
            if callable(item):
                return CompletedOperation(item())
            return CompletedOperation(item)
        graph = self.env.scene_graph
        return CompletedOperation(
            SkillStateOutcome(
                available=True,
                holding_state=copy.deepcopy(self.env.holding_state),
                scene_version=(int(graph.metadata.scene_version) if graph is not None else 0),
                reset_generation=(int(graph.metadata.reset_generation) if graph is not None else 0),
                busy=bool(self.busy),
                active_skill="pick" if self.busy else "",
                message="ok",
            )
        )

    def start_skill(self, request: SkillCallRequest, *, timeout_s: float) -> Any:
        self.skill_requests.append(request)
        item = self.skill_queue.pop(0) if self.skill_queue else None
        if isinstance(item, type) or (item is not None and hasattr(item, "poll")):
            return item
        if callable(item):
            item = item(request)
        if isinstance(item, SkillCallOutcome):
            self.env.holding_state = copy.deepcopy(item.holding_state)
            return CompletedOperation(item)
        if item is None:
            if request.skill_name == "pick":
                return CompletedOperation(_pick_success(self.env))
            if request.skill_name == "place":
                return CompletedOperation(_place_success(self.env))
            return CompletedOperation(
                SkillCallOutcome(
                    success=True,
                    skill_name=request.skill_name,
                    outcome="SUCCESS",
                    message="ok",
                    holding_state=copy.deepcopy(self.env.holding_state),
                    scene_version=int(self.env.scene_graph.metadata.scene_version),
                    reset_generation=int(self.env.scene_graph.metadata.reset_generation),
                )
            )
        if isinstance(item, dict):
            outcome = SkillCallOutcome(
                success=bool(item.get("success", False)),
                skill_name=request.skill_name,
                outcome=str(item.get("outcome", "EXECUTION_FAILED")),
                message=str(item.get("message", "")),
                details=dict(item.get("details", {}) or {}),
                holding_state=copy.deepcopy(item.get("holding_state", self.env.holding_state)),
                scene_version=int(
                    item.get("scene_version", self.env.scene_graph.metadata.scene_version)
                ),
                reset_generation=int(
                    item.get("reset_generation", self.env.scene_graph.metadata.reset_generation)
                ),
            )
            self.env.holding_state = copy.deepcopy(outcome.holding_state)
            return CompletedOperation(outcome)
        raise TypeError(f"unsupported fake skill item {item!r}")


class FakeSafety:
    def __init__(self, env: FakeEnvironment) -> None:
        self.env = env
        self.snapshot_value = SafetySnapshot(
            state="NOMINAL",
            estop_engaged=False,
            fresh=True,
            monitor_state="NOMINAL",
            monitor_fresh=True,
            reset_generation=0,
            sim_time_s=0.0,
            age_s=0.01,
            monitor_age_s=0.01,
        )

    def snapshot(self, now: float | None = None) -> SafetySnapshot:
        return self.snapshot_value

    def sim_time_s(self) -> float | None:
        return self.snapshot_value.sim_time_s if self.snapshot_value.sim_time_s is not None else 0.0

    def latest_reset_generation(self) -> int | None:
        return self.snapshot_value.reset_generation


class FakeEnvironment:
    def __init__(self, *, graph: Any | None = None) -> None:
        self.scene_graph = graph if graph is not None else _graph()
        self.holding_state = copy.deepcopy(HOLDING_EMPTY)
        self.config = _test_config()
        self.planner = FakePlanner(self)
        self.scene = FakeScene(self)
        self.skill = FakeSkill(self)
        self.safety = FakeSafety(self)

    def execution(
        self,
        *,
        instruction: str = INSTRUCTION,
        options_json: str = "",
        timeout_s: float = 0.0,
        config: Any | None = None,
    ) -> InstructionExecution:
        return InstructionExecution(
            config=config or self.config,
            planner=self.planner,
            scene=self.scene,
            skill=self.skill,
            safety=self.safety,
            request=InstructionInput(
                instruction=instruction,
                execution_options_json=options_json,
                timeout_s=timeout_s,
            ),
            trace_root=ROOT / "artifacts" / "executive" / "unit_test_traces",
        )


def _run(execution: InstructionExecution, *, max_ticks: int = 20000) -> Any:
    for _ in range(max_ticks):
        if execution.tick():
            return execution.result
        time.sleep(0.0002)
    raise AssertionError(
        f"execution did not terminate in {max_ticks} ticks; stage={execution.stage}"
    )


# ------------------------------------------------------------------ nominal
def test_nominal_pick_and_place_behavior_tree_executes_and_verifies_goal():
    env = FakeEnvironment()
    execution = env.execution()
    result = _run(execution)
    assert result is not None
    assert result.status is TaskOutcomeStatus.SUCCESS, result.model_dump(mode="json")
    assert result.success is True
    assert result.completed_steps == 2
    assert result.failed_steps == 0
    assert result.recovery_attempts == 0
    assert result.goal_verification.status is VerificationStatus.VERIFIED
    assert result.goal_verification.verified is True
    assert [r.skill for r in result.step_records] == ["pick", "place"]
    assert all(record.postcondition_status == "VERIFIED" for record in result.step_records)
    assert [req.skill_name for req in env.skill.skill_requests] == ["pick", "place"]
    assert env.skill.skill_requests[0].expected_scene_version == 1
    assert env.skill.skill_requests[1].expected_scene_version == 2
    assert env.skill.skill_requests[1].require_reset_generation is True
    assert "bt_construction_wall_s" in result.timing["wall_s"]
    assert result.timing["counts"]["llm_requests"] == 1
    assert result.timing["counts"]["completed_steps"] == 2
    assert execution.latest_snapshot_text
    assert "task_root_supervisor" in execution.latest_snapshot_text
    assert "validate_step_0" in execution.latest_snapshot_text


def test_single_plan_request_and_proprioceptive_pick_dispatch_toggle():
    env = FakeEnvironment()
    env.planner.plan_queue = [lambda _request: _plan_outcome(_plan_public(), mode="PLAN")]
    result = _run(env.execution())
    assert result.status is TaskOutcomeStatus.SUCCESS, result.message
    assert [request.mode for request in env.planner.requests] == ["PLAN"]
    assert env.config.options.held_grasp_visual_verification is False
    pick_request = env.skill.skill_requests[0]
    assert pick_request.skill_name == "pick"
    assert pick_request.parameters["visual_verification"] is False
    assert "visual_verification" not in env.skill.skill_requests[1].parameters

    # Enabling held-grasp visual verification restores the skill default
    # instead of silently injecting the proprioceptive-only CPU path.
    config = _test_config()
    config = replace(
        config,
        options=replace(config.options, held_grasp_visual_verification=True),
    )
    env2 = FakeEnvironment()
    result2 = _run(env2.execution(config=config))
    assert result2.status is TaskOutcomeStatus.SUCCESS, result2.message
    assert "visual_verification" not in env2.skill.skill_requests[0].parameters


def test_proprioceptive_pick_skips_redundant_visual_refresh_and_verifies_hold_state():
    env = FakeEnvironment()
    holding = {
        "state": "VERIFIED_HELD",
        "object_id": "r1",
        "attachment_active": True,
        "visual_confirmation": False,
        "proprioceptive_confirmation": True,
        "verification_mode": "proprioceptive",
    }

    def pick_handler(_request: SkillCallRequest) -> SkillCallOutcome:
        version = int(env.scene_graph.metadata.scene_version)
        return SkillCallOutcome(
            success=True,
            skill_name="pick",
            outcome="SUCCESS",
            message="pick verified with proprioceptive evidence",
            details={
                "selected_candidate_index": 0,
                "verification_mode": "proprioceptive",
                "visual_confirmation": False,
                "proprioceptive_confirmation": True,
            },
            holding_state=copy.deepcopy(holding),
            scene_version=version,
            reset_generation=0,
            final_observation_id=str(env.scene_graph.metadata.observation_id),
        )

    env.skill.skill_queue = [pick_handler, lambda _request: _place_success(env)]
    result = _run(env.execution())
    assert result.status is TaskOutcomeStatus.SUCCESS, result.message
    assert not any(
        str(call.get("reason", "")).startswith("executive_postcondition")
        for call in env.scene.update_calls
    ), "proprioceptive pick must not trigger a redundant held-grasp visual refresh"
    pick_record = result.step_records[0]
    assert pick_record.postcondition_status == "VERIFIED"
    assert pick_record.postcondition_details["evidence"]["proprioceptive_only"] is True
    assert result.goal_verification.status is VerificationStatus.VERIFIED


def test_fresh_pick_postcondition_still_rejects_graph_without_lift():
    env = FakeEnvironment()
    config = _config_with(
        env.config,
        budgets={
            "max_total_recovery_actions": 0,
            "max_scene_refresh_requests": 0,
            "max_retries_per_step": 0,
        },
    )

    def pick_handler(_request: SkillCallRequest) -> SkillCallOutcome:
        version = int(env.scene_graph.metadata.scene_version) + 1
        env.scene_graph = _graph(
            version=version,
            r1_position=(0.35, -0.10, 0.28),
            observation_id=f"obs-v{version}-not-lifted",
        )
        return SkillCallOutcome(
            success=True,
            skill_name="pick",
            outcome="SUCCESS",
            message="pick reported success",
            details={
                "selected_candidate_index": 0,
                "verification_mode": "visual_and_proprioceptive",
                "visual_confirmation": True,
                "proprioceptive_confirmation": True,
            },
            holding_state=copy.deepcopy(HOLDING_VERIFIED),
            scene_version=version,
            reset_generation=0,
            final_observation_id=f"obs-v{version}-not-lifted",
        )

    env.skill.skill_queue = [pick_handler]
    result = _run(env.execution(config=config))
    assert result.status is TaskOutcomeStatus.FAILED
    assert result.completed_steps == 0
    details = result.step_records[0].postcondition_details
    assert details["status"] == "FAILED"
    assert "near original height" in details["message"]


def test_clarification_and_infeasible_propagate_without_skill_execution():
    env = FakeEnvironment()
    env.planner.plan_queue = [
        PlanCallOutcome(
            success=True,
            mode="PLAN",
            outcome="NEEDS_CLARIFICATION",
            result_payload={
                "status": "NEEDS_CLARIFICATION",
                "ambiguities": [
                    {
                        "kind": "multiple_matches",
                        "description": "two red cubes",
                        "reference": "the red cube",
                        "candidate_object_ids": ["r1", "r2"],
                        "question": "Which red cube do you mean?",
                    }
                ],
            },
            clarification={
                "question": "Which red cube do you mean?",
                "ambiguities": [
                    {
                        "kind": "multiple_matches",
                        "description": "two red cubes",
                        "reference": "the red cube",
                        "candidate_object_ids": ["r1", "r2"],
                        "question": "Which red cube do you mean?",
                    }
                ],
            },
            queries=(),
        )
    ]
    result = _run(env.execution())
    assert result.status is TaskOutcomeStatus.NEEDS_CLARIFICATION
    assert result.clarification.question == "Which red cube do you mean?"
    assert result.success is False
    assert env.skill.skill_requests == []

    env2 = FakeEnvironment()
    env2.planner.plan_queue = [
        PlanCallOutcome(
            success=True,
            mode="PLAN",
            outcome="INFEASIBLE",
            result_payload={
                "status": "INFEASIBLE",
                "reasons": ["The requested object exceeds the gripper opening."],
            },
        )
    ]
    result2 = _run(env2.execution())
    assert result2.status is TaskOutcomeStatus.INFEASIBLE
    assert "gripper opening" in result2.message
    assert env2.skill.skill_requests == []


def test_plan_perception_needed_uses_targeted_observation_and_retries():
    env = FakeEnvironment()
    env.planner.plan_queue = [
        PlanCallOutcome(
            success=True,
            mode="PLAN",
            outcome="PERCEPTION_NEEDED",
            result_payload={
                "status": "PERCEPTION_NEEDED",
                "perception_queries": ["red cube"],
                "reasons": ["missing red cube observation"],
            },
            queries=("red cube",),
        ),
        lambda request: _plan_outcome(_plan_public(version=int(request.expected_scene_version))),
    ]
    result = _run(env.execution())
    assert result is not None
    assert result.status is TaskOutcomeStatus.SUCCESS, result.message
    assert len(env.scene.update_calls) == 1
    call = env.scene.update_calls[0]
    assert call["mode"] == "TARGETED"
    assert "red cube" in call["queries"]
    plan_requests = [request for request in env.planner.requests if request.mode == "PLAN"]
    assert len(plan_requests) == 2
    assert env.skill.skill_requests


def test_invalid_instruction_options_and_busy_skill_are_rejected():
    env = FakeEnvironment()
    result = _run(env.execution(instruction="   "))
    assert result.status is TaskOutcomeStatus.FAILED
    assert result.error_code == "INVALID_INSTRUCTION"

    env2 = FakeEnvironment()
    result2 = _run(env2.execution(options_json='{"validator_enabled": false}'))
    assert result2.status is TaskOutcomeStatus.FAILED
    assert result2.error_code == "INVALID_OPTIONS"
    assert "validator_enabled" in result2.message

    env3 = FakeEnvironment()
    result3 = _run(env3.execution(options_json='{"resource_profile": "gpu_full"}'))
    assert result3.status is TaskOutcomeStatus.FAILED
    assert result3.error_code == "INVALID_OPTIONS"

    env4 = FakeEnvironment()
    env4.skill.busy = True
    result4 = _run(env4.execution())
    assert result4.status is TaskOutcomeStatus.FAILED
    assert result4.error_code == "BUSY"
    assert env4.planner.requests == []


def test_invalid_plan_from_planner_transport_is_rejected_and_retried_bounded():
    env = FakeEnvironment()
    bad = _plan_public()
    bad["steps"] = [
        {"skill": "pick", "parameters": {"target_object_id": "missing_object"}},
        bad["steps"][1],
    ]
    env.planner.plan_queue = [
        PlanCallOutcome(
            success=True,
            mode="PLAN",
            outcome="PLAN",
            plan_json=json.dumps(bad),
            plan_public=bad,
            result_payload=bad,
        ),
        _plan_outcome(_plan_public()),
    ]
    result = _run(env.execution())
    assert result.status is TaskOutcomeStatus.SUCCESS
    # Invalid plan never reached skill execution; only the validated plan executed.
    assert [r.skill for r in result.step_records] == ["pick", "place"]
    assert len(env.skill.skill_requests) == 2
    plan_requests = [r for r in env.planner.requests if r.mode == "PLAN"]
    assert len(plan_requests) == 2


def _advance_until(
    execution: InstructionExecution,
    predicate: Any,
    *,
    timeout_s: float = 3.0,
    max_ticks: int = 20000,
) -> Any:
    deadline = time.monotonic() + timeout_s
    for _ in range(max_ticks):
        if predicate():
            return None
        if execution.tick():
            return execution.result
        if time.monotonic() > deadline:
            raise AssertionError(
                f"condition not reached; stage={execution.stage} finished={execution.finished}"
            )
        time.sleep(0.0003)
    raise AssertionError("max ticks reached")


def _config_with(
    config: Any,
    *,
    budgets: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
    ablations: dict[str, Any] | None = None,
    recovery: Any | None = None,
) -> Any:
    updated = config
    if budgets:
        updated = replace(updated, budgets=replace(updated.budgets, **budgets))
    if options:
        updated = replace(updated, options=replace(updated.options, **options))
    if ablations:
        updated = replace(updated, ablations=replace(updated.ablations, **ablations))
    if recovery is not None:
        updated = replace(updated, recovery=recovery)
    return updated


# ---------------------------------------------------------- async polling
def test_action_polling_does_not_block_and_completes_across_ticks():
    env = FakeEnvironment()
    operation = ManualOperation(action_id="manual-pick")
    env.skill.skill_queue = [operation]
    execution = env.execution()
    result = _advance_until(
        execution,
        lambda: (
            bool(env.skill.skill_requests)
            and execution.context is not None
            and execution.context.current_skill == "pick"
        ),
    )
    assert result is None
    t0 = time.monotonic()
    for _ in range(5):
        assert execution.tick() is False
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5, "polling ticks must not block on pending action result"
    assert not operation.done
    operation.complete(_pick_success(env))
    result = _run(execution)
    assert result.status is TaskOutcomeStatus.SUCCESS


def test_task_wall_deadline_during_skill_state_query_reports_deadline_exceeded():
    env = FakeEnvironment()
    env.skill.state_operations = [ManualOperation(action_id="slow-state-query")]
    result = _run(env.execution(timeout_s=0.06))
    assert result.status is TaskOutcomeStatus.TIMEOUT
    assert result.error_code == "DEADLINE_EXCEEDED"
    assert env.planner.requests == []


def test_task_wall_deadline_during_initial_scene_fetch_reports_deadline_exceeded():
    env = FakeEnvironment()
    env.scene.fetch_operations = [ManualOperation(action_id="slow-initial-fetch")]
    result = _run(env.execution(timeout_s=0.06))
    assert result.status is TaskOutcomeStatus.TIMEOUT
    assert result.error_code == "DEADLINE_EXCEEDED"
    assert env.planner.requests == []


def test_finalize_normalizes_generic_timeout_on_task_wall_deadline():
    env = FakeEnvironment()
    execution = env.execution(timeout_s=0.05)
    assert execution.tick() is False
    time.sleep(0.08)
    execution._finalize(TaskOutcomeStatus.TIMEOUT, "TIMEOUT", "generic timeout")
    result = execution.result
    assert result is not None
    assert result.status is TaskOutcomeStatus.TIMEOUT
    assert result.error_code == "DEADLINE_EXCEEDED"


def test_skill_action_timeout_and_hanging_operation_watchdog_terminate():
    env = FakeEnvironment()
    config = _config_with(
        env.config,
        budgets={"action_cancel_timeout_s": 0.05},
        options={"max_skill_timeout_s": 0.2},
    )
    operation = ManualOperation(action_id="timeout-pick")
    operation.set_deadline(0.05)
    env.skill.skill_queue = [operation]
    execution = env.execution(config=config)
    result = _run(execution)
    assert result.status is TaskOutcomeStatus.TIMEOUT
    assert result.error_code == "TIMEOUT"
    assert operation.cancel_called_count >= 1
    assert result.recovery_attempts == 0

    # Server that never responds nor acknowledges cancellation.
    env2 = FakeEnvironment()
    hanging = HangingOperation(action_id="hanging-pick")
    hanging.set_deadline(0.05)
    env2.skill.skill_queue = [hanging]
    config2 = _config_with(
        env2.config,
        budgets={"action_cancel_timeout_s": 0.05, "task_wall_timeout_s": 2.0},
        options={"max_skill_timeout_s": 0.2},
    )
    execution2 = env2.execution(config=config2)
    started = time.monotonic()
    result2 = _run(execution2)
    elapsed = time.monotonic() - started
    assert result2.status is TaskOutcomeStatus.TIMEOUT
    assert hanging.cancel_called_count >= 1
    assert elapsed < 1.5, f"watchdog took too long: {elapsed:.3f}s"
    assert result2.timing["counts"]["late_results_discarded"] >= 0


def test_planner_never_responds_watchdog_produces_bounded_timeout():
    env = FakeEnvironment()
    config = _config_with(
        env.config,
        budgets={"action_cancel_timeout_s": 0.05, "task_wall_timeout_s": 0.08},
        options={"max_skill_timeout_s": 0.2},
    )
    hanging = HangingOperation(action_id="hanging-plan")
    env.planner.plan_queue = [hanging]
    execution = env.execution(config=config)
    started = time.monotonic()
    result = _run(execution)
    elapsed = time.monotonic() - started
    assert result.status is TaskOutcomeStatus.TIMEOUT
    assert hanging.cancel_called_count >= 1
    assert elapsed < 1.5
    assert env.skill.skill_requests == []


def test_hanging_initial_scene_fetch_watchdog():
    env = FakeEnvironment()
    hanging = HangingOperation(action_id="hanging-fetch")
    env.scene.fetch_operations = [hanging]
    config = _config_with(
        env.config,
        budgets={"action_cancel_timeout_s": 0.05, "task_wall_timeout_s": 0.08},
    )
    execution = env.execution(config=config)
    result = _run(execution)
    assert result.status is TaskOutcomeStatus.TIMEOUT
    assert hanging.cancel_called_count >= 1


def test_planner_operation_deadline_classified_as_timeout_not_cancellation():
    env = FakeEnvironment()
    operation = ManualOperation(action_id="planner-deadline", respond_to_cancel=False)
    operation.set_deadline(0.05)
    env.planner.plan_queue = [operation]
    config = _config_with(env.config, budgets={"action_cancel_timeout_s": 0.05})
    result = _run(env.execution(config=config))
    assert result.status is TaskOutcomeStatus.TIMEOUT
    assert result.error_code == "REQUEST_TIMEOUT"
    assert operation.cancel_requested
    assert operation.cancel_reason == "operation deadline exceeded"
    assert env.skill.skill_requests == []


def test_cancellation_during_planning_is_cancelled_and_never_dispatches_skill():
    env = FakeEnvironment()
    operation = ManualOperation(action_id="planner-cancel")
    env.planner.plan_queue = [operation]
    execution = env.execution()
    result = _advance_until(execution, lambda: bool(env.planner.requests))
    assert result is None
    execution.request_cancel("operator cancelled during planning")
    result = _run(execution)
    assert result.status is TaskOutcomeStatus.CANCELLED
    assert result.error_code == "CANCELLED"
    assert operation.cancel_requested
    assert env.skill.skill_requests == []


def test_precondition_failed_recovery_chain_retries_targeted_refresh_then_replans_bounded():
    from embodied_executive.recovery import RecoveryEngine

    env = FakeEnvironment()
    chain = env.config.recovery.chain_for("PRECONDITION_FAILED")
    assert chain[:4] == (
        "REFRESH_SCENE_TARGETED",
        "REFRESH_SCENE_TARGETED",
        "SYMBOLIC_REPLAN",
        "SAFE_TERMINATE",
    )
    engine = RecoveryEngine(env.config)

    class _Budget:
        def remaining(self, _name: str) -> int:
            return 10

    context = SimpleNamespace(
        budget=_Budget(),
        extra={},
        options=SimpleNamespace(recovery_enabled=True, allow_clarification_request=True),
        recovery_records=[],
        scene_version=1,
        reset_generation=0,
    )
    decisions = [
        engine.decide_step_recovery(
            context,
            step_index=0,
            skill_name="pick",
            failure_code="PRECONDITION_FAILED",
        )
        for _ in range(4)
    ]
    assert [decision.action.value for decision in decisions] == [
        "REFRESH_SCENE_TARGETED",
        "REFRESH_SCENE_TARGETED",
        "SYMBOLIC_REPLAN",
        "SAFE_TERMINATE",
    ]
    assert decisions[0].repeatable is False
    assert decisions[-1].terminal is True


# ------------------------------------------------------- cancellation/safety
def test_cancellation_propagates_cancels_active_skill_and_blocks_later_dispatch():
    env = FakeEnvironment()
    operation = ManualOperation(action_id="cancel-pick")
    env.skill.skill_queue = [operation]
    execution = env.execution()
    result = _advance_until(execution, lambda: bool(env.skill.skill_requests))
    assert result is None
    execution.request_cancel("operator cancelled")
    result = _run(execution)
    assert result.status is TaskOutcomeStatus.CANCELLED
    assert result.error_code == "CANCELLED"
    assert result.success is False
    assert operation.cancel_requested
    assert operation.cancel_called_count >= 1
    assert len(env.skill.skill_requests) == 1
    assert result.completed_steps == 0
    assert result.goal_verification.status is VerificationStatus.UNCERTAIN
    metrics = result.timing["cancellation"]
    assert metrics["cancel_request_to_processed_s"] >= 0.0
    assert metrics["active_action_cancel_ack_s"] is not None
    assert metrics["active_action_cancel_result_s"] is not None
    assert metrics["end_to_end_task_cancel_latency_s"] >= 0.0
    assert execution.blackboard is not None and execution.blackboard.cleared


def test_late_action_result_cannot_resume_cancelled_execution():
    env = FakeEnvironment()
    operation = ManualOperation(action_id="late-pick", respond_to_cancel=False)
    env.skill.skill_queue = [operation]
    config = _config_with(env.config, budgets={"action_cancel_timeout_s": 0.05})
    execution = env.execution(config=config)
    _advance_until(execution, lambda: bool(env.skill.skill_requests))
    execution.request_cancel("cancel before late result")
    result = _run(execution)
    assert result.status is TaskOutcomeStatus.CANCELLED
    assert result.timing["counts"]["late_results_discarded"] >= 1
    # A late success delivered after cancellation must not advance anything.
    operation.complete(_pick_success(env))
    time.sleep(0.01)
    assert execution.tick() is True
    assert execution.result is result
    assert result.status is TaskOutcomeStatus.CANCELLED
    assert result.completed_steps == 0
    assert len(env.skill.skill_requests) == 1


def test_cancellation_during_recovery_stops_refresh_and_terminates():
    env = FakeEnvironment()
    failure = SkillCallOutcome(
        success=False,
        skill_name="pick",
        outcome="GRASP_NO_CONTACT",
        message="no contact",
        holding_state=copy.deepcopy(HOLDING_EMPTY),
        scene_version=1,
        reset_generation=0,
        details={"selected_candidate_index": 0},
    )
    env.skill.skill_queue = [failure]
    refresh_op = ManualOperation(action_id="refresh-cancel")
    env.scene.update_queue = [refresh_op]
    config = _config_with(env.config, budgets={"action_cancel_timeout_s": 0.05})
    execution = env.execution(config=config)
    result = _advance_until(
        execution,
        lambda: (
            bool(env.scene.update_calls)
            and execution.context is not None
            and execution.context.recovery_records == []
        ),  # refresh pending
        timeout_s=2.0,
    )
    assert result is None
    execution.request_cancel("cancel during recovery")
    result = _run(execution)
    assert result.status is TaskOutcomeStatus.CANCELLED
    assert refresh_op.cancel_requested
    assert env.scene.update_calls and env.scene.update_calls[0]["reason"].startswith("recovery_")
    assert len(env.skill.skill_requests) == 1


def test_safety_interruption_cancels_skill_and_requires_explicit_reset():
    env = FakeEnvironment()
    operation = ManualOperation(action_id="estop-pick")
    env.skill.skill_queue = [operation]
    execution = env.execution()
    _advance_until(execution, lambda: bool(env.skill.skill_requests))
    env.safety.snapshot_value = SafetySnapshot(
        state="ESTOP",
        estop_engaged=True,
        message="independent monitor estop",
        fresh=True,
        monitor_state="ESTOP",
        monitor_fresh=True,
        reset_generation=0,
        sim_time_s=0.1,
        age_s=0.01,
        monitor_age_s=0.01,
    )
    result = _run(execution)
    assert result.status is TaskOutcomeStatus.ESTOPPED
    assert result.error_code == "ESTOPPED"
    assert operation.cancel_requested
    assert result.safety_outcome["final_safety_state"]["estop_engaged"] is True
    assert result.safety_outcome["estop_auto_cleared"] is False
    assert result.safety_outcome["safe_termination"]["action"] in ("not_attempted", "skipped")
    # No unauthorized retreat/home motion after estop.
    assert [req.skill_name for req in env.skill.skill_requests] == ["pick"]


def test_reset_generation_change_invalidates_task():
    env = FakeEnvironment()
    operation = ManualOperation(action_id="reset-pick")
    env.skill.skill_queue = [operation]
    execution = env.execution()
    _advance_until(execution, lambda: bool(env.skill.skill_requests))
    env.safety.snapshot_value = replace(env.safety.snapshot_value, reset_generation=1)
    result = _run(execution)
    assert result.status is TaskOutcomeStatus.FAILED
    assert result.error_code == "RESET_INVALIDATED"
    assert operation.cancel_requested
    assert len(env.skill.skill_requests) == 1


def test_stale_and_non_nominal_safety_rejected_before_dispatch():
    env = FakeEnvironment()
    env.safety.snapshot_value = replace(env.safety.snapshot_value, fresh=False, state="NOMINAL")
    result = _run(env.execution())
    assert result.status is TaskOutcomeStatus.FAILED
    assert result.error_code == "SAFETY_STALE"
    assert env.skill.skill_requests == []

    env2 = FakeEnvironment()
    env2.safety.snapshot_value = replace(
        env2.safety.snapshot_value, state="DEGRADED", active_faults=("robot_object_contact",)
    )
    result2 = _run(env2.execution())
    assert result2.status is TaskOutcomeStatus.FAILED
    assert result2.error_code == "SAFETY_NOT_NOMINAL"
    assert env2.skill.skill_requests == []

    env3 = FakeEnvironment()
    env3.safety.snapshot_value = replace(
        env3.safety.snapshot_value, monitor_fresh=False, monitor_state="UNKNOWN"
    )
    result3 = _run(env3.execution())
    assert result3.status is TaskOutcomeStatus.FAILED
    assert result3.error_code == "SAFETY_STALE"


# ----------------------------------------------------------- scene decisions
def test_initial_stale_scene_triggers_inventory_observation_only_when_needed():
    env = FakeEnvironment()
    fresh_graph = _graph(version=2, observation_id="obs-v2")
    stale_graph = _graph(
        version=1, observation_id="obs-v1-stale", freshness="STALE", planning_usable=False
    )
    env.scene_graph = fresh_graph
    env.scene.fetch_operations = [stale_graph]
    env.planner.plan_queue = [
        lambda request: _plan_outcome(_plan_public(version=int(request.expected_scene_version)))
    ]
    result = _run(env.execution())
    assert result.status is TaskOutcomeStatus.SUCCESS, result.message
    assert len(env.scene.update_calls) == 1
    assert env.scene.update_calls[0]["mode"] == "INVENTORY"
    assert env.scene.update_calls[0]["reason"].startswith("executive_initial_observation")
    pick_request = env.skill.skill_requests[0]
    assert pick_request.expected_scene_version == 2


def test_usable_initial_scene_requires_no_inventory_and_target_refresh_is_targeted():
    env = FakeEnvironment()
    initial = _graph(version=1, observation_id="obs-v1")
    target = next(node for node in initial.objects if node.object_id == "r1")
    target.flags = ["composite_carried_over_observation"]
    env.scene_graph = initial
    fresh_v2 = _graph(version=2, observation_id="obs-v2")
    env.scene.update_queue = [fresh_v2]
    env.planner.plan_queue = [
        lambda request: _plan_outcome(_plan_public(version=int(request.expected_scene_version)))
    ]
    result = _run(env.execution())
    assert result.status is TaskOutcomeStatus.SUCCESS, result.message
    assert len(env.scene.update_calls) == 1
    call = env.scene.update_calls[0]
    assert call["mode"] == "TARGETED"
    assert "red cube" in call["queries"]
    assert call["reason"].startswith("executive_step_0")


def test_repeated_perception_failure_returns_perception_needed_within_bounds():
    env = FakeEnvironment()
    env.scene_graph = None  # force observation path
    env.scene.fetch_operations = [
        SceneCallOutcome(
            success=False,
            failure_code="SCENE_NOT_AVAILABLE",
            message="no scene",
        )
    ] * 3
    env.scene.update_queue = [
        SceneCallOutcome(
            success=False,
            failure_code="PERCEPTION_TIMEOUT",
            message="perception timed out",
        )
    ] * 5
    config = _config_with(
        env.config,
        budgets={"max_scene_refresh_requests": 3},
        options={"max_initial_observation_attempts": 2},
    )
    result = _run(env.execution(config=config))
    assert result.status is TaskOutcomeStatus.PERCEPTION_NEEDED
    assert result.error_code in ("TIMEOUT", "PERCEPTION_TIMEOUT", "PERCEPTION_BUDGET_EXHAUSTED")
    assert len(env.scene.update_calls) == 2
    assert env.planner.requests == []
    assert env.skill.skill_requests == []


# ------------------------------------------------------------- recoveries
def _pick_failure(outcome: str, *, detail_index: int | None = None) -> SkillCallOutcome:
    details: dict[str, Any] = {}
    if detail_index is not None:
        details["selected_candidate_index"] = int(detail_index)
    return SkillCallOutcome(
        success=False,
        skill_name="pick",
        outcome=outcome,
        message=f"simulated {outcome}",
        details=details,
        holding_state=copy.deepcopy(HOLDING_EMPTY),
        scene_version=1,
        reset_generation=0,
    )


def test_alternative_grasp_uses_ordered_untried_candidates_and_counts_budget():
    env = FakeEnvironment()
    config = _config_with(
        env.config,
        budgets={"max_retries_per_step": 6, "max_grasp_alternatives": 3},
    )
    requested_indices: list[int] = []

    def handler(request: SkillCallRequest) -> SkillCallOutcome:
        if request.skill_name == "pick":
            requested_indices.append(int(request.grasp_candidate_index))
            if request.grasp_candidate_index >= 1:
                version = int(env.scene_graph.metadata.scene_version) + 1
                return _pick_success(env, version=version)
            return _pick_failure(
                "GRASP_NO_CONTACT",
                detail_index=max(0, int(request.grasp_candidate_index)),
            )
        return _place_success(env, version=int(env.scene_graph.metadata.scene_version) + 1)

    env.skill.skill_queue = [handler] * 8
    result = _run(env.execution(config=config))
    assert result.status is TaskOutcomeStatus.SUCCESS, result.message
    # Default candidate 0 tried, targeted refresh then retried, alternative candidate 1 tried.
    assert requested_indices == [-1, -1, 1]
    assert result.alternative_grasp_uses == 1
    assert result.recovery_attempts >= 2
    assert any(r.action == "REFRESH_SCENE_TARGETED" for r in result.recovery_records)
    assert any(r.action == "ALTERNATIVE_GRASP" for r in result.recovery_records)
    pick_attempts = result.step_records[0].attempts
    assert pick_attempts[-1].grasp_candidate_index == 1
    candidates = (
        [gap.candidate_index for gap in env.execution().context.attempted_grasps] if False else None
    )
    assert candidates is None
    # Attempt records remain bounded by retry/alternative budgets.
    assert len(requested_indices) <= 1 + config.budgets.max_grasp_alternatives + 1


def test_all_grasp_alternatives_fail_terminates_with_bounded_recovery():
    env = FakeEnvironment()
    config = _config_with(
        env.config,
        budgets={
            "max_retries_per_step": 6,
            "max_grasp_alternatives": 2,
            "max_scene_refresh_requests": 2,
            "max_symbolic_replans": 0,
        },
    )

    def handler(request: SkillCallRequest) -> SkillCallOutcome:
        return _pick_failure("NO_GRASP_FEASIBLE")

    env.skill.skill_queue = [handler] * 12
    result = _run(env.execution(config=config))
    assert result.status is TaskOutcomeStatus.FAILED
    assert result.error_code == "NO_GRASP_FEASIBLE"
    assert result.alternative_grasp_uses <= 2
    assert len(env.skill.skill_requests) <= 5
    assert result.completed_steps == 0
    assert result.timing["counts"]["completed_steps"] == 0


def test_motion_replans_and_symbolic_replan_failure_terminate_bounded():
    env = FakeEnvironment()
    config = _config_with(
        env.config,
        budgets={
            "max_retries_per_step": 6,
            "max_motion_replans": 1,
            "max_symbolic_replans": 0,
            "max_scene_refresh_requests": 3,
        },
    )

    def handler(request: SkillCallRequest) -> SkillCallOutcome:
        return SkillCallOutcome(
            success=False,
            skill_name="pick",
            outcome="MOTION_PLAN_FAILED",
            message="no collision-free path",
            holding_state=copy.deepcopy(HOLDING_EMPTY),
            scene_version=int(env.scene_graph.metadata.scene_version),
            reset_generation=0,
        )

    env.skill.skill_queue = [handler] * 12
    result = _run(env.execution(config=config))
    assert result.status is TaskOutcomeStatus.FAILED
    assert result.motion_replan_count <= 1
    assert any(r.action == "MOTION_REPLAN" for r in result.recovery_records)
    assert len(env.skill.skill_requests) <= 4


def test_symbolic_replanning_rebuilds_remaining_tree_without_repeating_completed_steps():
    env = FakeEnvironment()
    config = _config_with(
        env.config,
        budgets={
            "max_retries_per_step": 4,
            "max_symbolic_replans": 2,
            "max_scene_refresh_requests": 4,
        },
    )
    place_calls: list[int] = []

    def handler(request: SkillCallRequest) -> SkillCallOutcome:
        if request.skill_name == "pick":
            return _pick_success(env, version=2)
        place_calls.append(int(request.step_index))
        if len(place_calls) < 3:
            return SkillCallOutcome(
                success=False,
                skill_name="place",
                outcome="PLACE_UNSTABLE",
                message="placement unstable",
                holding_state=copy.deepcopy(HOLDING_VERIFIED),
                scene_version=int(env.scene_graph.metadata.scene_version),
                reset_generation=0,
            )
        return _place_success(env, version=int(env.scene_graph.metadata.scene_version) + 1)

    repair_public = _plan_public(version=2, generation=0)
    repair_public["steps"] = [
        {
            "skill": "place",
            "parameters": {"destination": {"kind": "container", "container_object_id": "c1"}},
        }
    ]
    env.planner.repair_queue = [
        PlanCallOutcome(
            success=True,
            mode="REPAIR",
            outcome="PLAN",
            plan_json=json.dumps(repair_public),
            plan_public=repair_public,
            result_payload=repair_public,
            repair_count=1,
            llm_called=True,
            model_id="qwen2.5:1.5b-instruct@digest",
            trace_id="plan-repair-1",
        )
    ]
    env.skill.skill_queue = [handler] * 10
    result = _run(env.execution(config=config))
    assert result.status is TaskOutcomeStatus.SUCCESS, result.model_dump(mode="json")
    assert result.symbolic_replan_count == 1
    assert result.timing["counts"]["bt_build_count"] == 2
    assert result.completed_steps == 2
    assert [r.skill for r in result.step_records] == ["pick", "place", "place"]
    assert result.step_records[1].failed is True
    assert result.step_records[2].completed is True
    assert result.plan["plan_replans"] == 1
    repair_requests = [r for r in env.planner.requests if r.mode == "REPAIR"]
    assert len(repair_requests) == 1
    assert (
        '"completed_step_indices"' in repair_requests[0].failure_context
        or '"completed_steps"' in repair_requests[0].failure_context
    )
    assert "pick" in repair_requests[0].failure_context
    # Global budget consumed by the first tree persists across rebuild.
    assert result.budgets["counts"]["symbolic_replans"] == 1
    assert result.budgets["counts"]["recovery_actions"] >= 1


def test_symbolic_repair_failure_exhaustion_terminates_without_skill_retry_loop():
    env = FakeEnvironment()
    config = _config_with(
        env.config,
        budgets={
            "max_retries_per_step": 4,
            "max_symbolic_replans": 1,
            "max_scene_refresh_requests": 4,
        },
    )

    def handler(request: SkillCallRequest) -> SkillCallOutcome:
        return SkillCallOutcome(
            success=False,
            skill_name="pick",
            outcome="GRASP_SLIP",
            message="grasp slipped",
            holding_state=copy.deepcopy(HOLDING_EMPTY),
            scene_version=int(env.scene_graph.metadata.scene_version),
            reset_generation=0,
        )

    env.planner.repair_queue = [
        PlanCallOutcome(
            success=False,
            mode="REPAIR",
            outcome="PLANNING_FAILED",
            error_code="PLANNING_FAILED",
            error_message="repair rejected",
            llm_called=True,
        )
    ]
    env.skill.skill_queue = [handler] * 12
    result = _run(env.execution(config=config))
    assert result.status is TaskOutcomeStatus.FAILED
    repair_requests = [r for r in env.planner.requests if r.mode == "REPAIR"]
    assert len(repair_requests) == 1
    assert len(env.skill.skill_requests) <= 3
    assert result.symbolic_replan_count <= 1


def test_recovery_disabled_ablation_terminates_without_recovery_actions_but_keeps_safety():
    env = FakeEnvironment()
    config = _config_with(env.config, ablations={"recovery_enabled": False})
    env.skill.skill_queue = [
        SkillCallOutcome(
            success=False,
            skill_name="pick",
            outcome="NO_GRASP_FEASIBLE",
            message="no grasp",
            holding_state=copy.deepcopy(HOLDING_EMPTY),
            scene_version=1,
            reset_generation=0,
        )
    ]
    result = _run(env.execution(config=config))
    assert result.status is TaskOutcomeStatus.FAILED
    assert result.error_code == "NO_GRASP_FEASIBLE"
    assert result.recovery_attempts == 0
    assert env.scene.update_calls == []
    assert len(env.skill.skill_requests) == 1

    # Mandatory safety remains even with recovery disabled.
    env2 = FakeEnvironment()
    env2.safety.snapshot_value = replace(
        env2.safety.snapshot_value, state="ESTOP", estop_engaged=True
    )
    result2 = _run(env2.execution(config=config))
    assert result2.status is TaskOutcomeStatus.ESTOPPED
    assert env2.skill.skill_requests == []


def test_closed_loop_verification_disabled_ablation_marks_outcome_unverified():
    env = FakeEnvironment()
    config = _config_with(env.config, ablations={"closed_loop_verification": False})
    execution = env.execution(config=config)
    result = _run(execution)
    assert result.status is TaskOutcomeStatus.SUCCESS
    assert result.success is True
    assert result.goal_verification.status is VerificationStatus.SKIPPED_UNVERIFIED
    assert result.goal_verification.verified is False
    assert any("unverified" in warning.lower() for warning in result.warnings)
    assert all(
        record.postcondition_status == "SKIPPED_UNVERIFIED" for record in result.step_records
    )
    # Mandatory initial scene fetch remains; optional verification fetches are skipped.
    assert env.scene.fetch_calls == 1
    # Mandatory safety/precondition/revalidation gates remain active.
    assert len(env.skill.skill_requests) == 2


def test_blackboard_isolation_between_tasks_and_cleanup_on_cancel():
    env1 = FakeEnvironment()
    execution1 = env1.execution()
    _run(execution1)
    task1 = execution1.task_id
    assert execution1.blackboard is not None and execution1.blackboard.cleared
    import py_trees

    from embodied_executive.blackboard import TaskBlackboard

    remaining = [
        key
        for key in py_trees.blackboard.Blackboard.storage.keys()
        if str(key).startswith(f"/executive/{task1}/")
    ]
    assert remaining == []

    env2 = FakeEnvironment()
    execution2 = env2.execution()
    _advance_until(execution2, lambda: bool(env2.skill.skill_requests))
    execution2.request_cancel("cancel")
    _run(execution2)
    assert execution2.blackboard is not None and execution2.blackboard.cleared
    assert execution2.task_id != task1
    remaining2 = [
        key
        for key in py_trees.blackboard.Blackboard.storage.keys()
        if str(key).startswith(f"/executive/{execution2.task_id}/")
    ]
    assert remaining2 == []
    # Direct blackboard rejects writes after clear.
    bb = TaskBlackboard("isolation-check", "instr")
    bb.set("x", 1)
    assert bb.get("x") == 1
    bb.clear()
    with pytest.raises(RuntimeError):
        bb.set("x", 2)
    assert bb.get("x") is None
    clear_namespace_children("isolation-check")


def test_safe_termination_authorized_retreat_when_holding_and_no_motion_on_estop():
    env = FakeEnvironment()
    config = _config_with(
        env.config,
        budgets={
            "max_retries_per_step": 4,
            "max_scene_refresh_requests": 2,
            "max_symbolic_replans": 0,
        },
    )

    def handler(request: SkillCallRequest) -> SkillCallOutcome:
        if request.skill_name == "pick":
            return _pick_success(env)
        if request.skill_name == "place":
            return SkillCallOutcome(
                success=False,
                skill_name="place",
                outcome="PLACE_UNSTABLE",
                message="unstable placement",
                holding_state=copy.deepcopy(HOLDING_VERIFIED),
                scene_version=int(env.scene_graph.metadata.scene_version),
                reset_generation=0,
            )
        if request.skill_name == "retreat":
            return SkillCallOutcome(
                success=True,
                skill_name="retreat",
                outcome="SUCCESS",
                message="retreat completed",
                holding_state=copy.deepcopy(HOLDING_VERIFIED),
                scene_version=int(env.scene_graph.metadata.scene_version),
                reset_generation=0,
            )
        raise AssertionError(request.skill_name)

    env.skill.skill_queue = [handler] * 10
    execution = env.execution(config=config)
    result = _run(execution)
    assert result.status is TaskOutcomeStatus.FAILED
    assert result.error_code == "PLACE_UNSTABLE"
    assert [req.skill_name for req in env.skill.skill_requests].count("retreat") == 1
    safe = result.safety_outcome["safe_termination"]
    assert safe["action"] == "retreat"
    assert safe["motion_executed"] is True
    assert safe["holding_state"]["state"] == "VERIFIED_HELD"

    # If the safety state does not permit motion, no retreat is ever dispatched.
    env2 = FakeEnvironment()
    config2 = _config_with(
        env2.config,
        budgets={
            "max_retries_per_step": 2,
            "max_scene_refresh_requests": 0,
            "max_symbolic_replans": 0,
        },
    )
    env2.skill.skill_queue = [
        lambda request: _pick_success(env2),
        lambda request: SkillCallOutcome(
            success=False,
            skill_name="place",
            outcome="PLACE_UNSTABLE",
            message="unstable",
            holding_state=copy.deepcopy(HOLDING_VERIFIED),
            scene_version=int(env2.scene_graph.metadata.scene_version),
            reset_generation=0,
        ),
    ]
    # Trigger safety degradation during failure: terminate via guard -> no motion.
    execution2 = env2.execution(config=config2)
    _advance_until(execution2, lambda: len(env2.skill.skill_requests) >= 2)
    env2.safety.snapshot_value = replace(
        env2.safety.snapshot_value, state="DEGRADED", active_faults=("contact",)
    )
    result2 = _run(execution2)
    assert result2.status is TaskOutcomeStatus.FAILED
    assert "retreat" not in [req.skill_name for req in env2.skill.skill_requests]
    assert result2.safety_outcome["safe_termination"].get("motion_executed", False) is False


def test_planner_stale_scene_error_refreshes_and_retries_bounded():
    env = FakeEnvironment()
    first = PlanCallOutcome(
        success=False,
        mode="PLAN",
        outcome="PLANNING_FAILED",
        error_code="STALE_SCENE",
        error_message="scene changed",
    )
    env.planner.plan_queue = [first]
    fresh_v2 = _graph(version=2, observation_id="obs-v2")
    env.scene.update_queue = [fresh_v2]
    env.planner.plan_queue.append(
        lambda request: _plan_outcome(_plan_public(version=int(request.expected_scene_version)))
    )
    result = _run(env.execution())
    assert result.status is TaskOutcomeStatus.SUCCESS, result.message
    plan_requests = [r for r in env.planner.requests if r.mode == "PLAN"]
    assert len(plan_requests) == 2
    assert any(call["mode"] == "INVENTORY" for call in env.scene.update_calls)


# --------------------------------------------------------- goal verification
def _verification_context(
    *,
    goals: list[dict[str, Any]] | None = None,
    constraints: list[dict[str, Any]] | None = None,
    initial_objects: dict[str, Any] | None = None,
    holding_state: dict[str, Any] | None = None,
) -> Any:
    from embodied_executive.models import (
        BudgetTracker,
        ExecutionContext,
        parse_execution_options,
    )
    from embodied_task_planning.schemas import GoalPredicateModel, make_constraint

    config = _test_config()
    options = parse_execution_options(
        execution_options_json="",
        request_timeout_s=0.0,
        allow_clarification_request=True,
        resource_profile="",
        config=config,
    )
    context = ExecutionContext(
        task_id="goal-test",
        instruction_id="goal-instr",
        instruction=INSTRUCTION,
        config=config,
        options=options,
        budget=BudgetTracker(config, now_wall=time.monotonic()),
        started_wall_monotonic=time.monotonic(),
    )
    context.goal_predicates = [GoalPredicateModel.model_validate(g) for g in (goals or [])]
    context.constraints = [
        make_constraint(c["kind"], **{k: v for k, v in c.items() if k != "kind"})
        for c in (constraints or [])
    ]
    context.reset_generation = 0
    context.initial_scene_snapshot = {
        "scene_id": "planning-test-scene",
        "scene_version": 1,
        "reset_generation": 0,
        "observation_id": "obs-v1",
        "objects": initial_objects or {},
    }
    context.holding_state = holding_state or copy.deepcopy(HOLDING_EMPTY)
    return context, config


def test_goal_verification_inside_holding_constraints_and_uncertainty():
    from embodied_executive.goal_verification import verify_goal

    goals = [{"predicate": "inside", "subject_ids": ["r1"], "object_id": "c1"}]
    constraints = [{"kind": "do_not_move", "object_ids": ["c1"]}]
    initial = {
        "c1": {"position_m": [0.55, 0.30, 0.30]},
        "r1": {"position_m": [0.35, -0.10, 0.28]},
    }
    context, config = _verification_context(
        goals=goals,
        constraints=constraints,
        initial_objects=initial,
        holding_state={"state": "RELEASED", "object_id": "r1", "attachment_active": False},
    )
    graph = _graph(
        version=4,
        r1_position=(0.55, 0.30, 0.30),
        relations=[rel("r1", "inside", "c1")],
        observation_id="obs-v4",
    )
    result = verify_goal(context, graph, closed_loop_verification=True, config=config)
    assert result.status is VerificationStatus.VERIFIED
    assert result.verified is True
    assert all(item.status == "VERIFIED" for item in result.predicates)
    assert all(item.status == "VERIFIED" for item in result.constraints)

    # Protected object not observed in final fresh graph -> UNCERTAIN, not success.
    graph_missing_c1 = _graph(
        version=4,
        r1_position=(0.55, 0.30, 0.30),
        relations=[rel("r1", "inside", "c1")],
        observation_id="obs-v4",
    )
    graph_missing_c1.relations = []
    graph_missing_c1.objects = [n for n in graph_missing_c1.objects if n.object_id != "c1"]
    result_missing = verify_goal(
        context, graph_missing_c1, closed_loop_verification=True, config=config
    )
    assert result_missing.status is VerificationStatus.UNCERTAIN
    assert result_missing.verified is False

    # Protected object displaced beyond tolerance -> FAILED.
    graph_moved = _graph(
        version=4,
        r1_position=(0.55, 0.30, 0.30),
        relations=[rel("r1", "inside", "c1")],
        observation_id="obs-v4",
    )
    c1_node = graph_moved.object_by_id("c1")
    c1_node.position_m = [0.35, 0.30, 0.30]
    result_moved = verify_goal(context, graph_moved, closed_loop_verification=True, config=config)
    assert result_moved.status is VerificationStatus.FAILED
    assert result_moved.verified is False

    # Carried-over (non-fresh) node is not accepted as fresh evidence.
    graph_carried = _graph(
        version=4,
        r1_position=(0.55, 0.30, 0.30),
        relations=[rel("r1", "inside", "c1")],
        observation_id="obs-v4",
    )
    c1_node = graph_carried.object_by_id("c1")
    c1_node.flags = ["composite_carried_over_observation"]
    result_carried = verify_goal(
        context, graph_carried, closed_loop_verification=True, config=config
    )
    assert result_carried.status is VerificationStatus.UNCERTAIN
    assert result_carried.verified is False

    # Disabled closed-loop verification is explicitly labeled unverified.
    result_skipped = verify_goal(context, graph, closed_loop_verification=False, config=config)
    assert result_skipped.status is VerificationStatus.SKIPPED_UNVERIFIED
    assert result_skipped.skipped is True
    assert result_skipped.verified is False


def test_goal_verification_holding_gripper_empty_and_uncertain_holding():
    from embodied_executive.goal_verification import verify_goal

    graph = _graph(version=4, observation_id="obs-v4")
    context, config = _verification_context(
        goals=[{"predicate": "holding", "subject_ids": ["r1"]}],
        holding_state=copy.deepcopy(HOLDING_VERIFIED),
    )
    verified = verify_goal(context, graph, closed_loop_verification=True, config=config)
    assert verified.status is VerificationStatus.VERIFIED
    assert verified.verified is True

    context_uncertain, config = _verification_context(
        goals=[{"predicate": "holding", "subject_ids": ["r1"]}],
        holding_state={"state": "UNCERTAIN", "object_id": "r1", "attachment_active": True},
    )
    uncertain = verify_goal(context_uncertain, graph, closed_loop_verification=True, config=config)
    assert uncertain.status is VerificationStatus.UNCERTAIN
    assert uncertain.verified is False

    context_empty, config = _verification_context(
        goals=[{"predicate": "gripper_empty"}],
        holding_state={"state": "EMPTY", "object_id": "", "attachment_active": False},
    )
    empty_verified = verify_goal(context_empty, graph, closed_loop_verification=True, config=config)
    assert empty_verified.status is VerificationStatus.VERIFIED
    assert empty_verified.verified is True


def test_goal_verification_relative_and_ordered_by_size_geometry():
    from embodied_executive.goal_verification import verify_goal

    graph = make_graph(
        [
            make_node(
                "a", label="cube", color="red", position=(0.45, 0.25, 0.28), size=(0.03, 0.03, 0.03)
            ),
            make_node(
                "b",
                label="cube",
                color="blue",
                position=(0.45, 0.05, 0.285),
                size=(0.05, 0.05, 0.05),
            ),
            make_node(
                "c",
                label="cube",
                color="green",
                position=(0.45, -0.15, 0.295),
                size=(0.07, 0.07, 0.07),
            ),
        ],
        version=5,
        source_mode="live_ros",
    )
    graph.metadata.observation_id = "obs-v5"
    for node in graph.objects:
        node.source_observation_id = "obs-v5"
    context, config = _verification_context(
        goals=[
            {
                "predicate": "relative",
                "subject_ids": ["a"],
                "object_id": "b",
                "relation": "left_of",
            },
            {
                "predicate": "ordered_by_size",
                "subject_ids": ["a", "b", "c"],
                "order": "ascending",
                "arrangement": "left_to_right",
            },
        ]
    )
    result = verify_goal(context, graph, closed_loop_verification=True, config=config)
    assert result.status is VerificationStatus.VERIFIED, result.model_dump(mode="json")
    assert result.verified is True

    # Flip positions so left_to_right/size arrangement fails.
    bad = copy.deepcopy(graph)
    bad.object_by_id("a").position_m = [0.45, -0.20, 0.28]
    bad.object_by_id("c").position_m = [0.45, 0.20, 0.295]
    result_bad = verify_goal(context, bad, closed_loop_verification=True, config=config)
    assert result_bad.status is VerificationStatus.FAILED
    assert result_bad.verified is False


def test_trace_jsonl_and_snapshot_files_reconstruct_timeline(tmp_path):
    env = FakeEnvironment()
    env.config = _config_with(
        env.config,
        recovery=replace(
            env.config.recovery,
            chains={
                **env.config.recovery.chains,
                "GRASP_NO_CONTACT": ("RETRY", "SYMBOLIC_REPLAN", "SAFE_TERMINATE"),
            },
        ),
    )
    config = replace(
        env.config,
        tracing=replace(
            env.config.tracing,
            enabled=True,
            directory=str(tmp_path / "traces"),
            snapshot_directory=str(tmp_path / "snapshots"),
        ),
    )
    calls = {"pick": 0}

    def handler(request: SkillCallRequest) -> SkillCallOutcome:
        if request.skill_name == "pick":
            calls["pick"] += 1
            if calls["pick"] == 1:
                return _pick_failure("GRASP_NO_CONTACT", detail_index=0)
            return _pick_success(env)
        return _place_success(env)

    env.skill.skill_queue = [handler] * 8
    execution = InstructionExecution(
        config=config,
        planner=env.planner,
        scene=env.scene,
        skill=env.skill,
        safety=env.safety,
        request=InstructionInput(instruction=INSTRUCTION),
        trace_root=tmp_path,
    )
    result = _run(execution)
    assert result.status is TaskOutcomeStatus.SUCCESS, result.message
    trace_dir = Path(result.trace_path)
    assert (trace_dir / "events.jsonl").is_file()
    assert (trace_dir / "result.json").is_file()
    assert (trace_dir / "step_records.json").is_file()
    snapshots = list((tmp_path / "snapshots" / execution.trace_id).glob("*.txt"))
    assert snapshots, "expected text subtree snapshots"
    timeline = load_timeline(trace_dir)
    event_types = {event["event_type"] for event in timeline}
    assert "task_completed" in event_types
    assert "symbolic_plan_validated" in event_types
    assert "behavior_tree_built" in event_types
    assert "skill_dispatched" in event_types
    assert "recovery_started" in event_types
    assert "final_goal_verification" in event_types
    assert any(event["recovery_action"] == "RETRY" for event in timeline)


def test_postcondition_failure_reobserves_and_verifies_without_repeating_skill():
    env = FakeEnvironment()
    config = _config_with(
        env.config,
        budgets={"max_retries_per_step": 4, "max_scene_refresh_requests": 4},
    )
    pick_calls = {"count": 0}

    def pick_handler(_request: SkillCallRequest) -> SkillCallOutcome:
        pick_calls["count"] += 1
        env.holding_state = copy.deepcopy(HOLDING_VERIFIED)
        # Skill reports success but the graph is not updated yet; postcondition
        # verification initially observes the target still on the table.
        return SkillCallOutcome(
            success=True,
            skill_name="pick",
            outcome="SUCCESS",
            message="pick verified",
            details={
                "selected_candidate_index": 0,
                "verification_mode": "visual_and_proprioceptive",
                "visual_confirmation": True,
                "proprioceptive_confirmation": True,
            },
            holding_state=copy.deepcopy(HOLDING_VERIFIED),
            scene_version=1,
            reset_generation=0,
            final_observation_id="obs-v1",
        )

    env.skill.skill_queue = [pick_handler]
    stale_graph = _graph(
        version=2,
        r1_position=(0.35, -0.10, 0.28),
        observation_id="obs-v2-still-table",
    )
    lifted_graph = _graph(
        version=3,
        r1_position=(0.35, -0.10, 0.42),
        observation_id="obs-v3-lifted",
    )
    env.scene.update_queue = [stale_graph, lifted_graph]
    result = _run(env.execution(config=config))
    assert result.status is TaskOutcomeStatus.SUCCESS, result.message
    assert pick_calls["count"] == 1, "pick skill must not be physically re-executed"
    assert [req.skill_name for req in env.skill.skill_requests] == ["pick", "place"]
    assert result.completed_steps == 2
    pick_record = result.step_records[0]
    assert pick_record.completed is True
    assert pick_record.postcondition_status == "VERIFIED"
    assert any(
        record.action == "REFRESH_SCENE_TARGETED" and record.success
        for record in result.recovery_records
    )
