"""ROS 2 integration tests for the behavior-tree executive node (mock servers)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

pytestmark = [pytest.mark.integration, pytest.mark.mock]


@pytest.fixture()
def harness_factory():
    from executive_ros_test_utils import ExecutiveRosHarness

    created: list[ExecutiveRosHarness] = []

    def make(**kwargs: Any) -> ExecutiveRosHarness:
        harness = ExecutiveRosHarness(**kwargs)
        created.append(harness)
        harness.start()
        return harness

    yield make
    for harness in created:
        harness.close()


def test_executive_nominal_pipeline_feedback_result_snapshot_status_and_trace(harness_factory):
    from executive_ros_test_utils import INSTRUCTION

    from embodied_executive.trace import load_timeline

    harness = harness_factory(trace_enabled=True)
    feedback: list[Any] = []
    result = harness.run_instruction(
        harness.make_goal(instruction=INSTRUCTION, instruction_id="ros-nominal-1"),
        feedback=feedback,
        timeout_s=45.0,
    )
    assert result is not None
    assert result.success is True, result.message
    assert result.status == "SUCCESS"
    assert result.instruction_id == "ros-nominal-1"
    assert result.completed_steps == 2
    assert result.failed_steps == 0
    assert result.recovery_attempts == 0
    plan = json.loads(result.plan_json)
    assert [step["skill"] for step in plan["steps"]] == ["pick", "place"]
    assert plan["validation_report"]["valid"] is True
    steps = json.loads(result.steps_json)
    assert [step["skill"] for step in steps] == ["pick", "place"]
    assert all(step["completed"] for step in steps)
    verification = json.loads(result.goal_verification_json)
    assert verification["status"] == "VERIFIED"
    assert verification["verified"] is True
    timing = json.loads(result.timing_json)
    assert timing["wall_s"]["total_instruction_wall_s"] >= 0.0
    assert timing["counts"]["completed_steps"] == 2
    assert timing["counts"]["llm_requests"] == 1
    assert timing["counts"]["perception_requests"] == 0
    assert json.loads(result.safety_outcome_json)["final_safety_state"]["state"] == "NOMINAL"
    recovery = json.loads(result.recovery_summary_json)
    assert recovery["recovery_attempts"] == 0
    # Feedback and status stream.
    feedback_objs = [item.feedback for item in feedback]
    assert feedback_objs
    stages = {fb.stage for fb in feedback_objs}
    assert "PLANNING" in stages
    assert "EXECUTING" in stages
    assert any(fb.current_skill == "pick" for fb in feedback_objs)
    assert any(fb.current_skill == "place" for fb in feedback_objs)
    assert any(fb.state == "COMPLETED" for fb in feedback_objs)
    harness.wait_until(lambda: len(harness.status_messages) >= 1, 5.0, "status topic")
    states = {str(msg.state) for msg in harness.status_messages}
    assert "RUNNING" in states
    assert "SUCCEEDED" in states
    # Planner and skill coordination over ROS interfaces.
    assert [req["mode"] for req in harness.planner_requests] == ["PLAN"]
    assert harness.planner_requests[0]["expected_scene_version"] == 1
    assert harness.planner_requests[0]["require_reset_generation"] is True
    assert [req["skill_name"] for req in harness.skill_requests] == ["pick", "place"]
    assert harness.skill_requests[0]["expected_scene_version"] == 1
    assert harness.skill_requests[1]["expected_scene_version"] == 2
    assert harness.skill_requests[1]["require_reset_generation"] is True
    assert json.loads(harness.skill_requests[0]["parameters_json"])["target_object_id"] == "r1"
    assert harness.scene_update_requests == []
    # Behavior-tree snapshot service and trace artifacts.
    snapshot = harness.call_snapshot(result.task_id)
    assert snapshot.available is True
    assert snapshot.task_id == result.task_id
    assert "task_root_supervisor" in snapshot.snapshot_text
    assert "plan_execution" in snapshot.snapshot_text
    snapshot_json = json.loads(snapshot.snapshot_json)
    assert snapshot_json["tree_status"] == "Status.SUCCESS"
    context = json.loads(snapshot.context_json)
    assert context["completed_step_indices"] == [0, 1]
    missing = harness.call_snapshot("some-other-task-id")
    assert missing.available is False
    trace_dir = Path(result.trace_path)
    assert trace_dir.is_dir()
    assert (trace_dir / "events.jsonl").is_file()
    assert (trace_dir / "result.json").is_file()
    timeline = load_timeline(trace_dir)
    event_types = {event["event_type"] for event in timeline}
    assert "instruction_validated" in event_types
    assert "symbolic_plan_validated" in event_types
    assert "behavior_tree_built" in event_types
    assert "skill_dispatched" in event_types
    assert "final_goal_verification" in event_types
    assert "task_completed" in event_types


def test_executive_clarification_and_infeasibility_propagation(harness_factory):
    ambiguous = {
        "status": "NEEDS_CLARIFICATION",
        "ambiguities": [
            {
                "kind": "multiple_matches",
                "description": "two red cubes",
                "reference": "the red cube",
                "candidate_object_ids": ["r1", "r2"],
                "question": "Which red cube should be moved?",
            }
        ],
        "reasons": ["ambiguous reference"],
    }
    harness = harness_factory()
    harness.planner_queue.append(
        {
            "success": True,
            "outcome": "NEEDS_CLARIFICATION",
            "result_payload": ambiguous,
            "clarification": {
                "question": "Which red cube should be moved?",
                "ambiguities": ambiguous["ambiguities"],
            },
            "queries": [],
        }
    )
    result = harness.run_instruction(timeout_s=20.0)
    assert result is not None
    assert result.success is False
    assert result.status == "NEEDS_CLARIFICATION"
    assert result.clarification_question == "Which red cube should be moved?"
    assert json.loads(result.clarification_json)["question"] == "Which red cube should be moved?"
    assert harness.skill_requests == []
    assert len(harness.planner_requests) == 1

    harness2 = harness_factory()
    harness2.planner_queue.append(
        {
            "success": True,
            "outcome": "INFEASIBLE",
            "result_payload": {
                "status": "INFEASIBLE",
                "reasons": ["Object exceeds conservative gripper opening width."],
            },
            "queries": [],
        }
    )
    result2 = harness2.run_instruction(timeout_s=20.0)
    assert result2 is not None
    assert result2.status == "INFEASIBLE"
    assert "gripper opening" in result2.message
    assert harness2.skill_requests == []
    assert len(harness2.planner_requests) == 1


def test_executive_busy_cancellation_and_followup_clean_state(harness_factory):
    harness = harness_factory()
    harness.skill_queue.append({"block_until_cancel": True, "max_wait_s": 20.0})
    handle1, future1 = harness.start_instruction(harness.make_goal(instruction_id="busy-first"))
    assert handle1 is not None and future1 is not None
    harness.wait_until(lambda: len(harness.skill_requests) >= 1, 15.0, "first skill dispatch")

    busy_result = harness.run_instruction(
        harness.make_goal(instruction_id="busy-second"), timeout_s=10.0
    )
    assert busy_result is not None
    assert busy_result.success is False
    assert busy_result.error_code == "BUSY"
    assert busy_result.status == "FAILED"
    assert not future1.done()

    cancel_started = time.monotonic()
    cancel_response = handle1.cancel_goal_async()
    harness.wait_until(lambda: cancel_response.done(), 5.0, "cancel goal response")
    ack_elapsed = time.monotonic() - cancel_started
    cancel_response.result()
    result1 = harness.wait_result(future1, timeout_s=15.0)
    assert result1.success is False
    assert result1.status == "CANCELLED"
    assert ack_elapsed < 3.0
    timing = json.loads(result1.timing_json)
    assert timing["cancellation"]["cancel_request_to_processed_s"] >= 0.0
    assert (
        timing["cancellation"].get("active_action_cancel_ack_s") is not None
        or timing["cancellation"].get("active_action_cancel_result_s") is not None
    )
    assert timing["cancellation"].get("end_to_end_task_cancel_latency_s") is not None
    assert len(harness.skill_requests) == 1

    result2 = harness.run_instruction(
        harness.make_goal(instruction_id="after-cancel"), timeout_s=30.0
    )
    assert result2 is not None
    assert result2.success is True, result2.message
    assert result2.status == "SUCCESS"
    assert result2.instruction_id == "after-cancel"
    assert [req["skill_name"] for req in harness.skill_requests] == ["pick", "pick", "place"]


def test_executive_safety_gating_timeout_and_no_auto_estop_reset(harness_factory):
    harness = harness_factory()
    harness.set_safety(state="ESTOP", estop=True, monitor="ESTOP", faults=["simulated_estop"])
    blocked = harness.run_instruction(
        harness.make_goal(instruction_id="estop-blocked"), timeout_s=10.0
    )
    assert blocked is not None
    assert blocked.success is False
    assert blocked.status == "ESTOPPED"
    assert blocked.error_code == "ESTOPPED"
    assert harness.planner_requests == []
    assert harness.skill_requests == []
    assert harness.scene_update_requests == []

    harness.set_safety(state="NOMINAL", estop=False, monitor="NOMINAL", faults=[])
    harness.skill_queue.append({"delay_s": 1.2, "outcome": "SUCCESS", "message": "slow"})
    handle, future = harness.start_instruction(harness.make_goal(instruction_id="safety-interrupt"))
    assert handle is not None and future is not None
    harness.wait_until(lambda: len(harness.skill_requests) >= 1, 15.0, "skill started")
    harness.set_safety(state="DEGRADED", estop=False, monitor="NOMINAL", faults=["contact"])
    result = harness.wait_result(future, timeout_s=15.0)
    assert result.status == "FAILED"
    assert result.error_code == "SAFETY_NOT_NOMINAL"
    assert [req["skill_name"] for req in harness.skill_requests] == ["pick"]
    safety = json.loads(result.safety_outcome_json)
    assert safety["estop_auto_cleared"] is False
    assert safety["final_safety_state"]["state"] == "DEGRADED"
    assert safety["safe_termination"].get("motion_executed", False) is False

    harness.set_safety(state="NOMINAL", estop=False, monitor="NOMINAL", faults=[])
    harness.skill_queue.append({"delay_s": 2.0})
    started = time.monotonic()
    timeout_result = harness.run_instruction(
        harness.make_goal(instruction_id="deadline-task", timeout_s=0.2), timeout_s=10.0
    )
    elapsed = time.monotonic() - started
    assert timeout_result is not None
    assert timeout_result.status == "TIMEOUT"
    assert timeout_result.error_code == "DEADLINE_EXCEEDED", (
        f"status={timeout_result.status} error_code={timeout_result.error_code} "
        f"message={timeout_result.message!r} elapsed={elapsed:.3f} "
        f"timing={timeout_result.timing_json} steps={timeout_result.steps_json} "
        f"recovery={timeout_result.recovery_summary_json}"
    )
    assert elapsed < 4.0


def test_executive_targeted_scene_refresh_and_planner_stale_scene_recovery(harness_factory):
    from executive_ros_test_utils import make_scene_graph

    initial = make_scene_graph(version=1, observation_id="obs-v1")
    target = initial.object_by_id("r1")
    target.flags = ["composite_carried_over_observation"]
    fresh = make_scene_graph(version=2, observation_id="obs-v2")
    harness = harness_factory(graph=initial)
    harness.scene_update_queue.append({"graph": fresh})
    result = harness.run_instruction(timeout_s=30.0)
    assert result is not None
    assert result.success is True, result.message
    assert len(harness.scene_update_requests) == 1
    request = harness.scene_update_requests[0]
    assert request["mode"] == "TARGETED"
    assert "red cube" in request["queries"]
    assert request["force_refresh"] is True
    assert request["reason"].startswith("executive_step_0")
    assert harness.skill_requests[0]["expected_scene_version"] == 2

    harness2 = harness_factory(graph=make_scene_graph(version=1))
    harness2.planner_queue.append(
        {
            "success": False,
            "outcome": "PLANNING_FAILED",
            "error_code": "STALE_SCENE",
            "error_message": "planner rejected stale graph",
        }
    )
    fresh_v2 = make_scene_graph(version=2, observation_id="obs-v2b")
    harness2.scene_update_queue.append({"graph": fresh_v2})
    result2 = harness2.run_instruction(timeout_s=30.0)
    assert result2 is not None
    assert result2.success is True, result2.message
    modes = [req["mode"] for req in harness2.planner_requests]
    assert modes == ["PLAN", "PLAN"]
    assert any(req["mode"] == "INVENTORY" for req in harness2.scene_update_requests)


def test_executive_recovery_and_symbolic_replan_over_ros_actions(harness_factory):
    from executive_ros_test_utils import HOLDING_EMPTY, HOLDING_VERIFIED, plan_public

    harness = harness_factory()
    harness.skill_queue.append(
        {
            "success": False,
            "outcome": "GRASP_NO_CONTACT",
            "message": "gripper closed without contact",
            "holding_state": HOLDING_EMPTY,
            "details": {"selected_candidate_index": 0},
        }
    )
    result = harness.run_instruction(timeout_s=30.0)
    assert result is not None
    assert result.success is True, result.message
    assert result.recovery_attempts >= 1
    recovery = json.loads(result.recovery_summary_json)
    actions = [record["action"] for record in recovery["records"]]
    assert "REFRESH_SCENE_TARGETED" in actions
    assert [req["skill_name"] for req in harness.skill_requests] == ["pick", "pick", "place"]
    assert any(req["mode"] == "TARGETED" for req in harness.scene_update_requests)

    harness2 = harness_factory()
    place_calls = {"count": 0}

    def skill_handler(request: Any, _goal_handle: Any) -> Any:
        if request.skill_name == "pick":
            return None
        if request.skill_name == "place":
            place_calls["count"] += 1
            if place_calls["count"] <= 2:
                return {
                    "success": False,
                    "outcome": "PLACE_UNSTABLE",
                    "message": "placement unstable",
                    "holding_state": HOLDING_VERIFIED,
                    "scene_version": 2,
                    "generate_reset": 0,
                }
            return None
        return None

    harness2.skill_queue = [skill_handler] * 8
    repair_plan = plan_public(version=2, generation=0)
    repair_plan["steps"] = [
        {
            "skill": "place",
            "parameters": {"destination": {"kind": "container", "container_object_id": "c1"}},
        }
    ]
    harness2.repair_queue.append(
        {
            "success": True,
            "outcome": "PLAN",
            "plan_public": repair_plan,
            "result_payload": {
                "status": "PLAN",
                **repair_plan,
                "generation": {"llm_called": True, "repair_count": 1},
            },
            "repair_count": 1,
            "timing": {"node_wall_s": 0.01, "repair_latency_s": 0.01},
        }
    )
    result2 = harness2.run_instruction(timeout_s=45.0)
    assert result2 is not None
    assert result2.success is True, result2.message
    timing2 = json.loads(result2.timing_json)
    assert timing2["counts"]["symbolic_replan_count"] == 1
    assert result2.completed_steps == 2
    repair_requests = [req for req in harness2.planner_requests if req["mode"] == "REPAIR"]
    assert len(repair_requests) == 1
    assert "completed_steps" in repair_requests[0]["failure_context"]
    assert "pick" in repair_requests[0]["failure_context"]
    assert place_calls["count"] == 3
    plan = json.loads(result2.plan_json)
    assert plan["plan_replans"] == 1
    snapshots = json.loads(result2.steps_json)
    assert [step["skill"] for step in snapshots] == ["pick", "place", "place"]
    assert snapshots[1]["failed"] is True
    assert snapshots[2]["completed"] is True
