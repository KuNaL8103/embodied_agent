"""ROS 2 task-planner node integration tests with a deterministic mock Ollama server."""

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
    from planning_ros_test_utils import PlannerRosHarness

    created: list[PlannerRosHarness] = []

    def make(**kwargs: Any) -> PlannerRosHarness:
        instance = PlannerRosHarness(**kwargs)
        created.append(instance)
        return instance

    yield make
    for instance in created:
        instance.close()


def test_planner_ros_plan_extract_repair_feedback_and_result_fields(harness_factory):
    from planning_ros_test_utils import (
        extraction_payload,
        pick_place_plan_payload,
    )

    responses = [
        pick_place_plan_payload(),
        extraction_payload(),
        pick_place_plan_payload(),
    ]
    harness = harness_factory(responses=responses, timeout_s=10.0)
    feedback: list[Any] = []
    result = harness.send_goal(harness.make_goal(request_id="ros-plan-1"), feedback=feedback)
    assert result.success is True, result.error_message
    assert result.mode == "PLAN"
    assert result.outcome == "PLAN"
    assert result.request_id == "ros-plan-1"
    assert result.error_code == ""
    assert result.repair_count == 0
    assert result.plan_json
    plan = json.loads(result.plan_json)
    assert plan["status"] == "PLAN"
    assert [step["skill"] for step in plan["steps"]] == ["pick", "place"]
    result_payload = json.loads(result.result_json)
    assert result_payload["status"] == "PLAN"
    assert result_payload["validation_report"]["valid"] is True
    assert result_payload["scene_version"] == 1
    assert result_payload["reset_generation"] == 0
    assert json.loads(result.queries_json) == []
    report = json.loads(result.validation_report_json)
    assert report["valid"] is True
    timing = json.loads(result.timing_json)
    assert timing["model"] == "qwen2.5:1.5b-instruct"
    assert timing["end_to_end_s"] >= 0.0
    assert result.trace_id.startswith("plan-")
    assert "qwen2.5:1.5b-instruct" in result.model_id
    phases = {item.feedback.phase for item in feedback}
    assert "RESOLVING_OBJECTS" in phases or "GENERATING_PLAN" in phases
    assert "COMPLETED" in phases
    assert any(item.feedback.request_id == "ros-plan-1" for item in feedback)

    # EXTRACT_QUERIES mode.
    extraction_result = harness.send_goal(harness.make_goal(mode="EXTRACT_QUERIES"))
    assert extraction_result.success is True, extraction_result.error_message
    assert extraction_result.outcome == "EXTRACTED"
    assert extraction_result.plan_json == ""
    extraction_json = json.loads(extraction_result.result_json)
    assert extraction_json["status"] == "EXTRACTED"
    assert extraction_json["resolution_status"] == "PLAN"
    assert json.loads(extraction_result.queries_json) == ["red cube", "blue container"]
    assert extraction_json["requires_perception"] is False

    # REPAIR mode with an invalid previous plan.
    invalid_previous = pick_place_plan_payload()
    invalid_previous["steps"] = [
        {"skill": "pick", "parameters": {"target_object_id": "missing_id"}},
        invalid_previous["steps"][1],
    ]
    repair_result = harness.send_goal(
        harness.make_goal(
            mode="REPAIR",
            previous_plan_json=json.dumps(invalid_previous),
            failure_context="deterministic validation rejected previous plan",
        )
    )
    assert repair_result.success is True, repair_result.error_message
    assert repair_result.outcome == "PLAN"
    assert repair_result.repair_count >= 1
    assert json.loads(repair_result.plan_json)["status"] == "PLAN"


def test_planner_ros_plan_uses_scene_reference_service_and_rejects_mismatch(harness_factory):
    from planning_ros_test_utils import default_scene_graph_json

    harness = harness_factory(
        responses=[{"status": "PLAN"}, {"status": "PLAN"}],
        serve_scene_service=True,
        timeout_s=10.0,
    )
    harness.scene_service_graph_json = default_scene_graph_json()
    harness.wait_until(
        lambda: any(
            name == harness.get_graph_service
            for name, _ in harness.client.get_service_names_and_types()
        ),
        5.0,
        "scene service creation",
    )
    # Give the node time to discover the mock GetSceneGraph service.
    time.sleep(0.8)
    harness.scene_service_graph_json = default_scene_graph_json()
    from planning_ros_test_utils import pick_place_plan_payload

    harness.server.responses = [pick_place_plan_payload()]
    goal = harness.make_goal(scene_graph_json="", scene_reference="latest")
    result = harness.send_goal(goal)
    assert result.success is True, result.error_message
    assert harness.scene_service_calls == 1
    assert json.loads(result.result_json)["status"] == "PLAN"

    mismatch_goal = harness.make_goal(
        scene_graph_json=default_scene_graph_json(), scene_reference="different_scene"
    )
    calls_before = len(harness.server.chat_calls)
    mismatch = harness.send_goal(mismatch_goal)
    assert mismatch.success is False
    assert mismatch.error_code == "SCENE_REFERENCE_MISMATCH"
    assert mismatch.plan_json == ""
    assert len(harness.server.chat_calls) == calls_before


def test_planner_ros_cancellation_timeout_and_late_response_rejection(harness_factory):
    from planning_ros_test_utils import pick_place_plan_payload

    harness = harness_factory(
        responses=[pick_place_plan_payload(), pick_place_plan_payload()],
        delay_s=2.0,
        timeout_s=10.0,
    )
    goal = harness.make_goal(request_id="cancel-me")
    handle, future = harness.start_goal(goal)
    assert handle is not None
    harness.wait_until(
        lambda: harness.server is not None and len(harness.server.chat_calls) >= 1,
        5.0,
        "model request started",
    )
    cancel_future = handle.cancel_goal_async()
    harness.wait_until(lambda: cancel_future.done(), 5.0, "cancel request")
    result = harness.wait_result(future, timeout_s=8.0)
    assert result.success is False
    assert result.outcome == "CANCELLED"
    assert result.error_code == "CANCELLED"
    assert result.plan_json == ""
    result_payload = json.loads(result.result_json)
    assert result_payload["status"] == "PLANNING_FAILED"
    assert result_payload["steps"] == []

    # Node remains responsive after cancellation; next request succeeds.
    harness.server.delay_s = 0.0
    harness.server.responses = [pick_place_plan_payload()]
    ok = harness.send_goal(harness.make_goal(request_id="after-cancel"))
    assert ok.success is True, ok.error_message
    assert ok.outcome == "PLAN"

    # Timeout path with a slow model response.
    timeout_harness = harness_factory(
        responses=[pick_place_plan_payload()],
        delay_s=1.5,
        timeout_s=0.35,
    )
    started = time.monotonic()
    timed_out = timeout_harness.send_goal(
        timeout_harness.make_goal(request_id="timeout-me"), timeout_s=8.0
    )
    elapsed = time.monotonic() - started
    assert timed_out.success is False
    assert timed_out.error_code == "REQUEST_TIMEOUT"
    assert timed_out.plan_json == ""
    assert elapsed < 5.0


def test_planner_ros_busy_missing_server_missing_model_and_unavailable_handling(
    harness_factory,
):
    from planning_ros_test_utils import (
        DEFAULT_MODEL,
        pick_place_plan_payload,
        unused_local_endpoint,
    )

    # Busy: concurrent request rejected while first generation is active.
    busy = harness_factory(responses=[pick_place_plan_payload()], delay_s=1.2, timeout_s=10.0)
    handle, future = busy.start_goal(busy.make_goal(request_id="busy-first"))
    assert handle is not None
    busy.wait_until(
        lambda: busy.server is not None and len(busy.server.chat_calls) >= 1,
        5.0,
        "first request active",
    )
    second = busy.send_goal(busy.make_goal(request_id="busy-second"), timeout_s=5.0)
    assert second.success is False
    assert second.error_code == "BUSY"
    assert second.outcome == "ERROR"
    assert second.plan_json == ""
    first = busy.wait_result(future, timeout_s=8.0)
    assert first.success is True, first.error_message
    assert first.outcome == "PLAN"

    # Missing server.
    harness = harness_factory(
        endpoint=unused_local_endpoint(),
        model=DEFAULT_MODEL,
        timeout_s=5.0,
    )
    unavailable = harness.send_goal(harness.make_goal(request_id="unavailable"))
    assert unavailable.success is False
    assert unavailable.error_code == "OLLAMA_UNAVAILABLE"
    assert unavailable.plan_json == ""
    assert unavailable.result_json

    # Missing model.
    missing_model = harness_factory(responses=[], model="missing-model:1b", timeout_s=5.0)
    missing = missing_model.send_goal(missing_model.make_goal(request_id="missing-model"))
    assert missing.success is False
    assert missing.error_code == "MODEL_UNAVAILABLE"
    assert missing.plan_json == ""


def test_planner_ros_stale_scene_and_scene_change_during_generation(harness_factory):
    from planning_ros_test_utils import (
        default_scene_graph_json,
        pick_place_plan_payload,
    )
    from planning_test_utils import make_graph, make_node

    stale_graph = make_graph(
        [
            make_node("r1", label="cube", color="red", position=(0.35, -0.1, 0.28)),
        ],
        freshness="STALE",
        planning_usable=False,
    )
    harness = harness_factory(responses=[pick_place_plan_payload()], timeout_s=10.0)
    stale = harness.send_goal(
        harness.make_goal(scene_graph_json=stale_graph.canonical_json(compact=True))
    )
    assert stale.success is False
    assert stale.error_code == "STALE_SCENE"
    assert stale.plan_json == ""
    assert harness.server is not None
    assert len(harness.server.chat_calls) == 0

    # Scene changes during generation: reject late plan result.
    harness.wait_until(
        lambda: harness.scene_pub.get_subscription_count() >= 1,
        5.0,
        "planner scene subscription",
    )
    harness.publish_scene_graph(version=1, generation=0)
    time.sleep(0.2)
    slow = harness_factory(
        responses=[pick_place_plan_payload()],
        delay_s=1.2,
        timeout_s=10.0,
    )
    slow.wait_until(
        lambda: slow.scene_pub.get_subscription_count() >= 1,
        5.0,
        "slow planner scene subscription",
    )
    slow.publish_scene_graph(version=1, generation=0)
    time.sleep(0.2)
    handle, future = slow.start_goal(
        slow.make_goal(
            request_id="scene-change",
            scene_graph_json=default_scene_graph_json(version=1, generation=0),
        )
    )
    assert handle is not None
    slow.wait_until(
        lambda: slow.server is not None and len(slow.server.chat_calls) >= 1,
        5.0,
        "model request active before scene change",
    )
    slow.publish_scene_graph(version=2, generation=0)
    result = slow.wait_result(future, timeout_s=8.0)
    assert result.success is False
    assert result.error_code == "SCENE_CHANGED"
    assert result.plan_json == ""
    assert json.loads(result.result_json)["status"] == "PLANNING_FAILED"

    # Version mismatch against a newer published scene graph is rejected before
    # any model call.
    slow.publish_scene_graph(version=3, generation=0)
    time.sleep(0.2)
    calls_before = len(slow.server.chat_calls)
    outdated = slow.send_goal(
        slow.make_goal(
            scene_graph_json=default_scene_graph_json(version=1, generation=0),
            request_id="stale-version",
        )
    )
    assert outdated.success is False
    assert outdated.error_code == "STALE_SCENE"
    assert len(slow.server.chat_calls) == calls_before


def test_planner_ros_runtime_graph_audit_no_execution_or_privileged_interfaces(
    harness_factory,
):
    harness = harness_factory(
        responses=[{"status": "PLAN"}],
        timeout_s=10.0,
    )
    services = {name for name, _ in harness.client.get_service_names_and_types()}
    topics = {name for name, _ in harness.client.get_topic_names_and_types()}
    # Integration tests share a ROS domain in one pytest process, so unrelated
    # components from other harnesses may be visible in the global graph. Audit
    # the planner harness's unique namespace here; isolated-domain real-model
    # validation performs the global graph audit.
    planner_interfaces = {
        name
        for name in services | topics
        if harness.action_name in name
        or harness.scene_topic in name
        or harness.get_graph_service in name
    }
    assert any(harness.action_name in name for name in services)
    assert any(harness.scene_topic in name for name in topics)
    forbidden_markers = (
        "/sim_eval",
        "/eval/",
        "/skills/execute",
        "/arm_controller",
        "/gripper_controller",
        "/motion/",
    )
    for marker in forbidden_markers:
        assert not any(marker in name for name in planner_interfaces), (
            marker,
            planner_interfaces,
        )
    # No skill/motion/privileged interface names appear in the planner node log.
    log = harness.log_tail(5000)
    for marker in ("ExecuteSkill", "/sim_eval", "/eval/", "/skills/execute", "/arm_controller"):
        assert marker not in log
