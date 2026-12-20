"""ROS 2 scene-node integration tests (synthetic calibrated observations, mock perception)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

pytestmark = [pytest.mark.integration, pytest.mark.mock]


@pytest.fixture()
def harness_factory():
    from scene_ros_test_utils import SceneRosHarness

    created: list[SceneRosHarness] = []

    def make(**kwargs):
        instance = SceneRosHarness(**kwargs)
        created.append(instance)
        return instance

    yield make
    for instance in created:
        instance.close()


def test_scene_update_graph_markers_service_and_no_privileged_interfaces(harness_factory):
    harness = harness_factory()
    obs_id = harness.publish_observation(2.0)
    result, feedback = harness.send_update(harness.make_update_goal(reason="integration"))
    assert result is not None
    message = result.result
    assert message.success is True, message.error_message
    assert message.completion_status == "SUCCESS"
    assert message.failure_code == ""
    assert message.graph.scene_id
    assert message.graph.reset_generation == 0
    assert message.graph.observation_id == obs_id
    assert message.graph.planning_usable is True
    assert message.graph.scene_freshness == "CURRENT"
    assert message.graph.frame_id == "world"
    assert any(phase.feedback.phase == "REQUESTING_PERCEPTION" for phase in feedback)
    objects = list(message.graph.objects)
    semantic = [obj for obj in objects if obj.node_kind == "semantic_object"]
    unknown = [obj for obj in objects if obj.node_kind == "unknown_obstacle"]
    assert len(semantic) == 1 and semantic[0].label == "cube"
    assert len(unknown) == 1
    assert semantic[0].object_id.startswith("scene_obj_")
    graph_payload = json.loads(message.graph_json)
    assert graph_payload["scene_id"] == message.graph.scene_id
    assert graph_payload["metadata"]["planning_usable"] is True
    assert graph_payload["metadata"]["source_mode"] == "live_ros"
    llm_view = json.loads(message.llm_view_json)
    assert llm_view["scene_version"] == 1
    assert len(llm_view["objects"]) == 2
    collision = json.loads(message.collision_scene_json)
    assert collision["source_mode"] == "live_ros"
    assert collision["scene_version"] == message.graph.scene_version
    assert {item["source"] for item in collision["objects"]} == {"perception_estimate"}
    # Published graph/markers/diagnostics.
    harness.wait_until(lambda: len(harness.graph_messages) >= 1, 2.0, "graph publication")
    harness.wait_until(lambda: len(harness.marker_messages) >= 1, 2.0, "marker publication")
    harness.wait_until(lambda: len(harness.diagnostic_messages) >= 1, 2.0, "diagnostics")
    assert harness.graph_messages[-1].scene_id == message.graph.scene_id
    assert len(harness.marker_messages[-1].markers) >= 2
    diag_values = {
        kv.key: kv.value
        for status in harness.diagnostic_messages[-1].status
        if status.name == "scene_node"
        for kv in status.values
    }
    assert diag_values["planning_usable"] == "true"
    assert int(diag_values["object_count"]) == 2
    # GetSceneGraph service returns typed JSON and planning status.
    response = harness.call_get_graph(require_planning_usable=True)
    assert response.available is True
    assert response.planning_usable is True
    assert response.freshness_state == "CURRENT"
    assert response.scene_version == message.graph.scene_version
    assert response.reset_generation == 0
    assert json.loads(response.graph_json)["scene_id"] == response.graph.scene_id
    assert "planning_usable=True" in response.message
    # Runtime graph audit: no privileged evaluation interfaces in normal mode.
    services = {name for name, _ in harness.client.get_service_names_and_types()}
    topics = {name for name, _ in harness.client.get_topic_names_and_types()}
    assert not any("/sim_eval" in name or "/eval/" in name for name in services)
    assert not any("/sim_eval" in name or "/eval/" in name for name in topics)


def test_scene_freshness_policy_stable_aged_robot_camera_move_and_stale(harness_factory):
    # STABLE_AGED: observation aged beyond short fresh window while signals stayed stable.
    harness = harness_factory(delay_s=0.35)
    obs_id = harness.publish_observation(2.0)
    handle, future = harness.send_update_async(harness.make_update_goal(reason="aged"))
    harness.wait_until(lambda: len(harness.fake.goals) >= 1, 2.0, "perception goal started")
    harness.publish_clock(12.0)
    harness.publish_joint_state(12.0)
    result = harness.wait_result(future, timeout_s=5.0)
    assert result.result.success is True, result.result.error_message
    aged_graph = json.loads(result.result.graph_json)
    assert aged_graph["metadata"]["scene_freshness"] == "STABLE_AGED"
    assert aged_graph["metadata"]["planning_usable"] is True
    assert aged_graph["metadata"]["observation_id"] == obs_id
    assert any("STABLE_AGED" in warning for warning in aged_graph["metadata"]["warnings"])
    # Robot moved during inference -> rejected.
    harness.publish_observation(20.0)
    handle, future = harness.send_update_async(harness.make_update_goal(reason="robot_move"))
    previous_goals = len(harness.fake.goals)
    harness.wait_until(
        lambda: len(harness.fake.goals) > previous_goals, 2.0, "second perception goal"
    )
    harness.publish_clock(20.2)
    harness.publish_joint_state(20.2, positions=[0.2, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
    result = harness.wait_result(future, timeout_s=5.0)
    assert result.result.success is False
    assert result.result.failure_code == "ROBOT_MOVED_DURING_INFERENCE"
    # Camera moved during inference -> rejected.
    reset_joints = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]
    harness.publish_joint_state(20.2, positions=reset_joints)
    harness.publish_observation(30.0)
    handle, future = harness.send_update_async(harness.make_update_goal(reason="camera_move"))
    previous_goals = len(harness.fake.goals)
    harness.wait_until(
        lambda: len(harness.fake.goals) > previous_goals, 2.0, "third perception goal"
    )
    moved_position = np.array([1.25, -0.48, 0.88])
    harness.publish_camera_tf(30.1, position=moved_position)
    result = harness.wait_result(future, timeout_s=5.0)
    assert result.result.success is False
    assert result.result.failure_code == "CAMERA_MOVED_DURING_INFERENCE"
    # Restore original camera transform before next observation.
    from scene_test_utils import CAMERA_POSITION

    harness.publish_camera_tf(31.0, position=CAMERA_POSITION)
    # Hard planning age exceeded -> stale rejection.
    harness.publish_observation(40.0)
    handle, future = harness.send_update_async(harness.make_update_goal(reason="stale"))
    previous_goals = len(harness.fake.goals)
    harness.wait_until(
        lambda: len(harness.fake.goals) > previous_goals, 2.0, "fourth perception goal"
    )
    harness.publish_clock(700.0)
    harness.publish_joint_state(700.0)
    result = harness.wait_result(future, timeout_s=5.0)
    assert result.result.success is False
    assert result.result.failure_code == "STALE_OBSERVATION"


def test_scene_missing_transforms_joint_state_observation_and_perception_failure(harness_factory):
    # Missing camera transform.
    harness = harness_factory(include_camera_tf=False)
    harness.publish_observation(2.0, camera_tf=False)
    result, _ = harness.send_update(harness.make_update_goal())
    assert result.result.success is False
    assert result.result.failure_code == "TF_UNAVAILABLE"
    # Missing joint state.
    harness2 = harness_factory()
    harness2.publish_observation(2.0, publish_joint=False)
    result, _ = harness2.send_update(harness2.make_update_goal())
    assert result.result.success is False
    assert result.result.failure_code == "JOINT_STATE_UNAVAILABLE"
    # Missing observation timeout.
    harness3 = harness_factory(parameter_overrides={"observation_wait_timeout_s": 0.15})
    result, _ = harness3.send_update(harness3.make_update_goal(), timeout_s=3.0)
    assert result.result.success is False
    assert result.result.failure_code == "MISSING_OBSERVATION"
    # Perception structured failure propagation.
    harness4 = harness_factory(failure_code="MODEL_UNAVAILABLE")
    harness4.publish_observation(2.0)
    result, _ = harness4.send_update(harness4.make_update_goal(), timeout_s=3.0)
    assert result.result.success is False
    assert result.result.failure_code == "MODEL_UNAVAILABLE"
    assert result.result.completion_status in ("FAILED", "STALE_OBSERVATION")


def test_scene_reset_invalidation_and_new_generation_id_not_reused(harness_factory):
    harness = harness_factory()
    harness.publish_observation(2.0)
    first, _ = harness.send_update(harness.make_update_goal())
    assert first.result.success
    first_graph = json.loads(first.result.graph_json)
    old_ids = {obj["object_id"] for obj in first_graph["objects"]}
    assert old_ids
    # Reset generation change invalidates the latest graph immediately.
    harness.publish_diagnostics(1, 2.5)
    harness.wait_until(
        lambda: (
            harness.scene._latest_graph is not None
            and harness.scene._latest_graph.metadata.scene_freshness == "RESET_INVALIDATED"
        ),
        2.0,
        "graph invalidation",
    )
    response = harness.call_get_graph(require_planning_usable=True)
    assert response.available is True
    assert response.planning_usable is False
    assert response.freshness_state == "RESET_INVALIDATED"
    assert "not planning usable" in response.message
    # New observation from reset generation 1 builds a fresh graph with new IDs.
    harness.publish_observation(3.0, reset_generation=1)
    second, _ = harness.send_update(harness.make_update_goal())
    assert second.result.success, second.result.error_message
    second_graph = json.loads(second.result.graph_json)
    assert second_graph["metadata"]["reset_generation"] == 1
    new_ids = {
        obj["object_id"] for obj in second_graph["objects"] if obj["node_kind"] == "semantic_object"
    }
    old_semantic_ids = {
        obj["object_id"] for obj in first_graph["objects"] if obj["node_kind"] == "semantic_object"
    }
    assert new_ids and new_ids.isdisjoint(old_semantic_ids)


def test_repeated_same_generation_diagnostics_preserves_joint_history(harness_factory):
    harness = harness_factory()
    harness.publish_observation(2.0)
    harness.wait_until(
        lambda: harness.scene._nearest_joint_sample(2.0) is not None,
        2.0,
        "initial joint sample",
    )
    for _ in range(5):
        harness.publish_diagnostics(0, 2.0)
        time.sleep(0.05)
        assert harness.scene._nearest_joint_sample(2.0) is not None
    harness.publish_diagnostics(1, 2.1)
    harness.wait_until(
        lambda: harness.scene._reset_generation == 1,
        2.0,
        "generation 1 diagnostics",
    )
    assert harness.scene._nearest_joint_sample(2.0) is None


def test_scene_targeted_queries_hints_and_invalid_action_fields(harness_factory):
    from scene_ros_test_utils import default_detection_specs

    mask = default_detection_specs()[0]["mask"]

    def provider(goal):
        query = list(goal.queries)[0] if goal.queries else "cube"
        return [
            {
                "label": "cube",
                "matched_query": query,
                "mask": mask,
                "confidence": 0.85,
                "color": "red",
            }
        ]

    harness = harness_factory(detection_provider=provider)
    harness.publish_observation(2.0)
    goal = harness.make_update_goal(reason="targeted_request")
    goal.mode = "TARGETED"
    goal.queries = ["red cube"]
    goal.manipulation_hint_json = json.dumps(
        {
            "relocation_hints": [
                {
                    "persistent_id": "hint_cube_1",
                    "expected_center_xyz": [0.5, 0.0, 0.285],
                    "radius_m": 0.15,
                    "expected_label": "cube",
                    "expected_color": "red",
                    "min_geometry_quality": 0.2,
                }
            ]
        }
    )
    result, _feedback = harness.send_update(goal)
    assert result is not None
    message = result.result
    assert message.success is True, (message.failure_code, message.error_message)
    assert message.completion_status == "SUCCESS"
    assert list(harness.fake.goals[-1].queries) == ["red cube"]
    request_metadata = json.loads(message.metadata_json)
    assert request_metadata.get("request_mode") == "TARGETED"
    assert request_metadata.get("request_queries") == ["red cube"]
    graph = json.loads(message.graph_json)
    assert any(item.get("node_kind") == "semantic_object" for item in graph.get("objects", []))

    harness2 = harness_factory()
    harness2.publish_observation(3.0)
    bad_mode = harness2.make_update_goal(reason="bad_mode")
    bad_mode.mode = "SOMETHING_ELSE"
    result, _ = harness2.send_update(bad_mode)
    assert result.result.success is False
    assert result.result.failure_code == "INVALID_MODE"
    empty_targeted = harness2.make_update_goal(reason="empty_targeted")
    empty_targeted.mode = "TARGETED"
    result, _ = harness2.send_update(empty_targeted)
    assert result.result.success is False
    assert result.result.failure_code == "INVALID_QUERY"
    bad_hint = harness2.make_update_goal(reason="bad_hint")
    bad_hint.manipulation_hint_json = "{not-json"
    result, _ = harness2.send_update(bad_hint)
    assert result.result.success is False
    assert result.result.failure_code == "INVALID_MANIPULATION_HINT"


def test_scene_cancellation_timeout_busy_and_callback_responsiveness(harness_factory):
    # Cancellation during inference returns CANCELLED promptly.
    harness = harness_factory(delay_s=5.0)
    harness.publish_observation(2.0)
    handle, future = harness.send_update_async(harness.make_update_goal(reason="cancel"))
    harness.wait_until(lambda: len(harness.fake.goals) >= 1, 2.0, "perception goal started")
    cancel_future = handle.cancel_goal_async()
    harness.wait_until(lambda: cancel_future.done(), 2.0, "cancel response")
    result = harness.wait_result(future, timeout_s=4.0)
    assert result.result.success is False
    assert result.result.completion_status == "CANCELLED"
    assert result.result.failure_code == "CANCELLED"
    # Timeout rejects a slow perception request.
    harness2 = harness_factory(
        delay_s=2.0,
        parameter_overrides={"perception_timeout_s": 0.25, "action_result_timeout_margin_s": 0.05},
    )
    harness2.publish_observation(2.0)
    started = time.monotonic()
    result, _ = harness2.send_update(harness2.make_update_goal(reason="timeout"), timeout_s=4.0)
    elapsed = time.monotonic() - started
    assert result.result.success is False
    assert result.result.failure_code == "PERCEPTION_TIMEOUT"
    assert elapsed < 2.5
    # Concurrent update rejection.
    harness3 = harness_factory(delay_s=0.5)
    harness3.publish_observation(2.0)
    handle, future = harness3.send_update_async(harness3.make_update_goal(reason="first"))
    harness3.wait_until(lambda: len(harness3.fake.goals) >= 1, 2.0, "first goal active")
    second, _ = harness3.send_update(harness3.make_update_goal(reason="second"), timeout_s=3.0)
    assert second.result.success is False
    assert second.result.failure_code == "SCENE_BUSY"
    # Observation subscription callbacks remain responsive while inference waits.
    obs_id = "obs-g0-t2500000000"
    harness3.publish_observation(2.5)
    harness3.wait_until(
        lambda: harness3.scene.buffer.get(obs_id) is not None, 2.0, "observation during update"
    )
    assert harness3.scene._active_update_id is not None
    first_result = harness3.wait_result(future, timeout_s=5.0)
    assert first_result.result.success is True


def test_scene_invalid_depth_table_failure_and_unknown_obstacle_collision_payload(
    harness_factory,
):
    harness = harness_factory()
    harness.publish_observation(2.0)
    result, _ = harness.send_update(harness.make_update_goal())
    assert result.result.success is True
    graph = json.loads(result.result.graph_json)
    kinds = {obj["node_kind"] for obj in graph["objects"]}
    assert {"semantic_object", "unknown_obstacle"} <= kinds
    collision = json.loads(result.result.collision_scene_json)
    object_ids = {item["object_id"] for item in collision["objects"]}
    unknown_ids = {
        obj["object_id"] for obj in graph["objects"] if obj["node_kind"] == "unknown_obstacle"
    }
    assert unknown_ids <= object_ids
    # All-zero depth is rejected explicitly without publishing a usable graph.
    harness.publish_observation(5.0, depth=np.zeros((480, 640), dtype=np.float32))
    result, _ = harness.send_update(harness.make_update_goal())
    assert result.result.success is False
    assert result.result.failure_code in ("INVALID_DEPTH", "TABLE_PLANE_FAILED")
    # Table-conflict failure reports explicit invalid/unusable graph status.
    from scene_test_utils import render_tabletop_depth

    shifted_depth, _ = render_tabletop_depth([], table_top_z=0.35)
    harness.publish_observation(8.0, depth=shifted_depth)
    result, _ = harness.send_update(harness.make_update_goal())
    assert result.result.success is False
    assert result.result.failure_code == "TABLE_PLANE_FAILED"
    failed_graph = json.loads(result.result.graph_json)
    assert failed_graph["metadata"]["planning_usable"] is False
    assert failed_graph["metadata"]["scene_quality"] == "INVALID"
