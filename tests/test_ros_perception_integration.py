"""ROS 2 perception node integration tests (mocked worker inference)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

pytestmark = [pytest.mark.integration, pytest.mark.mock]


@pytest.fixture()
def harness_factory():
    from perception_ros_test_utils import PerceptionRosHarness

    created: list[PerceptionRosHarness] = []

    def make(**kwargs):
        instance = PerceptionRosHarness(**kwargs)
        created.append(instance)
        return instance

    yield make
    for instance in created:
        instance.close()


def test_inventory_and_targeted_requests_result_serialization_and_debug(harness_factory):
    harness = harness_factory()
    obs_id = harness.publish_observation(10.0)
    harness.wait_for_observation(expected_id=obs_id)
    feedback: list = []
    goal = harness.make_goal(mode="INVENTORY", return_debug_image=True, timeout_sec=3.0)
    _handle, future = harness.send_goal_async(goal, feedback_callback=feedback.append)
    result = harness.wait_result(future, timeout_s=5.0)
    assert result is not None
    assert result.result.success is True
    assert result.result.completion_status == "SUCCESS"
    assert result.result.source_observation_id == obs_id
    assert result.result.frame_id == "camera_color_optical_frame"
    assert result.result.image_width == 64 and result.result.image_height == 64
    assert result.result.reset_generation == 0
    assert abs(result.result.stamp.sec + result.result.stamp.nanosec * 1e-9 - 10.0) < 1e-6
    assert result.result.detector_model_id == "IDEA-Research/grounding-dino-tiny"
    assert result.result.detector_revision == "a2bb814dd30d776dcf7e30523b00659f4f141c71"
    assert result.result.segmenter_model_id == "facebook/sam2.1-hiera-tiny"
    assert len(result.result.detections) == 1
    detection = result.result.detections[0]
    assert detection.detection_id == "det_0001"
    assert detection.label == "cube"
    assert detection.matched_query == "cube"
    assert detection.confidence == pytest.approx(0.80, abs=1e-5)
    assert list(detection.bbox_xyxy) == [4.0, 4.0, 60.0, 60.0]
    assert detection.mask_valid is True
    assert detection.mask_width == 64 and detection.mask_height == 64
    assert list(detection.mask_rle_counts) == [0, 64 * 64]
    assert detection.color == "red"
    assert detection.source == "grounding_dino"
    assert detection.source_observation_id == obs_id
    assert detection.ambiguous is False
    metadata = json.loads(result.result.metadata_json)
    assert metadata["source_observation_id"] == obs_id
    assert metadata["ros"]["debug_image_published"] is True
    assert metadata["pipeline_stats"]["final_detection_count"] == 1
    assert metadata["ros"]["worker_diagnostics"]["worker_result_s"] is not None
    assert any(f.feedback.phase == "DETECTING" for f in feedback)
    harness.wait_until(lambda: len(harness._debug_messages) >= 1, 2.0, "debug image publication")
    debug_message = harness._debug_messages[-1]
    assert debug_message.header.frame_id == "camera_color_optical_frame"
    assert debug_message.encoding == "rgb8"
    assert debug_message.width == 64 and debug_message.height == 64
    assert (
        abs(debug_message.header.stamp.sec + debug_message.header.stamp.nanosec * 1e-9 - 10.0)
        < 1e-6
    )
    # Overlay must be generated from the source image and model output.
    assert bytes(debug_message.data) != bytes(
        __import__("numpy")
        .tile(__import__("numpy").array([214, 38, 38], dtype="uint8"), 64 * 64)
        .tobytes()
    )

    targeted = harness.make_goal(
        mode="TARGETED", queries=["red cube"], return_debug_image=False, timeout_sec=3.0
    )
    target_result, _fb = harness.send_goal(targeted, timeout_s=5.0)
    assert target_result.result.success is True
    assert target_result.result.completion_status == "SUCCESS"
    assert list(target_result.result.requested_queries) == ["red cube"]
    assert list(target_result.result.processed_queries) == ["red cube"]
    assert target_result.result.detections[0].matched_query == "red cube"
    debug_count = len(harness._debug_messages)
    time.sleep(0.05)
    assert len(harness._debug_messages) == debug_count


def test_invalid_goals_rejected_with_structured_errors(harness_factory):
    harness = harness_factory()
    obs_id = harness.publish_observation(11.0)
    harness.wait_for_observation(expected_id=obs_id)
    cases = [
        (harness.make_goal(mode="BAD_MODE"), "INVALID_MODE"),
        (harness.make_goal(mode="TARGETED", queries=[]), "INVALID_QUERY"),
        (harness.make_goal(mode="TARGETED", queries=["   "]), "INVALID_QUERY"),
        (harness.make_goal(mode="INVENTORY", timeout_sec=-1.0), "INVALID_TIMEOUT"),
        (harness.make_goal(mode="INVENTORY", timeout_sec=99999.0), "INVALID_TIMEOUT"),
        (
            harness.make_goal(mode="INVENTORY", box_threshold_override=2.0),
            "INVALID_THRESHOLD",
        ),
        (
            harness.make_goal(mode="INVENTORY", resource_profile="gpu_split"),
            "UNVERIFIED_RESOURCE_PROFILE",
        ),
        (
            harness.make_goal(mode="INVENTORY", observation_id="missing-observation"),
            "MISSING_OBSERVATION",
        ),
    ]
    for goal, expected_code in cases:
        result, _feedback = harness.send_goal(goal, timeout_s=5.0)
        assert result is not None
        assert result.result.success is False
        assert result.result.failure_code == expected_code, (
            expected_code,
            result.result.failure_code,
            result.result.error_message,
        )
        assert result.result.error_message


def test_missing_observation_and_stale_and_reset_invalidation(harness_factory):
    harness = harness_factory(parameter_overrides={"observation_wait_timeout_s": 0.1})
    result, _feedback = harness.send_goal(
        harness.make_goal(mode="INVENTORY", timeout_sec=1.0), timeout_s=3.0
    )
    assert result.result.success is False
    assert result.result.failure_code == "MISSING_OBSERVATION"
    assert result.result.completion_status == "FAILED"

    obs_id = harness.publish_observation(20.0)
    harness.wait_for_observation(expected_id=obs_id)
    # Clock age beyond configured observation freshness limit.
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock

    clock_pub = harness.client_node.create_publisher(
        Clock, "/clock", QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    )
    clock = Clock()
    clock.clock.sec = 40
    clock.clock.nanosec = 0
    clock_pub.publish(clock)
    harness.wait_until(
        lambda: (harness.perception.buffer.sim_time_s or 0.0) >= 39.0,
        2.0,
        "clock update",
    )
    stale_result, _ = harness.send_goal(
        harness.make_goal(mode="INVENTORY", timeout_sec=1.0), timeout_s=3.0
    )
    assert stale_result.result.success is False
    assert stale_result.result.completion_status == "STALE_OBSERVATION"
    assert stale_result.result.failure_code in ("STALE_OBSERVATION", "RESET_INVALIDATED")

    # New observation then reset generation change must invalidate old results.
    obs2 = harness.publish_observation(41.0, reset_generation=1)
    harness.wait_for_observation(expected_id=obs2)
    goal = harness.make_goal(
        mode="INVENTORY",
        instruction="wait_reset",
        observation_id=obs2,
        return_debug_image=True,
        timeout_sec=3.0,
    )
    _handle, future = harness.send_goal_async(goal)
    harness.wait_until(
        lambda: harness.perception._active_request_id is not None,
        1.0,
        "active request",
    )
    harness.publish_reset_generation(2)
    result = harness.wait_result(future, timeout_s=5.0)
    assert result.result.success is False
    assert result.result.completion_status == "STALE_OBSERVATION"
    assert result.result.failure_code == "RESET_INVALIDATED"
    assert harness._debug_messages == []
    # Explicit old observation reference is rejected after reset as stale.
    old_ref, _ = harness.send_goal(
        harness.make_goal(mode="INVENTORY", observation_id=obs2, timeout_sec=1.0),
        timeout_s=3.0,
    )
    assert old_ref.result.success is False
    assert old_ref.result.failure_code == "RESET_INVALIDATED"


def test_cancellation_concurrent_policy_and_result_suppression(harness_factory):
    harness = harness_factory()
    obs_id = harness.publish_observation(30.0)
    harness.wait_for_observation(expected_id=obs_id)
    first_goal = harness.make_goal(
        mode="INVENTORY",
        instruction="slow_cancel",
        observation_id=obs_id,
        return_debug_image=True,
        timeout_sec=5.0,
    )
    handle, first_future = harness.send_goal_async(first_goal)
    assert handle.accepted
    harness.wait_until(
        lambda: harness.perception._active_request_id is not None,
        1.0,
        "first request active",
    )
    busy_result, _ = harness.send_goal(
        harness.make_goal(
            mode="INVENTORY",
            observation_id=obs_id,
            timeout_sec=2.0,
        ),
        timeout_s=3.0,
    )
    assert busy_result.result.success is False
    assert busy_result.result.failure_code == "PERCEPTION_BUSY"
    assert "busy" in busy_result.result.error_message
    cancel_future = handle.cancel_goal_async()
    harness.wait_until(lambda: cancel_future.done(), 2.0, "cancel response")
    result = harness.wait_result(first_future, timeout_s=5.0)
    assert result.result.success is False
    assert result.result.completion_status == "CANCELLED"
    assert result.result.failure_code == "CANCELLED"
    metadata = harness.parse_metadata(result)
    assert metadata["ros"]["worker_diagnostics"]["cancellation_ack_s"] is not None
    assert metadata["ros"]["worker_diagnostics"]["worker_completed_after_cancel"] is True
    assert harness._debug_messages == []
    # Worker remains alive and handles the next request.
    next_result, _ = harness.send_goal(
        harness.make_goal(mode="INVENTORY", observation_id=obs_id, timeout_sec=3.0),
        timeout_s=5.0,
    )
    assert next_result.result.success is True


def test_timeout_terminates_worker_discards_result_and_recovers(harness_factory):
    harness = harness_factory()
    obs_id = harness.publish_observation(40.0)
    harness.wait_for_observation(expected_id=obs_id)
    timeout_goal = harness.make_goal(
        mode="INVENTORY",
        instruction="timeout_ignore_cancel",
        observation_id=obs_id,
        return_debug_image=True,
        timeout_sec=0.35,
    )
    result, _feedback = harness.send_goal(timeout_goal, timeout_s=5.0)
    assert result.result.success is False
    assert result.result.completion_status == "TIMEOUT"
    assert result.result.failure_code == "INFERENCE_TIMEOUT"
    metadata = harness.parse_metadata(result)
    assert metadata["ros"]["worker_diagnostics"]["worker_terminated"] is True
    assert harness._debug_messages == []
    assert harness.perception.worker.stats.worker_termination_count == 1
    # New request starts a fresh worker and succeeds.
    recovered, _ = harness.send_goal(
        harness.make_goal(mode="INVENTORY", observation_id=obs_id, timeout_sec=3.0),
        timeout_s=5.0,
    )
    assert recovered.result.success is True
    assert harness.perception.worker.stats.worker_start_count == 2


def test_worker_failure_and_crash_are_explicit(harness_factory):
    harness = harness_factory()
    obs_id = harness.publish_observation(50.0)
    harness.wait_for_observation(expected_id=obs_id)
    failure, _ = harness.send_goal(
        harness.make_goal(
            mode="INVENTORY",
            instruction="failure",
            observation_id=obs_id,
            timeout_sec=3.0,
        ),
        timeout_s=5.0,
    )
    assert failure.result.success is False
    assert failure.result.completion_status == "FAILED"
    assert failure.result.failure_code == "MODEL_LOAD_FAILED"
    crash, _ = harness.send_goal(
        harness.make_goal(
            mode="INVENTORY",
            instruction="crash",
            observation_id=obs_id,
            timeout_sec=3.0,
        ),
        timeout_s=5.0,
    )
    assert crash.result.success is False
    assert crash.result.failure_code == "WORKER_CRASHED"
    recovered, _ = harness.send_goal(
        harness.make_goal(mode="INVENTORY", observation_id=obs_id, timeout_sec=3.0),
        timeout_s=5.0,
    )
    assert recovered.result.success is True


def test_missing_model_files_produce_structured_failure_with_real_worker(harness_factory, tmp_path):
    harness = harness_factory(
        parameter_overrides={"model_root": str(tmp_path / "empty-models")},
        use_real_worker_client=True,
        worker_target=None,
    )
    obs_id = harness.publish_observation(60.0)
    harness.wait_for_observation(expected_id=obs_id)
    result, _ = harness.send_goal(
        harness.make_goal(mode="INVENTORY", observation_id=obs_id, timeout_sec=5.0),
        timeout_s=8.0,
    )
    assert result.result.success is False
    assert result.result.failure_code == "MODEL_UNAVAILABLE"
    assert result.result.completion_status == "FAILED"
    assert harness.perception.worker.is_alive()


def test_clean_shutdown_closes_worker(harness_factory):
    harness = harness_factory()
    obs_id = harness.publish_observation(70.0)
    harness.wait_for_observation(expected_id=obs_id)
    result, _ = harness.send_goal(
        harness.make_goal(mode="INVENTORY", observation_id=obs_id, timeout_sec=3.0),
        timeout_s=5.0,
    )
    assert result.result.success is True
    assert harness.perception.worker.is_alive()
    harness.perception.shutdown()
    assert not harness.perception.worker.is_alive()
