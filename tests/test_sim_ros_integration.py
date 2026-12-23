"""ROS 2 integration tests for sim_node topics, TF, actions, services, and safety."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
from action_msgs.msg import GoalStatus
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.duration import Duration as RclpyDuration
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time as RclpyTime
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from sim_ros_test_utils import HOME, JOINT_NAMES, SimNodeHarness  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def harness():
    instance = SimNodeHarness(
        scenario="basic_pick_place",
        seed=1001,
        eval_mode=False,
        camera_rate=0.0,
        rtf=1.0,
        log_name="sim_node_integration",
    )
    instance.start()
    yield instance
    instance.stop()
    log = instance.log_text()
    assert "Traceback" not in log
    assert "process has died" not in log


def _collect_latest(
    harness: SimNodeHarness, seconds: float = 2.0, *, required: tuple[str, ...] = ()
):
    messages = {
        "clock": [],
        "joint": [],
        "tf": [],
        "static": [],
        "safety": [],
        "diag": [],
    }
    node = harness.node
    assert node is not None
    qos_sensor = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    from embodied_interfaces.msg import SafetyStatus

    qos_latched = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    subs = [
        node.create_subscription(Clock, "/clock", messages["clock"].append, 10),
        node.create_subscription(JointState, "/joint_states", messages["joint"].append, qos_sensor),
        node.create_subscription(TFMessage, "/tf", messages["tf"].append, 100),
        node.create_subscription(TFMessage, "/tf_static", messages["static"].append, qos_latched),
        node.create_subscription(
            SafetyStatus, "/safety/status", messages["safety"].append, qos_latched
        ),
        node.create_subscription(DiagnosticArray, "/diagnostics", messages["diag"].append, 10),
    ]
    deadline = time.monotonic() + float(seconds)
    while time.monotonic() < deadline:
        harness.spin_for(min(0.05, max(0.001, deadline - time.monotonic())))
        if required and all(messages[key] for key in required):
            break
    for sub in subs:
        node.destroy_subscription(sub)
    return messages


def test_simulation_topics_tf_clock_and_diagnostics(harness):
    harness.recover_nominal()
    buffer = Buffer(cache_time=RclpyDuration(seconds=30.0))
    listener = TransformListener(buffer, harness.node)
    # Diagnostics publish at 1 Hz; wait for all streams with a bounded timeout.
    messages = _collect_latest(
        harness,
        5.0,
        required=("clock", "joint", "tf", "static", "safety", "diag"),
    )
    for key in ("clock", "joint", "tf", "static", "safety", "diag"):
        assert messages[key], f"missing {key} messages"
    clock_times = [m.clock.sec + m.clock.nanosec * 1e-9 for m in messages["clock"]]
    assert all(b > a for a, b in zip(clock_times, clock_times[1:], strict=False))
    node = harness.node
    topic_names = {name for name, _ in node.get_topic_names_and_types()}
    assert {
        "/clock",
        "/joint_states",
        "/tf",
        "/tf_static",
        "/camera/color/image_raw",
        "/camera/depth/image_raw",
        "/camera/color/camera_info",
        "/camera/depth/camera_info",
        "/diagnostics",
        "/safety/status",
    } <= topic_names
    service_names = {name for name, _ in node.get_service_names_and_types()}
    assert {
        "/sim/reset_scenario",
        "/safety/trigger_estop",
        "/safety/reset",
    } <= service_names
    assert "/sim_eval/get_ground_truth" not in service_names
    assert "/sim_eval/inject_fault" not in service_names
    assert not any(name.startswith("/sim_eval") for name in topic_names)
    joint = messages["joint"][-1]
    assert list(joint.name)[:7] == JOINT_NAMES
    assert list(joint.name)[7:] == ["panda_finger_joint1", "panda_finger_joint2"]
    assert len(joint.position) == 9 and len(joint.velocity) == 9
    assert np.all(np.isfinite(joint.position))
    joint_stamp = joint.header.stamp.sec + joint.header.stamp.nanosec * 1e-9
    assert joint_stamp == pytest.approx(clock_times[-1], abs=0.05)
    static_frames = {
        transform.child_frame_id for msg in messages["static"] for transform in msg.transforms
    }
    assert static_frames == {
        "panda_link0",
        "panda_hand_tcp",
        "table",
        "camera_color_optical_frame",
    }
    dynamic_frames = {
        transform.child_frame_id for msg in messages["tf"] for transform in msg.transforms
    }
    assert dynamic_frames == {
        "panda_link1",
        "panda_link2",
        "panda_link3",
        "panda_link4",
        "panda_link5",
        "panda_link6",
        "panda_link7",
        "panda_hand",
        "panda_leftfinger",
        "panda_rightfinger",
        "camera_link",
    }
    for msg in messages["tf"] + messages["static"]:
        for transform in msg.transforms:
            q = transform.transform.rotation
            assert abs(np.linalg.norm([q.x, q.y, q.z, q.w]) - 1.0) < 1e-6
            assert transform.header.frame_id != transform.child_frame_id
    # No movable object ids appear as TF frames.
    all_frames = static_frames | dynamic_frames
    for forbidden in ("cube_0", "cylinder_0", "container_0", "region_goal_region"):
        assert forbidden not in all_frames
    # TF lookup at the joint-state timestamp works through tf2_ros.
    harness.spin_for(0.1)
    lookup_time = RclpyTime(seconds=joint.header.stamp.sec, nanoseconds=joint.header.stamp.nanosec)
    transform = buffer.lookup_transform(
        "world", "panda_hand_tcp", lookup_time, timeout=RclpyDuration(seconds=0.5)
    )
    assert np.all(
        np.isfinite([transform.transform.translation.x, transform.transform.translation.z])
    )
    assert transform.transform.translation.z > 0.2
    del listener
    safety = messages["safety"][-1]
    assert safety.state == "NOMINAL"
    assert safety.estop_engaged is False
    assert list(safety.active_faults) == []
    diag_names = {status.name for status in messages["diag"][-1].status}
    assert diag_names == {
        "simulation",
        "simulation_timing",
        "controllers",
        "safety",
        "rendering",
    }
    diag_text = str(messages["diag"][-1])
    for forbidden in ("cube_0", "cylinder_0", "container_0"):
        assert forbidden not in diag_text
    diag_by_name = {
        status.name: {kv.key: kv.value for kv in status.values}
        for status in messages["diag"][-1].status
    }
    assert diag_by_name["simulation"]["scenario"] == "basic_pick_place"
    assert float(diag_by_name["simulation_timing"]["rtf_target"]) == 1.0
    assert diag_by_name["safety"]["safety_state"] == "NOMINAL"


def test_follow_joint_trajectory_execution_feedback_and_rejections(harness):
    harness.recover_nominal()
    feedback = []

    def on_feedback(message):
        feedback.append(message.feedback)

    target = np.asarray(HOME) + np.array([0.12, -0.03, 0.02, 0.05, 0.0, -0.04, 0.02])
    handle, response, elapsed = harness.send_arm(
        target.tolist(), 0.8, feedback_callback=on_feedback
    )
    assert handle.accepted
    assert response.status == GoalStatus.STATUS_SUCCEEDED, response
    assert response.result.error_code == 0
    assert elapsed >= 0.6
    assert feedback, "expected feedback messages"
    assert feedback[-1].desired.positions and feedback[-1].actual.positions
    assert len(feedback[-1].desired.positions) == 7
    assert len(feedback[-1].error.positions) == 7
    assert np.max(np.abs(feedback[-1].error.positions)) <= 0.03
    # Joint states reflect the actual physical movement.
    messages = _collect_latest(harness, 0.2)
    joint = messages["joint"][-1]
    assert np.allclose(joint.position[:4], target[:4], atol=0.03)

    # Unknown and duplicate joint names.
    _, response, _ = harness.send_arm(HOME, 0.5, joint_names=["bad_joint"] + JOINT_NAMES[1:])
    assert response.status == GoalStatus.STATUS_ABORTED
    assert response.result.error_code == -2
    _, response, _ = harness.send_arm(HOME, 0.5, joint_names=[JOINT_NAMES[0]] + JOINT_NAMES[:-1])
    assert response.result.error_code == -2
    duplicate = list(JOINT_NAMES)
    duplicate[6] = duplicate[0]
    _, response, _ = harness.send_arm(HOME, 0.5, joint_names=duplicate)
    assert response.result.error_code == -2
    # Non-finite, out-of-limit, too-fast, and old header timestamps.
    _, response, _ = harness.send_arm([float("nan")] * 7, 0.5)
    assert response.result.error_code == -1
    _, response, _ = harness.send_arm([0, 0, 0, 3.5, 0, 0, 0], 0.5)
    assert response.result.error_code == -1
    _, response, _ = harness.send_arm((np.asarray(HOME) + 0.5).tolist(), 0.05)
    assert response.result.error_code == -1
    # Old header timestamp: advance sim time then send a stamped goal in the past.
    harness.spin_for(0.3)
    from builtin_interfaces.msg import Time
    from sim_ros_test_utils import make_goal

    old_goal = make_goal(HOME, 0.5)
    old_goal.trajectory.header.stamp = Time(sec=1, nanosec=0)
    # Ensure current simulation time is well beyond 1.5 s.
    messages = _collect_latest(harness, 1.8)
    current = messages["clock"][-1].clock.sec + messages["clock"][-1].clock.nanosec * 1e-9
    assert current > 2.0
    _, response, _ = harness.send_goal(harness.arm_client, old_goal)
    assert response.status == GoalStatus.STATUS_ABORTED
    assert response.result.error_code == -3
    # Concurrent arm goal rejection policy.
    long_target = (np.asarray(HOME) + np.array([0.25, 0, 0, 0.1, 0, 0, 0])).tolist()
    send_future = harness.arm_client.send_goal_async(make_goal(long_target, 1.5))
    harness.wait_until(lambda: send_future.done(), 5.0, "first long goal")
    first_handle = send_future.result()
    assert first_handle.accepted
    second_handle, second_response, _ = harness.send_arm((np.asarray(HOME) + 0.05).tolist(), 0.5)
    assert second_response.status == GoalStatus.STATUS_ABORTED
    assert second_response.result.error_code == -1
    assert "concurrent" in second_response.result.error_string
    first_cancel = first_handle.cancel_goal_async()
    harness.wait_until(lambda: first_cancel.done(), 3.0, "cancel request")
    result_future = first_handle.get_result_async()
    harness.wait_until(lambda: result_future.done(), 3.0, "canceled result")
    canceled = result_future.result()
    assert canceled.status == GoalStatus.STATUS_CANCELED


def test_cancellation_latency_under_running_controller(harness):
    harness.recover_nominal()
    target = (np.asarray(HOME) + np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).tolist()
    from sim_ros_test_utils import make_goal

    send_future = harness.arm_client.send_goal_async(make_goal(target, 2.0))
    harness.wait_until(lambda: send_future.done(), 5.0, "goal acceptance")
    handle = send_future.result()
    assert handle.accepted
    harness.spin_for(0.35)
    cancel_started = time.monotonic()
    cancel_future = handle.cancel_goal_async()
    harness.wait_until(lambda: cancel_future.done(), 3.0, "cancel response")
    result_future = handle.get_result_async()
    harness.wait_until(lambda: result_future.done(), 3.0, "canceled result")
    cancel_latency = time.monotonic() - cancel_started
    response = result_future.result()
    assert response.status == GoalStatus.STATUS_CANCELED
    assert cancel_latency < 0.5, f"cancellation latency {cancel_latency:.3f}s exceeds budget"
    messages = _collect_latest(harness, 0.3)
    assert messages["safety"][-1].state == "NOMINAL"


def test_gripper_action_interface_and_invalid_commands(harness):
    harness.recover_nominal()
    handle, response, _ = harness.send_gripper(0.08, 0.0)
    assert response.status == GoalStatus.STATUS_SUCCEEDED
    assert response.result.reached_goal is True
    assert response.result.position == pytest.approx(0.08, abs=0.005)
    handle, response, _ = harness.send_gripper(0.05, 0.0)
    assert response.status == GoalStatus.STATUS_SUCCEEDED
    assert response.result.reached_goal is True
    assert response.result.position == pytest.approx(0.05, abs=0.005)
    handle, response, _ = harness.send_gripper(0.0, 0.0)
    assert response.status == GoalStatus.STATUS_SUCCEEDED
    assert response.result.reached_goal is True
    assert response.result.effort >= 0.0
    # Invalid commands are aborted and never reach the goal flag.
    # (Full close with zero effort was verified above; limited-effort semantics are
    # covered by simulation controller tests.)
    for position, effort in [(0.2, 0.0), (-0.1, 0.0), (0.04, -1.0), (0.04, 500.0)]:
        _, response, _ = harness.send_gripper(position, effort)
        assert response.status == GoalStatus.STATUS_ABORTED
        assert response.result.reached_goal is False
        assert response.result.stalled is False


def test_estop_latch_reset_scenario_and_stale_goal_policy(harness):
    harness.recover_nominal()
    from sim_ros_test_utils import make_goal

    messages = _collect_latest(harness, 0.5)
    initial_safety = messages["safety"][-1]
    assert initial_safety.state == "NOMINAL"
    # E-stop during active motion.
    target = (np.asarray(HOME) + np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).tolist()
    send_future = harness.arm_client.send_goal_async(make_goal(target, 2.0))
    harness.wait_until(lambda: send_future.done(), 5.0, "goal acceptance")
    handle = send_future.result()
    assert handle.accepted
    harness.spin_for(0.3)
    estop_started = time.monotonic()
    response = harness.trigger_estop("integration test")
    assert response.success
    result_future = handle.get_result_async()
    harness.wait_until(lambda: result_future.done(), 3.0, "estop goal result")
    estop_latency = time.monotonic() - estop_started
    result = result_future.result()
    assert result.status == GoalStatus.STATUS_ABORTED
    assert result.result.error_code == -1
    assert estop_latency < 0.5, f"estop latency {estop_latency:.3f}s exceeds budget"
    messages = _collect_latest(harness, 0.2)
    assert messages["safety"][-1].state == "ESTOP"
    assert messages["safety"][-1].estop_engaged is True
    # Late-joining subscriber still sees latched transient-local ESTOP status.
    late = _collect_latest(harness, 0.2)
    assert late["safety"][-1].estop_engaged is True
    # Motion and gripper commands are rejected while latched.
    _, arm_response, _ = harness.send_arm(HOME, 0.5)
    assert arm_response.status == GoalStatus.STATUS_ABORTED
    assert arm_response.result.error_code == -1
    assert "ESTOP" in arm_response.result.error_string
    _, grip_response, _ = harness.send_gripper(0.04)
    assert grip_response.status == GoalStatus.STATUS_ABORTED
    assert grip_response.result.reached_goal is False
    # Scenario reset preserves the latched safety state and cancels active goals.
    reset = harness.reset_scenario("basic_pick_place", 1002)
    assert reset.success
    assert "safety_state=ESTOP" in reset.message
    messages = _collect_latest(harness, 0.2)
    assert messages["safety"][-1].state == "ESTOP"
    # Explicit safety reset clears the latch.
    safety_reset = harness.reset_safety("integration test reset")
    assert safety_reset.success
    messages = _collect_latest(harness, 0.2)
    assert messages["safety"][-1].state == "NOMINAL"
    assert messages["safety"][-1].estop_engaged is False
    # New goal succeeds after explicit reset.
    _, response_after, _ = harness.send_arm((np.asarray(HOME) + 0.05).tolist(), 0.5)
    assert response_after.status == GoalStatus.STATUS_SUCCEEDED

    # Reset during an active goal cancels it safely and keeps clock monotonic.
    harness.recover_nominal()
    before_reset_messages = _collect_latest(harness, 0.2)
    sim_time_before = (
        before_reset_messages["clock"][-1].clock.sec
        + before_reset_messages["clock"][-1].clock.nanosec * 1e-9
    )
    send_future = harness.arm_client.send_goal_async(make_goal(target, 2.0))
    harness.wait_until(lambda: send_future.done(), 5.0, "goal acceptance")
    handle = send_future.result()
    assert handle.accepted
    harness.spin_for(0.2)
    reset = harness.reset_scenario("basic_pick_place", 1003)
    assert reset.success
    result_future = handle.get_result_async()
    harness.wait_until(lambda: result_future.done(), 3.0, "reset-canceled result")
    result = result_future.result()
    assert result.status == GoalStatus.STATUS_ABORTED
    assert result.result.error_code == -1
    assert "reset" in result.result.error_string.lower()
    after_messages = _collect_latest(harness, 1.2)
    sim_time_after = (
        after_messages["clock"][-1].clock.sec + after_messages["clock"][-1].clock.nanosec * 1e-9
    )
    assert sim_time_after >= sim_time_before
    joint = after_messages["joint"][-1]
    assert np.allclose(joint.position[:7], HOME, atol=0.03)
    diag_by_name = {
        status.name: {kv.key: kv.value for kv in status.values}
        for status in after_messages["diag"][-1].status
    }
    assert int(diag_by_name["simulation"]["reset_generation"]) >= 1
    assert diag_by_name["simulation"]["scenario"] == "basic_pick_place"


def test_trigger_estop_guard_rejects_request_older_than_newer_safety_reset(harness):
    from embodied_interfaces.srv import TriggerEstop

    def safety_reset_count(messages: dict) -> int:
        latest = messages["diag"][-1]
        for status in latest.status:
            if str(status.name) != "safety":
                continue
            values = {str(kv.key): str(kv.value) for kv in status.values}
            assert "safety_reset_count" in values
            return int(values["safety_reset_count"])
        raise AssertionError("safety diagnostics missing")

    harness.recover_nominal()
    old_count = safety_reset_count(_collect_latest(harness, 3.0, required=("diag",)))
    reset_response = harness.reset_safety("advance explicit reset counter")
    assert reset_response.success
    messages_after_reset = _collect_latest(harness, 3.0, required=("diag", "safety"))
    new_count = safety_reset_count(messages_after_reset)
    assert new_count > old_count
    # A delayed monitor request carrying the older baseline is rejected and
    # cannot invalidate the newer explicit NOMINAL safety state.
    stale_request = TriggerEstop.Request()
    stale_request.reason = "delayed qualification stale request"
    stale_request.enforce_safety_reset_count = True
    stale_request.expected_safety_reset_count = old_count
    future = harness.estop_client.call_async(stale_request)
    harness.wait_until(lambda: future.done(), 3.0, "stale trigger_estop response")
    stale_response = future.result()
    assert stale_response.success is False
    assert "safety_reset_count changed" in stale_response.message
    messages = _collect_latest(harness, 0.2)
    assert messages["safety"][-1].state == "NOMINAL"
    assert messages["safety"][-1].estop_engaged is False
    # A request matching the current explicit reset counter is accepted.
    current_request = TriggerEstop.Request()
    current_request.reason = "current guarded estop"
    current_request.enforce_safety_reset_count = True
    current_request.expected_safety_reset_count = new_count
    future = harness.estop_client.call_async(current_request)
    harness.wait_until(lambda: future.done(), 3.0, "current trigger_estop response")
    current_response = future.result()
    assert current_response.success is True
    messages = _collect_latest(harness, 0.2)
    assert messages["safety"][-1].state == "ESTOP"
    harness.recover_nominal()
