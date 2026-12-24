"""ROS 2 RGB-D camera publication, synchronization, and slow-rendering safety tests."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.duration import Duration as RclpyDuration
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time as RclpyTime
from sensor_msgs.msg import CameraInfo, Image, JointState
from tf2_ros import Buffer, TransformListener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from sim_ros_test_utils import HOME, SimNodeHarness, make_goal  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.render]


@pytest.fixture(scope="module")
def render_harness():
    instance = SimNodeHarness(
        scenario="basic_pick_place",
        seed=1001,
        eval_mode=False,
        camera_rate=2.0,
        camera_width=320,
        camera_height=240,
        rtf=1.0,
        log_name="sim_node_rendering",
    )
    instance.start()
    yield instance
    instance.stop()
    log = instance.log_text()
    assert "Traceback" not in log
    assert "process has died" not in log


def _decoded_depth(msg: Image) -> np.ndarray:
    array = np.frombuffer(bytes(msg.data), dtype="<f4")
    return array.reshape((msg.height, msg.width))


def test_rgbd_camera_info_alignment_tf_and_observation_age(render_harness):
    harness = render_harness
    node = harness.node
    from embodied_interfaces.msg import SafetyStatus

    harness.recover_nominal()
    buffer = Buffer(cache_time=RclpyDuration(seconds=30.0))
    listener = TransformListener(buffer, node)
    frames = {"color": [], "depth": [], "color_info": [], "depth_info": [], "joints": []}
    qos_sensor = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    qos_latched = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    diag = []
    subs = [
        node.create_subscription(
            Image, "/camera/color/image_raw", frames["color"].append, qos_sensor
        ),
        node.create_subscription(
            Image, "/camera/depth/image_raw", frames["depth"].append, qos_sensor
        ),
        node.create_subscription(
            CameraInfo, "/camera/color/camera_info", frames["color_info"].append, qos_sensor
        ),
        node.create_subscription(
            CameraInfo, "/camera/depth/camera_info", frames["depth_info"].append, qos_sensor
        ),
        node.create_subscription(JointState, "/joint_states", frames["joints"].append, qos_sensor),
        node.create_subscription(DiagnosticArray, "/diagnostics", diag.append, 10),
        node.create_subscription(SafetyStatus, "/safety/status", lambda m: None, qos_latched),
    ]
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        harness.spin_for(0.1)
        if (
            all(len(frames[key]) >= 2 for key in ("color", "depth", "color_info", "depth_info"))
            and diag
        ):
            break
    for key in ("color", "depth", "color_info", "depth_info", "joints"):
        assert frames[key], f"missing {key} messages"
    # Topics are collected independently; select the newest complete RGB-D
    # stamp set instead of assuming each subscription's latest message is from
    # the same frame.
    by_stamp: dict[str, dict[tuple[int, int], object]] = {
        key: {} for key in ("color", "depth", "color_info", "depth_info")
    }
    for key in by_stamp:
        for message in frames[key]:
            stamp_key = (
                int(message.header.stamp.sec),
                int(message.header.stamp.nanosec),
            )
            by_stamp[key][stamp_key] = message
    common_stamps = set.intersection(*(set(entries) for entries in by_stamp.values()))
    assert common_stamps
    selected_stamp = max(common_stamps)
    color = by_stamp["color"][selected_stamp]
    depth = by_stamp["depth"][selected_stamp]
    color_info = by_stamp["color_info"][selected_stamp]
    depth_info = by_stamp["depth_info"][selected_stamp]
    assert color.encoding == "rgb8"
    assert (color.width, color.height, color.step) == (320, 240, 320 * 3)
    assert len(color.data) == 320 * 240 * 3
    assert color.header.frame_id == "camera_color_optical_frame"
    assert depth.encoding == "32FC1"
    assert (depth.width, depth.height, depth.step) == (320, 240, 320 * 4)
    assert len(depth.data) == 320 * 240 * 4
    assert depth.is_bigendian == 0
    assert depth.header.frame_id == "camera_color_optical_frame"
    stamps = {
        "color": (color.header.stamp.sec, color.header.stamp.nanosec),
        "depth": (depth.header.stamp.sec, depth.header.stamp.nanosec),
        "color_info": (color_info.header.stamp.sec, color_info.header.stamp.nanosec),
        "depth_info": (depth_info.header.stamp.sec, depth_info.header.stamp.nanosec),
    }
    assert len(set(stamps.values())) == 1, stamps
    depth_array = _decoded_depth(depth)
    assert depth_array.shape == (240, 320)
    assert np.isfinite(depth_array).all()
    assert float(depth_array.max()) <= 5.0 + 1e-6
    valid = depth_array > 0.0
    assert valid.sum() > 1000
    assert (~valid).sum() > 0  # background clipped to zero
    rgb = np.frombuffer(bytes(color.data), dtype=np.uint8).reshape(240, 320, 3)
    assert int(rgb.max()) > int(rgb.min())
    expected_f = 0.5 * 240 / np.tan(np.radians(45.0) / 2.0)
    for info in (color_info, depth_info):
        assert (info.width, info.height) == (320, 240)
        assert info.distortion_model == "plumb_bob"
        assert list(info.k)[:3] == pytest.approx([expected_f, 0.0, 159.5])
        assert list(info.k)[3:6] == pytest.approx([0.0, expected_f, 119.5])
        assert list(info.k)[6:9] == [0.0, 0.0, 1.0]
        assert list(info.p) == pytest.approx(
            [expected_f, 0.0, 159.5, 0.0, 0.0, expected_f, 119.5, 0.0, 0.0, 0.0, 1.0, 0.0]
        )
        assert list(info.d) == [0.0, 0.0, 0.0, 0.0, 0.0]
        assert info.header.frame_id == "camera_color_optical_frame"
        assert info.header.stamp.sec == color.header.stamp.sec
        assert info.header.stamp.nanosec == color.header.stamp.nanosec
    image_time = color.header.stamp.sec + color.header.stamp.nanosec * 1e-9
    # Joint state and TF are available at or before the image observation timestamp.
    joint_stamps = [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for m in frames["joints"]]
    assert min(abs(stamp - image_time) for stamp in joint_stamps) <= 0.02
    harness.spin_for(0.05)
    lookup_time = RclpyTime(seconds=color.header.stamp.sec, nanoseconds=color.header.stamp.nanosec)
    transform = buffer.lookup_transform(
        "world",
        "camera_color_optical_frame",
        lookup_time,
        timeout=RclpyDuration(seconds=0.5),
    )
    assert transform.transform.translation.z == pytest.approx(0.88, abs=0.08)
    q = transform.transform.rotation
    assert abs(np.linalg.norm([q.x, q.y, q.z, q.w]) - 1.0) < 1e-6
    del listener
    # Rendering diagnostics report bounded queues and real published frames.
    # Wait for a periodic diagnostic that was produced after the observed
    # frames so the measured publish-rate window is populated deterministically.
    deadline = time.monotonic() + 5.0
    render_stats = {}
    while time.monotonic() < deadline:
        harness.spin_for(0.1)
        if not diag:
            continue
        diag_by_name = {
            status.name: {kv.key: kv.value for kv in status.values} for status in diag[-1].status
        }
        render_stats = diag_by_name.get("rendering", {})
        if float(render_stats.get("camera_publish_rate_hz", 0.0)) > 0.5:
            break
    assert render_stats
    assert int(render_stats["camera_frames_published"]) >= 1
    assert render_stats["render_backend"] == "process"
    assert render_stats["render_process_id"] not in ("", "None")
    assert int(render_stats["render_process_id"]) > 0
    assert render_stats["render_worker_ready"] == "True"
    assert render_stats["render_worker_alive"] == "True"
    assert int(render_stats["render_queue_depth"]) <= 1
    assert int(render_stats["render_failures"]) == 0
    assert float(render_stats["rgb_latency_ms"]) > 0.0
    assert float(render_stats["depth_latency_ms"]) > 0.0
    assert float(render_stats["observation_age_sim_s"]) < 3.0
    assert float(render_stats["camera_publish_rate_hz"]) > 0.5
    for sub in subs:
        node.destroy_subscription(sub)


def test_slow_rendering_does_not_block_cancellation_estop_or_reset(render_harness):
    harness = render_harness
    node = harness.node
    harness.recover_nominal()

    # Run a long arm goal while the rendering worker is busy with RGB-D frames.
    target = (np.asarray(HOME) + np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).tolist()
    send_future = harness.arm_client.send_goal_async(make_goal(target, 2.0))
    harness.wait_until(lambda: send_future.done(), 5.0, "goal acceptance")
    handle = send_future.result()
    assert handle.accepted
    harness.spin_for(0.3)
    cancel_start = time.monotonic()
    cancel_future = handle.cancel_goal_async()
    harness.wait_until(lambda: cancel_future.done(), 3.0, "cancel response")
    result_future = handle.get_result_async()
    harness.wait_until(lambda: result_future.done(), 3.0, "cancel result")
    cancel_latency = time.monotonic() - cancel_start
    assert result_future.result().status == 5
    assert cancel_latency < 0.5, f"cancel latency {cancel_latency:.3f}s under rendering"

    send_future = harness.arm_client.send_goal_async(make_goal(target, 2.0))
    harness.wait_until(lambda: send_future.done(), 5.0, "goal acceptance")
    handle = send_future.result()
    assert handle.accepted
    harness.spin_for(0.3)
    estop_start = time.monotonic()
    estop_response = harness.trigger_estop("slow rendering test")
    assert estop_response.success
    result_future = handle.get_result_async()
    harness.wait_until(lambda: result_future.done(), 3.0, "estop result")
    estop_latency = time.monotonic() - estop_start
    assert result_future.result().status == 6
    assert estop_latency < 0.5, f"estop latency {estop_latency:.3f}s under rendering"
    harness.spin_for(0.2)
    recovery = harness.reset_safety("slow rendering reset")
    assert recovery.success

    # After scenario reset, no pre-reset observation is delivered to the stream.
    harness.recover_nominal()
    received = []
    qos_sensor = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    sub = node.create_subscription(Image, "/camera/color/image_raw", received.append, qos_sensor)
    harness.spin_for(0.4)
    reset = harness.reset_scenario("basic_pick_place", 1007)
    assert reset.success
    import re

    matching = re.search(r"sim_time_s=([0-9.]+)", reset.message)
    assert matching is not None
    reset_sim_time = float(matching.group(1))
    before_count = len(received)
    harness.spin_for(0.1)
    # Any frame delivered immediately after reset must not carry a stamp older than reset.
    for msg in received[before_count:]:
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        assert stamp >= reset_sim_time - 1e-6
    harness.spin_for(2.0)
    newer = received[before_count:]
    assert newer, "expected fresh RGB frames after scenario reset"
    for msg in newer:
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        assert stamp >= reset_sim_time - 1e-6
    node.destroy_subscription(sub)
    # Rendering diagnostics stay bounded with no renderer failures.
    diag = []
    sub_diag = node.create_subscription(DiagnosticArray, "/diagnostics", diag.append, 10)
    harness.spin_for(1.2)
    node.destroy_subscription(sub_diag)
    assert diag
    values = {
        kv.key: kv.value
        for status in diag[-1].status
        if status.name == "rendering"
        for kv in status.values
    }
    assert int(values["render_queue_depth"]) <= 1
    assert int(values["render_failures"]) == 0
    assert values["render_backend"] == "process"
    assert values["render_worker_alive"] == "True"
    assert int(values["render_reload_count"]) >= 1
