#!/usr/bin/env python3
"""Lightweight ROS stream monitor for runtime qualification measurements."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    index = min(len(ordered) - 1, max(0, int(math.ceil(fraction * len(ordered)) - 1)))
    return float(ordered[index])


def _gap_stats(times: list[float], *, prefix: str) -> dict[str, Any]:
    if len(times) < 2:
        return {f"{prefix}_count": len(times), f"{prefix}_hz": 0.0}
    gaps = [float(b - a) for a, b in zip(times, times[1:], strict=False)]
    span = max(1e-9, times[-1] - times[0])
    return {
        f"{prefix}_count": len(times),
        f"{prefix}_hz": round((len(times) - 1) / span, 3),
        f"{prefix}_gap_mean_ms": round(1000.0 * sum(gaps) / len(gaps), 3),
        f"{prefix}_gap_p95_ms": round(1000.0 * _percentile(gaps, 0.95), 3),
        f"{prefix}_gap_max_ms": round(1000.0 * max(gaps), 3),
        f"{prefix}_gaps_over_250ms": sum(1 for gap in gaps if gap > 0.25),
        f"{prefix}_gaps_over_500ms": sum(1 for gap in gaps if gap > 0.5),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--domain-id", type=int, default=90)
    parser.add_argument("--max-duration-s", type=float, default=900.0)
    args = parser.parse_args(argv)
    os.environ["ROS_DOMAIN_ID"] = str(args.domain_id)
    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image, JointState
    from tf2_msgs.msg import TFMessage

    from embodied_interfaces.msg import SafetyStatus

    rclpy.init()
    node = Node(f"qualification_stream_monitor_{os.getpid()}")
    qos_sensor = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1000,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )
    qos_reliable = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1000,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
    )
    qos_latched = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    lock = threading.Lock()
    joint_times: list[float] = []
    clock_times: list[float] = []
    tf_times: list[float] = []
    camera_times: list[float] = []
    joint_sim_stamps: list[float] = []
    clock_sim_by_wall: list[tuple[float, float]] = []
    sim_stamp_ages_ms: list[float] = []
    wall_stamp_ages_ms: list[float] = []
    last_joint_stamp: float | None = None
    last_joint_wall: float | None = None
    tf_frames: set[str] = set()
    safety_states: list[tuple[float, str, bool, str]] = []
    monitor_states: list[tuple[float, str, bool, str]] = []
    monitor_metrics: dict[str, float] = {}
    diagnostics_count = 0
    last_signature: tuple[Any, ...] | None = None
    last_monitor_signature: tuple[Any, ...] | None = None

    def on_joint(message: Any) -> None:
        nonlocal last_joint_stamp, last_joint_wall
        now = time.monotonic()
        stamp = float(message.header.stamp.sec) + float(message.header.stamp.nanosec) * 1e-9
        with lock:
            joint_times.append(now)
            joint_sim_stamps.append(stamp)
            last_joint_stamp = stamp
            last_joint_wall = now

    def on_clock(message: Any) -> None:
        now = time.monotonic()
        stamp = float(message.clock.sec) + float(message.clock.nanosec) * 1e-9
        with lock:
            clock_times.append(now)
            clock_sim_by_wall.append((now, stamp))
            if last_joint_stamp is not None:
                sim_stamp_ages_ms.append(1000.0 * max(0.0, stamp - last_joint_stamp))
            if last_joint_wall is not None:
                wall_stamp_ages_ms.append(1000.0 * max(0.0, now - last_joint_wall))

    def on_tf(message: Any) -> None:
        now = time.monotonic()
        with lock:
            tf_times.append(now)
            for transform in message.transforms:
                tf_frames.add(str(transform.child_frame_id))

    def on_tf_static(message: Any) -> None:
        with lock:
            for transform in message.transforms:
                tf_frames.add(str(transform.child_frame_id))

    def on_camera(_message: Any) -> None:
        with lock:
            camera_times.append(time.monotonic())

    def on_diagnostics(message: Any) -> None:
        nonlocal diagnostics_count
        with lock:
            diagnostics_count += 1
            for status in message.status:
                name = str(status.name)
                if name not in ("safety_monitor", "simulation_timing", "safety"):
                    continue
                for kv in status.values:
                    key = str(kv.key)
                    if key in (
                        "monitor_scheduling_gap_s",
                        "monitor_scheduling_pause_discounted_s",
                        "rtf_achieved",
                        "control_jitter_max_ms",
                    ):
                        try:
                            value = float(str(kv.value))
                        except ValueError:
                            continue
                        monitor_metrics[key] = max(monitor_metrics.get(key, 0.0), value)

    def on_safety(message: Any) -> None:
        nonlocal last_signature
        data = (
            time.monotonic(),
            str(message.state),
            bool(message.estop_engaged),
            str(message.message),
        )
        signature = data[1:]
        with lock:
            if signature != last_signature:
                last_signature = signature
                safety_states.append(data)

    def on_monitor(message: Any) -> None:
        nonlocal last_monitor_signature
        data = (
            time.monotonic(),
            str(message.state),
            bool(message.estop_engaged),
            str(message.message),
        )
        signature = data[1:]
        with lock:
            if signature != last_monitor_signature:
                last_monitor_signature = signature
                monitor_states.append(data)

    subscriptions = [
        node.create_subscription(JointState, "/joint_states", on_joint, qos_sensor),
        node.create_subscription(Clock, "/clock", on_clock, qos_sensor),
        node.create_subscription(TFMessage, "/tf", on_tf, qos_reliable),
        node.create_subscription(TFMessage, "/tf_static", on_tf_static, qos_latched),
        node.create_subscription(Image, "/camera/color/image_raw", on_camera, qos_sensor),
        node.create_subscription(DiagnosticArray, "/diagnostics", on_diagnostics, 20),
        node.create_subscription(SafetyStatus, "/safety/status", on_safety, qos_latched),
        node.create_subscription(SafetyStatus, "/safety/monitor_status", on_monitor, qos_latched),
    ]
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    stop_event = threading.Event()

    def _stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    def _spin() -> None:
        try:
            executor.spin()
        except Exception:  # noqa: BLE001
            pass

    spin_thread = threading.Thread(target=_spin, name="stream_monitor_spin", daemon=True)
    spin_thread.start()
    started = time.monotonic()
    deadline = started + float(args.max_duration_s)
    while not stop_event.wait(0.05) and time.monotonic() < deadline:
        pass
    with lock:
        result: dict[str, Any] = {
            "started_unix": time.time() - (time.monotonic() - started),
            "duration_s": round(time.monotonic() - started, 3),
            "diagnostics_messages": diagnostics_count,
            "tf_unique_frames": sorted(tf_frames),
            "tf_required_robot_frames_present": all(
                frame in tf_frames
                for frame in (
                    "panda_link0",
                    "panda_link7",
                    "panda_hand",
                    "panda_hand_tcp",
                    "camera_color_optical_frame",
                )
            ),
            "joint": _gap_stats(joint_times, prefix="joint"),
            "clock": _gap_stats(clock_times, prefix="clock"),
            "tf": _gap_stats(tf_times, prefix="tf"),
            "camera": _gap_stats(camera_times, prefix="camera"),
            "joint_sim_stamp_age_p95_ms": round(_percentile(sim_stamp_ages_ms, 0.95), 3),
            "joint_sim_stamp_age_max_ms": round(max(sim_stamp_ages_ms, default=0.0), 3),
            "joint_wall_stamp_age_p95_ms": round(_percentile(wall_stamp_ages_ms, 0.95), 3),
            "joint_wall_stamp_age_max_ms": round(max(wall_stamp_ages_ms, default=0.0), 3),
            "monitor_metric_max": monitor_metrics,
            "joint_gap_events_gt_250ms": [
                [
                    round(joint_times[index] - started, 3),
                    round(joint_times[index + 1] - joint_times[index], 3),
                ]
                for index in range(max(0, len(joint_times) - 1))
                if joint_times[index + 1] - joint_times[index] > 0.25
            ],
            "safety_transitions": [
                {
                    "t_rel_s": round(item[0] - started, 3),
                    "state": item[1],
                    "estop": item[2],
                    "message": item[3][:160],
                }
                for item in safety_states
            ],
            "monitor_transitions": [
                {
                    "t_rel_s": round(item[0] - started, 3),
                    "state": item[1],
                    "estop": item[2],
                    "message": item[3][:160],
                }
                for item in monitor_states
            ],
        }
    try:
        executor.shutdown(timeout_sec=1.0)
    except Exception:  # noqa: BLE001
        pass
    spin_thread.join(timeout=1.5)
    for sub in subscriptions:
        try:
            node.destroy_subscription(sub)
        except Exception:  # noqa: BLE001
            pass
    node.destroy_node()
    rclpy.shutdown()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
