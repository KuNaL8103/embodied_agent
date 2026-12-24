"""ROS integration test: renderer process crash isolation and explicit recovery."""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from sim_ros_test_utils import SimNodeHarness  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.render]


def _render_values(diag: list[DiagnosticArray]) -> dict[str, str]:
    if not diag:
        return {}
    return {
        str(kv.key): str(kv.value)
        for status in diag[-1].status
        if status.name == "rendering"
        for kv in status.values
    }


def test_renderer_process_crash_keeps_sim_safety_and_recovers_on_reset():
    harness = SimNodeHarness(
        scenario="basic_pick_place",
        seed=1001,
        eval_mode=False,
        camera_rate=2.0,
        camera_width=320,
        camera_height=240,
        rtf=1.0,
        log_name="sim_node_renderer_crash",
    )
    harness.start()
    try:
        node = harness.node
        diag: list[DiagnosticArray] = []
        clocks: list[Clock] = []
        joints: list[JointState] = []
        qos_sensor = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        subs = [
            node.create_subscription(DiagnosticArray, "/diagnostics", diag.append, 10),
            node.create_subscription(Clock, "/clock", clocks.append, 10),
            node.create_subscription(JointState, "/joint_states", joints.append, qos_sensor),
        ]
        deadline = time.monotonic() + 20.0
        values: dict[str, str] = {}
        while time.monotonic() < deadline:
            harness.spin_for(0.1)
            values = _render_values(diag)
            if (
                values.get("render_backend") == "process"
                and values.get("render_worker_alive") == "True"
                and values.get("render_worker_ready") == "True"
                and int(values.get("render_frames_published", "0") or 0) >= 1
                and clocks
                and joints
            ):
                break
        assert values.get("render_backend") == "process", values
        assert values.get("render_worker_alive") == "True"
        assert int(values.get("render_failures", "0") or 0) == 0
        old_pid = int(values["render_process_id"])
        assert old_pid > 0 and old_pid != harness.process.pid
        sim_process = harness.process
        assert sim_process is not None and sim_process.poll() is None

        clock_count = len(clocks)
        joint_count = len(joints)
        time_before = clocks[-1].clock.sec + clocks[-1].clock.nanosec * 1e-9
        os.kill(old_pid, signal.SIGKILL)

        deadline = time.monotonic() + 10.0
        crashed_values: dict[str, str] = {}
        while time.monotonic() < deadline:
            harness.spin_for(0.1)
            crashed_values = _render_values(diag)
            if (
                crashed_values.get("render_worker_alive") == "False"
                and int(crashed_values.get("render_failures", "0") or 0) >= 1
            ):
                break
        assert crashed_values.get("render_worker_alive") == "False", crashed_values
        assert int(crashed_values.get("render_failures", "0") or 0) >= 1
        assert crashed_values.get("render_last_error")
        assert int(crashed_values.get("render_last_exit_code", "0") or 0) in (-9, 137)
        # Explicitly verify no automatic restart loop occurs.
        for _ in range(5):
            harness.spin_for(0.1)
        still_crashed = _render_values(diag)
        assert still_crashed.get("render_worker_alive") == "False"
        assert int(still_crashed.get("render_last_exit_code", "0") or 0) in (-9, 137)
        assert sim_process.poll() is None, "sim_node exited after renderer crash"

        # Simulator clock/joint state publication and safety services continue.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and (
            len(clocks) <= clock_count or len(joints) <= joint_count
        ):
            harness.spin_for(0.05)
        assert len(clocks) > clock_count
        assert len(joints) > joint_count
        time_after = clocks[-1].clock.sec + clocks[-1].clock.nanosec * 1e-9
        assert time_after > time_before
        assert all(np.isfinite(msg.position).all() for msg in joints[-3:])

        started = time.monotonic()
        assert harness.trigger_estop("renderer crash isolation test").success
        assert time.monotonic() - started < 0.5
        started = time.monotonic()
        assert harness.reset_safety("renderer crash reset").success
        assert time.monotonic() - started < 0.5

        # Explicit scenario reset replaces the failed worker (not an automatic
        # restart loop) and fresh RGB frames resume from a new renderer PID.
        reset = harness.reset_scenario("basic_pick_place", 1007)
        assert reset.success, reset.message
        deadline = time.monotonic() + 20.0
        recovered: dict[str, str] = {}
        while time.monotonic() < deadline:
            harness.spin_for(0.1)
            recovered = _render_values(diag)
            if (
                recovered.get("render_worker_alive") == "True"
                and recovered.get("render_worker_ready") == "True"
                and recovered.get("render_process_id") not in ("", None)
                and int(recovered.get("render_process_id", "0") or 0) != old_pid
                and int(recovered.get("render_failures", "0") or 0) == 0
                and int(recovered.get("render_reload_count", "0") or 0) == 0
            ):
                break
        assert recovered.get("render_worker_alive") == "True", recovered
        assert recovered.get("render_worker_ready") == "True"
        assert int(recovered.get("render_process_id", "0") or 0) not in (0, old_pid)
        assert int(recovered.get("render_failures", "0") or 0) == 0
        for sub in subs:
            node.destroy_subscription(sub)
    finally:
        harness.stop()
    log = harness.log_text()
    assert "Traceback" not in log
    assert "process has died" not in log
