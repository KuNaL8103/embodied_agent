#!/usr/bin/env python3
"""Measure actual simulation, rendering, controller, gripper, and safety timing.

All values written to the artifacts JSON are measured by this script on the
current host; unavailable optional metrics are recorded as null.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src/embodied_sim"))
sys.path.insert(0, str(REPO_ROOT / "scripts/validation"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
from controlled_grasp_fixture import DirectGraspFixture  # noqa: E402
from sim_runtime_helpers import (  # noqa: E402
    HOME,
    RosSimLauncher,
    make_goal,
)

from embodied_sim.configuration import default_config_dir  # noqa: E402
from embodied_sim.rendering import CameraRenderer  # noqa: E402
from embodied_sim.sim_world import SimWorld  # noqa: E402

OUT_PATH = REPO_ROOT / "artifacts/simulation/measurements/simulation_performance.json"


def peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def measure_direct_simulation() -> dict[str, Any]:
    world = SimWorld(
        config_dir=default_config_dir(),
        scenario_name="basic_pick_place",
        seed=1001,
        preserve_clock=False,
    )
    tick_count = 500  # 5000 physics steps = 5.0 s simulation time
    start = time.perf_counter()
    for _ in range(tick_count):
        world.control_step()
    elapsed = time.perf_counter() - start
    physics_steps = world.metrics.physics_steps
    result = {
        "scenario": "basic_pick_place",
        "seed": 1001,
        "timestep_s": world.timestep_s,
        "control_period_s": world.control_period_s,
        "physics_steps": int(physics_steps),
        "simulated_time_s": round(world.sim_time_s, 6),
        "wall_time_s": round(elapsed, 6),
        "physics_steps_per_wall_second": round(physics_steps / elapsed, 3),
        "control_ticks_per_wall_second": round(tick_count / elapsed, 3),
        "unthrottled_real_time_factor": round(world.sim_time_s / elapsed, 3),
        "process_peak_rss_mib_after_direct_sim": peak_rss_mib(),
    }
    # Gripper direct performance: close on empty scene and intermediate target.
    world.reset(preserve_clock=False)
    world.submit_gripper_goal("open", 0.08)
    for _ in range(300):
        world.control_step()
        if world.gripper_controller.active_outcome("open") is not None:
            break
    open_outcome = world.gripper_controller.active_outcome("open")
    world.submit_gripper_goal("close", 0.0)
    close_outcome = None
    for _ in range(500):
        world.control_step()
        close_outcome = world.gripper_controller.active_outcome("close")
        if close_outcome is not None:
            break
    world.submit_gripper_goal("intermediate", 0.04)
    inter_outcome = None
    for _ in range(500):
        world.control_step()
        inter_outcome = world.gripper_controller.active_outcome("intermediate")
        if inter_outcome is not None:
            break
    fixture = DirectGraspFixture(config_dir=default_config_dir())
    cube_episode = fixture.run_episode("cube", 1001)
    gripper_phases = {
        "open": {
            "status": open_outcome.status if open_outcome else None,
            "position_m": open_outcome.position_m if open_outcome else None,
            "reached_goal": open_outcome.reached_goal if open_outcome else None,
        },
        "empty_close": {
            "status": close_outcome.status if close_outcome else None,
            "position_m": close_outcome.position_m if close_outcome else None,
            "effort_n": close_outcome.effort_n if close_outcome else None,
            "reached_goal": close_outcome.reached_goal if close_outcome else None,
            "duration_sim_s": close_outcome.duration_sim_s if close_outcome else None,
            "width_error_m": (abs(close_outcome.position_m - 0.0) if close_outcome else None),
        },
        "intermediate_target_0p04": {
            "status": inter_outcome.status if inter_outcome else None,
            "position_m": inter_outcome.position_m if inter_outcome else None,
            "reached_goal": inter_outcome.reached_goal if inter_outcome else None,
            "duration_sim_s": inter_outcome.duration_sim_s if inter_outcome else None,
            "width_error_m": (abs(inter_outcome.position_m - 0.04) if inter_outcome else None),
        },
        "cube_contact_stall": cube_episode["phases"].get("gripper_close"),
        "jaw_width_convention": "total finger displacement (finger_joint1 + finger_joint2), range [0, 0.08] m; physical inner pad gap = width + 0.003 m",
    }
    result["gripper"] = gripper_phases
    return result


def measure_rendering() -> dict[str, Any]:
    world = SimWorld(
        config_dir=default_config_dir(),
        scenario_name="basic_pick_place",
        seed=1001,
        preserve_clock=False,
    )
    world.run_control_ticks(10)
    renderer = CameraRenderer(world.model, world.camera_cfg, world.calibration)
    try:
        # Warmup shader/context.
        renderer.render(world.create_render_snapshot())
        rgb_times = []
        depth_times = []
        total_times = []
        last_frame = None
        for _ in range(8):
            frame = renderer.render(world.create_render_snapshot())
            rgb_times.append(frame.rgb_latency_ms)
            depth_times.append(frame.depth_latency_ms)
            total_times.append(frame.total_latency_ms)
            last_frame = frame
    finally:
        renderer.close()
    return {
        "resolution": [world.calibration.width, world.calibration.height],
        "rendering_backend": os.environ.get("MUJOCO_GL", "egl"),
        "rgb_latency_ms": {
            "mean": round(float(np.mean(rgb_times)), 3),
            "min": round(float(np.min(rgb_times)), 3),
            "max": round(float(np.max(rgb_times)), 3),
            "iterations": len(rgb_times),
        },
        "depth_latency_ms": {
            "mean": round(float(np.mean(depth_times)), 3),
            "min": round(float(np.min(depth_times)), 3),
            "max": round(float(np.max(depth_times)), 3),
            "iterations": len(depth_times),
        },
        "combined_latency_ms": {
            "mean": round(float(np.mean(total_times)), 3),
            "min": round(float(np.min(total_times)), 3),
            "max": round(float(np.max(total_times)), 3),
        },
        "depth_stats": last_frame.depth_stats if last_frame else {},
    }


def measure_ros_node(camera_rate: float, camera_width: int, camera_height: int, label: str):
    import psutil
    from diagnostic_msgs.msg import DiagnosticArray
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image

    log_path = REPO_ROOT / f"artifacts/simulation/measurements/{label}_sim_node.log"
    with RosSimLauncher(
        scenario="basic_pick_place",
        seed=1001,
        camera_rate=camera_rate,
        camera_width=camera_width,
        camera_height=camera_height,
        rtf=1.0,
        log_path=log_path,
        node_name=f"measure_{label}",
    ) as launcher:
        node = launcher.node
        assert node is not None
        diag_messages = []
        image_times: list[float] = []
        qos_sensor = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        subs = [node.create_subscription(DiagnosticArray, "/diagnostics", diag_messages.append, 10)]
        if camera_rate > 0.0:
            subs.append(
                node.create_subscription(
                    Image,
                    "/camera/color/image_raw",
                    lambda msg: image_times.append(time.monotonic()),
                    qos_sensor,
                )
            )
        # Give the node time to settle, reset timing windows, then measure for ~6 s wall.
        launcher.spin_for(1.5)
        reset_response = launcher.reset_scenario("basic_pick_place", 1001)
        if not reset_response.success:
            raise RuntimeError(f"measurement reset failed: {reset_response.message}")
        launcher.spin_for(1.0)
        sim_pid = launcher.sim_node_pid()
        proc = psutil.Process(sim_pid) if sim_pid else None
        if proc is not None:
            proc.cpu_percent(interval=None)
        measurement_start = time.monotonic()
        diag_messages.clear()
        image_times.clear()
        while time.monotonic() - measurement_start < 6.0:
            launcher.spin_for(0.05)
        measurement_wall = time.monotonic() - measurement_start
        cpu_percent = proc.cpu_percent(interval=None) if proc is not None else None
        rss_mib = proc.memory_info().rss / (1024.0 * 1024.0) if proc is not None else None
        for sub in subs:
            node.destroy_subscription(sub)
        if not diag_messages:
            raise RuntimeError("no diagnostics received during performance measurement")
        latest = {}
        for status in diag_messages[-1].status:
            latest[status.name] = {kv.key: str(kv.value) for kv in status.values}
        timing = latest["simulation_timing"]
        render = latest["rendering"]
        safety = latest["safety"]
        result: dict[str, Any] = {
            "camera_rate_requested_hz": camera_rate,
            "camera_resolution": [camera_width, camera_height],
            "measurement_wall_s": round(measurement_wall, 3),
            "diagnostics_count": len(diag_messages),
            "rtf_target": float(timing["rtf_target"]),
            "rtf_achieved": float(timing["rtf_achieved"]),
            "physics_timestep_s": float(timing["physics_timestep_s"]),
            "physics_steps_per_wall_second": float(timing["physics_steps_per_wall_second"]),
            "control_frequency_sim_hz": float(timing["control_frequency_sim_hz"]),
            "control_frequency_wall_hz": float(timing["control_frequency_wall_hz"]),
            "control_jitter_mean_ms": float(timing["control_jitter_mean_ms"]),
            "control_jitter_max_ms": float(timing["control_jitter_max_ms"]),
            "sim_node_process_cpu_percent_sample": cpu_percent,
            "sim_node_process_rss_mib_sample": round(rss_mib, 2) if rss_mib else None,
            "render_worker_alive": render.get("render_worker_alive") == "True",
            "rgb_latency_ms": float(render.get("rgb_latency_ms", 0.0)),
            "depth_latency_ms": float(render.get("depth_latency_ms", 0.0)),
            "render_total_latency_ms": float(render.get("render_total_latency_ms", 0.0)),
            "camera_frames_published": int(float(render.get("camera_frames_published", 0))),
            "camera_frames_dropped_superseded": int(
                float(render.get("render_frames_dropped_superseded", 0))
            ),
            "camera_frames_dropped_stale_generation": int(
                float(render.get("render_frames_dropped_stale_generation", 0))
            ),
            "camera_render_failures": int(float(render.get("render_failures", 0))),
            "render_queue_depth": int(float(render.get("render_queue_depth", 0))),
            "camera_publish_rate_hz_achieved": (
                (len(image_times) - 1) / max(1e-9, image_times[-1] - image_times[0])
                if len(image_times) >= 2
                else 0.0
            ),
            "message_count_images": len(image_times),
            "observation_age_sim_s": float(render.get("observation_age_sim_s", 0.0)),
            "observation_age_wall_s": float(render.get("observation_age_wall_s", 0.0)),
            "estop_latency_s": None,
            "cancel_latency_s": None,
            "safety_state": safety.get("safety_state"),
        }
        # Measure cancellation and e-stop response latency on the live action server.
        target = (np.asarray(HOME) + np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).tolist()
        send_future = launcher.arm_client.send_goal_async(make_goal(target, 2.0))
        launcher.wait_until(lambda: send_future.done(), 5.0, "goal acceptance")
        handle = send_future.result()
        assert handle.accepted
        launcher.spin_for(0.3)
        cancel_start = time.monotonic()
        cancel_future = handle.cancel_goal_async()
        launcher.wait_until(lambda: cancel_future.done(), 3.0, "cancel response")
        result_future = handle.get_result_async()
        launcher.wait_until(lambda: result_future.done(), 3.0, "cancel result")
        cancel_latency = time.monotonic() - cancel_start
        assert int(result_future.result().status) == 5
        launcher.spin_for(0.2)
        send_future = launcher.arm_client.send_goal_async(make_goal(target, 2.0))
        launcher.wait_until(lambda: send_future.done(), 5.0, "goal acceptance")
        handle = send_future.result()
        assert handle.accepted
        launcher.spin_for(0.3)
        estop_start = time.monotonic()
        estop_response = launcher.trigger_estop("performance measurement")
        result_future = handle.get_result_async()
        launcher.wait_until(lambda: result_future.done(), 3.0, "estop result")
        estop_latency = time.monotonic() - estop_start
        assert estop_response.success and int(result_future.result().status) == 6
        result["cancel_latency_s"] = round(cancel_latency, 6)
        result["estop_latency_s"] = round(estop_latency, 6)
        launcher.spin_for(0.2)
        reset_response = launcher.reset_safety("performance measurement reset")
        result["safety_reset_success"] = bool(reset_response.success)
        result["safety_final_state"] = "NOMINAL" if reset_response.success else "ESTOP"
        return result


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    measurements: dict[str, Any] = {
        "measurement_scope": "Measured locally on CPU-only WSL2 environment.",
        "cpu_temperature_telemetry": "unavailable",
        "gpu_compute_used": False,
        "started_at_unix": time.time(),
    }
    print("measuring direct simulation and gripper performance...", flush=True)
    measurements["direct_simulation"] = measure_direct_simulation()
    print("measuring offscreen rendering latency (640x480)...", flush=True)
    measurements["rendering_640x480"] = measure_rendering()
    print("measuring ROS node at camera_rate=0 (control timing and safety latency)...", flush=True)
    measurements["ros_node_no_camera"] = measure_ros_node(0.0, 640, 480, "no_camera")
    print("measuring ROS node RGB-D publication at 1 Hz (640x480)...", flush=True)
    measurements["ros_node_rgbd_1hz_640x480"] = measure_ros_node(1.0, 640, 480, "rgbd_640")
    measurements["ros_node_rgbd_2hz_320x240"] = measure_ros_node(2.0, 320, 240, "rgbd_320")
    measurements["finished_at_unix"] = time.time()
    OUT_PATH.write_text(json.dumps(measurements, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"measurements_path": str(OUT_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
