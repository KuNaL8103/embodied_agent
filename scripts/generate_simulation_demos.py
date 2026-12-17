#!/usr/bin/env python3
"""Generate genuine simulation demonstrations and safety evidence.

Public media outputs use feature-based names under docs/media/. Raw evidence is
stored under the gitignored artifacts/simulation/demos tree.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src/embodied_sim"))
sys.path.insert(0, str(REPO_ROOT / "src/embodied_eval"))
sys.path.insert(0, str(REPO_ROOT / "scripts/validation"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
from controlled_grasp_fixture import (  # noqa: E402
    FIXTURE_DISCLOSURE,
    FixtureThresholds,
    RosGraspFixture,
)
from PIL import Image, ImageDraw  # noqa: E402
from sim_runtime_helpers import (  # noqa: E402
    HOME,
    RosSimLauncher,
    make_goal,
)

from embodied_sim.configuration import default_config_dir  # noqa: E402
from embodied_sim.rendering import CameraRenderer  # noqa: E402
from embodied_sim.sim_world import SimWorld  # noqa: E402

MEDIA_DIR = REPO_ROOT / "docs/media"
EVIDENCE_DIR = REPO_ROOT / "artifacts/simulation/demos"


def _draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text)
    draw.rectangle([bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2], fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 255))


def _depth_colormap(depth: np.ndarray, max_range: float = 3.0) -> np.ndarray:
    valid = depth > 0.0
    normalized = np.clip(depth / max_range, 0.0, 1.0)
    stops = np.array(
        [
            [0.0, 10, 20, 80],
            [0.25, 20, 110, 200],
            [0.5, 40, 210, 160],
            [0.75, 250, 220, 60],
            [1.0, 190, 30, 20],
        ]
    )
    positions = stops[:, 0]
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    for channel in range(3):
        rgb[..., channel] = np.interp(normalized, positions, stops[:, channel + 1]).astype(np.uint8)
    rgb[~valid] = (25, 25, 25)
    return rgb


def _save_gif(frames: list[Image.Image], path: Path, durations_ms: list[int]) -> None:
    if len(frames) < 2:
        raise RuntimeError(f"need at least two frames to create GIF {path}")
    converted = [frame.convert("P", palette=Image.ADAPTIVE, colors=128) for frame in frames]
    converted[0].save(
        path,
        save_all=True,
        append_images=converted[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    if path.stat().st_size > 3 * 1024 * 1024:
        # Reduce to at most 10 frames and 75% resolution if needed.
        step = max(1, len(converted) // 10)
        reduced = []
        for frame in frames[::step]:
            width, height = frame.size
            reduced.append(
                frame.resize(
                    (int(width * 0.75), int(height * 0.75)), Image.Resampling.LANCZOS
                ).convert("P", palette=Image.ADAPTIVE, colors=96)
            )
        reduced[0].save(
            path,
            save_all=True,
            append_images=reduced[1:],
            duration=durations_ms[::step],
            loop=0,
            optimize=True,
        )


def generate_randomized_scenes() -> dict[str, Any]:
    selections = [
        ("basic_pick_place", 1001),
        ("sorting", 1002),
        ("stacking", 1003),
        ("pushing", 1004),
        ("obstacle_scene", 1005),
        ("cluttered_scene", 1006),
        ("object_library_showcase", 1007),
        ("spatial_placement", 1008),
    ]
    cells = []
    records = []
    config_dir = default_config_dir()
    for scenario_name, seed in selections:
        world = SimWorld(
            config_dir=config_dir,
            scenario_name=scenario_name,
            seed=seed,
            camera_rate_hz=0.0,
            preserve_clock=False,
        )
        world.run_control_ticks(5)
        renderer = CameraRenderer(world.model, world.camera_cfg, world.calibration)
        try:
            frame = renderer.render(world.create_render_snapshot())
        finally:
            renderer.close()
        image = Image.fromarray(frame.rgb).resize((320, 240), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        _draw_label(
            draw,
            (6, 6),
            f"{scenario_name}  seed={seed}  {world.scenario_hash[:8]}",
        )
        cells.append(image)
        records.append(
            {
                "scenario": scenario_name,
                "seed": seed,
                "scenario_hash": world.scenario_hash,
                "config_hash": world.config_hash,
                "object_count": len(world.scenario.objects),
                "categories": [obj.category for obj in world.scenario.objects],
                "camera_position_m": list(world.scenario.camera_position_m),
                "camera_target_m": list(world.scenario.camera_target_m),
            }
        )
    montage = Image.new("RGB", (320 * 4, 240 * 2), (20, 20, 20))
    for index, cell in enumerate(cells):
        montage.paste(cell, ((index % 4) * 320, (index // 4) * 240))
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    output = MEDIA_DIR / "randomized_tabletop_scenes.png"
    montage.save(output, optimize=True)
    payload = {
        "media_path": str(output.relative_to(REPO_ROOT)),
        "seeds": [seed for _, seed in selections],
        "distinct_seed_count": len({seed for _, seed in selections}),
        "scenes": records,
        "note": "Actual configured RGB-D camera scene renders (offscreen EGL) for development seeds.",
    }
    (EVIDENCE_DIR / "randomized_scenes.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def generate_rgbd_panel() -> dict[str, Any]:
    config_dir = default_config_dir()
    world = SimWorld(
        config_dir=config_dir,
        scenario_name="basic_pick_place",
        seed=1001,
        camera_rate_hz=1.0,
        preserve_clock=False,
    )
    world.run_control_ticks(10)
    renderer = CameraRenderer(world.model, world.camera_cfg, world.calibration)
    try:
        frame = renderer.render(world.create_render_snapshot())
    finally:
        renderer.close()
    depth_rgb = _depth_colormap(frame.depth)
    rgb_image = Image.fromarray(frame.rgb)
    depth_image = Image.fromarray(depth_rgb)
    draw_rgb = ImageDraw.Draw(rgb_image)
    _draw_label(draw_rgb, (8, 8), "RGB rgb8 640x480 (actual camera render)")
    draw_depth = ImageDraw.Draw(depth_image)
    _draw_label(
        draw_depth,
        (8, 8),
        f"Depth 32FC1 meters (valid max {frame.depth_stats['max_depth_m']:.2f} m)",
    )
    panel = Image.new("RGB", (640 * 2, 480))
    panel.paste(rgb_image, (0, 0))
    panel.paste(depth_image, (640, 0))
    output = MEDIA_DIR / "panda_rgb_depth.png"
    panel.save(output, optimize=True)
    np.save(EVIDENCE_DIR / "panda_depth_m.npy", frame.depth)
    payload = {
        "media_path": str(output.relative_to(REPO_ROOT)),
        "scenario": "basic_pick_place",
        "seed": 1001,
        "resolution": [world.calibration.width, world.calibration.height],
        "fx": world.calibration.fx,
        "fy": world.calibration.fy,
        "cx": world.calibration.cx,
        "cy": world.calibration.cy,
        "depth_stats": frame.depth_stats,
        "frame_id": world.calibration.optical_frame_id,
        "rgb_latency_ms": frame.rgb_latency_ms,
        "depth_latency_ms": frame.depth_latency_ms,
    }
    (EVIDENCE_DIR / "panda_rgb_depth.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def run_trajectory_demo() -> dict[str, Any]:
    from diagnostic_msgs.msg import DiagnosticArray
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image as SensorImage

    color_frames: list[tuple[float, np.ndarray]] = []
    feedback_samples: list[dict[str, Any]] = []
    diagnostics: list[Any] = []
    log_path = REPO_ROOT / "artifacts/simulation/demos/trajectory_sim_node.log"
    with RosSimLauncher(
        scenario="basic_pick_place",
        seed=1001,
        camera_rate=4.0,
        camera_width=320,
        camera_height=240,
        rtf=1.0,
        log_path=log_path,
        node_name="trajectory_demo_client",
    ) as launcher:
        node = launcher.node
        assert node is not None
        qos_sensor = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)

        def on_image(msg: Any) -> None:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            rgb = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, 3)
            color_frames.append((stamp, rgb.copy()))

        def on_feedback(message: Any) -> None:
            feedback = message.feedback
            stamp = feedback.header.stamp.sec + feedback.header.stamp.nanosec * 1e-9
            feedback_samples.append(
                {
                    "stamp_sim_s": float(stamp),
                    "desired_positions": [float(v) for v in feedback.desired.positions],
                    "desired_velocities": [float(v) for v in feedback.desired.velocities],
                    "actual_positions": [float(v) for v in feedback.actual.positions],
                    "actual_velocities": [float(v) for v in feedback.actual.velocities],
                    "error_positions": [float(v) for v in feedback.error.positions],
                }
            )

        subs = [
            node.create_subscription(SensorImage, "/camera/color/image_raw", on_image, qos_sensor),
            node.create_subscription(DiagnosticArray, "/diagnostics", diagnostics.append, 10),
        ]
        launcher.spin_for(1.3)  # allow a background camera frame before motion starts
        target = (np.asarray(HOME) + np.array([0.22, -0.10, 0.05, 0.16, 0.0, -0.12, 0.10])).tolist()
        wall_start = time.monotonic()
        # Send the real action with feedback callback.
        send_future = launcher.arm_client.send_goal_async(
            make_goal(target, 2.5), feedback_callback=on_feedback
        )
        launcher.wait_until(lambda: send_future.done(), 5.0, "trajectory goal acceptance")
        goal_handle = send_future.result()
        assert goal_handle.accepted
        result_future = goal_handle.get_result_async()
        launcher.wait_until(lambda: result_future.done(), 10.0, "trajectory result")
        response = result_future.result()
        wall_elapsed = time.monotonic() - wall_start
        launcher.spin_for(1.0)  # capture final hold frames and diagnostics
        for sub in subs:
            node.destroy_subscription(sub)
        launcher.spin_for(0.05)
        # Wait for final camera frame after settling.
        process_code = launcher.stop()
    if not feedback_samples:
        raise RuntimeError("no trajectory feedback received")
    errors = np.array([sample["error_positions"] for sample in feedback_samples], dtype=float)
    desired = np.array([s["desired_positions"] for s in feedback_samples], dtype=float)
    actual = np.array([s["actual_positions"] for s in feedback_samples], dtype=float)
    rmse = float(np.sqrt(np.mean(errors**2)))
    max_error = float(np.max(np.abs(errors)))
    final_error = float(np.max(np.abs(actual[-1] - desired[-1])))
    sim_duration = float(feedback_samples[-1]["stamp_sim_s"] - feedback_samples[0]["stamp_sim_s"])
    timing = {}
    if diagnostics:
        for status in diagnostics[-1].status:
            timing[status.name] = {kv.key: str(kv.value) for kv in status.values}
    if len(color_frames) < 3:
        raise RuntimeError(f"only {len(color_frames)} camera frames captured during trajectory")
    # Select at most 12 evenly spaced frames across the recorded segment.
    step = max(1, len(color_frames) // 12)
    selected = color_frames[::step][:12]
    gif_frames = []
    durations = []
    for index, (stamp, rgb) in enumerate(selected):
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        _draw_label(
            draw,
            (6, 6),
            f"Actual camera frame {index + 1}/{len(selected)}  sim_t={stamp:.2f}s",
        )
        _draw_label(draw, (6, 220), "ROS FollowJointTrajectory execution")
        gif_frames.append(image)
        if index + 1 < len(selected):
            durations.append(max(120, int(round((selected[index + 1][0] - stamp) * 1000.0))))
        else:
            durations.append(400)
    gif_path = MEDIA_DIR / "trajectory_execution.gif"
    _save_gif(gif_frames, gif_path, durations)
    samples_path = EVIDENCE_DIR / "trajectory_execution_samples.json"
    samples_path.write_text(
        json.dumps(
            {
                "joint_names": [
                    "panda_joint1",
                    "panda_joint2",
                    "panda_joint3",
                    "panda_joint4",
                    "panda_joint5",
                    "panda_joint6",
                    "panda_joint7",
                ],
                "samples": feedback_samples,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    payload = {
        "media_path": str(gif_path.relative_to(REPO_ROOT)),
        "scenario": "basic_pick_place",
        "seed": 1001,
        "action": "/arm_controller/follow_joint_trajectory",
        "goal_status": int(response.status),
        "error_code": int(response.result.error_code),
        "error_string": str(response.result.error_string),
        "feedback_samples": len(feedback_samples),
        "tracking_rmse_rad": rmse,
        "maximum_tracking_error_rad": max_error,
        "final_position_error_rad": final_error,
        "execution_duration_sim_s": sim_duration,
        "execution_wall_s": wall_elapsed,
        "camera_frames_collected": len(color_frames),
        "gif_frames": len(gif_frames),
        "gif_size_bytes": gif_path.stat().st_size,
        "samples_evidence": str(samples_path.relative_to(REPO_ROOT)),
        "timing_diagnostics": timing,
        "sim_node_log": str(log_path.relative_to(REPO_ROOT)),
        "process_return_code": process_code,
    }
    (EVIDENCE_DIR / "trajectory_execution.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def run_contact_demo() -> dict[str, Any]:
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image as SensorImage

    config_dir = Path(default_config_dir())
    thresholds = FixtureThresholds.load(config_dir)
    frames: list[tuple[float, np.ndarray]] = []
    log_path = REPO_ROOT / "artifacts/simulation/demos/gripper_contact_sim_node.log"
    with RosSimLauncher(
        scenario="grasp_validation_cube",
        seed=1005,
        eval_mode=True,
        camera_rate=2.0,
        camera_width=320,
        camera_height=240,
        rtf=1.0,
        log_path=log_path,
        node_name="gripper_contact_demo_client",
    ) as launcher:
        node = launcher.node
        assert node is not None
        qos_sensor = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)

        def on_image(msg: Any) -> None:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            rgb = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, 3)
            frames.append((stamp, rgb.copy()))

        sub = node.create_subscription(SensorImage, "/camera/color/image_raw", on_image, qos_sensor)
        fixture = RosGraspFixture(
            config_dir=config_dir,
            thresholds=thresholds,
            node=node,
            rtf=1.0,
        )
        fixture.wait_ready(timeout_s=25.0)
        result = fixture.run_episode("cube", 1005)
        fixture._gt_client.destroy()
        node.destroy_subscription(sub)
        launcher.spin_for(0.05)
        process_code = launcher.stop()
    if not result.get("success"):
        raise RuntimeError(
            f"controlled contact demo fixture episode failed: {result.get('failure_reasons')}"
        )
    if len(frames) < 3:
        raise RuntimeError(f"only {len(frames)} camera frames captured during grasp fixture")
    step = max(1, len(frames) // 12)
    selected = frames[::step][:12]
    gif_frames = []
    durations = []
    for index, (stamp, rgb) in enumerate(selected):
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        _draw_label(
            draw,
            (4, 4),
            "Controlled physics-validation fixture (not autonomous)",
        )
        _draw_label(draw, (4, 222), f"Real gripper contact  sim_t={stamp:.2f}s")
        gif_frames.append(image)
        if index + 1 < len(selected):
            durations.append(max(150, int(round((selected[index + 1][0] - stamp) * 1000.0))))
        else:
            durations.append(450)
    gif_path = MEDIA_DIR / "gripper_contact_validation.gif"
    _save_gif(gif_frames, gif_path, durations)
    payload = {
        "media_path": str(gif_path.relative_to(REPO_ROOT)),
        "fixture_disclosure": FIXTURE_DISCLOSURE,
        "category": "cube",
        "seed": 1005,
        "fixture_result": result,
        "camera_frames_collected": len(frames),
        "gif_frames": len(gif_frames),
        "gif_size_bytes": gif_path.stat().st_size,
        "sim_node_log": str(log_path.relative_to(REPO_ROOT)),
        "process_return_code": process_code,
    }
    (EVIDENCE_DIR / "gripper_contact_validation.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def run_safety_demo() -> dict[str, Any]:
    log_path = REPO_ROOT / "artifacts/simulation/demos/safety_sim_node.log"
    with RosSimLauncher(
        scenario="basic_pick_place",
        seed=1001,
        camera_rate=0.0,
        rtf=1.0,
        log_path=log_path,
        node_name="safety_demo_client",
    ) as launcher:
        target = (np.asarray(HOME) + np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).tolist()
        # Active-goal cancellation.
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
        cancel_wall = time.monotonic() - cancel_start
        cancel_status = int(result_future.result().status)
        launcher.spin_for(0.2)
        # E-stop during active motion.
        send_future = launcher.arm_client.send_goal_async(make_goal(target, 2.0))
        launcher.wait_until(lambda: send_future.done(), 5.0, "goal acceptance")
        handle = send_future.result()
        assert handle.accepted
        launcher.spin_for(0.3)
        estop_start = time.monotonic()
        estop_response = launcher.trigger_estop("safety demonstration")
        result_future = handle.get_result_async()
        launcher.wait_until(lambda: result_future.done(), 3.0, "estop result")
        estop_wall = time.monotonic() - estop_start
        estop_result = result_future.result()
        # Motion rejection while latched.
        _, rejected_response, _ = launcher.send_arm(HOME, 0.5)
        rejected_status = int(rejected_response.status) if rejected_response else None
        rejected_code = int(rejected_response.result.error_code) if rejected_response else None
        rejected_message = str(rejected_response.result.error_string) if rejected_response else ""
        launcher.spin_for(0.2)
        # Explicit safety reset.
        safety_reset = launcher.reset_safety("safety demonstration reset")
        # Confirm new motion succeeds after reset.
        _, after_response, _ = launcher.send_arm((np.asarray(HOME) + 0.05).tolist(), 0.5)
        process_code = launcher.stop()
    payload = {
        "scenario": "basic_pick_place",
        "seed": 1001,
        "cancellation": {
            "wall_latency_s": round(cancel_wall, 6),
            "goal_status": cancel_status,
            "budget_s": 0.5,
        },
        "estop": {
            "service_success": bool(estop_response.success),
            "wall_latency_s": round(estop_wall, 6),
            "goal_status": int(estop_result.status),
            "error_code": int(estop_result.result.error_code),
            "error_string": str(estop_result.result.error_string),
            "budget_s": 0.5,
        },
        "motion_rejected_while_stopped": {
            "goal_status": rejected_status,
            "error_code": rejected_code,
            "error_string": rejected_message,
        },
        "safety_reset": {
            "success": bool(safety_reset.success),
            "message": str(safety_reset.message),
        },
        "post_reset_motion": {
            "goal_status": int(after_response.status) if after_response else None,
            "error_code": (int(after_response.result.error_code) if after_response else None),
        },
        "sim_node_log": str(log_path.relative_to(REPO_ROOT)),
        "process_return_code": process_code,
    }
    (EVIDENCE_DIR / "safety_validation.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def main() -> int:
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    print("generating randomized tabletop montage...", flush=True)
    summary["randomized_scenes"] = generate_randomized_scenes()
    print("generating RGB-D panel...", flush=True)
    summary["rgbd_panel"] = generate_rgbd_panel()
    print("running ROS trajectory demonstration...", flush=True)
    summary["trajectory_execution"] = run_trajectory_demo()
    print("running controlled contact physics demonstration...", flush=True)
    summary["gripper_contact_validation"] = run_contact_demo()
    print("running safety demonstration...", flush=True)
    summary["safety_validation"] = run_safety_demo()
    (EVIDENCE_DIR / "demonstrations_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"demos_evidence_dir": str(EVIDENCE_DIR)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
