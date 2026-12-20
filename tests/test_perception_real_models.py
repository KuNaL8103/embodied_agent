"""Opt-in real-model perception tests (pinned Grounding DINO Tiny + SAM 2.1)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

pytestmark = [pytest.mark.models]

MODEL_ROOT = ROOT / "models" / "huggingface"
REQUIRED = (
    MODEL_ROOT / "grounding-dino-tiny" / "model.safetensors",
    MODEL_ROOT / "sam2.1-hiera-tiny" / "model.safetensors",
)


def _require_models() -> None:
    if not all(path.is_file() for path in REQUIRED):
        pytest.skip("pinned model snapshots not cached locally; run scripts/download_models.sh")


def _render_calibration_scene():
    os.environ.setdefault("MUJOCO_GL", "egl")
    from embodied_sim.rendering import CameraRenderer
    from embodied_sim.sim_world import SimWorld

    world = SimWorld(scenario_name="basic_pick_place", seed=1001, camera_rate_hz=0.0)
    snapshot = world.create_render_snapshot()
    renderer = CameraRenderer(world.model, world.camera_cfg, world.calibration)
    try:
        frame = renderer.render(snapshot)
    finally:
        renderer.close()
    return world, frame, snapshot


def test_real_detector_segmenter_pipeline_pinned_models_on_tabletop_image():
    _require_models()
    from embodied_perception.configuration import load_perception_config
    from embodied_perception.debug_visualization import render_debug_image
    from embodied_perception.mask_codec import decode_mask
    from embodied_perception.perception_pipeline import PerceptionPipeline
    from embodied_perception.types import ObservationInfo, PipelineOptions

    config = load_perception_config(ROOT / "config")
    world, frame, _snapshot = _render_calibration_scene()
    rgb = frame.rgb
    calibration = world.calibration.camera_info()
    info = ObservationInfo(
        observation_id="obs-model-test",
        stamp_sim_s=float(frame.stamp_sim_s),
        frame_id=world.calibration.frame_id,
        optical_frame_id=world.calibration.optical_frame_id,
        width=world.calibration.width,
        height=world.calibration.height,
        reset_generation=0,
        received_wall_s=time.monotonic(),
        color_camera_info=calibration,
        depth_camera_info=calibration,
        depth_valid_pixels=int((frame.depth > 0).sum()),
        depth_invalid_pixels=int((frame.depth <= 0).sum()),
        depth_min_m=float(frame.depth[frame.depth > 0].min()),
        depth_max_m=float(frame.depth.max()),
    )
    pipeline = PerceptionPipeline(config, model_root=MODEL_ROOT)
    try:
        result = pipeline.run(
            rgb,
            queries=["red cube", "blue cylinder", "blue container"],
            options=PipelineOptions(
                mode="TARGETED",
                observation=info,
                resource_profile="cpu_only",
                request_id="real-model-test-1",
                include_raw_candidates=True,
            ),
        )
        assert result.success is True
        assert result.completion_status in ("SUCCESS", "PARTIAL")
        assert result.source_observation_id == "obs-model-test"
        assert result.image_width == 640 and result.image_height == 480
        assert result.model_info["detector"]["model_id"] == config.detection.model_id
        assert result.model_info["detector"]["revision"] == config.detection.revision
        assert result.model_info["segmenter"]["model_id"] == config.segmentation.model_id
        assert result.model_info["segmenter"]["revision"] == config.segmentation.revision
        assert result.model_info["segmenter"]["model_type_warning_observed"] is True
        assert result.detections, "real pipeline must produce detections on the tabletop fixture"
        labels = {d.label for d in result.detections}
        assert {"cube", "container"} <= labels, labels
        payload = result.to_dict(include_raw=True)
        raw_queries = {
            (str(candidate.get("label")), str(candidate.get("matched_query")))
            for candidate in payload.get("raw_candidates", [])
        }
        assert ("cylinder", "blue cylinder") in raw_queries, raw_queries
        for detection in result.detections:
            assert detection.source_observation_id == "obs-model-test"
            assert np.isfinite(detection.confidence)
            assert 0.0 <= detection.confidence <= 1.0
            x1, y1, x2, y2 = detection.bbox_xyxy
            assert 0.0 <= x1 < x2 <= 640.0
            assert 0.0 <= y1 < y2 <= 480.0
            if detection.mask is not None:
                decoded = decode_mask(detection.mask)
                assert decoded.shape == (480, 640)
                assert decoded.dtype == np.bool_
                assert int(decoded.sum()) == detection.mask_area_px
                assert detection.mask_area_fraction > 0.0
            assert detection.color is not None
            if not detection.color.unknown:
                assert detection.color.label in config.color.palette
                assert detection.color.confidence > 0.0
        debug = render_debug_image(rgb, result, config)
        assert debug.shape == rgb.shape and debug.dtype == np.uint8
        assert not np.array_equal(debug, rgb)
        assert payload["stage_timings_s"]["detector_inference_s"] > 0.0
        assert payload["stage_timings_s"]["segmenter_total_s"] > 0.0
        assert payload["resource_profile"] == "cpu_only"
        assert payload["device"]["device"] == "cpu"
    finally:
        pipeline.resource_manager.close()


@pytest.mark.integration
def test_real_models_through_ros_action_eval_mode_false():
    _require_models()
    import subprocess

    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image

    from embodied_interfaces.action import DetectObjects

    previous_domain = os.environ.get("ROS_DOMAIN_ID")
    os.environ["ROS_DOMAIN_ID"] = "78"
    domain_env = dict(os.environ)
    log_path = ROOT / "artifacts/perception/ros_integration_real.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w", encoding="utf-8")
    command = (
        "source scripts/env.sh && exec ros2 launch embodied_bringup perception.launch.py "
        "scenario:=basic_pick_place seed:=1001 headless:=true viewer:=false eval_mode:=false "
        "rtf:=1.0 camera_rate:=1.0 camera_width:=640 camera_height:=480 "
        "resource_profile:=cpu_only debug_image:=false perception_timeout:=240.0 "
        "sigterm_timeout:=15"
    )
    process = subprocess.Popen(
        ["bash", "-lc", command],
        cwd=str(ROOT),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        env=domain_env,
    )
    initialized = False
    node = None
    try:
        if not rclpy.ok():
            rclpy.init()
            initialized = True
        node = Node(f"real_model_perception_test_{os.getpid()}")
        action_client = ActionClient(node, DetectObjects, "/perception/detect")
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        state = {"frame": None, "debug": [], "generation": 0}

        def on_image(message: Image) -> None:
            stamp_s = float(message.header.stamp.sec) + float(message.header.stamp.nanosec) * 1e-9
            state["frame"] = {
                "stamp_sim_s": stamp_s,
                "frame_id": str(message.header.frame_id),
                "stamp_ns": int(round(stamp_s * 1e9)),
            }

        def on_debug(message: Image) -> None:
            state["debug"].append(message)

        def on_diag(message: DiagnosticArray) -> None:
            for status in message.status:
                if str(status.name) != "simulation":
                    continue
                for kv in status.values:
                    if str(kv.key) == "reset_generation":
                        state["generation"] = int(float(kv.value))

        node.create_subscription(Image, "/camera/color/image_raw", on_image, qos)
        qos_debug = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        node.create_subscription(Image, "/perception/debug_image", on_debug, qos_debug)
        node.create_subscription(CameraInfo, "/camera/color/camera_info", lambda _m: None, qos)
        node.create_subscription(DiagnosticArray, "/diagnostics", on_diag, 10)

        def spin_until(predicate, timeout_s, description):
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
                if process.poll() is not None:
                    raise RuntimeError(
                        "perception launch exited early: "
                        + log_path.read_text(encoding="utf-8")[-3000:]
                    )
                if predicate():
                    return
            raise TimeoutError(f"timed out waiting for {description}")

        # Node graph must not expose privileged evaluation interfaces in normal mode.
        spin_until(lambda: action_client.server_is_ready(), 45.0, "action server")
        service_names = {name for name, _ in node.get_service_names_and_types()}
        topic_names = {name for name, _ in node.get_topic_names_and_types()}
        assert "/sim_eval/get_ground_truth" not in service_names
        assert not any("/sim_eval" in name for name in topic_names)
        assert any("/perception/detect" in name for name in service_names)

        spin_until(lambda: state["frame"] is not None, 30.0, "camera frame")
        result = None
        stamp = None
        observation_id = None
        for _attempt in range(10):
            stamp = state["frame"]
            observation_id = f"obs-g{state['generation']}-t{stamp['stamp_ns']}"
            goal = DetectObjects.Goal()
            goal.mode = "TARGETED"
            goal.queries = ["red cube", "blue cylinder", "blue container"]
            goal.return_debug_image = True
            goal.observation_id = observation_id
            goal.timeout_sec = 240.0
            goal.resource_profile = "cpu_only"
            send_future = action_client.send_goal_async(goal)
            spin_until(lambda fut=send_future: fut.done(), 10.0, "goal acceptance")
            goal_handle = send_future.result()
            assert goal_handle.accepted
            result_future = goal_handle.get_result_async()
            spin_until(lambda fut=result_future: fut.done(), 260.0, "perception result")
            result = result_future.result().result
            if (
                not result.success
                and str(result.completion_status) == "STALE_OBSERVATION"
                and "not available" in str(result.error_message)
            ):
                # The best-effort camera bundle can reach this test node a few
                # milliseconds before the perception node commits it; retry on
                # the next frame without starting inference.
                previous_stamp = stamp["stamp_ns"]
                spin_until(
                    lambda prev=previous_stamp: (
                        state["frame"] is not None and state["frame"]["stamp_ns"] != prev
                    ),
                    8.0,
                    "next camera frame",
                )
                time.sleep(0.35)
                continue
            break
        assert result is not None and stamp is not None and observation_id is not None
        assert result.success is True, (result.completion_status, result.error_message)
        assert result.source_observation_id == observation_id
        assert (
            abs(float(result.stamp.sec) + float(result.stamp.nanosec) * 1e-9 - stamp["stamp_sim_s"])
            < 1e-6
        )
        assert result.frame_id == stamp["frame_id"]
        assert len(result.detections) >= 1
        labels = {d.label for d in result.detections}
        assert labels & {"cube", "cylinder", "container"}
        for detection in result.detections:
            assert detection.source_observation_id == observation_id
            assert detection.mask_valid is True
            assert detection.mask_width == 640 and detection.mask_height == 480
            assert detection.mask_rle_counts
        spin_until(lambda: len(state["debug"]) >= 1, 10.0, "debug image")
        debug = state["debug"][-1]
        assert debug.width == 640 and debug.height == 480
        assert debug.header.frame_id == stamp["frame_id"]
        assert (
            abs(
                float(debug.header.stamp.sec)
                + float(debug.header.stamp.nanosec) * 1e-9
                - stamp["stamp_sim_s"]
            )
            < 1e-6
        )
    finally:
        if node is not None:
            try:
                node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
        if initialized and rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:  # noqa: BLE001
                pass
        if previous_domain is None:
            os.environ.pop("ROS_DOMAIN_ID", None)
        else:
            os.environ["ROS_DOMAIN_ID"] = previous_domain
        if process.poll() is None:
            import signal

            try:
                os.killpg(os.getpgid(process.pid), signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                    process.wait(timeout=3.0)
        log_handle.close()
        log_text = log_path.read_text(encoding="utf-8")
        assert "Traceback" not in log_text
        assert "process has died" not in log_text
