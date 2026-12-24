"""Headless RGB-D calibration and geometric verification tests."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pytest

from embodied_sim.camera import CameraCalibration, camera_pose_from_data
from embodied_sim.rendering import ProcessRenderingWorker
from embodied_sim.sim_world import SimWorld
from embodied_sim.transforms import (
    BODY_TO_OPTICAL_QUAT_XYZW,
    look_at_xyaxes,
    quat_wxyz_to_matrix,
    quat_xyzw_to_wxyz,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
MEASUREMENT_DIR = ROOT / "artifacts/simulation/measurements"

pytestmark = [pytest.mark.sim, pytest.mark.render]


def _transform_matrix(record: dict) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = quat_wxyz_to_matrix(quat_xyzw_to_wxyz(record["rotation_xyzw"]))
    matrix[:3, 3] = np.asarray(record["translation"], dtype=float)
    return matrix


def _pose_from_tf(snapshot: dict, child_frame: str) -> tuple[np.ndarray, np.ndarray]:
    records = snapshot["static"] + snapshot["dynamic"]
    by_child = {record["child_frame_id"]: record for record in records}
    chain = []
    frame = child_frame
    while frame != "world":
        if frame not in by_child:
            raise AssertionError(f"TF frame {frame!r} has no parent transform")
        record = by_child[frame]
        chain.append(record)
        frame = record["parent_frame_id"]
        if len(chain) > 50:
            raise AssertionError("TF cycle detected")
    matrix = np.eye(4)
    for record in reversed(chain):
        matrix = matrix @ _transform_matrix(record)
    return matrix[:3, 3].copy(), matrix[:3, :3].copy()


@pytest.fixture(scope="module")
def calibration_scene():
    world = SimWorld(
        config_dir=CONFIG_DIR,
        scenario_name="camera_calibration",
        seed=1001,
        preserve_clock=False,
    )
    world.run_control_ticks(5)
    frames = []
    worker = ProcessRenderingWorker(
        None,
        world.camera_cfg,
        world.calibration,
        frames.append,
        camera_id=world.robot_map.camera_id,
        current_generation_getter=lambda: world.reset_generation,
        xml_text=world.xml_text,
        scenario_name=world.scenario_name,
        scenario_hash=world.scenario_hash,
        startup_timeout_s=30.0,
    )
    worker.start()
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        stats = worker.stats()
        if stats.worker_ready or stats.startup_failed:
            break
        time.sleep(0.02)
    assert worker.stats().worker_ready, worker.stats().startup_error
    assert worker.submit(world.create_render_snapshot())
    deadline = time.monotonic() + 20.0
    while not frames and time.monotonic() < deadline:
        time.sleep(0.02)
    assert frames
    frame = frames[0]
    tf_snapshot = world.tf_snapshot()
    yield world, frame, tf_snapshot
    worker.close()


def test_camera_intrinsics_and_camera_info(calibration_scene):
    world, frame, _ = calibration_scene
    calibration = world.calibration
    assert calibration.width == 640 and calibration.height == 480
    expected_f = 0.5 * 480 / math.tan(math.radians(45.0) / 2.0)
    assert calibration.fx == pytest.approx(expected_f, rel=1e-12)
    assert calibration.fy == pytest.approx(expected_f, rel=1e-12)
    assert calibration.cx == 319.5 and calibration.cy == 239.5
    info = frame.calibration.camera_info()
    assert info["width"] == 640 and info["height"] == 480
    assert info["distortion_model"] == "plumb_bob"
    assert info["d"] == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert info["k"] == pytest.approx(
        [expected_f, 0.0, 319.5, 0.0, expected_f, 239.5, 0.0, 0.0, 1.0]
    )
    assert info["p"] == pytest.approx(
        [expected_f, 0.0, 319.5, 0.0, 0.0, expected_f, 239.5, 0.0, 0.0, 0.0, 1.0, 0.0]
    )
    assert info["frame_id"] == "camera_color_optical_frame"
    assert BODY_TO_OPTICAL_QUAT_XYZW == pytest.approx((-0.5, 0.5, -0.5, 0.5))
    # Optical axis convention: +z forward, +x right, +y down.
    u0, v0 = calibration.project_optical([0.0, 0.0, 1.0])
    assert (u0, v0) == pytest.approx((calibration.cx, calibration.cy))
    u_right, v_right = calibration.project_optical([0.1, 0.0, 1.0])
    u_down, v_down = calibration.project_optical([0.0, 0.1, 1.0])
    assert u_right > u0 and v_down > v0
    assert v_right == pytest.approx(v0)


def test_camera_extrinsics_match_tf_and_mujoco(calibration_scene):
    world, frame, tf_snapshot = calibration_scene
    tf_position, tf_rotation = _pose_from_tf(tf_snapshot, "camera_color_optical_frame")
    assert np.allclose(tf_position, frame.camera_pose.position_world, atol=1e-9)
    assert np.allclose(tf_rotation, frame.camera_pose.rotation_world_from_optical, atol=1e-9)
    camera_position, camera_rotation = _pose_from_tf(tf_snapshot, "camera_link")
    assert np.allclose(camera_position, frame.camera_pose.position_world, atol=1e-9)
    assert np.allclose(
        camera_rotation, frame.camera_pose.rotation_world_from_camera_link, atol=1e-9
    )
    # camera_link: +x looks at the target; +z is up; +y is left.
    forward = np.asarray(world.scenario.camera_target_m) - np.asarray(
        world.scenario.camera_position_m
    )
    forward /= np.linalg.norm(forward)
    assert np.allclose(camera_rotation[:, 0], forward, atol=1e-9)
    assert camera_rotation[2, 2] > 0.0
    assert np.allclose(
        camera_rotation @ BODY_TO_OPTICAL_QUAT_XYZW_AS_MATRIX(), tf_rotation, atol=1e-9
    )
    # Base frame is static at the world origin (robot base mount).
    base_position, base_rotation = _pose_from_tf(tf_snapshot, "panda_link0")
    assert np.allclose(base_position, [0.0, 0.0, 0.0], atol=1e-9)
    assert np.allclose(base_rotation, np.eye(3), atol=1e-9)
    # Camera-to-robot-base transform is the inverse of world->camera_link.
    base_from_camera = np.linalg.inv(
        np.vstack([np.hstack([base_rotation, base_position[:, None]]), [0, 0, 0, 1]])
    ) @ np.vstack([np.hstack([camera_rotation, camera_position[:, None]]), [0, 0, 0, 1]])
    assert np.allclose(base_from_camera[:3, :3], camera_rotation, atol=1e-9)
    # MuJoCo direct pose agrees with rendered snapshot pose.
    pose_live = camera_pose_from_data(world.model, world.data, world.robot_map.camera_id)
    assert np.allclose(pose_live.position_world, frame.camera_pose.position_world, atol=1e-9)
    assert np.allclose(
        pose_live.rotation_world_from_optical,
        frame.camera_pose.rotation_world_from_optical,
        atol=1e-9,
    )
    # Direct look-at helper matches the configured camera orientation.
    xyaxes = look_at_xyaxes(
        world.scenario.camera_position_m,
        world.scenario.camera_target_m,
        world.scenario.camera_up_m,
    )
    x_axis = np.asarray(xyaxes[:3])
    y_axis = np.asarray(xyaxes[3:])
    z_axis = np.cross(x_axis, y_axis)
    mj_rotation = np.column_stack([x_axis, y_axis, z_axis])
    assert np.allclose(mj_rotation, frame.camera_pose.rotation_world_from_mujoco_camera)


def BODY_TO_OPTICAL_QUAT_XYZW_AS_MATRIX() -> np.ndarray:
    from embodied_sim.transforms import BODY_TO_OPTICAL_ROTATION

    return BODY_TO_OPTICAL_ROTATION


def test_projection_backprojection_depth_and_rgb_alignment(calibration_scene):
    world, frame, tf_snapshot = calibration_scene
    calibration = frame.calibration
    pose_position, pose_rotation = _pose_from_tf(tf_snapshot, "camera_color_optical_frame")
    rgb = frame.rgb
    depth = frame.depth
    assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
    assert depth.shape == (480, 640) and depth.dtype == np.float32
    assert np.isfinite(depth).all()
    assert np.all(depth >= 0.0)
    assert np.all(depth[depth > 0.0] <= calibration.max_range_m + 1e-6)

    plane_z = 0.29
    board_points = [
        np.array([0.54, 0.0, plane_z]),
        np.array([0.50, 0.05, plane_z]),
        np.array([0.58, -0.05, plane_z]),
        np.array([0.47, 0.08, plane_z]),
        np.array([0.61, -0.08, plane_z]),
    ]
    rows = []
    for point in board_points:
        point_optical = pose_rotation.T @ (point - pose_position)
        u, v = calibration.project_optical(point_optical)
        ui, vi = int(round(u)), int(round(v))

        def ray_plane_depth(u_pix: float, v_pix: float) -> tuple[np.ndarray, float]:
            direction = pose_rotation @ np.array(
                [
                    (u_pix - calibration.cx) / calibration.fx,
                    (v_pix - calibration.cy) / calibration.fy,
                    1.0,
                ]
            )
            scale = (plane_z - pose_position[2]) / direction[2]
            expected = pose_position + scale * direction
            optical = pose_rotation.T @ (expected - pose_position)
            return expected, float(optical[2])

        analytic_point, _ = ray_plane_depth(u, v)
        analytic_error = float(np.linalg.norm(analytic_point - point))
        expected_point, expected_z = ray_plane_depth(ui, vi)
        measured_z = float(depth[vi, ui])
        measured_point = pose_position + pose_rotation @ calibration.backproject_optical(
            ui, vi, measured_z
        )
        depth_error = float(abs(measured_z - expected_z))
        pixel_quantization_error = float(np.linalg.norm(expected_point - point))
        total_error = float(np.linalg.norm(measured_point - point))
        rows.append(
            {
                "board_point_m": [float(x) for x in point],
                "projected_pixel": [u, v],
                "nearest_pixel": [ui, vi],
                "rendered_depth_m": measured_z,
                "expected_depth_m": expected_z,
                "analytic_error_mm": analytic_error * 1000.0,
                "rendered_depth_error_mm": depth_error * 1000.0,
                "pixel_quantization_error_mm": pixel_quantization_error * 1000.0,
                "total_backprojection_error_mm": total_error * 1000.0,
            }
        )
    for row in rows:
        assert row["analytic_error_mm"] < 0.5
        assert row["rendered_depth_error_mm"] < 1.5
        assert row["total_backprojection_error_mm"] <= 2.0
    max_total = max(row["total_backprojection_error_mm"] for row in rows)
    max_depth = max(row["rendered_depth_error_mm"] for row in rows)
    max_quant = max(row["pixel_quantization_error_mm"] for row in rows)

    # RGB-depth alignment: colored marker box pixels must back-project onto the known box.
    red_mask = (rgb[..., 0] > 150) & (rgb[..., 1] < 60) & (rgb[..., 2] < 60)
    ys, xs = np.nonzero(red_mask)
    assert len(xs) > 500, "calibration marker box must be visible"
    sample_indices = np.linspace(0, len(xs) - 1, min(400, len(xs))).astype(int)
    points = []
    for index in sample_indices:
        u_pix = float(xs[index])
        v_pix = float(ys[index])
        z = float(depth[int(v_pix), int(u_pix)])
        assert z > 0.0
        point_optical = calibration.backproject_optical(u_pix, v_pix, z)
        points.append(pose_position + pose_rotation @ point_optical)
    points_array = np.asarray(points)
    marker_min = np.array([0.31, -0.25, 0.26]) - 0.003
    marker_max = np.array([0.37, -0.19, 0.31]) + 0.003
    assert np.all(points_array >= marker_min)
    assert np.all(points_array <= marker_max)

    MEASUREMENT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "camera_resolution": [calibration.width, calibration.height],
        "fx": calibration.fx,
        "fy": calibration.fy,
        "cx": calibration.cx,
        "cy": calibration.cy,
        "plane_z_m": plane_z,
        "board_samples": rows,
        "max_analytic_error_mm": max(row["analytic_error_mm"] for row in rows),
        "max_rendered_depth_error_mm": max_depth,
        "max_pixel_quantization_error_mm": max_quant,
        "max_total_backprojection_error_mm": max_total,
        "marker_pixel_count": int(len(xs)),
        "marker_backprojection_min_m": points_array.min(axis=0).tolist(),
        "marker_backprojection_max_m": points_array.max(axis=0).tolist(),
        "depth_stats": frame.depth_stats,
        "rgb_depth_stamp_match": frame.stamp_sim_s == frame.sim_time_s,
    }
    (MEASUREMENT_DIR / "camera_calibration.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def test_depth_is_metric_z_depth_along_camera_axis():
    """Render a plane perpendicular to the camera axis at a known 1 m distance."""
    xml = """<mujoco>
      <visual><global offwidth="160" offheight="120"/></visual>
      <worldbody>
        <light pos="0 0 2" dir="0 0 -1"/>
        <camera name="cam" pos="0 0 0" xyaxes="1 0 0 0 1 0" fovy="45"/>
        <body name="wall" pos="0 0 -1.0"><geom type="box" size="3 3 0.01"/></body>
      </worldbody>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=120, width=160)
    try:
        renderer.update_scene(data, camera="cam")
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera="cam")
        depth = np.asarray(renderer.render(), dtype=np.float32).copy()
    finally:
        renderer.close()
    assert depth.shape == (120, 160)
    assert float(depth[60, 80]) == pytest.approx(0.99, abs=1e-3)
    # Constant z-depth across the plane confirms no incorrect depth conversion.
    assert float(np.max(np.abs(depth - 0.99))) < 1e-3
    # A camera at 0.5x look-at distance should render 0.5 m shallower.
    calibration = CameraCalibration(
        width=160,
        height=120,
        fovy_deg=45.0,
        fx=0.5 * 120 / math.tan(math.radians(45.0) / 2.0),
        fy=0.5 * 120 / math.tan(math.radians(45.0) / 2.0),
        cx=79.5,
        cy=59.5,
        near_m=0.01,
        far_m=80.0,
        max_range_m=5.0,
        frame_id="camera_link",
        optical_frame_id="camera_color_optical_frame",
    )
    pixel_depth = float(depth[60, 80])
    backprojected = calibration.backproject_optical(80.0, 60.0, pixel_depth)
    assert backprojected[2] == pytest.approx(pixel_depth)
    assert backprojected[0] == pytest.approx((80.0 - 79.5) * pixel_depth / calibration.fx)


def test_invalid_background_and_clipping_in_rendered_depth(calibration_scene):
    world, frame, _ = calibration_scene
    depth = frame.depth
    stats = frame.depth_stats
    assert stats["total_pixels"] == 640 * 480
    assert stats["valid_pixels"] > 0
    assert stats["valid_pixels"] + stats["invalid_pixels"] == stats["total_pixels"]
    assert float(depth.max()) <= world.calibration.max_range_m + 1e-6
    invalid = depth == 0.0
    assert invalid.any(), "scene should include background pixels beyond max range"
    assert np.isfinite(depth).all()
    assert frame.rgb.shape == (480, 640, 3)
