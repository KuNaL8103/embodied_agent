"""Synthetic tabletop fixture for Task 1 dependency smoke tests.

This is deliberately a minimal fixture (not the Task 2 tabletop environment).
It includes the real MuJoCo Menagerie Franka Panda model plus simple colored
objects and a container so rendering, detection, segmentation and RGB-D
reconstruction can be exercised on a genuine scene.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

# Default to headless EGL for smoke tests; callers may override MUJOCO_GL.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
PANDA_DIR = REPO_ROOT / "assets/external/mujoco_menagerie/franka_emika_panda"
PANDA_XML = PANDA_DIR / "panda.xml"
PANDA_ASSETS = PANDA_DIR / "assets"
SCENE_NAME = "tabletop_smoke_scene.xml"
CAMERA_NAME = "tabletop_cam"
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
CAMERA_POSITION = (1.15, -0.55, 0.85)
CAMERA_TARGET = (0.48, 0.0, 0.30)
CAMERA_FOVY_DEG = 45.0

TABLE_CENTER = (0.45, 0.0, 0.24)
TABLE_HALF_SIZE = (0.35, 0.45, 0.02)
TABLE_TOP_Z = TABLE_CENTER[2] + TABLE_HALF_SIZE[2]

# Known fixture geometry is used ONLY for independent smoke-test verification,
# never as an input to autonomous perception/planning code.
FIXTURE_OBJECTS = {
    "red_cube": {
        "body": "red_cube",
        "label": "red cube",
        "center": (0.35, 0.16, 0.295),
        "half_size": (0.035, 0.035, 0.035),
        "rgba": (0.85, 0.1, 0.1, 1.0),
    },
    "yellow_block": {
        "body": "yellow_block",
        "label": "yellow block",
        "center": (0.55, 0.16, 0.285),
        "half_size": (0.04, 0.03, 0.025),
        "rgba": (0.9, 0.8, 0.1, 1.0),
    },
    "green_block": {
        "body": "green_block",
        "label": "green block",
        "center": (0.68, 0.12, 0.30),
        "half_size": (0.03, 0.03, 0.04),
        "rgba": (0.1, 0.65, 0.2, 1.0),
    },
    "blue_container": {
        "body": "blue_container",
        "label": "blue container",
        "center": (0.55, -0.18, 0.26),
        "outer_half_size": (0.095, 0.095, 0.04),
        "rgba": (0.1, 0.25, 0.85, 1.0),
    },
}


def _look_at_xyaxes(
    position: tuple[float, float, float], target: tuple[float, float, float]
) -> str:
    """Compute MuJoCo camera xyaxes for a camera at position looking at target.

    MuJoCo cameras look along their local -Z axis, with local +X right and +Y up.
    """
    pos = np.asarray(position, dtype=float)
    tgt = np.asarray(target, dtype=float)
    forward = tgt - pos
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    z_axis = -forward
    x_axis = np.cross(forward, up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    return " ".join(f"{v:.8f}" for v in np.concatenate([x_axis, y_axis]))


def build_scene_xml() -> str:
    """Return the synthetic tabletop MJCF XML string (absolute asset paths at runtime)."""
    if not PANDA_XML.is_file() or not PANDA_ASSETS.is_dir():
        raise FileNotFoundError(
            f"Franka Panda Menagerie assets not found under {PANDA_DIR}. "
            "Run scripts/fetch_assets.sh first."
        )
    xyaxes = _look_at_xyaxes(CAMERA_POSITION, CAMERA_TARGET)
    return f"""<mujoco model="embodied_agent_tabletop_smoke">
  <include file="{PANDA_XML}"/>
  <compiler angle="radian" meshdir="{PANDA_ASSETS}" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <global offwidth="{DEFAULT_WIDTH}" offheight="{DEFAULT_HEIGHT}" azimuth="120" elevation="-20"/>
  </visual>
  <asset>
    <texture type="2d" name="ground_tex" builtin="checker" rgb1="0.72 0.72 0.72" rgb2="0.55 0.55 0.55" width="200" height="200"/>
    <material name="ground_mat" texture="ground_tex" texuniform="true" texrepeat="4 4"/>
    <material name="table_mat" rgba="0.52 0.38 0.26 1"/>
    <material name="red_cube_mat" rgba="0.85 0.1 0.1 1"/>
    <material name="yellow_block_mat" rgba="0.9 0.8 0.1 1"/>
    <material name="green_block_mat" rgba="0.1 0.65 0.2 1"/>
    <material name="blue_container_mat" rgba="0.1 0.25 0.85 1"/>
  </asset>
  <worldbody>
    <light pos="0.4 0.0 2.0" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <light pos="0.9 -0.8 1.5" dir="-0.4 0.4 -0.8" diffuse="0.45 0.45 0.45"/>
    <geom name="floor" type="plane" size="2 2 0.05" material="ground_mat"/>
    <body name="table" pos="{TABLE_CENTER[0]} {TABLE_CENTER[1]} {TABLE_CENTER[2]}">
      <geom name="table_top" type="box" size="{TABLE_HALF_SIZE[0]} {TABLE_HALF_SIZE[1]} {TABLE_HALF_SIZE[2]}" material="table_mat"/>
    </body>
    <body name="red_cube" pos="0.35 0.16 0.295">
      <freejoint name="red_cube_free"/>
      <geom name="red_cube_geom" type="box" size="0.035 0.035 0.035" material="red_cube_mat"/>
    </body>
    <body name="yellow_block" pos="0.55 0.16 0.285">
      <freejoint name="yellow_block_free"/>
      <geom name="yellow_block_geom" type="box" size="0.04 0.03 0.025" material="yellow_block_mat"/>
    </body>
    <body name="green_block" pos="0.68 0.12 0.30">
      <freejoint name="green_block_free"/>
      <geom name="green_block_geom" type="box" size="0.03 0.03 0.04" material="green_block_mat"/>
    </body>
    <body name="blue_container" pos="0.55 -0.18 0.26">
      <freejoint name="blue_container_free"/>
      <geom name="blue_container_bottom" type="box" pos="0 0 0.005" size="0.09 0.09 0.005" material="blue_container_mat"/>
      <geom name="blue_container_wall_py" type="box" pos="0 0.09 0.045" size="0.09 0.005 0.035" material="blue_container_mat"/>
      <geom name="blue_container_wall_ny" type="box" pos="0 -0.09 0.045" size="0.09 0.005 0.035" material="blue_container_mat"/>
      <geom name="blue_container_wall_px" type="box" pos="0.09 0 0.045" size="0.005 0.09 0.035" material="blue_container_mat"/>
      <geom name="blue_container_wall_nx" type="box" pos="-0.09 0 0.045" size="0.005 0.09 0.035" material="blue_container_mat"/>
    </body>
    <camera name="{CAMERA_NAME}" pos="{CAMERA_POSITION[0]} {CAMERA_POSITION[1]} {CAMERA_POSITION[2]}" xyaxes="{xyaxes}" fovy="{CAMERA_FOVY_DEG}"/>
  </worldbody>
</mujoco>
"""


def write_scene_xml(output_dir: Path | str) -> Path:
    """Write the synthetic scene XML into output_dir and return its path."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / SCENE_NAME
    xml_path.write_text(build_scene_xml(), encoding="utf-8")
    return xml_path


def load_scene(output_dir: Path | str | None = None) -> tuple[mujoco.MjModel, mujoco.MjData, Path]:
    """Load the synthetic tabletop scene at the home keyframe."""
    if output_dir is None:
        output_dir = REPO_ROOT / "artifacts/task_1/sim"
    xml_path = write_scene_xml(output_dir)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    reset_home(model, data)
    return model, data, xml_path


def reset_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)


def render_arrays(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    camera: str = CAMERA_NAME,
) -> dict:
    """Render RGB and metric depth arrays plus single-frame timing information."""
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        # Warm up shader compilation / context before measuring latency.
        renderer.update_scene(data, camera=camera)
        _ = renderer.render()
        t0 = time.perf_counter()
        renderer.update_scene(data, camera=camera)
        rgb = np.asarray(renderer.render()).copy()
        rgb_sec = time.perf_counter() - t0

        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=camera)
        _ = renderer.render()
        t0 = time.perf_counter()
        renderer.update_scene(data, camera=camera)
        depth = np.asarray(renderer.render(), dtype=np.float32).copy()
        depth_sec = time.perf_counter() - t0
    finally:
        renderer.close()
    return {
        "rgb": rgb,
        "depth": depth,
        "rgb_latency_sec": rgb_sec,
        "depth_latency_sec": depth_sec,
        "backend_env": os.environ.get("MUJOCO_GL", "default"),
    }


def camera_info(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    camera: str = CAMERA_NAME,
) -> dict:
    """Return pinhole intrinsics and MuJoCo camera extrinsics for the fixture camera."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cam_id < 0:
        raise ValueError(f"camera {camera!r} not found in model")
    fovy_deg = float(model.cam_fovy[cam_id])
    fy = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2.0)
    fx = fy
    cx = width / 2.0
    cy = height / 2.0
    position = np.asarray(data.cam_xpos[cam_id], dtype=float)
    # Columns are camera local axes in world coordinates: x right, y up, z backward.
    rotation_world_from_camera = np.asarray(data.cam_xmat[cam_id], dtype=float).reshape(3, 3)
    return {
        "camera_name": camera,
        "width": width,
        "height": height,
        "fovy_deg": fovy_deg,
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "position_world": position.tolist(),
        "rotation_world_from_mujoco_camera": rotation_world_from_camera.tolist(),
        "convention": "MuJoCo camera looks along local -Z; x right, y up, z backward. Depth is metric along the viewing axis.",
    }
