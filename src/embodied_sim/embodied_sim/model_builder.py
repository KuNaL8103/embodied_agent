"""MuJoCo XML scene composition for the Franka Panda tabletop simulation.

The pinned Menagerie source assets are never modified. Scene XML is generated in
memory / temporary build directories referencing the pinned model via an
``<include>`` element with an absolute asset mesh directory.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .configuration import CameraConfig, ConfigError, RobotConfig
from .scenario_generator import (
    TABLE_CENTER,
    TABLE_HALF_EXTENTS,
    Scenario,
    SceneObject,
    TargetRegion,
)
from .transforms import look_at_xyaxes


def _fmt(value: float) -> str:
    return f"{float(value):.9g}"


def _vec(values: tuple[float, ...] | list[float]) -> str:
    return " ".join(_fmt(v) for v in values)


def _geom_common(obj: SceneObject) -> str:
    friction = " ".join(_fmt(v) for v in obj.friction)
    solref = " ".join(_fmt(v) for v in obj.solref)
    solimp = " ".join(_fmt(v) for v in obj.solimp)
    return (
        f'density="{_fmt(obj.density_kg_m3)}" friction="{friction}" '
        f'solref="{solref}" solimp="{solimp}" material="mat_{obj.color_name}"'
    )


def _object_geoms(obj: SceneObject) -> list[str]:
    common = _geom_common(obj)
    params = obj.params
    kind = obj.kind
    name = obj.object_id
    geoms: list[str] = []
    if kind == "box":
        sx, sy, sz = params["size"]
        geoms.append(
            f'<geom name="{name}_geom" type="box" size="{_fmt(sx / 2)} {_fmt(sy / 2)} '
            f'{_fmt(sz / 2)}" {common}/>'
        )
    elif kind == "cylinder":
        radius = float(params["radius"])
        height = float(params["height"])
        geoms.append(
            f'<geom name="{name}_geom" type="cylinder" size="{_fmt(radius)} {_fmt(height / 2)}" '
            f"{common}/>"
        )
    elif kind == "sphere":
        radius = float(params["radius"])
        geoms.append(f'<geom name="{name}_geom" type="sphere" size="{_fmt(radius)}" {common}/>')
        if obj.category == "apple":
            geoms.append(
                f'<geom name="{name}_stem" type="cylinder" size="{_fmt(0.004)} {_fmt(0.01)}" '
                f'pos="0 0 {_fmt(radius + 0.007)}" contype="0" conaffinity="0" '
                f'material="mat_brown" group="1"/>'
            )
    elif kind == "capsule":
        radius = float(params["radius"])
        half_length = float(params["half_length"])
        geoms.append(
            f'<geom name="{name}_geom" type="capsule" size="{_fmt(radius)} '
            f'{_fmt(half_length)}" {common}/>'
        )
    elif kind == "hollow_cup":
        radius = float(params["outer_radius"])
        height = float(params["height"])
        thickness = float(params["wall_thickness"])
        n_walls = 12
        half_tangent = radius * math.tan(math.pi / n_walls) * 1.12
        r_mid = radius - thickness / 2.0
        geoms.append(
            f'<geom name="{name}_bottom" type="cylinder" size="{_fmt(radius)} '
            f'{_fmt(thickness / 2)}" pos="0 0 {_fmt(-height / 2 + thickness / 2)}" {common}/>'
        )
        for i in range(n_walls):
            theta = 2.0 * math.pi * i / n_walls
            px = r_mid * math.cos(theta)
            py = r_mid * math.sin(theta)
            quat = (math.cos(theta / 2), 0.0, 0.0, math.sin(theta / 2))
            geoms.append(
                f'<geom name="{name}_wall_{i}" type="box" '
                f'size="{_fmt(thickness / 2)} {_fmt(half_tangent)} {_fmt(height / 2)}" '
                f'pos="{_fmt(px)} {_fmt(py)} 0" quat="{_vec(quat)}" {common}/>'
            )
    elif kind == "composite":
        scale = float(params["scale"])
        bx, by, bz = 1.4 * scale, 1.0 * scale, 0.7 * scale
        sphere_r = 0.45 * scale
        total_h = bz + 1.35 * sphere_r
        base_center_z = -total_h / 2.0 + bz / 2.0
        sphere_center_z = -total_h / 2.0 + bz + sphere_r * 0.35
        geoms.append(
            f'<geom name="{name}_base" type="box" size="{_fmt(bx / 2)} {_fmt(by / 2)} '
            f'{_fmt(bz / 2)}" pos="0 0 {_fmt(base_center_z)}" {common}/>'
        )
        geoms.append(
            f'<geom name="{name}_top" type="sphere" size="{_fmt(sphere_r)}" '
            f'pos="0 0 {_fmt(sphere_center_z)}" {common}/>'
        )
    elif kind == "open_box":
        width, depth, height = params["size"]
        t = float(params["wall_thickness"])
        geoms.append(
            f'<geom name="{name}_bottom" type="box" size="{_fmt(width / 2)} {_fmt(depth / 2)} '
            f'{_fmt(t / 2)}" pos="0 0 {_fmt(-height / 2 + t / 2)}" {common}/>'
        )
        wall_z = 0.0
        wall_half_z = height / 2.0
        for sign, axis in ((1, "x"), (-1, "x"), (1, "y"), (-1, "y")):
            if axis == "x":
                pos = (sign * (width / 2 - t / 2), 0.0, wall_z)
                size = (t / 2, depth / 2, wall_half_z)
            else:
                pos = (0.0, sign * (depth / 2 - t / 2), wall_z)
                size = (width / 2, t / 2, wall_half_z)
            suffix = ("px" if sign > 0 else "nx") if axis == "x" else ("py" if sign > 0 else "ny")
            geoms.append(
                f'<geom name="{name}_wall_{suffix}" type="box" size="{_fmt(size[0])} '
                f'{_fmt(size[1])} {_fmt(size[2])}" pos="{_fmt(pos[0])} {_fmt(pos[1])} '
                f'{_fmt(pos[2])}" {common}/>'
            )
    elif kind == "tray":
        width, depth, height = params["size"]
        t = float(params["wall_thickness"])
        bottom_t = min(t, 0.006)
        geoms.append(
            f'<geom name="{name}_bottom" type="box" size="{_fmt(width / 2)} {_fmt(depth / 2)} '
            f'{_fmt(bottom_t / 2)}" pos="0 0 {_fmt(-height / 2 + bottom_t / 2)}" {common}/>'
        )
        for sign, axis in ((1, "x"), (-1, "x"), (1, "y"), (-1, "y")):
            if axis == "x":
                pos = (sign * (width / 2 - t / 2), 0.0, 0.0)
                size = (t / 2, depth / 2, height / 2)
            else:
                pos = (0.0, sign * (depth / 2 - t / 2), 0.0)
                size = (width / 2, t / 2, height / 2)
            suffix = ("px" if sign > 0 else "nx") if axis == "x" else ("py" if sign > 0 else "ny")
            geoms.append(
                f'<geom name="{name}_wall_{suffix}" type="box" size="{_fmt(size[0])} '
                f'{_fmt(size[1])} {_fmt(size[2])}" pos="{_fmt(pos[0])} {_fmt(pos[1])} '
                f'{_fmt(pos[2])}" {common}/>'
            )
    elif kind == "obstacle":
        sx, sy, sz = params["size"]
        geoms.append(
            f'<geom name="{name}_geom" type="box" size="{_fmt(sx / 2)} {_fmt(sy / 2)} '
            f'{_fmt(sz / 2)}" {common}/>'
        )
    else:
        raise ConfigError(f"unsupported object kind in scene builder: {kind!r}")
    return geoms


def _object_body_xml(obj: SceneObject) -> str:
    geoms = "\n      ".join(_object_geoms(obj))
    position = _vec(obj.position_m)
    quat = _vec(obj.orientation_wxyz)
    if obj.static:
        joint = ""
    else:
        joint = f'\n      <freejoint name="{obj.object_id}_free"/>'
    return (
        f'    <body name="{obj.object_id}" pos="{position}" quat="{quat}">{joint}\n'
        f"      {geoms}\n"
        f"    </body>"
    )


def _region_xml(region: TargetRegion) -> str:
    x, y, z = region.center_m
    sx, sy = region.size_m
    rgba = region.rgba
    return (
        f'    <body name="region_{region.name}" pos="{_fmt(x)} {_fmt(y)} {_fmt(z)}">\n'
        f'      <geom name="region_{region.name}_geom" type="box" '
        f'size="{_fmt(sx / 2)} {_fmt(sy / 2)} 0.0005" contype="0" conaffinity="0" '
        f'group="1" rgba="{_vec(rgba)}" material="mat_region_{region.name}"/>\n'
        f"    </body>"
    )


def build_scene_xml(
    robot_cfg: RobotConfig,
    camera_cfg: CameraConfig,
    scenario: Scenario,
    objects_cfg: dict[str, Any],
) -> str:
    """Compose an MJCF XML string for the tabletop scenario."""
    model_path = Path(robot_cfg.model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Franka Panda model not found at {model_path}; run scripts/fetch_assets.sh first"
        )
    mesh_dir = model_path.parent / "assets"
    if not mesh_dir.is_dir():
        raise FileNotFoundError(f"Franka Panda mesh directory not found: {mesh_dir}")
    xyaxes = look_at_xyaxes(
        scenario.camera_position_m, scenario.camera_target_m, scenario.camera_up_m
    )
    materials = []
    for color_name, rgba in objects_cfg["colors"].items():
        materials.append(
            f'    <material name="mat_{color_name}" rgba="{_vec(rgba)}" specular="0.25" shininess="0.2"/>'
        )
    for region in scenario.target_regions:
        rgba = list(region.rgba)
        rgba[3] = min(float(rgba[3]), 0.75)
        materials.append(
            f'    <material name="mat_region_{region.name}" rgba="{_vec(rgba)}" specular="0.05"/>'
        )
    light_scale = float(scenario.lighting_intensity_scale)
    light1 = min(1.0, 0.8 * light_scale)
    light2 = min(0.8, 0.45 * light_scale)
    headlight = min(1.0, 0.55 * light_scale)
    ambient = min(1.0, 0.35 * light_scale)
    objects_xml = "\n".join(_object_body_xml(obj) for obj in scenario.objects)
    regions_xml = "\n".join(_region_xml(region) for region in scenario.target_regions)
    camera_xml = (
        f'    <camera name="{camera_cfg.camera_name}" '
        f'pos="{_vec(scenario.camera_position_m)}" xyaxes="{_vec(xyaxes)}" '
        f'fovy="{_fmt(camera_cfg.fovy_deg)}"/>'
    )
    return f"""<mujoco model="embodied_agent_simulation">
  <include file="{model_path}"/>
  <compiler angle="radian" meshdir="{mesh_dir}" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" noslip_iterations="2"/>
  <visual>
    <headlight diffuse="{_fmt(headlight)} {_fmt(headlight)} {_fmt(headlight)}" ambient="{_fmt(ambient)} {_fmt(ambient)} {_fmt(ambient)}" specular="0.1 0.1 0.1"/>
    <map znear="{_fmt(camera_cfg.near_m)}" zfar="{_fmt(camera_cfg.far_m)}"/>
    <global offwidth="{camera_cfg.width}" offheight="{camera_cfg.height}" azimuth="120" elevation="-20"/>
  </visual>
  <asset>
    <texture type="2d" name="ground_tex" builtin="checker" rgb1="0.72 0.72 0.72" rgb2="0.55 0.55 0.55" width="200" height="200"/>
    <material name="ground_mat" texture="ground_tex" texuniform="true" texrepeat="4 4"/>
    <material name="table_mat" rgba="{_vec(objects_cfg["colors"].get("table_wood", [0.52, 0.38, 0.26, 1.0]))}"/>
{chr(10).join(materials)}
  </asset>
  <worldbody>
    <light pos="0.4 0.0 2.0" dir="0 0 -1" diffuse="{_fmt(light1)} {_fmt(light1)} {_fmt(light1)}"/>
    <light pos="0.9 -0.8 1.5" dir="-0.4 0.4 -0.8" diffuse="{_fmt(light2)} {_fmt(light2)} {_fmt(light2)}"/>
    <geom name="floor" type="plane" size="2 2 0.05" material="ground_mat"/>
    <body name="table" pos="{_vec(TABLE_CENTER)}">
      <geom name="table_top" type="box" size="{_vec(TABLE_HALF_EXTENTS)}" material="table_mat" friction="0.8 0.005 0.0001"/>
    </body>
{objects_xml}
{regions_xml}
{camera_xml}
  </worldbody>
</mujoco>
"""
