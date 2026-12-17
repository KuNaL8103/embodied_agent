"""Procedural tabletop object library: shape parameters, dimensions, and footprints."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .configuration import ConfigError


def color_rgba(objects_cfg: dict[str, Any], color_name: str) -> tuple[float, float, float, float]:
    colors = objects_cfg["colors"]
    if color_name not in colors:
        raise ConfigError(f"unknown object color {color_name!r}")
    rgba = colors[color_name]
    return (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]))


def _uniform_range(rng: np.random.Generator, pair: Any, context: str) -> float:
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in pair)
    ):
        raise ConfigError(f"{context} must be a [min, max] pair")
    low, high = float(pair[0]), float(pair[1])
    if low <= 0.0 or low > high:
        raise ConfigError(f"{context} has invalid range {pair!r}")
    return float(rng.uniform(low, high))


def _explicit_positive(override: dict[str, Any], key: str) -> float | None:
    if key not in override:
        return None
    value = override[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise ConfigError(f"explicit {key} must be a positive number")
    return float(value)


def _explicit_size(override: dict[str, Any], key: str, dimensions: int) -> tuple[float, ...] | None:
    if key not in override:
        return None
    value = override[key]
    if not isinstance(value, list) or len(value) != dimensions:
        raise ConfigError(f"explicit {key} must have {dimensions} positive components")
    result = []
    for component in value:
        if (
            isinstance(component, bool)
            or not isinstance(component, (int, float))
            or component <= 0.0
        ):
            raise ConfigError(f"explicit {key} must contain positive numbers")
        result.append(float(component))
    return tuple(result)


def sample_object_parameters(
    category: str,
    category_cfg: dict[str, Any],
    rng: np.random.Generator,
    override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sample or apply explicit dimensions for one object category."""
    override = override or {}
    kind = category_cfg.get("kind")
    if kind == "box":
        size = _explicit_size(override, "size_m", 3)
        if size is None:
            if "edge_m" in category_cfg:
                edge = _uniform_range(rng, category_cfg["edge_m"], f"{category}.edge_m")
                size = (edge, edge, edge)
            else:
                size = (
                    _uniform_range(rng, category_cfg["length_m"], f"{category}.length_m"),
                    _uniform_range(rng, category_cfg["width_m"], f"{category}.width_m"),
                    _uniform_range(rng, category_cfg["height_m"], f"{category}.height_m"),
                )
        return {"size": size}
    if kind == "cylinder":
        radius = _explicit_positive(override, "radius_m")
        height = _explicit_positive(override, "height_m")
        if radius is None:
            radius = _uniform_range(rng, category_cfg["radius_m"], f"{category}.radius_m")
        if height is None:
            height = _uniform_range(rng, category_cfg["height_m"], f"{category}.height_m")
        return {"radius": radius, "height": height}
    if kind == "sphere":
        radius = _explicit_positive(override, "radius_m")
        if radius is None:
            radius = _uniform_range(rng, category_cfg["radius_m"], f"{category}.radius_m")
        return {"radius": radius}
    if kind == "capsule":
        radius = _explicit_positive(override, "radius_m")
        half_length = _explicit_positive(override, "half_length_m")
        if radius is None:
            radius = _uniform_range(rng, category_cfg["radius_m"], f"{category}.radius_m")
        if half_length is None:
            half_length = _uniform_range(
                rng, category_cfg["half_length_m"], f"{category}.half_length_m"
            )
        return {"radius": radius, "half_length": half_length}
    if kind == "hollow_cup":
        outer_radius = _explicit_positive(override, "outer_radius_m")
        height = _explicit_positive(override, "height_m")
        if outer_radius is None:
            outer_radius = _uniform_range(
                rng, category_cfg["outer_radius_m"], f"{category}.outer_radius_m"
            )
        if height is None:
            height = _uniform_range(rng, category_cfg["height_m"], f"{category}.height_m")
        thickness = float(category_cfg.get("wall_thickness_m", 0.006))
        if not 0.0 < thickness < outer_radius:
            raise ConfigError(f"{category} wall thickness must be smaller than outer radius")
        return {"outer_radius": outer_radius, "height": height, "wall_thickness": thickness}
    if kind == "composite":
        scale = _explicit_positive(override, "scale_m")
        if scale is None:
            scale = _uniform_range(rng, category_cfg["scale_m"], f"{category}.scale_m")
        return {"scale": scale}
    if kind == "open_box":
        size = _explicit_size(override, "outer_size_m", 3)
        if size is None:
            size = (
                _uniform_range(rng, category_cfg["width_m"], f"{category}.width_m"),
                _uniform_range(rng, category_cfg["depth_m"], f"{category}.depth_m"),
                _uniform_range(rng, category_cfg["height_m"], f"{category}.height_m"),
            )
        thickness = float(category_cfg.get("wall_thickness_m", 0.008))
        if thickness <= 0.0 or 2.0 * thickness >= min(size[0], size[1], size[2]):
            raise ConfigError(f"{category} wall thickness must leave a usable interior")
        return {"size": size, "wall_thickness": thickness}
    if kind == "tray":
        size = _explicit_size(override, "outer_size_m", 3)
        if size is None:
            size = (
                _uniform_range(rng, category_cfg["width_m"], f"{category}.width_m"),
                _uniform_range(rng, category_cfg["depth_m"], f"{category}.depth_m"),
                _uniform_range(rng, category_cfg["height_m"], f"{category}.height_m"),
            )
        thickness = float(category_cfg.get("wall_thickness_m", 0.006))
        if thickness <= 0.0 or 2.0 * thickness >= min(size[0], size[1]):
            raise ConfigError(f"{category} wall thickness must leave a usable interior")
        return {"size": size, "wall_thickness": thickness}
    if kind == "obstacle":
        size = _explicit_size(override, "size_m", 3)
        if size is None:
            size = (
                _uniform_range(rng, category_cfg["width_m"], f"{category}.width_m"),
                _uniform_range(rng, category_cfg["depth_m"], f"{category}.depth_m"),
                _uniform_range(rng, category_cfg["height_m"], f"{category}.height_m"),
            )
        return {"size": size}
    if kind == "visual_region":
        size = _explicit_size(override, "size_m", 2)
        if size is None:
            size = (0.12, 0.12)
        return {"size": size}
    raise ConfigError(f"unsupported object category kind: {kind!r}")


def object_kind(category_cfg: dict[str, Any]) -> str:
    kind = category_cfg.get("kind")
    if not isinstance(kind, str):
        raise ConfigError("object category is missing a string 'kind'")
    return kind


def object_footprint_radius(kind: str, params: dict[str, Any]) -> float:
    """Conservative horizontal bounding radius used for non-overlap checks."""
    if kind == "box":
        sx, sy, _ = params["size"]
        return 0.5 * math.hypot(sx, sy)
    if kind in ("cylinder", "hollow_cup"):
        return float(params.get("outer_radius", params.get("radius")))
    if kind == "sphere":
        return float(params["radius"])
    if kind == "capsule":
        return float(params["half_length"]) + float(params["radius"])
    if kind == "composite":
        scale = float(params["scale"])
        return 0.5 * math.hypot(1.4 * scale, 1.0 * scale)
    if kind in ("open_box", "tray"):
        sx, sy, _ = params["size"]
        return 0.5 * math.hypot(sx, sy)
    if kind == "obstacle":
        sx, sy, _ = params["size"]
        return 0.5 * math.hypot(sx, sy)
    if kind == "visual_region":
        sx, sy = params["size"]
        return 0.5 * math.hypot(sx, sy)
    raise ConfigError(f"unsupported kind {kind!r}")


def object_height_above_table(kind: str, params: dict[str, Any]) -> float:
    if kind == "box":
        return float(params["size"][2])
    if kind == "cylinder":
        return float(params["height"])
    if kind == "sphere":
        return 2.0 * float(params["radius"])
    if kind == "capsule":
        return 2.0 * float(params["radius"])
    if kind == "hollow_cup":
        return float(params["height"])
    if kind == "open_box":
        return float(params["size"][2])
    if kind == "tray":
        return float(params["size"][2])
    if kind == "obstacle":
        return float(params["size"][2])
    if kind == "composite":
        scale = float(params["scale"])
        return 0.7 * scale + 1.35 * 0.45 * scale
    raise ConfigError(f"unsupported kind {kind!r}")


def object_center_offset_z(kind: str, params: dict[str, Any]) -> float:
    """Body-origin height above the support plane (table top)."""
    if kind == "box":
        return 0.5 * float(params["size"][2])
    if kind == "cylinder":
        return 0.5 * float(params["height"])
    if kind == "sphere":
        return float(params["radius"])
    if kind == "capsule":
        return float(params["radius"])
    if kind in ("hollow_cup", "open_box", "tray", "obstacle"):
        return 0.5 * object_height_above_table(kind, params)
    if kind == "composite":
        return 0.5 * object_height_above_table(kind, params)
    raise ConfigError(f"unsupported kind {kind!r}")


def object_geometry_summary(kind: str, params: dict[str, Any]) -> dict[str, Any]:
    """Serializable geometry description used by the isolated evaluator."""
    summary: dict[str, Any] = {"kind": kind}
    for key, value in params.items():
        if isinstance(value, tuple):
            summary[key] = [float(v) for v in value]
        else:
            summary[key] = float(value)
    summary["height_m"] = float(object_height_above_table(kind, params))
    return summary
