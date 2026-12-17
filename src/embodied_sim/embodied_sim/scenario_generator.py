"""Deterministic seeded tabletop scenario generation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .configuration import (
    CameraConfig,
    ConfigError,
    configuration_hash,
    default_config_dir,
    load_camera_config,
    load_objects_config,
    load_scenario_config,
    load_simulation_config,
)
from .object_library import (
    color_rgba,
    object_center_offset_z,
    object_footprint_radius,
    object_geometry_summary,
    object_kind,
    sample_object_parameters,
)
from .transforms import quat_from_yaw, quat_mul_wxyz

TABLE_CENTER = (0.45, 0.0, 0.24)
TABLE_HALF_EXTENTS = (0.35, 0.45, 0.02)
TABLE_TOP_Z = TABLE_CENTER[2] + TABLE_HALF_EXTENTS[2]
TABLE_X_RANGE = (TABLE_CENTER[0] - TABLE_HALF_EXTENTS[0], TABLE_CENTER[0] + TABLE_HALF_EXTENTS[0])
TABLE_Y_RANGE = (TABLE_CENTER[1] - TABLE_HALF_EXTENTS[1], TABLE_CENTER[1] + TABLE_HALF_EXTENTS[1])


class ScenarioGenerationError(ConfigError):
    """Raised when a scenario cannot be generated with valid non-overlapping placement."""


@dataclass(frozen=True)
class SceneObject:
    object_id: str
    category: str
    label: str
    kind: str
    color_name: str
    rgba: tuple[float, float, float, float]
    position_m: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float]
    params: dict[str, Any]
    static: bool
    density_kg_m3: float
    friction: tuple[float, float, float]
    solref: tuple[float, float]
    solimp: tuple[float, float, float]

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "category": self.category,
            "label": self.label,
            "kind": self.kind,
            "color_name": self.color_name,
            "rgba": [round(float(v), 6) for v in self.rgba],
            "position_m": [round(float(v), 8) for v in self.position_m],
            "orientation_wxyz": [round(float(v), 8) for v in self.orientation_wxyz],
            "params": _canonical_value(self.params),
            "static": self.static,
            "density_kg_m3": round(float(self.density_kg_m3), 6),
            "friction": [round(float(v), 6) for v in self.friction],
            "solref": [round(float(v), 6) for v in self.solref],
            "solimp": [round(float(v), 6) for v in self.solimp],
        }


@dataclass(frozen=True)
class TargetRegion:
    name: str
    center_m: tuple[float, float, float]
    size_m: tuple[float, float]
    color_name: str
    rgba: tuple[float, float, float, float]

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "center_m": [round(float(v), 8) for v in self.center_m],
            "size_m": [round(float(v), 8) for v in self.size_m],
            "color_name": self.color_name,
            "rgba": [round(float(v), 6) for v in self.rgba],
        }


@dataclass(frozen=True)
class Scenario:
    name: str
    seed: int
    table_top_z: float
    workspace: dict[str, Any]
    objects: tuple[SceneObject, ...]
    target_regions: tuple[TargetRegion, ...]
    camera_position_m: tuple[float, float, float]
    camera_target_m: tuple[float, float, float]
    camera_up_m: tuple[float, float, float]
    lighting_intensity_scale: float
    config_hash: str
    scenario_hash: str

    @property
    def object_ids(self) -> tuple[str, ...]:
        return tuple(obj.object_id for obj in self.objects)

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "name": self.name,
            "seed": int(self.seed),
            "table_top_z": round(float(self.table_top_z), 8),
            "workspace": _canonical_value(self.workspace),
            "objects": [obj.canonical_dict() for obj in self.objects],
            "target_regions": [region.canonical_dict() for region in self.target_regions],
            "camera_position_m": [round(float(v), 8) for v in self.camera_position_m],
            "camera_target_m": [round(float(v), 8) for v in self.camera_target_m],
            "camera_up_m": [round(float(v), 8) for v in self.camera_up_m],
            "lighting_intensity_scale": round(float(self.lighting_intensity_scale), 8),
            "config_hash": self.config_hash,
        }

    def canonical_json(self) -> str:
        return json.dumps(
            self.canonical_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )


def _canonical_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _canonical_value(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return round(float(value), 8)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, bool):
        return value
    return value


def compute_canonical_hash(payload: dict[str, Any] | str) -> str:
    if isinstance(payload, str):
        text = payload
    else:
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_range(value: Any, context: str, *, positive: bool = True) -> tuple[float, float]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in value)
    ):
        raise ConfigError(f"{context} must be a [min, max] pair")
    low, high = float(value[0]), float(value[1])
    if (positive and low <= 0.0) or low > high:
        raise ConfigError(f"{context} must satisfy 0 < min <= max")
    return low, high


def _labels(category: str, color: str) -> str:
    return f"{color.replace('_', ' ')} {category.replace('_', ' ')}"


def _parse_friction(raw: Any, context: str) -> tuple[float, float, float]:
    if not isinstance(raw, list) or len(raw) != 3:
        raise ConfigError(f"{context} must have three friction components")
    values = tuple(float(v) for v in raw)
    if values[0] <= 0.0 or values[0] > 1.5:
        raise ConfigError(f"{context} sliding friction must be in (0, 1.5]")
    return values  # type: ignore[return-value]


def _orientation_for(
    kind: str,
    yaw_rad: float,
) -> tuple[float, float, float, float]:
    yaw_quat = quat_from_yaw(yaw_rad)
    if kind == "capsule":
        # Rotate the local +z capsule axis onto the horizontal plane, then yaw.
        tilt = (math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0)
        return quat_mul_wxyz(yaw_quat, tilt)
    return yaw_quat


def _make_object(
    object_id: str,
    category: str,
    kind: str,
    label: str,
    color_name: str,
    rgba: tuple[float, float, float, float],
    params: dict[str, Any],
    position: tuple[float, float, float],
    yaw_rad: float,
    static: bool,
    density: float,
    friction: tuple[float, float, float],
    solref: tuple[float, float],
    solimp: tuple[float, float, float],
) -> SceneObject:
    return SceneObject(
        object_id=object_id,
        category=category,
        label=label,
        kind=kind,
        color_name=color_name,
        rgba=rgba,
        position_m=position,
        orientation_wxyz=_orientation_for(kind, yaw_rad),
        params=dict(params),
        static=static,
        density_kg_m3=density,
        friction=friction,
        solref=solref,
        solimp=solimp,
    )


class ScenarioGenerator:
    """Deterministic tabletop scene generator backed by NumPy PCG64."""

    def __init__(
        self,
        config_dir: Path | str | None = None,
        camera_name: str | None = None,
    ) -> None:
        self.config_dir = Path(config_dir) if config_dir is not None else default_config_dir()
        self.objects_cfg = load_objects_config(self.config_dir)
        self.camera_cfg: CameraConfig = load_camera_config(self.config_dir, camera_name)
        self.simulation_cfg = load_simulation_config(self.config_dir)
        self._last_attempts: dict[str, int] = {}

    @property
    def last_attempt_counts(self) -> dict[str, int]:
        return dict(self._last_attempts)

    def generate(
        self,
        scenario_name: str,
        seed: int,
        *,
        camera_rate_hz: float | None = None,
        camera_resolution: tuple[int, int] | None = None,
    ) -> Scenario:
        scenario_cfg = load_scenario_config(scenario_name, self.config_dir)
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ConfigError("scenario seed must be an integer")
        seed = int(seed)
        rng = np.random.Generator(np.random.PCG64(seed))
        self._last_attempts = {}
        workspace = scenario_cfg["workspace"]
        x_bounds = (float(workspace["x"][0]), float(workspace["x"][1]))
        y_bounds = (float(workspace["y"][0]), float(workspace["y"][1]))
        table_z = float(workspace["table_z"])
        if not math.isclose(table_z, TABLE_TOP_Z, abs_tol=1e-9):
            raise ConfigError(
                f"scenario {scenario_name} table_z={table_z} does not match table top {TABLE_TOP_Z}"
            )
        self._validate_workspace(scenario_name, x_bounds, y_bounds)
        reachability = workspace.get("reachability", {})
        min_radius = float(reachability.get("min_radius_m", 0.0))
        max_radius = float(reachability.get("max_radius_m", 10.0))
        if min_radius < 0.0 or max_radius <= min_radius:
            raise ConfigError("workspace.reachability radius bounds are invalid")

        defaults = self.objects_cfg["defaults"]
        categories = self.objects_cfg["categories"]
        base_density = float(defaults["density_kg_m3"])
        base_friction = _parse_friction(defaults["friction"], "objects.defaults.friction")
        solref = tuple(float(v) for v in defaults["solref"])
        solimp = tuple(float(v) for v in defaults["solimp"])
        if len(solref) != 2 or len(solimp) != 3:
            raise ConfigError("objects.defaults solref/solimp have invalid lengths")

        occupied: list[tuple[str, float, float, float]] = []  # label, x, y, radius
        fixed_objects: list[SceneObject] = []
        counters: dict[str, int] = {}
        next_index = 0

        def next_id(category: str) -> str:
            nonlocal next_index
            idx = counters.get(category, 0)
            counters[category] = idx + 1
            object_id = f"{category}_{idx}"
            next_index += 1
            return object_id

        def add_fixed_body(entry: dict[str, Any], list_key: str) -> None:
            category = entry.get("category", "obstacle" if list_key == "obstacles" else None)
            if category is None or category not in categories:
                raise ConfigError(f"scenario {scenario_name} {list_key} entry has unknown category")
            cat_cfg = categories[category]
            kind = object_kind(cat_cfg)
            expected = {
                "containers": "open_box",
                "trays": "tray",
                "obstacles": "obstacle",
            }[list_key]
            if kind != expected:
                raise ConfigError(
                    f"scenario {scenario_name} {list_key} category {category!r} has kind {kind!r}, "
                    f"expected {expected!r}"
                )
            override: dict[str, Any] = {}
            if "outer_size_m" in entry:
                if kind in ("obstacle",):
                    override["size_m"] = entry["outer_size_m"]
                else:
                    override["outer_size_m"] = entry["outer_size_m"]
            if "size_m" in entry and kind == "obstacle":
                override["size_m"] = entry["size_m"]
            params = sample_object_parameters(category, cat_cfg, rng, override)
            position_xy = entry.get("position_m")
            if (
                not isinstance(position_xy, list)
                or len(position_xy) != 2
                or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in position_xy)
            ):
                raise ConfigError(f"scenario {scenario_name} {list_key} needs position_m [x, y]")
            px, py = float(position_xy[0]), float(position_xy[1])
            radius = object_footprint_radius(kind, params)
            if not self._circle_inside_workspace(px, py, radius, x_bounds, y_bounds):
                raise ConfigError(
                    f"scenario {scenario_name} fixed {list_key} at ({px}, {py}) with radius "
                    f"{radius:.3f} m does not fit inside workspace {x_bounds}/{y_bounds}"
                )
            clearance = float(scenario_cfg["placement"]["clearance_m"])
            for label, ox, oy, oradius in occupied:
                if math.hypot(px - ox, py - oy) < radius + oradius + clearance:
                    raise ConfigError(
                        f"scenario {scenario_name} fixed {list_key} overlaps {label} at "
                        f"({px:.3f}, {py:.3f})"
                    )
            occupied.append((f"{list_key}[{len(fixed_objects)}]", px, py, radius))
            color_name = entry.get("color")
            if color_name is None:
                palette = cat_cfg.get("color_palette", [])
                if not palette:
                    raise ConfigError(f"category {category!r} has no color palette")
                color_name = str(palette[int(rng.integers(0, len(palette)))])
            rgba = color_rgba(self.objects_cfg, color_name)
            density = float(cat_cfg.get("density_kg_m3", base_density))
            object_id = next_id(category)
            height_offset = object_center_offset_z(kind, params)
            static = kind == "obstacle"
            fixed_objects.append(
                _make_object(
                    object_id,
                    category,
                    kind,
                    _labels(category, color_name),
                    str(color_name),
                    rgba,
                    params,
                    (px, py, table_z + height_offset),
                    0.0,
                    static,
                    density,
                    base_friction,
                    solref,  # type: ignore[arg-type]
                    solimp,  # type: ignore[arg-type]
                )
            )

        for list_key in ("obstacles", "containers", "trays"):
            for entry in scenario_cfg.get(list_key, []):
                if not isinstance(entry, dict):
                    raise ConfigError(
                        f"scenario {scenario_name}.{list_key} entries must be mappings"
                    )
                add_fixed_body(entry, list_key)

        target_regions: list[TargetRegion] = []
        for entry in scenario_cfg.get("target_regions", []):
            if not isinstance(entry, dict):
                raise ConfigError("target_regions entries must be mappings")
            name = str(entry.get("name", f"region_{len(target_regions)}"))
            center = entry.get("center_m")
            size = entry.get("size_m", [0.12, 0.12])
            if not isinstance(center, list) or len(center) != 2:
                raise ConfigError(f"target region {name!r} center_m must be [x, y]")
            if not isinstance(size, list) or len(size) != 2 or min(float(v) for v in size) <= 0:
                raise ConfigError(f"target region {name!r} size_m must be positive [x, y]")
            cx, cy = float(center[0]), float(center[1])
            sx, sy = float(size[0]), float(size[1])
            if not (
                x_bounds[0] <= cx - sx / 2.0
                and cx + sx / 2.0 <= x_bounds[1]
                and y_bounds[0] <= cy - sy / 2.0
                and cy + sy / 2.0 <= y_bounds[1]
            ):
                raise ConfigError(f"target region {name!r} does not fit inside the workspace")
            color_name = str(entry.get("color", "green"))
            target_regions.append(
                TargetRegion(
                    name=name,
                    center_m=(cx, cy, table_z + 0.0006),
                    size_m=(sx, sy),
                    color_name=color_name,
                    rgba=color_rgba(self.objects_cfg, color_name),
                )
            )

        orientation_cfg = scenario_cfg.get("orientation", {})
        yaw_range_deg = orientation_cfg.get("yaw_range_deg", [-180.0, 180.0])
        yaw_low, yaw_high = _validate_range(
            yaw_range_deg, "orientation.yaw_range_deg", positive=False
        )

        clearance = float(scenario_cfg["placement"]["clearance_m"])
        max_attempts = int(scenario_cfg["placement"]["max_attempts"])
        sampled_objects: list[SceneObject] = []
        for entry in scenario_cfg["objects"]:
            if not isinstance(entry, dict):
                raise ConfigError(f"scenario {scenario_name}.objects entries must be mappings")
            category = entry.get("category")
            if category not in categories:
                raise ConfigError(
                    f"scenario {scenario_name} references unknown category {category!r}"
                )
            cat_cfg = categories[category]
            kind = object_kind(cat_cfg)
            if kind in ("open_box", "tray", "obstacle", "visual_region"):
                raise ConfigError(
                    f"category {category!r} ({kind}) must be configured under fixed scene entries"
                )
            count = entry.get("count", 1)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ConfigError("object count must be a non-negative integer")
            colors = entry.get("colors")
            if colors is not None and not isinstance(colors, list):
                raise ConfigError("object colors override must be a list")
            if colors is not None and len(colors) < count:
                raise ConfigError("object colors override has fewer entries than count")
            if "color" in entry and colors is None and count > 1:
                colors = [entry["color"]] * count
            for index in range(count):
                params = sample_object_parameters(category, cat_cfg, rng, entry)
                radius = object_footprint_radius(kind, params)
                placed = False
                last_reason = "no attempts made"
                for attempt in range(max_attempts):
                    px = float(rng.uniform(x_bounds[0], x_bounds[1]))
                    py = float(rng.uniform(y_bounds[0], y_bounds[1]))
                    if not self._circle_inside_workspace(px, py, radius, x_bounds, y_bounds):
                        last_reason = f"object of radius {radius:.3f} m exceeds workspace bounds"
                        continue
                    if not (min_radius <= math.hypot(px, py) <= max_radius):
                        last_reason = "sample outside reachability heuristic radius bounds"
                        continue
                    conflict = None
                    for label, ox, oy, oradius in occupied:
                        if math.hypot(px - ox, py - oy) < radius + oradius + clearance:
                            conflict = label
                            break
                    if conflict is not None:
                        last_reason = f"overlap with {conflict}"
                        continue
                    self._last_attempts[categories_index_key(category, index)] = attempt + 1
                    occupied.append((f"{category}[{index}]", px, py, radius))
                    if colors is not None:
                        color_name = str(colors[index])
                    elif "color" in entry:
                        color_name = str(entry["color"])
                    else:
                        palette = cat_cfg.get("color_palette", [])
                        if not palette:
                            raise ConfigError(f"category {category!r} has no color palette")
                        color_name = str(palette[int(rng.integers(0, len(palette)))])
                    rgba = color_rgba(self.objects_cfg, color_name)
                    density = float(cat_cfg.get("density_kg_m3", base_density))
                    yaw = float(np.deg2rad(rng.uniform(yaw_low, yaw_high)))
                    height_offset = object_center_offset_z(kind, params)
                    sampled_objects.append(
                        _make_object(
                            next_id(category),
                            category,
                            kind,
                            _labels(category, color_name),
                            color_name,
                            rgba,
                            params,
                            (px, py, table_z + height_offset),
                            yaw,
                            False,
                            density,
                            base_friction,
                            solref,  # type: ignore[arg-type]
                            solimp,  # type: ignore[arg-type]
                        )
                    )
                    placed = True
                    break
                if not placed:
                    raise ScenarioGenerationError(
                        f"failed to place {category}[{index}] in scenario {scenario_name!r} after "
                        f"{max_attempts} attempts: {last_reason}; workspace x={x_bounds}, "
                        f"y={y_bounds}, clearance={clearance} m, occupied regions={len(occupied)}"
                    )

        all_objects = tuple(fixed_objects + sampled_objects)
        # Deterministic ordering by object id for stable canonical hashing.
        all_objects = tuple(sorted(all_objects, key=lambda obj: obj.object_id))

        camera_position = self.camera_cfg.position
        camera_target = self.camera_cfg.target
        camera_up = self.camera_cfg.up
        camera_random = scenario_cfg.get("camera", {})
        if bool(camera_random.get("randomize", False)):
            pj = float(camera_random.get("position_jitter_m", 0.0))
            tj = float(camera_random.get("target_jitter_m", 0.0))
            camera_position = tuple(
                float(v + rng.uniform(-pj, pj)) for v in self.camera_cfg.position
            )
            camera_target = tuple(float(v + rng.uniform(-tj, tj)) for v in self.camera_cfg.target)
            camera_position = (camera_position[0], camera_position[1], max(camera_position[2], 0.4))
        lighting_cfg = scenario_cfg.get("lighting", {})
        lighting_scale = 1.0
        if bool(lighting_cfg.get("randomize", False)):
            jitter = float(lighting_cfg.get("intensity_jitter", 0.0))
            lighting_scale = float(1.0 + rng.uniform(-jitter, jitter))
            lighting_scale = max(0.4, lighting_scale)

        cfg_hash = configuration_hash(self.config_dir, scenario_name)
        canonical_without_hash = {
            "schema_version": 1,
            "name": scenario_name,
            "seed": seed,
            "table_top_z": round(table_z, 8),
            "workspace": _canonical_value(workspace),
            "objects": [obj.canonical_dict() for obj in all_objects],
            "target_regions": [region.canonical_dict() for region in target_regions],
            "camera_position_m": [round(float(v), 8) for v in camera_position],
            "camera_target_m": [round(float(v), 8) for v in camera_target],
            "camera_up_m": [round(float(v), 8) for v in camera_up],
            "lighting_intensity_scale": round(float(lighting_scale), 8),
            "config_hash": cfg_hash,
        }
        scenario_hash = compute_canonical_hash(canonical_without_hash)
        return Scenario(
            name=scenario_name,
            seed=seed,
            table_top_z=table_z,
            workspace=dict(workspace),
            objects=all_objects,
            target_regions=tuple(target_regions),
            camera_position_m=camera_position,  # type: ignore[arg-type]
            camera_target_m=camera_target,  # type: ignore[arg-type]
            camera_up_m=camera_up,  # type: ignore[arg-type]
            lighting_intensity_scale=lighting_scale,
            config_hash=cfg_hash,
            scenario_hash=scenario_hash,
        )

    def _validate_workspace(
        self, scenario_name: str, x_bounds: tuple[float, float], y_bounds: tuple[float, float]
    ) -> None:
        if x_bounds[0] < TABLE_X_RANGE[0] or x_bounds[1] > TABLE_X_RANGE[1]:
            raise ConfigError(
                f"scenario {scenario_name} workspace x {x_bounds} exceeds table x bounds "
                f"{TABLE_X_RANGE}"
            )
        if y_bounds[0] < TABLE_Y_RANGE[0] or y_bounds[1] > TABLE_Y_RANGE[1]:
            raise ConfigError(
                f"scenario {scenario_name} workspace y {y_bounds} exceeds table y bounds "
                f"{TABLE_Y_RANGE}"
            )

    @staticmethod
    def _circle_inside_workspace(
        px: float,
        py: float,
        radius: float,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
    ) -> bool:
        return (
            x_bounds[0] + radius <= px <= x_bounds[1] - radius
            and y_bounds[0] + radius <= py <= y_bounds[1] - radius
        )


def categories_index_key(category: str, index: int) -> str:
    return f"{category}[{index}]"


def ground_truth_object_payload(scenario: Scenario) -> list[dict[str, Any]]:
    """Privileged description of scenario objects (evaluation use only)."""
    return [
        {
            "object_id": obj.object_id,
            "label": obj.label,
            "category": obj.category,
            "static": obj.static,
            "initial_pose": {
                "position_m": list(obj.position_m),
                "orientation_wxyz": list(obj.orientation_wxyz),
            },
            "geometry": object_geometry_summary(obj.kind, obj.params),
        }
        for obj in scenario.objects
    ]
