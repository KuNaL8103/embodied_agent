"""Validation helpers for repository YAML configuration and resource profiles.

These checks validate the current configuration contract only. Runtime component
configuration will be extended alongside the corresponding implementation tasks.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

PROFILES = ("cpu_only", "gpu_split", "gpu_full")
HEX_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


class ConfigError(ValueError):
    """Raised when a repository configuration file violates the documented contract."""


def load_yaml(path: Path | str) -> dict[str, Any]:
    """Load a YAML mapping from disk with actionable error messages."""
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"configuration file not found: {config_path}")
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"top-level YAML mapping expected in {config_path}")
    return data


def _require_keys(mapping: Any, keys: tuple[str, ...], context: str) -> None:
    if not isinstance(mapping, dict):
        raise ConfigError(f"{context} must be a mapping")
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ConfigError(f"{context} is missing required keys: {', '.join(missing)}")


def validate_robot_config(config: dict[str, Any]) -> None:
    _require_keys(
        config,
        ("robot", "spatial_convention"),
        "robot config",
    )
    robot = config["robot"]
    _require_keys(
        robot,
        (
            "name",
            "source",
            "menagerie_commit",
            "model_path",
            "base_frame",
            "tcp_frame",
            "joint_names",
            "gripper_joints",
            "actuator_names",
            "gripper_actuator",
            "home_keyframe",
            "license",
        ),
        "robot section",
    )
    if robot["name"] != "franka_emika_panda":
        raise ConfigError("robot.name must be franka_emika_panda")
    if robot["source"] != "mujoco_menagerie":
        raise ConfigError("robot.source must be mujoco_menagerie")
    if not HEX_REVISION_RE.match(str(robot["menagerie_commit"])):
        raise ConfigError("robot.menagerie_commit must be a 40-character commit SHA")
    if len(robot["joint_names"]) != 7:
        raise ConfigError("robot.joint_names must list seven arm joints")
    if len(robot["gripper_joints"]) != 2:
        raise ConfigError("robot.gripper_joints must list two finger joints")
    if len(robot["actuator_names"]) != 8:
        raise ConfigError("robot.actuator_names must list eight actuators")
    if robot["gripper_actuator"] not in robot["actuator_names"]:
        raise ConfigError("robot.gripper_actuator must be present in robot.actuator_names")
    if robot["license"] != "Apache-2.0":
        raise ConfigError("Franka Menagerie model license must be Apache-2.0")

    spatial = config["spatial_convention"]
    expected = {
        "decision_id": "D9",
        "positive_x": "forward_away_from_robot",
        "positive_y": "left",
        "positive_z": "up",
        "left_relation": "positive_y",
        "right_relation": "negative_y",
        "in_front_of": "closer_to_robot",
        "behind": "farther_from_robot",
    }
    for key, value in expected.items():
        if spatial.get(key) != value:
            raise ConfigError(f"spatial_convention.{key} must be {value!r}")


def validate_simulation_config(config: dict[str, Any]) -> None:
    _require_keys(
        config,
        ("simulation", "perception_triggering"),
        "simulation config",
    )
    sim = config["simulation"]
    _require_keys(
        sim,
        (
            "backend",
            "robot",
            "model_path",
            "timestep_s",
            "use_sim_time",
            "single_actuator_owner",
            "clock",
            "joint_states",
            "camera",
        ),
        "simulation section",
    )
    if sim["backend"] != "mujoco":
        raise ConfigError("simulation.backend must be mujoco")
    if sim["use_sim_time"] is not True:
        raise ConfigError("simulation.use_sim_time must be true (decision D2)")
    if sim["single_actuator_owner"] != "sim_node":
        raise ConfigError("simulation.single_actuator_owner must be sim_node (decision D1)")
    if sim["clock"].get("topic") != "/clock":
        raise ConfigError("simulation.clock.topic must be /clock")
    if sim["joint_states"].get("topic") != "/joint_states":
        raise ConfigError("simulation.joint_states.topic must be /joint_states")
    if not isinstance(sim["timestep_s"], (int, float)) or sim["timestep_s"] <= 0:
        raise ConfigError("simulation.timestep_s must be a positive number")
    camera = sim["camera"]
    _require_keys(
        camera,
        (
            "color_topic",
            "depth_topic",
            "color_encoding",
            "depth_encoding",
            "depth_units",
            "depth_aligned_with_color",
        ),
        "simulation.camera section",
    )
    if camera["color_encoding"] != "rgb8":
        raise ConfigError("simulation.camera.color_encoding must be rgb8")
    if camera["depth_encoding"] != "32FC1" or camera["depth_units"] != "meters":
        raise ConfigError("depth must use 32FC1 encoding in meters (decision D10)")
    if camera["depth_aligned_with_color"] is not True:
        raise ConfigError("simulation.camera.depth_aligned_with_color must be true")

    trigger = config["perception_triggering"]
    if trigger.get("continuous_inference") is not False:
        raise ConfigError("perception_triggering.continuous_inference must be false (decision D3)")
    if not isinstance(trigger.get("triggers"), list) or not trigger["triggers"]:
        raise ConfigError("perception_triggering.triggers must be a non-empty list")
    rendering = sim.get("rendering", {})
    if not isinstance(rendering, dict):
        raise ConfigError("simulation.rendering must be a mapping")
    if str(rendering.get("backend", "process")).strip().lower() != "process":
        raise ConfigError(
            "simulation.rendering.backend must be 'process' for validated headless CPU rendering"
        )
    if rendering.get("latest_frame_only", True) is not True:
        raise ConfigError("simulation.rendering.latest_frame_only must be true")
    for key in ("startup_timeout_s", "shutdown_timeout_s"):
        if key in rendering:
            value = rendering[key]
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                raise ConfigError(f"simulation.rendering.{key} must be a positive number")


def validate_perception_config(config: dict[str, Any]) -> None:
    _require_keys(
        config,
        ("perception",),
        "perception config",
    )
    perception = config["perception"]
    _require_keys(
        perception,
        ("event_driven", "stages", "detection", "segmentation", "rgbd"),
        "perception section",
    )
    if perception["event_driven"] is not True:
        raise ConfigError("perception.event_driven must be true (decision D3)")
    for stage in ("inventory_pass", "targeted_detection"):
        if stage not in perception["stages"]:
            raise ConfigError(f"perception.stages must include {stage!r}")
    for section, backend in (
        ("detection", "transformers_grounding_dino"),
        ("segmentation", "transformers_sam2"),
    ):
        block = perception[section]
        _require_keys(
            block, ("backend", "model_id", "revision", "cache_subdir"), f"perception.{section}"
        )
        if block["backend"] != backend:
            raise ConfigError(f"perception.{section}.backend must be {backend}")
        if not HEX_REVISION_RE.match(str(block["revision"])):
            raise ConfigError(f"perception.{section}.revision must be a 40-character commit SHA")
    if perception["detection"]["model_id"] != "IDEA-Research/grounding-dino-tiny":
        raise ConfigError("detection model_id must be IDEA-Research/grounding-dino-tiny")
    if perception["segmentation"]["model_id"] != "facebook/sam2.1-hiera-tiny":
        raise ConfigError("segmentation model_id must be facebook/sam2.1-hiera-tiny")
    rgbd = perception["rgbd"]
    _require_keys(
        rgbd, ("depth_encoding", "depth_units", "depth_aligned_with_color"), "perception.rgbd"
    )
    if rgbd["depth_encoding"] != "32FC1" or rgbd["depth_units"] != "meters":
        raise ConfigError("perception.rgbd must use 32FC1 depth in meters")
    if rgbd["depth_aligned_with_color"] is not True:
        raise ConfigError("perception.rgbd.depth_aligned_with_color must be true")


def validate_profile(config: dict[str, Any], expected_profile: str | None = None) -> None:
    _require_keys(
        config,
        (
            "profile",
            "description",
            "torch_device",
            "allow_gpu",
            "max_gpu_models_resident",
            "sequential_model_residency",
            "release_models_after_inference",
            "requires_measured_capacity",
            "resource_safety",
            "llm",
        ),
        "resource profile",
    )
    name = config["profile"]
    if name not in PROFILES:
        raise ConfigError(f"unknown resource profile: {name!r}")
    if expected_profile is not None and name != expected_profile:
        raise ConfigError(f"profile name {name!r} does not match filename {expected_profile!r}")
    if not isinstance(config["description"], str) or not config["description"].strip():
        raise ConfigError("profile.description must be a non-empty string")
    torch_device = config["torch_device"]
    if torch_device not in {"cpu", "cuda"}:
        raise ConfigError("profile.torch_device must be 'cpu' or 'cuda'")
    max_models = config["max_gpu_models_resident"]
    if not isinstance(max_models, int) or max_models < 0:
        raise ConfigError("profile.max_gpu_models_resident must be a non-negative integer")
    allow_gpu = config["allow_gpu"]
    if not isinstance(allow_gpu, bool):
        raise ConfigError("profile.allow_gpu must be a boolean")
    for bool_key in (
        "allow_gpu",
        "sequential_model_residency",
        "release_models_after_inference",
        "requires_measured_capacity",
    ):
        if not isinstance(config[bool_key], bool):
            raise ConfigError(f"profile.{bool_key} must be a boolean")
    if allow_gpu != (torch_device == "cuda"):
        raise ConfigError("profile.allow_gpu and torch_device are inconsistent")
    if not allow_gpu and max_models != 0:
        raise ConfigError("CPU-only profile must set max_gpu_models_resident to 0")

    if name == "cpu_only":
        if config["torch_device"] != "cpu" or max_models != 0:
            raise ConfigError("cpu_only profile must use CPU with zero resident GPU models")
    elif name == "gpu_split":
        if not config["sequential_model_residency"]:
            raise ConfigError("gpu_split profile must enable sequential_model_residency")
        if not config["release_models_after_inference"]:
            raise ConfigError("gpu_split profile must release models after inference")
        if max_models != 1:
            raise ConfigError("gpu_split profile must allow at most one resident GPU model")
    elif name == "gpu_full":
        if not config["requires_measured_capacity"]:
            raise ConfigError("gpu_full profile requires measured hardware capacity")
        if max_models < 2:
            raise ConfigError(
                "gpu_full profile requires capacity for multiple resident GPU models (>= 2)"
            )

    safety = config["resource_safety"]
    _require_keys(
        safety,
        (
            "monitor_ram",
            "monitor_gpu_memory",
            "monitor_gpu_temperature",
            "gpu_temperature_limit_c",
            "abort_on_thermal_limit",
            "explicit_command_timeouts",
        ),
        "resource_safety",
    )
    if safety["monitor_ram"] is not True:
        raise ConfigError("resource_safety.monitor_ram must be true")
    if safety["explicit_command_timeouts"] is not True:
        raise ConfigError("resource_safety.explicit_command_timeouts must be true")
    if allow_gpu:
        if not safety["monitor_gpu_memory"] or not safety["monitor_gpu_temperature"]:
            raise ConfigError("GPU profiles must enable GPU memory and temperature monitoring")
        limit = safety["gpu_temperature_limit_c"]
        if not isinstance(limit, (int, float)) or limit <= 0:
            raise ConfigError("GPU profiles require a positive gpu_temperature_limit_c")

    llm = config["llm"]
    _require_keys(
        llm,
        ("backend", "model_family", "preferred_model_tag", "num_gpu", "think"),
        "llm",
    )
    if llm["backend"] != "ollama":
        raise ConfigError("llm.backend must be ollama")
    if llm["model_family"] != "qwen3":
        raise ConfigError("llm.model_family must be qwen3")
    if not isinstance(llm["num_gpu"], int) or llm["num_gpu"] < 0:
        raise ConfigError("llm.num_gpu must be a non-negative integer")
    if name == "cpu_only" and llm["num_gpu"] != 0:
        raise ConfigError("cpu_only profile requires llm.num_gpu == 0")
    if llm["think"] is not False:
        raise ConfigError("llm.think must be false to disable unnecessary thinking output")


def validate_scene_config(config: dict[str, Any]) -> None:
    _require_keys(config, ("scene_understanding",), "scene config")
    block = config["scene_understanding"]
    _require_keys(
        block,
        (
            "schema_version",
            "coordinate_frames",
            "observation_freshness",
            "rgbd",
            "point_cloud",
            "table_plane",
            "geometry",
            "semantic_consistency",
            "obstacle_discovery",
            "tracking",
            "spatial_reasoning",
            "collision_conversion",
            "perception_interface",
            "outputs",
            "node",
        ),
        "scene_understanding",
    )
    if block["schema_version"] != 1:
        raise ConfigError("scene_understanding.schema_version must be 1")
    convention = block["coordinate_frames"].get("spatial_convention", {})
    expected = {
        "positive_x": "forward_away_from_robot",
        "positive_y": "left",
        "positive_z": "up",
        "left_of": "positive_y",
        "right_of": "negative_y",
        "in_front_of": "closer_to_robot",
        "behind": "farther_from_robot",
    }
    for key, value in expected.items():
        if convention.get(key) != value:
            raise ConfigError(
                f"scene_understanding coordinate_frames.spatial_convention.{key} must be {value!r}"
            )
    rgbd = block["rgbd"]
    if rgbd.get("depth_encoding") != "32FC1" or rgbd.get("depth_units") != "meters":
        raise ConfigError("scene_understanding.rgbd must use 32FC1 depth in meters")
    if rgbd.get("depth_aligned_with_color") is not True:
        raise ConfigError("scene_understanding.rgbd.depth_aligned_with_color must be true")
    prior = block["table_plane"]["static_table_prior"]
    _require_keys(
        prior,
        ("center_m", "half_extents_m", "top_surface_z_m", "normal_world", "prior_source"),
        "scene_understanding.table_plane.static_table_prior",
    )
    if prior["prior_source"] != "static_config":
        raise ConfigError("table plane static prior must be labeled static_config")
    if block["tracking"]["confirm_hits"] < 1:
        raise ConfigError("scene_understanding.tracking.confirm_hits must be >= 1")
    if block["spatial_reasoning"]["lateral_separation_min_m"] <= 0:
        raise ConfigError("scene spatial separation thresholds must be positive")
    if block["collision_conversion"]["collision_frame_id"] not in (
        "world",
        "panda_link0",
        "robot_base",
    ):
        raise ConfigError("unsupported scene collision_conversion.collision_frame_id")


def validate_planning_config(config: dict[str, Any]) -> None:
    _require_keys(config, ("task_planning",), "planning config")
    block = config["task_planning"]
    _require_keys(
        block,
        ("schema_version", "files", "prompt", "llm", "planning", "node"),
        "task_planning",
    )
    if block["schema_version"] != 1:
        raise ConfigError("task_planning.schema_version must be 1")
    llm = block["llm"]
    if not isinstance(llm, dict):
        raise ConfigError("task_planning.llm must be a mapping")
    _require_keys(
        llm,
        ("backend", "endpoint", "model", "expected_digest", "think", "num_ctx", "num_predict"),
        "task_planning.llm",
    )
    if llm["backend"] != "ollama":
        raise ConfigError("task_planning.llm.backend must be ollama")
    if llm["think"] is not False:
        raise ConfigError("task_planning.llm.think must be false")
    endpoint = str(llm.get("endpoint", ""))
    if not endpoint.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")):
        raise ConfigError("task_planning.llm.endpoint must be a local loopback endpoint")
    if not str(llm.get("model", "")).strip():
        raise ConfigError("task_planning.llm.model must be non-empty")
    plan = block["planning"]
    if not isinstance(plan, dict):
        raise ConfigError("task_planning.planning must be a mapping")
    attempts = plan.get("max_repair_attempts")
    if isinstance(attempts, bool) or not isinstance(attempts, int) or not 0 <= attempts <= 2:
        raise ConfigError("task_planning.planning.max_repair_attempts must be in [0, 2]")
    steps = plan.get("max_plan_steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ConfigError("task_planning.planning.max_plan_steps must be >= 1")
    prompt = block["prompt"]
    if not isinstance(prompt, dict) or not str(prompt.get("version", "")).strip():
        raise ConfigError("task_planning.prompt.version must be non-empty")
    node = block["node"]
    if not isinstance(node, dict) or not str(node.get("action_name", "")).strip():
        raise ConfigError("task_planning.node.action_name must be non-empty")


def validate_executive_config(config: dict[str, Any]) -> None:
    _require_keys(config, ("executive",), "executive config")
    block = config["executive"]
    _require_keys(
        block,
        (
            "schema_version",
            "files",
            "interfaces",
            "options",
            "budgets",
            "ablations",
            "recovery",
            "termination",
            "verification",
            "tracing",
            "node",
        ),
        "executive",
    )
    if block["schema_version"] != 1:
        raise ConfigError("executive.schema_version must be 1")
    ablations = block["ablations"]
    _require_keys(
        ablations,
        ("recovery_enabled", "closed_loop_verification", "validator_enabled"),
        "executive.ablations",
    )
    if ablations["validator_enabled"] is not True:
        raise ConfigError("executive.ablations.validator_enabled=false is reserved and unsupported")
    budgets = block["budgets"]
    _require_keys(
        budgets,
        (
            "task_wall_timeout_s",
            "task_sim_time_limit_s",
            "max_executed_steps",
            "max_retries_per_step",
            "max_grasp_alternatives",
            "max_scene_refresh_requests",
            "max_motion_replans",
            "max_symbolic_replans",
            "max_total_recovery_actions",
            "action_cancel_timeout_s",
            "planning_timeout_s",
            "scene_refresh_timeout_s",
            "goal_verification_timeout_s",
            "tick_period_s",
            "max_bt_ticks",
            "retry_backoff_s",
        ),
        "executive.budgets",
    )
    if (
        float(budgets["task_wall_timeout_s"]) <= 0.0
        or float(budgets["action_cancel_timeout_s"]) <= 0
    ):
        raise ConfigError("executive budget timeouts must be positive")
    recovery = block["recovery"]
    _require_keys(recovery, ("fatal_outcomes", "default_chain", "chains"), "executive.recovery")
    if not isinstance(recovery["chains"], dict) or not recovery["chains"]:
        raise ConfigError("executive.recovery.chains must be a non-empty mapping")
    options = block["options"]
    allowed = options.get("allowed_resource_profiles")
    if not isinstance(allowed, list) or not allowed:
        raise ConfigError("executive.options.allowed_resource_profiles must be a non-empty list")
    if options.get("default_resource_profile") not in allowed:
        raise ConfigError("executive.options.default_resource_profile must be allowed")


def validate_all_configs(config_dir: Path | str) -> dict[str, str]:
    """Validate all repository configs and profiles; return a summary mapping."""
    root = Path(config_dir)
    summary: dict[str, str] = {}
    validate_robot_config(load_yaml(root / "robot.yaml"))
    summary["robot.yaml"] = "valid"
    validate_simulation_config(load_yaml(root / "simulation.yaml"))
    summary["simulation.yaml"] = "valid"
    validate_perception_config(load_yaml(root / "perception.yaml"))
    summary["perception.yaml"] = "valid"
    validate_scene_config(load_yaml(root / "scene.yaml"))
    summary["scene.yaml"] = "valid"
    validate_planning_config(load_yaml(root / "planning.yaml"))
    summary["planning.yaml"] = "valid"
    validate_executive_config(load_yaml(root / "executive.yaml"))
    summary["executive.yaml"] = "valid"
    profiles_dir = root / "profiles"
    for profile_name in PROFILES:
        path = profiles_dir / f"{profile_name}.yaml"
        validate_profile(load_yaml(path), expected_profile=profile_name)
        summary[f"profiles/{profile_name}.yaml"] = "valid"
    validate_cameras_config(load_yaml(root / "cameras.yaml"))
    summary["cameras.yaml"] = "valid"
    validate_objects_config(load_yaml(root / "objects.yaml"))
    summary["objects.yaml"] = "valid"
    validate_validation_config(load_yaml(root / "validation.yaml"))
    summary["validation.yaml"] = "valid"
    scenarios_dir = root / "scenarios"
    for path in sorted(scenarios_dir.glob("*.yaml")):
        validate_scenario_file(load_yaml(path), expected_name=path.stem)
        summary[f"scenarios/{path.name}"] = "valid"
    return summary


def validate_cameras_config(config: dict[str, Any]) -> None:
    _require_keys(config, ("cameras",), "cameras config")
    cameras = config["cameras"]
    if not isinstance(cameras, dict):
        raise ConfigError("cameras must be a mapping")
    default_camera = config.get("default_camera") or cameras.get("default_camera")
    if default_camera not in cameras or not isinstance(cameras[default_camera], dict):
        raise ConfigError("cameras.default_camera must reference a camera profile")
    for name, camera in cameras.items():
        if not isinstance(camera, dict):
            continue
        _require_keys(
            camera,
            (
                "camera_name",
                "frame_id",
                "optical_frame_id",
                "position_m",
                "target_m",
                "fovy_deg",
                "resolution",
                "near_m",
                "far_m",
                "max_range_m",
                "rate_hz",
                "depth",
            ),
            f"cameras.{name}",
        )
        resolution = camera["resolution"]
        if not isinstance(resolution, list) or len(resolution) != 2 or min(resolution) <= 0:
            raise ConfigError(f"cameras.{name}.resolution must be positive [width, height]")
        if not 1.0 <= float(camera["fovy_deg"]) < 179.0:
            raise ConfigError(f"cameras.{name}.fovy_deg is out of range")
        if float(camera["near_m"]) <= 0 or float(camera["near_m"]) >= float(camera["far_m"]):
            raise ConfigError(f"cameras.{name} near/far clipping is invalid")
        if float(camera["rate_hz"]) < 0.0:
            raise ConfigError(f"cameras.{name}.rate_hz must be non-negative")
        depth = camera["depth"]
        _require_keys(depth, ("noise_std_m", "dropout_probability"), f"cameras.{name}.depth")
        if float(depth["noise_std_m"]) < 0.0 or not (
            0.0 <= float(depth["dropout_probability"]) <= 1.0
        ):
            raise ConfigError(f"cameras.{name}.depth noise/dropout values are invalid")


def validate_objects_config(config: dict[str, Any]) -> None:
    _require_keys(config, ("colors", "categories", "defaults"), "objects config")
    colors = config["colors"]
    if not isinstance(colors, dict) or not colors:
        raise ConfigError("objects.colors must be a non-empty mapping")
    for name, rgba in colors.items():
        if not isinstance(rgba, list) or len(rgba) != 4:
            raise ConfigError(f"objects.colors.{name} must be RGBA")
        if any(not 0.0 <= float(v) <= 1.0 for v in rgba):
            raise ConfigError(f"objects.colors.{name} values must be in [0, 1]")
    categories = config["categories"]
    if not isinstance(categories, dict) or not categories:
        raise ConfigError("objects.categories must be a non-empty mapping")
    supported_kinds = {
        "box",
        "cylinder",
        "sphere",
        "capsule",
        "hollow_cup",
        "composite",
        "open_box",
        "tray",
        "obstacle",
        "visual_region",
    }
    for name, category in categories.items():
        if not isinstance(category, dict) or category.get("kind") not in supported_kinds:
            raise ConfigError(f"objects.categories.{name} has unsupported kind")
        palette = category.get("color_palette", [])
        if not palette or any(color not in colors for color in palette):
            raise ConfigError(f"objects.categories.{name}.color_palette references unknown color")
        if float(category.get("density_kg_m3", 500.0)) <= 0.0:
            raise ConfigError(f"objects.categories.{name}.density_kg_m3 must be positive")
    defaults = config["defaults"]
    _require_keys(defaults, ("density_kg_m3", "friction", "solref", "solimp"), "objects.defaults")
    friction = defaults["friction"]
    if not isinstance(friction, list) or len(friction) != 3 or float(friction[0]) <= 0.0:
        raise ConfigError("objects.defaults.friction must be three positive components")
    if float(friction[0]) > 1.5:
        raise ConfigError("objects.defaults.friction is unrealistically high")


def validate_validation_config(config: dict[str, Any]) -> None:
    _require_keys(config, ("contact_physics_fixture",), "validation config")
    block = config["contact_physics_fixture"]
    _require_keys(
        block,
        (
            "approach_clearance_m",
            "grasp_depth_below_top_m",
            "lift_height_m",
            "hold_duration_s",
            "min_actual_lift_m",
            "max_relative_displacement_m",
            "min_contact_force_sum_n",
            "pre_grasp_duration_s",
            "approach_duration_s",
            "lift_duration_s",
            "home_settle_s",
        ),
        "validation.contact_physics_fixture",
    )
    for key in (
        "approach_clearance_m",
        "grasp_depth_below_top_m",
        "lift_height_m",
        "hold_duration_s",
        "min_actual_lift_m",
        "max_relative_displacement_m",
        "min_contact_force_sum_n",
        "pre_grasp_duration_s",
        "approach_duration_s",
        "lift_duration_s",
    ):
        if float(block[key]) <= 0.0:
            raise ConfigError(f"validation.contact_physics_fixture.{key} must be positive")
    if float(block["min_actual_lift_m"]) > float(block["lift_height_m"]):
        raise ConfigError("minimum actual lift cannot exceed commanded lift height")
    if float(block["home_settle_s"]) < 0.0:
        raise ConfigError("home_settle_s must be non-negative")


def validate_scenario_file(config: dict[str, Any], expected_name: str | None = None) -> None:
    _require_keys(config, ("name", "workspace", "objects", "placement"), "scenario config")
    if expected_name is not None and config["name"] != expected_name:
        raise ConfigError(f"scenario name {config['name']!r} does not match {expected_name!r}")
    workspace = config["workspace"]
    _require_keys(workspace, ("x", "y", "table_z"), f"scenario {config['name']}.workspace")
    for axis in ("x", "y"):
        bounds = workspace[axis]
        if not isinstance(bounds, list) or len(bounds) != 2 or bounds[0] >= bounds[1]:
            raise ConfigError(f"scenario {config['name']} workspace.{axis} must be [min, max]")
    if not isinstance(config["objects"], list):
        raise ConfigError(f"scenario {config['name']}.objects must be a list")
    placement = config["placement"]
    _require_keys(
        placement, ("max_attempts", "clearance_m"), f"scenario {config['name']}.placement"
    )
    if int(placement["max_attempts"]) <= 0 or float(placement["clearance_m"]) < 0.0:
        raise ConfigError(f"scenario {config['name']} placement parameters are invalid")
