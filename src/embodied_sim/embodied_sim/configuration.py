"""Loading and validation of simulation, robot, object, camera, and scenario configuration."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when simulation configuration violates the documented schema."""


@dataclass(frozen=True)
class RobotConfig:
    name: str
    source: str
    menagerie_commit: str
    model_path: Path
    base_frame: str
    tcp_frame: str
    mjcf_joint_names: tuple[str, ...]
    ros_joint_names: tuple[str, ...]
    mjcf_gripper_joints: tuple[str, ...]
    ros_gripper_joints: tuple[str, ...]
    arm_actuators: tuple[str, ...]
    gripper_actuator: str
    gripper_tendon: str
    home_keyframe: str
    home_arm_qpos: tuple[float, ...]
    home_gripper_qpos: tuple[float, float]
    tcp_offset_in_hand: tuple[float, float, float]
    body_frame_map: dict[str, str]
    joint_position_limits: tuple[tuple[float, float], ...]
    joint_velocity_limits: tuple[float, ...]
    joint_acceleration_limits: tuple[float, ...]
    joint_effort_limits: tuple[float, ...]
    gripper_min_width: float
    gripper_max_width: float
    gripper_closed_pad_gap: float
    gripper_ctrl_range: tuple[float, float]
    gripper_max_tendon_force: float
    gripper_position_tolerance: float
    gripper_stall_velocity: float
    gripper_stall_window: float
    gripper_default_timeout: float
    gripper_default_max_effort: float
    control_period_s: float
    outer_position_gain: float
    outer_integral_gain: float
    outer_integral_limit: float
    outer_correction_limit: float
    default_path_tolerance: float
    default_goal_tolerance: float
    goal_time_tolerance_s: float
    max_execution_timeout_s: float
    start_tolerance: float
    feedback_publish_period_s: float


@dataclass(frozen=True)
class SimulationConfig:
    use_sim_time: bool
    timestep_s: float
    control_period_s: float
    default_rtf: float
    default_scenario: str
    default_seed: int
    eval_mode_default: bool
    clock_topic: str
    joint_states_topic: str
    camera_name: str
    color_topic: str
    depth_topic: str
    color_info_topic: str
    depth_info_topic: str
    color_encoding: str
    depth_encoding: str
    depth_units: str
    camera_rate_hz: float
    camera_queued_frames: int
    diagnostics_topic: str
    diagnostics_rate_hz: float
    safety_status_topic: str
    safety_status_rate_hz: float
    arm_action_name: str
    gripper_action_name: str
    reset_scenario_service: str
    trigger_estop_service: str
    reset_safety_service: str
    get_ground_truth_service: str
    inject_fault_service: str
    preserve_monotonic_clock: bool
    rendering_worker: bool
    renderer_backend: str
    renderer_startup_timeout_s: float
    renderer_shutdown_timeout_s: float
    world_frame: str
    table_frame: str
    camera_frame: str
    camera_optical_frame: str
    debug_image_topic: str


@dataclass(frozen=True)
class CameraConfig:
    name: str
    camera_name: str
    frame_id: str
    optical_frame_id: str
    parent_frame: str
    position: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float]
    fovy_deg: float
    width: int
    height: int
    near_m: float
    far_m: float
    max_range_m: float
    rate_hz: float
    depth_noise_std_m: float
    depth_dropout_probability: float
    depth_seed_offset: int


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository/config root when running from a source checkout."""
    if start is not None:
        candidate = Path(start).resolve()
        if (candidate / "config").is_dir():
            return candidate
        for parent in candidate.parents:
            if (parent / "config").is_dir():
                return parent
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "config").is_dir():
            return parent
    raise ConfigError("could not locate repository config/ directory")


def default_config_dir() -> Path:
    import os

    env_root = os.environ.get("EMBODIED_AGENT_ROOT")
    candidates: list[Path] = []
    if env_root:
        candidates.append(Path(env_root) / "config")
    candidates.append(find_project_root() / "config")
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / "config")
        candidates.append(parent / "share" / "embodied_sim" / "config")
    for candidate in candidates:
        if (candidate / "robot.yaml").is_file():
            return candidate.resolve()
    raise ConfigError(
        "could not locate configuration directory; set EMBODIED_AGENT_ROOT or install package data"
    )


def load_yaml_mapping(path: Path | str) -> dict[str, Any]:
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


def _finite_number(value: Any, context: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{context} must be a finite number")
    number = float(value)
    if positive and number <= 0.0:
        raise ConfigError(f"{context} must be positive")
    return number


def _resolve_model_path(config_dir: Path, raw_path: str) -> Path:
    import os

    path = Path(raw_path)
    if path.is_absolute():
        return path
    candidates: list[Path] = []
    env_root = os.environ.get("EMBODIED_AGENT_ROOT")
    if env_root:
        candidates.append(Path(env_root) / path)
    candidates.append(config_dir.parent / path)
    try:
        candidates.append(find_project_root() / path)
    except ConfigError:
        pass
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return config_dir.parent / path


def load_robot_config(config_dir: Path | str | None = None) -> RobotConfig:
    cfg_dir = Path(config_dir) if config_dir is not None else default_config_dir()
    data = load_yaml_mapping(cfg_dir / "robot.yaml")
    _require_keys(data, ("robot", "spatial_convention"), "robot config")
    robot = data["robot"]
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
            "ros_joint_names",
            "gripper_joints",
            "ros_gripper_joints",
            "actuator_names",
            "arm_actuators",
            "gripper_actuator",
            "home_keyframe",
            "home_qpos_arm_rad",
            "home_qpos_gripper_m",
            "tcp_offset_in_hand_m",
            "body_frame_map",
            "physical_limits",
            "gripper",
            "controller",
        ),
        "robot section",
    )
    if robot["name"] != "franka_emika_panda":
        raise ConfigError("robot.name must be franka_emika_panda")
    if robot["source"] != "mujoco_menagerie":
        raise ConfigError("robot.source must be mujoco_menagerie")
    if robot["license"] != "Apache-2.0":
        raise ConfigError("Franka Menagerie model license must be Apache-2.0")
    if len(robot["menagerie_commit"]) != 40:
        raise ConfigError("robot.menagerie_commit must be a 40-character commit SHA")
    for key in ("joint_names", "ros_joint_names", "arm_actuators"):
        if len(robot[key]) != 7:
            raise ConfigError(f"robot.{key} must list seven entries")
    if len(set(robot["ros_joint_names"])) != 7:
        raise ConfigError("robot.ros_joint_names must be unique")
    if len(robot["gripper_joints"]) != 2 or len(robot["ros_gripper_joints"]) != 2:
        raise ConfigError("gripper joint lists must contain two entries")
    if len(robot["actuator_names"]) != 8:
        raise ConfigError("robot.actuator_names must list eight actuators")
    if robot["gripper_actuator"] not in robot["actuator_names"]:
        raise ConfigError("robot.gripper_actuator must be present in robot.actuator_names")
    if list(robot["actuator_names"])[:7] != list(robot["arm_actuators"]):
        raise ConfigError("robot.arm_actuators must match the first seven actuator names")
    spatial = data["spatial_convention"]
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
    limits = robot["physical_limits"]
    _require_keys(
        limits,
        (
            "joint_position_limits_rad",
            "joint_velocity_limits_rad_s",
            "joint_acceleration_limits_rad_s2",
            "joint_effort_limits_nm",
        ),
        "robot.physical_limits",
    )
    for key in (
        "joint_position_limits_rad",
        "joint_velocity_limits_rad_s",
        "joint_acceleration_limits_rad_s2",
        "joint_effort_limits_nm",
    ):
        if len(limits[key]) != 7:
            raise ConfigError(f"robot.physical_limits.{key} must have seven entries")
    for index, bounds in enumerate(limits["joint_position_limits_rad"]):
        if not isinstance(bounds, list) or len(bounds) != 2 or bounds[0] >= bounds[1]:
            raise ConfigError(f"invalid position limits for joint index {index}")
    gripper = robot["gripper"]
    _require_keys(
        gripper,
        (
            "min_width_m",
            "max_width_m",
            "closed_pad_gap_m",
            "actuator_ctrl_range",
            "max_tendon_force_n",
            "position_tolerance_m",
            "stall_velocity_m_s",
            "stall_window_s",
            "default_timeout_s",
            "default_max_effort_n",
        ),
        "robot.gripper",
    )
    if gripper["min_width_m"] >= gripper["max_width_m"]:
        raise ConfigError("gripper min width must be smaller than max width")
    controller = robot["controller"]
    _require_keys(
        controller,
        (
            "control_period_s",
            "outer_position_gain",
            "outer_integral_gain",
            "outer_integral_limit_rad",
            "outer_correction_limit_rad",
            "default_path_tolerance_rad",
            "default_goal_tolerance_rad",
            "goal_time_tolerance_s",
            "max_execution_timeout_s",
            "start_tolerance_rad",
            "feedback_publish_period_s",
        ),
        "robot.controller",
    )
    control_period = _finite_number(
        controller["control_period_s"], "control_period_s", positive=True
    )
    timestep = 0.002  # validated in simulation config loader separately
    if abs(round(control_period / timestep) - control_period / timestep) > 1e-6:
        raise ConfigError("controller.control_period_s must be an integer multiple of timestep_s")
    tcp_offset = robot["tcp_offset_in_hand_m"]
    if not isinstance(tcp_offset, list) or len(tcp_offset) != 3:
        raise ConfigError("robot.tcp_offset_in_hand_m must have three entries")
    body_map = robot["body_frame_map"]
    _require_keys(
        body_map,
        (
            "link0",
            "link1",
            "link2",
            "link3",
            "link4",
            "link5",
            "link6",
            "link7",
            "hand",
            "left_finger",
            "right_finger",
        ),
        "robot.body_frame_map",
    )
    return RobotConfig(
        name=robot["name"],
        source=robot["source"],
        menagerie_commit=robot["menagerie_commit"],
        model_path=_resolve_model_path(cfg_dir, robot["model_path"]),
        base_frame=robot["base_frame"],
        tcp_frame=robot["tcp_frame"],
        mjcf_joint_names=tuple(robot["joint_names"]),
        ros_joint_names=tuple(robot["ros_joint_names"]),
        mjcf_gripper_joints=tuple(robot["gripper_joints"]),
        ros_gripper_joints=tuple(robot["ros_gripper_joints"]),
        arm_actuators=tuple(robot["arm_actuators"]),
        gripper_actuator=robot["gripper_actuator"],
        gripper_tendon=robot.get("gripper_tendon", "split"),
        home_keyframe=robot["home_keyframe"],
        home_arm_qpos=tuple(float(v) for v in robot["home_qpos_arm_rad"]),
        home_gripper_qpos=(
            float(robot["home_qpos_gripper_m"][0]),
            float(robot["home_qpos_gripper_m"][1]),
        ),
        tcp_offset_in_hand=tuple(float(v) for v in tcp_offset),  # type: ignore[arg-type]
        body_frame_map={str(k): str(v) for k, v in body_map.items()},
        joint_position_limits=tuple(
            (float(pair[0]), float(pair[1])) for pair in limits["joint_position_limits_rad"]
        ),
        joint_velocity_limits=tuple(float(v) for v in limits["joint_velocity_limits_rad_s"]),
        joint_acceleration_limits=tuple(
            float(v) for v in limits["joint_acceleration_limits_rad_s2"]
        ),
        joint_effort_limits=tuple(float(v) for v in limits["joint_effort_limits_nm"]),
        gripper_min_width=float(gripper["min_width_m"]),
        gripper_max_width=float(gripper["max_width_m"]),
        gripper_closed_pad_gap=float(gripper["closed_pad_gap_m"]),
        gripper_ctrl_range=(
            float(gripper["actuator_ctrl_range"][0]),
            float(gripper["actuator_ctrl_range"][1]),
        ),
        gripper_max_tendon_force=float(gripper["max_tendon_force_n"]),
        gripper_position_tolerance=float(gripper["position_tolerance_m"]),
        gripper_stall_velocity=float(gripper["stall_velocity_m_s"]),
        gripper_stall_window=float(gripper["stall_window_s"]),
        gripper_default_timeout=float(gripper["default_timeout_s"]),
        gripper_default_max_effort=float(gripper["default_max_effort_n"]),
        control_period_s=control_period,
        outer_position_gain=float(controller["outer_position_gain"]),
        outer_integral_gain=float(controller["outer_integral_gain"]),
        outer_integral_limit=float(controller["outer_integral_limit_rad"]),
        outer_correction_limit=float(controller["outer_correction_limit_rad"]),
        default_path_tolerance=float(controller["default_path_tolerance_rad"]),
        default_goal_tolerance=float(controller["default_goal_tolerance_rad"]),
        goal_time_tolerance_s=float(controller["goal_time_tolerance_s"]),
        max_execution_timeout_s=float(controller["max_execution_timeout_s"]),
        start_tolerance=float(controller["start_tolerance_rad"]),
        feedback_publish_period_s=float(controller["feedback_publish_period_s"]),
    )


def load_simulation_config(config_dir: Path | str | None = None) -> SimulationConfig:
    cfg_dir = Path(config_dir) if config_dir is not None else default_config_dir()
    data = load_yaml_mapping(cfg_dir / "simulation.yaml")
    _require_keys(data, ("simulation", "perception_triggering"), "simulation config")
    sim = data["simulation"]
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
            "diagnostics",
            "safety",
            "actions",
            "services",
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
    timestep = _finite_number(sim["timestep_s"], "simulation.timestep_s", positive=True)
    control_period = _finite_number(
        sim.get("control_period_s", 0.01), "simulation.control_period_s", positive=True
    )
    if timestep != 0.002:
        raise ConfigError("simulation.timestep_s must remain the verified 0.002 s value")
    if abs(round(control_period / timestep) - control_period / timestep) > 1e-6:
        raise ConfigError("simulation.control_period_s must be a multiple of timestep_s")
    camera = sim["camera"]
    _require_keys(
        camera,
        (
            "color_topic",
            "depth_topic",
            "color_camera_info_topic",
            "depth_camera_info_topic",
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
    trigger = data["perception_triggering"]
    if trigger.get("continuous_inference") is not False:
        raise ConfigError("perception_triggering.continuous_inference must be false (decision D3)")
    if not isinstance(trigger.get("triggers"), list) or not trigger["triggers"]:
        raise ConfigError("perception_triggering.triggers must be a non-empty list")
    rendering = sim.get("rendering", {})
    if not isinstance(rendering, dict):
        raise ConfigError("simulation.rendering must be a mapping")
    renderer_backend = str(rendering.get("backend", "process")).strip().lower()
    if renderer_backend != "process":
        raise ConfigError(
            "simulation.rendering.backend must be 'process' for validated headless CPU rendering (D11)"
        )
    if rendering.get("latest_frame_only", True) is not True:
        raise ConfigError("simulation.rendering.latest_frame_only must be true")
    startup_timeout_s = _finite_number(
        rendering.get("startup_timeout_s", 60.0),
        "simulation.rendering.startup_timeout_s",
        positive=True,
    )
    shutdown_timeout_s = _finite_number(
        rendering.get("shutdown_timeout_s", 5.0),
        "simulation.rendering.shutdown_timeout_s",
        positive=True,
    )
    tf_cfg = sim.get("tf", {})
    debug_topic = sim.get("debug_image_topic", "/perception/debug_image")
    return SimulationConfig(
        use_sim_time=bool(sim["use_sim_time"]),
        timestep_s=timestep,
        control_period_s=control_period,
        default_rtf=float(sim.get("default_rtf", 1.0)),
        default_scenario=str(sim.get("default_scenario", "basic_pick_place")),
        default_seed=int(sim.get("default_seed", 1001)),
        eval_mode_default=bool(sim.get("eval_mode_default", False)),
        clock_topic=sim["clock"]["topic"],
        joint_states_topic=sim["joint_states"]["topic"],
        camera_name=str(camera.get("name", "external_rgbd")),
        color_topic=camera["color_topic"],
        depth_topic=camera["depth_topic"],
        color_info_topic=camera["color_camera_info_topic"],
        depth_info_topic=camera["depth_camera_info_topic"],
        color_encoding=camera["color_encoding"],
        depth_encoding=camera["depth_encoding"],
        depth_units=camera["depth_units"],
        camera_rate_hz=float(camera.get("initial_rate_hz", 1.0)),
        camera_queued_frames=int(camera.get("queued_frames", 1)),
        diagnostics_topic=str(sim["diagnostics"].get("topic", "/diagnostics")),
        diagnostics_rate_hz=float(sim["diagnostics"].get("publish_rate_hz", 1.0)),
        safety_status_topic=str(sim["safety"].get("status_topic", "/safety/status")),
        safety_status_rate_hz=float(sim["safety"].get("publish_rate_hz", 20.0)),
        arm_action_name=str(
            sim["actions"].get("follow_joint_trajectory", "/arm_controller/follow_joint_trajectory")
        ),
        gripper_action_name=str(
            sim["actions"].get("gripper_command", "/gripper_controller/gripper_cmd")
        ),
        reset_scenario_service=str(sim["services"].get("reset_scenario", "/sim/reset_scenario")),
        trigger_estop_service=str(sim["services"].get("trigger_estop", "/safety/trigger_estop")),
        reset_safety_service=str(sim["services"].get("reset_safety", "/safety/reset")),
        get_ground_truth_service=str(
            sim["services"].get("get_ground_truth", "/sim_eval/get_ground_truth")
        ),
        inject_fault_service=str(sim["services"].get("inject_fault", "/sim_eval/inject_fault")),
        preserve_monotonic_clock=bool(sim.get("reset", {}).get("preserve_monotonic_clock", True)),
        rendering_worker=bool(rendering.get("dedicated_worker", True)),
        renderer_backend=renderer_backend,
        renderer_startup_timeout_s=startup_timeout_s,
        renderer_shutdown_timeout_s=shutdown_timeout_s,
        world_frame=str(tf_cfg.get("world_frame", "world")),
        table_frame=str(tf_cfg.get("table_frame", "table")),
        camera_frame=str(tf_cfg.get("camera_frame", "camera_link")),
        camera_optical_frame=str(tf_cfg.get("camera_optical_frame", "camera_color_optical_frame")),
        debug_image_topic=debug_topic,
    )


def load_camera_config(
    config_dir: Path | str | None = None, camera: str | None = None
) -> CameraConfig:
    cfg_dir = Path(config_dir) if config_dir is not None else default_config_dir()
    data = load_yaml_mapping(cfg_dir / "cameras.yaml")
    _require_keys(data, ("cameras",), "cameras config")
    cameras = data["cameras"]
    name = camera or data.get("default_camera") or cameras.get("default_camera")
    if name not in cameras or not isinstance(cameras[name], dict):
        raise ConfigError(f"camera profile {name!r} not defined in cameras.yaml")
    cfg = cameras[name]
    _require_keys(
        cfg,
        (
            "camera_name",
            "frame_id",
            "optical_frame_id",
            "parent_frame",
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
    resolution = cfg["resolution"]
    if (
        not isinstance(resolution, list)
        or len(resolution) != 2
        or int(resolution[0]) <= 0
        or int(resolution[1]) <= 0
    ):
        raise ConfigError("camera resolution must be [width, height] with positive integers")
    fovy = _finite_number(cfg["fovy_deg"], "camera fovy_deg", positive=True)
    if not 1.0 <= fovy < 179.0:
        raise ConfigError("camera fovy_deg must be in (1, 179)")
    near = _finite_number(cfg["near_m"], "camera near_m", positive=True)
    far = _finite_number(cfg["far_m"], "camera far_m", positive=True)
    if near >= far:
        raise ConfigError("camera near_m must be smaller than far_m")
    position = cfg["position_m"]
    target = cfg["target_m"]
    up = cfg.get("up_m", [0.0, 0.0, 1.0])
    for label, value in (("position_m", position), ("target_m", target), ("up_m", up)):
        if not isinstance(value, list) or len(value) != 3:
            raise ConfigError(f"camera {label} must have three components")
    depth = cfg["depth"]
    _require_keys(depth, ("noise_std_m", "dropout_probability"), "camera depth")
    noise = float(depth["noise_std_m"])
    dropout = float(depth["dropout_probability"])
    if noise < 0.0 or dropout < 0.0 or dropout > 1.0:
        raise ConfigError("camera depth noise/dropout values are out of range")
    return CameraConfig(
        name=str(name),
        camera_name=str(cfg["camera_name"]),
        frame_id=str(cfg["frame_id"]),
        optical_frame_id=str(cfg["optical_frame_id"]),
        parent_frame=str(cfg["parent_frame"]),
        position=(float(position[0]), float(position[1]), float(position[2])),
        target=(float(target[0]), float(target[1]), float(target[2])),
        up=(float(up[0]), float(up[1]), float(up[2])),
        fovy_deg=fovy,
        width=int(resolution[0]),
        height=int(resolution[1]),
        near_m=near,
        far_m=far,
        max_range_m=float(cfg["max_range_m"]),
        rate_hz=float(cfg["rate_hz"]),
        depth_noise_std_m=noise,
        depth_dropout_probability=dropout,
        depth_seed_offset=int(depth.get("seed_offset", 0)),
    )


def load_objects_config(config_dir: Path | str | None = None) -> dict[str, Any]:
    cfg_dir = Path(config_dir) if config_dir is not None else default_config_dir()
    data = load_yaml_mapping(cfg_dir / "objects.yaml")
    _require_keys(data, ("colors", "categories", "defaults"), "objects config")
    if not isinstance(data["colors"], dict) or not data["colors"]:
        raise ConfigError("objects.colors must be a non-empty mapping")
    for name, rgba in data["colors"].items():
        if not isinstance(rgba, list) or len(rgba) != 4:
            raise ConfigError(f"color {name!r} must be a four-component RGBA list")
        if any(not 0.0 <= float(v) <= 1.0 for v in rgba):
            raise ConfigError(f"color {name!r} components must be in [0, 1]")
    if not isinstance(data["categories"], dict) or not data["categories"]:
        raise ConfigError("objects.categories must be a non-empty mapping")
    _require_keys(
        data["defaults"],
        ("density_kg_m3", "friction", "solref", "solimp"),
        "objects.defaults",
    )
    return data


def load_scenario_config(
    scenario_name: str, config_dir: Path | str | None = None
) -> dict[str, Any]:
    cfg_dir = Path(config_dir) if config_dir is not None else default_config_dir()
    if "/" in scenario_name or "\\" in scenario_name or ".." in scenario_name:
        raise ConfigError(f"invalid scenario name: {scenario_name!r}")
    path = cfg_dir / "scenarios" / f"{scenario_name}.yaml"
    data = load_yaml_mapping(path)
    _require_keys(data, ("name", "workspace", "objects", "placement"), f"scenario {scenario_name}")
    if data["name"] != scenario_name:
        raise ConfigError(
            f"scenario name mismatch: file {scenario_name!r} declares {data['name']!r}"
        )
    ws = data["workspace"]
    _require_keys(ws, ("x", "y", "table_z"), f"scenario {scenario_name}.workspace")
    for key in ("x", "y"):
        bounds = ws[key]
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bounds)
            or bounds[0] >= bounds[1]
        ):
            raise ConfigError(f"scenario {scenario_name} workspace.{key} must be [min, max]")
    if not isinstance(data["objects"], list):
        raise ConfigError(f"scenario {scenario_name}.objects must be a list")
    for list_key in ("containers", "trays", "obstacles", "target_regions"):
        if list_key in data and not isinstance(data[list_key], list):
            raise ConfigError(f"scenario {scenario_name}.{list_key} must be a list")
    placement = data["placement"]
    _require_keys(placement, ("max_attempts", "clearance_m"), f"scenario {scenario_name}.placement")
    if int(placement["max_attempts"]) <= 0:
        raise ConfigError("placement.max_attempts must be positive")
    if float(placement["clearance_m"]) < 0.0:
        raise ConfigError("placement.clearance_m must be non-negative")
    return data


def configuration_hash(
    config_dir: Path | str | None = None, scenario_name: str | None = None
) -> str:
    """SHA-256 over the YAML configuration files that define a simulation scenario."""
    cfg_dir = Path(config_dir) if config_dir is not None else default_config_dir()
    paths = [
        cfg_dir / "robot.yaml",
        cfg_dir / "simulation.yaml",
        cfg_dir / "cameras.yaml",
        cfg_dir / "objects.yaml",
    ]
    if scenario_name is not None:
        paths.append(cfg_dir / "scenarios" / f"{scenario_name}.yaml")
    digest = hashlib.sha256()
    for path in sorted(paths):
        if not path.is_file():
            raise ConfigError(f"configuration file not found: {path}")
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
