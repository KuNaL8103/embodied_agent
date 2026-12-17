"""Loading and validation of motion-planning and safety-monitor configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from embodied_sim.configuration import (
    ConfigError,
    RobotConfig,
    default_config_dir,
    load_robot_config,
    load_yaml_mapping,
)


def _number(
    value: Any, context: str, *, positive: bool = False, nonnegative: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{context} must be a finite number")
    number = float(value)
    if positive and number <= 0.0:
        raise ConfigError(f"{context} must be positive")
    if nonnegative and number < 0.0:
        raise ConfigError(f"{context} must be non-negative")
    return number


def _vector(value: Any, length: int, context: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ConfigError(f"{context} must be a list of {length} numbers")
    return tuple(_number(item, f"{context}[{index}]") for index, item in enumerate(value))


def _positive_int(value: Any, context: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{context} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class TableGeometryConfig:
    position_m: tuple[float, float, float]
    half_extents_m: tuple[float, float, float]


@dataclass(frozen=True)
class CollisionConfig:
    environment_clearance_m: float
    self_clearance_m: float
    carried_clearance_m: float
    path_validation_max_step_rad: float
    distance_query_range_m: float
    allowed_contact_robot_links: tuple[str, ...]


@dataclass(frozen=True)
class IkConfig:
    position_tolerance_m: float
    orientation_tolerance_rad: float
    solver_convergence_position_m: float
    solver_convergence_orientation_rad: float
    max_iterations: int
    timeout_s: float
    number_of_restarts: int
    solver: str
    integration_dt_s: float
    damping: float
    posture_cost: float
    restart_perturbation_std_rad: float
    candidate_seed_distance_cost: float
    random_seed: int
    use_collision_avoidance_limit: bool
    collision_detection_distance_m: float
    collision_minimum_distance_m: float


@dataclass(frozen=True)
class CartesianConfig:
    translation_step_m: float
    orientation_step_rad: float
    max_joint_step_rad: float
    timeout_s: float


@dataclass(frozen=True)
class OmplConfig:
    rrt_connect_range_rad: float
    longest_valid_segment_fraction: float
    simplification_enabled: bool
    simplification_iterations: int
    simplification_seed: int


@dataclass(frozen=True)
class PlanningConfig:
    default_timeout_s: float
    max_timeout_s: float
    max_ik_goal_candidates: int
    ompl: OmplConfig


@dataclass(frozen=True)
class TimingConfig:
    backend: str
    solver_wrapper: str
    parametrizer: str
    limit_scale: float
    path_resolution_rad: float
    validation_step_rad: float
    validation_sample_period_s: float
    max_spline_deviation_rad: float
    max_duration_s: float


@dataclass(frozen=True)
class ExecutorConfig:
    server_wait_timeout_s: float
    goal_response_timeout_s: float
    cancel_response_timeout_s: float
    wall_timeout_scale: float
    wall_timeout_margin_s: float
    tracking_error_limit_rad: float
    goal_tolerance_rad: float
    state_stale_wall_s: float
    feedback_publish_min_samples: int


@dataclass(frozen=True)
class ServiceConfig:
    solve_ik: str
    plan_joint_path: str
    update_planning_scene: str
    max_concurrent_plans: int
    default_planning_backend: str


@dataclass(frozen=True)
class MotionConfig:
    robot_base_frame: str
    supported_pose_frames: tuple[str, ...]
    table: TableGeometryConfig
    collision: CollisionConfig
    ik: IkConfig
    cartesian: CartesianConfig
    planning: PlanningConfig
    timing: TimingConfig
    trajectory_sample_period_s: float
    executor: ExecutorConfig
    services: ServiceConfig
    config_hash: str = ""


@dataclass(frozen=True)
class SafetyTopicConfig:
    clock: str
    joint_states: str
    safety_status: str
    diagnostics: str
    monitor_status: str
    monitor_diagnostics: str


@dataclass(frozen=True)
class SafetyConfig:
    topics: SafetyTopicConfig
    trigger_estop_service: str
    joint_position_tolerance_rad: float
    joint_velocity_limit_scale: float
    joint_velocity_tolerance_rad_s: float
    workspace_bounds_m: dict[str, tuple[float, float]]
    joint_limit_warning_margin_rad: float
    workspace_warning_margin_m: float
    stale_joint_state_timeout_sim_s: float
    stale_joint_state_timeout_wall_s: float
    clock_stall_timeout_wall_s: float
    startup_grace_wall_s: float
    reset_grace_wall_s: float
    sustained_violation_s: float
    evaluation_period_s: float
    monitor_publish_rate_hz: float
    monitor_diagnostics_rate_hz: float
    estop_retry_interval_s: float
    estop_service_timeout_s: float


def _config_dir(config_dir: Path | str | None) -> Path:
    if config_dir is not None:
        return Path(config_dir)
    return default_config_dir()


def load_motion_config(
    config_dir: Path | str | None = None, *, config_file: Path | str | None = None
) -> MotionConfig:
    cfg_dir = _config_dir(config_dir)
    path = Path(config_file) if config_file is not None else cfg_dir / "motion.yaml"
    if not path.is_file():
        raise ConfigError(f"motion configuration file not found: {path}")
    data = load_yaml_mapping(path)
    block = data.get("motion_planning")
    if not isinstance(block, dict):
        raise ConfigError("motion.yaml must contain motion_planning mapping")
    frames = block.get("supported_pose_frames")
    if not isinstance(frames, list) or not frames or not all(isinstance(v, str) for v in frames):
        raise ConfigError("motion_planning.supported_pose_frames must be a non-empty string list")
    scene = block.get("planning_scene", {})
    table_cfg = scene.get("table", {}) if isinstance(scene, dict) else {}
    table = TableGeometryConfig(
        position_m=_vector(table_cfg.get("position_m"), 3, "planning_scene.table.position_m"),
        half_extents_m=_vector(
            table_cfg.get("half_extents_m"), 3, "planning_scene.table.half_extents_m"
        ),
    )
    if any(v <= 0.0 for v in table.half_extents_m):
        raise ConfigError("planning_scene.table.half_extents_m must be positive")
    collision_cfg = block.get("collision", {})
    links = collision_cfg.get("allowed_contact_robot_links")
    if not isinstance(links, list) or not links or not all(isinstance(v, str) for v in links):
        raise ConfigError("collision.allowed_contact_robot_links must be a non-empty string list")
    collision = CollisionConfig(
        environment_clearance_m=_number(
            collision_cfg.get("environment_clearance_m"),
            "collision.environment_clearance_m",
            nonnegative=True,
        ),
        self_clearance_m=_number(
            collision_cfg.get("self_clearance_m"), "collision.self_clearance_m", nonnegative=True
        ),
        carried_clearance_m=_number(
            collision_cfg.get("carried_clearance_m"),
            "collision.carried_clearance_m",
            nonnegative=True,
        ),
        path_validation_max_step_rad=_number(
            collision_cfg.get("path_validation_max_step_rad"),
            "collision.path_validation_max_step_rad",
            positive=True,
        ),
        distance_query_range_m=_number(
            collision_cfg.get("distance_query_range_m"),
            "collision.distance_query_range_m",
            positive=True,
        ),
        allowed_contact_robot_links=tuple(str(v) for v in links),
    )
    ik_cfg = block.get("ik", {})
    ik = IkConfig(
        position_tolerance_m=_number(
            ik_cfg.get("position_tolerance_m"), "ik.position_tolerance_m", positive=True
        ),
        orientation_tolerance_rad=_number(
            ik_cfg.get("orientation_tolerance_rad"),
            "ik.orientation_tolerance_rad",
            positive=True,
        ),
        solver_convergence_position_m=_number(
            ik_cfg.get("solver_convergence_position_m"),
            "ik.solver_convergence_position_m",
            positive=True,
        ),
        solver_convergence_orientation_rad=_number(
            ik_cfg.get("solver_convergence_orientation_rad"),
            "ik.solver_convergence_orientation_rad",
            positive=True,
        ),
        max_iterations=_positive_int(ik_cfg.get("max_iterations"), "ik.max_iterations"),
        timeout_s=_number(ik_cfg.get("timeout_s"), "ik.timeout_s", positive=True),
        number_of_restarts=_positive_int(ik_cfg.get("number_of_restarts"), "ik.number_of_restarts"),
        solver=str(ik_cfg.get("solver", "daqp")),
        integration_dt_s=_number(
            ik_cfg.get("integration_dt_s"), "ik.integration_dt_s", positive=True
        ),
        damping=_number(ik_cfg.get("damping"), "ik.damping", positive=True),
        posture_cost=_number(ik_cfg.get("posture_cost"), "ik.posture_cost", nonnegative=True),
        restart_perturbation_std_rad=_number(
            ik_cfg.get("restart_perturbation_std_rad"),
            "ik.restart_perturbation_std_rad",
            nonnegative=True,
        ),
        candidate_seed_distance_cost=_number(
            ik_cfg.get("candidate_seed_distance_cost", 0.05),
            "ik.candidate_seed_distance_cost",
            nonnegative=True,
        ),
        random_seed=int(ik_cfg.get("random_seed", 0)),
        use_collision_avoidance_limit=bool(ik_cfg.get("use_collision_avoidance_limit", True)),
        collision_detection_distance_m=_number(
            ik_cfg.get("collision_detection_distance_m"),
            "ik.collision_detection_distance_m",
            positive=True,
        ),
        collision_minimum_distance_m=_number(
            ik_cfg.get("collision_minimum_distance_m"),
            "ik.collision_minimum_distance_m",
            nonnegative=True,
        ),
    )
    if ik.solver_convergence_position_m > ik.position_tolerance_m:
        raise ConfigError("ik.solver_convergence_position_m must not exceed position_tolerance_m")
    if ik.solver_convergence_orientation_rad > ik.orientation_tolerance_rad:
        raise ConfigError(
            "ik.solver_convergence_orientation_rad must not exceed orientation_tolerance_rad"
        )
    cart_cfg = block.get("cartesian_path", {})
    cartesian = CartesianConfig(
        translation_step_m=_number(
            cart_cfg.get("translation_step_m"),
            "cartesian_path.translation_step_m",
            positive=True,
        ),
        orientation_step_rad=_number(
            cart_cfg.get("orientation_step_rad"),
            "cartesian_path.orientation_step_rad",
            positive=True,
        ),
        max_joint_step_rad=_number(
            cart_cfg.get("max_joint_step_rad"),
            "cartesian_path.max_joint_step_rad",
            positive=True,
        ),
        timeout_s=_number(cart_cfg.get("timeout_s"), "cartesian_path.timeout_s", positive=True),
    )
    plan_cfg = block.get("planning", {})
    ompl_cfg = plan_cfg.get("ompl", {})
    planning = PlanningConfig(
        default_timeout_s=_number(
            plan_cfg.get("default_timeout_s"), "planning.default_timeout_s", positive=True
        ),
        max_timeout_s=_number(
            plan_cfg.get("max_timeout_s"), "planning.max_timeout_s", positive=True
        ),
        max_ik_goal_candidates=_positive_int(
            plan_cfg.get("max_ik_goal_candidates"), "planning.max_ik_goal_candidates"
        ),
        ompl=OmplConfig(
            rrt_connect_range_rad=_number(
                ompl_cfg.get("rrt_connect_range_rad"),
                "planning.ompl.rrt_connect_range_rad",
                positive=True,
            ),
            longest_valid_segment_fraction=_number(
                ompl_cfg.get("longest_valid_segment_fraction"),
                "planning.ompl.longest_valid_segment_fraction",
                positive=True,
            ),
            simplification_enabled=bool(ompl_cfg.get("simplification_enabled", True)),
            simplification_iterations=_positive_int(
                ompl_cfg.get("simplification_iterations"),
                "planning.ompl.simplification_iterations",
                minimum=0,
            ),
            simplification_seed=int(ompl_cfg.get("simplification_seed", 0)),
        ),
    )
    traj_cfg = block.get("trajectory", {})
    timing_cfg = traj_cfg.get("timing", {})
    timing = TimingConfig(
        backend=str(timing_cfg.get("backend", "toppra")),
        solver_wrapper=str(timing_cfg.get("solver_wrapper", "seidel")),
        parametrizer=str(timing_cfg.get("parametrizer", "ParametrizeConstAccel")),
        limit_scale=_number(
            timing_cfg.get("limit_scale"), "trajectory.timing.limit_scale", positive=True
        ),
        path_resolution_rad=_number(
            timing_cfg.get("path_resolution_rad"),
            "trajectory.timing.path_resolution_rad",
            positive=True,
        ),
        validation_step_rad=_number(
            timing_cfg.get("validation_step_rad"),
            "trajectory.timing.validation_step_rad",
            positive=True,
        ),
        validation_sample_period_s=_number(
            timing_cfg.get("validation_sample_period_s"),
            "trajectory.timing.validation_sample_period_s",
            positive=True,
        ),
        max_spline_deviation_rad=_number(
            timing_cfg.get("max_spline_deviation_rad"),
            "trajectory.timing.max_spline_deviation_rad",
            nonnegative=True,
        ),
        max_duration_s=_number(
            timing_cfg.get("max_duration_s"), "trajectory.timing.max_duration_s", positive=True
        ),
    )
    if timing.backend != "toppra":
        raise ConfigError("trajectory.timing.backend must be 'toppra'")
    if not 0.0 < timing.limit_scale <= 1.0:
        raise ConfigError("trajectory.timing.limit_scale must be in (0, 1]")
    exec_cfg = traj_cfg.get("executor", {})
    executor = ExecutorConfig(
        server_wait_timeout_s=_number(
            exec_cfg.get("server_wait_timeout_s"),
            "executor.server_wait_timeout_s",
            positive=True,
        ),
        goal_response_timeout_s=_number(
            exec_cfg.get("goal_response_timeout_s"),
            "executor.goal_response_timeout_s",
            positive=True,
        ),
        cancel_response_timeout_s=_number(
            exec_cfg.get("cancel_response_timeout_s"),
            "executor.cancel_response_timeout_s",
            positive=True,
        ),
        wall_timeout_scale=_number(
            exec_cfg.get("wall_timeout_scale"),
            "executor.wall_timeout_scale",
            positive=True,
        ),
        wall_timeout_margin_s=_number(
            exec_cfg.get("wall_timeout_margin_s"),
            "executor.wall_timeout_margin_s",
            nonnegative=True,
        ),
        tracking_error_limit_rad=_number(
            exec_cfg.get("tracking_error_limit_rad"),
            "executor.tracking_error_limit_rad",
            positive=True,
        ),
        goal_tolerance_rad=_number(
            exec_cfg.get("goal_tolerance_rad"),
            "executor.goal_tolerance_rad",
            nonnegative=True,
        ),
        state_stale_wall_s=_number(
            exec_cfg.get("state_stale_wall_s"), "executor.state_stale_wall_s", positive=True
        ),
        feedback_publish_min_samples=_positive_int(
            exec_cfg.get("feedback_publish_min_samples"),
            "executor.feedback_publish_min_samples",
            minimum=0,
        ),
    )
    service_cfg = block.get("services", {})
    services = ServiceConfig(
        solve_ik=str(service_cfg.get("solve_ik", "/motion/solve_ik")),
        plan_joint_path=str(service_cfg.get("plan_joint_path", "/motion/plan_joint_path")),
        update_planning_scene=str(
            service_cfg.get("update_planning_scene", "/motion/update_planning_scene")
        ),
        max_concurrent_plans=_positive_int(
            service_cfg.get("max_concurrent_plans"),
            "services.max_concurrent_plans",
        ),
        default_planning_backend=str(service_cfg.get("default_planning_backend", "rrt_connect")),
    )
    sample_period = _number(
        traj_cfg.get("trajectory_sample_period_s"),
        "trajectory.trajectory_sample_period_s",
        positive=True,
    )
    import hashlib

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return MotionConfig(
        robot_base_frame=str(block.get("robot_base_frame", "panda_link0")),
        supported_pose_frames=tuple(str(v) for v in frames),
        table=table,
        collision=collision,
        ik=ik,
        cartesian=cartesian,
        planning=planning,
        timing=timing,
        trajectory_sample_period_s=sample_period,
        executor=executor,
        services=services,
        config_hash=digest,
    )


def load_safety_config(
    config_dir: Path | str | None = None, *, config_file: Path | str | None = None
) -> SafetyConfig:
    cfg_dir = _config_dir(config_dir)
    path = Path(config_file) if config_file is not None else cfg_dir / "safety.yaml"
    if not path.is_file():
        raise ConfigError(f"safety configuration file not found: {path}")
    data = load_yaml_mapping(path)
    block = data.get("safety_monitor")
    if not isinstance(block, dict):
        raise ConfigError("safety.yaml must contain safety_monitor mapping")
    topics_cfg = block.get("topics", {})
    topics = SafetyTopicConfig(
        clock=str(topics_cfg.get("clock", "/clock")),
        joint_states=str(topics_cfg.get("joint_states", "/joint_states")),
        safety_status=str(topics_cfg.get("safety_status", "/safety/status")),
        diagnostics=str(topics_cfg.get("diagnostics", "/diagnostics")),
        monitor_status=str(topics_cfg.get("monitor_status", "/safety/monitor_status")),
        monitor_diagnostics=str(
            topics_cfg.get("monitor_diagnostics", "/motion/safety_monitor/diagnostics")
        ),
    )
    services_cfg = block.get("services", {})
    bounds_cfg = block.get("workspace_bounds_m", {})
    if not isinstance(bounds_cfg, dict):
        raise ConfigError("safety_monitor.workspace_bounds_m must be a mapping")
    bounds: dict[str, tuple[float, float]] = {}
    for axis in ("x", "y", "z"):
        values = bounds_cfg.get(axis)
        if (
            not isinstance(values, list)
            or len(values) != 2
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in values
            )
            or float(values[0]) >= float(values[1])
        ):
            raise ConfigError(f"safety_monitor.workspace_bounds_m.{axis} must be [min, max]")
        bounds[axis] = (float(values[0]), float(values[1]))
    return SafetyConfig(
        topics=topics,
        trigger_estop_service=str(services_cfg.get("trigger_estop", "/safety/trigger_estop")),
        joint_position_tolerance_rad=_number(
            block.get("joint_position_tolerance_rad"),
            "safety_monitor.joint_position_tolerance_rad",
            nonnegative=True,
        ),
        joint_velocity_limit_scale=_number(
            block.get("joint_velocity_limit_scale"),
            "safety_monitor.joint_velocity_limit_scale",
            positive=True,
        ),
        joint_velocity_tolerance_rad_s=_number(
            block.get("joint_velocity_tolerance_rad_s"),
            "safety_monitor.joint_velocity_tolerance_rad_s",
            nonnegative=True,
        ),
        workspace_bounds_m=bounds,
        joint_limit_warning_margin_rad=_number(
            block.get("joint_limit_warning_margin_rad"),
            "safety_monitor.joint_limit_warning_margin_rad",
            nonnegative=True,
        ),
        workspace_warning_margin_m=_number(
            block.get("workspace_warning_margin_m"),
            "safety_monitor.workspace_warning_margin_m",
            nonnegative=True,
        ),
        stale_joint_state_timeout_sim_s=_number(
            block.get("stale_joint_state_timeout_sim_s"),
            "safety_monitor.stale_joint_state_timeout_sim_s",
            positive=True,
        ),
        stale_joint_state_timeout_wall_s=_number(
            block.get("stale_joint_state_timeout_wall_s"),
            "safety_monitor.stale_joint_state_timeout_wall_s",
            positive=True,
        ),
        clock_stall_timeout_wall_s=_number(
            block.get("clock_stall_timeout_wall_s"),
            "safety_monitor.clock_stall_timeout_wall_s",
            positive=True,
        ),
        startup_grace_wall_s=_number(
            block.get("startup_grace_wall_s"),
            "safety_monitor.startup_grace_wall_s",
            nonnegative=True,
        ),
        reset_grace_wall_s=_number(
            block.get("reset_grace_wall_s"),
            "safety_monitor.reset_grace_wall_s",
            nonnegative=True,
        ),
        sustained_violation_s=_number(
            block.get("sustained_violation_s"),
            "safety_monitor.sustained_violation_s",
            nonnegative=True,
        ),
        evaluation_period_s=_number(
            block.get("evaluation_period_s"), "safety_monitor.evaluation_period_s", positive=True
        ),
        monitor_publish_rate_hz=_number(
            block.get("monitor_publish_rate_hz"),
            "safety_monitor.monitor_publish_rate_hz",
            positive=True,
        ),
        monitor_diagnostics_rate_hz=_number(
            block.get("monitor_diagnostics_rate_hz"),
            "safety_monitor.monitor_diagnostics_rate_hz",
            positive=True,
        ),
        estop_retry_interval_s=_number(
            block.get("estop_retry_interval_s"),
            "safety_monitor.estop_retry_interval_s",
            positive=True,
        ),
        estop_service_timeout_s=_number(
            block.get("estop_service_timeout_s"),
            "safety_monitor.estop_service_timeout_s",
            positive=True,
        ),
    )


def load_motion_robot_config(config_dir: Path | str | None = None) -> RobotConfig:
    return load_robot_config(_config_dir(config_dir))
