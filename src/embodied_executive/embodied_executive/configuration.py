"""Loading and validation of the behavior-tree executive configuration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from embodied_skills.types import OutcomeCode

KNOWN_FAILURE_CODES = frozenset(code.value for code in OutcomeCode) | frozenset(
    {
        "REVALIDATION_FAILED",
        "PRECONDITION_FAILED",
        "CONSTRAINT_VIOLATED",
        "SAFETY_STALE",
        "DEADLINE_EXCEEDED",
        "INVALID_PLAN",
        "PLANNER_FAILED",
        "SCENE_VERSION_MISMATCH",
        "HOLDING_STATE_MISMATCH",
    }
)

RECOVERY_ACTIONS = frozenset(
    {
        "RETRY",
        "REFRESH_SCENE_TARGETED",
        "REFRESH_SCENE_INVENTORY",
        "ALTERNATIVE_GRASP",
        "MOTION_REPLAN",
        "SYMBOLIC_REPLAN",
        "CLARIFY",
        "SAFE_TERMINATE",
        "FAIL",
    }
)


class ExecutiveConfigError(ValueError):
    """Raised when ``config/executive.yaml`` violates the executive contract."""


def _find_config_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "config"
        if (candidate / "executive.yaml").is_file():
            return candidate
    return Path.cwd() / "config"


def _require(mapping: Any, keys: tuple[str, ...], context: str) -> None:
    if not isinstance(mapping, dict):
        raise ExecutiveConfigError(f"{context} must be a mapping")
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ExecutiveConfigError(f"{context} is missing required keys: {', '.join(missing)}")


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExecutiveConfigError(f"{name} must be a non-empty string")
    return value.strip()


def _path_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExecutiveConfigError(f"{name} must be a non-empty string")
    return value.strip()


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ExecutiveConfigError(f"{name} must be a boolean")
    return value


def _number(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    exclusive_minimum: bool = False,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExecutiveConfigError(f"{name} must be a number")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise ExecutiveConfigError(f"{name} must be finite")
    if minimum is not None:
        if exclusive_minimum and number <= minimum:
            raise ExecutiveConfigError(f"{name} must be > {minimum}")
        if not exclusive_minimum and number < minimum:
            raise ExecutiveConfigError(f"{name} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ExecutiveConfigError(f"{name} must be <= {maximum}")
    return number


def _integer(
    value: Any,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExecutiveConfigError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ExecutiveConfigError(f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ExecutiveConfigError(f"{name} must be <= {maximum}")
    return int(value)


def _string_list(value: Any, name: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, list) or (not value and not allow_empty):
        raise ExecutiveConfigError(f"{name} must be a list of strings")
    result = []
    for item in value:
        result.append(_string(item, f"{name} entry"))
    return tuple(result)


@dataclass(frozen=True)
class ExecutiveFilesConfig:
    catalog_file: str
    skills_config_file: str
    scene_config_file: str
    planning_config_file: str
    safety_config_file: str
    robot_config_file: str


@dataclass(frozen=True)
class ExecutiveInterfacesConfig:
    execute_instruction_action: str
    task_planner_action: str
    scene_update_action: str
    scene_graph_topic: str
    scene_get_graph_service: str
    skill_action: str
    skill_state_service: str
    safety_status_topic: str
    safety_monitor_status_topic: str
    diagnostics_topic: str
    status_topic: str
    bt_snapshot_service: str


@dataclass(frozen=True)
class ExecutiveOptionsConfig:
    max_instruction_chars: int
    allowed_scene_freshness: tuple[str, ...]
    require_planning_usable: bool
    reject_recorded_scene: bool
    default_resource_profile: str
    allowed_resource_profiles: tuple[str, ...]
    max_scene_observation_age_sim_s: float
    max_scene_observation_age_wall_s: float
    max_safety_status_age_s: float
    require_safety_monitor_status: bool
    max_skill_timeout_s: float
    max_planning_attempts: int
    max_initial_observation_attempts: int
    allow_perception_pose_motion: bool
    max_perception_pose_moves: int
    held_grasp_visual_verification: bool


@dataclass(frozen=True)
class ExecutiveBudgetsConfig:
    task_wall_timeout_s: float
    task_sim_time_limit_s: float
    max_executed_steps: int
    max_retries_per_step: int
    max_grasp_alternatives: int
    max_scene_refresh_requests: int
    max_motion_replans: int
    max_symbolic_replans: int
    max_total_recovery_actions: int
    action_cancel_timeout_s: float
    planning_timeout_s: float
    scene_refresh_timeout_s: float
    goal_verification_timeout_s: float
    tick_period_s: float
    max_bt_ticks: int
    retry_backoff_s: float


@dataclass(frozen=True)
class ExecutiveAblationsConfig:
    recovery_enabled: bool
    closed_loop_verification: bool
    validator_enabled: bool


@dataclass(frozen=True)
class ExecutiveRecoveryConfig:
    fatal_outcomes: tuple[str, ...]
    default_chain: tuple[str, ...]
    chains: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def chain_for(self, failure_code: str) -> tuple[str, ...]:
        if failure_code in self.fatal_outcomes:
            return ("SAFE_TERMINATE",)
        return self.chains.get(failure_code, self.default_chain)


@dataclass(frozen=True)
class ExecutiveTerminationConfig:
    authorized_actions: tuple[str, ...]
    only_when_holding: bool
    require_nominal_safety: bool
    require_fresh_scene: bool
    max_holding_fallback_retreats: int


@dataclass(frozen=True)
class ExecutiveVerificationConfig:
    min_geometry_quality: float
    position_tolerance_m: float
    relationship_tolerance_m: float
    lift_min_vertical_m: float
    protected_object_displacement_tolerance_m: float
    region_containment_min_fraction: float
    container_inside_min_fraction: float
    support_overlap_min_fraction: float
    stack_height_tolerance_m: float
    max_final_refresh_attempts: int
    fresh_scene_required: bool
    require_both_safety_statuses: bool


@dataclass(frozen=True)
class ExecutiveTracingConfig:
    enabled: bool
    directory: str
    snapshot_directory: str


@dataclass(frozen=True)
class ExecutiveNodeConfig:
    tick_period_s: float
    service_call_timeout_s: float
    scene_fetch_timeout_s: float
    status_publish_period_s: float
    shutdown_timeout_s: float


@dataclass(frozen=True)
class ExecutiveConfig:
    schema_version: int
    files: ExecutiveFilesConfig
    interfaces: ExecutiveInterfacesConfig
    options: ExecutiveOptionsConfig
    budgets: ExecutiveBudgetsConfig
    ablations: ExecutiveAblationsConfig
    recovery: ExecutiveRecoveryConfig
    termination: ExecutiveTerminationConfig
    verification: ExecutiveVerificationConfig
    tracing: ExecutiveTracingConfig
    node: ExecutiveNodeConfig
    config_path: str
    config_hash: str


def _validate_block(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ExecutiveConfigError("executive config must be a mapping")
    block = data.get("executive")
    if not isinstance(block, dict):
        raise ExecutiveConfigError("executive section missing")
    _require(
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
        raise ExecutiveConfigError("executive.schema_version must be 1")
    return block


def validate_executive_config_data(data: Any) -> None:
    """Validate raw mapping data (used by bringup config validation and loader)."""

    block = _validate_block(data)
    _require(
        block["files"],
        (
            "catalog_file",
            "skills_config_file",
            "scene_config_file",
            "planning_config_file",
            "safety_config_file",
            "robot_config_file",
        ),
        "executive.files",
    )
    _require(
        block["interfaces"],
        (
            "execute_instruction_action",
            "task_planner_action",
            "scene_update_action",
            "scene_graph_topic",
            "scene_get_graph_service",
            "skill_action",
            "skill_state_service",
            "safety_status_topic",
            "safety_monitor_status_topic",
            "diagnostics_topic",
            "status_topic",
            "bt_snapshot_service",
        ),
        "executive.interfaces",
    )
    ablations = block["ablations"]
    _require(
        ablations,
        ("recovery_enabled", "closed_loop_verification", "validator_enabled"),
        "executive.ablations",
    )
    for key in ("recovery_enabled", "closed_loop_verification", "validator_enabled"):
        _boolean(ablations[key], f"executive.ablations.{key}")
    if not ablations["validator_enabled"]:
        raise ExecutiveConfigError(
            "executive.ablations.validator_enabled=false is reserved and unsupported: "
            "unvalidated plans never reach robot execution"
        )
    recovery = block["recovery"]
    _require(recovery, ("fatal_outcomes", "default_chain", "chains"), "executive.recovery")
    fatal = _string_list(recovery["fatal_outcomes"], "executive.recovery.fatal_outcomes")
    default_chain = _string_list(recovery["default_chain"], "executive.recovery.default_chain")
    for code in fatal:
        if code not in KNOWN_FAILURE_CODES:
            raise ExecutiveConfigError(f"unknown fatal outcome code {code!r}")
    for action in default_chain:
        if action not in RECOVERY_ACTIONS:
            raise ExecutiveConfigError(f"unknown recovery action {action!r}")
    chains = recovery["chains"]
    if not isinstance(chains, dict):
        raise ExecutiveConfigError("executive.recovery.chains must be a mapping")
    for code, actions in chains.items():
        if str(code) not in KNOWN_FAILURE_CODES:
            raise ExecutiveConfigError(f"unknown recovery outcome code {code!r}")
        parsed = _string_list(actions, f"executive.recovery.chains.{code}")
        for action in parsed:
            if action not in RECOVERY_ACTIONS:
                raise ExecutiveConfigError(f"unknown recovery action {action!r} for {code}")
    budgets = block["budgets"]
    _require(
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
    if _number(budgets["task_wall_timeout_s"], "budgets.task_wall_timeout_s", minimum=0.0) <= 0:
        raise ExecutiveConfigError("budgets.task_wall_timeout_s must be > 0")
    if _number(budgets["action_cancel_timeout_s"], "budgets.action_cancel_timeout_s") <= 0:
        raise ExecutiveConfigError("budgets.action_cancel_timeout_s must be > 0")
    options = block["options"]
    _require(
        options,
        (
            "max_instruction_chars",
            "allowed_scene_freshness",
            "require_planning_usable",
            "reject_recorded_scene",
            "default_resource_profile",
            "allowed_resource_profiles",
            "max_scene_observation_age_sim_s",
            "max_scene_observation_age_wall_s",
            "max_safety_status_age_s",
            "require_safety_monitor_status",
            "max_skill_timeout_s",
            "max_planning_attempts",
            "max_initial_observation_attempts",
            "allow_perception_pose_motion",
            "max_perception_pose_moves",
            "held_grasp_visual_verification",
        ),
        "executive.options",
    )
    allowed_profiles = _string_list(
        options["allowed_resource_profiles"], "executive.options.allowed_resource_profiles"
    )
    default_profile = _string(
        options["default_resource_profile"], "executive.options.default_resource_profile"
    )
    if default_profile not in allowed_profiles:
        raise ExecutiveConfigError(
            "executive.options.default_resource_profile must be in allowed_resource_profiles"
        )
    termination = block["termination"]
    _require(
        termination,
        (
            "authorized_actions",
            "only_when_holding",
            "require_nominal_safety",
            "require_fresh_scene",
            "max_holding_fallback_retreats",
        ),
        "executive.termination",
    )
    for action in _string_list(
        termination["authorized_actions"],
        "executive.termination.authorized_actions",
        allow_empty=True,
    ):
        if action not in ("retreat", "move_home", "lower_object"):
            raise ExecutiveConfigError(f"unsupported termination action {action!r}")
    verification = block["verification"]
    _require(
        verification,
        (
            "min_geometry_quality",
            "position_tolerance_m",
            "relationship_tolerance_m",
            "lift_min_vertical_m",
            "protected_object_displacement_tolerance_m",
            "region_containment_min_fraction",
            "container_inside_min_fraction",
            "support_overlap_min_fraction",
            "stack_height_tolerance_m",
            "max_final_refresh_attempts",
            "fresh_scene_required",
            "require_both_safety_statuses",
        ),
        "executive.verification",
    )
    _require(
        block["tracing"],
        ("enabled", "directory", "snapshot_directory"),
        "executive.tracing",
    )
    _require(
        block["node"],
        (
            "tick_period_s",
            "service_call_timeout_s",
            "scene_fetch_timeout_s",
            "status_publish_period_s",
            "shutdown_timeout_s",
        ),
        "executive.node",
    )


def load_executive_config(
    config_dir: Path | str | None = None,
    *,
    config_file: Path | str | None = None,
) -> ExecutiveConfig:
    base = Path(config_dir) if config_dir is not None else _find_config_dir()
    path = Path(config_file) if config_file is not None else base / "executive.yaml"
    if not path.is_absolute() and config_file is not None:
        path = base / path
    if not path.is_file():
        raise ExecutiveConfigError(f"executive config not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ExecutiveConfigError(f"invalid YAML in {path}: {exc}") from exc
    validate_executive_config_data(data)
    block = data["executive"]
    files = block["files"]
    interfaces = block["interfaces"]
    options = block["options"]
    budgets = block["budgets"]
    ablations = block["ablations"]
    recovery = block["recovery"]
    termination = block["termination"]
    verification = block["verification"]
    tracing = block["tracing"]
    node = block["node"]
    chains = {
        str(code): _string_list(actions, f"executive.recovery.chains.{code}")
        for code, actions in recovery["chains"].items()
    }
    files_cfg = ExecutiveFilesConfig(
        catalog_file=_path_string(files["catalog_file"], "files.catalog_file"),
        skills_config_file=_path_string(files["skills_config_file"], "files.skills_config_file"),
        scene_config_file=_path_string(files["scene_config_file"], "files.scene_config_file"),
        planning_config_file=_path_string(
            files["planning_config_file"], "files.planning_config_file"
        ),
        safety_config_file=_path_string(files["safety_config_file"], "files.safety_config_file"),
        robot_config_file=_path_string(files["robot_config_file"], "files.robot_config_file"),
    )
    interfaces_cfg = ExecutiveInterfacesConfig(
        execute_instruction_action=_string(
            interfaces["execute_instruction_action"], "interfaces.execute_instruction_action"
        ),
        task_planner_action=_string(
            interfaces["task_planner_action"], "interfaces.task_planner_action"
        ),
        scene_update_action=_string(
            interfaces["scene_update_action"], "interfaces.scene_update_action"
        ),
        scene_graph_topic=_string(interfaces["scene_graph_topic"], "interfaces.scene_graph_topic"),
        scene_get_graph_service=_string(
            interfaces["scene_get_graph_service"], "interfaces.scene_get_graph_service"
        ),
        skill_action=_string(interfaces["skill_action"], "interfaces.skill_action"),
        skill_state_service=_string(
            interfaces["skill_state_service"], "interfaces.skill_state_service"
        ),
        safety_status_topic=_string(
            interfaces["safety_status_topic"], "interfaces.safety_status_topic"
        ),
        safety_monitor_status_topic=_string(
            interfaces["safety_monitor_status_topic"], "interfaces.safety_monitor_status_topic"
        ),
        diagnostics_topic=_string(interfaces["diagnostics_topic"], "interfaces.diagnostics_topic"),
        status_topic=_string(interfaces["status_topic"], "interfaces.status_topic"),
        bt_snapshot_service=_string(
            interfaces["bt_snapshot_service"], "interfaces.bt_snapshot_service"
        ),
    )
    options_cfg = ExecutiveOptionsConfig(
        max_instruction_chars=_integer(
            options["max_instruction_chars"],
            "options.max_instruction_chars",
            minimum=1,
            maximum=4000,
        ),
        allowed_scene_freshness=_string_list(
            options["allowed_scene_freshness"], "options.allowed_scene_freshness"
        ),
        require_planning_usable=_boolean(
            options["require_planning_usable"], "options.require_planning_usable"
        ),
        reject_recorded_scene=_boolean(
            options["reject_recorded_scene"], "options.reject_recorded_scene"
        ),
        default_resource_profile=_string(
            options["default_resource_profile"], "options.default_resource_profile"
        ),
        allowed_resource_profiles=_string_list(
            options["allowed_resource_profiles"], "options.allowed_resource_profiles"
        ),
        max_scene_observation_age_sim_s=_number(
            options["max_scene_observation_age_sim_s"],
            "options.max_scene_observation_age_sim_s",
            minimum=0.0,
        ),
        max_scene_observation_age_wall_s=_number(
            options["max_scene_observation_age_wall_s"],
            "options.max_scene_observation_age_wall_s",
            minimum=0.0,
        ),
        max_safety_status_age_s=_number(
            options["max_safety_status_age_s"], "options.max_safety_status_age_s", minimum=0.1
        ),
        require_safety_monitor_status=_boolean(
            options["require_safety_monitor_status"], "options.require_safety_monitor_status"
        ),
        max_skill_timeout_s=_number(
            options["max_skill_timeout_s"], "options.max_skill_timeout_s", minimum=1.0
        ),
        max_planning_attempts=_integer(
            options["max_planning_attempts"], "options.max_planning_attempts", minimum=1, maximum=10
        ),
        max_initial_observation_attempts=_integer(
            options["max_initial_observation_attempts"],
            "options.max_initial_observation_attempts",
            minimum=1,
            maximum=10,
        ),
        allow_perception_pose_motion=_boolean(
            options["allow_perception_pose_motion"], "options.allow_perception_pose_motion"
        ),
        max_perception_pose_moves=_integer(
            options["max_perception_pose_moves"],
            "options.max_perception_pose_moves",
            minimum=0,
            maximum=4,
        ),
        held_grasp_visual_verification=_boolean(
            options["held_grasp_visual_verification"],
            "options.held_grasp_visual_verification",
        ),
    )
    budgets_cfg = ExecutiveBudgetsConfig(
        task_wall_timeout_s=_number(
            budgets["task_wall_timeout_s"], "budgets.task_wall_timeout_s", minimum=1.0
        ),
        task_sim_time_limit_s=_number(
            budgets["task_sim_time_limit_s"], "budgets.task_sim_time_limit_s", minimum=0.0
        ),
        max_executed_steps=_integer(
            budgets["max_executed_steps"], "budgets.max_executed_steps", minimum=1
        ),
        max_retries_per_step=_integer(
            budgets["max_retries_per_step"], "budgets.max_retries_per_step", minimum=0
        ),
        max_grasp_alternatives=_integer(
            budgets["max_grasp_alternatives"], "budgets.max_grasp_alternatives", minimum=0
        ),
        max_scene_refresh_requests=_integer(
            budgets["max_scene_refresh_requests"],
            "budgets.max_scene_refresh_requests",
            minimum=0,
        ),
        max_motion_replans=_integer(
            budgets["max_motion_replans"], "budgets.max_motion_replans", minimum=0
        ),
        max_symbolic_replans=_integer(
            budgets["max_symbolic_replans"], "budgets.max_symbolic_replans", minimum=0
        ),
        max_total_recovery_actions=_integer(
            budgets["max_total_recovery_actions"],
            "budgets.max_total_recovery_actions",
            minimum=0,
        ),
        action_cancel_timeout_s=_number(
            budgets["action_cancel_timeout_s"], "budgets.action_cancel_timeout_s", minimum=0.1
        ),
        planning_timeout_s=_number(
            budgets["planning_timeout_s"], "budgets.planning_timeout_s", minimum=1.0
        ),
        scene_refresh_timeout_s=_number(
            budgets["scene_refresh_timeout_s"], "budgets.scene_refresh_timeout_s", minimum=1.0
        ),
        goal_verification_timeout_s=_number(
            budgets["goal_verification_timeout_s"],
            "budgets.goal_verification_timeout_s",
            minimum=1.0,
        ),
        tick_period_s=_number(budgets["tick_period_s"], "budgets.tick_period_s", minimum=0.001),
        max_bt_ticks=_integer(budgets["max_bt_ticks"], "budgets.max_bt_ticks", minimum=1),
        retry_backoff_s=_number(budgets["retry_backoff_s"], "budgets.retry_backoff_s", minimum=0.0),
    )
    ablations_cfg = ExecutiveAblationsConfig(
        recovery_enabled=_boolean(ablations["recovery_enabled"], "ablations.recovery_enabled"),
        closed_loop_verification=_boolean(
            ablations["closed_loop_verification"], "ablations.closed_loop_verification"
        ),
        validator_enabled=_boolean(ablations["validator_enabled"], "ablations.validator_enabled"),
    )
    recovery_cfg = ExecutiveRecoveryConfig(
        fatal_outcomes=_string_list(recovery["fatal_outcomes"], "recovery.fatal_outcomes"),
        default_chain=_string_list(recovery["default_chain"], "recovery.default_chain"),
        chains=chains,
    )
    termination_cfg = ExecutiveTerminationConfig(
        authorized_actions=_string_list(
            termination["authorized_actions"],
            "termination.authorized_actions",
            allow_empty=True,
        ),
        only_when_holding=_boolean(
            termination["only_when_holding"], "termination.only_when_holding"
        ),
        require_nominal_safety=_boolean(
            termination["require_nominal_safety"], "termination.require_nominal_safety"
        ),
        require_fresh_scene=_boolean(
            termination["require_fresh_scene"], "termination.require_fresh_scene"
        ),
        max_holding_fallback_retreats=_integer(
            termination["max_holding_fallback_retreats"],
            "termination.max_holding_fallback_retreats",
            minimum=0,
            maximum=4,
        ),
    )
    verification_cfg = ExecutiveVerificationConfig(
        min_geometry_quality=_number(
            verification["min_geometry_quality"],
            "verification.min_geometry_quality",
            minimum=0.0,
            maximum=1.0,
        ),
        position_tolerance_m=_number(
            verification["position_tolerance_m"], "verification.position_tolerance_m", minimum=0.0
        ),
        relationship_tolerance_m=_number(
            verification["relationship_tolerance_m"],
            "verification.relationship_tolerance_m",
            minimum=0.0,
        ),
        lift_min_vertical_m=_number(
            verification["lift_min_vertical_m"], "verification.lift_min_vertical_m", minimum=0.0
        ),
        protected_object_displacement_tolerance_m=_number(
            verification["protected_object_displacement_tolerance_m"],
            "verification.protected_object_displacement_tolerance_m",
            minimum=0.0,
        ),
        region_containment_min_fraction=_number(
            verification["region_containment_min_fraction"],
            "verification.region_containment_min_fraction",
            minimum=0.0,
            maximum=1.0,
        ),
        container_inside_min_fraction=_number(
            verification["container_inside_min_fraction"],
            "verification.container_inside_min_fraction",
            minimum=0.0,
            maximum=1.0,
        ),
        support_overlap_min_fraction=_number(
            verification["support_overlap_min_fraction"],
            "verification.support_overlap_min_fraction",
            minimum=0.0,
            maximum=1.0,
        ),
        stack_height_tolerance_m=_number(
            verification["stack_height_tolerance_m"],
            "verification.stack_height_tolerance_m",
            minimum=0.0,
        ),
        max_final_refresh_attempts=_integer(
            verification["max_final_refresh_attempts"],
            "verification.max_final_refresh_attempts",
            minimum=0,
            maximum=4,
        ),
        fresh_scene_required=_boolean(
            verification["fresh_scene_required"], "verification.fresh_scene_required"
        ),
        require_both_safety_statuses=_boolean(
            verification["require_both_safety_statuses"],
            "verification.require_both_safety_statuses",
        ),
    )
    tracing_cfg = ExecutiveTracingConfig(
        enabled=_boolean(tracing["enabled"], "tracing.enabled"),
        directory=_path_string(tracing["directory"], "tracing.directory"),
        snapshot_directory=_path_string(
            tracing["snapshot_directory"], "tracing.snapshot_directory"
        ),
    )
    node_cfg = ExecutiveNodeConfig(
        tick_period_s=_number(node["tick_period_s"], "node.tick_period_s", minimum=0.001),
        service_call_timeout_s=_number(
            node["service_call_timeout_s"], "node.service_call_timeout_s", minimum=0.1
        ),
        scene_fetch_timeout_s=_number(
            node["scene_fetch_timeout_s"], "node.scene_fetch_timeout_s", minimum=0.1
        ),
        status_publish_period_s=_number(
            node["status_publish_period_s"], "node.status_publish_period_s", minimum=0.05
        ),
        shutdown_timeout_s=_number(
            node["shutdown_timeout_s"], "node.shutdown_timeout_s", minimum=0.1
        ),
    )
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    config_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return ExecutiveConfig(
        schema_version=1,
        files=files_cfg,
        interfaces=interfaces_cfg,
        options=options_cfg,
        budgets=budgets_cfg,
        ablations=ablations_cfg,
        recovery=recovery_cfg,
        termination=termination_cfg,
        verification=verification_cfg,
        tracing=tracing_cfg,
        node=node_cfg,
        config_path=str(path.resolve()),
        config_hash=config_hash,
    )


__all__ = [
    "ExecutiveConfig",
    "ExecutiveConfigError",
    "ExecutiveRecoveryConfig",
    "KNOWN_FAILURE_CODES",
    "RECOVERY_ACTIONS",
    "load_executive_config",
    "validate_executive_config_data",
]
