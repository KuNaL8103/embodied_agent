"""Loading and strict validation of manipulation-skill configuration."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class SkillsConfigError(ValueError):
    """Raised when config/skills.yaml is missing or invalid."""


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SkillsConfigError(f"configuration file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SkillsConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SkillsConfigError(f"top-level YAML mapping expected in {path}")
    return data


def _require(mapping: Any, keys: tuple[str, ...], context: str) -> None:
    if not isinstance(mapping, dict):
        raise SkillsConfigError(f"{context} must be a mapping")
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise SkillsConfigError(f"{context} is missing required keys: {', '.join(missing)}")


def _number(value: Any, context: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SkillsConfigError(f"{context} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise SkillsConfigError(f"{context} must be finite")
    if minimum is not None and number < float(minimum):
        raise SkillsConfigError(f"{context} must be >= {minimum}")
    return number


def _positive(value: Any, context: str) -> float:
    number = _number(value, context)
    if number <= 0.0:
        raise SkillsConfigError(f"{context} must be > 0")
    return number


def _boolean(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise SkillsConfigError(f"{context} must be a boolean")
    return value


def _string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SkillsConfigError(f"{context} must be a non-empty string")
    return value.strip()


def _string_list(value: Any, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise SkillsConfigError(f"{context} must be a list of non-empty strings")
    return tuple(v.strip() for v in value)


def _number_list(value: Any, context: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise SkillsConfigError(f"{context} must be a non-empty numeric list")
    return tuple(_number(v, f"{context}[{i}]") for i, v in enumerate(value))


def find_project_root(start: Path | None = None) -> Path:
    if start is not None:
        candidate = Path(start).resolve()
        if (candidate / "config").is_dir():
            return candidate
        for parent in candidate.parents:
            if (parent / "config").is_dir():
                return parent
    env = os.environ.get("EMBODIED_AGENT_ROOT")
    if env and (Path(env) / "config").is_dir():
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config").is_dir():
            return parent
    raise SkillsConfigError("could not locate repository config directory")


def default_config_dir() -> Path:
    env = os.environ.get("EMBODIED_AGENT_ROOT")
    if env:
        candidate = Path(env) / "config"
        if (candidate / "skills.yaml").is_file():
            return candidate.resolve()
    try:
        candidate = find_project_root() / "config"
        if (candidate / "skills.yaml").is_file():
            return candidate.resolve()
    except SkillsConfigError:
        pass
    here = Path(__file__).resolve()
    for parent in here.parents:
        for candidate in (parent / "config", parent / "share" / "embodied_skills" / "config"):
            if (candidate / "skills.yaml").is_file():
                return candidate.resolve()
    raise SkillsConfigError(
        "could not locate skills.yaml; set EMBODIED_AGENT_ROOT or pass config_dir"
    )


@dataclass(frozen=True)
class FrameConfig:
    world_frame: str
    robot_base_frame: str
    tcp_frame: str


@dataclass(frozen=True)
class TimeoutsConfig:
    default_skill_timeout_s: float
    max_skill_timeout_s: float
    scene_refresh_timeout_s: float
    planning_timeout_s: float
    ik_timeout_s: float
    execution_wall_margin_s: float
    settle_time_s: float
    gripper_timeout_s: float


@dataclass(frozen=True)
class GripperSkillConfig:
    max_width_m: float
    closed_pad_gap_m: float
    open_width_m: float
    open_tolerance_m: float
    min_approach_side_clearance_m: float
    approach_side_clearance_m: float
    max_graspable_width_m: float
    close_position_m: float
    close_max_effort_n: float
    contact_effort_min_n: float
    width_consistent_tolerance_m: float
    release_min_width_m: float
    min_grasp_width_m: float
    finger_pad_vertical_half_extent_m: float
    finger_pad_half_width_m: float
    finger_tool_envelope_half_extent_m: float
    finger_outer_extent_m: float


@dataclass(frozen=True)
class GraspConfig:
    top_down_depth_below_top_m: float
    max_depth_fraction_of_height: float
    min_pad_support_clearance_m: float
    pre_grasp_standoff_m: float
    approach_translation_step_m: float
    approach_orientation_step_rad: float
    approach_max_joint_step_rad: float
    max_candidates: int
    min_score: float
    top_down_preference: float
    side_preference: float
    neighbor_clearance_target_m: float
    min_clearance_margin_m: float
    min_lift_clearance_m: float
    max_position_uncertainty_m: float
    max_dimension_uncertainty_m: float
    normal_alignment_threshold: float
    scoring_weights: dict[str, float]
    top_down_yaw_offsets_rad: tuple[float, ...]
    symmetric_yaw_offsets_rad: tuple[float, ...]
    side_grasp_enabled: bool
    side_height_fraction: float
    side_pre_standoff_m: float


@dataclass(frozen=True)
class PickConfig:
    lift_height_m: float
    breakaway_height_m: float
    min_verified_lift_m: float
    slip_width_delta_m: float
    verification_radius_m: float
    visual_height_tolerance_m: float
    visual_xy_tolerance_m: float


@dataclass(frozen=True)
class PlaceConfig:
    pre_place_standoff_m: float
    post_release_retreat_m: float
    table_release_gap_m: float
    container_release_gap_m: float
    support_release_gap_m: float
    position_tolerance_m: float
    height_tolerance_m: float
    container_fit_margin_m: float
    container_wall_clearance_m: float
    support_min_overlap_fraction: float
    stack_min_overlap_fraction: float
    stack_com_margin_m: float
    stack_max_center_offset_m: float
    table_edge_margin_m: float
    relative_gap_m: float
    relative_relation_tolerance_m: float
    verification_radius_m: float
    container_containment_min_fraction: float
    support_height_tolerance_m: float
    stack_verification_height_tolerance_m: float
    release_width_increment_m: float
    release_min_width_increment_m: float
    release_min_measured_increment_m: float


@dataclass(frozen=True)
class PushConfig:
    approach_gap_m: float
    gripper_width_m: float
    contact_gap_m: float
    tool_half_extent_x_m: float
    tool_half_extent_y_m: float
    tool_contact_gap_m: float
    contact_height_above_support_m: float
    min_contact_height_above_support_m: float
    max_displacement_m: float
    min_displacement_m: float
    corridor_margin_m: float
    speed_scale: float
    position_tolerance_m: float
    lateral_tolerance_m: float
    retreat_distance_m: float
    pre_contact_planning_timeout_s: float
    push_planning_timeout_s: float
    max_adjacent_object_motion_m: float


@dataclass(frozen=True)
class ReachConfig:
    position_tolerance_m: float
    orientation_tolerance_rad: float


@dataclass(frozen=True)
class RetreatConfig:
    default_distance_m: float
    translation_step_m: float
    max_joint_step_rad: float


@dataclass(frozen=True)
class SceneSessionConfig:
    allowed_freshness: tuple[str, ...]
    reject_reset_generation_change: bool
    reject_unexpected_object_motion: bool
    unexpected_motion_threshold_m: float
    relocation_match_radius_m: float
    relocation_id_radius_m: float
    composite_carried_over_padding_m: float
    carried_extra_padding_m: float
    carried_uncertainty_scale: float
    composite_max_carried_over_objects: int
    query_max_objects: int
    max_observation_age_sim_s: float
    max_observation_age_wall_s: float
    default_refresh_mode: str
    inventory_fallback_queries: tuple[str, ...]


@dataclass(frozen=True)
class HoldingConfig:
    require_attachment_for_motion: bool
    detach_on_reset: bool
    preserve_uncertain_attachment_on_estop: bool


@dataclass(frozen=True)
class MotionSkillsConfig:
    use_direct_when_valid: bool
    rrt_seed: int
    rrt_simplify: bool
    trajectory_execution_margin_s: float
    arm_allowed_contact_links: tuple[str, ...]


@dataclass(frozen=True)
class TraceConfig:
    enabled: bool
    root_dir: str
    include_candidate_details: bool


@dataclass(frozen=True)
class InterfaceConfig:
    action_name: str
    catalog_path: str
    max_active_skills: int
    default_timeout_s: float


@dataclass(frozen=True)
class PoseConfig:
    home_arm_rad: tuple[float, ...]
    perception_arm_rad: tuple[float, ...]


@dataclass(frozen=True)
class SkillsConfig:
    schema_version: int
    frames: FrameConfig
    poses: PoseConfig
    timeouts: TimeoutsConfig
    gripper: GripperSkillConfig
    grasp: GraspConfig
    pick: PickConfig
    place: PlaceConfig
    push: PushConfig
    reach: ReachConfig
    retreat: RetreatConfig
    scene: SceneSessionConfig
    holding: HoldingConfig
    motion: MotionSkillsConfig
    trace: TraceConfig
    interface: InterfaceConfig
    config_path: str
    config_hash: str
    raw: dict[str, Any] = field(default_factory=dict)


def _parse_grasp(block: dict[str, Any]) -> GraspConfig:
    _require(
        block,
        (
            "top_down_depth_below_top_m",
            "max_depth_fraction_of_height",
            "min_pad_support_clearance_m",
            "pre_grasp_standoff_m",
            "approach_translation_step_m",
            "approach_orientation_step_rad",
            "approach_max_joint_step_rad",
            "max_candidates",
            "min_score",
            "top_down_preference",
            "side_preference",
            "neighbor_clearance_target_m",
            "min_clearance_margin_m",
            "min_lift_clearance_m",
            "max_position_uncertainty_m",
            "max_dimension_uncertainty_m",
            "normal_alignment_threshold",
            "scoring_weights",
            "top_down_yaw_offsets_rad",
            "symmetric_yaw_offsets_rad",
            "side_grasp_enabled",
            "side_height_fraction",
            "side_pre_standoff_m",
        ),
        "manipulation_skills.grasp",
    )
    weights_raw = block["scoring_weights"]
    _require(
        weights_raw,
        (
            "width_fit",
            "opening_margin",
            "centrality",
            "surface_alignment",
            "approach",
            "geometry_confidence",
            "pose_uncertainty",
            "neighbor_clearance",
            "support_clearance",
            "ik_reachability",
            "collision_feasibility",
        ),
        "grasp.scoring_weights",
    )
    weights = {
        str(k): _number(v, f"grasp.scoring_weights.{k}", minimum=0.0)
        for k, v in weights_raw.items()
    }
    if abs(sum(weights.values()) - 1.0) > 1e-6:
        raise SkillsConfigError("grasp.scoring_weights must sum to 1.0")
    min_score = _number(block["min_score"], "grasp.min_score", minimum=0.0)
    if min_score > 1.0:
        raise SkillsConfigError("grasp.min_score must be <= 1.0")
    max_candidates = int(block["max_candidates"])
    if max_candidates <= 0:
        raise SkillsConfigError("grasp.max_candidates must be positive")
    normal_threshold = _number(
        block["normal_alignment_threshold"], "grasp.normal_alignment_threshold", minimum=0.0
    )
    if normal_threshold > 1.0:
        raise SkillsConfigError("grasp.normal_alignment_threshold must be <= 1.0")
    return GraspConfig(
        top_down_depth_below_top_m=_positive(
            block["top_down_depth_below_top_m"], "grasp.top_down_depth_below_top_m"
        ),
        max_depth_fraction_of_height=_positive(
            block["max_depth_fraction_of_height"], "grasp.max_depth_fraction_of_height"
        ),
        min_pad_support_clearance_m=_number(
            block["min_pad_support_clearance_m"], "grasp.min_pad_support_clearance_m", minimum=0.0
        ),
        pre_grasp_standoff_m=_positive(block["pre_grasp_standoff_m"], "grasp.pre_grasp_standoff_m"),
        approach_translation_step_m=_positive(
            block["approach_translation_step_m"], "grasp.approach_translation_step_m"
        ),
        approach_orientation_step_rad=_positive(
            block["approach_orientation_step_rad"], "grasp.approach_orientation_step_rad"
        ),
        approach_max_joint_step_rad=_positive(
            block["approach_max_joint_step_rad"], "grasp.approach_max_joint_step_rad"
        ),
        max_candidates=max_candidates,
        min_score=min_score,
        top_down_preference=_number(
            block["top_down_preference"], "grasp.top_down_preference", minimum=0.0
        ),
        side_preference=_number(block["side_preference"], "grasp.side_preference", minimum=0.0),
        neighbor_clearance_target_m=_positive(
            block["neighbor_clearance_target_m"], "grasp.neighbor_clearance_target_m"
        ),
        min_clearance_margin_m=_number(
            block["min_clearance_margin_m"], "grasp.min_clearance_margin_m", minimum=0.0
        ),
        min_lift_clearance_m=_number(
            block["min_lift_clearance_m"], "grasp.min_lift_clearance_m", minimum=0.0
        ),
        max_position_uncertainty_m=_positive(
            block["max_position_uncertainty_m"], "grasp.max_position_uncertainty_m"
        ),
        max_dimension_uncertainty_m=_positive(
            block["max_dimension_uncertainty_m"], "grasp.max_dimension_uncertainty_m"
        ),
        normal_alignment_threshold=normal_threshold,
        scoring_weights=weights,
        top_down_yaw_offsets_rad=_number_list(
            block["top_down_yaw_offsets_rad"], "grasp.top_down_yaw_offsets_rad"
        ),
        symmetric_yaw_offsets_rad=_number_list(
            block["symmetric_yaw_offsets_rad"], "grasp.symmetric_yaw_offsets_rad"
        ),
        side_grasp_enabled=_boolean(block["side_grasp_enabled"], "grasp.side_grasp_enabled"),
        side_height_fraction=_number(
            block["side_height_fraction"], "grasp.side_height_fraction", minimum=0.0
        ),
        side_pre_standoff_m=_positive(block["side_pre_standoff_m"], "grasp.side_pre_standoff_m"),
    )


def _parse(block: dict[str, Any]) -> dict[str, Any]:
    _require(
        block,
        (
            "schema_version",
            "frames",
            "poses",
            "timeouts",
            "gripper",
            "grasp",
            "pick",
            "place",
            "push",
            "reach",
            "retreat",
            "scene",
            "holding",
            "motion",
            "trace",
            "interface",
        ),
        "manipulation_skills",
    )
    if int(block["schema_version"]) != 1:
        raise SkillsConfigError("manipulation_skills.schema_version must be 1")
    frames_raw = block["frames"]
    _require(frames_raw, ("world_frame", "robot_base_frame", "tcp_frame"), "frames")
    frames = FrameConfig(
        world_frame=_string(frames_raw["world_frame"], "frames.world_frame"),
        robot_base_frame=_string(frames_raw["robot_base_frame"], "frames.robot_base_frame"),
        tcp_frame=_string(frames_raw["tcp_frame"], "frames.tcp_frame"),
    )
    pose_raw = block["poses"]
    _require(pose_raw, ("home_arm_rad", "perception_arm_rad"), "poses")
    home_pose = _number_list(pose_raw["home_arm_rad"], "poses.home_arm_rad")
    perception_pose = _number_list(pose_raw["perception_arm_rad"], "poses.perception_arm_rad")
    if len(home_pose) != 7 or len(perception_pose) != 7:
        raise SkillsConfigError("poses arm joint lists must contain seven values")
    poses = PoseConfig(home_arm_rad=home_pose, perception_arm_rad=perception_pose)
    t_raw = block["timeouts"]
    _require(
        t_raw,
        (
            "default_skill_timeout_s",
            "max_skill_timeout_s",
            "scene_refresh_timeout_s",
            "planning_timeout_s",
            "ik_timeout_s",
            "execution_wall_margin_s",
            "settle_time_s",
            "gripper_timeout_s",
        ),
        "timeouts",
    )
    timeouts = TimeoutsConfig(
        default_skill_timeout_s=_positive(
            t_raw["default_skill_timeout_s"], "timeouts.default_skill_timeout_s"
        ),
        max_skill_timeout_s=_positive(t_raw["max_skill_timeout_s"], "timeouts.max_skill_timeout_s"),
        scene_refresh_timeout_s=_positive(
            t_raw["scene_refresh_timeout_s"], "timeouts.scene_refresh_timeout_s"
        ),
        planning_timeout_s=_positive(t_raw["planning_timeout_s"], "timeouts.planning_timeout_s"),
        ik_timeout_s=_positive(t_raw["ik_timeout_s"], "timeouts.ik_timeout_s"),
        execution_wall_margin_s=_number(
            t_raw["execution_wall_margin_s"], "timeouts.execution_wall_margin_s", minimum=0.0
        ),
        settle_time_s=_number(t_raw["settle_time_s"], "timeouts.settle_time_s", minimum=0.0),
        gripper_timeout_s=_positive(t_raw["gripper_timeout_s"], "timeouts.gripper_timeout_s"),
    )
    if timeouts.default_skill_timeout_s > timeouts.max_skill_timeout_s:
        raise SkillsConfigError("default_skill_timeout_s must not exceed max_skill_timeout_s")

    g_raw = block["gripper"]
    _require(
        g_raw,
        (
            "max_width_m",
            "closed_pad_gap_m",
            "open_width_m",
            "open_tolerance_m",
            "min_approach_side_clearance_m",
            "approach_side_clearance_m",
            "max_graspable_width_m",
            "close_position_m",
            "close_max_effort_n",
            "contact_effort_min_n",
            "width_consistent_tolerance_m",
            "release_min_width_m",
            "min_grasp_width_m",
            "finger_pad_vertical_half_extent_m",
            "finger_pad_half_width_m",
            "finger_tool_envelope_half_extent_m",
            "finger_outer_extent_m",
        ),
        "gripper",
    )
    gripper = GripperSkillConfig(
        max_width_m=_positive(g_raw["max_width_m"], "gripper.max_width_m"),
        closed_pad_gap_m=_number(
            g_raw["closed_pad_gap_m"], "gripper.closed_pad_gap_m", minimum=0.0
        ),
        open_width_m=_number(g_raw["open_width_m"], "gripper.open_width_m", minimum=0.0),
        open_tolerance_m=_positive(g_raw["open_tolerance_m"], "gripper.open_tolerance_m"),
        min_approach_side_clearance_m=_number(
            g_raw["min_approach_side_clearance_m"],
            "gripper.min_approach_side_clearance_m",
            minimum=0.0,
        ),
        approach_side_clearance_m=_number(
            g_raw["approach_side_clearance_m"], "gripper.approach_side_clearance_m", minimum=0.0
        ),
        max_graspable_width_m=_positive(
            g_raw["max_graspable_width_m"], "gripper.max_graspable_width_m"
        ),
        close_position_m=_number(
            g_raw["close_position_m"], "gripper.close_position_m", minimum=0.0
        ),
        close_max_effort_n=_number(
            g_raw["close_max_effort_n"], "gripper.close_max_effort_n", minimum=0.0
        ),
        contact_effort_min_n=_number(
            g_raw["contact_effort_min_n"], "gripper.contact_effort_min_n", minimum=0.0
        ),
        width_consistent_tolerance_m=_positive(
            g_raw["width_consistent_tolerance_m"], "gripper.width_consistent_tolerance_m"
        ),
        release_min_width_m=_number(
            g_raw["release_min_width_m"], "gripper.release_min_width_m", minimum=0.0
        ),
        min_grasp_width_m=_number(
            g_raw["min_grasp_width_m"], "gripper.min_grasp_width_m", minimum=0.0
        ),
        finger_pad_vertical_half_extent_m=_positive(
            g_raw["finger_pad_vertical_half_extent_m"],
            "gripper.finger_pad_vertical_half_extent_m",
        ),
        finger_pad_half_width_m=_positive(
            g_raw["finger_pad_half_width_m"], "gripper.finger_pad_half_width_m"
        ),
        finger_tool_envelope_half_extent_m=_positive(
            g_raw["finger_tool_envelope_half_extent_m"],
            "gripper.finger_tool_envelope_half_extent_m",
        ),
        finger_outer_extent_m=_positive(
            g_raw["finger_outer_extent_m"], "gripper.finger_outer_extent_m"
        ),
    )
    max_gap = gripper.max_width_m + gripper.closed_pad_gap_m
    expected_max = max_gap - 2.0 * gripper.min_approach_side_clearance_m
    if abs(expected_max - gripper.max_graspable_width_m) > 0.005:
        raise SkillsConfigError(
            "gripper.max_graspable_width_m is inconsistent with max_width_m, "
            "closed_pad_gap_m and min_approach_side_clearance_m"
        )
    if gripper.open_width_m > gripper.max_width_m:
        raise SkillsConfigError("gripper.open_width_m must not exceed max_width_m")
    if gripper.close_position_m > gripper.open_width_m:
        raise SkillsConfigError("gripper.close_position_m must not exceed open_width_m")

    grasp = _parse_grasp(block["grasp"])

    p_raw = block["pick"]
    _require(
        p_raw,
        (
            "lift_height_m",
            "breakaway_height_m",
            "min_verified_lift_m",
            "slip_width_delta_m",
            "verification_radius_m",
            "visual_height_tolerance_m",
            "visual_xy_tolerance_m",
        ),
        "pick",
    )
    pick = PickConfig(
        lift_height_m=_positive(p_raw["lift_height_m"], "pick.lift_height_m"),
        breakaway_height_m=_positive(p_raw["breakaway_height_m"], "pick.breakaway_height_m"),
        min_verified_lift_m=_number(
            p_raw["min_verified_lift_m"], "pick.min_verified_lift_m", minimum=0.0
        ),
        slip_width_delta_m=_positive(p_raw["slip_width_delta_m"], "pick.slip_width_delta_m"),
        verification_radius_m=_positive(
            p_raw["verification_radius_m"], "pick.verification_radius_m"
        ),
        visual_height_tolerance_m=_positive(
            p_raw["visual_height_tolerance_m"], "pick.visual_height_tolerance_m"
        ),
        visual_xy_tolerance_m=_positive(
            p_raw["visual_xy_tolerance_m"], "pick.visual_xy_tolerance_m"
        ),
    )

    pl_raw = block["place"]
    _require(
        pl_raw,
        (
            "pre_place_standoff_m",
            "post_release_retreat_m",
            "table_release_gap_m",
            "container_release_gap_m",
            "support_release_gap_m",
            "position_tolerance_m",
            "height_tolerance_m",
            "container_fit_margin_m",
            "container_wall_clearance_m",
            "support_min_overlap_fraction",
            "stack_min_overlap_fraction",
            "stack_com_margin_m",
            "stack_max_center_offset_m",
            "table_edge_margin_m",
            "relative_gap_m",
            "relative_relation_tolerance_m",
            "verification_radius_m",
            "container_containment_min_fraction",
            "support_height_tolerance_m",
            "stack_verification_height_tolerance_m",
            "release_width_increment_m",
            "release_min_width_increment_m",
            "release_min_measured_increment_m",
        ),
        "place",
    )
    place = PlaceConfig(
        pre_place_standoff_m=_positive(
            pl_raw["pre_place_standoff_m"], "place.pre_place_standoff_m"
        ),
        post_release_retreat_m=_positive(
            pl_raw["post_release_retreat_m"], "place.post_release_retreat_m"
        ),
        table_release_gap_m=_number(
            pl_raw["table_release_gap_m"], "place.table_release_gap_m", minimum=0.0
        ),
        container_release_gap_m=_number(
            pl_raw["container_release_gap_m"], "place.container_release_gap_m", minimum=0.0
        ),
        support_release_gap_m=_number(
            pl_raw["support_release_gap_m"], "place.support_release_gap_m", minimum=0.0
        ),
        position_tolerance_m=_positive(
            pl_raw["position_tolerance_m"], "place.position_tolerance_m"
        ),
        height_tolerance_m=_positive(pl_raw["height_tolerance_m"], "place.height_tolerance_m"),
        container_fit_margin_m=_number(
            pl_raw["container_fit_margin_m"], "place.container_fit_margin_m", minimum=0.0
        ),
        container_wall_clearance_m=_number(
            pl_raw["container_wall_clearance_m"], "place.container_wall_clearance_m", minimum=0.0
        ),
        support_min_overlap_fraction=_number(
            pl_raw["support_min_overlap_fraction"],
            "place.support_min_overlap_fraction",
            minimum=0.0,
        ),
        stack_min_overlap_fraction=_number(
            pl_raw["stack_min_overlap_fraction"], "place.stack_min_overlap_fraction", minimum=0.0
        ),
        stack_com_margin_m=_number(
            pl_raw["stack_com_margin_m"], "place.stack_com_margin_m", minimum=0.0
        ),
        stack_max_center_offset_m=_number(
            pl_raw["stack_max_center_offset_m"], "place.stack_max_center_offset_m", minimum=0.0
        ),
        table_edge_margin_m=_number(
            pl_raw["table_edge_margin_m"], "place.table_edge_margin_m", minimum=0.0
        ),
        relative_gap_m=_number(pl_raw["relative_gap_m"], "place.relative_gap_m", minimum=0.0),
        relative_relation_tolerance_m=_positive(
            pl_raw["relative_relation_tolerance_m"], "place.relative_relation_tolerance_m"
        ),
        verification_radius_m=_positive(
            pl_raw["verification_radius_m"], "place.verification_radius_m"
        ),
        container_containment_min_fraction=_number(
            pl_raw["container_containment_min_fraction"],
            "place.container_containment_min_fraction",
            minimum=0.0,
        ),
        support_height_tolerance_m=_positive(
            pl_raw["support_height_tolerance_m"], "place.support_height_tolerance_m"
        ),
        stack_verification_height_tolerance_m=_positive(
            pl_raw["stack_verification_height_tolerance_m"],
            "place.stack_verification_height_tolerance_m",
        ),
        release_width_increment_m=_positive(
            pl_raw["release_width_increment_m"], "place.release_width_increment_m"
        ),
        release_min_width_increment_m=_positive(
            pl_raw["release_min_width_increment_m"],
            "place.release_min_width_increment_m",
        ),
        release_min_measured_increment_m=_positive(
            pl_raw["release_min_measured_increment_m"],
            "place.release_min_measured_increment_m",
        ),
    )
    for name in (
        "support_min_overlap_fraction",
        "stack_min_overlap_fraction",
        "container_containment_min_fraction",
    ):
        if getattr(place, name) > 1.0:
            raise SkillsConfigError(f"place.{name} must be <= 1.0")

    pu_raw = block["push"]
    _require(
        pu_raw,
        (
            "approach_gap_m",
            "gripper_width_m",
            "contact_gap_m",
            "tool_half_extent_x_m",
            "tool_half_extent_y_m",
            "tool_contact_gap_m",
            "contact_height_above_support_m",
            "min_contact_height_above_support_m",
            "max_displacement_m",
            "min_displacement_m",
            "corridor_margin_m",
            "speed_scale",
            "position_tolerance_m",
            "lateral_tolerance_m",
            "retreat_distance_m",
            "pre_contact_planning_timeout_s",
            "push_planning_timeout_s",
            "max_adjacent_object_motion_m",
        ),
        "push",
    )
    push = PushConfig(
        approach_gap_m=_positive(pu_raw["approach_gap_m"], "push.approach_gap_m"),
        gripper_width_m=_positive(pu_raw["gripper_width_m"], "push.gripper_width_m"),
        contact_gap_m=_number(pu_raw["contact_gap_m"], "push.contact_gap_m", minimum=0.0),
        tool_half_extent_x_m=_positive(pu_raw["tool_half_extent_x_m"], "push.tool_half_extent_x_m"),
        tool_half_extent_y_m=_positive(pu_raw["tool_half_extent_y_m"], "push.tool_half_extent_y_m"),
        tool_contact_gap_m=_number(
            pu_raw["tool_contact_gap_m"], "push.tool_contact_gap_m", minimum=0.0
        ),
        contact_height_above_support_m=_positive(
            pu_raw["contact_height_above_support_m"], "push.contact_height_above_support_m"
        ),
        min_contact_height_above_support_m=_positive(
            pu_raw["min_contact_height_above_support_m"],
            "push.min_contact_height_above_support_m",
        ),
        max_displacement_m=_positive(pu_raw["max_displacement_m"], "push.max_displacement_m"),
        min_displacement_m=_positive(pu_raw["min_displacement_m"], "push.min_displacement_m"),
        corridor_margin_m=_number(
            pu_raw["corridor_margin_m"], "push.corridor_margin_m", minimum=0.0
        ),
        speed_scale=_positive(pu_raw["speed_scale"], "push.speed_scale"),
        position_tolerance_m=_positive(pu_raw["position_tolerance_m"], "push.position_tolerance_m"),
        lateral_tolerance_m=_positive(pu_raw["lateral_tolerance_m"], "push.lateral_tolerance_m"),
        retreat_distance_m=_positive(pu_raw["retreat_distance_m"], "push.retreat_distance_m"),
        pre_contact_planning_timeout_s=_positive(
            pu_raw["pre_contact_planning_timeout_s"], "push.pre_contact_planning_timeout_s"
        ),
        push_planning_timeout_s=_positive(
            pu_raw["push_planning_timeout_s"], "push.push_planning_timeout_s"
        ),
        max_adjacent_object_motion_m=_number(
            pu_raw["max_adjacent_object_motion_m"], "push.max_adjacent_object_motion_m", minimum=0.0
        ),
    )

    r_raw = block["reach"]
    _require(r_raw, ("position_tolerance_m", "orientation_tolerance_rad"), "reach")
    reach = ReachConfig(
        position_tolerance_m=_positive(r_raw["position_tolerance_m"], "reach.position_tolerance_m"),
        orientation_tolerance_rad=_positive(
            r_raw["orientation_tolerance_rad"], "reach.orientation_tolerance_rad"
        ),
    )
    rt_raw = block["retreat"]
    _require(rt_raw, ("default_distance_m", "translation_step_m", "max_joint_step_rad"), "retreat")
    retreat = RetreatConfig(
        default_distance_m=_positive(rt_raw["default_distance_m"], "retreat.default_distance_m"),
        translation_step_m=_positive(rt_raw["translation_step_m"], "retreat.translation_step_m"),
        max_joint_step_rad=_positive(rt_raw["max_joint_step_rad"], "retreat.max_joint_step_rad"),
    )

    s_raw = block["scene"]
    _require(
        s_raw,
        (
            "allowed_freshness",
            "reject_reset_generation_change",
            "reject_unexpected_object_motion",
            "unexpected_motion_threshold_m",
            "relocation_match_radius_m",
            "relocation_id_radius_m",
            "composite_carried_over_padding_m",
            "carried_extra_padding_m",
            "carried_uncertainty_scale",
            "composite_max_carried_over_objects",
            "query_max_objects",
            "max_observation_age_sim_s",
            "max_observation_age_wall_s",
            "default_refresh_mode",
            "inventory_fallback_queries",
        ),
        "scene",
    )
    allowed = _string_list(s_raw["allowed_freshness"], "scene.allowed_freshness")
    if any(v not in ("CURRENT", "STABLE_AGED") for v in allowed):
        raise SkillsConfigError("scene.allowed_freshness values must be CURRENT/STABLE_AGED")
    refresh_mode = _string(s_raw["default_refresh_mode"], "scene.default_refresh_mode").upper()
    if refresh_mode not in ("INVENTORY", "TARGETED"):
        raise SkillsConfigError("scene.default_refresh_mode must be INVENTORY or TARGETED")
    scene = SceneSessionConfig(
        allowed_freshness=allowed,
        reject_reset_generation_change=_boolean(
            s_raw["reject_reset_generation_change"], "scene.reject_reset_generation_change"
        ),
        reject_unexpected_object_motion=_boolean(
            s_raw["reject_unexpected_object_motion"], "scene.reject_unexpected_object_motion"
        ),
        unexpected_motion_threshold_m=_number(
            s_raw["unexpected_motion_threshold_m"],
            "scene.unexpected_motion_threshold_m",
            minimum=0.0,
        ),
        relocation_match_radius_m=_positive(
            s_raw["relocation_match_radius_m"], "scene.relocation_match_radius_m"
        ),
        relocation_id_radius_m=_positive(
            s_raw["relocation_id_radius_m"], "scene.relocation_id_radius_m"
        ),
        composite_carried_over_padding_m=_number(
            s_raw["composite_carried_over_padding_m"],
            "scene.composite_carried_over_padding_m",
            minimum=0.0,
        ),
        carried_extra_padding_m=_number(
            s_raw["carried_extra_padding_m"], "scene.carried_extra_padding_m", minimum=0.0
        ),
        carried_uncertainty_scale=_positive(
            s_raw["carried_uncertainty_scale"], "scene.carried_uncertainty_scale"
        ),
        composite_max_carried_over_objects=int(s_raw["composite_max_carried_over_objects"]),
        query_max_objects=int(s_raw["query_max_objects"]),
        max_observation_age_sim_s=_positive(
            s_raw["max_observation_age_sim_s"], "scene.max_observation_age_sim_s"
        ),
        max_observation_age_wall_s=_positive(
            s_raw["max_observation_age_wall_s"], "scene.max_observation_age_wall_s"
        ),
        default_refresh_mode=refresh_mode,
        inventory_fallback_queries=_string_list(
            s_raw["inventory_fallback_queries"], "scene.inventory_fallback_queries"
        )
        if s_raw["inventory_fallback_queries"]
        else (),
    )
    if scene.composite_max_carried_over_objects <= 0 or scene.query_max_objects <= 0:
        raise SkillsConfigError("scene cache/query limits must be positive")

    h_raw = block["holding"]
    _require(
        h_raw,
        (
            "require_attachment_for_motion",
            "detach_on_reset",
            "preserve_uncertain_attachment_on_estop",
        ),
        "holding",
    )
    holding = HoldingConfig(
        require_attachment_for_motion=_boolean(
            h_raw["require_attachment_for_motion"], "holding.require_attachment_for_motion"
        ),
        detach_on_reset=_boolean(h_raw["detach_on_reset"], "holding.detach_on_reset"),
        preserve_uncertain_attachment_on_estop=_boolean(
            h_raw["preserve_uncertain_attachment_on_estop"],
            "holding.preserve_uncertain_attachment_on_estop",
        ),
    )
    m_raw = block["motion"]
    _require(
        m_raw,
        (
            "use_direct_when_valid",
            "rrt_seed",
            "rrt_simplify",
            "trajectory_execution_margin_s",
            "arm_allowed_contact_links",
        ),
        "motion",
    )
    motion = MotionSkillsConfig(
        use_direct_when_valid=_boolean(
            m_raw["use_direct_when_valid"], "motion.use_direct_when_valid"
        ),
        rrt_seed=int(m_raw["rrt_seed"]),
        rrt_simplify=_boolean(m_raw["rrt_simplify"], "motion.rrt_simplify"),
        trajectory_execution_margin_s=_positive(
            m_raw["trajectory_execution_margin_s"], "motion.trajectory_execution_margin_s"
        ),
        arm_allowed_contact_links=_string_list(
            m_raw["arm_allowed_contact_links"], "motion.arm_allowed_contact_links"
        ),
    )
    tr_raw = block["trace"]
    _require(tr_raw, ("enabled", "root_dir", "include_candidate_details"), "trace")
    trace = TraceConfig(
        enabled=_boolean(tr_raw["enabled"], "trace.enabled"),
        root_dir=_string(tr_raw["root_dir"], "trace.root_dir"),
        include_candidate_details=_boolean(
            tr_raw["include_candidate_details"], "trace.include_candidate_details"
        ),
    )
    i_raw = block["interface"]
    _require(
        i_raw,
        ("action_name", "catalog_path", "max_active_skills", "default_timeout_s"),
        "interface",
    )
    interface = InterfaceConfig(
        action_name=_string(i_raw["action_name"], "interface.action_name"),
        catalog_path=_string(i_raw["catalog_path"], "interface.catalog_path"),
        max_active_skills=int(i_raw["max_active_skills"]),
        default_timeout_s=_positive(i_raw["default_timeout_s"], "interface.default_timeout_s"),
    )
    if interface.max_active_skills < 1:
        raise SkillsConfigError("interface.max_active_skills must be >= 1")
    return {
        "frames": frames,
        "poses": poses,
        "timeouts": timeouts,
        "gripper": gripper,
        "grasp": grasp,
        "pick": pick,
        "place": place,
        "push": push,
        "reach": reach,
        "retreat": retreat,
        "scene": scene,
        "holding": holding,
        "motion": motion,
        "trace": trace,
        "interface": interface,
    }


def load_skills_config(
    config_dir: Path | str | None = None,
    *,
    config_file: Path | str | None = None,
) -> SkillsConfig:
    if config_file is not None:
        path = Path(config_file)
        data = _load_yaml(path)
    else:
        base = Path(config_dir) if config_dir is not None else default_config_dir()
        path = base / "skills.yaml"
        data = _load_yaml(path)
    if "manipulation_skills" in data:
        block = data["manipulation_skills"]
    else:
        block = data
    parsed = _parse(block)
    canonical = json.dumps(block, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256()
    digest.update(path.name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(canonical.encode("utf-8"))
    return SkillsConfig(
        schema_version=int(block["schema_version"]),
        config_path=str(path.resolve()),
        config_hash=digest.hexdigest(),
        raw=dict(block),
        **parsed,
    )
