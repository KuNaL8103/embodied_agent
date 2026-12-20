#!/usr/bin/env python3
"""Controlled in-process physical integration fixture for manipulation skills.

This validation-only fixture uses privileged simulator ground truth to build
exact perceived-equivalent scene geometry and a test execution transport over
SimWorld. It is explicitly NOT autonomous perception-driven manipulation; it is
used for Stage B physical integration checks of real gripper/contact physics,
IK/collision planning, holding state, attachments, placement and push behavior.
"""

# ruff: noqa: E402

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "src/embodied_skills",
    "src/embodied_sim",
    "src/embodied_motion",
    "src/embodied_scene",
    "src/embodied_perception",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

from embodied_motion.planning_types import (  # noqa: E402
    ExecutionResult,
    ExecutionStatus,
    TimedTrajectory,
)
from embodied_motion.trajectory_validation import TrajectoryValidator  # noqa: E402
from embodied_scene.configuration import load_scene_config  # noqa: E402
from embodied_scene.geometry import RigidTransform  # noqa: E402
from embodied_scene.graph import (  # noqa: E402
    InteriorGeometryModel,
    ObjectNodeModel,
    SceneGraphModel,
    SceneMetadataModel,
    SpatialRelationModel,
    TablePlaneModel,
)
from embodied_scene.objects import InteriorGeometry  # noqa: E402
from embodied_scene.relations import SpatialObject, compute_spatial_relations  # noqa: E402
from embodied_sim.configuration import load_robot_config  # noqa: E402
from embodied_sim.privileged import GroundTruthProvider  # noqa: E402
from embodied_sim.sim_world import SimWorld  # noqa: E402
from embodied_sim.trajectory_controller import TrajectoryPoint  # noqa: E402
from embodied_skills.configuration import load_skills_config  # noqa: E402
from embodied_skills.context import (  # noqa: E402
    CancelToken,
    GripperFeedback,
    RobotSnapshot,
    SafetyState,
    SceneRefreshOutcome,
    SkillContext,
)
from embodied_skills.holding import HoldingStateManager  # noqa: E402
from embodied_skills.motion_backend import LocalMotionBackend  # noqa: E402
from embodied_skills.pose_utils import footprint_containment_fraction  # noqa: E402
from embodied_skills.scene_state import SkillSceneSession  # noqa: E402

FIXTURE_DISCLOSURE = (
    "Controlled physical integration fixture using exact privileged fixture geometry "
    "and in-process SimWorld execution. This is not autonomous perception-driven manipulation."
)


class DirectSimTransport:
    """Test-only MotionTransport backed directly by SimWorld controllers."""

    def __init__(self, world: SimWorld, *, robot_cfg: Any, motion_cfg: Any) -> None:
        self.world = world
        self.robot_cfg = robot_cfg
        self.motion_cfg = motion_cfg
        self.validator = TrajectoryValidator(robot_cfg, motion_cfg)
        self._goal_counter = 0
        self._start_generation = int(world.reset_generation)

    def robot_snapshot(self) -> RobotSnapshot:
        state = self.world.robot_state_snapshot()
        return RobotSnapshot(
            arm_q=tuple(float(v) for v in state.arm_positions),
            gripper_width_m=float(self.world.gripper_width_m()),
            timestamp_s=float(self.world.sim_time_s),
            reset_generation=int(self.world.reset_generation),
            valid=True,
            message="ok",
        )

    def safety_state(self) -> SafetyState:
        snapshot = self.world.safety.snapshot()
        return SafetyState(
            state=str(snapshot.state),
            estop_engaged=bool(snapshot.estop_engaged),
            active_faults=tuple(str(v) for v in snapshot.active_faults),
            message=str(snapshot.message),
            timestamp_monotonic_s=time.monotonic(),
        )

    def _step_until(self, condition: Any, *, max_steps: int) -> bool:
        for _ in range(max_steps):
            info = self.world.control_step()
            if condition(info):
                return True
        return False

    def execute_joint_trajectory(
        self,
        trajectory: TimedTrajectory,
        *,
        gripper_width_m: float,
        expected_scene_version: int,
        expected_reset_generation: int,
        cancel: CancelToken,
        timeout_s: float | None = None,
        scene: Any | None = None,
    ) -> ExecutionResult:
        started = time.monotonic()
        if self.world.safety.estop_latched:
            return ExecutionResult(
                ExecutionStatus.ESTOPPED,
                False,
                "simulator safety is latched ESTOP",
                None,
                None,
                "",
                0,
            )
        checker = None
        current_version = None
        current_generation = int(self.world.reset_generation)
        if scene is not None:
            snapshot = scene.snapshot()
            checker = snapshot.create_checker(self.robot_cfg, self.motion_cfg)
            current_version = int(snapshot.version)
        validation = self.validator.validate(
            trajectory,
            checker=checker,
            expected_scene_version=expected_scene_version if scene is not None else None,
            current_scene_version=current_version,
            expected_reset_generation=expected_reset_generation,
            current_reset_generation=current_generation,
            actual_joint_positions=np.asarray(self.world.robot_state_snapshot().arm_positions),
            validate_collision=checker is not None,
            gripper_width_m=float(gripper_width_m),
        )
        if not validation.valid:
            mapping = {
                "STALE_START": ExecutionStatus.STALE_START,
                "SCENE_CHANGED": ExecutionStatus.SCENE_CHANGED,
                "RESET": ExecutionStatus.RESET,
                "COLLISION_DETECTED": ExecutionStatus.COLLISION,
            }
            status = mapping.get(
                validation.failure_reason.value, ExecutionStatus.INVALID_TRAJECTORY
            )
            return ExecutionResult(
                status,
                False,
                validation.message,
                None,
                None,
                "",
                0,
                detail={"validation": validation.as_dict()},
            )
        self._goal_counter += 1
        goal_id = f"fixture_arm_{self._goal_counter}"
        points = [
            TrajectoryPoint(
                positions=tuple(float(v) for v in trajectory.positions[i]),
                time_from_start_s=float(trajectory.times_s[i]),
                velocities=(
                    tuple(float(v) for v in trajectory.velocities[i])
                    if trajectory.velocities is not None
                    else None
                ),
                accelerations=(
                    tuple(float(v) for v in trajectory.accelerations[i])
                    if trajectory.accelerations is not None
                    else None
                ),
            )
            for i in range(len(trajectory.times_s))
        ]
        try:
            self.world.submit_arm_goal(goal_id, list(self.robot_cfg.ros_joint_names), points)
        except Exception as exc:  # noqa: BLE001
            return ExecutionResult(
                ExecutionStatus.GOAL_REJECTED,
                False,
                f"fixture arm goal rejected: {exc}",
                None,
                None,
                str(exc),
                0,
            )
        # Match the simulator controller's own goal-time-tolerance window plus
        # a margin; a shorter fixture wait can cancel valid trajectories that
        # are still settling to goal tolerance after the nominal duration.
        wait_s = float(trajectory.duration_s) + float(self.robot_cfg.goal_time_tolerance_s) + 1.0
        steps = max(2, int(math.ceil(wait_s / self.robot_cfg.control_period_s)))
        cancel_sent = False
        outcome = None
        for _ in range(steps):
            if cancel.is_cancelled and not cancel_sent:
                cancel_sent = True
                self.world.cancel_arm_goal(goal_id)
            info = self.world.control_step()
            outcome = self.world.arm_controller.active_outcome(goal_id)
            if outcome is not None:
                break
            if info.safety.estop_engaged:
                break
        if outcome is None:
            self.world.cancel_arm_goal(goal_id)
            self.world.control_step()
            outcome = self.world.arm_controller.active_outcome(goal_id)
        wall = time.monotonic() - started
        if cancel_sent or cancel.is_cancelled:
            status = ExecutionStatus.CANCELLED
            success = False
            message = "fixture trajectory canceled"
        elif self.world.safety.estop_latched:
            status = ExecutionStatus.ESTOPPED
            success = False
            message = "fixture safety latched ESTOP"
        elif outcome is not None and getattr(outcome, "status", "") == "SUCCEEDED":
            status = ExecutionStatus.SUCCEEDED
            success = True
            message = "fixture trajectory succeeded"
        elif outcome is not None and getattr(outcome, "status", "") == "CANCELED":
            status = ExecutionStatus.CANCELLED
            success = False
            message = "fixture trajectory canceled"
        else:
            status = ExecutionStatus.TRACKING_ERROR
            success = False
            message = f"fixture trajectory ended status={getattr(outcome, 'status', None)}"
        return ExecutionResult(
            status,
            success,
            message,
            None,
            None,
            "",
            0,
            metrics={"duration_wall_s": float(wall)},
            detail={"outcome": outcome.as_dict() if outcome is not None else None},
        )

    def gripper_command(
        self,
        position_m: float,
        max_effort_n: float,
        *,
        cancel: CancelToken,
        timeout_s: float | None = None,
    ) -> GripperFeedback:
        if self.world.safety.estop_latched:
            return GripperFeedback(
                accepted=False,
                status="estop",
                position_m=float(self.world.gripper_width_m()),
                estopped=True,
                error_string="safety latched ESTOP",
            )
        if cancel.is_cancelled:
            return GripperFeedback(
                accepted=False,
                status="cancelled",
                position_m=float(self.world.gripper_width_m()),
                cancelled=True,
                error_string="cancelled before gripper command",
            )
        self._goal_counter += 1
        goal_id = f"fixture_gripper_{self._goal_counter}"
        try:
            self.world.submit_gripper_goal(
                goal_id, float(position_m), float(max_effort_n), timeout_s=timeout_s
            )
        except Exception as exc:  # noqa: BLE001
            return GripperFeedback(
                accepted=False,
                status="rejected",
                position_m=float(self.world.gripper_width_m()),
                error_string=str(exc),
            )
        cancel_sent = False
        outcome = None
        max_steps = int(
            round(
                (float(timeout_s or self.robot_cfg.gripper_default_timeout) + 1.0)
                / self.robot_cfg.control_period_s
            )
        )
        for _ in range(max(3, max_steps)):
            if cancel.is_cancelled and not cancel_sent:
                cancel_sent = True
                self.world.cancel_gripper_goal(goal_id)
            self.world.control_step()
            outcome = self.world.gripper_controller.active_outcome(goal_id)
            if outcome is not None:
                break
        if outcome is None:
            self.world.cancel_gripper_goal(goal_id)
            self.world.control_step()
            outcome = self.world.gripper_controller.active_outcome(goal_id)
        if outcome is None:
            return GripperFeedback(
                accepted=True,
                status="timeout",
                position_m=float(self.world.gripper_width_m()),
                timed_out=True,
                error_string="fixture gripper watchdog exhausted",
            )
        if cancel_sent or cancel.is_cancelled:
            status = "cancelled"
        elif self.world.safety.estop_latched:
            status = "estop"
        elif outcome.reached_goal:
            status = "reached"
        elif outcome.stalled:
            status = "stalled"
        else:
            status = "completed_no_contact"
        return GripperFeedback(
            accepted=True,
            status=status,
            position_m=float(outcome.position_m),
            effort_n=float(outcome.effort_n),
            reached_goal=bool(outcome.reached_goal),
            stalled=bool(outcome.stalled),
            contact_evidence=bool(outcome.stalled or outcome.effort_n > 0.05),
            error_string=str(outcome.error_string),
            action_status=4,
            cancelled=status == "cancelled" and cancel.is_cancelled,
            estopped=status == "estop",
        )

    def sleep_sim(self, duration_s: float, *, cancel: CancelToken) -> bool:
        steps = max(1, int(math.ceil(float(duration_s) / self.robot_cfg.control_period_s)))
        for _ in range(steps):
            if cancel.is_cancelled:
                return False
            self.world.control_step()
            if self.world.safety.estop_latched:
                return False
        return True

    def close(self) -> None:
        return None


def _yaw_from_xyzw(quat: Any) -> float:
    x, y, z, w = (float(v) for v in quat)
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _quat_yaw(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, float(math.sin(0.5 * yaw)), float(math.cos(0.5 * yaw)))


def _surface_points_world(
    shape: str, center: np.ndarray, size: tuple[float, float, float], yaw: float
) -> list[list[float]]:
    length, width, height = size
    local: list[list[float]] = []
    if shape in ("cylinder", "cup", "container_sphere"):
        radius = 0.5 * max(length, width)
        for angle in np.linspace(0.0, 2.0 * math.pi, 20, endpoint=False):
            for zf in (-0.45, -0.2, 0.0, 0.2, 0.45):
                local.append([radius * math.cos(angle), radius * math.sin(angle), zf * height])
        for rf in (0.0, 0.5, 0.9):
            for angle in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False):
                local.append(
                    [rf * radius * math.cos(angle), rf * radius * math.sin(angle), 0.5 * height]
                )
    elif shape == "sphere":
        radius = 0.5 * height
        for lat in np.linspace(-0.5 * math.pi, 0.5 * math.pi, 7):
            for lon in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False):
                local.append(
                    [
                        radius * math.cos(lat) * math.cos(lon),
                        radius * math.cos(lat) * math.sin(lon),
                        radius * math.sin(lat),
                    ]
                )
    else:
        hl, hw, hz = 0.5 * length, 0.5 * width, 0.5 * height
        for t in np.linspace(-1.0, 1.0, 5):
            for sx, sy in ((hl, t * hw), (-hl, t * hw), (t * hl, hw), (t * hl, -hw)):
                for zf in (-0.3, 0.1, 0.5):
                    local.append([sx, sy, zf * height])
            for sx in (-hl, 0.0, hl):
                for sy in (-hw, 0.0, hw):
                    local.append([sx, sy, hz])
    c, s = math.cos(yaw), math.sin(yaw)
    points = []
    for x, y, z in local:
        world = [
            float(center[0] + c * x - s * y),
            float(center[1] + s * x + c * y),
            float(center[2] + z),
        ]
        points.append([round(v, 5) for v in world])
    return points[:96]


@dataclass
class FixtureSceneBuilder:
    world: SimWorld
    scene_cfg: Any
    id_map: dict[str, str] = field(default_factory=dict)
    version: int = 0

    def __post_init__(self) -> None:
        for index, obj in enumerate(self.world.scenario.objects):
            if obj.object_id not in self.id_map:
                self.id_map[obj.object_id] = f"fixture_obj_{index + 1:04d}"
        for index, region in enumerate(self.world.scenario.target_regions):
            key = f"region_{region.name}"
            if key not in self.id_map:
                self.id_map[key] = f"fixture_region_{index + 1:04d}"

    def build(self, *, observation_id: str, reset_generation: int, version: int) -> SceneGraphModel:
        provider = GroundTruthProvider(self.world)
        gt = provider.get_ground_truth()
        gt_by_id = {obj["object_id"]: obj for obj in gt["objects"]}
        nodes: list[ObjectNodeModel] = []
        for obj in self.world.scenario.objects:
            state = gt_by_id.get(obj.object_id)
            if state is None:
                continue
            position = np.asarray(state["pose"]["position_m"], dtype=float)
            orientation = state["pose"]["orientation_xyzw"]
            yaw = _yaw_from_xyzw(orientation)
            params = dict(obj.params)
            kind = str(obj.kind)
            color = str(obj.color_name)
            label = str(obj.category)
            shape = "box"
            size = [0.05, 0.05, 0.05]
            node_kind = "semantic_object"
            interior_model = None
            support = "table"
            collision_relevant = True
            if kind == "box":
                sx, sy, sz = (float(v) for v in params["size"])
                if sy > sx:
                    sx, sy = sy, sx
                    yaw = yaw + 0.5 * math.pi
                size = [sx, sy, sz]
                shape = "box"
            elif kind == "cylinder":
                radius = float(params["radius"])
                height = float(params["height"])
                size = [2 * radius, 2 * radius, height]
                shape = "cylinder"
                label = "cylinder"
            elif kind == "sphere":
                radius = float(params["radius"])
                size = [2 * radius, 2 * radius, 2 * radius]
                shape = "sphere"
            elif kind == "hollow_cup":
                radius = float(params["outer_radius"])
                height = float(params["height"])
                wall = float(params["wall_thickness"])
                size = [2 * radius, 2 * radius, height]
                shape = "cup"
                label = "cup"
                interior_model = InteriorGeometryModel(
                    valid=True,
                    shape="cylinder",
                    center_xy=[float(position[0]), float(position[1])],
                    yaw_rad=0.0,
                    inner_radius_m=max(0.002, radius - wall),
                    floor_height_m=0.006,
                    rim_height_m=height,
                    wall_thickness_m=wall,
                    bottom_thickness_m=0.006,
                    confidence=0.85,
                    source="controlled_fixture_exact",
                )
            elif kind in ("open_box", "tray"):
                sx, sy, sz = (float(v) for v in params["size"])
                wall = float(params.get("wall_thickness", 0.006))
                if sy > sx:
                    sx, sy = sy, sx
                    yaw = yaw + 0.5 * math.pi
                size = [sx, sy, sz]
                shape = "container" if kind == "open_box" else "tray"
                label = "container" if kind == "open_box" else "tray"
                if kind == "open_box":
                    interior_model = InteriorGeometryModel(
                        valid=True,
                        shape="box",
                        center_xy=[float(position[0]), float(position[1])],
                        yaw_rad=float(yaw),
                        inner_length_m=max(0.004, sx - 2.0 * wall),
                        inner_width_m=max(0.004, sy - 2.0 * wall),
                        floor_height_m=wall,
                        rim_height_m=sz,
                        wall_thickness_m=wall,
                        bottom_thickness_m=wall,
                        confidence=0.9,
                        source="controlled_fixture_exact",
                    )
            elif kind == "capsule":
                radius = float(params["radius"])
                half_length = float(params["half_length"])
                length = 2.0 * (half_length + radius)
                # Capsule lies along local x in model builder; horizontal capsule.
                size = [length, 2.0 * radius, 2.0 * radius]
                shape = "elongated"
                label = "elongated_fruit"
            elif kind == "obstacle":
                sx, sy, sz = (float(v) for v in params["size"])
                if sy > sx:
                    sx, sy = sy, sx
                    yaw = yaw + 0.5 * math.pi
                size = [sx, sy, sz]
                shape = "box"
                label = "obstacle"
            elif kind == "composite":
                scale = float(params["scale"])
                size = [1.4 * scale, 1.0 * scale, 1.15 * scale]
                shape = "box"
                label = "irregular_composite"
            length, width, height = size
            node = ObjectNodeModel(
                object_id=self.id_map[obj.object_id],
                frame_local_detection_ids=[f"fixture_det_{obj.object_id}"],
                label=label,
                aliases=sorted({label, obj.label.lower()}),
                color=color,
                color_confidence=1.0,
                color_unknown=False,
                color_ambiguous=False,
                node_kind=node_kind,
                is_unknown_obstacle=False,
                position_m=[float(v) for v in position],
                orientation_xyzw=list(_quat_yaw(yaw)),
                frame_id="world",
                yaw_rad=float(yaw),
                yaw_observable=False if shape in ("cylinder", "sphere", "cup") else True,
                yaw_period_rad=(
                    0.0
                    if shape in ("cylinder", "sphere", "cup")
                    else (
                        math.pi / 2.0
                        if label == "cube"
                        or (
                            shape == "box"
                            and max(length, width) / max(min(length, width), 1e-9) < 1.35
                        )
                        else math.pi
                    )
                ),
                size_m=[float(length), float(width), float(height)],
                shape=shape,
                footprint_center_xy=[float(position[0]), float(position[1])],
                footprint_yaw_rad=float(yaw),
                footprint_length_m=float(length),
                footprint_width_m=float(width),
                footprint_area_m2=float(length * width),
                volume_m3=float(length * width * height),
                geometry_valid=True,
                geometry_quality=0.99,
                geometry_rejection_reasons=[],
                flags=[],
                semantic_confidence=1.0,
                identity_confidence=1.0,
                position_uncertainty_m=[0.002, 0.002, 0.002],
                dimension_uncertainty_m=[0.002, 0.002, 0.002],
                partial_observation=False,
                occlusion_boundary_fraction=0.0,
                visibility_state="VISIBLE",
                tracking_state="CONFIRMED",
                persistent_id=self.id_map[obj.object_id],
                source_observation_id=observation_id,
                timestamp_s=float(self.world.sim_time_s),
                last_seen_timestamp_s=float(self.world.sim_time_s),
                highest_measurement_timestamp_s=float(self.world.sim_time_s),
                support_surface=support,
                support_height_m=float(height),
                candidate_graspable_width_m=float(min(length, width)),
                manipulation_eligible=True,
                manipulation_ineligibility_reasons=[],
                collision_relevant=collision_relevant,
                interior=interior_model,
                measured_quantities={
                    "top_height_above_support_m": float(height),
                    "bottom_height_above_support_m": 0.0,
                    "measured_lowest_height_m": 0.004,
                    "point_count": 120,
                },
                inferred_quantities={
                    "source": "controlled_fixture_exact_geometry_not_perception",
                    "support_surface": "table",
                },
                point_cloud_sample_m=_surface_points_world(
                    shape, position, (length, width, height), yaw
                ),
                point_count=120,
                point_cloud_summary={
                    "valid": True,
                    "valid_depth_fraction": 1.0,
                    "outlier_fraction": 0.0,
                    "cluster_count": 1,
                    "cluster_concentration": 1.0,
                    "flags": [],
                },
                metadata={
                    "fixture_source_scenario_object": obj.object_id,
                    "fixture_disclosure": FIXTURE_DISCLOSURE,
                },
            )
            nodes.append(node)
        for region in self.world.scenario.target_regions:
            region_id = self.id_map[f"region_{region.name}"]
            cx, cy, cz = (float(v) for v in region.center_m)
            sx, sy = (float(v) for v in region.size_m)
            nodes.append(
                ObjectNodeModel(
                    object_id=region_id,
                    label="marked region",
                    aliases=["marked region", region.name],
                    color=str(region.color_name),
                    color_confidence=1.0,
                    color_unknown=False,
                    node_kind="visual_region",
                    is_unknown_obstacle=False,
                    position_m=[cx, cy, cz],
                    orientation_xyzw=list(_quat_yaw(0.0)),
                    frame_id="world",
                    yaw_rad=0.0,
                    yaw_observable=True,
                    yaw_period_rad=math.pi / 2.0,
                    size_m=[sx, sy, 0.001],
                    shape="visual_region",
                    footprint_center_xy=[cx, cy],
                    footprint_yaw_rad=0.0,
                    footprint_length_m=sx,
                    footprint_width_m=sy,
                    footprint_area_m2=sx * sy,
                    volume_m3=sx * sy * 0.001,
                    geometry_valid=True,
                    geometry_quality=0.99,
                    semantic_confidence=1.0,
                    identity_confidence=1.0,
                    position_uncertainty_m=[0.002, 0.002, 0.002],
                    dimension_uncertainty_m=[0.002, 0.002, 0.002],
                    partial_observation=False,
                    visibility_state="VISIBLE",
                    tracking_state="CONFIRMED",
                    persistent_id=region_id,
                    source_observation_id=observation_id,
                    timestamp_s=float(self.world.sim_time_s),
                    last_seen_timestamp_s=float(self.world.sim_time_s),
                    support_surface="table",
                    support_height_m=0.001,
                    manipulation_eligible=False,
                    collision_relevant=False,
                    point_cloud_sample_m=[],
                    point_count=0,
                    metadata={
                        "fixture_region_name": region.name,
                        "fixture_disclosure": FIXTURE_DISCLOSURE,
                    },
                )
            )
        nodes.sort(key=lambda n: n.object_id)
        # Infer support surfaces from exact fixture geometry (mirrors the scene
        # pipeline's observed support-resolution stage for stacked objects).
        semantic_nodes = [n for n in nodes if n.node_kind == "semantic_object"]
        for node in semantic_nodes:
            node_bottom = float(node.position_m[2]) - 0.5 * float(node.size_m[2])
            best_support = None
            for supporter in semantic_nodes:
                if supporter.object_id == node.object_id:
                    continue
                support_top = float(supporter.position_m[2]) + 0.5 * float(supporter.size_m[2])
                gap = abs(node_bottom - support_top)
                if gap > 0.02 or support_top >= float(node.position_m[2]):
                    continue
                overlap = footprint_containment_fraction(
                    (float(node.position_m[0]), float(node.position_m[1])),
                    float(node.footprint_yaw_rad),
                    float(node.footprint_length_m),
                    float(node.footprint_width_m),
                    outer_center_xy=(
                        float(supporter.position_m[0]),
                        float(supporter.position_m[1]),
                    ),
                    outer_yaw_rad=float(supporter.footprint_yaw_rad),
                    outer_length_m=float(supporter.footprint_length_m),
                    outer_width_m=float(supporter.footprint_width_m),
                )
                if overlap >= 0.35 and (best_support is None or support_top > best_support[0]):
                    best_support = (support_top, supporter.object_id, overlap)
            if best_support is not None:
                node.support_surface = str(best_support[1])
                node.inferred_quantities = {
                    **dict(node.inferred_quantities),
                    "support_surface": str(best_support[1]),
                }
        table_z = float(self.world.scenario.table_top_z)
        table_plane = TablePlaneModel(
            valid=True,
            status="VALID",
            normal_world=[0.0, 0.0, 1.0],
            point_world=[0.45, 0.0, table_z],
            offset_m=table_z,
            table_top_z_m=table_z,
            inlier_count=1000,
            candidate_count=1200,
            inlier_ratio=0.9,
            rms_residual_m=0.0002,
            p90_residual_m=0.0003,
            confidence=0.99,
            source="controlled_fixture_exact_table_plane",
            prior_consistent=True,
        )
        metadata = SceneMetadataModel(
            scene_id=f"fixture-scene-g{reset_generation}-v{version:04d}",
            scene_version=int(version),
            reset_generation=int(reset_generation),
            observation_id=observation_id,
            observation_timestamp_s=float(self.world.sim_time_s),
            completion_timestamp_s=float(self.world.sim_time_s),
            observation_age_sim_s=0.0,
            observation_age_wall_s=0.0,
            frame_id="world",
            robot_base_frame="panda_link0",
            scene_freshness="CURRENT",
            planning_usable=True,
            scene_quality="NOMINAL",
            processing_status="OK",
            source_mode="synthetic_fixture",
            config_hash=self.scene_cfg.config_hash,
            observation_identity_verified=True,
            calibration_verified=True,
            transform_provenance="controlled_fixture_exact",
            table_plane=table_plane,
            warnings=[FIXTURE_DISCLOSURE],
            known_limitations=[
                "Controlled fixture uses exact scenario geometry; not an autonomous perception result."
            ],
            metadata={"fixture_disclosure": FIXTURE_DISCLOSURE},
        )
        spatial_objects = []
        for node in nodes:
            spatial_objects.append(
                SpatialObject(
                    object_id=node.object_id,
                    label=node.label,
                    shape=node.shape,
                    center_xyz=tuple(float(v) for v in node.position_m),  # type: ignore[arg-type]
                    size_xyz=tuple(float(v) for v in node.size_m),  # type: ignore[arg-type]
                    footprint_center_xy=(
                        float(node.footprint_center_xy[0]),
                        float(node.footprint_center_xy[1]),
                    ),
                    footprint_yaw_rad=float(node.footprint_yaw_rad),
                    footprint_length_m=float(node.footprint_length_m),
                    footprint_width_m=float(node.footprint_width_m),
                    top_height_m=float(node.size_m[2]),
                    bottom_height_m=0.0,
                    support_surface=node.support_surface,
                    geometry_valid=True,
                    geometry_quality=0.99,
                    partial_observation=False,
                    is_unknown_obstacle=False,
                    is_visual_region=node.node_kind == "visual_region",
                    collision_relevant=node.collision_relevant,
                    interior=(
                        InteriorGeometry(
                            valid=bool(node.interior.valid),
                            shape=node.interior.shape,
                            center_xy=(
                                float(node.interior.center_xy[0]),
                                float(node.interior.center_xy[1]),
                            ),
                            yaw_rad=float(node.interior.yaw_rad),
                            inner_length_m=float(node.interior.inner_length_m),
                            inner_width_m=float(node.interior.inner_width_m),
                            inner_radius_m=float(node.interior.inner_radius_m),
                            floor_height_m=float(node.interior.floor_height_m),
                            rim_height_m=float(node.interior.rim_height_m),
                            wall_thickness_m=float(node.interior.wall_thickness_m),
                            bottom_thickness_m=float(node.interior.bottom_thickness_m),
                            confidence=float(node.interior.confidence),
                            source=node.interior.source,
                            flags=list(node.interior.flags),
                        )
                        if node.interior is not None
                        else None
                    ),
                    volume_m3=float(node.volume_m3),
                    support_plane_z_at_center_m=table_z,
                )
            )
        relation_result = compute_spatial_relations(
            spatial_objects,
            transform_base_from_world=RigidTransform.identity("world", "panda_link0"),
            config=self.scene_cfg.spatial,
        )
        relations = [
            SpatialRelationModel(
                subject_id=edge.subject_id,
                predicate=edge.predicate,
                object_id=edge.object_id,
                confidence=float(edge.confidence),
                status=edge.status,
                evidence=dict(edge.evidence),
            )
            for edge in relation_result.relations
        ]
        return SceneGraphModel(
            scene_id=metadata.scene_id,
            metadata=metadata,
            objects=nodes,
            relations=relations,
        )


class ControlledSceneAccess:
    """Test-only SceneAccess returning exact fixture observations of live physics state."""

    def __init__(self, builder: FixtureSceneBuilder) -> None:
        self.builder = builder
        self._latest: SceneGraphModel | None = None
        self.refresh_count = 0

    def latest_graph(self) -> Any | None:
        return self._latest

    def refresh(
        self,
        *,
        reason: str,
        mode: str | None = None,
        queries: Any = (),
        manipulation_hint_json: str = "",
        cancel: CancelToken | None = None,
        timeout_s: float | None = None,
    ) -> SceneRefreshOutcome:
        self.refresh_count += 1
        version = int(self._latest.metadata.scene_version if self._latest else 0) + 1
        graph = self.builder.build(
            observation_id=f"fixture-obs-{self.builder.version}-{self.refresh_count}",
            reset_generation=int(self.builder.world.reset_generation),
            version=version,
        )
        self.builder.version = version
        self._latest = graph
        return SceneRefreshOutcome(
            success=True,
            completion_status="SUCCESS",
            message="controlled fixture refresh",
            graph=graph,
            metadata={"reason": reason, "mode": mode, "controlled_fixture": True},
        )


@dataclass
class ControlledEpisode:
    scenario: str
    seed: int
    world: SimWorld
    builder: FixtureSceneBuilder
    access: ControlledSceneAccess
    transport: DirectSimTransport
    backend: LocalMotionBackend
    session: SkillSceneSession
    holding: HoldingStateManager
    context: SkillContext
    skills_config: Any
    scene_config: Any
    progress: list[dict[str, Any]] = field(default_factory=list)
    initial_world_poses: dict[str, list[float]] = field(default_factory=dict)
    initial_scene_version: int = 0

    def find_object_id(self, *, label: str, color: str | None = None) -> str | None:
        for node in self.session.graph.objects if self.session.graph else []:
            if node.node_kind != "semantic_object":
                continue
            phrase_label = node.label.lower().replace(" ", "_")
            if phrase_label != label.lower().replace(" ", "_"):
                continue
            if color is not None and node.color.lower() != color.lower():
                continue
            return node.object_id
        return None

    def find_region_id(self) -> str | None:
        for node in self.session.graph.objects if self.session.graph else []:
            if node.node_kind == "visual_region":
                return node.object_id
        return None


def start_controlled_episode(
    scenario: str,
    seed: int,
    *,
    config_dir: Path | str | None = None,
    settle_control_steps: int = 5,
) -> ControlledEpisode:
    skills_config = load_skills_config(config_dir)
    scene_config = load_scene_config(config_dir)
    skills_config = skills_config.__class__(
        **{
            **skills_config.__dict__,
            "trace": skills_config.trace.__class__(
                enabled=False,
                root_dir=skills_config.trace.root_dir,
                include_candidate_details=True,
            ),
        }
    )
    world = SimWorld(config_dir=config_dir, scenario_name=scenario, seed=seed, preserve_clock=True)
    for _ in range(int(settle_control_steps)):
        world.control_step()
    robot_cfg = load_robot_config(config_dir)
    from embodied_motion.configuration import load_motion_config

    motion_cfg = load_motion_config(config_dir)
    transport = DirectSimTransport(world, robot_cfg=robot_cfg, motion_cfg=motion_cfg)
    backend = LocalMotionBackend(
        config_dir=config_dir,
        robot_cfg=robot_cfg,
        motion_cfg=motion_cfg,
        scene_cfg=scene_config,
        skills_config=skills_config,
        transport=transport,
    )
    builder = FixtureSceneBuilder(world=world, scene_cfg=scene_config, version=0)
    access = ControlledSceneAccess(builder)
    graph = builder.build(
        observation_id="fixture-initial-obs",
        reset_generation=int(world.reset_generation),
        version=1,
    )
    builder.version = 1
    access._latest = graph
    session = SkillSceneSession(skills_config, scene_config)
    session.access = access
    ok, outcome, message = session.install_initial_graph(graph)
    if not ok:
        raise RuntimeError(f"fixture initial graph rejected: {outcome}: {message}")
    holding = HoldingStateManager(skills_config)
    progress: list[dict[str, Any]] = []
    context = SkillContext(
        config=skills_config,
        scene=session,
        motion=backend,
        transport=transport,
        kinematics=backend.kinematics,
        robot_cfg=robot_cfg,
        holding=holding,
        trace=None,
        progress_callback=progress.append,
    )
    initial_world_poses = {}
    for obj in world.scenario.objects:
        state = GroundTruthProvider(world).object_state(obj.object_id)
        if state is not None:
            initial_world_poses[obj.object_id] = [float(v) for v in state["pose"]["position_m"]]
    return ControlledEpisode(
        scenario=scenario,
        seed=seed,
        world=world,
        builder=builder,
        access=access,
        transport=transport,
        backend=backend,
        session=session,
        holding=holding,
        context=context,
        skills_config=skills_config,
        scene_config=scene_config,
        progress=progress,
        initial_world_poses=initial_world_poses,
        initial_scene_version=1,
    )


def gt_object_pose(episode: ControlledEpisode, scenario_object_id: str) -> list[float]:
    state = GroundTruthProvider(episode.world).object_state(scenario_object_id)
    if state is None:
        raise KeyError(f"scenario object {scenario_object_id!r} missing from fixture world")
    return [float(v) for v in state["pose"]["position_m"]]


def fixture_object_id_for_node(episode: ControlledEpisode, node_id: str) -> str:
    for scenario_id, fixture_id in episode.builder.id_map.items():
        if fixture_id == node_id:
            return scenario_id
    raise KeyError(f"no scenario mapping for fixture node {node_id!r}")
