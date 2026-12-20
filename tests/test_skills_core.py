"""Unit tests for ROS-independent geometric manipulation skill cores."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from embodied_motion.collision_objects import CollisionObject
from embodied_motion.planning_types import GeometryType, Pose
from embodied_scene.configuration import load_scene_config
from embodied_scene.graph import (
    InteriorGeometryModel,
    ObjectNodeModel,
    SceneGraphModel,
    SceneMetadataModel,
    TablePlaneModel,
)
from embodied_skills.configuration import load_skills_config
from embodied_skills.eligibility import (
    eligibility_for_manipulation,
    target_query_phrase,
)
from embodied_skills.grasp import generate_grasp_candidates
from embodied_skills.holding import (
    HoldingStateManager,
    conservative_collision_for_node,
    evaluate_grasp_contact,
)
from embodied_skills.placement import compute_place_plan, symmetry_orientation_offsets
from embodied_skills.pose_utils import (
    footprint_containment_fraction,
    footprint_separation_distance,
    node_bottom_z,
    node_footprint_dimensions,
    node_top_z,
    point_in_footprint,
    project_footprint_extent_along,
)
from embodied_skills.registry import catalog_payload, catalog_yaml, skill_names
from embodied_skills.scene_state import SkillSceneSession
from embodied_skills.types import (
    ContainerDestination,
    GraspCandidateModel,
    HoldingState,
    OutcomeCode,
    PoseSpec,
    RegionDestination,
    RelativeDestination,
    SupportDestination,
    TableDestination,
)

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.unit


def _node(
    object_id: str = "obj_cube",
    *,
    label: str = "cube",
    shape: str = "box",
    color: str = "red",
    position: tuple[float, float, float] = (0.5, 0.0, 0.285),
    size: tuple[float, float, float] = (0.05, 0.05, 0.05),
    yaw: float = 0.0,
    **updates: Any,
) -> ObjectNodeModel:
    length, width, height = size
    payload: dict[str, Any] = {
        "object_id": object_id,
        "label": label,
        "aliases": [label],
        "color": color,
        "color_confidence": 0.95,
        "color_unknown": False,
        "node_kind": "semantic_object",
        "position_m": list(position),
        "orientation_xyzw": [0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)],
        "frame_id": "world",
        "yaw_rad": float(yaw),
        "yaw_observable": shape == "box",
        "yaw_period_rad": math.pi / 2.0
        if label == "cube"
        else (math.pi if shape == "box" else 0.0),
        "size_m": [float(length), float(width), float(height)],
        "shape": shape,
        "footprint_center_xy": [float(position[0]), float(position[1])],
        "footprint_yaw_rad": float(yaw),
        "footprint_length_m": float(length),
        "footprint_width_m": float(width),
        "footprint_area_m2": float(length * width),
        "volume_m3": float(length * width * height),
        "geometry_valid": True,
        "geometry_quality": 0.95,
        "semantic_confidence": 0.95,
        "identity_confidence": 0.95,
        "position_uncertainty_m": [0.002, 0.002, 0.002],
        "dimension_uncertainty_m": [0.002, 0.002, 0.002],
        "partial_observation": False,
        "visibility_state": "VISIBLE",
        "tracking_state": "CONFIRMED",
        "source_observation_id": "obs-1",
        "timestamp_s": 1.0,
        "last_seen_timestamp_s": 1.0,
        "highest_measurement_timestamp_s": 1.0,
        "support_surface": "table",
        "support_height_m": float(height),
        "candidate_graspable_width_m": float(min(length, width)),
        "manipulation_eligible": True,
        "collision_relevant": True,
        "measured_quantities": {"top_height_above_support_m": float(height)},
        "inferred_quantities": {"support_surface": "table"},
        "point_count": 64,
        "point_cloud_summary": {"valid": True},
    }
    payload.update(updates)
    return ObjectNodeModel.model_validate(payload)


def _interior_box(**updates: Any) -> InteriorGeometryModel:
    payload = {
        "valid": True,
        "shape": "box",
        "center_xy": [0.56, -0.18],
        "yaw_rad": 0.0,
        "inner_length_m": 0.16,
        "inner_width_m": 0.16,
        "floor_height_m": 0.006,
        "rim_height_m": 0.075,
        "wall_thickness_m": 0.006,
        "bottom_thickness_m": 0.006,
        "confidence": 0.9,
        "source": "unit_test",
    }
    payload.update(updates)
    return InteriorGeometryModel.model_validate(payload)


def _graph(
    nodes: list[ObjectNodeModel], *, version: int = 1, generation: int = 0
) -> SceneGraphModel:
    table = TablePlaneModel(
        valid=True,
        status="VALID",
        normal_world=[0.0, 0.0, 1.0],
        point_world=[0.5, 0.0, 0.26],
        offset_m=0.26,
        table_top_z_m=0.26,
        inlier_count=1000,
        candidate_count=1200,
        inlier_ratio=0.9,
        rms_residual_m=0.0005,
        p90_residual_m=0.001,
        confidence=0.99,
        source="unit_test",
        prior_consistent=True,
    )
    metadata = SceneMetadataModel(
        scene_id=f"test-scene-{version}-{generation}",
        scene_version=version,
        reset_generation=generation,
        observation_id=f"obs-{version}-{generation}",
        observation_timestamp_s=float(version),
        completion_timestamp_s=float(version),
        observation_age_sim_s=0.0,
        observation_age_wall_s=0.0,
        scene_freshness="CURRENT",
        planning_usable=True,
        scene_quality="NOMINAL",
        processing_status="OK",
        source_mode="live_ros",
        observation_identity_verified=True,
        calibration_verified=True,
        table_plane=table,
    )
    return SceneGraphModel(scene_id=metadata.scene_id, metadata=metadata, objects=nodes)


@pytest.fixture(scope="module")
def skills_config():
    return load_skills_config(ROOT / "config")


@pytest.fixture(scope="module")
def scene_config():
    return load_scene_config(ROOT / "config")


# ----------------------------------------------------------------- configuration/catalog
def test_skill_configuration_loads_and_hashes(skills_config):
    assert skills_config.schema_version == 1
    assert len(skills_config.config_hash) == 64
    assert skills_config.gripper.finger_outer_extent_m > 0.02
    assert skills_config.place.relative_gap_m >= 0.025
    assert skills_config.place.container_release_gap_m >= 0.04
    assert skills_config.push.gripper_width_m > 0.008


def test_skills_configuration_rejects_invalid_parameters_and_hashes_content(tmp_path):
    import yaml

    raw = yaml.safe_load((ROOT / "config/skills.yaml").read_text(encoding="utf-8"))
    block = raw["manipulation_skills"]

    good_file = tmp_path / "skills.yaml"
    good_file.write_text(yaml.safe_dump({"manipulation_skills": block}), encoding="utf-8")
    first = load_skills_config(config_file=good_file)
    second = load_skills_config(config_file=good_file)
    assert first.config_hash == second.config_hash
    assert len(first.config_hash) == 64

    bad_width = copy.deepcopy(block)
    bad_width["gripper"]["max_width_m"] = -0.1
    bad_width_file = tmp_path / "bad_width.yaml"
    bad_width_file.write_text(yaml.safe_dump({"manipulation_skills": bad_width}), encoding="utf-8")
    with pytest.raises(Exception, match="max_width_m|positive|greater"):
        load_skills_config(config_file=bad_width_file)

    missing_push = copy.deepcopy(block)
    missing_push["push"].pop("gripper_width_m")
    missing_file = tmp_path / "missing_push.yaml"
    missing_file.write_text(yaml.safe_dump({"manipulation_skills": missing_push}), encoding="utf-8")
    with pytest.raises(Exception, match="gripper_width_m"):
        load_skills_config(config_file=missing_file)


def test_skill_registry_and_catalog_are_deterministic(skills_config):
    expected = {
        "grasp",
        "move_home",
        "move_to_perception_pose",
        "pick",
        "place",
        "push",
        "reach",
        "release",
        "retreat",
        "stack",
    }
    assert set(skill_names()) == expected
    first = catalog_payload(skills_config)
    second = catalog_payload(skills_config)
    assert first == second
    assert first["catalog_kind"] == "embodied_skill_catalog"
    names = {entry["name"] for entry in first["skills"]}
    assert names == expected
    by_name = {entry["name"]: entry for entry in first["skills"]}
    required_outcomes = {
        "SUCCESS",
        "NO_GRASP_FEASIBLE",
        "GRASP_NO_CONTACT",
        "GRASP_SLIP",
        "MOTION_PLAN_FAILED",
        "UNREACHABLE",
        "COLLISION_EVENT",
        "OBJECT_NOT_FOUND",
        "OBJECT_MOVED",
        "STALE_SCENE",
        "PLACE_UNSTABLE",
        "TIMEOUT",
        "CANCELLED",
        "ESTOPPED",
    }
    assert {"pick", "place", "grasp"} <= names
    assert {"SUCCESS", "NO_GRASP_FEASIBLE", "GRASP_SLIP"} <= set(by_name["pick"]["outcomes"])
    assert {"SUCCESS", "PLACE_UNSTABLE", "RETREAT_UNSAFE"} <= set(by_name["place"]["outcomes"])
    assert {"SUCCESS", "UNREACHABLE", "TIMEOUT"} <= set(by_name["reach"]["outcomes"])
    assert required_outcomes <= {outcome.value for outcome in OutcomeCode}
    text = catalog_yaml(skills_config)
    assert "catalog_kind: embodied_skill_catalog" in text
    assert skills_config.config_hash in text


def test_checked_in_catalog_matches_generated_catalog(skills_config):
    checked_in = (ROOT / "config/skill_catalog.yaml").read_text(encoding="utf-8")
    assert checked_in == catalog_yaml(skills_config)
    assert skills_config.config_hash in checked_in


# ----------------------------------------------------------------- eligibility/phrases
def test_manipulation_eligibility_and_referring_phrases(skills_config):
    cube = _node()
    ok, reasons = eligibility_for_manipulation(cube, skills_config)
    assert ok and reasons == []
    assert target_query_phrase(cube) == "red cube"
    assert (
        target_query_phrase(
            _node(object_id="o2", label="marked region", color="green", node_kind="visual_region")
        )
        == "marked region"
    )
    assert (
        target_query_phrase(
            _node(
                object_id="o3",
                label="unknown_obstacle",
                color="unknown",
                node_kind="unknown_obstacle",
            )
        )
        == ""
    )
    bad_cases = [
        (_node(geometry_valid=False), "INVALID_GEOMETRY"),
        (_node(partial_observation=True), "PARTIAL_OBSERVATION"),
        (_node(support_surface="unknown"), "SUPPORT_SURFACE_UNKNOWN"),
        (_node(manipulation_eligible=False), "SCENE_ELIGIBILITY_REJECTED"),
        (
            _node(size=(0.2, 0.2, 0.05), candidate_graspable_width_m=0.2),
            "OBJECT_EXCEEDS_GRIPPER_OPENING",
        ),
        (
            _node(size=(0.005, 0.005, 0.05), candidate_graspable_width_m=0.005),
            "OBJECT_NARROWER_THAN_GRASP_RANGE",
        ),
        (_node(visibility_state="OCCLUDED"), "NOT_VISIBLE"),
    ]
    for node, reason in bad_cases:
        eligible, found = eligibility_for_manipulation(node, skills_config)
        assert not eligible
        assert reason in found, (reason, found)


# ----------------------------------------------------------------- grasp synthesis
class _FeasibleGraspValidator:
    def __init__(self, *, feasible: bool = True) -> None:
        self.feasible = feasible
        self.calls = 0

    def validate_grasp_candidate(
        self, candidate: GraspCandidateModel, *, node: Any, scene_version: int, timeout_s: float
    ) -> dict[str, Any]:
        self.calls += 1
        return {
            "feasible": bool(self.feasible),
            "rejection_reasons": [] if self.feasible else ["collision"],
            "ik_evaluated": True,
            "collision_evaluated": True,
            "approach_evaluated": True,
            "scene_version": scene_version,
            "timeout_s": timeout_s,
        }


def test_grasp_generation_is_deterministic_and_filters_invalid(skills_config):
    cube = _node()
    graph = _graph(
        [
            cube,
            _node(
                object_id="obj_other",
                label="cylinder",
                color="blue",
                position=(0.35, 0.2, 0.31),
                size=(0.05, 0.05, 0.1),
            ),
        ]
    )
    first = generate_grasp_candidates(
        cube, graph, skills_config, validator=_FeasibleGraspValidator(), max_candidates=8
    )
    second = generate_grasp_candidates(
        cube, graph, skills_config, validator=_FeasibleGraspValidator(), max_candidates=8
    )
    assert first.success is True
    assert first.outcome is OutcomeCode.SUCCESS
    assert first.feasible_candidates
    assert [c.candidate_id for c in first.feasible_candidates] == [
        c.candidate_id for c in second.feasible_candidates
    ]
    assert [round(c.score, 9) for c in first.feasible_candidates] == [
        round(c.score, 9) for c in second.feasible_candidates
    ]
    assert all(c.force_closure_certified is False for c in first.feasible_candidates)
    assert all(-1.0 <= c.score <= 1.5 for c in first.feasible_candidates)
    assert first.geometry_evidence["force_closure_certified"] is False
    unvalidated = generate_grasp_candidates(cube, graph, skills_config, max_candidates=4)
    assert unvalidated.success is False
    assert unvalidated.outcome is OutcomeCode.NO_GRASP_FEASIBLE
    assert "IK_NOT_EVALUATED" in unvalidated.failure_reasons
    assert all(
        c.planning_evidence["ik_evaluated"] is False for c in unvalidated.rejected_candidates
    )
    rejected = generate_grasp_candidates(
        _node(object_id="bad", geometry_valid=False), graph, skills_config
    )
    assert rejected.success is False
    assert rejected.outcome is OutcomeCode.INSUFFICIENT_GEOMETRY
    assert "INVALID_GEOMETRY" in rejected.failure_reasons


def test_grasp_generation_validator_filtering(skills_config):
    cube = _node()

    class Validator:
        def __init__(self) -> None:
            self.calls = 0

        def validate_grasp_candidate(
            self, candidate: GraspCandidateModel, *, node: Any, scene_version: int, timeout_s: float
        ) -> dict[str, Any]:
            self.calls += 1
            feasible = self.calls % 2 == 0
            return {
                "feasible": feasible,
                "rejection_reasons": [] if feasible else ["collision"],
                "ik_evaluated": True,
                "collision_evaluated": True,
                "approach_evaluated": True,
                "timeout_s": timeout_s,
            }

    validator = Validator()
    result = generate_grasp_candidates(
        cube,
        _graph([cube]),
        skills_config,
        validator=validator,
        scene_version=7,
        timeout_s=3.0,
        max_candidates=3,
    )
    assert validator.calls >= 1
    assert result.success is True
    assert result.feasible_candidates
    for candidate in result.candidates:
        assert 2.5 < candidate.planning_evidence["timeout_s"] <= 3.0
        if not candidate.feasible:
            assert candidate.rejection_reasons


# ----------------------------------------------------------------- geometry/placement
def test_pose_utils_geometry_helpers():
    assert point_in_footprint(
        (0.5, 0.0), center_xy=(0.5, 0.0), yaw_rad=0.0, length_m=0.1, width_m=0.1
    )
    assert not point_in_footprint(
        (0.6, 0.0), center_xy=(0.5, 0.0), yaw_rad=0.0, length_m=0.1, width_m=0.1
    )
    containment = footprint_containment_fraction(
        (0.5, 0.0),
        0.0,
        0.05,
        0.05,
        outer_center_xy=(0.5, 0.0),
        outer_yaw_rad=0.0,
        outer_length_m=0.12,
        outer_width_m=0.12,
    )
    assert containment == pytest.approx(1.0)
    shifted = footprint_containment_fraction(
        (0.56, 0.0),
        0.0,
        0.05,
        0.05,
        outer_center_xy=(0.5, 0.0),
        outer_yaw_rad=0.0,
        outer_length_m=0.12,
        outer_width_m=0.12,
    )
    assert 0.0 <= shifted < 1.0
    separation = footprint_separation_distance(
        (0.5, 0.0),
        0.0,
        0.05,
        0.05,
        (0.6, 0.0),
        0.0,
        0.05,
        0.05,
    )
    assert separation == pytest.approx(0.05, abs=1e-6)
    assert project_footprint_extent_along(0.1, 0.04, 0.0, np.array([1.0, 0.0])) == pytest.approx(
        0.1
    )
    assert project_footprint_extent_along(0.1, 0.04, 0.0, np.array([0.0, 1.0])) == pytest.approx(
        0.04
    )
    assert node_top_z(_node()) == pytest.approx(0.31)
    assert node_bottom_z(_node()) == pytest.approx(0.26)
    assert node_footprint_dimensions(_node()) == pytest.approx((0.05, 0.05))


def test_placement_plan_destinations_and_rejections(skills_config, scene_config):
    held = _node()
    pose_in_tcp = Pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    # Static top-down grasp where TCP is 1 cm above object center.
    grasp = Pose((0.5, 0.0, 0.295), (1.0, 0.0, 0.0, 0.0))

    class Access:
        def __init__(self, graph: SceneGraphModel) -> None:
            self.graph = graph

        def latest_graph(self) -> SceneGraphModel:
            return self.graph

        def refresh(self, **_kwargs: Any) -> Any:
            raise AssertionError("unexpected refresh")

    region = _node(
        object_id="region1",
        label="marked region",
        color="green",
        node_kind="visual_region",
        shape="visual_region",
        position=(0.56, 0.18, 0.26),
        size=(0.14, 0.14, 0.001),
        support_height_m=0.001,
        manipulation_eligible=False,
        collision_relevant=False,
    )
    container = _node(
        object_id="container1",
        label="container",
        color="blue",
        shape="container",
        position=(0.56, -0.18, 0.30),
        size=(0.18, 0.18, 0.08),
        interior=_interior_box(),
    )
    support = _node(object_id="support1", label="cube", color="green", position=(0.5, 0.12, 0.285))
    reference = _node(
        object_id="ref1",
        label="cylinder",
        color="blue",
        shape="cylinder",
        position=(0.5, -0.08, 0.31),
        size=(0.05, 0.05, 0.1),
    )
    obstacle = _node(object_id="obs1", label="cube", color="blue", position=(0.52, 0.18, 0.285))

    def plan_for(nodes: list[ObjectNodeModel], destination: Any, **kwargs: Any) -> Any:
        graph = _graph(nodes)
        session = SkillSceneSession(skills_config, scene_config)
        session.access = Access(graph)
        ok, _, message = session.install_initial_graph(graph)
        assert ok, message
        return compute_place_plan(
            session=session,
            held_node=held,
            pose_in_tcp=pose_in_tcp,
            grasp_tcp_pose=grasp,
            destination=destination,
            config=skills_config,
            scene_cfg=scene_config,
            **kwargs,
        )

    region_plan = plan_for([held, region], RegionDestination(region_object_id="region1"))
    assert region_plan.success, region_plan.message
    assert region_plan.release_gap_m == pytest.approx(skills_config.place.table_release_gap_m)
    assert region_plan.target_tcp_pose is not None and region_plan.pre_place_tcp_pose is not None
    assert region_plan.target_tcp_pose.position_m[2] < region_plan.pre_place_tcp_pose.position_m[2]

    container_plan = plan_for(
        [held, container], ContainerDestination(container_object_id="container1")
    )
    assert container_plan.success, container_plan.message
    assert container_plan.release_gap_m == pytest.approx(
        skills_config.place.container_release_gap_m
    )

    small_container = container.model_copy(deep=True)
    small_container.interior = _interior_box(inner_length_m=0.02, inner_width_m=0.02)
    small_plan = plan_for(
        [held, small_container], ContainerDestination(container_object_id="container1")
    )
    assert not small_plan.success
    assert small_plan.outcome is OutcomeCode.INCOMPATIBLE_CONTAINER

    support_plan = plan_for([held, support], SupportDestination(support_object_id="support1"))
    assert support_plan.success, support_plan.message
    assert support_plan.release_gap_m == pytest.approx(skills_config.place.support_release_gap_m)

    relative_plan = plan_for(
        [held, reference],
        RelativeDestination(reference_object_id="ref1", relation="left_of"),
    )
    assert relative_plan.success, relative_plan.message
    assert relative_plan.target_object_center_world[1] > reference.position_m[1]
    assert math.isclose(
        relative_plan.target_object_center_world[1] - reference.position_m[1],
        0.5 * 0.05 + 0.5 * 0.05 + skills_config.place.relative_gap_m,
        abs_tol=1e-9,
    )

    occupied_plan = plan_for(
        [held, region, obstacle], RegionDestination(region_object_id="region1")
    )
    assert not occupied_plan.success
    assert occupied_plan.outcome is OutcomeCode.NO_PLACEMENT_FEASIBLE

    table_plan = plan_for(
        [held],
        TableDestination(
            pose=PoseSpec(position_m=[0.5, 0.15, 0.31], orientation_xyzw=[0, 0, 0, 1])
        ),
    )
    assert table_plan.success, table_plan.message
    far_plan = plan_for(
        [held],
        TableDestination(
            pose=PoseSpec(position_m=[0.79, 0.15, 0.31], orientation_xyzw=[0, 0, 0, 1])
        ),
    )
    assert not far_plan.success
    assert far_plan.outcome is OutcomeCode.NO_PLACEMENT_FEASIBLE

    partial_support = support.model_copy(deep=True)
    partial_support.partial_observation = True
    partial_plan = plan_for(
        [held, partial_support], SupportDestination(support_object_id="support1")
    )
    assert not partial_plan.success
    assert partial_plan.outcome is OutcomeCode.INSUFFICIENT_SUPPORT


def test_placement_symmetry_offsets_and_vertical_separation():
    cube = _node()
    assert symmetry_orientation_offsets(cube) == pytest.approx(
        (0.0, math.pi / 2, math.pi, 3.0 * math.pi / 2)
    )
    long_block = _node(label="rectangular_block", size=(0.08, 0.04, 0.04))
    assert symmetry_orientation_offsets(long_block) == pytest.approx((0.0, math.pi))
    cylinder = _node(label="cylinder", shape="cylinder", size=(0.05, 0.05, 0.1))
    assert len(symmetry_orientation_offsets(cylinder)) == 4

    held = _node()
    pose_in_tcp = Pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    grasp = Pose((0.5, 0.0, 0.295), (1.0, 0.0, 0.0, 0.0))
    base = _node(object_id="base_obj", label="cube", color="green", position=(0.5, 0.0, 0.285))
    top = _node(
        object_id="top_obj",
        label="cube",
        color="yellow",
        position=(0.5, 0.0, 0.335),
        support_surface="base_obj",
    )

    class Access:
        def __init__(self, graph: SceneGraphModel) -> None:
            self.graph = graph

        def latest_graph(self) -> SceneGraphModel:
            return self.graph

    session = SkillSceneSession(
        load_skills_config(ROOT / "config"), load_scene_config(ROOT / "config")
    )
    session.access = Access(_graph([held, base, top]))
    ok, _, message = session.install_initial_graph(session.access.graph)
    assert ok, message
    plan = compute_place_plan(
        session=session,
        held_node=held,
        pose_in_tcp=pose_in_tcp,
        grasp_tcp_pose=grasp,
        destination=SupportDestination(support_object_id="top_obj"),
        config=load_skills_config(ROOT / "config"),
        scene_cfg=load_scene_config(ROOT / "config"),
    )
    assert plan.success, plan.message


# ----------------------------------------------------------------- holding
def test_holding_state_transitions_width_monitor_and_attachment(skills_config):
    manager = HoldingStateManager(skills_config)
    assert manager.state is HoldingState.EMPTY
    node = _node()
    candidate = GraspCandidateModel(
        candidate_id="cand1",
        family="top_down_square",
        shape="box",
        grasp_pose=PoseSpec(position_m=[0.5, 0.0, 0.295]),
        pregrasp_pose=PoseSpec(position_m=[0.5, 0.0, 0.395]),
        retreat_pose=PoseSpec(position_m=[0.5, 0.0, 0.395]),
        approach_direction=[0, 0, -1],
        opening_m=0.05,
        predicted_width_m=0.05,
        score=0.9,
        feasible=True,
    )
    manager.begin_candidate(node=node, candidate=candidate, scene_version=3, reset_generation=0)
    assert manager.state is HoldingState.CANDIDATE
    contact = evaluate_grasp_contact(
        expected_label="cube",
        predicted_object_width_m=0.05,
        measured_width_m=0.047,
        effort_n=1.0,
        stalled=False,
        contact_evidence=True,
        config=skills_config,
    )
    assert contact["classification"] == "contact_consistent_with_expected_width"
    tcp = Pose((0.5, 0.0, 0.295), (0.0, 0.0, 0.0, 1.0))
    manager.provisional_grasp(
        node=node,
        candidate=candidate,
        tcp_pose=tcp,
        measured_width_m=0.047,
        effort_n=1.0,
        contact_evidence=True,
        classification=contact,
        scene_version=3,
        reset_generation=0,
    )
    assert manager.state is HoldingState.PROVISIONALLY_HELD
    assert manager.attachment_active is True
    pair = manager.require_attachment()
    assert pair is not None
    carried_obj, pose_in_tcp = pair
    assert isinstance(carried_obj, CollisionObject)
    assert carried_obj.geometry_type is GeometryType.OBB
    assert pose_in_tcp.position_m[2] == pytest.approx(-0.01, abs=1e-9)
    stable = manager.record_width(0.045)
    assert stable["slipped"] is False
    slipped = manager.record_width(0.02)
    assert slipped["slipped"] is True
    manager.mark_slip("width dropped")
    assert manager.state is HoldingState.LOST
    assert manager.attachment_active is False
    manager.reset_empty("test reset")
    assert manager.state is HoldingState.EMPTY
    manager.begin_candidate(node=node, candidate=candidate, scene_version=3, reset_generation=0)
    manager.handle_reset_generation(1)
    assert manager.state is HoldingState.EMPTY
    assert manager.record.reset_generation == 1
    carried = conservative_collision_for_node(
        _node(label="cylinder", shape="cylinder", size=(0.05, 0.05, 0.1)),
        padding_m=0.003,
        uncertainty_scale=1.0,
    )
    assert carried.geometry_type is GeometryType.CYLINDER
    assert carried.effective_padding_m >= 0.003
    closed = evaluate_grasp_contact(
        expected_label="cube",
        predicted_object_width_m=0.05,
        measured_width_m=0.002,
        effort_n=0.0,
        stalled=False,
        contact_evidence=False,
        config=skills_config,
    )
    assert closed["classification"] == "closed_without_object"


# ----------------------------------------------------------------- scene session
class _FakeAccess:
    def __init__(self) -> None:
        self.graphs: list[SceneGraphModel] = []
        self.calls: list[dict[str, Any]] = []

    def latest_graph(self) -> SceneGraphModel | None:
        return self.graphs[-1] if self.graphs else None

    def refresh(self, **kwargs: Any) -> Any:
        from embodied_skills.context import SceneRefreshOutcome

        self.calls.append(dict(kwargs))
        graph = self.graphs.pop(0)
        return SceneRefreshOutcome(
            success=True,
            completion_status="SUCCESS",
            message="fake refresh",
            graph=graph,
        )


def test_scene_session_freshness_merge_invalidation_and_reset(skills_config, scene_config):
    cube = _node()
    session = SkillSceneSession(skills_config, scene_config)
    access = _FakeAccess()
    session.access = access
    graph = _graph([cube], version=1)
    ok, outcome, message = session.install_initial_graph(graph)
    assert ok and outcome is OutcomeCode.SUCCESS, message
    assert session.is_fresh(cube.object_id)
    session.invalidate_objects([cube.object_id], "pick released object")
    assert not session.is_fresh(cube.object_id)
    node, outcome, _ = session.get_graph_node(cube.object_id, require_fresh=True)
    assert node is None and outcome is OutcomeCode.STALE_SCENE
    planning = session.planning_graph()
    assert all(item.object_id != cube.object_id for item in planning.objects)
    # Targeted refresh returns requested object and merges carried-over peer.
    _node(
        object_id="obj_other",
        label="container",
        shape="container",
        position=(0.56, -0.18, 0.30),
        size=(0.18, 0.18, 0.08),
        interior=_interior_box(),
    )
    refresh_graph = _graph([cube.model_copy(deep=True)], version=2)
    access.graphs.append(refresh_graph)
    result = session.refresh(
        reason="test_targeted",
        mode="TARGETED",
        query_object_ids=[cube.object_id],
        relocation_hints=[],
        timeout_s=10.0,
    )
    assert result.success, result.message
    assert cube.object_id in result.fresh_object_ids
    assert result.scene_version == 2
    assert access.calls[-1]["mode"] == "TARGETED"
    assert access.calls[-1]["queries"] == ("red cube",)
    # Relocation association matches moved same-ID object near expected center.
    moved = cube.model_copy(deep=True)
    moved.position_m = [0.6, 0.1, 0.285]
    session.graph.objects[0] = moved
    assoc = session.associate_relocated_node(
        cube.object_id,
        expected_center_xyz=moved.position_m,
        expected_label="cube",
        expected_color="red",
        radius_m=0.1,
        require_fresh=True,
    )
    assert assoc.matched and assoc.basis == "persistent_id"
    # Ambiguous candidates when two similar objects are near expected center.
    a = _node(object_id="a", position=(0.5, 0.0, 0.285))
    b = _node(object_id="b", position=(0.5, 0.04, 0.285))
    ambiguous_graph = _graph([a, b], version=3)
    session.graph = ambiguous_graph
    session.fresh_ids = {"a", "b"}
    assoc_amb = session.associate_relocated_node(
        "missing",
        expected_center_xyz=[0.5, 0.02, 0.285],
        expected_label="cube",
        expected_color="red",
        radius_m=0.1,
        require_fresh=True,
    )
    assert not assoc_amb.matched
    # Reset generation change invalidates the session.
    reset_graph = _graph([cube], version=4, generation=1)
    access.graphs.append(reset_graph)
    reset_result = session.refresh(
        reason="test_reset",
        mode="INVENTORY",
        timeout_s=10.0,
    )
    assert not reset_result.success
    assert reset_result.outcome is OutcomeCode.RESET_INVALIDATED
    assert not session.initialized
    # Offline replay graph is rejected.
    offline = graph.model_copy(deep=True)
    offline.metadata.source_mode = "offline_artifact_replay"
    ok_offline, offline_outcome, _ = session.install_initial_graph(offline)
    assert not ok_offline and offline_outcome is OutcomeCode.SCENE_NOT_USABLE


def test_scene_session_asserts_relations_for_fresh_elevated_target_over_carried_support(
    skills_config, scene_config
):
    support = _node(
        object_id="support",
        color="red",
        position=(0.5, -0.15, 0.285),
        size=(0.05, 0.05, 0.05),
        support_surface="table",
        measured_quantities={
            "top_height_above_support_m": 0.05,
            "bottom_height_above_support_m": 0.0,
        },
    )
    session = SkillSceneSession(skills_config, scene_config)
    access = _FakeAccess()
    session.access = access
    ok, outcome, message = session.install_initial_graph(_graph([support], version=1))
    assert ok and outcome is OutcomeCode.SUCCESS, message
    elevated = _node(
        object_id="elevated",
        label="cube",
        color="yellow",
        position=(0.5, -0.15, 0.3377),
        size=(0.045, 0.043, 0.0445),
        support_surface="unknown",
        measured_quantities={
            "top_height_above_support_m": 0.1027,
            "bottom_height_above_support_m": 0.0554,
        },
    )
    access.graphs.append(_graph([elevated], version=2))
    result = session.refresh(
        reason="test_elevated_stack",
        mode="TARGETED",
        query_object_ids=[],
        extra_queries=["yellow cube"],
        relocation_hints=[],
        timeout_s=10.0,
    )
    assert result.success, result.message
    assert "elevated" in result.fresh_object_ids
    assert "support" in result.carried_over_object_ids
    on_top = session.find_relation("elevated", "on_top_of", "support")
    supported = session.find_relation("elevated", "supported_by", "support")
    assert on_top is not None and on_top["status"] == "ASSERTED"
    assert supported is not None and supported["status"] == "ASSERTED"
    assert on_top["evidence"]["vertical_gap_m"] == pytest.approx(0.0054, abs=2e-4)


# ----------------------------------------------------------------- ROS payload builder
def test_skill_node_payload_builder_maps_action_fields():
    from embodied_skills.skill_node import SkillServerNode

    request = SimpleNamespace(
        target_object_id="obj_cube",
        reference_object_id="obj_container",
        placement_relation="inside",
        parameters_json="",
        use_target_pose=False,
        target_pose=None,
        frame_id="world",
        grasp_candidate_index=2,
        expected_scene_version=4,
        require_reset_generation=True,
        expected_reset_generation=3,
    )
    payload, guards, error = SkillServerNode._build_payload(None, "place", request)
    assert error == ""
    assert payload is not None
    assert payload["held_object_id"] == "obj_cube"
    assert payload["destination"] == {
        "kind": "container",
        "container_object_id": "obj_container",
    }
    assert guards.expected_scene_version == 4
    assert guards.require_reset_generation is True
    assert guards.expected_reset_generation == 3
    assert guards.grasp_candidate_index == 2
    unknown, _, unknown_error = SkillServerNode._build_payload(None, "fly", request)
    assert unknown is None
    assert "unknown skill" in unknown_error
    bad_request = copy.copy(request)
    bad_request.parameters_json = "{bad json"
    bad_payload, _, bad_error = SkillServerNode._build_payload(None, "pick", bad_request)
    assert bad_payload is None
    assert "invalid parameters_json" in bad_error
