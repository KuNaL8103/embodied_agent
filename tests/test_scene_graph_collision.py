"""Unit tests for typed scene graph validation, serialization and collision conversion."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from scene_test_utils import scene_config  # noqa: E402

from embodied_motion.configuration import load_motion_config  # noqa: E402
from embodied_motion.direct_interpolation import DirectInterpolationPlanner  # noqa: E402
from embodied_motion.ik_solver import IkSolver  # noqa: E402
from embodied_motion.kinematics import RobotKinematics  # noqa: E402
from embodied_motion.planning_scene import PlanningScene  # noqa: E402
from embodied_motion.rrt_connect import RRTConnectPlanner  # noqa: E402
from embodied_scene.collision import (  # noqa: E402
    SceneCollisionConversionError,
    collision_payload_json,
    scene_graph_collision_payload,
    scene_graph_to_collision_objects,
)
from embodied_scene.graph import (  # noqa: E402
    InteriorGeometryModel,
    ObjectNodeModel,
    SceneGraphModel,
    SceneMetadataModel,
    SpatialRelationModel,
    TablePlaneModel,
)
from embodied_sim.configuration import load_robot_config  # noqa: E402

ROBOT_CFG = load_robot_config(ROOT / "config")
MOTION_CFG = load_motion_config(ROOT / "config")
HOME = np.asarray(ROBOT_CFG.home_arm_qpos, dtype=float)
GOAL = HOME + np.array([0.3, -0.2, 0.1, 0.2, -0.1, 0.2, 0.1])
OBSTACLE_POSITION = (
    0.4873470392133454,
    0.062135989949764346,
    0.5580301104184987,
)

pytestmark = [pytest.mark.unit, pytest.mark.mock]


def _node(
    object_id: str,
    *,
    label: str = "cube",
    shape: str = "box",
    position: tuple[float, float, float] = (0.5, 0.0, 0.285),
    size: tuple[float, float, float] = (0.05, 0.05, 0.05),
    yaw: float = 0.0,
    node_kind: str = "semantic_object",
    unknown: bool = False,
    partial: bool = False,
    interior: InteriorGeometryModel | None = None,
    collision_relevant: bool = True,
    target: str = "target",
) -> ObjectNodeModel:
    return ObjectNodeModel(
        object_id=object_id,
        frame_local_detection_ids=["det_0001"],
        label=label,
        aliases=[label],
        color="red",
        color_confidence=0.9,
        color_unknown=False,
        node_kind=node_kind,
        is_unknown_obstacle=unknown,
        position_m=list(position),
        orientation_xyzw=[0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)],
        frame_id="world",
        yaw_rad=yaw,
        yaw_observable=True,
        yaw_period_rad=math.pi,
        size_m=list(size),
        shape=shape,
        footprint_center_xy=[position[0], position[1]],
        footprint_yaw_rad=yaw,
        footprint_length_m=size[0],
        footprint_width_m=size[1],
        footprint_area_m2=size[0] * size[1],
        volume_m3=size[0] * size[1] * size[2],
        geometry_valid=True,
        geometry_quality=0.9,
        semantic_confidence=0.85 if not unknown else 0.0,
        identity_confidence=0.8 if not unknown else 0.5,
        position_uncertainty_m=[0.006, 0.006, 0.005],
        dimension_uncertainty_m=[0.007, 0.007, 0.005],
        partial_observation=partial,
        visibility_state="VISIBLE",
        tracking_state="TENTATIVE",
        source_observation_id="obs-g0-t2000000000",
        timestamp_s=2.0,
        support_surface="table",
        support_height_m=size[2],
        candidate_graspable_width_m=min(size[0], size[1]),
        manipulation_eligible=not unknown,
        collision_relevant=collision_relevant,
        interior=interior,
        measured_quantities={},
        inferred_quantities={},
    )


def _graph(
    objects: list[ObjectNodeModel],
    *,
    relations: list[SpatialRelationModel] | None = None,
    planning_usable: bool = True,
    freshness: str = "CURRENT",
    source_mode: str = "synthetic_fixture",
    scene_version: int = 1,
    reset_generation: int = 0,
) -> SceneGraphModel:
    metadata = SceneMetadataModel(
        scene_id="scene-test",
        scene_version=scene_version,
        reset_generation=reset_generation,
        observation_id="obs-g0-t2000000000",
        observation_timestamp_s=2.0,
        completion_timestamp_s=2.1,
        frame_id="world",
        robot_base_frame="panda_link0",
        scene_freshness=freshness,
        planning_usable=planning_usable,
        scene_quality="NOMINAL" if planning_usable else "INVALID",
        processing_status="OK" if planning_usable else "FAILED",
        source_mode=source_mode,
        config_hash="test",
        table_plane=TablePlaneModel(
            valid=True,
            status="VALID",
            normal_world=[0.0, 0.0, 1.0],
            point_world=[0.45, 0.0, 0.26],
            offset_m=0.26,
            table_top_z_m=0.26,
            inlier_count=1000,
            candidate_count=1200,
            inlier_ratio=0.83,
            rms_residual_m=0.0003,
            p90_residual_m=0.0002,
            confidence=0.95,
            source="depth_ransac",
            prior_consistent=True,
        ),
    )
    return SceneGraphModel(
        schema_version="1.0",
        scene_id="scene-test",
        metadata=metadata,
        objects=objects,
        relations=list(relations or []),
        abstentions=[],
    )


def test_scene_graph_typed_validation_serialization_and_llm_view():
    node = _node("scene_obj_0001")
    relation = SpatialRelationModel(
        subject_id="scene_obj_0001",
        predicate="near",
        object_id="scene_obj_0002",
        confidence=0.8,
        status="ASSERTED",
        evidence={"separation_m": 0.03},
    )
    graph = _graph([node, _node("scene_obj_0002")], relations=[relation])
    payload = graph.canonical_json()
    restored = SceneGraphModel.from_json(payload)
    assert restored.model_dump(mode="json") == graph.model_dump(mode="json")
    assert restored.to_llm_json() == graph.to_llm_json()
    llm_view = graph.to_llm_view()
    assert llm_view["scene_version"] == 1
    assert llm_view["planning_usable"] is True
    assert {item["object_id"] for item in llm_view["objects"]} == {
        "scene_obj_0001",
        "scene_obj_0002",
    }
    assert "point_cloud_summary" not in llm_view["objects"][0]
    assert llm_view["relations"][0]["predicate"] == "near"
    # Validation failures.
    with pytest.raises(ValidationError):
        _graph([_node("scene_obj_0001"), _node("scene_obj_0001")])
    with pytest.raises(ValidationError):
        _graph(
            [_node("scene_obj_0001")],
            relations=[
                SpatialRelationModel(
                    subject_id="scene_obj_0001",
                    predicate="near",
                    object_id="missing",
                    confidence=0.5,
                )
            ],
        )
    with pytest.raises(ValidationError):
        _node("bad id with spaces")
    with pytest.raises(ValidationError):
        ObjectNodeModel(
            **{
                **_node("scene_obj_0001").model_dump(),
                "position_m": [float("nan"), 0.0, 0.0],
            }
        )
    with pytest.raises(ValidationError):
        ObjectNodeModel(
            **{
                **_node("scene_obj_0001").model_dump(),
                "orientation_xyzw": [0.0, 0.0, 0.0, 0.0],
            }
        )


def test_collision_conversion_boxes_cylinder_sphere_unknown_and_payload_integration():
    config = scene_config()
    objects = [
        _node("scene_obj_0001", label="cube", shape="box", position=(0.5, 0.0, 0.285)),
        _node(
            "scene_obj_0002",
            label="cylinder",
            shape="cylinder",
            position=(0.4, 0.1, 0.295),
            size=(0.05, 0.05, 0.07),
        ),
        _node(
            "scene_obj_0003",
            label="apple",
            shape="sphere",
            position=(0.35, -0.1, 0.293),
            size=(0.066, 0.066, 0.066),
            yaw=0.0,
        ),
        _node(
            "scene_obj_0004",
            label="unknown_obstacle",
            shape="unknown_obstacle",
            node_kind="unknown_obstacle",
            unknown=True,
            position=(0.45, 0.25, 0.30),
            size=(0.05, 0.05, 0.08),
            partial=True,
        ),
        _node(
            "scene_obj_0005",
            label="marked_region",
            shape="visual_region",
            node_kind="visual_region",
            position=(0.6, 0.0, 0.261),
            size=(0.1, 0.1, 0.001),
            collision_relevant=False,
        ),
    ]
    graph = _graph(objects)
    payload = scene_graph_collision_payload(graph, config.collision)
    json_text = collision_payload_json(payload)
    assert json_text
    by_id = {item["object_id"]: item for item in payload["objects"]}
    assert "scene_obj_0001" in by_id
    assert by_id["scene_obj_0002"]["geometry_type"] == "cylinder"
    assert by_id["scene_obj_0002"]["radius_m"] == pytest.approx(0.025)
    assert by_id["scene_obj_0003"]["geometry_type"] == "sphere"
    assert by_id["scene_obj_0004"]["metadata"]["is_unknown_obstacle"] is True
    assert "scene_obj_0005" not in by_id  # visual regions excluded by default
    assert all(item["source"] == "perception_estimate" for item in payload["objects"])
    assert all(
        item["metadata"]["scene_version"] == graph.metadata.scene_version
        for item in payload["objects"]
    )
    # PlanningScene consumes the payload atomically.
    scene = PlanningScene(ROBOT_CFG, MOTION_CFG)
    result = scene.update_payload(payload, remove_missing=True)
    assert result.success is True
    assert scene.version >= 1
    assert {obj.object_id for obj in scene.objects} == set(by_id)
    # Unknown obstacles may be excluded by explicit conversion request.
    no_unknown = scene_graph_collision_payload(
        graph, config.collision, include_unknown_obstacles=False
    )
    assert "scene_obj_0004" not in {item["object_id"] for item in no_unknown["objects"]}
    # Invalid geometry / stale or replay graphs are rejected explicitly.
    stale_graph = graph.model_copy(
        update={"metadata": graph.metadata.model_copy(update={"planning_usable": False})}
    )
    with pytest.raises(SceneCollisionConversionError) as exc:
        scene_graph_collision_payload(stale_graph, config.collision)
    assert exc.value.code == "STALE_OR_UNUSABLE_SCENE_GRAPH"
    reset_graph = graph.model_copy(
        update={
            "metadata": graph.metadata.model_copy(update={"scene_freshness": "RESET_INVALIDATED"})
        }
    )
    with pytest.raises(SceneCollisionConversionError) as exc:
        scene_graph_collision_payload(reset_graph, config.collision)
    assert exc.value.code == "STALE_OR_UNUSABLE_SCENE_GRAPH"
    replay_graph = graph.model_copy(
        update={
            "metadata": graph.metadata.model_copy(update={"source_mode": "offline_artifact_replay"})
        }
    )
    with pytest.raises(SceneCollisionConversionError) as exc:
        scene_graph_collision_payload(replay_graph, config.collision)
    assert exc.value.code == "OFFLINE_REPLAY_NOT_AUTHORITATIVE"
    offline_payload = scene_graph_collision_payload(
        replay_graph, config.collision, allow_offline_replay=True
    )
    assert offline_payload["source_mode"] == "offline_artifact_replay"
    with pytest.raises(SceneCollisionConversionError) as exc:
        scene_graph_collision_payload(graph, config.collision, expected_scene_version=99)
    assert exc.value.code == "SCENE_VERSION_MISMATCH"
    with pytest.raises(SceneCollisionConversionError) as exc:
        scene_graph_collision_payload(graph, config.collision, expected_reset_generation=3)
    assert exc.value.code == "RESET_GENERATION_MISMATCH"


def test_container_collision_conversion_preserves_observed_interior_cavity():
    config = scene_config()
    interior = InteriorGeometryModel(
        valid=True,
        shape="box",
        center_xy=[0.5, 0.0],
        yaw_rad=0.0,
        inner_length_m=0.164,
        inner_width_m=0.164,
        floor_height_m=0.008,
        rim_height_m=0.08,
        wall_thickness_m=0.008,
        bottom_thickness_m=0.008,
        confidence=0.85,
        source="observed_interior_floor",
        flags=[],
    )
    container = _node(
        "scene_obj_0001",
        label="container",
        shape="container",
        position=(0.5, 0.0, 0.30),
        size=(0.18, 0.18, 0.08),
        interior=interior,
    )
    graph = _graph([container])
    objects = scene_graph_to_collision_objects(graph, config.collision)
    assert len(objects) == 5
    ids = {obj.object_id for obj in objects}
    assert ids == {
        "scene_obj_0001_bottom",
        "scene_obj_0001_wall_px",
        "scene_obj_0001_wall_nx",
        "scene_obj_0001_wall_py",
        "scene_obj_0001_wall_ny",
    }
    for obj in objects:
        assert obj.metadata["collision_representation"] == "decomposed_hollow_container"
        assert obj.metadata["scene_version"] == 1
    # The interior air point above the bottom must not be inside any wall part.
    probe = np.array([0.5, 0.0, 0.33])
    for obj in objects:
        if obj.object_id.endswith("_bottom"):
            continue
        # All wall parts are boxes; check probe is outside their padded extents.
        padded_half = np.asarray(obj.size_m) * 0.5 + obj.effective_padding_m
        local = probe - np.asarray(obj.position_m)
        assert not np.all(np.abs(local) <= padded_half + 1e-9)
    # Unsupported container interior -> explicitly labeled solid conservative box.
    invalid_interior = interior.model_copy(update={"valid": False})
    unsupported = _node(
        "scene_obj_0002",
        label="container",
        shape="container",
        position=(0.5, 0.0, 0.30),
        size=(0.18, 0.18, 0.08),
        interior=invalid_interior,
    )
    objects2 = scene_graph_to_collision_objects(_graph([unsupported]), config.collision)
    assert len(objects2) == 1
    assert objects2[0].metadata["collision_representation"] == (
        "solid_conservative_interior_unsupported"
    )
    assert objects2[0].metadata["interior_geometry_supported"] is False


def test_cup_hollow_collision_decomposition_and_cylinder_primitive():
    config = scene_config()
    interior = InteriorGeometryModel(
        valid=True,
        shape="cylinder",
        center_xy=[0.5, 0.0],
        inner_radius_m=0.034,
        floor_height_m=0.006,
        rim_height_m=0.08,
        wall_thickness_m=0.006,
        bottom_thickness_m=0.006,
        confidence=0.85,
        source="observed_interior_floor",
    )
    cup = _node(
        "scene_obj_0001",
        label="cup",
        shape="cup",
        position=(0.5, 0.0, 0.30),
        size=(0.08, 0.08, 0.08),
        interior=interior,
    )
    objects = scene_graph_to_collision_objects(_graph([cup]), config.collision)
    assert len(objects) == 13
    bottom = next(obj for obj in objects if obj.object_id.endswith("_bottom"))
    assert bottom.metadata["collision_representation"] == "decomposed_hollow_cylinder"
    assert bottom.radius_m == pytest.approx(0.04)
    walls = [obj for obj in objects if "_wall_" in obj.object_id]
    assert len(walls) == 12


def test_perception_derived_collision_scene_blocks_direct_path_and_rrt_avoids():
    config = scene_config()
    perceived_position = (
        OBSTACLE_POSITION[0],
        OBSTACLE_POSITION[1] + 0.01,
        OBSTACLE_POSITION[2],
    )
    perceived = _node(
        "scene_obj_0001",
        label="cube",
        shape="box",
        position=perceived_position,
        size=(0.03, 0.03, 0.03),
        yaw=0.0,
    )
    graph = _graph([perceived], source_mode="synthetic_fixture")
    payload = scene_graph_collision_payload(graph, config.collision)
    assert payload["source_mode"] == "synthetic_fixture"
    scene = PlanningScene(ROBOT_CFG, MOTION_CFG)
    update = scene.update_payload(payload, remove_missing=True)
    assert update.success
    kinematics = RobotKinematics(ROBOT_CFG)
    ik_solver = IkSolver(kinematics, MOTION_CFG)
    direct = DirectInterpolationPlanner(ROBOT_CFG, MOTION_CFG, kinematics, ik_solver)
    rrt = RRTConnectPlanner(ROBOT_CFG, MOTION_CFG, kinematics, ik_solver)
    direct_result = direct.plan(HOME, goal_configuration=GOAL, scene=scene, timeout_s=2.0)
    assert direct_result.success is False
    assert direct_result.failure_reason.value == "INVALID_PATH"
    rrt_result = rrt.plan(HOME, goal_configuration=GOAL, scene=scene, timeout_s=5.0, seed=2)
    assert rrt_result.success is True, rrt_result.message
    assert rrt_result.min_sampled_clearance_m > 0.0
    # Updating the planning scene from a newer scene graph invalidates old plan checks.
    newer = _graph(
        [
            _node(
                "scene_obj_0001",
                position=perceived_position,
                size=(0.03, 0.03, 0.03),
            )
        ],
        scene_version=2,
        reset_generation=0,
    )
    newer_payload = scene_graph_collision_payload(newer, config.collision)
    assert scene.update_payload(newer_payload, remove_missing=True).success
    assert scene.version > update.scene_version
    assert newer_payload["scene_version"] == 2
    assert newer_payload["objects"][0]["metadata"]["scene_version"] == 2
