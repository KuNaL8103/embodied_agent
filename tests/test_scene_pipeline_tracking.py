"""Unit tests for the scene pipeline, semantic consistency, tracking and relations."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from scene_test_utils import (  # noqa: E402
    TABLE_TOP_Z,
    box_object,
    cylinder_object,
    make_detection,
    make_observation,
    make_perception_result,
    make_track_observation,
    render_tabletop_depth,
    scene_config,
)

from embodied_scene.geometry import RigidTransform  # noqa: E402
from embodied_scene.objects import InteriorGeometry  # noqa: E402
from embodied_scene.pipeline import SceneUnderstandingPipeline  # noqa: E402
from embodied_scene.relations import SpatialObject, compute_spatial_relations  # noqa: E402
from embodied_scene.tracking import (  # noqa: E402
    CONFIRMED,
    LOST,
    OCCLUDED,
    STALE,
    TENTATIVE,
    VISIBLE,
    SceneTracker,
)

pytestmark = [pytest.mark.unit, pytest.mark.mock]


def _two_box_scene():
    objects = [
        box_object("box_a", (0.50, 0.0, TABLE_TOP_Z + 0.025), (0.05, 0.05, 0.05)),
        box_object("box_b", (0.40, 0.15, TABLE_TOP_Z + 0.025), (0.05, 0.05, 0.05)),
    ]
    return render_tabletop_depth(objects)


def test_pipeline_reconstructs_semantic_object_and_discovers_unknown_obstacle():
    config = scene_config()
    depth, masks = _two_box_scene()
    observation = make_observation(depth, config=config)
    detection = make_detection("cube", masks["box_a"], observation_id=observation.observation_id)
    perception = make_perception_result(observation, [detection])
    pipeline = SceneUnderstandingPipeline(config)
    outcome = pipeline.process(observation, perception)
    assert outcome.success is True
    assert outcome.processing_status in ("OK", "DEGRADED")
    assert outcome.graph is not None
    graph = outcome.graph
    assert graph.metadata.source_mode == "synthetic_fixture"
    assert graph.metadata.planning_usable is True
    semantic_nodes = [n for n in graph.objects if n.node_kind == "semantic_object"]
    unknown_nodes = [n for n in graph.objects if n.node_kind == "unknown_obstacle"]
    assert len(semantic_nodes) == 1
    assert len(unknown_nodes) == 1
    semantic = semantic_nodes[0]
    assert semantic.label == "cube"
    assert math.hypot(semantic.position_m[0] - 0.50, semantic.position_m[1]) < 0.010
    assert semantic.size_m[2] == pytest.approx(0.05, abs=0.006)
    assert semantic.geometry_quality > 0.5
    assert semantic.collision_relevant is True
    assert semantic.manipulation_eligible is True
    unknown = unknown_nodes[0]
    assert math.hypot(unknown.position_m[0] - 0.40, unknown.position_m[1] - 0.15) < 0.02
    assert unknown.is_unknown_obstacle is True
    assert unknown.collision_relevant is True
    assert unknown.manipulation_eligible is False
    assert unknown.partial_observation is True
    assert graph.metadata.scene_quality == "UNCERTAIN"
    assert outcome.collision_payload is not None
    ids = {item["object_id"] for item in outcome.collision_payload["objects"]}
    assert semantic.object_id in ids
    assert unknown.object_id in ids
    assert all(
        item["source"] == "perception_estimate" for item in outcome.collision_payload["objects"]
    )
    assert outcome.stage_timings_s["table_plane_s"] > 0.0
    assert outcome.stage_timings_s["instance_extraction_geometry_s"] > 0.0
    assert outcome.stage_timings_s["obstacle_discovery_s"] > 0.0
    assert outcome.stage_timings_s["tracking_s"] > 0.0
    # Graph serialization round trip.
    from embodied_scene.graph import SceneGraphModel

    restored = SceneGraphModel.from_json(outcome.graph_json)
    assert restored.scene_id == graph.scene_id
    assert len(restored.objects) == len(graph.objects)
    assert restored.to_llm_json() == graph.to_llm_json()


def test_pipeline_merges_duplicate_labels_and_rejects_flat_false_positive():
    config = scene_config()
    depth, masks = _two_box_scene()
    observation = make_observation(depth, config=config)
    table_mask = (depth > 0) & (~masks["box_a"]) & (~masks["box_b"])
    detections = [
        make_detection(
            "cube",
            masks["box_a"],
            detection_id="det_0001",
            confidence=0.55,
            observation_id=observation.observation_id,
        ),
        make_detection(
            "rectangular_block",
            masks["box_a"],
            detection_id="det_0002",
            confidence=0.45,
            observation_id=observation.observation_id,
        ),
        make_detection(
            "block",
            table_mask,
            detection_id="det_0003",
            confidence=0.40,
            observation_id=observation.observation_id,
        ),
    ]
    outcome = SceneUnderstandingPipeline(config).process(
        observation, make_perception_result(observation, detections)
    )
    assert outcome.graph is not None
    semantic = [n for n in outcome.graph.objects if n.node_kind == "semantic_object"]
    assert len(semantic) == 1
    node = semantic[0]
    assert set(node.frame_local_detection_ids) == {"det_0001", "det_0002"}
    assert {"cube", "rectangular_block"} <= set(node.aliases)
    assert "semantic_label_ambiguous" in node.flags
    assert any(
        "det_0003" in item["detection_ids"]
        and any(
            reason in item["reasons"]
            for reason in ("FLAT_GEOMETRY", "INVALID_HEIGHT", "MASK_AREA_TOO_SMALL")
        )
        for item in outcome.rejected_detections
    )
    assert len([n for n in outcome.graph.objects if n.node_kind == "semantic_object"]) == 1


def test_pipeline_failure_modes_are_structured():
    config = scene_config()
    depth, masks = _two_box_scene()
    observation = make_observation(depth, config=config)
    detection = make_detection("cube", masks["box_a"], observation_id=observation.observation_id)
    pipeline = SceneUnderstandingPipeline(config)
    # Perception failure propagation.
    failed_perception = make_perception_result(observation, [], success=False)
    failed_perception.failure_code = "MODEL_UNAVAILABLE"
    outcome = pipeline.process(observation, failed_perception)
    assert outcome.success is False and outcome.failure_code == "MODEL_UNAVAILABLE"
    # Observation identity mismatch.
    mismatch = make_perception_result(observation, [detection])
    mismatch.source_observation_id = "obs-g0-t9999999999"
    outcome = pipeline.process(observation, mismatch)
    assert outcome.success is False and outcome.failure_code == "OBSERVATION_IDENTITY_MISMATCH"
    # Freshness rejection.
    stale_obs = make_observation(depth, config=config, freshness_state="STALE")
    outcome = pipeline.process(stale_obs, make_perception_result(stale_obs, []))
    assert outcome.success is False and outcome.failure_code == "STALE_OBSERVATION"
    # Invalid depth.
    zeros = make_observation(np.zeros_like(depth), config=config)
    outcome = pipeline.process(
        zeros, make_perception_result(zeros, [make_detection("cube", masks["box_a"])])
    )
    assert outcome.success is False and outcome.failure_code == "INVALID_DEPTH"
    # Calibration frame mismatch.
    bad_info = copy.deepcopy(observation.camera_info)
    bad_info["frame_id"] = "wrong_frame"
    bad_obs = make_observation(depth, config=config, camera_info=bad_info)
    outcome = pipeline.process(bad_obs, make_perception_result(bad_obs, [detection]))
    assert outcome.success is False and outcome.failure_code == "CALIBRATION_FRAME_MISMATCH"
    # Table prior conflict fails explicitly and is never silently usable.
    shifted, _ = render_tabletop_depth([], table_top_z=0.35)
    conflict_obs = make_observation(shifted, config=config)
    outcome = pipeline.process(conflict_obs, make_perception_result(conflict_obs, []))
    assert outcome.success is False and outcome.failure_code == "TABLE_PLANE_FAILED"
    assert outcome.graph is not None
    assert outcome.graph.metadata.planning_usable is False
    assert outcome.graph.metadata.scene_quality == "INVALID"


def test_pipeline_persistent_tracking_confirm_and_reset_id_not_reused():
    config = scene_config()
    depth, masks = _two_box_scene()
    pipeline = SceneUnderstandingPipeline(config)
    first_obs = make_observation(depth, config=config, stamp_sim_s=2.0)
    first = pipeline.process(
        first_obs,
        make_perception_result(
            first_obs,
            [make_detection("cube", masks["box_a"], observation_id=first_obs.observation_id)],
        ),
    )
    assert first.success
    first_nodes = [n for n in first.graph.objects if n.node_kind == "semantic_object"]
    assert len(first_nodes) == 1
    first_id = first_nodes[0].object_id
    assert first_nodes[0].tracking_state == TENTATIVE
    second_obs = make_observation(
        depth,
        config=config,
        stamp_sim_s=3.0,
        observation_id="obs-g0-t3000000000",
    )
    second = pipeline.process(
        second_obs,
        make_perception_result(
            second_obs,
            [make_detection("cube", masks["box_a"], observation_id=second_obs.observation_id)],
        ),
    )
    assert second.success
    second_nodes = [n for n in second.graph.objects if n.node_kind == "semantic_object"]
    assert second_nodes[0].object_id == first_id
    assert second_nodes[0].tracking_state == CONFIRMED
    assert second_nodes[0].visibility_state == VISIBLE
    # Out-of-order timestamp rejected.
    old_obs = make_observation(
        depth, config=config, stamp_sim_s=1.0, observation_id="obs-g0-t1000000000"
    )
    stale = pipeline.process(
        old_obs,
        make_perception_result(
            old_obs,
            [make_detection("cube", masks["box_a"], observation_id=old_obs.observation_id)],
        ),
    )
    assert stale.success is False and stale.failure_code == "STALE_OBSERVATION"
    # Reset generation change produces a new persistent identifier, never reused.
    reset_obs = make_observation(
        depth,
        config=config,
        stamp_sim_s=2.0,
        reset_generation=1,
        observation_id="obs-g1-t2000000000",
    )
    reset = pipeline.process(
        reset_obs,
        make_perception_result(
            reset_obs,
            [
                make_detection(
                    "cube",
                    masks["box_a"],
                    observation_id=reset_obs.observation_id,
                )
            ],
        ),
    )
    assert reset.success
    reset_nodes = [n for n in reset.graph.objects if n.node_kind == "semantic_object"]
    assert reset_nodes[0].object_id != first_id
    assert reset_nodes[0].tracking_state == TENTATIVE
    assert reset.graph.metadata.reset_generation == 1


def test_tracker_lifecycle_occlusion_reappearance_expiration_and_uncertainty_growth():
    config = scene_config()
    tracker = SceneTracker(config.tracking)
    observation = make_track_observation("cube", (0.5, 0.0, 0.3), (0.05, 0.05, 0.05))
    first = tracker.update([observation], timestamp_s=1.0, reset_generation=0)
    assert first.accepted and len(first.tracks) == 1
    track_id = first.tracks[0].persistent_id
    assert first.tracks[0].tracking_state == TENTATIVE
    second = tracker.update([observation], timestamp_s=2.0, reset_generation=0)
    assert second.tracks[0].persistent_id == track_id
    assert second.tracks[0].tracking_state == CONFIRMED
    assert second.tracks[0].visibility_state == VISIBLE
    initial_uncertainty = second.tracks[0].position_uncertainty_scalar_m
    occluded = tracker.update([], timestamp_s=4.0, reset_generation=0)
    assert occluded.tracks[0].tracking_state == CONFIRMED
    assert occluded.tracks[0].visibility_state == OCCLUDED
    assert occluded.tracks[0].position_uncertainty_scalar_m > initial_uncertainty
    lost = tracker.update([], timestamp_s=12.0, reset_generation=0)
    assert lost.tracks[0].tracking_state == LOST
    stale = tracker.update([], timestamp_s=25.0, reset_generation=0)
    assert stale.tracks[0].tracking_state == STALE
    assert stale.tracks[0].published is False
    assert stale.publishable_tracks == []
    # Reappearance before permanent expiry reuses the persistent identity.
    reappeared = tracker.update([observation], timestamp_s=26.0, reset_generation=0)
    assert reappeared.tracks[0].persistent_id == track_id
    assert reappeared.tracks[0].reappearance_count == 1
    assert reappeared.tracks[0].visibility_state == VISIBLE
    expired = tracker.update([], timestamp_s=80.0, reset_generation=0)
    assert expired.tracks == []
    # Reset generation clears tracks and never reuses ids.
    new_observation = make_track_observation("cube", (0.5, 0.0, 0.3), (0.05, 0.05, 0.05))
    after_reset = tracker.update([new_observation], timestamp_s=1.0, reset_generation=1)
    assert after_reset.reset_performed
    assert after_reset.tracks[0].persistent_id != track_id


def test_tracker_hungarian_similar_objects_duplicates_surface_shift_and_timestamps():
    config = scene_config()
    tracker = SceneTracker(config.tracking)
    object_a = make_track_observation("cube", (0.50, 0.0, 0.3), (0.05, 0.05, 0.05), color="red")
    object_b = make_track_observation("cube", (0.50, 0.10, 0.3), (0.05, 0.05, 0.05), color="red")
    first = tracker.update([object_a, object_b], timestamp_s=1.0, reset_generation=0)
    assert len(first.tracks) == 2
    id_by_y = {
        round(track.observation.center_xyz[1], 2): track.persistent_id for track in first.tracks
    }
    swapped_order = [copy.deepcopy(object_b), copy.deepcopy(object_a)]
    second = tracker.update(swapped_order, timestamp_s=2.0, reset_generation=0)
    for track in second.tracks:
        y = round(track.observation.center_xyz[1], 2)
        assert track.persistent_id == id_by_y[y]
        assert track.tracking_state == CONFIRMED
    # Duplicate observations merge rather than creating duplicate tracks.
    duplicate = make_track_observation("cube", (0.50, 0.0, 0.3), (0.05, 0.05, 0.05), color="red")
    third = tracker.update(
        [duplicate, copy.deepcopy(duplicate)], timestamp_s=3.0, reset_generation=0
    )
    assert third.merged_duplicate_count >= 1
    assert len([t for t in third.tracks if t.observation.center_xyz[1] < 0.05]) == 1
    # Small surface-driven center shift is damped and not confirmed as motion.
    shifted = make_track_observation(
        "cube", (0.50, 0.015, 0.3), (0.05, 0.05, 0.05), color="red", partial=True
    )
    fourth = tracker.update([shifted], timestamp_s=4.0, reset_generation=0)
    target = [t for t in fourth.tracks if t.observation.center_xyz[1] < 0.05][0]
    assert target.velocity_m_s == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
    assert target.motion_surface_shift_flag is True
    # Confirmed large displacement establishes velocity/motion.
    moved_objects = [
        make_track_observation(
            "cube",
            (0.50, 0.06, 0.3) if t.observation.center_xyz[1] < 0.05 else (0.50, 0.10, 0.3),
            (0.05, 0.05, 0.05),
            color="red",
        )
        for t in fourth.tracks
    ]
    fifth = tracker.update(moved_objects, timestamp_s=5.0, reset_generation=0)
    moved = [t for t in fifth.tracks if t.observation.center_xyz[1] < 0.09]
    if moved:
        assert max(abs(v) for v in moved[0].velocity_m_s) > 0.0
    # Out-of-order timestamp rejected without mutating tracks.
    old = tracker.update([duplicate], timestamp_s=0.5, reset_generation=0)
    assert old.accepted is False and old.ignored_stale is True


def _spatial_object(
    object_id: str,
    position: tuple[float, float, float],
    size: tuple[float, float, float],
    *,
    label: str = "cube",
    shape: str = "box",
    bottom_m: float = 0.0,
    top_m: float | None = None,
    support: str = "table",
    interior: InteriorGeometry | None = None,
    volume: float | None = None,
    quality: float = 1.0,
    partial: bool = False,
) -> SpatialObject:
    top = bottom_m + size[2] if top_m is None else top_m
    return SpatialObject(
        object_id=object_id,
        label=label,
        shape=shape,
        center_xyz=position,
        size_xyz=size,
        footprint_center_xy=(position[0], position[1]),
        footprint_yaw_rad=0.0,
        footprint_length_m=size[0],
        footprint_width_m=size[1],
        top_height_m=top,
        bottom_height_m=bottom_m,
        support_surface=support,
        geometry_valid=True,
        geometry_quality=quality,
        partial_observation=partial,
        interior=interior,
        volume_m3=volume if volume is not None else size[0] * size[1] * size[2],
        support_plane_z_at_center_m=TABLE_TOP_Z,
    )


def test_spatial_relations_convention_inverses_deadbands_and_uncertainty():
    config = scene_config()
    transform = RigidTransform.identity("world", "panda_link0")
    a = _spatial_object("a", (0.40, 0.10, TABLE_TOP_Z + 0.025), (0.05, 0.05, 0.05))
    b = _spatial_object("b", (0.50, 0.0, TABLE_TOP_Z + 0.025), (0.05, 0.05, 0.05))
    result = compute_spatial_relations(
        [a, b], transform_base_from_world=transform, config=config.spatial
    )
    edges = {(e.subject_id, e.predicate, e.object_id): e for e in result.relations}
    assert edges[("a", "left_of", "b")].status == "ASSERTED"
    assert edges[("b", "right_of", "a")].status == "ASSERTED"
    assert edges[("a", "in_front_of", "b")].status == "ASSERTED"
    assert edges[("b", "behind", "a")].status == "ASSERTED"
    assert edges[("a", "near", "b")].status == "ASSERTED"
    assert not any(k[1] == "right_of" and k[0] == "a" for k in edges)
    assert not any(k[1] == "behind" and k[0] == "a" for k in edges)
    # Near-threshold lateral separation produces UNCERTAIN rather than asserted.
    near_band = _spatial_object(
        "c",
        (0.40, 0.10 + config.spatial.lateral_separation_min_m - 0.001, TABLE_TOP_Z + 0.025),
        (0.05, 0.05, 0.05),
    )
    result2 = compute_spatial_relations(
        [a, near_band], transform_base_from_world=transform, config=config.spatial
    )
    lateral = [
        e
        for e in result2.relations
        if e.predicate in ("left_of", "right_of") and e.subject_id == "a"
    ]
    assert lateral and lateral[0].status == "UNCERTAIN"
    # Ambiguous central deadband yields no asserted lateral relation.
    centered = _spatial_object(
        "d",
        (0.40, 0.10 + 0.002, TABLE_TOP_Z + 0.025),
        (0.05, 0.05, 0.05),
    )
    result3 = compute_spatial_relations(
        [a, centered], transform_base_from_world=transform, config=config.spatial
    )
    assert not any(e.predicate in ("left_of", "right_of") for e in result3.relations)
    # Partial observations lower confidence and can mark relations uncertain/unknown.
    partial_a = _spatial_object(
        "pa", (0.40, 0.10, TABLE_TOP_Z + 0.025), (0.05, 0.05, 0.05), partial=True
    )
    result4 = compute_spatial_relations(
        [partial_a, b], transform_base_from_world=transform, config=config.spatial
    )
    assert result4.relations
    assert all(e.confidence < 1.0 for e in result4.relations)
    # Rotated base frame still applies D9 convention correctly.
    rotated_base = RigidTransform.from_pose(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)),
        source_frame="panda_link0",
        target_frame="world",
    )
    base_from_world = rotated_base.inverse()
    result5 = compute_spatial_relations(
        [a, b], transform_base_from_world=base_from_world, config=config.spatial
    )
    # Points are transformed into the rotated robot base frame deterministically.
    base_positions = {
        "a": base_from_world.apply(np.asarray([a.center_xyz]))[0],
        "b": base_from_world.apply(np.asarray([b.center_xyz]))[0],
    }
    expected = "left_of" if base_positions["a"][1] > base_positions["b"][1] else "right_of"
    assert any(
        e.subject_id == "a" and e.predicate == expected and e.object_id == "b"
        for e in result5.relations
    )


def test_relations_inside_above_rim_on_top_supported_by_and_obstructing():
    config = scene_config()
    transform = RigidTransform.identity("world", "panda_link0")
    interior = InteriorGeometry(
        valid=True,
        shape="box",
        center_xy=(0.5, 0.2),
        yaw_rad=0.0,
        inner_length_m=0.164,
        inner_width_m=0.164,
        floor_height_m=0.008,
        rim_height_m=0.08,
        wall_thickness_m=0.008,
        bottom_thickness_m=0.008,
        confidence=0.85,
        source="observed_interior_floor",
    )
    container = _spatial_object(
        "container",
        (0.5, 0.2, TABLE_TOP_Z + 0.04),
        (0.18, 0.18, 0.08),
        label="container",
        shape="container",
        interior=interior,
    )
    inside_object = _spatial_object(
        "inside_obj",
        (0.5, 0.2, TABLE_TOP_Z + 0.008 + 0.02),
        (0.045, 0.045, 0.04),
        bottom_m=0.008,
        top_m=0.048,
        support="container",
    )
    above_object = _spatial_object(
        "above_obj",
        (0.5, 0.2, TABLE_TOP_Z + 0.13 + 0.02),
        (0.045, 0.045, 0.04),
        bottom_m=0.13,
        top_m=0.17,
    )
    lower = _spatial_object("lower", (0.35, -0.1, TABLE_TOP_Z + 0.025), (0.05, 0.05, 0.05))
    upper = _spatial_object(
        "upper",
        (0.35, -0.1, TABLE_TOP_Z + 0.05 + 0.025),
        (0.045, 0.045, 0.05),
        bottom_m=0.05,
        top_m=0.10,
        support="lower",
    )
    result = compute_spatial_relations(
        [container, inside_object, above_object, lower, upper],
        transform_base_from_world=transform,
        config=config.spatial,
    )
    edges = {(e.subject_id, e.predicate, e.object_id): e for e in result.relations}
    assert edges[("inside_obj", "inside", "container")].status == "ASSERTED"
    assert edges[("inside_obj", "supported_by", "container")].status == "ASSERTED"
    assert ("above_obj", "inside", "container") not in edges
    assert any(
        abstention["subject_id"] == "above_obj"
        and abstention["predicate"] == "inside"
        and abstention["reason"] == "subject_above_container_rim"
        for abstention in result.abstentions
    )
    assert edges[("upper", "on_top_of", "lower")].status == "ASSERTED"
    assert edges[("upper", "supported_by", "lower")].status == "ASSERTED"
    geometrically_supported = _spatial_object(
        "geometrically_supported",
        (0.35, -0.1, TABLE_TOP_Z + 0.05 + 0.025),
        (0.045, 0.045, 0.05),
        bottom_m=0.05,
        top_m=0.10,
        support="unknown",
    )
    geometry_result = compute_spatial_relations(
        [lower, geometrically_supported],
        transform_base_from_world=transform,
        config=config.spatial,
    )
    geometry_edges = {
        (e.subject_id, e.predicate, e.object_id): e for e in geometry_result.relations
    }
    assert geometry_edges[("geometrically_supported", "on_top_of", "lower")].status == "ASSERTED"
    assert geometry_edges[("geometrically_supported", "supported_by", "lower")].status == "ASSERTED"
    # A marginally larger top footprint over a slightly smaller support still
    # overlaps physically even when boundary-only containment is low.
    slightly_larger = _spatial_object(
        "slightly_larger",
        (0.65, 0.25, TABLE_TOP_Z + 0.05 + 0.025),
        (0.0502, 0.0495, 0.05),
        bottom_m=0.05,
        top_m=0.10,
        support="unknown",
    )
    slightly_smaller = _spatial_object(
        "slightly_smaller",
        (0.65, 0.25, TABLE_TOP_Z + 0.025),
        (0.0499, 0.0492, 0.05),
    )
    overlap_result = compute_spatial_relations(
        [slightly_larger, slightly_smaller],
        transform_base_from_world=transform,
        config=config.spatial,
    )
    overlap_edges = {(e.subject_id, e.predicate, e.object_id): e for e in overlap_result.relations}
    assert overlap_edges[("slightly_larger", "on_top_of", "slightly_smaller")].status == "ASSERTED"
    assert (
        overlap_edges[("slightly_larger", "supported_by", "slightly_smaller")].status == "ASSERTED"
    )
    # Obstruction corridor from robot base to a target crossed by an object.
    blocker = _spatial_object("blocker", (0.30, 0.0, TABLE_TOP_Z + 0.05), (0.06, 0.08, 0.10))
    target = _spatial_object("target", (0.55, 0.0, TABLE_TOP_Z + 0.05), (0.06, 0.06, 0.10))
    corridor = compute_spatial_relations(
        [blocker, target], transform_base_from_world=transform, config=config.spatial
    )
    assert any(
        e.subject_id == "blocker" and e.predicate == "obstructing" and e.object_id == "target"
        for e in corridor.relations
    )
    side = _spatial_object("side", (0.30, 0.35, TABLE_TOP_Z + 0.05), (0.06, 0.06, 0.10))
    no_corridor = compute_spatial_relations(
        [side, target], transform_base_from_world=transform, config=config.spatial
    )
    assert not any(e.predicate == "obstructing" for e in no_corridor.relations)
    # Larger/smaller boundary near ratio threshold is uncertain/absent, not contradictory.
    volume_threshold = config.spatial.size_ratio_threshold
    small = _spatial_object(
        "small",
        (0.7, 0.2, TABLE_TOP_Z + 0.02),
        (0.05, 0.05, 0.05),
        volume=1.0,
    )
    large = _spatial_object(
        "large",
        (0.7, -0.2, TABLE_TOP_Z + 0.02),
        (0.05, 0.05, 0.05),
        volume=volume_threshold,
    )
    size_edges = compute_spatial_relations(
        [small, large], transform_base_from_world=transform, config=config.spatial
    )
    large_edges = [
        e for e in size_edges.relations if e.predicate == "larger_than" and e.subject_id == "large"
    ]
    assert large_edges and large_edges[0].status == "UNCERTAIN"
    assert not any(
        e.subject_id == "small" and e.predicate == "larger_than" for e in size_edges.relations
    )


def test_cylinder_geometry_does_not_report_yaw_or_false_dimensions():
    config = scene_config()
    depth, masks = render_tabletop_depth(
        [cylinder_object("cyl", (0.50, 0.05, TABLE_TOP_Z + 0.035), 0.022, 0.07)]
    )
    observation = make_observation(depth, config=config)
    outcome = SceneUnderstandingPipeline(config).process(
        observation,
        make_perception_result(
            observation,
            [make_detection("cylinder", masks["cyl"], observation_id=observation.observation_id)],
        ),
    )
    assert outcome.success
    nodes = [n for n in outcome.graph.objects if n.node_kind == "semantic_object"]
    assert len(nodes) == 1
    node = nodes[0]
    assert node.shape == "cylinder"
    assert node.yaw_observable is False
    assert node.yaw_period_rad == 0.0
    assert node.yaw_rad == 0.0
    assert math.hypot(node.position_m[0] - 0.5, node.position_m[1] - 0.05) < 0.01


def test_targeted_relocation_hint_reserves_semantic_track_and_unknown_depth_never_replaces_it():
    config = scene_config()
    from embodied_scene.tracking import labels_compatible, parse_relocation_hints

    assert labels_compatible("container", "unknown_obstacle") is False
    assert labels_compatible("unknown_obstacle", "unknown_obstacle") is True
    tracker = SceneTracker(config.tracking)
    container = make_track_observation(
        "container", (0.50, 0.0, TABLE_TOP_Z + 0.04), (0.16, 0.16, 0.08), color="blue"
    )
    cube = make_track_observation(
        "cube", (0.38, 0.10, TABLE_TOP_Z + 0.025), (0.04, 0.04, 0.05), color="red"
    )
    first = tracker.update([container, cube], timestamp_s=1.0, reset_generation=0)
    container_id = next(
        track.persistent_id for track in first.tracks if track.observation.label == "container"
    )
    hints = parse_relocation_hints(
        {
            "relocation_hints": [
                {
                    "persistent_id": container_id,
                    "expected_center_xyz": [0.50, 0.0, TABLE_TOP_Z + 0.04],
                    "radius_m": 0.05,
                    "expected_label": "container",
                    "expected_color": "blue",
                    "min_geometry_quality": 0.15,
                }
            ]
        }
    )
    # In targeted mode, unqueried semantic objects also appear as depth-only
    # unknown clusters at the same location; they must not steal the semantic
    # identity or replace its geometry/payload.
    unknown_at_container = make_track_observation(
        "unknown_obstacle",
        (0.50, 0.0, TABLE_TOP_Z + 0.04),
        (0.15, 0.15, 0.075),
        color="unknown",
        color_unknown=True,
        partial=True,
        unknown=True,
    )
    second = tracker.update(
        [unknown_at_container, copy.deepcopy(cube)],
        timestamp_s=2.0,
        reset_generation=0,
        relocation_hints=hints,
    )
    preserved = next(track for track in second.tracks if track.persistent_id == container_id)
    assert preserved.observation.label == "container"
    assert preserved.observation.is_unknown_obstacle is False
    assert preserved.published is False
    assert preserved.visibility_state == OCCLUDED
    assert "track_reserved_by_manipulation_hint" in second.flags
    assert any(
        track.observation.is_unknown_obstacle and track.published
        for track in second.tracks
        if track.persistent_id != container_id
    )
    # Even without a hint, a semantic track is never converted in-place into an
    # unknown obstacle by positional association.
    third = tracker.update(
        [
            make_track_observation(
                "unknown_obstacle",
                (0.38, 0.10, TABLE_TOP_Z + 0.025),
                (0.04, 0.04, 0.045),
                color="unknown",
                color_unknown=True,
                partial=True,
                unknown=True,
            )
        ],
        timestamp_s=3.0,
        reset_generation=0,
    )
    cube_track = next(track for track in third.tracks if track.observation.label == "cube")
    assert cube_track.observation.is_unknown_obstacle is False
    assert cube_track.observation.label == "cube"
