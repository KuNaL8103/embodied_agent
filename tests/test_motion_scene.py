"""Unit tests for the isolated planning scene and collision-checking policies."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from embodied_motion.collision_objects import (
    AllowedContactPolicy,
    CollisionObject,
    CollisionObjectError,
)
from embodied_motion.configuration import load_motion_config
from embodied_motion.kinematics import RobotKinematics
from embodied_motion.planning_scene import PlanningScene, PlanningSceneError
from embodied_motion.planning_types import (
    FailureReason,
    GeometryType,
    Pose,
    Provenance,
)
from embodied_sim.configuration import load_robot_config

ROOT = Path(__file__).resolve().parents[1]
ROBOT_CFG = load_robot_config(ROOT / "config")
MOTION_CFG = load_motion_config(ROOT / "config")
HOME = np.asarray(ROBOT_CFG.home_arm_qpos, dtype=float)
TABLE_COLLISION_Q = np.array(
    [
        1.0931707764397487,
        -0.5321557387892909,
        0.2812080560744158,
        -0.848013854678553,
        0.07520983820869966,
        0.9759906005169532,
        -1.5226803010067356,
    ]
)
SELF_COLLISION_Q = np.array(
    [
        0.7576647705033938,
        -0.5629881886455941,
        -1.012337176836842,
        -2.069409570029882,
        0.03306078347779488,
        -0.0165,
        -0.9603333311460366,
    ]
)
ADVERSARIAL_GOAL_Q = np.array(
    [
        -1.502069628028129,
        1.2275182423097946,
        -0.6654822910852979,
        -1.5075325618571627,
        0.15297522643861863,
        1.8585059030516198,
        -0.6399845274193028,
    ]
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def scene() -> PlanningScene:
    return PlanningScene(ROBOT_CFG, MOTION_CFG)


@pytest.fixture(scope="module")
def kinematics() -> RobotKinematics:
    return RobotKinematics(ROBOT_CFG)


def _box(object_id: str, position, size, **kwargs) -> CollisionObject:
    return CollisionObject(
        object_id,
        GeometryType.BOX,
        tuple(float(v) for v in position),
        size_m=tuple(float(v) for v in size),
        source=kwargs.pop("source", "controlled_fixture"),
        **kwargs,
    )


def test_planning_scene_owns_isolated_model_and_starts_without_objects(scene):
    assert len(scene.objects) == 0
    assert scene.version == 0
    assert scene.model is not None and scene.data is not None
    model_id = id(scene.model)
    other = PlanningScene(ROBOT_CFG, MOTION_CFG)
    assert id(other.model) != model_id
    scene.update_robot_state(HOME + 0.01)
    assert np.allclose(other.robot_joint_positions, HOME)
    # Construction/update costs are measured for documentation/reporting.
    assert scene.last_update_time_s >= 0.0
    assert len(scene.construction_times()) >= 1
    start = time.perf_counter()
    other.add_object(_box("timer_box", (0.65, 0.3, 0.4), (0.04, 0.04, 0.04)))
    elapsed = time.perf_counter() - start
    assert other.last_update_time_s > 0.0
    assert elapsed < 5.0


def test_scene_add_update_remove_replace_versioning_and_atomicity(scene):
    base_version = scene.version
    obstacle = _box("obstacle_a", (0.65, 0.30, 0.40), (0.05, 0.06, 0.08))
    version = scene.add_object(obstacle)
    assert version == base_version + 1
    assert [obj.object_id for obj in scene.objects] == ["obstacle_a"]
    with pytest.raises(PlanningSceneError) as exc:
        scene.add_object(obstacle)
    assert exc.value.reason is FailureReason.OBJECT_EXISTS
    updated = _box(
        "obstacle_a",
        (0.66, 0.31, 0.42),
        (0.06, 0.06, 0.10),
        source="perception_estimate",
        padding_m=0.003,
        uncertainty_m=0.002,
        timestamp_s=12.5,
    )
    assert scene.update_object(updated) == version + 1
    assert scene.objects[0].source is Provenance.PERCEPTION_ESTIMATE
    assert scene.objects[0].effective_padding_m == pytest.approx(0.005)
    with pytest.raises(PlanningSceneError) as missing:
        scene.update_object(_box("missing", (0.5, 0.0, 0.4), (0.03, 0.03, 0.03)))
    assert missing.value.reason is FailureReason.OBJECT_NOT_FOUND
    with pytest.raises(PlanningSceneError) as missing_remove:
        scene.remove_object("missing")
    assert missing_remove.value.reason is FailureReason.OBJECT_NOT_FOUND

    before_atomic = scene.version
    before_ids = [obj.object_id for obj in scene.objects]
    bad_result = scene.atomic_update(
        objects=[
            _box("valid_new", (0.6, 0.2, 0.4), (0.03, 0.03, 0.03)),
            _box("bad_new", (0.6, 0.2, 0.4), (0.03, 0.03, 0.03), frame_id="unknown"),
        ]
    )
    assert not bad_result.success
    assert bad_result.failure_reason is FailureReason.UNSUPPORTED_FRAME
    assert scene.version == before_atomic
    assert [obj.object_id for obj in scene.objects] == before_ids
    bad_json = scene.update_payload(
        {"objects": [{"object_id": "bad", "geometry_type": "box", "position_m": [0, 0, 0]}]}
    )
    assert not bad_json.success
    assert scene.version == before_atomic
    assert [obj.object_id for obj in scene.objects] == before_ids

    replacement = scene.replace_objects(
        [
            _box("replacement_1", (0.6, 0.2, 0.4), (0.03, 0.03, 0.03)),
            _box("replacement_2", (0.6, -0.2, 0.4), (0.03, 0.03, 0.03)),
        ]
    )
    assert replacement == before_atomic + 1
    assert [obj.object_id for obj in scene.objects] == ["replacement_1", "replacement_2"]
    cleared = scene.clear_dynamic_objects()
    assert cleared == replacement + 1
    assert scene.objects == ()


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"geometry_type": "box", "size_m": (0.0, 0.1, 0.1)}, FailureReason.INVALID_GEOMETRY),
        ({"geometry_type": "sphere", "radius_m": -0.1}, FailureReason.INVALID_GEOMETRY),
        (
            {"geometry_type": "cylinder", "radius_m": 0.02, "height_m": 0.0},
            FailureReason.INVALID_GEOMETRY,
        ),
        ({"geometry_type": "cone"}, FailureReason.INVALID_GEOMETRY),
        (
            {"geometry_type": "box", "size_m": (0.1, 0.1, 0.1), "source": "unknown_source"},
            FailureReason.INVALID_PROVENANCE,
        ),
        (
            {"geometry_type": "box", "size_m": (0.1, 0.1, 0.1), "padding_m": -0.01},
            FailureReason.INVALID_GEOMETRY,
        ),
    ],
)
def test_invalid_collision_geometry_and_provenance_rejected(kwargs, reason):
    with pytest.raises(CollisionObjectError) as exc:
        CollisionObject(
            "bad_obj",
            kwargs.get("geometry_type"),
            (0.5, 0.0, 0.4),
            **{k: v for k, v in kwargs.items() if k not in ("geometry_type", "source")},
            source=kwargs.get("source", "controlled_fixture"),
        )
    assert exc.value.reason is reason


def test_invalid_numeric_pose_and_frame_rejected(scene):
    with pytest.raises(CollisionObjectError):
        _box("nan_obj", (float("nan"), 0.0, 0.0), (0.1, 0.1, 0.1))
    with pytest.raises(CollisionObjectError):
        _box("bad_quat", (0.5, 0.0, 0.4), (0.1, 0.1, 0.1), orientation_xyzw=(0.0, 0.0, 0.0, 0.0))
    with pytest.raises(PlanningSceneError) as exc:
        scene.add_object(
            _box("bad_frame", (0.5, 0.0, 0.4), (0.1, 0.1, 0.1), frame_id="camera_link")
        )
    assert exc.value.reason is FailureReason.UNSUPPORTED_FRAME
    assert scene.objects == ()


def test_supported_geometry_types_and_padding(scene):
    objects = [
        _box("box_obj", (0.65, 0.25, 0.4), (0.04, 0.05, 0.06)),
        CollisionObject(
            "obb_obj",
            GeometryType.OBB,
            (0.65, 0.15, 0.4),
            orientation_xyzw=(0.0, 0.0, np.sin(0.2), np.cos(0.2)),
            size_m=(0.04, 0.05, 0.06),
        ),
        CollisionObject("sphere_obj", GeometryType.SPHERE, (0.65, 0.05, 0.4), radius_m=0.03),
        CollisionObject(
            "cylinder_obj",
            GeometryType.CYLINDER,
            (0.65, -0.05, 0.4),
            radius_m=0.025,
            height_m=0.08,
        ),
    ]
    version = scene.replace_objects(objects)
    assert scene.version == version
    result = scene.check_state(HOME)
    assert np.isfinite(result.min_clearance_m)
    assert scene.minimum_clearance(HOME) == pytest.approx(result.min_clearance_m)
    assert scene.clear_objects() == version + 1


def test_self_collision_table_collision_and_clearance_checks(scene):
    home_result = scene.check_state(HOME)
    assert home_result.valid
    assert home_result.min_clearance_m > 0.0
    table_result = scene.check_state(TABLE_COLLISION_Q)
    assert not table_result.valid
    assert table_result.violating_category == "environment"
    assert table_result.violating_pair and "table" in table_result.violating_pair
    self_result = scene.check_state(SELF_COLLISION_Q)
    assert not self_result.valid
    assert self_result.violating_category == "self"

    obstacle = _box("probe_obstacle", (0.65, 0.30, 0.40), (0.06, 0.06, 0.08))
    scene.add_object(obstacle)
    probe_q = HOME + np.array([0.1, -0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert scene.check_state(HOME).valid
    assert scene.check_state(probe_q).valid
    scene.clear_objects()


def test_intermediate_segment_collision_rejected_with_free_endpoints(scene):
    assert scene.is_state_valid(HOME)
    assert scene.is_state_valid(ADVERSARIAL_GOAL_Q)
    midpoint = 0.5 * (HOME + ADVERSARIAL_GOAL_Q)
    assert not scene.is_state_valid(midpoint)
    motion = scene.check_motion(HOME, ADVERSARIAL_GOAL_Q)
    assert not motion.valid
    assert motion.intermediate_collision
    assert motion.failed_state is not None
    assert motion.checked_states > 2
    path = scene.validate_path([HOME, ADVERSARIAL_GOAL_Q])
    assert not path.valid
    assert path.intermediate_collision
    assert path.failed_segment_index == 0


def test_allowed_contact_policy_scoping(scene):
    target = _box("target", (0.5594, 0.0, 0.526), (0.02, 0.02, 0.02))
    palm_obj = _box("palm_obj", (0.54, 0.0, 0.57), (0.02, 0.02, 0.02))
    forearm_obj = _box("forearm_obj", (0.3549, 0.0564, 0.7312), (0.04, 0.04, 0.04))
    scene.replace_objects([target, palm_obj, forearm_obj])
    base = scene.check_state(HOME, gripper_width_m=0.04)
    assert not base.valid
    assert base.violating_pair in {
        "left_finger-target",
        "right_finger-target",
        "hand-palm_obj",
        "link5-forearm_obj",
    }

    # Finger-target contact is allowed only for the explicitly named object.
    scene.update_allowed_contacts(
        [AllowedContactPolicy("grasp_1", ("fingers",), ("target",), "controlled grasp approach")]
    )
    after_fingers = scene.check_state(HOME, gripper_width_m=0.04)
    assert not after_fingers.valid
    assert after_fingers.violating_pair in {"hand-palm_obj", "link5-forearm_obj"}
    assert after_fingers.violating_pair not in {"left_finger-target", "right_finger-target"}

    scene.update_allowed_contacts(
        [
            AllowedContactPolicy(
                "grasp_1",
                ("fingers",),
                ("target",),
                "controlled grasp approach",
            )
        ]
    )
    # A non-target object (different id) is still rejected even for fingers.
    scene.replace_objects([_box("not_target", (0.5594, 0.0, 0.526), (0.02, 0.02, 0.02))])
    scene.clear_allowed_contacts()
    scene.update_allowed_contacts(
        [
            AllowedContactPolicy(
                "grasp_1",
                ("fingers",),
                ("target",),
                "controlled grasp approach",
            )
        ]
    )
    nontarget = scene.check_state(HOME, gripper_width_m=0.04)
    assert not nontarget.valid
    assert nontarget.violating_pair == "left_finger-not_target"

    # Palm contact is rejected unless palm/hand is explicitly allowed.
    scene.replace_objects([target, palm_obj])
    scene.update_allowed_contacts(())
    scene.update_allowed_contacts(
        [AllowedContactPolicy("grasp_2", ("fingers",), ("target", "palm_obj"), "fingers only")]
    )
    palm_rejected = scene.check_state(HOME, gripper_width_m=0.04)
    assert not palm_rejected.valid
    assert palm_rejected.violating_pair == "hand-palm_obj"
    scene.update_allowed_contacts(
        [
            AllowedContactPolicy(
                "grasp_3",
                ("fingers", "palm"),
                ("target", "palm_obj"),
                "controlled fixture allows palm contact",
            )
        ]
    )
    allowed_palm = scene.check_state(HOME, gripper_width_m=0.04)
    assert allowed_palm.valid

    # Forearm contact remains rejected even while finger-target is allowed.
    scene.replace_objects([target, forearm_obj])
    scene.update_allowed_contacts(
        [AllowedContactPolicy("grasp_4", ("fingers",), ("target",), "fingers only")]
    )
    forearm_rejected = scene.check_state(HOME, gripper_width_m=0.04)
    assert not forearm_rejected.valid
    assert forearm_rejected.violating_pair == "link5-forearm_obj"

    # Context manager restores previous policy; no allowed-contact leak.
    scene.replace_objects([target])
    scene.clear_allowed_contacts()
    with scene.allowed_contact_context(
        [AllowedContactPolicy("grasp_ctx", ("fingers",), ("target",), "temporary")]
    ):
        assert scene.check_state(HOME, gripper_width_m=0.04).valid
    assert scene.allowed_contacts == ()
    assert not scene.check_state(HOME, gripper_width_m=0.04).valid
    scene.clear_objects()
    scene.update_robot_state(HOME)


def test_carried_object_attach_detach_duplicate_and_collision(scene):
    kinematics = RobotKinematics(ROBOT_CFG)
    tcp = kinematics.forward_kinematics(HOME).position
    cube = CollisionObject(
        "cube_body",
        GeometryType.BOX,
        (0.0, 0.0, 0.0),
        size_m=(0.05, 0.05, 0.05),
        source="carried_estimate",
    )
    # Environment representative with the same id is replaced by the attachment.
    scene.replace_objects(
        [CollisionObject("cube_body", GeometryType.BOX, tuple(tcp), size_m=(0.05, 0.05, 0.05))]
    )
    version = scene.attach_carried_object(cube, Pose((0.0, 0.0, 0.0)))
    assert [obj.object_id for obj in scene.objects] == []
    assert scene.carried_object is not None
    assert scene.carried_object.collision_object.object_id == "cube_body"
    assert scene.version == version
    with pytest.raises(PlanningSceneError) as duplicate:
        scene.attach_carried_object(cube, Pose((0.0, 0.0, 0.0)))
    assert duplicate.value.reason is FailureReason.OBJECT_EXISTS
    no_duplicate = scene.update_payload(
        {
            "objects": [
                {
                    "object_id": "cube_body",
                    "geometry_type": "box",
                    "position_m": [0.5, 0.0, 0.4],
                    "size_m": [0.05, 0.05, 0.05],
                }
            ]
        }
    )
    assert not no_duplicate.success
    assert scene.version == version

    # Obstacle below the TCP overlaps the carried cube but not robot-only links.
    obstacle = _box("carried_obstacle", (tcp[0], tcp[1], tcp[2] - 0.04), (0.03, 0.03, 0.03))
    scene.add_object(obstacle)
    with_carried = scene.check_state(HOME)
    assert not with_carried.valid
    assert with_carried.violating_category == "carried"
    assert with_carried.carried_clearance_m is not None
    assert with_carried.violating_pair == "carried-carried_obstacle"

    detach_wrong = None
    with pytest.raises(PlanningSceneError) as wrong:
        scene.detach_carried_object("other_object")
    assert wrong.value.reason is FailureReason.OBJECT_NOT_FOUND
    detach = scene.detach_carried_object(
        "cube_body",
        environment_object=CollisionObject(
            "cube_body",
            GeometryType.BOX,
            tuple(tcp),
            size_m=(0.05, 0.05, 0.05),
            source="perception_estimate",
        ),
    )
    assert detach_wrong is None
    assert scene.carried_object is None
    assert {obj.object_id for obj in scene.objects} == {"cube_body", "carried_obstacle"}
    assert detach >= version
    scene.clear_objects()


def test_scene_snapshot_is_consistent_and_isolated(scene):
    scene.replace_objects([_box("snap_obj", (0.65, 0.3, 0.4), (0.04, 0.04, 0.04))])
    snapshot = scene.snapshot()
    version = scene.version
    checker = scene.create_checker_from_snapshot(snapshot)
    assert checker.scene_version == version
    scene.add_object(_box("new_obj", (0.65, -0.3, 0.4), (0.04, 0.04, 0.04)))
    assert scene.version == version + 1
    # Old snapshot/checker remain valid against the old revision.
    assert checker.scene_version == version
    assert len(snapshot.objects) == 1
    assert checker.is_state_valid(HOME)
    reset_version = scene.reset(clear_objects=True, reset_generation=3)
    assert reset_version > version + 1
    assert scene.objects == ()
    assert scene.reset_generation == 3
    assert np.allclose(scene.robot_joint_positions, HOME)
