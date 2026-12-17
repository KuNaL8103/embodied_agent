"""Tests proving planning works on isolated explicit inputs without live simulator state."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from embodied_motion.collision_objects import CollisionObject
from embodied_motion.configuration import load_motion_config
from embodied_motion.direct_interpolation import DirectInterpolationPlanner
from embodied_motion.ik_solver import IkSolver
from embodied_motion.kinematics import RobotKinematics
from embodied_motion.planning_scene import PlanningScene
from embodied_motion.planning_types import GeometryType
from embodied_motion.trajectory_timing import TrajectoryTimer
from embodied_sim.configuration import load_robot_config
from embodied_sim.sim_world import SimWorld

ROOT = Path(__file__).resolve().parents[1]
ROBOT_CFG = load_robot_config(ROOT / "config")
MOTION_CFG = load_motion_config(ROOT / "config")
HOME = np.asarray(ROBOT_CFG.home_arm_qpos, dtype=float)

pytestmark = pytest.mark.unit


def test_planning_scene_is_built_from_explicit_inputs_only():
    scene = PlanningScene(ROBOT_CFG, MOTION_CFG)
    assert scene.objects == ()
    assert scene.carried_object is None
    assert scene.allowed_contacts == ()
    # Default scene model contains the known table + Panda only (no randomized
    # live simulator objects or hidden scenario poses).
    summary = scene._isolated.summary()
    assert summary["object_count"] == 0
    assert summary["carried_object"] is None
    # Objects only enter through explicit add/update/replace operations.
    explicit = CollisionObject(
        "controlled_box",
        GeometryType.BOX,
        (0.65, 0.30, 0.40),
        size_m=(0.04, 0.04, 0.06),
        source="controlled_fixture",
    )
    version = scene.add_object(explicit)
    assert version == 1
    assert [obj.object_id for obj in scene.objects] == ["controlled_box"]


def test_ik_and_planning_do_not_mutate_live_simulation_state():
    world = SimWorld(
        config_dir=ROOT / "config",
        scenario_name="basic_pick_place",
        seed=1001,
        camera_rate_hz=0.0,
        preserve_clock=False,
    )
    world.run_control_ticks(5)
    before_hash = world.physical_state_hash(include_time=True)
    before_qpos = np.asarray(world.data.qpos, dtype=float).copy()
    before_ctrl = np.asarray(world.data.ctrl, dtype=float).copy()
    before_generation = world.reset_generation

    scene = PlanningScene(ROBOT_CFG, MOTION_CFG)
    scene.update_robot_state(HOME)
    scene.add_object(
        CollisionObject(
            "explicit_fixture_obstacle",
            GeometryType.BOX,
            (0.65, 0.30, 0.40),
            size_m=(0.04, 0.04, 0.05),
            source="controlled_fixture",
        )
    )
    kinematics = RobotKinematics(ROBOT_CFG)
    ik_solver = IkSolver(kinematics, MOTION_CFG)
    snapshot = scene.snapshot()
    checker = scene.create_checker_from_snapshot(snapshot)
    target = kinematics.forward_kinematics(
        HOME + np.array([0.12, -0.08, 0.04, 0.08, -0.04, 0.07, 0.03])
    )
    ik_result = ik_solver.solve(target, HOME, checker=checker, number_of_restarts=2)
    assert ik_result.success
    planner = DirectInterpolationPlanner(ROBOT_CFG, MOTION_CFG, kinematics, ik_solver)
    planning = planner.plan(
        HOME,
        goal_configuration=HOME + np.array([0.12, -0.08, 0.04, 0.08, -0.04, 0.07, 0.03]),
        scene=scene,
        timeout_s=2.0,
    )
    assert planning.success
    timer = TrajectoryTimer(ROBOT_CFG, MOTION_CFG)
    timing = timer.time_parameterize(
        planning.geometric_path, checker=checker, scene_version=snapshot.version
    )
    assert timing.success

    assert world.physical_state_hash(include_time=True) == before_hash
    assert np.array_equal(np.asarray(world.data.qpos), before_qpos)
    assert np.array_equal(np.asarray(world.data.ctrl), before_ctrl)
    assert world.reset_generation == before_generation
    # Isolated planning model/data are distinct objects from the live world.
    assert scene.model is not world.model
    assert scene.data is not world.data


def test_planning_runs_without_evaluation_mode_or_privileged_service():
    # This unit test deliberately constructs no ROS graph and no eval_mode state;
    # the motion library depends only on explicit inputs and local config files.
    scene = PlanningScene(ROBOT_CFG, MOTION_CFG)
    assert scene.version == 0
    assert scene.objects == ()
    kinematics = RobotKinematics(ROBOT_CFG)
    target = kinematics.forward_kinematics(HOME)
    ik_solver = IkSolver(kinematics, MOTION_CFG)
    result = ik_solver.solve(target, HOME, number_of_restarts=1, timeout_s=1.0)
    assert result.success
    assert result.position_error_m <= MOTION_CFG.ik.position_tolerance_m
