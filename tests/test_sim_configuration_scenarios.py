"""Unit tests for configuration loading and deterministic scenario generation."""

from __future__ import annotations

import copy
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from embodied_sim.configuration import (
    ConfigError,
    configuration_hash,
    load_camera_config,
    load_objects_config,
    load_robot_config,
    load_scenario_config,
    load_simulation_config,
)
from embodied_sim.object_library import object_footprint_radius
from embodied_sim.scenario_generator import (
    TABLE_X_RANGE,
    TABLE_Y_RANGE,
    ScenarioGenerationError,
    ScenarioGenerator,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"

pytestmark = pytest.mark.unit


def test_robot_configuration_mappings_and_limits():
    cfg = load_robot_config(CONFIG_DIR)
    assert cfg.name == "franka_emika_panda"
    assert cfg.model_path.name == "panda.xml"
    assert "franka_emika_panda" in cfg.model_path.parts
    assert len(cfg.mjcf_joint_names) == 7
    assert len(cfg.ros_joint_names) == 7
    assert cfg.ros_joint_names[0] == "panda_joint1"
    assert cfg.ros_gripper_joints == ("panda_finger_joint1", "panda_finger_joint2")
    assert len(cfg.arm_actuators) == 7 and cfg.gripper_actuator == "actuator8"
    assert cfg.tcp_frame == "panda_hand_tcp"
    assert cfg.tcp_offset_in_hand == (0.0, 0.0, 0.1034)
    assert cfg.joint_velocity_limits[:4] == (2.175, 2.175, 2.175, 2.175)
    assert cfg.joint_velocity_limits[4:] == (2.61, 2.61, 2.61)
    assert cfg.joint_effort_limits == (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
    assert cfg.joint_position_limits[1] == (-1.7628, 1.7628)
    assert cfg.gripper_max_width == 0.08
    assert cfg.gripper_closed_pad_gap == 0.003
    assert cfg.body_frame_map["hand"] == "panda_hand"
    assert cfg.body_frame_map["left_finger"] == "panda_leftfinger"
    assert cfg.gripper_position_tolerance > 0.0
    assert cfg.default_goal_tolerance < cfg.default_path_tolerance


def test_simulation_and_camera_configuration_contracts():
    sim = load_simulation_config(CONFIG_DIR)
    assert sim.timestep_s == 0.002
    assert sim.use_sim_time is True
    assert sim.control_period_s == 0.01
    assert sim.depth_encoding == "32FC1"
    assert sim.depth_units == "meters"
    assert sim.camera_rate_hz <= 2.0
    assert sim.renderer_backend == "process"
    assert sim.renderer_startup_timeout_s == 60.0
    assert sim.renderer_shutdown_timeout_s == 5.0
    camera = load_camera_config(CONFIG_DIR)
    assert camera.width == 640 and camera.height == 480
    assert camera.fovy_deg == 45.0
    assert camera.depth_noise_std_m == 0.0
    assert camera.depth_dropout_probability == 0.0
    assert camera.frame_id == "camera_link"
    assert camera.optical_frame_id == "camera_color_optical_frame"
    objects = load_objects_config(CONFIG_DIR)
    for category in (
        "cube",
        "rectangular_block",
        "cylinder",
        "apple",
        "orange",
        "elongated_fruit",
        "cup",
        "irregular_composite",
        "container",
        "tray",
        "obstacle",
        "target_region",
    ):
        assert category in objects["categories"]


def test_configuration_hashes_change_with_scenario_definition_and_seed():
    base = configuration_hash(CONFIG_DIR, "basic_pick_place")
    assert len(base) == 64
    assert base != configuration_hash(CONFIG_DIR, "sorting")
    generator = ScenarioGenerator(CONFIG_DIR)
    a = generator.generate("basic_pick_place", 1001)
    b = generator.generate("basic_pick_place", 1001)
    c = generator.generate("basic_pick_place", 1002)
    assert a.scenario_hash == b.scenario_hash
    assert a.canonical_json() == b.canonical_json()
    assert a.config_hash == b.config_hash == base
    assert a.scenario_hash != c.scenario_hash
    poses_a = [obj.position_m for obj in a.objects]
    poses_c = [obj.position_m for obj in c.objects]
    assert any(math.dist(pa, pc) > 1e-3 for pa, pc in zip(poses_a, poses_c, strict=True))


@pytest.mark.parametrize(
    "scenario_name",
    [
        "basic_pick_place",
        "spatial_placement",
        "sorting",
        "stacking",
        "pushing",
        "obstacle_scene",
        "obstacle_pick_place",
        "pushing_benchmark",
        "cluttered_scene",
        "object_library_showcase",
        "grasp_validation_cube",
        "grasp_validation_cylinder",
        "camera_calibration",
    ],
)
def test_all_scenarios_generate_valid_non_overlapping_layouts(scenario_name):
    generator = ScenarioGenerator(CONFIG_DIR)
    scenario = generator.generate(scenario_name, 1001)
    workspace = load_scenario_config(scenario_name, CONFIG_DIR)["workspace"]
    x_min, x_max = workspace["x"]
    y_min, y_max = workspace["y"]
    reach = workspace.get("reachability", {})
    min_radius = float(reach.get("min_radius_m", 0.0))
    max_radius = float(reach.get("max_radius_m", 10.0))
    clearance = float(load_scenario_config(scenario_name, CONFIG_DIR)["placement"]["clearance_m"])
    assert scenario.objects
    footprints = []
    for obj in scenario.objects:
        radius = object_footprint_radius(obj.kind, obj.params)
        footprints.append((obj.object_id, obj.position_m, radius))
        x, y, z = obj.position_m
        assert x_min + radius - 1e-9 <= x <= x_max - radius + 1e-9
        assert y_min + radius - 1e-9 <= y <= y_max - radius + 1e-9
        assert x - radius >= TABLE_X_RANGE[0] - 1e-9
        assert x + radius <= TABLE_X_RANGE[1] + 1e-9
        assert y - radius >= TABLE_Y_RANGE[0] - 1e-9
        assert y + radius <= TABLE_Y_RANGE[1] + 1e-9
        if obj.category not in ("container", "tray", "obstacle"):
            assert min_radius - 1e-9 <= math.hypot(x, y) <= max_radius + 1e-9
        assert z > scenario.table_top_z
        assert all(math.isfinite(v) for v in obj.position_m)
        assert abs(sum(v * v for v in obj.orientation_wxyz) - 1.0) < 1e-6
        assert obj.density_kg_m3 > 0.0
        assert 0.0 < obj.friction[0] <= 1.5
    for i in range(len(footprints)):
        for j in range(i + 1, len(footprints)):
            name_i, pos_i, radius_i = footprints[i]
            name_j, pos_j, radius_j = footprints[j]
            distance = math.hypot(pos_i[0] - pos_j[0], pos_i[1] - pos_j[1])
            assert distance >= radius_i + radius_j + clearance - 1e-6, (
                f"{name_i} and {name_j} violate clearance: {distance} < "
                f"{radius_i + radius_j + clearance}"
            )


def test_different_seeds_generate_valid_and_distinct_scenes():
    generator = ScenarioGenerator(CONFIG_DIR)
    hashes = set()
    for seed in range(1001, 1007):
        scenario = generator.generate("cluttered_scene", seed)
        hashes.add(scenario.scenario_hash)
        assert len(scenario.objects) >= 7
        assert all(math.isfinite(v) for obj in scenario.objects for v in obj.position_m)
    assert len(hashes) == 6
    # Camera and lighting randomization in cluttered_scene changes with the seed.
    cam_positions = [
        generator.generate("cluttered_scene", seed).camera_position_m for seed in range(1001, 1004)
    ]
    assert len(set(cam_positions)) == 3


def test_open_top_containers_and_cups_have_usable_interiors():
    generator = ScenarioGenerator(CONFIG_DIR)
    scenario = generator.generate("object_library_showcase", 1001)
    by_category = {}
    for obj in scenario.objects:
        by_category.setdefault(obj.category, []).append(obj)
    container = by_category["container"][0]
    width, depth, height = container.params["size"]
    thickness = container.params["wall_thickness"]
    assert width - 2 * thickness > 0.10
    assert depth - 2 * thickness > 0.10
    assert height > 2 * thickness
    tray = by_category["tray"][0]
    assert tray.params["size"][0] - 2 * tray.params["wall_thickness"] > 0.10
    cup = by_category["cup"][0]
    assert cup.params["outer_radius"] - cup.params["wall_thickness"] > 0.02
    assert cup.params["height"] > 0.05
    assert by_category["apple"][0].category == "apple"
    assert by_category["irregular_composite"][0].kind == "composite"


def test_impossible_configuration_fails_with_clear_diagnostics(tmp_path):
    shutil.copytree(CONFIG_DIR, tmp_path / "config")
    scenario_path = tmp_path / "config/scenarios/impossible.yaml"
    scenario_path.write_text(
        """name: impossible
description: Impossible crowded workspace
workspace:
  x: [0.32, 0.36]
  y: [-0.02, 0.02]
  table_z: 0.26
  reachability: {min_radius_m: 0.20, max_radius_m: 0.70}
placement: {max_attempts: 50, clearance_m: 0.02}
objects:
  - {category: cube, count: 4, color: red, size_m: [0.08, 0.08, 0.08]}
""",
        encoding="utf-8",
    )
    generator = ScenarioGenerator(tmp_path / "config")
    with pytest.raises(ScenarioGenerationError) as excinfo:
        generator.generate("impossible", 1001)
    message = str(excinfo.value)
    assert "failed to place" in message
    assert "attempts" in message
    assert "in scenario 'impossible'" in message


def test_invalid_scenario_definitions_are_rejected(tmp_path):
    shutil.copytree(CONFIG_DIR, tmp_path / "config")
    bad_workspace = tmp_path / "config/scenarios/bad_workspace.yaml"
    bad_workspace.write_text(
        """name: bad_workspace
workspace: {x: [0.0, 9.0], y: [-1.0, 1.0], table_z: 0.26}
placement: {max_attempts: 10, clearance_m: 0.01}
objects:
  - {category: cube, count: 1, color: red}
""",
        encoding="utf-8",
    )
    generator = ScenarioGenerator(tmp_path / "config")
    with pytest.raises(ConfigError, match="exceeds table"):
        generator.generate("bad_workspace", 1001)
    bad_category = tmp_path / "config/scenarios/bad_category.yaml"
    bad_category.write_text(
        """name: bad_category
workspace: {x: [0.30, 0.68], y: [-0.30, 0.30], table_z: 0.26}
placement: {max_attempts: 10, clearance_m: 0.01}
objects:
  - {category: impossible_shape, count: 1, color: red}
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="unknown category"):
        generator.generate("bad_category", 1001)
    with pytest.raises(ConfigError, match="invalid scenario name"):
        generator.generate("../basic_pick_place", 1001)
    with pytest.raises(ConfigError):
        generator.generate("basic_pick_place", "not-an-int")  # type: ignore[arg-type]


def test_camera_randomization_is_deterministic_and_bounded():
    generator = ScenarioGenerator(CONFIG_DIR)
    first = generator.generate("cluttered_scene", 4242)
    second = generator.generate("cluttered_scene", 4242)
    camera = load_camera_config(CONFIG_DIR)
    for value, base in zip(first.camera_position_m, camera.position, strict=True):
        assert abs(value - base) <= 0.04 + 1e-9
    assert first.camera_position_m == second.camera_position_m
    assert abs(first.lighting_intensity_scale - 1.0) <= 0.15 + 1e-9


def test_config_mutation_rejected_for_robot_license_and_limits(tmp_path):
    shutil.copytree(CONFIG_DIR, tmp_path / "config")
    robot_path = tmp_path / "config/robot.yaml"
    text = robot_path.read_text(encoding="utf-8").replace("license: Apache-2.0", "license: MIT")
    robot_path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="license"):
        load_robot_config(tmp_path / "config")
    shutil.copy(CONFIG_DIR / "robot.yaml", robot_path)
    objects = copy.deepcopy(load_objects_config(CONFIG_DIR))
    objects["colors"]["red"] = [2.0, 0.0, 0.0, 1.0]
    import yaml

    (tmp_path / "config/objects.yaml").write_text(yaml.safe_dump(objects), encoding="utf-8")
    with pytest.raises(ConfigError, match="color"):
        load_objects_config(tmp_path / "config")


def test_depth_process_handles_invalid_background_and_noise():
    from embodied_sim.camera import CameraCalibration, process_depth

    calibration = CameraCalibration(
        width=4,
        height=3,
        fovy_deg=45.0,
        fx=3.0,
        fy=3.0,
        cx=1.5,
        cy=1.0,
        near_m=0.01,
        far_m=80.0,
        max_range_m=5.0,
        frame_id="camera_link",
        optical_frame_id="camera_color_optical_frame",
    )
    raw = np.array(
        [
            [1.0, np.nan, np.inf, -0.5],
            [0.0, 6.0, 2.0, 3.0],
            [4.999, 0.001, 10.0, 1.5],
        ],
        dtype=np.float32,
    )
    clean, stats = process_depth(raw, calibration)
    assert clean.shape == (3, 4) and clean.dtype == np.float32
    assert np.isfinite(clean).all()
    assert clean[0, 1] == 0.0 and clean[0, 2] == 0.0 and clean[0, 3] == 0.0
    assert clean[1, 0] == 0.0 and clean[1, 1] == 0.0
    assert clean[0, 0] == 1.0 and clean[2, 2] == 0.0
    assert stats["valid_pixels"] == int((clean > 0).sum())
    noisy_a, stats_a = process_depth(
        np.ones((3, 4), dtype=np.float32),
        calibration,
        noise_std_m=0.01,
        dropout_probability=0.5,
        rng=np.random.default_rng(123),
    )
    noisy_b, _ = process_depth(
        np.ones((3, 4), dtype=np.float32),
        calibration,
        noise_std_m=0.01,
        dropout_probability=0.5,
        rng=np.random.default_rng(123),
    )
    assert np.array_equal(noisy_a, noisy_b)
    assert stats_a["dropped_pixels"] > 0
    with pytest.raises(ValueError, match="shape"):
        process_depth(np.ones((2, 2), dtype=np.float32), calibration)


def test_simulation_config_requires_process_renderer_and_bounded_queue(tmp_path):
    source = (CONFIG_DIR / "simulation.yaml").read_text(encoding="utf-8")
    bad_backend = tmp_path / "simulation.yaml"
    bad_backend.write_text(
        source.replace("    backend: process\n", "    backend: thread\n"), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="backend"):
        load_simulation_config(tmp_path)
    bad_latest = tmp_path / "simulation.yaml"
    bad_latest.write_text(
        source.replace("    latest_frame_only: true\n", "    latest_frame_only: false\n"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="latest_frame_only"):
        load_simulation_config(tmp_path)
    bad_timeout = tmp_path / "simulation.yaml"
    bad_timeout.write_text(
        source.replace("    startup_timeout_s: 60.0\n", "    startup_timeout_s: -1.0\n"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="startup_timeout_s"):
        load_simulation_config(tmp_path)
