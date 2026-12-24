"""Unit tests for repository YAML configuration validation."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from embodied_bringup.config_validation import (
    ConfigError,
    load_yaml,
    validate_all_configs,
    validate_perception_config,
    validate_profile,
    validate_robot_config,
    validate_simulation_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"

pytestmark = pytest.mark.unit


def test_all_repository_configs_are_valid():
    summary = validate_all_configs(CONFIG_DIR)
    expected = {
        "robot.yaml": "valid",
        "simulation.yaml": "valid",
        "perception.yaml": "valid",
        "scene.yaml": "valid",
        "planning.yaml": "valid",
        "executive.yaml": "valid",
        "profiles/cpu_only.yaml": "valid",
        "profiles/gpu_split.yaml": "valid",
        "profiles/gpu_full.yaml": "valid",
        "cameras.yaml": "valid",
        "objects.yaml": "valid",
        "validation.yaml": "valid",
    }
    for path in sorted((CONFIG_DIR / "scenarios").glob("*.yaml")):
        expected[f"scenarios/{path.name}"] = "valid"
    assert summary == expected


def test_robot_config_rejects_wrong_license_and_spatial_convention():
    config = load_yaml(CONFIG_DIR / "robot.yaml")
    bad = copy.deepcopy(config)
    bad["robot"]["license"] = "MIT"
    with pytest.raises(ConfigError, match="license"):
        validate_robot_config(bad)

    bad = copy.deepcopy(config)
    bad["spatial_convention"]["positive_x"] = "toward_robot"
    with pytest.raises(ConfigError, match="spatial_convention"):
        validate_robot_config(bad)

    bad = copy.deepcopy(config)
    del bad["robot"]["joint_names"]
    with pytest.raises(ConfigError, match="missing required keys"):
        validate_robot_config(bad)


def test_simulation_config_rejects_time_and_depth_contract_violations():
    config = load_yaml(CONFIG_DIR / "simulation.yaml")
    bad = copy.deepcopy(config)
    bad["simulation"]["use_sim_time"] = False
    with pytest.raises(ConfigError, match="use_sim_time"):
        validate_simulation_config(bad)

    bad = copy.deepcopy(config)
    bad["simulation"]["camera"]["depth_encoding"] = "16UC1"
    with pytest.raises(ConfigError, match="32FC1"):
        validate_simulation_config(bad)

    bad = copy.deepcopy(config)
    bad["simulation"]["single_actuator_owner"] = "multiple"
    with pytest.raises(ConfigError, match="single_actuator_owner"):
        validate_simulation_config(bad)

    bad = copy.deepcopy(config)
    bad["perception_triggering"]["continuous_inference"] = True
    with pytest.raises(ConfigError, match="continuous_inference"):
        validate_simulation_config(bad)

    bad = copy.deepcopy(config)
    bad["simulation"]["rendering"]["backend"] = "thread"
    with pytest.raises(ConfigError, match="backend"):
        validate_simulation_config(bad)

    bad = copy.deepcopy(config)
    bad["simulation"]["rendering"]["latest_frame_only"] = False
    with pytest.raises(ConfigError, match="latest_frame_only"):
        validate_simulation_config(bad)

    bad = copy.deepcopy(config)
    bad["simulation"]["rendering"]["startup_timeout_s"] = 0
    with pytest.raises(ConfigError, match="startup_timeout_s"):
        validate_simulation_config(bad)

    bad = copy.deepcopy(config)
    bad["simulation"]["rendering"]["shutdown_timeout_s"] = -2
    with pytest.raises(ConfigError, match="shutdown_timeout_s"):
        validate_simulation_config(bad)


def test_perception_config_rejects_wrong_models_and_encodings():
    config = load_yaml(CONFIG_DIR / "perception.yaml")
    bad = copy.deepcopy(config)
    bad["perception"]["detection"]["revision"] = "main"
    with pytest.raises(ConfigError, match="40-character"):
        validate_perception_config(bad)

    bad = copy.deepcopy(config)
    bad["perception"]["segmentation"]["model_id"] = "other/model"
    with pytest.raises(ConfigError, match="sam2.1-hiera-tiny"):
        validate_perception_config(bad)

    bad = copy.deepcopy(config)
    bad["perception"]["rgbd"]["depth_units"] = "millimeters"
    with pytest.raises(ConfigError, match="meters"):
        validate_perception_config(bad)


def test_profile_validation_rejects_rule_violations():
    config = load_yaml(CONFIG_DIR / "profiles/cpu_only.yaml")
    bad = copy.deepcopy(config)
    bad["allow_gpu"] = True
    with pytest.raises(ConfigError):
        validate_profile(bad, expected_profile="cpu_only")

    split = load_yaml(CONFIG_DIR / "profiles/gpu_split.yaml")
    bad_split = copy.deepcopy(split)
    bad_split["max_gpu_models_resident"] = 2
    with pytest.raises(ConfigError, match="at most one"):
        validate_profile(bad_split, expected_profile="gpu_split")

    bad_split = copy.deepcopy(split)
    bad_split["resource_safety"]["gpu_temperature_limit_c"] = None
    with pytest.raises(ConfigError, match="gpu_temperature_limit_c"):
        validate_profile(bad_split, expected_profile="gpu_split")

    full = load_yaml(CONFIG_DIR / "profiles/gpu_full.yaml")
    bad_full = copy.deepcopy(full)
    bad_full["requires_measured_capacity"] = False
    with pytest.raises(ConfigError, match="measured hardware capacity"):
        validate_profile(bad_full, expected_profile="gpu_full")

    bad_full = copy.deepcopy(full)
    bad_full["max_gpu_models_resident"] = 1
    with pytest.raises(ConfigError, match="multiple resident"):
        validate_profile(bad_full, expected_profile="gpu_full")

    bad_name = copy.deepcopy(config)
    bad_name["profile"] = "unknown"
    with pytest.raises(ConfigError, match="unknown resource profile"):
        validate_profile(bad_name)

    mismatched = copy.deepcopy(config)
    with pytest.raises(ConfigError, match="does not match filename"):
        validate_profile(mismatched, expected_profile="gpu_split")


def test_load_yaml_missing_and_invalid_files(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_yaml(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("key: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_yaml(bad)
    not_mapping = tmp_path / "list.yaml"
    not_mapping.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="top-level YAML mapping"):
        load_yaml(not_mapping)


def test_planning_config_rejects_remote_endpoint_and_invalid_limits():
    from embodied_bringup.config_validation import validate_planning_config

    config = load_yaml(CONFIG_DIR / "planning.yaml")
    validate_planning_config(config)

    bad = copy.deepcopy(config)
    bad["task_planning"]["llm"]["endpoint"] = "https://api.example.com"
    with pytest.raises(ConfigError, match="local loopback"):
        validate_planning_config(bad)

    bad = copy.deepcopy(config)
    bad["task_planning"]["llm"]["think"] = True
    with pytest.raises(ConfigError, match="think"):
        validate_planning_config(bad)

    bad = copy.deepcopy(config)
    bad["task_planning"]["planning"]["max_repair_attempts"] = 3
    with pytest.raises(ConfigError, match="max_repair_attempts"):
        validate_planning_config(bad)

    bad = copy.deepcopy(config)
    bad["task_planning"]["node"]["action_name"] = ""
    with pytest.raises(ConfigError, match="action_name"):
        validate_planning_config(bad)
