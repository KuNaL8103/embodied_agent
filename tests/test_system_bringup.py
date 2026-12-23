"""Unit tests for unified full-system bringup, readiness probe and configuration install."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SYSTEM_LAUNCH = ROOT / "src/embodied_bringup/launch/system.launch.py"

pytestmark = pytest.mark.unit


def _load_launch_module():
    spec = importlib.util.spec_from_file_location("system_launch_under_test", SYSTEM_LAUNCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _declared_arguments(entities):
    arguments = {}
    for entity in entities:
        if type(entity).__name__ == "DeclareLaunchArgument":
            arguments[entity.name] = entity.default_value
    return arguments


def _simple_default(value):
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if hasattr(value, "text"):
        return value.text
    return None


def test_system_launch_declares_required_arguments_and_safe_defaults():
    module = _load_launch_module()
    launch = module.generate_launch_description()
    args = _declared_arguments(launch.entities)
    for name in (
        "scenario",
        "seed",
        "headless",
        "viewer",
        "eval_mode",
        "rtf",
        "camera_rate",
        "camera_width",
        "camera_height",
        "config_dir",
        "model_root",
        "resource_profile",
        "planner_model",
        "planner_timeout_s",
        "planner_keep_alive",
        "perception_timeout",
        "scene_timeout",
        "observation_wait_timeout",
        "enable_trace",
        "executive_tick_period_s",
        "held_grasp_visual_verification",
        "auxiliary_nice",
        "auxiliary_cpus",
        "safety_core_placement",
        "readiness_timeout_s",
        "readiness_settle_s",
        "rviz",
    ):
        assert name in args, f"missing launch argument {name}"
    assert _simple_default(args["scenario"]) == "basic_pick_place"
    assert _simple_default(args["seed"]) == "1001"
    assert _simple_default(args["headless"]) == "true"
    assert _simple_default(args["viewer"]) == "false"
    assert _simple_default(args["eval_mode"]) == "false"
    assert _simple_default(args["rtf"]) == "1.0"
    assert _simple_default(args["camera_rate"]) == "0.25"
    assert _simple_default(args["camera_width"]) == "640"
    assert _simple_default(args["camera_height"]) == "480"
    assert _simple_default(args["resource_profile"]) == "cpu_only"
    assert _simple_default(args["planner_model"]) == "qwen2.5:1.5b-instruct"
    assert _simple_default(args["planner_timeout_s"]) == "300.0"
    assert _simple_default(args["planner_keep_alive"]) == "0s"
    assert _simple_default(args["perception_timeout"]) == "420.0"
    assert _simple_default(args["scene_timeout"]) == "420.0"
    assert _simple_default(args["observation_wait_timeout"]) == "60.0"
    assert _simple_default(args["enable_trace"]) == "true"
    assert _simple_default(args["executive_tick_period_s"]) == "0.02"
    assert _simple_default(args["held_grasp_visual_verification"]) == "config"
    assert _simple_default(args["auxiliary_nice"]) == "10"
    assert _simple_default(args["safety_core_placement"]) == "auto"
    assert _simple_default(args["rviz"]) == "false"
    # Auxiliary pinning is auto-derived only on >=8-CPU hosts with taskset.
    assert _simple_default(args["auxiliary_cpus"]) is not None
    assert "FindPackageShare" in repr(args["config_dir"])
    assert "embodied_bringup" in repr(args["config_dir"])
    assert "config" in repr(args["config_dir"])


def test_system_launch_composes_all_validated_nodes_and_optional_rviz():
    module = _load_launch_module()
    launch = module.generate_launch_description()
    nodes = {}
    for entity in launch.entities:
        if type(entity).__name__ == "Node":
            package = entity._Node__package
            executable = entity._Node__node_executable
            nodes[(str(package), str(executable))] = entity.condition is not None
    expected = {
        ("embodied_sim", "sim_node"),
        ("embodied_motion", "safety_monitor_node"),
        ("embodied_motion", "motion_service_node"),
        ("embodied_perception", "perception_node"),
        ("embodied_scene", "scene_node"),
        ("embodied_skills", "skill_server_node"),
        ("embodied_task_planning", "task_planner_node"),
        ("embodied_executive", "executive_node"),
        ("embodied_bringup", "system_readiness_probe"),
        ("rviz2", "rviz2"),
    }
    assert set(nodes) == expected
    # Only RViz is conditional; every autonomy subsystem starts unconditionally.
    assert nodes[("rviz2", "rviz2")] is True
    assert all(condition is False for key, condition in nodes.items() if key[0] != "rviz2")
    source = SYSTEM_LAUNCH.read_text(encoding="utf-8")
    assert "eval_mode" in source and 'default_value="false"' in source
    assert "planner_keep_alive" in source and 'default_value="0s"' in source
    assert "auxiliary_cpus" in source and "taskset -c" in source
    assert "EMBODIED_SAFETY_CPU" in source
    assert "fault_injection" not in source
    assert "/sim_eval" not in source
    assert "embodied_eval" not in source
    assert "src/" not in source
    assert "Path(__file__)" not in source


def test_bringup_setup_installs_system_launch_config_and_readiness_probe():
    setup = (ROOT / "src/embodied_bringup/setup.py").read_text(encoding="utf-8")
    assert "launch/system.launch.py" in setup
    assert '"share/embodied_bringup/config"' in setup
    assert "system_readiness_probe = embodied_bringup.system_readiness:main" in setup
    config_link = ROOT / "src/embodied_bringup/config"
    assert config_link.is_symlink()
    assert (config_link / "executive.yaml").is_file()
    assert (config_link / "profiles/cpu_only.yaml").is_file()
    assert (config_link / "scenarios/basic_pick_place.yaml").is_file()


def test_executive_node_supports_bounded_held_grasp_parameter():
    from embodied_executive.configuration import ExecutiveConfigError, load_executive_config

    config = load_executive_config(ROOT / "config")
    assert config.options.held_grasp_visual_verification is False
    source = (ROOT / "src/embodied_executive/embodied_executive/executive_node.py").read_text(
        encoding="utf-8"
    )
    assert "declare_parameter(name, default)" in source
    assert '"held_grasp_visual_verification"' in source
    assert "held_grasp_visual_verification parameter must be" in source
    assert ExecutiveConfigError.__name__ in source
