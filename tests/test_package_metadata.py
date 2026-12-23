"""Unit tests for ROS 2 package scaffolding, metadata, and interface definitions."""

from __future__ import annotations

import importlib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

PYTHON_PACKAGES = [
    "embodied_sim",
    "embodied_motion",
    "embodied_perception",
    "embodied_scene",
    "embodied_skills",
    "embodied_task_planning",
    "embodied_executive",
    "embodied_bringup",
    "embodied_eval",
]
ALL_PACKAGES = ["embodied_interfaces", *PYTHON_PACKAGES]

pytestmark = pytest.mark.unit


def test_exactly_ten_planned_ros_packages():
    dirs = sorted(p.name for p in SRC.iterdir() if p.is_dir() and (p / "package.xml").is_file())
    assert dirs == sorted(ALL_PACKAGES)
    assert len(dirs) == 10


@pytest.mark.parametrize("package", ALL_PACKAGES)
def test_package_xml_metadata(package):
    package_xml = SRC / package / "package.xml"
    root = ET.parse(package_xml).getroot()
    assert root.tag == "package"
    assert root.attrib.get("format") == "3"
    assert root.findtext("name") == package
    assert root.findtext("version") == "0.1.0"
    assert root.findtext("license") == "Apache-2.0"
    assert root.findtext("description")
    assert root.findtext("maintainer")
    build_type = root.findtext("export/build_type")
    expected_build_type = "ament_cmake" if package == "embodied_interfaces" else "ament_python"
    assert build_type == expected_build_type
    buildtools = [node.text for node in root.findall("buildtool_depend")]
    expected_tool = "ament_cmake" if package == "embodied_interfaces" else "ament_python"
    assert expected_tool in buildtools


@pytest.mark.parametrize("package", PYTHON_PACKAGES)
def test_ament_python_package_files_and_import(package):
    root = SRC / package
    assert (root / "setup.py").is_file()
    assert (root / "setup.cfg").is_file()
    assert (root / "resource" / package).is_file()
    assert (root / package / "__init__.py").is_file()
    assert (root / "test" / "test_package_metadata.py").is_file()
    assert not (root / "setup.py").read_text(encoding="utf-8").strip() == ""
    module = importlib.import_module(package)
    assert module.__version__ == "0.1.0"


def test_expected_console_entry_points_are_defined():
    bringup_setup = (SRC / "embodied_bringup" / "setup.py").read_text(encoding="utf-8")
    assert "env_probe = embodied_bringup.env_probe:main" in bringup_setup
    sim_setup = (SRC / "embodied_sim" / "setup.py").read_text(encoding="utf-8")
    assert "sim_node = embodied_sim.sim_node:main" in sim_setup
    motion_setup = (SRC / "embodied_motion" / "setup.py").read_text(encoding="utf-8")
    assert "motion_service_node = embodied_motion.motion_service_node:main" in motion_setup
    assert "safety_monitor_node = embodied_motion.safety_monitor_node:main" in motion_setup
    perception_setup = (SRC / "embodied_perception" / "setup.py").read_text(encoding="utf-8")
    assert "perception_node = embodied_perception.perception_node:main" in perception_setup
    scene_setup = (SRC / "embodied_scene" / "setup.py").read_text(encoding="utf-8")
    assert "scene_node = embodied_scene.scene_node:main" in scene_setup
    skills_setup = (SRC / "embodied_skills" / "setup.py").read_text(encoding="utf-8")
    assert "skill_server_node = embodied_skills.skill_node:main" in skills_setup
    planning_setup = (SRC / "embodied_task_planning" / "setup.py").read_text(encoding="utf-8")
    assert "task_planner_node = embodied_task_planning.planner_node:main" in planning_setup
    executive_setup = (SRC / "embodied_executive" / "setup.py").read_text(encoding="utf-8")
    assert "executive_node = embodied_executive.executive_node:main" in executive_setup
    implemented = (
        "embodied_bringup",
        "embodied_sim",
        "embodied_motion",
        "embodied_perception",
        "embodied_scene",
        "embodied_skills",
        "embodied_task_planning",
        "embodied_executive",
    )
    for package in PYTHON_PACKAGES:
        if package in implemented:
            continue
        setup_text = (SRC / package / "setup.py").read_text(encoding="utf-8")
        assert "console_scripts" in setup_text
        # No fake/placeholder robotics nodes are registered in scaffold packages.
        assert " = " not in setup_text.split("console_scripts", 1)[1].split("]", 1)[0]


def test_interfaces_package_contains_expected_v0_definitions():
    interfaces = SRC / "embodied_interfaces"
    expected = {
        "msg": [
            "SafetyStatus",
            "TaskStatus",
            "ObjectDetection",
            "ObjectNode",
            "SpatialRelation",
            "SceneGraph",
        ],
        "srv": [
            "ResetScenario",
            "TriggerEstop",
            "ResetSafety",
            "SolveIK",
            "PlanJointPath",
            "UpdatePlanningScene",
            "GetSceneGraph",
            "GetGroundTruth",
            "GetBehaviorTreeSnapshot",
            "GetSkillState",
            "InjectSimFault",
        ],
        "action": [
            "DetectObjects",
            "UpdateScene",
            "ExecuteSkill",
            "PlanTask",
            "ExecuteInstruction",
        ],
    }
    cmake = (interfaces / "CMakeLists.txt").read_text(encoding="utf-8")
    for kind, names in expected.items():
        directory = interfaces / kind
        actual = sorted(path.stem for path in directory.glob(f"*.{kind}"))
        assert actual == sorted(names)
        for name in names:
            entry = f'"{kind}/{name}.{kind}"'
            assert entry in cmake
    assert "rosidl_generate_interfaces" in cmake
    for dependency in ("builtin_interfaces", "std_msgs", "geometry_msgs", "trajectory_msgs"):
        assert dependency in cmake
    get_ground_truth = (interfaces / "srv" / "GetGroundTruth.srv").read_text(encoding="utf-8")
    assert "evaluation only" in get_ground_truth.lower()
    assert "eval_mode" in get_ground_truth.lower()

    action = (interfaces / "action/ExecuteSkill.action").read_text(encoding="utf-8")
    for field in (
        "string skill_name",
        "string target_object_id",
        "string reference_object_id",
        "string placement_relation",
        "geometry_msgs/Pose target_pose",
        "bool use_target_pose",
        "string parameters_json",
        "uint64 expected_scene_version",
        "bool allow_scene_refresh",
        "string outcome",
        "string holding_state_json",
        "string effects_json",
        "string stage_timings_json",
    ):
        assert field in action, field
    update = (interfaces / "action/UpdateScene.action").read_text(encoding="utf-8")
    for field in ("string mode", "string[] queries", "string manipulation_hint_json"):
        assert field in update, field
    node_message = (interfaces / "msg/ObjectNode.msg").read_text(encoding="utf-8")
    for field in (
        "string interior_json",
        "string measured_quantities_json",
        "string point_cloud_sample_json",
        "string[] manipulation_ineligibility_reasons",
    ):
        assert field in node_message, field
    bringup = SRC / "embodied_bringup"
    launch = bringup / "launch/skills.launch.py"
    assert launch.is_file()
    assert "skills.launch.py" in (bringup / "setup.py").read_text(encoding="utf-8")
    skills = SRC / "embodied_skills" / "embodied_skills"
    for module in (
        "grasp.py",
        "placement.py",
        "holding.py",
        "motion_backend.py",
        "scene_state.py",
        "skills_grasp.py",
        "skills_motion.py",
        "skills_place.py",
        "registry.py",
        "skill_node.py",
    ):
        assert (skills / module).is_file(), module
    assert (ROOT / "config/skills.yaml").is_file()
    assert (ROOT / "config/skill_catalog.yaml").is_file()
    assert (ROOT / "scripts/export_skill_catalog.py").is_file()
    assert (ROOT / "scripts/demo_skills.py").is_file()


def test_interface_files_declare_frames_units_and_eval_documentation():
    interfaces = SRC / "embodied_interfaces"
    scene_graph = (interfaces / "msg" / "SceneGraph.msg").read_text(encoding="utf-8")
    assert "std_msgs/Header header" in scene_graph
    object_node = (interfaces / "msg" / "ObjectNode.msg").read_text(encoding="utf-8")
    assert "geometry_msgs/Pose pose" in object_node
    assert "meters" in object_node.lower()
    plan_task = (interfaces / "action" / "PlanTask.action").read_text(encoding="utf-8")
    assert "Schema-validated JSON" in plan_task
    assert "never executable code" in plan_task
