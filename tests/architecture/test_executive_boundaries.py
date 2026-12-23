"""Architecture boundaries for the ROS-independent behavior-tree executive."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from privileged_boundary_checker import check_package, find_violations

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src/embodied_executive"
MODULE = PACKAGE / "embodied_executive"

pytestmark = [pytest.mark.unit, pytest.mark.architecture]

FORBIDDEN_NODE_IMPORTS = (
    "embodied_sim",
    "embodied_sim.privileged",
    "embodied_eval",
    "embodied_motion.motion_backend",
    "embodied_skills.skill_node",
    "mujoco",
    "control_msgs",
)
ROS_FILES = ("executive_node.py", "ros_adapters.py")


def _runtime_files() -> list[Path]:
    return sorted(path for path in MODULE.rglob("*.py") if "__pycache__" not in path.parts)


def _imported_modules(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append((node.lineno, node.module))
    return found


def test_executive_package_passes_privileged_boundary_checker():
    assert check_package(PACKAGE) == []
    for path in _runtime_files():
        violations = find_violations(path.read_text(encoding="utf-8"), filename=str(path))
        assert violations == [], violations


def test_executive_core_is_ros_independent_except_thin_node_and_adapters():
    offenders: list[str] = []
    for path in _runtime_files():
        if path.name in ROS_FILES:
            continue
        for line, module in _imported_modules(path):
            if module.startswith("rclpy") or module.startswith("rosidl_runtime_py"):
                offenders.append(f"{path.name}:{line}: {module}")
            if module == "embodied_interfaces" or module.startswith("embodied_interfaces."):
                offenders.append(f"{path.name}:{line}: {module}")
    assert offenders == [], offenders
    # py_trees is pure Python and used in the ROS-independent behavior core.
    behavior_source = (MODULE / "behavior.py").read_text(encoding="utf-8")
    assert "import py_trees" in behavior_source
    assert "py_trees.decorators" in behavior_source or "decorators" in behavior_source


def test_executive_node_is_thin_and_has_no_actuator_or_privileged_access():
    node_path = MODULE / "executive_node.py"
    source = node_path.read_text(encoding="utf-8")
    for line, module in _imported_modules(node_path):
        for prefix in FORBIDDEN_NODE_IMPORTS:
            if module == prefix or module.startswith(prefix + "."):
                raise AssertionError(f"executive_node.py:{line} imports forbidden {module}")
    for forbidden in (
        "FollowJointTrajectory",
        "GripperCommand",
        "data.ctrl",
        "data.qpos",
        "import mujoco",
        "SimWorld",
        "InjectedSimFault",
    ):
        assert forbidden not in source
    assert "ExecuteInstruction" in source
    assert "executive_node = embodied_executive.executive_node:main" in (
        PACKAGE / "setup.py"
    ).read_text(encoding="utf-8")


def test_executive_never_imports_fault_injection_or_executes_dynamic_code():
    for path in _runtime_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
                assert "subprocess" not in names, path.name
                assert "embodied_eval" not in names, path.name
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in ("subprocess", "embodied_eval"), path.name
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec", "compile"}, path.name
        assert "fault_injection" not in source, path.name


def test_fault_injection_module_is_outside_autonomous_packages():
    assert (ROOT / "src/embodied_eval/embodied_eval/fault_injection.py").is_file()
    for package in (
        "embodied_motion",
        "embodied_perception",
        "embodied_scene",
        "embodied_skills",
        "embodied_task_planning",
        "embodied_executive",
    ):
        for path in (ROOT / "src" / package).rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            assert "fault_injection" not in path.read_text(encoding="utf-8"), path
