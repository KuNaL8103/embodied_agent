"""Architecture boundaries for the local symbolic planning package."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from privileged_boundary_checker import check_package, find_violations

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src/embodied_task_planning"
MODULE = PACKAGE / "embodied_task_planning"

pytestmark = [pytest.mark.unit, pytest.mark.architecture]

FORBIDDEN_NODE_IMPORTS = (
    "embodied_sim",
    "embodied_sim.privileged",
    "embodied_eval",
    "embodied_motion.motion_backend",
    "embodied_skills.skill_node",
    "control_msgs",
)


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


def test_planning_package_passes_privileged_boundary_checker():
    assert check_package(PACKAGE) == []
    for path in _runtime_files():
        violations = find_violations(path.read_text(encoding="utf-8"), filename=str(path))
        assert violations == [], violations


def test_planning_core_is_ros_independent_except_thin_node():
    offenders: list[str] = []
    for path in _runtime_files():
        if path.name == "planner_node.py":
            continue
        for line, module in _imported_modules(path):
            if module.startswith("rclpy") or module.startswith("rosidl_runtime_py"):
                offenders.append(f"{path.name}:{line}: {module}")
            if module == "embodied_interfaces" or module.startswith("embodied_interfaces."):
                offenders.append(f"{path.name}:{line}: {module}")
    assert offenders == [], offenders


def test_planner_node_is_thin_and_has_no_execution_or_motion_clients():
    node_path = MODULE / "planner_node.py"
    assert node_path.is_file()
    for line, module in _imported_modules(node_path):
        for prefix in FORBIDDEN_NODE_IMPORTS:
            if module == prefix or module.startswith(prefix + "."):
                raise AssertionError(f"planner_node.py:{line} imports forbidden {module}")
    source = node_path.read_text(encoding="utf-8")
    assert "PlanTask" in source
    assert "task_planner_node" in (PACKAGE / "setup.py").read_text(encoding="utf-8")
    for forbidden in (
        "ExecuteSkill",
        "/skills/execute",
        "FollowJointTrajectory",
        "GripperCommand",
        "data.ctrl",
        "data.qpos",
        "import mujoco",
        "SimWorld",
    ):
        assert forbidden not in source
    assert "Callback group" in source or "ReentrantCallbackGroup" in source
    assert "threading.Thread" in source


def test_planning_package_never_exposes_shell_or_dynamic_code_execution():
    for path in _runtime_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
                assert "subprocess" not in names, path.name
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "subprocess", path.name
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec", "compile"}, path.name
    plugins = (ROOT / "src/embodied_bringup/setup.py").read_text(encoding="utf-8")
    assert "launch/planning.launch.py" in plugins
    assert (ROOT / "src/embodied_bringup/launch/planning.launch.py").is_file()
    assert (ROOT / "config/planning.yaml").is_file()
