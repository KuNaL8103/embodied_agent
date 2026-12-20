"""Static architecture checks for the autonomous manipulation skills package."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from privileged_boundary_checker import check_package, find_violations

ROOT = Path(__file__).resolve().parents[2]
SKILLS_PACKAGE = ROOT / "src/embodied_skills"
SKILLS_MODULE = SKILLS_PACKAGE / "embodied_skills"

pytestmark = [pytest.mark.unit, pytest.mark.architecture]

FORBIDDEN_RUNTIME_IMPORTS = (
    "rclpy",
    "rosidl_runtime_py",
    "embodied_interfaces",
    "embodied_sim.privileged",
    "embodied_eval",
)
FORBIDDEN_THIN_NODE_IMPORTS = (
    "embodied_sim.privileged",
    "embodied_sim.sim_world",
    "embodied_sim.model_builder",
    "embodied_sim.scenario_generator",
    "embodied_eval",
)


def _runtime_files() -> list[Path]:
    return sorted(path for path in SKILLS_MODULE.rglob("*.py") if "__pycache__" not in path.parts)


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


def test_skills_package_passes_privileged_boundary_checker():
    assert check_package(SKILLS_PACKAGE) == []
    for path in _runtime_files():
        violations = find_violations(path.read_text(encoding="utf-8"), filename=str(path))
        assert violations == [], violations


def test_ros_independent_skill_cores_do_not_import_ros_or_interfaces():
    offenders: list[str] = []
    for path in _runtime_files():
        if path.name == "skill_node.py":
            continue
        for line, module in _imported_modules(path):
            if module == "embodied_interfaces" or module.startswith("embodied_interfaces."):
                offenders.append(f"{path.name}:{line}: {module}")
            elif module.split(".", 1)[0] in ("rclpy", "rosidl_runtime_py"):
                offenders.append(f"{path.name}:{line}: {module}")
    assert offenders == [], offenders


def test_ros_skill_node_is_thin_and_uses_only_public_interfaces():
    node_path = SKILLS_MODULE / "skill_node.py"
    assert node_path.is_file()
    for line, module in _imported_modules(node_path):
        for prefix in FORBIDDEN_THIN_NODE_IMPORTS:
            if module == prefix or module.startswith(prefix + "."):
                raise AssertionError(f"skill_node.py:{line} imports forbidden {module}")
    source = node_path.read_text(encoding="utf-8")
    assert "ExecuteSkill" in source
    assert "skill_server_node" in (SKILLS_PACKAGE / "setup.py").read_text(encoding="utf-8")
    # Actuation is delegated only through ROS actions/services; no direct
    # simulator or MuJoCo state access appears in the node.
    for forbidden in ("data.ctrl", "data.qpos", "import mujoco", "SimWorld"):
        assert forbidden not in source


def test_autonomous_skills_do_not_reference_privileged_or_eval_interfaces():
    forbidden_strings = (
        "embodied_sim.privileged",
        "embodied_eval",
        "/sim_eval",
        "/eval/",
        "GetGroundTruth",
        "get_ground_truth",
        "scenario_generator",
        "object_library_showcase",
        "cluttered_scene",
        "basic_pick_place",
        "data.ctrl",
        "data.qpos",
    )
    violations: list[str] = []
    for path in _runtime_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        docstrings: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    docstrings.add(id(node.body[0].value))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
            ):
                lowered = node.value.lower()
                for forbidden in forbidden_strings:
                    if forbidden.lower() in lowered:
                        violations.append(
                            f"{path.name}:{getattr(node, 'lineno', '?')}: {node.value!r}"
                        )
    assert violations == [], violations


def test_controlled_physics_fixture_is_explicitly_isolated():
    fixture = ROOT / "scripts/validation/skills_physics_fixture.py"
    assert fixture.is_file()
    text = fixture.read_text(encoding="utf-8")
    assert "FIXTURE_DISCLOSURE" in text
    assert "not autonomous perception-driven manipulation" in text.lower()
    assert "GroundTruthProvider" in text
    runtime_files = _runtime_files()
    for path in runtime_files:
        content = path.read_text(encoding="utf-8")
        assert "skills_physics_fixture" not in content, path
        assert "start_controlled_episode" not in content, path


def test_skill_node_has_single_active_skill_and_cancellation_controls():
    source = (SKILLS_MODULE / "skill_node.py").read_text(encoding="utf-8")
    assert "self._skill_lock" in source
    assert "OutcomeCode.BUSY" in source
    assert "self._cancel_callback" in source
    assert "token.cancel" in source
    assert "OutcomeCode.CANCELLED" in source
