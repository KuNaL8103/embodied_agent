"""Static architecture checks for the autonomous scene-understanding package."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from privileged_boundary_checker import check_package, find_violations

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SCENE_PACKAGE = SRC / "embodied_scene"
SCENE_MODULE = SCENE_PACKAGE / "embodied_scene"

pytestmark = [pytest.mark.unit, pytest.mark.architecture]

PROHIBITED_IMPORT_PREFIXES = (
    "embodied_sim",
    "embodied_eval",
    "mujoco",
    "scenario_generator",
    "object_library",
    "model_builder",
    "sim_world",
)


def _runtime_files() -> list[Path]:
    return sorted(path for path in SCENE_MODULE.rglob("*.py") if "__pycache__" not in path.parts)


def test_scene_package_passes_privileged_boundary_checker():
    assert check_package(SCENE_PACKAGE) == []
    for path in _runtime_files():
        violations = find_violations(path.read_text(encoding="utf-8"), filename=str(path))
        assert violations == [], violations


def test_scene_has_no_simulator_evaluator_or_mujoco_imports():
    violations: list[str] = []
    for path in _runtime_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            imported: list[str] = []
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported = [node.module]
            for module in imported:
                normalized = module.strip().lower()
                for prefix in PROHIBITED_IMPORT_PREFIXES:
                    if normalized == prefix or normalized.startswith(prefix + "."):
                        violations.append(f"{path.relative_to(ROOT)}: imports {module}")
    assert violations == [], violations


def test_scene_does_not_reference_simulator_scene_state_or_actuator_writes():
    forbidden_strings = (
        "objects.yaml",
        "scenario_generator",
        "model_builder",
        "data.ctrl",
        "data.qpos",
        "get_ground_truth",
        "/sim_eval",
        "/eval/",
        "scenario_seed",
        "object_library_showcase",
        "cluttered_scene",
        "basic_pick_place",
    )
    violations: list[str] = []
    for path in _runtime_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        docstrings = set()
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
                            f"{path.relative_to(ROOT)}:{getattr(node, 'lineno', '?')}: "
                            f"forbidden reference {node.value!r}"
                        )
            if isinstance(node, ast.Attribute) and node.attr in ("ctrl", "qpos"):
                violations.append(
                    f"{path.relative_to(ROOT)}:{getattr(node, 'lineno', '?')}: "
                    f"simulator state attribute reference {node.attr}"
                )
    assert violations == [], violations


def test_scene_node_only_marks_live_observations_authoritative():
    node_source = (SCENE_MODULE / "scene_node.py").read_text(encoding="utf-8")
    assert 'source_mode="live_ros"' in node_source
    collision_source = (SCENE_MODULE / "collision.py").read_text(encoding="utf-8")
    assert "OFFLINE_REPLAY_NOT_AUTHORITATIVE" in collision_source
    assert "allow_offline_replay: bool = False" in collision_source
    # The live node never requests or references privileged evaluation interfaces.
    assert "/sim_eval" not in node_source
    assert "GetGroundTruth" not in node_source


def test_scene_runtime_uses_only_calibrated_observation_geometry_and_config():
    geometry_source = (SCENE_MODULE / "geometry.py").read_text(encoding="utf-8")
    assert "def from_camera_info(" in geometry_source
    assert "(u_arr - self.cx)" in geometry_source
    assert "(v_arr - self.cy)" in geometry_source
    pipeline_source = (SCENE_MODULE / "pipeline.py").read_text(encoding="utf-8")
    assert "CameraModel.from_camera_info" in pipeline_source
    assert "transform_world_optical" in pipeline_source
    assert "extract_instance_point_cloud" in pipeline_source
    assert "discover_unknown_obstacles" in pipeline_source
    # Static table configuration is explicitly used only as a consistency prior.
    support_source = (SCENE_MODULE / "support.py").read_text(encoding="utf-8")
    assert "PRIOR_CONFLICT" in support_source
    assert "static_prior_fallback" in support_source
