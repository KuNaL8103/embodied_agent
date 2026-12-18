"""Static architecture checks for the autonomous perception package."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from privileged_boundary_checker import check_package, find_violations

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
PERCEPTION_PACKAGE = SRC / "embodied_perception"
PERCEPTION_MODULE = PERCEPTION_PACKAGE / "embodied_perception"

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
    return sorted(
        path for path in PERCEPTION_MODULE.rglob("*.py") if "__pycache__" not in path.parts
    )


def test_perception_package_passes_privileged_boundary_checker():
    assert check_package(PERCEPTION_PACKAGE) == []
    for path in _runtime_files():
        violations = find_violations(path.read_text(encoding="utf-8"), filename=str(path))
        assert violations == [], violations


def test_perception_has_no_simulator_evaluator_or_mujoco_imports():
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


def test_perception_does_not_reference_simulator_scene_configuration_or_actuators():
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


def test_perception_does_not_import_live_mujoco_or_privileged_modules():
    source = "\n".join(path.read_text(encoding="utf-8") for path in _runtime_files())
    assert "import mujoco" not in source
    assert "from embodied_sim" not in source
    assert "from embodied_eval" not in source
    assert "import embodied_eval" not in source


def test_perception_source_retains_image_provenance_in_debug_and_results():
    node_source = (PERCEPTION_MODULE / "perception_node.py").read_text(encoding="utf-8")
    pipeline_source = (PERCEPTION_MODULE / "perception_pipeline.py").read_text(encoding="utf-8")
    debug_source = (PERCEPTION_MODULE / "debug_visualization.py").read_text(encoding="utf-8")
    # Debug rendering takes the exact captured observation RGB plus model result.
    assert "render_debug_image(bundle.rgb, payload" in node_source
    assert "source_observation_id" in pipeline_source
    assert "validate_rgb_uint8" in debug_source
    # No fallback path invents boxes/masks from configuration or evaluator data.
    assert "ground_truth" not in node_source.lower().replace("ground-truth", "")
