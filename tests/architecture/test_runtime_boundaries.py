"""Static architecture checks for actuator ownership, privileged gating, and fixture isolation."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SIM_PACKAGE = SRC / "embodied_sim" / "embodied_sim"

pytestmark = [pytest.mark.unit, pytest.mark.architecture]


def _src_python_files() -> list[Path]:
    return sorted(path for path in SRC.rglob("*.py") if "__pycache__" not in path.parts)


def _ctrl_write_files() -> dict[Path, list[int]]:
    writes: dict[Path, list[int]] = {}
    for path in _src_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        lines: list[int] = []
        for node in ast.walk(tree):
            targets: list[ast.AST] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for target in targets:
                if isinstance(target, ast.Subscript):
                    value = target.value
                    if isinstance(value, ast.Attribute) and value.attr == "ctrl":
                        lines.append(node.lineno)
                elif isinstance(target, ast.Attribute) and target.attr == "ctrl":
                    lines.append(node.lineno)
        if lines:
            writes[path] = sorted(lines)
    return writes


def test_single_live_actuator_writer_static():
    writes = _ctrl_write_files()
    relative = {path.relative_to(ROOT).as_posix(): lines for path, lines in writes.items()}
    assert set(relative) == {"src/embodied_sim/embodied_sim/sim_world.py"}, relative
    source = (SIM_PACKAGE / "sim_world.py").read_text(encoding="utf-8")
    assert "def _write_actuators" in source
    # Only the _write_actuators helper writes live actuator controls.
    assert len(relative["src/embodied_sim/embodied_sim/sim_world.py"]) == 2
    controller_sources = [
        (SIM_PACKAGE / name).read_text(encoding="utf-8")
        for name in (
            "trajectory_controller.py",
            "gripper_controller.py",
            "sim_node.py",
            "rendering.py",
        )
    ]
    for source_text in controller_sources:
        assert "data.ctrl" not in source_text
    # Controllers are ROS-independent and do not import MuJoCo.
    for name in ("trajectory_controller.py", "gripper_controller.py"):
        text = (SIM_PACKAGE / name).read_text(encoding="utf-8")
        assert "import mujoco" not in text


def test_no_artificial_live_scene_attachment_constraints():
    builder = (SIM_PACKAGE / "model_builder.py").read_text(encoding="utf-8")
    assert "<weld" not in builder
    assert "mocap=" not in builder and "mocap " not in builder
    assert "<equality" not in builder
    # Direct qpos writes are restricted to initial scenario setup / reset in sim_world.
    qpos_writers = []
    for path in _src_python_files():
        text = path.read_text(encoding="utf-8")
        if "data.qpos[" in text and "=" in text:
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                targets = []
                if isinstance(node, ast.Assign):
                    targets = list(node.targets)
                elif isinstance(node, ast.AugAssign):
                    targets = [node.target]
                elif isinstance(node, ast.AnnAssign):
                    targets = [node.target]
                for target in targets:
                    if (
                        isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Attribute)
                        and target.value.attr == "qpos"
                    ):
                        qpos_writers.append(path.relative_to(ROOT).as_posix())
    assert set(qpos_writers) <= {
        "src/embodied_sim/embodied_sim/sim_world.py",
        "src/embodied_sim/embodied_sim/rendering.py",
        "src/embodied_motion/embodied_motion/planning_scene.py",
        "src/embodied_motion/embodied_motion/collision_checker.py",
        "src/embodied_motion/embodied_motion/kinematics.py",
    }, sorted(set(qpos_writers))
    # Isolated planning/kinematics qpos writes must be confined to private
    # MuJoCo models and never import or receive the live simulator world.
    for relative in (
        "src/embodied_motion/embodied_motion/planning_scene.py",
        "src/embodied_motion/embodied_motion/collision_checker.py",
        "src/embodied_motion/embodied_motion/kinematics.py",
    ):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "sim_world" not in text
        assert "SimWorld" not in text
        assert "embodied_sim.privileged" not in text


def test_privileged_provider_imports_are_isolated_and_eval_gated():
    allowed = {
        "src/embodied_sim/embodied_sim/sim_node.py",
        "src/embodied_sim/embodied_sim/privileged/__init__.py",
        "src/embodied_sim/embodied_sim/privileged/ground_truth.py",
    }
    offenders: list[str] = []
    for path in _src_python_files():
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        rel = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            imported: list[str] = []
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported = [node.module]
            if any(
                module == "embodied_sim.privileged" or module.startswith("embodied_sim.privileged.")
                for module in imported
            ):
                if rel not in allowed:
                    offenders.append(f"{rel}:{node.lineno}")
                if rel.endswith("sim_world.py"):
                    offenders.append(f"{rel}:{node.lineno}")
    assert not offenders, offenders
    sim_node_text = (SIM_PACKAGE / "sim_node.py").read_text(encoding="utf-8")
    tree = ast.parse(sim_node_text)
    gated_import_lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test_source = ast.unparse(node.test)
            if "eval_mode" in test_source:
                for inner in ast.walk(node):
                    if (
                        isinstance(inner, ast.ImportFrom)
                        and inner.module == "embodied_sim.privileged"
                    ):
                        gated_import_lines.append(inner.lineno)
    assert gated_import_lines, "privileged provider import must be inside an eval_mode branch"
    # The ground-truth service is only created inside that gated branch.
    assert "self.ground_truth_srv = None" in sim_node_text
    assert "if self.eval_mode:" in sim_node_text


def test_controlled_physics_fixture_is_isolated_from_runtime_packages():
    runtime_files = _src_python_files()
    forbidden_tokens = (
        "controlled_grasp_fixture",
        "validate_grasp_physics",
        "scripts/validation",
        "scripts.validation",
    )
    for path in runtime_files:
        text = path.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert token not in text, (
                f"{path.relative_to(ROOT)} references isolated fixture token {token}"
            )
    fixture_path = ROOT / "scripts/validation/controlled_grasp_fixture.py"
    assert fixture_path.is_file()
    assert not str(fixture_path.resolve()).startswith(str(SRC.resolve()))
    fixture_text = fixture_path.read_text(encoding="utf-8")
    assert "not autonomous" in fixture_text.lower()
    assert "FIXTURE_DISCLOSURE" in fixture_text


def test_tf_snapshot_does_not_publish_object_frames():
    source = (SIM_PACKAGE / "sim_world.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    tf_function = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "tf_snapshot":
            tf_function = node
            break
    assert tf_function is not None
    self_attributes = {
        node.attr
        for node in ast.walk(tf_function)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    }
    assert "scenario" not in self_attributes
    assert not any("object" in attr.lower() for attr in self_attributes)
    assert "ground_truth" not in self_attributes
