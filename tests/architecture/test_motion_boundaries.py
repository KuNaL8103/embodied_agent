"""Static architecture checks for the isolated motion-planning package."""

from __future__ import annotations

from pathlib import Path

import pytest
from privileged_boundary_checker import (
    check_motion_isolation,
    find_violations,
)

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
MOTION_PACKAGE = SRC / "embodied_motion"

pytestmark = [pytest.mark.unit, pytest.mark.architecture]


def test_motion_package_respects_isolated_planning_boundary():
    violations = check_motion_isolation(MOTION_PACKAGE)
    assert violations == [], violations


def test_motion_package_has_no_direct_live_sim_or_privileged_references():
    violations = find_violations(
        (MOTION_PACKAGE / "embodied_motion" / "planning_scene.py").read_text(encoding="utf-8"),
        filename="planning_scene.py",
    )
    assert violations == []
    # Runtime modules may not import the live simulator world or randomized
    # scenario generator; only pure configuration/controller/transform helpers.
    for path in sorted((MOTION_PACKAGE / "embodied_motion").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        assert "embodied_sim.sim_world" not in source, path
        assert "embodied_sim.scenario_generator" not in source, path
        assert "embodied_sim.model_builder" not in source, path
        assert "data.ctrl" not in source, path


def test_motion_boundary_checker_rejects_prohibited_patterns(tmp_path):
    package = tmp_path / "embodied_motion"
    module_dir = package / "embodied_motion"
    module_dir.mkdir(parents=True)
    (module_dir / "__init__.py").write_text("", encoding="utf-8")
    (module_dir / "bad.py").write_text(
        "import embodied_sim.sim_world\n"
        "from embodied_sim.privileged import x\n"
        "def f(data):\n"
        "    data.ctrl[0] = 1.0\n"
        "    data.qpos[0] = 0.0\n"
        "    return '/sim_eval/get_ground_truth'\n",
        encoding="utf-8",
    )
    violations = check_motion_isolation(package)
    assert any("prohibited motion import" in item for item in violations)
    assert any("write actuator controls" in item for item in violations)
    assert any("qpos writes are only allowed" in item for item in violations)
    assert any("prohibited motion interface" in item for item in violations)
