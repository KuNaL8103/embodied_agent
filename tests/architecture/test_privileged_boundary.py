"""Architecture boundary tests for privileged simulator/evaluator state (Task 1).

These are static AST checks only. Runtime ROS graph audits are deferred to later
tasks that introduce live nodes and privileged evaluation interfaces.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from privileged_boundary_checker import (
    AUTONOMOUS_PACKAGES,
    check_package,
    find_violations,
    scan_autonomous_packages,
)

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
FIXTURE_DIR = ROOT / "tests/fixtures/privileged"

pytestmark = [pytest.mark.unit, pytest.mark.architecture]


def test_autonomous_packages_have_no_privileged_access():
    assert AUTONOMOUS_PACKAGES == (
        "embodied_motion",
        "embodied_perception",
        "embodied_scene",
        "embodied_skills",
        "embodied_task_planning",
        "embodied_executive",
    )
    violations = scan_autonomous_packages(SRC)
    assert all(not items for items in violations.values()), violations


def test_positive_documentation_fixture_is_allowed():
    source = (FIXTURE_DIR / "allowed_documentation.py.txt").read_text(encoding="utf-8")
    assert find_violations(source, filename="allowed_documentation.py") == []


@pytest.mark.parametrize(
    ("fixture", "expected_text"),
    [
        ("prohibited_import.py.txt", "privileged"),
        ("prohibited_service.py.txt", "GetGroundTruth"),
        ("prohibited_topic.py.txt", "/sim_eval/"),
        ("prohibited_name.py.txt", "ground_truth"),
    ],
)
def test_negative_privileged_fixtures_are_detected(fixture, expected_text):
    assert (FIXTURE_DIR / "README.md").is_file(), "test-only privileged fixtures must be documented"
    source = (FIXTURE_DIR / fixture).read_text(encoding="utf-8")
    violations = find_violations(source, filename=fixture)
    assert violations, f"checker failed to detect prohibited fixture {fixture}"
    assert any(expected_text.lower() in item.lower() for item in violations), violations


def test_inline_negative_cases_and_eval_service_reference():
    cases = [
        "import embodied_sim.privileged\n",
        "from embodied_sim.privileged.state import truth\n",
        "import embodied_eval\n",
        "from embodied_interfaces.srv import GetGroundTruth\n",
        "client.call_async('/eval/get_ground_truth')\n",
        "publisher = node.create_publisher(String, '/sim_eval/get_ground_truth', 10)\n",
        "value = simulator.privileged_state\n",
        "def plan(ground_truth_pose):\n    return ground_truth_pose\n",
    ]
    for source in cases:
        assert find_violations(source), f"expected violation for: {source!r}"


def test_comments_and_docstrings_are_not_false_positives():
    source = '''
# Comments about /sim_eval/ and ground_truth are documentation, not code.
"""Interface documentation covering privileged evaluation boundaries (D7)."""


def describe_boundary():
    """Explains why autonomous nodes never consume ground truth or /eval/ topics."""
    return "observation-derived scene only"
'''
    assert find_violations(source, filename="doc_example.py") == []


def test_test_only_fixtures_isolated_outside_src():
    assert not str(FIXTURE_DIR).startswith(str(SRC))
    for package in AUTONOMOUS_PACKAGES:
        assert "fixtures" not in (SRC / package).parts
        assert check_package(SRC / package) == []


def test_checker_reports_syntax_errors_rather_than_passing():
    with pytest.raises(SyntaxError):
        find_violations("def broken(:\n", filename="broken.py")
