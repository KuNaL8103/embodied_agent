"""Architecture/isolation checks for unified bringup, CLI, manifests and runner."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from privileged_boundary_checker import AUTONOMOUS_PACKAGES, check_package, find_violations

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SYSTEM_LAUNCH = SRC / "embodied_bringup/launch/system.launch.py"
READINESS = SRC / "embodied_bringup/embodied_bringup/system_readiness.py"
CLI = ROOT / "scripts/instruction_cli.py"
RUNNER = ROOT / "scripts/validation/system_benchmark_runner.py"
MANIFEST_TOOL = ROOT / "scripts/validation/benchmark_manifests.py"
MANIFEST_MODULE = SRC / "embodied_eval/embodied_eval/benchmark_manifest.py"
SYSTEM_METRICS = SRC / "embodied_eval/embodied_eval/system_metrics.py"

pytestmark = [pytest.mark.unit, pytest.mark.architecture]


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


def test_unified_bringup_has_no_privileged_eval_or_fault_injection_references():
    assert check_package(SRC / "embodied_bringup") == []
    for path in (SYSTEM_LAUNCH, READINESS):
        violations = find_violations(path.read_text(encoding="utf-8"), filename=str(path))
        assert violations == [], violations
        source = path.read_text(encoding="utf-8")
        for forbidden in (
            "embodied_eval",
            "fault_injection",
            "/sim_eval",
            "get_ground_truth",
            "GetGroundTruth",
            "InjectSimFault",
            "inject_fault",
            "system_benchmark_runner",
            "benchmark_manifests",
        ):
            assert forbidden not in source, f"{path.name} references {forbidden}"
    launch_source = SYSTEM_LAUNCH.read_text(encoding="utf-8")
    assert 'DeclareLaunchArgument("eval_mode", default_value="false")' in launch_source
    for subsystem in (
        '"embodied_sim"',
        '"embodied_motion"',
        '"embodied_perception"',
        '"embodied_scene"',
        '"embodied_skills"',
        '"embodied_task_planning"',
        '"embodied_executive"',
    ):
        assert subsystem in launch_source
    assert '"embodied_eval"' not in launch_source
    assert "scripts/" not in launch_source
    assert "Path(__file__)" not in launch_source


def test_instruction_cli_is_safe_client_without_privileged_or_dynamic_execution():
    violations = find_violations(CLI.read_text(encoding="utf-8"), filename=CLI.name)
    assert violations == [], violations
    source = CLI.read_text(encoding="utf-8")
    for forbidden in (
        "embodied_eval",
        "fault_injection",
        "GetGroundTruth",
        "get_ground_truth",
        "/sim_eval",
        "/safety/reset",
        "ResetSafety",
        "InjectSimFault",
        "execution_options_json = json",
        "--validator",
        "--recovery-enabled",
        "--closed-loop",
        "--allow-unsafe",
    ):
        assert forbidden not in source, forbidden
    tree = ast.parse(source, filename=CLI.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"eval", "exec", "compile", "__import__"}
    imports = {module.split(".")[0] for _line, module in _imported_modules(CLI)}
    assert "subprocess" not in imports
    assert "embodied_eval" not in imports
    assert "embodied_sim" not in imports


def test_evaluator_and_benchmark_tooling_are_separate_from_autonomous_runtime():
    for path in (MANIFEST_MODULE, SYSTEM_METRICS):
        assert path.is_file()
        source = path.read_text(encoding="utf-8")
        assert "embodied_executive" not in source
        assert "embodied_skills" not in source
        assert "embodied_scene" not in source
        assert "embodied_task_planning" not in source
    for path in (RUNNER, MANIFEST_TOOL):
        assert path.is_file()
        assert path != SYSTEM_LAUNCH
    # Autonomous packages never import benchmark manifest/runner/metrics modules.
    forbidden_markers = (
        "benchmark_manifest",
        "benchmark_manifests",
        "system_benchmark_runner",
        "fault_injection",
        "system_metrics",
    )
    for package in AUTONOMOUS_PACKAGES:
        module_dir = SRC / package / package
        for path in sorted(module_dir.rglob("*.py")):
            if "__pycache__" in path.parts or path.name in (
                "executive_node.py",
                "ros_adapters.py",
            ):
                # The executive node only exposes public interfaces and has its own
                # dedicated AST checks in test_executive_boundaries.py.
                pass
            source = path.read_text(encoding="utf-8")
            for marker in forbidden_markers:
                assert marker not in source, f"{path.relative_to(ROOT)} references {marker}"
    # Runner/manifest tooling are separate from normal launch/bringup and CLI.
    assert "system_benchmark_runner" not in SYSTEM_LAUNCH.read_text(encoding="utf-8")
    assert "system_benchmark_runner" not in CLI.read_text(encoding="utf-8")


def test_benchmark_tooling_enforces_mode_gating_and_never_auto_resets_estop():
    runner_source = RUNNER.read_text(encoding="utf-8")
    manifest_source = MANIFEST_MODULE.read_text(encoding="utf-8")
    assert "MAX_BATCH_SIZE = 3" in runner_source
    assert "held_out_evaluation" in runner_source
    assert "requalification_required" in runner_source
    assert "operator_reset_policy" in manifest_source
    assert "never_auto_reset" in manifest_source
    assert "held_out_evaluation" in manifest_source
    for auto_reset in ("/safety/reset", "ResetSafety"):
        assert auto_reset not in runner_source
    assert 'operator_resets_performed_by_runner": False' in runner_source
    assert "unvalidated_plan_execution_allowed" in manifest_source
    assert "ordinary_autonomy_allowed" in manifest_source


def test_fault_injection_module_is_only_referenced_by_evaluator_tooling_and_tests():
    allowed_prefixes = (
        "src/embodied_eval/",
        "scripts/validation/",
        "tests/",
        "scripts/instruction_cli.py",
    )
    for path in sorted((ROOT / "scripts").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        if "fault_injection" not in source and "InjectSimFault" not in source:
            continue
        assert any(relative.startswith(prefix) for prefix in allowed_prefixes), (
            f"unexpected fault-injection reference in {relative}"
        )
    for path in sorted((SRC / "embodied_bringup").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        assert "fault_injection" not in source
