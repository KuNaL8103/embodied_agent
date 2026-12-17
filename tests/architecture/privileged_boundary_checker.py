"""Static AST checker enforcing the privileged-state boundary (D7).

Scope: autonomous packages must not import privileged simulator/evaluator modules or
reference privileged ground-truth object state and evaluation-only interfaces.
This static check is not a substitute for future runtime ROS graph audits.
"""

from __future__ import annotations

import ast
from pathlib import Path

AUTONOMOUS_PACKAGES = (
    "embodied_motion",
    "embodied_perception",
    "embodied_scene",
    "embodied_skills",
    "embodied_task_planning",
    "embodied_executive",
)

PROHIBITED_IMPORT_PREFIXES = (
    "embodied_sim.privileged",
    "embodied_eval",
)
PROHIBITED_NAME_TOKENS = ("ground_truth", "groundtruth", "privileged", "sim_eval")
PROHIBITED_TOPIC_MARKERS = ("/sim_eval/", "/eval/")


def _docstring_nodes(tree: ast.AST) -> set[int]:
    """Return object ids of docstring string constants so docs are never rejected."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0]))
                ids.add(id(node.body[0].value))
    return ids


def _prohibited_topic(value: str) -> bool:
    if not isinstance(value, str):
        return False
    if any(marker in value for marker in PROHIBITED_TOPIC_MARKERS):
        return True
    return value in {"/sim_eval", "/eval"}


def find_violations(source: str, filename: str = "<string>") -> list[str]:
    """Parse Python source and return human-readable privileged-boundary violations."""
    tree = ast.parse(source, filename=filename)
    docstrings = _docstring_nodes(tree)
    violations: list[str] = []

    def report(node: ast.AST, message: str) -> None:
        line = getattr(node, "lineno", "?")
        violations.append(f"{filename}:{line}: {message}")

    def check_import(module: str | None, node: ast.AST) -> None:
        if not module:
            return
        normalized = module.strip().lower()
        for prefix in PROHIBITED_IMPORT_PREFIXES:
            if normalized == prefix or normalized.startswith(prefix + "."):
                report(node, f"prohibited privileged import: {module}")
                return
        for token in PROHIBITED_NAME_TOKENS:
            if token in normalized:
                report(node, f"prohibited privileged module reference: {module}")
                return

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                check_import(alias.name, node)
                if any(token in alias.name.lower() for token in PROHIBITED_NAME_TOKENS):
                    report(node, f"prohibited privileged import alias: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            check_import(node.module, node)
            for alias in node.names:
                imported = alias.name.lower()
                if any(token in imported for token in PROHIBITED_NAME_TOKENS):
                    report(node, f"prohibited privileged symbol import: {alias.name}")
        elif isinstance(node, ast.Name):
            lowered = node.id.lower()
            if any(token in lowered for token in PROHIBITED_NAME_TOKENS):
                report(node, f"prohibited privileged identifier reference: {node.id}")
        elif isinstance(node, ast.Attribute):
            lowered = node.attr.lower()
            if any(token in lowered for token in PROHIBITED_NAME_TOKENS):
                report(node, f"prohibited privileged attribute reference: {node.attr}")
        elif isinstance(node, ast.arg):
            lowered = node.arg.lower()
            if any(token in lowered for token in PROHIBITED_NAME_TOKENS):
                report(node, f"prohibited privileged parameter name: {node.arg}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings:
                continue
            if _prohibited_topic(node.value):
                report(node, f"prohibited evaluation-only interface reference: {node.value!r}")
    return violations


def check_file(path: Path) -> list[str]:
    return find_violations(path.read_text(encoding="utf-8"), filename=str(path))


def check_package(package_root: Path) -> list[str]:
    """Check runtime Python modules of one package (excluding package test directories)."""
    violations: list[str] = []
    module_dir = package_root / package_root.name
    if not module_dir.is_dir():
        return [f"{package_root}: missing package module directory {module_dir.name}"]
    for path in sorted(module_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        violations.extend(check_file(path))
    return violations


def scan_autonomous_packages(src_root: Path) -> dict[str, list[str]]:
    return {package: check_package(src_root / package) for package in AUTONOMOUS_PACKAGES}


MOTION_PROHIBITED_IMPORT_PREFIXES = (
    "embodied_sim.privileged",
    "embodied_sim.sim_world",
    "embodied_sim.scenario_generator",
    "embodied_sim.model_builder",
    "embodied_eval",
    "scripts.validation",
    "scripts.validation.controlled_grasp_fixture",
    "controlled_grasp_fixture",
)
MOTION_PROHIBITED_STRINGS = (
    "/sim_eval",
    "/eval/",
    "get_ground_truth",
    "ground_truth",
    "controlled_grasp_fixture",
    "validate_grasp_physics",
    "scenario_seed",
    "privileged",
)
MOTION_ISOLATED_QPOS_WRITERS = {
    "planning_scene.py",
    "collision_checker.py",
    "kinematics.py",
}
MOTION_ALLOWED_SIM_IMPORTS = {
    "embodied_sim",
    "embodied_sim.configuration",
    "embodied_sim.trajectory_controller",
    "embodied_sim.transforms",
}


def check_motion_isolation(package_root: Path) -> list[str]:
    """Enforce the isolated motion-planning boundary for embodied_motion."""
    module_dir = package_root / package_root.name
    if not module_dir.is_dir():
        return [f"{package_root}: missing package module directory {module_dir.name}"]
    violations: list[str] = []
    for path in sorted(module_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        relative = path.relative_to(module_dir).as_posix()
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            violations.append(f"{relative}: syntax error: {exc}")
            continue
        docstrings = _docstring_nodes(tree)
        for node in ast.walk(tree):
            imported_modules: list[str] = []
            if isinstance(node, ast.Import):
                imported_modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules = [node.module]
            for module in imported_modules:
                normalized = module.strip().lower()
                if any(
                    normalized == prefix or normalized.startswith(prefix + ".")
                    for prefix in MOTION_PROHIBITED_IMPORT_PREFIXES
                ):
                    violations.append(
                        f"{relative}:{getattr(node, 'lineno', '?')}: prohibited motion import "
                        f"{module}"
                    )
                if (
                    normalized.startswith("embodied_sim")
                    and normalized not in MOTION_ALLOWED_SIM_IMPORTS
                ):
                    violations.append(
                        f"{relative}:{getattr(node, 'lineno', '?')}: motion package may only "
                        f"import pure configuration/model helpers from embodied_sim, got {module}"
                    )
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            else:
                targets = []
            for target in targets:
                target_value = target.value if isinstance(target, ast.Subscript) else target
                if isinstance(target_value, ast.Attribute) and target_value.attr == "ctrl":
                    violations.append(
                        f"{relative}:{getattr(node, 'lineno', '?')}: motion package must not "
                        "write actuator controls"
                    )
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Attribute)
                    and target.value.attr == "qpos"
                    and relative not in MOTION_ISOLATED_QPOS_WRITERS
                ):
                    violations.append(
                        f"{relative}:{getattr(node, 'lineno', '?')}: qpos writes are only "
                        "allowed inside isolated planning-scene modules"
                    )
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in docstrings:
                    continue
                lowered = node.value.lower()
                for forbidden in MOTION_PROHIBITED_STRINGS:
                    if forbidden in lowered:
                        violations.append(
                            f"{relative}:{getattr(node, 'lineno', '?')}: prohibited motion "
                            f"interface/fixture reference {node.value!r}"
                        )
                        break
    return violations
