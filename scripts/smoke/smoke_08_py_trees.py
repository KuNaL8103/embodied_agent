#!/usr/bin/env python3
"""Smoke Test 8: py_trees compatibility with sequence/selector, success and failure leaves."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import py_trees  # noqa: E402

from smoke_common import peak_rss_mib, write_result  # noqa: E402

OUT_DIR = REPO_ROOT / "artifacts/task_1/py_trees"
COMMAND = "source scripts/env.sh && python3 scripts/smoke/smoke_08_py_trees.py"


class CountingLeaf(py_trees.behaviour.Behaviour):
    """Deterministic leaf returning a configured fixed status."""

    def __init__(self, name: str, fixed_status: py_trees.common.Status) -> None:
        super().__init__(name)
        self._fixed_status = fixed_status
        self.tick_count = 0

    def update(self) -> py_trees.common.Status:
        self.tick_count += 1
        return self._fixed_status


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = {
        "smoke_test": "smoke_08_py_trees",
        "dependency": "py_trees (and py_trees_ros availability check)",
        "dependency_version": f"py-trees {metadata.version('py-trees')}",
        "command": COMMAND,
        "device_backend": "CPU",
        "expected_behavior": (
            "Build and tick a behavior tree with Sequence and Selector/fallback behaviors, "
            "successful and failing leaves, and verify deterministic expected statuses and tick counts."
        ),
        "observed_behavior": "",
        "runtime_sec": None,
        "memory": {},
        "status": "FAIL",
        "errors": [],
        "evidence": ["artifacts/task_1/py_trees/result.json"],
        "measurements": {},
    }
    try:
        py_trees_ros_spec = importlib.util.find_spec("py_trees_ros")
        py_trees_ros_error = None
        py_trees_ros_importable = False
        if py_trees_ros_spec is not None:
            try:
                import py_trees_ros  # noqa: F401

                py_trees_ros_importable = True
            except Exception as exc:  # noqa: BLE001
                py_trees_ros_error = f"{type(exc).__name__}: {exc}"
        else:
            py_trees_ros_error = "No module named 'py_trees_ros'"

        apt_candidate = None
        if shutil.which("apt-cache"):
            proc = subprocess.run(
                ["apt-cache", "policy", "ros-jazzy-py-trees-ros"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            for line in proc.stdout.splitlines():
                if "Candidate:" in line:
                    apt_candidate = line.split(":", 1)[1].strip()
                    break
        py_trees_ros_check = {
            "importable": py_trees_ros_importable,
            "error": py_trees_ros_error,
            "apt_package_candidate": apt_candidate,
            "installation_requires_admin": True,
            "future_plan": (
                "Use a thin custom ROS 2 bridge unless ros-jazzy-py-trees-ros is installed "
                "and verified in the target environment for the behavior-tree executive integration."
            ),
        }

        # Main tree: Sequence(memory=True)[Success, fallback Selector(Failure, Success)]
        ok = CountingLeaf("setup_ok", py_trees.common.Status.SUCCESS)
        fail_attempt = CountingLeaf("attempt_fails", py_trees.common.Status.FAILURE)
        backup = CountingLeaf("backup_succeeds", py_trees.common.Status.SUCCESS)
        fallback = py_trees.composites.Selector("fallback", memory=False)
        fallback.add_child(fail_attempt)
        fallback.add_child(backup)
        root = py_trees.composites.Sequence("main_sequence", memory=True)
        root.add_child(ok)
        root.add_child(fallback)

        root.tick_once()
        status_after_tick1 = root.status
        root.tick_once()
        status_after_tick2 = root.status
        assert status_after_tick1 == py_trees.common.Status.SUCCESS
        assert status_after_tick2 == py_trees.common.Status.SUCCESS
        assert ok.status == py_trees.common.Status.SUCCESS
        assert fail_attempt.status == py_trees.common.Status.FAILURE
        assert backup.status == py_trees.common.Status.SUCCESS
        assert ok.tick_count == 2, f"expected one tick per root tick: {ok.tick_count}"
        assert fail_attempt.tick_count == 2
        assert backup.tick_count == 2

        # A sequence containing a failing leaf must return FAILURE without ticking later children.
        untouched = CountingLeaf("after_failure", py_trees.common.Status.SUCCESS)
        failing_sequence = py_trees.composites.Sequence("failing_sequence", memory=True)
        failing_sequence.add_child(CountingLeaf("always_fails", py_trees.common.Status.FAILURE))
        failing_sequence.add_child(untouched)
        failing_sequence.tick_once()
        failing_status = failing_sequence.status
        assert failing_status == py_trees.common.Status.FAILURE
        assert untouched.tick_count == 0

        # A selector whose children all fail must return FAILURE.
        all_fail_selector = py_trees.composites.Selector("all_fail_selector", memory=False)
        all_fail_selector.add_child(CountingLeaf("f1", py_trees.common.Status.FAILURE))
        all_fail_selector.add_child(CountingLeaf("f2", py_trees.common.Status.FAILURE))
        all_fail_selector.tick_once()
        assert all_fail_selector.status == py_trees.common.Status.FAILURE

        tree_unicode = py_trees.display.unicode_tree(root)
        (OUT_DIR / "tree_rendering.txt").write_text(tree_unicode + "\n", encoding="utf-8")
        details = {
            "py_trees_version": metadata.version("py-trees"),
            "py_trees_ros_check": py_trees_ros_check,
            "main_tree": {
                "structure": "Sequence(memory=True)[setup_ok, Selector(memory=False)[attempt_fails, backup_succeeds]]",
                "status_tick_1": str(status_after_tick1),
                "status_tick_2": str(status_after_tick2),
                "leaf_statuses": {
                    "setup_ok": str(ok.status),
                    "attempt_fails": str(fail_attempt.status),
                    "backup_succeeds": str(backup.status),
                },
                "leaf_tick_counts": {
                    "setup_ok": ok.tick_count,
                    "attempt_fails": fail_attempt.tick_count,
                    "backup_succeeds": backup.tick_count,
                },
            },
            "failing_sequence": {
                "status": str(failing_status),
                "later_child_tick_count": untouched.tick_count,
            },
            "all_fail_selector": {"status": str(all_fail_selector.status)},
            "tree_rendering": tree_unicode,
        }
        (OUT_DIR / "tree_details.json").write_text(
            json.dumps(details, indent=2) + "\n", encoding="utf-8"
        )
        result["evidence"].extend(
            [
                "artifacts/task_1/py_trees/tree_details.json",
                "artifacts/task_1/py_trees/tree_rendering.txt",
            ]
        )
        result["measurements"] = {
            "root_status_tick_1": str(status_after_tick1),
            "root_status_tick_2": str(status_after_tick2),
            "setup_ok_tick_count": ok.tick_count,
            "attempt_fails_tick_count": fail_attempt.tick_count,
            "backup_succeeds_tick_count": backup.tick_count,
            "py_trees_ros_importable": py_trees_ros_importable,
        }
        result["memory"] = {"peak_rss_mib": peak_rss_mib()}
        result["status"] = "PASS"
        result["observed_behavior"] = (
            f"py_trees {metadata.version('py-trees')} executed Sequence and Selector trees with expected "
            f"statuses: main sequence SUCCESS, failing sequence FAILURE (later child untouched), "
            f"all-fail selector FAILURE, selector fallback SUCCESS. py_trees_ros importable="
            f"{py_trees_ros_importable} (apt candidate: {apt_candidate})."
        )
    except Exception as exc:  # noqa: BLE001
        result["status"] = "FAIL"
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["errors"].append(traceback.format_exc()[-2000:])
        result["observed_behavior"] = f"FAIL: {type(exc).__name__}: {exc}"
    finally:
        result["runtime_sec"] = round(time.perf_counter() - start, 3)
        result["memory"].setdefault("peak_rss_mib", peak_rss_mib())
        write_result(OUT_DIR / "result.json", result)
        print(
            json.dumps(
                {
                    "smoke_test": result["smoke_test"],
                    "status": result["status"],
                    "runtime_sec": result["runtime_sec"],
                }
            )
        )
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
