"""ROS 2 integration tests (require sourced environment and colcon build artifacts)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = [pytest.mark.integration]


def _bash(script: str, timeout: float = 90.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-lc", script],
        cwd=str(ROOT),
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_ros_environment_sourcing_and_interface_generation():
    script = """
set -e
source scripts/env.sh
test "$ROS_DISTRO" = "jazzy"
test "$ROS_AUTOMATIC_DISCOVERY_RANGE" = "LOCALHOST"
test "$PYTHONNOUSERSITE" = "1"
ros2 interface show embodied_interfaces/msg/SceneGraph
ros2 interface show embodied_interfaces/action/PlanTask
python3 - <<'PY'
import json, sys
import numpy, rclpy
from embodied_interfaces.msg import SceneGraph, SafetyStatus
from embodied_interfaces.action import PlanTask
numpy_version = numpy.__version__
print(json.dumps({
    "numpy": numpy_version,
    "numpy_file": numpy.__file__,
    "rclpy": rclpy.__file__,
    "venv_site": str(sys.prefix),
    "scene_graph_fields": SceneGraph.get_fields_and_field_types(),
    "plan_task_goal_fields": PlanTask.Goal.get_fields_and_field_types(),
}))
PY
"""
    proc = _bash(script)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "ObjectNode[] objects" in proc.stdout
    assert "string mode" in proc.stdout
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["numpy"] == "1.26.4"
    assert payload["numpy_file"].startswith("/usr/lib/python3/dist-packages/")
    assert "/opt/ros/jazzy/" in payload["rclpy"]
    assert payload["scene_graph_fields"]["objects"] == "sequence<embodied_interfaces/ObjectNode>"
    assert payload["plan_task_goal_fields"]["mode"] == "string"


def test_ros2_run_env_probe_uses_venv_dependency():
    script = """
set -e
source scripts/env.sh
ros2 run embodied_bringup env_probe
"""
    proc = _bash(script, timeout=60)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.startswith("ENV_PROBE_RESULT ")]
    assert lines, proc.stdout
    payload = json.loads(lines[-1].split(" ", 1)[1])
    assert payload["status"] == "PASS"
    assert payload["pydantic_version"]
    assert ".venv/lib/python3.12/site-packages" in payload["pydantic_file"]
    assert "/opt/ros/jazzy/" in payload["rclpy_file"]
