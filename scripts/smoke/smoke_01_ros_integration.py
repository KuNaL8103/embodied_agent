#!/usr/bin/env python3
"""Smoke Test 1: ROS 2 Jazzy, project virtual environment, ros2 run and ROS interfaces."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from smoke_common import peak_rss_mib, write_result  # noqa: E402

OUT_DIR = REPO_ROOT / "artifacts/task_1/ros_integration"
COMMAND = "source scripts/env.sh && python3 scripts/smoke/smoke_01_ros_integration.py"
EXPECTED_PACKAGES = [
    "embodied_interfaces",
    "embodied_sim",
    "embodied_motion",
    "embodied_perception",
    "embodied_scene",
    "embodied_skills",
    "embodied_task_planning",
    "embodied_executive",
    "embodied_bringup",
    "embodied_eval",
]


def _run(command: list[str], *, timeout: float = 60.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        cwd=str(REPO_ROOT),
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = {
        "smoke_test": "smoke_01_ros_integration",
        "dependency": "ROS 2 Jazzy + rclpy + project venv dependency bridge",
        "dependency_version": (
            f"ROS_DISTRO={os.environ.get('ROS_DISTRO')} / pydantic {metadata.version('pydantic')}"
        ),
        "command": COMMAND,
        "device_backend": "CPU",
        "expected_behavior": (
            "Source scripts/env.sh, verify ROS 2 Jazzy configuration, list all 10 project "
            "packages, show generated custom interfaces, and launch env_probe with "
            "`ros2 run` so it imports venv-only pydantic, exchanges a pub/sub message, and "
            "shuts down cleanly."
        ),
        "observed_behavior": "",
        "runtime_sec": None,
        "memory": {},
        "status": "FAIL",
        "errors": [],
        "evidence": ["artifacts/task_1/ros_integration/result.json"],
        "measurements": {},
    }
    try:
        env_snapshot = {
            "ROS_DISTRO": os.environ.get("ROS_DISTRO"),
            "ROS_VERSION": os.environ.get("ROS_VERSION"),
            "ROS_AUTOMATIC_DISCOVERY_RANGE": os.environ.get("ROS_AUTOMATIC_DISCOVERY_RANGE"),
            "PYTHONNOUSERSITE": os.environ.get("PYTHONNOUSERSITE"),
            "VIRTUAL_ENV": os.environ.get("VIRTUAL_ENV"),
            "PATH_HEAD": os.environ.get("PATH", "").split(":")[0],
            "PYTHONPATH_HEAD": os.environ.get("PYTHONPATH", "").split(":")[0],
            "session_ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
        }
        assert env_snapshot["ROS_DISTRO"] == "jazzy", "source scripts/env.sh (ROS 2 Jazzy) first"
        assert env_snapshot["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST", (
            "local ROS discovery range not configured; source scripts/env.sh"
        )
        assert env_snapshot["PYTHONNOUSERSITE"] == "1", "PYTHONNOUSERSITE=1 not set"
        assert env_snapshot["VIRTUAL_ENV"] == str(REPO_ROOT / ".venv"), (
            f"project venv not active: {env_snapshot['VIRTUAL_ENV']}"
        )
        assert "site-packages" in env_snapshot["PYTHONPATH_HEAD"], (
            "project venv site-packages missing from PYTHONPATH bridge"
        )
        assert env_snapshot["PYTHONPATH_HEAD"].startswith(str(REPO_ROOT / ".venv")), (
            "venv site-packages must be first on PYTHONPATH for colcon scripts"
        )

        # Direct project-interpreter import check (ROS + venv-only dependencies, no user site).
        import_probe = _run(
            [
                str(REPO_ROOT / ".venv/bin/python"),
                "-c",
                "import json, sys, numpy, rclpy, pydantic; "
                "print(json.dumps({'prefix': sys.prefix, 'numpy_version': numpy.__version__, "
                "'numpy_file': numpy.__file__, 'pydantic_file': pydantic.__file__, "
                "'rclpy_file': rclpy.__file__, 'rclpy_version': rclpy.__version__ if hasattr(rclpy, '__version__') else 'n/a'}))",
            ]
        )
        assert import_probe.returncode == 0, import_probe.stderr
        import_info = json.loads(import_probe.stdout.strip().splitlines()[-1])
        assert import_info["prefix"] == str(REPO_ROOT / ".venv")
        assert import_info["numpy_version"] == "1.26.4", "NumPy ABI baseline drifted"
        assert ".venv" in import_info["pydantic_file"], "pydantic not loaded from project venv"
        assert import_info["numpy_file"].startswith("/usr/lib/python3/dist-packages/"), (
            "system apt NumPy 1.26.4 should be used to avoid ABI conflicts"
        )

        # ros2 package discovery and interface generation.
        pkg_proc = _run(["ros2", "pkg", "list"], timeout=30)
        assert pkg_proc.returncode == 0, pkg_proc.stderr
        listed = sorted(line.strip() for line in pkg_proc.stdout.splitlines() if line.strip())
        missing = [name for name in EXPECTED_PACKAGES if name not in listed]
        assert not missing, f"missing ROS packages: {missing}"
        interfaces = {}
        for interface_name in (
            "embodied_interfaces/msg/SceneGraph",
            "embodied_interfaces/action/PlanTask",
            "embodied_interfaces/srv/GetGroundTruth",
        ):
            proc = _run(["ros2", "interface", "show", interface_name], timeout=20)
            assert proc.returncode == 0, (
                f"ros2 interface show failed for {interface_name}: {proc.stderr}"
            )
            interfaces[interface_name] = proc.stdout.strip()
        (OUT_DIR / "interfaces.txt").write_text(
            "\n\n".join(f"=== {k} ===\n{v}" for k, v in interfaces.items()) + "\n",
            encoding="utf-8",
        )

        # Genuine `ros2 run` test of the ament_python node.
        prefix_proc = _run(["ros2", "pkg", "prefix", "embodied_bringup"], timeout=20)
        assert prefix_proc.returncode == 0, prefix_proc.stderr
        installed_script = Path(prefix_proc.stdout.strip()) / "lib/embodied_bringup/env_probe"
        assert installed_script.is_file(), (
            f"installed env_probe script not found: {installed_script}"
        )
        shebang = installed_script.read_text(encoding="utf-8").splitlines()[0]

        t_run = time.perf_counter()
        probe_proc = _run(["ros2", "run", "embodied_bringup", "env_probe"], timeout=45)
        probe_sec = time.perf_counter() - t_run
        (OUT_DIR / "env_probe_output.txt").write_text(
            f"returncode: {probe_proc.returncode}\n"
            f"shebang: {shebang}\n"
            f"--- stdout ---\n{probe_proc.stdout}\n--- stderr ---\n{probe_proc.stderr}",
            encoding="utf-8",
        )
        assert probe_proc.returncode == 0, (
            f"ros2 run env_probe failed ({probe_proc.returncode}): {probe_proc.stderr[-1000:]}"
        )
        marker_lines = [
            line for line in probe_proc.stdout.splitlines() if line.startswith("ENV_PROBE_RESULT ")
        ]
        assert marker_lines, f"env_probe did not emit result marker: {probe_proc.stdout}"
        probe_result = json.loads(marker_lines[-1].split(" ", 1)[1])
        assert probe_result["status"] == "PASS", probe_result
        assert probe_result["pydantic_version"] == metadata.version("pydantic")
        assert str(REPO_ROOT / ".venv") in probe_result["pydantic_file"], (
            "env_probe did not import pydantic from the project venv"
        )
        assert "/opt/ros/jazzy/" in probe_result["rclpy_file"], (
            "rclpy did not come from ROS 2 Jazzy"
        )
        assert probe_result["python_prefix"] in {"/usr", str(REPO_ROOT / ".venv")}
        assert probe_result["topic"] == "/embodied/env_probe"
        # Clean shutdown: after ros2 run returns, the node process must be gone.
        ps_proc = _run(["pgrep", "-af", "embodied_bringup/env_probe|embodied_env_probe"], timeout=5)
        lingering = [line for line in ps_proc.stdout.splitlines() if "pgrep" not in line]
        assert not lingering, f"lingering env_probe process after shutdown: {lingering}"

        details = {
            "environment": env_snapshot,
            "project_python_imports": import_info,
            "ros_packages_expected": EXPECTED_PACKAGES,
            "ros_packages_verified_present": True,
            "generated_interfaces_verified": sorted(interfaces),
            "installed_env_probe_script": str(installed_script.relative_to(REPO_ROOT)),
            "installed_env_probe_shebang": shebang,
            "ros2_run_command": "ros2 run embodied_bringup env_probe",
            "env_probe_result": probe_result,
            "ros2_run_wall_seconds": round(probe_sec, 3),
            "lingering_node_processes": lingering,
            "module_discovery_note": (
                "ament_python console-script shebang uses /usr/bin/python3; scripts/env.sh bridges "
                "the colcon-generated shebang gap by prepending only .venv site-packages to PYTHONPATH. "
                "PYTHONNOUSERSITE=1 hides ~/.local packages; NumPy remains apt 1.26.4."
            ),
        }
        (OUT_DIR / "ros_integration_details.json").write_text(
            json.dumps(details, indent=2) + "\n", encoding="utf-8"
        )
        result["evidence"].extend(
            [
                "artifacts/task_1/ros_integration/ros_integration_details.json",
                "artifacts/task_1/ros_integration/env_probe_output.txt",
                "artifacts/task_1/ros_integration/interfaces.txt",
            ]
        )
        result["measurements"] = {
            "ros2_run_wall_seconds": round(probe_sec, 3),
            "probe_elapsed_seconds": probe_result["elapsed_sec"],
            "installed_shebang": shebang,
            "pydantic_file_from_venv": probe_result["pydantic_file"],
            "python_executable_used_by_node": probe_result["python_executable"],
            "numpy_version": import_info["numpy_version"],
            "ros_packages_verified": len(EXPECTED_PACKAGES),
            "custom_interfaces_checked": len(interfaces),
        }
        result["memory"] = {"peak_rss_mib": peak_rss_mib()}
        result["status"] = "PASS"
        result["observed_behavior"] = (
            f"ROS 2 Jazzy environment verified with localhost discovery; all {len(EXPECTED_PACKAGES)} "
            f"project packages listed and custom interfaces generated ({len(interfaces)} interface "
            f"definitions shown). `ros2 run embodied_bringup env_probe` completed in {probe_sec:.3f}s "
            f"and imported pydantic {probe_result['pydantic_version']} from {probe_result['pydantic_file']} "
            f"through the venv site-packages bridge (node executable {probe_result['python_executable']}, "
            f"rclpy from /opt/ros/jazzy), completed pub/sub self-handshake, and shut down cleanly."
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
