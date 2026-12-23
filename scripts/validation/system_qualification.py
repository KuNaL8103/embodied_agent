#!/usr/bin/env python3
"""Bounded unified-system startup audit and integration qualification wrapper.

Subcommands:
  startup-audit    Launch the unified bringup with eval_mode=false, verify all
                   nodes/readiness/safety nominal, verify privileged evaluation
                   and fault-injection services/topics are absent, then shut
                   down and verify no orphaned processes remain.
  run-qualification Run the single bounded development-seed qualification case
                   from the frozen qualification manifest through the resumable
                   benchmark runner (unified launch + instruction CLI).
  summarize        Print the saved startup audit and qualification summaries.

No large benchmark profile, frozen 80-episode cohort, held-out seed or ablation
is executed by this tool.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for relative in ("scripts/validation", "src/embodied_eval"):
    path = str(ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

from system_benchmark_runner import (  # noqa: E402
    RosSystemClient,
    SystemLaunchProcess,
    _thermal_status,
    _utc_now,
    _write_json,
)

ARTIFACTS = ROOT / "artifacts/system_integration"
QUALIFICATION_MANIFEST = ROOT / "benchmarks/manifests/system_integration_qualification_v1.json"
QUALIFICATION_RUN_ROOT = ARTIFACTS / "qualification"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:  # noqa: BLE001
        return False


def _descendant_pids(root_pid: int) -> list[int]:
    try:
        import psutil

        parent = psutil.Process(root_pid)
        return [int(child.pid) for child in parent.children(recursive=True)]
    except Exception:  # noqa: BLE001
        return []


def startup_audit(
    *,
    ros_domain_id: int = 88,
    timeout_s: float = 120.0,
    scenario: str = "basic_pick_place",
    seed: int = 1013,
) -> dict[str, Any]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    run_dir = ARTIFACTS / "startup_audit_run" / f"{int(time.time())}"
    episode = {
        "episode_id": "startup_audit",
        "scenario": scenario,
        "seed": int(seed),
        "configuration": {"planner_model": "qwen2.5:1.5b-instruct"},
        "experimental_conditions": {"fault_injection": None},
    }
    report: dict[str, Any] = {
        "audit": "unified_system_startup_eval_mode_false",
        "timestamp_utc": _utc_now(),
        "ros_domain_id": int(ros_domain_id),
        "scenario": scenario,
        "seed": int(seed),
        "eval_mode": False,
        "thermal": _thermal_status(),
        "ok": False,
    }
    launch: SystemLaunchProcess | None = None
    client: RosSystemClient | None = None
    started = time.monotonic()
    try:
        launch = SystemLaunchProcess(
            episode=episode,
            run_dir=run_dir,
            ros_domain_id=int(ros_domain_id),
        )
        launch_info = launch.start(
            eval_mode=False,
            injection_metadata_path=run_dir / "injection_metadata.jsonl",
            attempt_id="startup_audit",
        )
        report["launch"] = launch_info
        client = RosSystemClient(
            label="startup_audit",
            ros_domain_id=int(ros_domain_id),
            create_eval_clients=False,
        )
        deadline = time.monotonic() + float(timeout_s)
        readiness: dict[str, Any] = {}
        while time.monotonic() < deadline:
            readiness = client.readiness()
            if (
                readiness["system_ready"]
                and readiness["safety_state"] == "NOMINAL"
                and readiness["monitor_state"] in ("NOMINAL", "WARNING")
                and readiness["joint_states_received"] > 0
            ):
                break
            if launch.system_process is not None and launch.system_process.poll() is not None:
                raise RuntimeError(
                    f"system launch exited early ({launch.system_process.returncode}): "
                    f"{launch.live_logs()}"
                )
            time.sleep(0.2)
        ready_wall_s = round(time.monotonic() - started, 3)
        report["readiness"] = readiness
        report["startup_ready_wall_s"] = ready_wall_s
        if not (
            readiness.get("system_ready")
            and readiness.get("safety_state") == "NOMINAL"
            and readiness.get("joint_states_received", 0) > 0
        ):
            raise TimeoutError(f"unified system not ready within {timeout_s} s: {readiness}")
        node_names = sorted(name for name in client.node.get_node_names() if name)
        report["node_names"] = node_names
        expected_nodes = (
            "sim_node",
            "safety_monitor_node",
            "motion_service_node",
            "perception_node",
            "scene_node",
            "skill_server_node",
            "task_planner_node",
            "executive_node",
            "system_readiness_node",
        )
        report["expected_nodes_present"] = {
            name: any(name in observed for observed in node_names) for name in expected_nodes
        }
        boundary = client.runtime_boundary()
        report["runtime_boundary"] = boundary
        privileged_absent = (
            not boundary.get("privileged_services_present")
            and not boundary.get("privileged_topics_present")
            and not boundary.get("autonomous_privileged_clients")
        )
        report["privileged_interfaces_absent"] = bool(privileged_absent)
        report["fault_injection_proxies_started"] = len(launch.proxy_processes)
        report["logs"] = launch.live_logs()
        root_pid = launch.system_process.pid if launch.system_process is not None else None
        descendants = _descendant_pids(root_pid) if root_pid else []
        report["descendant_process_count_before_shutdown"] = len(descendants)
        report["ok"] = bool(
            report["readiness"]["system_ready"]
            and report["readiness"]["safety_state"] == "NOMINAL"
            and all(report["expected_nodes_present"].values())
            and privileged_absent
            and len(launch.proxy_processes) == 0
        )
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        shutdown: dict[str, Any] = {}
        remaining: list[int] = []
        if launch is not None:
            descendants = []
            if launch.system_process is not None:
                descendants = _descendant_pids(launch.system_process.pid)
            shutdown = launch.stop()
            time.sleep(0.5)
            remaining = [pid for pid in descendants if _pid_alive(pid)]
            report["logs_final"] = launch.live_logs()
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        report["shutdown"] = shutdown
        report["remaining_descendant_pids"] = remaining
        report["clean_shutdown"] = not remaining
        if remaining:
            report["ok"] = False
        report["wall_seconds"] = round(time.monotonic() - started, 3)
        if launch is not None:
            report["process_table_after"] = _process_table_check()
        output_path = ARTIFACTS / "startup_audit.json"
        _write_json(output_path, report)
        report["report_path"] = str(output_path)
        if launch is not None:
            try:
                launch.stop()
            except Exception:  # noqa: BLE001
                pass
    return report


def _process_table_check() -> dict[str, Any]:
    try:
        import psutil

        matches = []
        for proc in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmdline = " ".join(proc.info.get("cmdline") or [])
            except Exception:  # noqa: BLE001
                continue
            if any(
                token in cmdline
                for token in (
                    "embodied_sim sim_node",
                    "embodied_motion safety_monitor_node",
                    "embodied_motion motion_service_node",
                    "embodied_perception perception_node",
                    "embodied_scene scene_node",
                    "embodied_skills skill_server_node",
                    "embodied_task_planning task_planner_node",
                    "embodied_executive executive_node",
                    "embodied_bringup system_readiness_probe",
                )
            ):
                matches.append({"pid": int(proc.info["pid"]), "cmdline": cmdline[:300]})
        return {"matching_autonomy_processes": matches}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def run_qualification(
    *, ros_domain_id: int = 88, startup_timeout_s: float = 180.0
) -> dict[str, Any]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    QUALIFICATION_RUN_ROOT.mkdir(parents=True, exist_ok=True)
    stdout_path = QUALIFICATION_RUN_ROOT / "qualification_run_stdout.json"
    stderr_path = QUALIFICATION_RUN_ROOT / "qualification_run_stderr.log"
    command = [
        "python3",
        str(ROOT / "scripts/validation/system_benchmark_runner.py"),
        "run",
        "--manifest",
        str(QUALIFICATION_MANIFEST),
        "--run-root",
        str(QUALIFICATION_RUN_ROOT),
        "--max-episodes",
        "1",
        "--qualification-mode",
        "--ros-domain-id",
        str(int(ros_domain_id)),
        "--startup-timeout-s",
        f"{float(startup_timeout_s):.1f}",
    ]
    shell_command = "source scripts/env.sh && exec " + " ".join(
        json.dumps(item) for item in command
    )
    started = time.monotonic()
    with (
        stdout_path.open("w", encoding="utf-8") as stdout_handle,
        stderr_path.open("w", encoding="utf-8") as stderr_handle,
    ):
        completed = subprocess.run(
            ["bash", "-lc", shell_command],
            cwd=str(ROOT),
            stdout=stdout_handle,
            stderr=stderr_handle,
            text=True,
            check=False,
        )
    report = {
        "qualification": "bounded_unified_system_integration_v1",
        "timestamp_utc": _utc_now(),
        "command": shell_command,
        "returncode": int(completed.returncode),
        "wall_seconds": round(time.monotonic() - started, 3),
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "run_root": str(QUALIFICATION_RUN_ROOT),
        "manifest_path": str(QUALIFICATION_MANIFEST),
    }
    try:
        report["runner_output"] = json.loads(stdout_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        report["runner_output"] = None
    _write_json(ARTIFACTS / "qualification_invocation.json", report)
    return report


def summarize() -> dict[str, Any]:
    result: dict[str, Any] = {"artifacts_root": str(ARTIFACTS)}
    for name in ("startup_audit.json", "qualification_invocation.json"):
        path = ARTIFACTS / name
        if path.is_file():
            result[name] = json.loads(path.read_text(encoding="utf-8"))
    summary_path = QUALIFICATION_RUN_ROOT / "summary.json"
    if summary_path.is_file():
        result["qualification_summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("startup-audit")
    audit.add_argument("--ros-domain-id", type=int, default=88)
    audit.add_argument("--timeout-s", type=float, default=120.0)
    audit.add_argument("--scenario", default="basic_pick_place")
    audit.add_argument("--seed", type=int, default=1013)
    qual = sub.add_parser("run-qualification")
    qual.add_argument("--ros-domain-id", type=int, default=88)
    qual.add_argument("--startup-timeout-s", type=float, default=180.0)
    sub.add_parser("summarize")
    args = parser.parse_args(argv)
    if args.command == "startup-audit":
        report = startup_audit(
            ros_domain_id=int(args.ros_domain_id),
            timeout_s=float(args.timeout_s),
            scenario=str(args.scenario),
            seed=int(args.seed),
        )
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
        return 0 if report.get("ok") else 1
    if args.command == "run-qualification":
        report = run_qualification(
            ros_domain_id=int(args.ros_domain_id),
            startup_timeout_s=float(args.startup_timeout_s),
        )
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
        return 0 if report.get("returncode") == 0 else 1
    if args.command == "summarize":
        print(json.dumps(summarize(), indent=2, sort_keys=True, default=str))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
