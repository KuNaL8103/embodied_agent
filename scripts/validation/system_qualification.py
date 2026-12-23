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
    ReadinessFailure,
    RosSystemClient,
    SystemLaunchProcess,
    _host_preflight,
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
    preflight_canary_s: float = 5.0,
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
        preflight = _host_preflight(canary_s=float(preflight_canary_s))
        report["preflight"] = preflight
        if not preflight.get("ok"):
            raise RuntimeError(
                "host preflight blocked startup audit: "
                + "; ".join(preflight.get("blocking_reasons", []))
            )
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
        readiness: dict[str, Any] = {}
        try:
            readiness = client.wait_ready(
                float(timeout_s),
                require_ground_truth=False,
                launch_process=launch,
            )
            report["readiness_history"] = readiness.get("readiness_history", [])
        except ReadinessFailure as exc:
            report["readiness"] = exc.status
            report["readiness_history"] = exc.history
            report["failure_category"] = exc.category
            report["readiness_error"] = str(exc)
            raise
        ready_wall_s = round(time.monotonic() - started, 3)
        report["readiness"] = readiness
        report["startup_ready_wall_s"] = ready_wall_s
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
        if "failure_category" not in report:
            lowered = str(exc).lower()
            report["failure_category"] = (
                "HOST_SCHEDULING_STALL"
                if "host preflight blocked" in lowered or "scheduling_stall" in lowered
                else "OTHER"
            )
        if launch is not None:
            report["host_stall_evidence"] = _extract_host_stall_evidence_for_audit(launch)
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
        if output_path.is_file():
            archive_path = ARTIFACTS / (
                "startup_audit_prior_" + str(int(output_path.stat().st_mtime)) + ".json"
            )
            if not archive_path.exists():
                archive_path.write_text(output_path.read_text(encoding="utf-8"), encoding="utf-8")
        _write_json(output_path, report)
        report["report_path"] = str(output_path)
        if launch is not None:
            try:
                launch.stop()
            except Exception:  # noqa: BLE001
                pass
    return report


def _extract_host_stall_evidence_for_audit(launch: SystemLaunchProcess) -> dict[str, Any]:
    from system_benchmark_runner import _extract_host_stall_evidence

    return _extract_host_stall_evidence(launch._tail(launch.system_log, 200000))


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


def _archive_if_exists(path: Path, suffix: str | None = None) -> Path | None:
    if not path.is_file():
        return None
    stamp = str(int(path.stat().st_mtime))
    archive = path.with_name(f"{path.stem}_prior_{stamp}{suffix or path.suffix}")
    if not archive.exists():
        archive.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    return archive


def _boundary_clean(boundary: dict[str, Any] | None) -> bool:
    if not isinstance(boundary, dict):
        return False
    return bool(
        not boundary.get("privileged_services_present")
        and not boundary.get("privileged_topics_present")
        and not boundary.get("autonomous_privileged_clients")
    )


def qualification_checks(
    record: dict[str, Any] | None,
    *,
    runner_returncode: int,
    process_table_after: dict[str, Any],
) -> dict[str, Any]:
    record = record if isinstance(record, dict) else {}
    evaluation = record.get("evaluation") if isinstance(record.get("evaluation"), dict) else {}
    independent = (
        evaluation.get("independent") if isinstance(evaluation.get("independent"), dict) else {}
    )
    autonomous = (
        evaluation.get("autonomous") if isinstance(evaluation.get("autonomous"), dict) else {}
    )
    public_eval = (
        independent.get("public_scene_evaluation")
        if isinstance(independent.get("public_scene_evaluation"), dict)
        else {}
    )
    public_checks = public_eval.get("checks") if isinstance(public_eval.get("checks"), dict) else {}
    fetch = (
        record.get("independent_public_scene_fetch")
        if isinstance(record.get("independent_public_scene_fetch"), dict)
        else {}
    )
    snapshot = (
        record.get("behavior_tree_snapshot")
        if isinstance(record.get("behavior_tree_snapshot"), dict)
        else {}
    )
    result_payload = record.get("result") if isinstance(record.get("result"), dict) else {}
    final_safety = (
        record.get("final_safety") if isinstance(record.get("final_safety"), dict) else {}
    )
    cli = record.get("cli") if isinstance(record.get("cli"), dict) else {}
    shutdown = record.get("shutdown") if isinstance(record.get("shutdown"), dict) else {}
    shutdown_returncodes = (
        shutdown.get("returncodes") if isinstance(shutdown.get("returncodes"), dict) else {}
    )
    launch = record.get("launch") if isinstance(record.get("launch"), dict) else {}
    resets = (
        record.get("operator_resets") if isinstance(record.get("operator_resets"), list) else []
    )
    trace_path = str(result_payload.get("trace_path", "") or "")
    trace_exists = bool(
        record.get("trace_path_exists") and trace_path and Path(trace_path).is_dir()
    )
    remaining_processes = (
        process_table_after.get("matching_autonomy_processes")
        if isinstance(process_table_after, dict)
        else None
    )
    autonomous_proc_table_clean = isinstance(remaining_processes, list) and not remaining_processes
    reset_records_valid = True
    for item in resets:
        if not isinstance(item, dict):
            reset_records_valid = False
            continue
        if item.get("mechanism") != (
            "operator_explicit_safety_reset_after_startup_host_pause_latch"
        ):
            reset_records_valid = False
        if not bool(item.get("safe_to_reset")) or not bool(item.get("success")):
            reset_records_valid = False
    checks = {
        "runner_returncode_zero": int(runner_returncode) == 0,
        "attempt_record_present": bool(record),
        "eval_mode_false": record.get("eval_mode") is False,
        "autonomous_packages_eval_mode_false": (
            record.get("autonomous_packages_eval_mode") is False
        ),
        "evidence_mode_public_scene_graph": (
            record.get("evidence_mode") == "public_scene_graph_fresh_observation"
            and evaluation.get("independent_evidence_source")
            == "public_scene_graph_fresh_observation"
            and evaluation.get("evidence_source") == "public_scene_graph_fresh_observation"
            and independent.get("evidence_source") == "public_scene_graph_fresh_observation"
        ),
        "privileged_ground_truth_not_used": (
            evaluation.get("privileged_ground_truth_used") is False
            and independent.get("privileged_ground_truth_used") is False
            and fetch.get("privileged_ground_truth_used") is False
        ),
        "fresh_public_scene_update_succeeded": bool(fetch.get("success")),
        "post_instruction_public_observation_verified": bool(
            fetch.get("post_instruction_change_verified")
        ),
        "public_scene_evaluation_success": bool(public_eval.get("success"))
        and bool(evaluation.get("task_success")),
        "public_scene_graph_usable": bool(public_checks.get("public_scene_graph_usable")),
        "public_target_inside_container_xy": bool(public_checks.get("target_inside_container_xy")),
        "public_target_on_container_floor": bool(public_checks.get("target_on_container_floor")),
        "public_inside_relation_asserted": bool(public_checks.get("inside_relation_asserted")),
        "autonomous_status_success": str(record.get("status", "")).lower() == "success"
        and str(result_payload.get("status", "")).upper() == "SUCCESS",
        "autonomous_claimed_success": bool(autonomous.get("claimed_success")),
        "autonomous_goal_verified": bool(autonomous.get("goal_verified"))
        and str(autonomous.get("goal_verification_status", "")).upper() == "VERIFIED",
        "cli_exit_code_zero": int(cli.get("exit_code", -1)) == 0,
        "independent_task_success": bool(record.get("task_success"))
        and bool(record.get("independent_task_success")),
        "expected_outcome_satisfied": record.get("expected_outcome_satisfied") is True,
        "trace_exists": trace_exists and len(record.get("trace_events") or []) > 0,
        "behavior_tree_snapshot_available": bool(snapshot.get("available")),
        "final_safety_nominal": (
            str(final_safety.get("state", "")).upper() == "NOMINAL"
            and not bool(final_safety.get("estop_engaged"))
            and str(final_safety.get("monitor_state", "")).upper() in ("NOMINAL", "WARNING")
            and not bool(final_safety.get("monitor_estop_engaged"))
            and not list(final_safety.get("active_faults") or [])
            and not list(final_safety.get("monitor_active_faults") or [])
        ),
        "runtime_boundary_clean_before": _boundary_clean(record.get("runtime_boundary")),
        "runtime_boundary_clean_after": _boundary_clean(record.get("runtime_boundary_after")),
        "runtime_boundary_clean_final": _boundary_clean(record.get("runtime_boundary_final")),
        "no_fault_injection_proxies": not list(launch.get("proxy_commands") or []),
        "operator_resets_bounded_startup_only": len(resets) <= 1 and reset_records_valid,
        "clean_shutdown_no_remaining_autonomy_processes": autonomous_proc_table_clean,
        "shutdown_process_returncode_clean": all(
            int(code) in (0, -2, -15, 130)
            for code in shutdown_returncodes.values()
            if isinstance(code, (int, float))
        )
        and bool(shutdown_returncodes),
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "failed_checks": sorted(name for name, value in checks.items() if not value),
        "shutdown_returncodes": shutdown_returncodes,
        "operator_reset_count": len(resets),
        "trace_path": trace_path,
        "process_table_after": process_table_after,
    }


def run_qualification(
    *,
    ros_domain_id: int = 88,
    startup_timeout_s: float = 180.0,
    auxiliary_cpus: str = "auto",
    safety_core_placement: str = "auto",
    ollama_cpus: str = "auto",
    ollama_nice: int = 10,
    preflight_canary_s: float = 5.0,
    wrapper_preflight_canary_s: float = 10.0,
) -> dict[str, Any]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    QUALIFICATION_RUN_ROOT.mkdir(parents=True, exist_ok=True)
    preflight = _host_preflight(canary_s=float(wrapper_preflight_canary_s))
    preflight_path = ARTIFACTS / "qualification_preflight_latest.json"
    _write_json(preflight_path, preflight)
    if not preflight.get("ok"):
        blocked = {
            "qualification": "bounded_unified_system_integration_v1",
            "timestamp_utc": _utc_now(),
            "preflight_blocked": True,
            "preflight": preflight,
            "qualification_success": False,
            "status": "BLOCKED_PREFLIGHT",
        }
        _write_json(ARTIFACTS / "qualification_preflight_blocked.json", blocked)
        return blocked
    stdout_path = QUALIFICATION_RUN_ROOT / "qualification_run_stdout.json"
    stderr_path = QUALIFICATION_RUN_ROOT / "qualification_run_stderr.log"
    _archive_if_exists(stdout_path)
    _archive_if_exists(stderr_path)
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
        "--force",
        "--qualification-mode",
        "--allow-startup-operator-reset",
        "--auxiliary-cpus",
        str(auxiliary_cpus),
        "--safety-core-placement",
        str(safety_core_placement),
        "--ollama-cpus",
        str(ollama_cpus),
        "--ollama-nice",
        str(int(ollama_nice)),
        "--preflight-canary-s",
        f"{float(preflight_canary_s):.2f}",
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
    report: dict[str, Any] = {
        "qualification": "bounded_unified_system_integration_v1",
        "timestamp_utc": _utc_now(),
        "command": shell_command,
        "returncode": int(completed.returncode),
        "wall_seconds": round(time.monotonic() - started, 3),
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "run_root": str(QUALIFICATION_RUN_ROOT),
        "manifest_path": str(QUALIFICATION_MANIFEST),
        "preflight": preflight,
        "qualification_success": False,
    }
    try:
        report["runner_output"] = json.loads(stdout_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        report["runner_output"] = None
    attempt_record: dict[str, Any] | None = None
    results = (
        report["runner_output"].get("results")
        if isinstance(report.get("runner_output"), dict)
        else None
    )
    if isinstance(results, list) and results:
        last = results[-1] if isinstance(results[-1], dict) else {}
        record_path = str(last.get("attempt_record_path", "") or "")
        if record_path and Path(record_path).is_file():
            try:
                attempt_record = json.loads(Path(record_path).read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                attempt_record = None
    process_table_after = _process_table_check()
    checks = qualification_checks(
        attempt_record,
        runner_returncode=int(completed.returncode),
        process_table_after=process_table_after,
    )
    report["attempt_record_path"] = (
        attempt_record.get("attempt_record_path") if isinstance(attempt_record, dict) else None
    )
    report["qualification_checks"] = checks
    report["qualification_success"] = bool(checks.get("all_passed"))
    report["status"] = "COMPLETE" if report["qualification_success"] else "FAILED"
    invocation_path = ARTIFACTS / "qualification_invocation.json"
    _archive_if_exists(invocation_path)
    _write_json(invocation_path, report)
    _write_json(
        ARTIFACTS / "qualification_result.json",
        {
            "timestamp_utc": _utc_now(),
            "qualification_success": report["qualification_success"],
            "status": report["status"],
            "attempt_record_path": report["attempt_record_path"],
            "manifest_path": str(QUALIFICATION_MANIFEST),
            "qualification_checks": checks,
        },
    )
    return report


def preflight_check(canary_s: float = 10.0) -> dict[str, Any]:
    preflight = _host_preflight(canary_s=float(canary_s))
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    _write_json(ARTIFACTS / "qualification_preflight_latest.json", preflight)
    return preflight


def summarize() -> dict[str, Any]:
    result: dict[str, Any] = {"artifacts_root": str(ARTIFACTS)}
    for name in (
        "startup_audit.json",
        "qualification_invocation.json",
        "qualification_result.json",
        "qualification_preflight_latest.json",
    ):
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
    audit.add_argument("--preflight-canary-s", type=float, default=5.0)
    qual = sub.add_parser("run-qualification")
    qual.add_argument("--ros-domain-id", type=int, default=88)
    qual.add_argument("--startup-timeout-s", type=float, default=180.0)
    qual.add_argument("--auxiliary-cpus", default="auto")
    qual.add_argument("--safety-core-placement", default="auto")
    qual.add_argument("--ollama-cpus", default="auto")
    qual.add_argument("--ollama-nice", type=int, default=10)
    qual.add_argument("--preflight-canary-s", type=float, default=5.0)
    qual.add_argument("--wrapper-preflight-canary-s", type=float, default=10.0)
    preflight = sub.add_parser("preflight")
    preflight.add_argument("--canary-s", type=float, default=10.0)
    sub.add_parser("summarize")
    args = parser.parse_args(argv)
    if args.command == "startup-audit":
        report = startup_audit(
            ros_domain_id=int(args.ros_domain_id),
            timeout_s=float(args.timeout_s),
            scenario=str(args.scenario),
            seed=int(args.seed),
            preflight_canary_s=float(args.preflight_canary_s),
        )
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
        return 0 if report.get("ok") else 1
    if args.command == "run-qualification":
        report = run_qualification(
            ros_domain_id=int(args.ros_domain_id),
            startup_timeout_s=float(args.startup_timeout_s),
            auxiliary_cpus=str(args.auxiliary_cpus),
            safety_core_placement=str(args.safety_core_placement),
            ollama_cpus=str(args.ollama_cpus),
            ollama_nice=int(args.ollama_nice),
            preflight_canary_s=float(args.preflight_canary_s),
            wrapper_preflight_canary_s=float(args.wrapper_preflight_canary_s),
        )
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
        return 0 if report.get("qualification_success") else 1
    if args.command == "preflight":
        report = preflight_check(canary_s=float(args.canary_s))
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
        return 0 if report.get("ok") else 1
    if args.command == "summarize":
        print(json.dumps(summarize(), indent=2, sort_keys=True, default=str))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
