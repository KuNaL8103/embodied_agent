#!/usr/bin/env python3
"""Small bounded genuine live runtime qualification for Task 6C.

Modes:
  preflight  - report resources, thermal telemetry availability and duration bounds.
  nominal    - run one bounded live pick/place qualification episode (privileged or autonomous mode).
  faults     - focused live cancellation, deliberate e-stop/reset, and genuine stale-state fault tests.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "scripts/validation",
    "tests",
    "src/embodied_skills",
    "src/embodied_sim",
    "src/embodied_motion",
    "src/embodied_scene",
    "src/embodied_perception",
    "src/embodied_eval",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

from skills_live_family_manifest import canonical_hash  # noqa: E402
from skills_live_family_runner import (  # noqa: E402
    _log_path,
    aggregate_summary,
    execute_episode,
)

AUDIT_ROOT = REPO_ROOT / "artifacts/manipulation_skills/reliability_audit"
QUAL_ROOT = AUDIT_ROOT / "qualification"
MONITOR_SCRIPT = REPO_ROOT / "scripts/validation/skills_live_stream_monitor.py"
CUBE_SELECTOR = {
    "node_kind": "semantic_object",
    "color": "red",
    "shapes": ["box"],
    "preferred_labels": ["cube", "rectangular_block", "block"],
}
CONTAINER_SELECTOR = {
    "node_kind": "semantic_object",
    "label_contains": "container",
    "color": "blue",
}
# Development seed with a 41.1 mm red cube; comfortably fits the observed
# 0.18 m basic_pick_place container under the existing conservative release
# clearance policy.  Not a calibration, pilot, or held-out seed.
DEFAULT_QUALIFICATION_SEED = 1009


def _qual_case(episode_id: str, seed: int, mode_label: str) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "family": "container_pick_place",
        "seed": int(seed),
        "scenario": "basic_pick_place",
        "target": CUBE_SELECTOR,
        "destination": CONTAINER_SELECTOR,
        "sequence": [
            {
                "skill": "pick",
                "target_role": "target",
                "parameters": {"target_object_id": "{target}", "visual_verification": False},
            },
            {
                "skill": "place",
                "target_role": "target",
                "reference_role": "destination",
                "placement_relation": "inside",
                "parameters": {
                    "held_object_id": "{target}",
                    "destination": {
                        "kind": "container",
                        "container_object_id": "{destination}",
                    },
                    "settle_time_s": 0.5,
                },
            },
        ],
        "post_manipulation_queries": ["red cube", "blue container"],
        "evaluation": {
            "selectors": {
                "target": {"category": "cube", "color": "red"},
                "destination": {"category": "container", "color": "blue"},
            }
        },
        "deadline_s": 900.0,
        "description": f"bounded runtime qualification pick/place ({mode_label}, non-cohort seed)",
    }


def _qual_manifest(cases: list[dict[str, Any]]) -> dict[str, Any]:
    payload = {
        "protocol_version": 1,
        "split": "runtime_qualification_noncohort",
        "mode": "live_ros_qualification",
        "software_version": "0.1.0",
        "sample_trace_period_s": 0.25,
        "settle_observation_delay_s": 0.8,
        "families": [
            {
                "family": "container_pick_place",
                "minimum_episodes": len(cases),
                "required_success_rate": 1.0,
                "episode_ids": [case["episode_id"] for case in cases],
            }
        ],
        "cases": cases,
    }
    payload["manifest_hash"] = canonical_hash(payload)
    return payload


def _read_pressure() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("cpu", "memory", "io"):
        path = Path(f"/proc/pressure/{key}")
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("some"):
                out[key] = {k: float(v) for k, v in (part.split("=") for part in line.split()[1:])}
                break
    return out


def _thermal_telemetry() -> dict[str, Any]:
    readings = []
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            readings.append(float((zone / "temp").read_text(encoding="utf-8").strip()) / 1000.0)
        except Exception:  # noqa: BLE001
            continue
    return {
        "readings_c": readings,
        "available": bool(readings),
        "status": "available" if readings else "unavailable_in_wsl2",
    }


def preflight() -> dict[str, Any]:
    mem_total = mem_available = None
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            mem_total = float(line.split()[1]) / 1024.0
        elif line.startswith("MemAvailable:"):
            mem_available = float(line.split()[1]) / 1024.0
    load1, load5, load15 = os.getloadavg()
    thermal = _thermal_telemetry()
    pressure = _read_pressure()
    cpu_count = os.cpu_count() or 0
    ready = bool(mem_available is not None and mem_available >= 2000.0)
    return {
        "wall_time_unix": time.time(),
        "logical_cpus": cpu_count,
        "affinity_of_qualification_process": sorted(int(v) for v in os.sched_getaffinity(0)),
        "load_average": [load1, load5, load15],
        "mem_total_mib": mem_total,
        "mem_available_mib": mem_available,
        "pressure": pressure,
        "thermal": thermal,
        "gpu": "cpu_only_no_gpu_enabled",
        "estimated_durations_s": {
            "privileged_nominal_episode": "300-600 (bounded deadline 900)",
            "autonomous_nominal_episode": "300-600 (bounded deadline 900)",
            "focused_fault_tests": "60-150",
            "all_bounded_task6c_qualification": "<= 1350 wall-clock plus bounded process cleanup",
        },
        "recommended_bounds": {
            "max_nominal_episodes": 3,
            "episode_deadline_s": 900,
            "no_unattended_multi_hour_run": True,
            "stop_if_mem_available_below_mib": 2000,
            "cpu_thermal_telemetry_required_if_available": True,
        },
        "resources_ok_to_start": ready,
    }


def _parse_stack_log(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False, "path": str(path)}
    text = path.read_text(encoding="utf-8", errors="replace")
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
    slow_phases = []
    for match in re.finditer(r"slow ROS/sim phase ([^:]+): ([0-9.]+) s", clean):
        slow_phases.append({"phase": match.group(1), "seconds": float(match.group(2))})
    scheduling_gaps = [float(v) for v in re.findall(r"scheduling gap observed: ([0-9.]+) s", clean)]
    perception_completions = []
    for line in clean.splitlines():
        if "perception_request_complete" not in line or "{" not in line:
            continue
        try:
            payload = json.loads(line[line.index("{") :])
        except Exception:  # noqa: BLE001
            continue
        perception_completions.append(
            {
                "duration_s": payload.get("worker_completed"),
                "detection_count": payload.get("detection_count"),
                "completion_status": payload.get("completion_status"),
                "observation_id": payload.get("observation_id"),
            }
        )
    placement_lines = [line for line in clean.splitlines() if "safety-core placement" in line]
    privileged_error_lines = [
        line
        for line in clean.splitlines()
        if (
            "privileged" in line.lower()
            or "/sim_eval" in line
            or "/eval/" in line
            or "ground truth" in line.lower()
            or "ground_truth" in line.lower()
        )
        and any(token in line.lower() for token in ("error", "fail", "disabled", "unavail"))
        and "evaluation mode enabled" not in line.lower()
    ]
    shutdown_escalations = [line for line in clean.splitlines() if "failed to terminate" in line]
    slow_phase_by_type: dict[str, list[float]] = {}
    for item in slow_phases:
        slow_phase_by_type.setdefault(item["phase"], []).append(item["seconds"])
    return {
        "available": True,
        "path": str(path),
        "slow_phase_count": len(slow_phases),
        "slow_phase_warnings": slow_phases,
        "slow_phase_by_type": slow_phase_by_type,
        "monitor_scheduling_gap_warnings_s": scheduling_gaps,
        "monitor_scheduling_gap_warning_count": len(scheduling_gaps),
        "monitor_scheduling_gap_max_s": max(scheduling_gaps, default=0.0),
        "perception_completions": perception_completions,
        "hold_placements": placement_lines,
        "traceback_present": "Traceback (most recent call last)" in clean,
        "privileged_interface_error_lines": privileged_error_lines,
        "shutdown_escalation_count": len(shutdown_escalations),
        "contains_privileged_interface_error": bool(privileged_error_lines),
    }


def _start_stream_monitor(
    output_path: Path, domain_id: int, max_duration_s: float
) -> subprocess.Popen[str]:
    env = dict(os.environ)
    env["ROS_DOMAIN_ID"] = str(domain_id)
    log_path = output_path.with_suffix(".monitor.log")
    handle = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [
            sys.executable,
            str(MONITOR_SCRIPT),
            "--output",
            str(output_path),
            "--domain-id",
            str(domain_id),
            "--max-duration-s",
            str(max_duration_s),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    process._log_handle = handle  # type: ignore[attr-defined]
    return process


def _stop_stream_monitor(process: subprocess.Popen[str]) -> None:
    if process.poll() is None:
        try:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=5.0)
        except Exception:  # noqa: BLE001
            try:
                process.kill()
                process.wait(timeout=3.0)
            except Exception:  # noqa: BLE001
                pass
    handle = getattr(process, "_log_handle", None)
    if handle is not None:
        try:
            handle.close()
        except Exception:  # noqa: BLE001
            pass


def run_nominal(
    eval_mode: bool, seed: int, domain_id: int, run_name: str | None = None
) -> dict[str, Any]:
    stamp = (
        run_name
        or f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}_{'privileged' if eval_mode else 'autonomous'}"
    )
    run_root = QUAL_ROOT / "nominal" / stamp
    run_root.mkdir(parents=True, exist_ok=True)
    episode_id = f"qualification__basic_pick_place__seed_{seed}__{'privileged' if eval_mode else 'autonomous'}"
    case = _qual_case(episode_id, int(seed), "privileged" if eval_mode else "autonomous")
    manifest = _qual_manifest([case])
    monitor_path = run_root / "stream_metrics.json"
    monitor = _start_stream_monitor(monitor_path, domain_id, float(case["deadline_s"]) + 90.0)
    time.sleep(1.0)
    record = execute_episode(
        manifest=manifest,
        case=case,
        run_root=run_root,
        attempt=1,
        eval_mode=bool(eval_mode),
        domain_id=int(domain_id),
        startup_timeout_s=180.0,
    )
    _stop_stream_monitor(monitor)
    stream_metrics = None
    if monitor_path.is_file():
        try:
            stream_metrics = json.loads(monitor_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            stream_metrics = {"error": f"{type(exc).__name__}: {exc}"}
    log_path = _log_path(run_root, episode_id, 1)
    log_metrics = _parse_stack_log(log_path)
    summary = aggregate_summary(manifest, run_root)
    safety_state_counts: dict[str, int] = {}
    for event in record.get("safety_events", []):
        state = str(event.get("state"))
        safety_state_counts[state] = safety_state_counts.get(state, 0) + 1
    expected_status = "success" if eval_mode else "success_unverified"
    all_requirements_satisfied = bool(
        record.get("status") == expected_status
        and record.get("post_observation_ok")
        and record.get("runtime_boundary_check", {}).get("ok")
        and record.get("runtime_boundary_after_check", {}).get("ok")
        and record.get("final_safety_status", {}).get("state") == "NOMINAL"
        and not record.get("final_safety_status", {}).get("estop_engaged")
    )
    nominal_summary = {
        "event": "qualification_nominal",
        "eval_mode": bool(eval_mode),
        "seed": int(seed),
        "run_root": str(run_root),
        "episode_id": episode_id,
        "record": record,
        "stream_metrics": stream_metrics,
        "stack_log_metrics": log_metrics,
        "summary": summary,
        "safety_event_state_counts": safety_state_counts,
        "safety_fault_or_estop_events": [
            event
            for event in record.get("safety_events", [])
            if str(event.get("state")) in ("ESTOP", "FAULT", "DEGRADED")
        ],
        "recoveries_during_case": len(record.get("recoveries_during_case", [])),
        "post_manipulation_observation_success": bool(
            record.get("post_manipulation_observation_success")
        ),
        "rendering_diagnostics_end": record.get("rendering_diagnostics_end", {}),
        "resources": record.get("resources", {}),
        "all_requirements_satisfied": all_requirements_satisfied,
    }
    report_path = run_root / "qualification_result.json"
    report_path.write_text(
        json.dumps(nominal_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    nominal_summary["result_path"] = str(report_path)
    return nominal_summary


def _wait_until(predicate: Any, timeout_s: float, description: str) -> float:
    started = time.monotonic()
    deadline = started + float(timeout_s)
    while time.monotonic() < deadline:
        if predicate():
            return time.monotonic() - started
        time.sleep(0.02)
    raise TimeoutError(f"timed out waiting for {description}")


def run_faults(domain_id: int = 91) -> dict[str, Any]:
    os.environ["ROS_DOMAIN_ID"] = str(domain_id)
    from action_msgs.msg import GoalStatus
    from control_msgs.action import FollowJointTrajectory
    from motion_ros_test_utils import MotionStackHarness, SyntheticJointStatePublisher
    from rclpy.action import ActionClient
    from sim_ros_test_utils import HOME, JOINT_NAMES, make_goal

    results: dict[str, Any] = {"event": "qualification_faults", "domain_id": domain_id}
    harness: MotionStackHarness | None = None
    publisher: SyntheticJointStatePublisher | None = None
    publisher2: SyntheticJointStatePublisher | None = None
    action_client = None
    try:
        harness = MotionStackHarness(
            scenario="basic_pick_place",
            seed=1001,
            eval_mode=False,
            camera_rate=0.0,
            use_motion_launch=False,
            start_safety_monitor=True,
            log_name="qualification_faults",
        )
        harness.start()
        harness.wait_nominal_home(timeout_s=20.0)
        harness.wait_fresh_state(5.0)
        action_client = ActionClient(
            harness.node, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory"
        )
        try:
            _wait_until(lambda: action_client.server_is_ready(), 10.0, "arm action server")
        except Exception:  # noqa: BLE001
            pass
        # --- Cancellation during an active operation -------------------------
        target = (
            np.asarray(HOME) + np.array([0.22, -0.10, 0.05, 0.10, -0.05, 0.08, 0.05])
        ).tolist()
        first_send = action_client.send_goal_async(make_goal(target, 3.0))
        _wait_until(lambda: first_send.done(), 8.0, "cancellation goal acceptance")
        handle = first_send.result()
        if handle is None or not handle.accepted:
            raise RuntimeError("cancellation test goal rejected")
        harness.spin_for(0.45)
        start_joints = np.array([harness.latest["joints"].get(name, 0.0) for name in JOINT_NAMES])
        cancel_started = time.monotonic()
        cancel_future = handle.cancel_goal_async()
        _wait_until(lambda: cancel_future.done(), 5.0, "cancel ack")
        cancel_ack_s = time.monotonic() - cancel_started
        result_future = handle.get_result_async()
        _wait_until(lambda: result_future.done(), 8.0, "canceled goal result")
        cancel_total_s = time.monotonic() - cancel_started
        cancel_result = result_future.result()
        time.sleep(0.25)
        after_cancel_joints = np.array(
            [harness.latest["joints"].get(name, 0.0) for name in JOINT_NAMES]
        )
        cancel_safety = harness.latest["safety"]
        results["cancellation"] = {
            "success": bool(
                cancel_result.status == GoalStatus.STATUS_CANCELED
                and str(cancel_safety.state) == "NOMINAL"
                and cancel_ack_s < 1.0
            ),
            "action_status": int(cancel_result.status),
            "expected_status_canceled": int(GoalStatus.STATUS_CANCELED),
            "cancel_ack_latency_s": round(cancel_ack_s, 4),
            "cancel_result_latency_s": round(cancel_total_s, 4),
            "movement_before_cancel_rad": float(np.max(np.abs(np.asarray(target) - start_joints))),
            "max_joint_delta_after_stop_0p25s": float(
                np.max(np.abs(after_cancel_joints - start_joints))
            ),
            "safety_state": str(cancel_safety.state),
            "monitor_state": str(harness.latest["monitor_status"].state)
            if harness.latest["monitor_status"] is not None
            else None,
        }
        # --- Deliberate e-stop during active motion and explicit recovery ---
        send = action_client.send_goal_async(make_goal(target, 3.0))
        _wait_until(lambda: send.done(), 8.0, "estop goal acceptance")
        handle = send.result()
        if handle is None or not handle.accepted:
            raise RuntimeError("e-stop test goal rejected")
        harness.spin_for(0.4)
        estop_started = time.monotonic()
        estop_response = harness.trigger_estop("qualification deliberate e-stop")
        estop_service_s = time.monotonic() - estop_started
        result_future = handle.get_result_async()
        _wait_until(lambda: result_future.done(), 8.0, "estop goal abort result")
        estop_result = result_future.result()
        estop_result_s = time.monotonic() - estop_started
        estop_stop_time = _wait_until(
            lambda: str(harness.latest["safety"].state) == "ESTOP",
            3.0,
            "latched ESTOP status",
        )
        time.sleep(0.2)
        stop_start_joints = np.array(
            [harness.latest["joints"].get(name, 0.0) for name in JOINT_NAMES]
        )
        harness.spin_for(0.25)
        stop_end_joints = np.array(
            [harness.latest["joints"].get(name, 0.0) for name in JOINT_NAMES]
        )
        stationary_delta = float(np.max(np.abs(stop_end_joints - stop_start_joints)))
        monitor_after_estop = harness.latest["monitor_status"]
        recovery_started = time.monotonic()
        reset_response = harness.reset_safety("qualification explicit recovery")
        recovery_service_s = time.monotonic() - recovery_started
        recovery_timeout = _wait_until(
            lambda: (
                str(harness.latest["safety"].state) == "NOMINAL"
                and harness.latest["monitor_status"] is not None
                and str(harness.latest["monitor_status"].state) in ("NOMINAL", "WARNING")
            ),
            8.0,
            "explicit e-stop recovery",
        )
        results["deliberate_estop"] = {
            "success": bool(
                estop_response.success
                and estop_result.status == GoalStatus.STATUS_ABORTED
                and str(harness.latest["safety"].state) == "NOMINAL"
                and reset_response.success
                and stationary_delta < 0.01
                and recovery_timeout <= 8.0
            ),
            "trigger_service_success": bool(estop_response.success),
            "trigger_service_latency_s": round(estop_service_s, 4),
            "goal_abort_result_latency_s": round(estop_result_s, 4),
            "goal_status": int(estop_result.status),
            "status_estop_observed_s": round(float(estop_stop_time), 4),
            "stationary_delta_m_rad": stationary_delta,
            "monitor_state_while_estopped": str(monitor_after_estop.state)
            if monitor_after_estop is not None
            else None,
            "explicit_reset_success": bool(reset_response.success),
            "explicit_reset_message": str(reset_response.message),
            "recovery_service_latency_s": round(recovery_service_s, 4),
            "recovery_observed_s": round(float(recovery_timeout), 4),
        }
    finally:
        if action_client is not None:
            try:
                action_client.destroy()
            except Exception:  # noqa: BLE001
                pass
        if harness is not None:
            harness.stop()
        try:
            import rclpy

            if rclpy.ok():
                rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass

    # --- Genuine stale-state fault detection and explicit recovery --------
    stale_harness: MotionStackHarness | None = None
    try:
        stale_harness = MotionStackHarness(
            scenario="basic_pick_place",
            seed=1001,
            eval_mode=False,
            camera_rate=0.0,
            use_motion_launch=False,
            start_safety_monitor=True,
            monitor_joint_states_topic="/test_joint_states",
            log_name="qualification_stale_monitor",
        )
        stale_harness.start()
        publisher = SyntheticJointStatePublisher(
            "/test_joint_states", clock_getter=lambda: stale_harness.latest["clock_s"]
        )
        publisher.start()
        stale_harness.spin_for(0.4)
        # Stabilize any startup latch with explicit resets while fresh synthetic
        # joint state is streaming.
        stabilization_started = time.monotonic()
        while time.monotonic() - stabilization_started < 8.0:
            safety = stale_harness.latest["safety"]
            monitor = stale_harness.latest["monitor_status"]
            nominal = (
                safety is not None
                and str(safety.state) == "NOMINAL"
                and not bool(safety.estop_engaged)
                and monitor is not None
                and str(monitor.state) == "NOMINAL"
            )
            if nominal:
                break
            if safety is not None and (
                str(safety.state) in ("ESTOP", "FAULT", "DEGRADED") or bool(safety.estop_engaged)
            ):
                stale_harness.reset_safety("qualification stale test stabilization")
            time.sleep(0.05)
        _wait_until(
            lambda: (
                stale_harness.latest["safety"] is not None
                and str(stale_harness.latest["safety"].state) == "NOMINAL"
                and stale_harness.latest["monitor_status"] is not None
                and str(stale_harness.latest["monitor_status"].state) == "NOMINAL"
            ),
            5.0,
            "stale test nominal startup",
        )
        time.sleep(0.4)
        publisher.stop()
        publisher = None
        detection_s = _wait_until(
            lambda: (
                stale_harness.latest["safety"] is not None
                and str(stale_harness.latest["safety"].state) == "ESTOP"
                and bool(stale_harness.latest["safety"].estop_engaged)
            ),
            8.0,
            "monitor stale-state ESTOP latch",
        )
        monitor_stale_state = stale_harness.latest["monitor_status"]
        stale_safety_message = str(stale_harness.latest["safety"].message)
        # Restore a fresh stream and verify explicit reset clears the latch.
        publisher2 = SyntheticJointStatePublisher(
            "/test_joint_states", clock_getter=lambda: stale_harness.latest["clock_s"]
        )
        publisher2.start()
        stale_harness.spin_for(0.5)
        reset_response = stale_harness.reset_safety("qualification stale recovery")
        recovery_s = _wait_until(
            lambda: (
                stale_harness.latest["safety"] is not None
                and str(stale_harness.latest["safety"].state) == "NOMINAL"
                and not bool(stale_harness.latest["safety"].estop_engaged)
                and stale_harness.latest["monitor_status"] is not None
                and str(stale_harness.latest["monitor_status"].state) == "NOMINAL"
            ),
            8.0,
            "stale fault explicit recovery",
        )
        results["genuine_stale_state"] = {
            "success": bool(
                detection_s <= 8.0
                and reset_response.success
                and str(stale_harness.latest["safety"].state) == "NOMINAL"
            ),
            "detection_latency_after_stream_stop_s": round(float(detection_s), 4),
            "monitor_state_at_detection": str(monitor_stale_state.state)
            if monitor_stale_state is not None
            else None,
            "simulator_estop_message": stale_safety_message,
            "explicit_reset_success": bool(reset_response.success),
            "recovery_observed_s": round(float(recovery_s), 4),
            "final_safety_state": str(stale_harness.latest["safety"].state),
            "final_monitor_state": str(stale_harness.latest["monitor_status"].state),
        }
    finally:
        for pub in (publisher, publisher2):
            if pub is not None:
                try:
                    pub.stop()
                except Exception:  # noqa: BLE001
                    pass
        if stale_harness is not None:
            stale_harness.stop()
        try:
            import rclpy

            if rclpy.ok():
                rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass
    results["all_passed"] = bool(
        results.get("cancellation", {}).get("success")
        and results.get("deliberate_estop", {}).get("success")
        and results.get("genuine_stale_state", {}).get("success")
    )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    nominal = sub.add_parser("nominal")
    nominal.add_argument("--eval-mode", choices=["privileged", "autonomous"], default="privileged")
    nominal.add_argument("--seed", type=int, default=0)
    nominal.add_argument("--domain-id", type=int, default=90)
    nominal.add_argument("--run-name", default="")
    faults = sub.add_parser("faults")
    faults.add_argument("--domain-id", type=int, default=91)
    args = parser.parse_args(argv)
    if args.command == "preflight":
        report = preflight()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["resources_ok_to_start"] else 2
    if args.command == "nominal":
        pre = preflight()
        if not pre["resources_ok_to_start"]:
            print(json.dumps({"error": "resources not safe to start", "preflight": pre}, indent=2))
            return 2
        seed = args.seed or DEFAULT_QUALIFICATION_SEED
        result = run_nominal(
            args.eval_mode == "privileged",
            seed=seed,
            domain_id=int(args.domain_id),
            run_name=args.run_name or None,
        )
        print(
            json.dumps(
                {
                    "event": result["event"],
                    "eval_mode": result["eval_mode"],
                    "seed": result["seed"],
                    "run_root": result["run_root"],
                    "status": result["record"].get("status"),
                    "failure_stage": result["record"].get("failure_stage"),
                    "independent_evaluation_success": result["record"].get(
                        "independent_evaluation_success"
                    ),
                    "post_manipulation_observation_success": result[
                        "post_manipulation_observation_success"
                    ],
                    "skills": [item.get("outcome") for item in result["record"].get("skills", [])],
                    "safety_fault_or_estop_events": len(result["safety_fault_or_estop_events"]),
                    "recoveries_during_case": result["recoveries_during_case"],
                    "all_requirements_satisfied": result["all_requirements_satisfied"],
                    "result_path": result["result_path"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if result["all_requirements_satisfied"] else 1
    if args.command == "faults":
        report = run_faults(domain_id=int(args.domain_id))
        QUAL_ROOT.mkdir(parents=True, exist_ok=True)
        output = QUAL_ROOT / f"faults_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.json"
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report.get("all_passed") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
