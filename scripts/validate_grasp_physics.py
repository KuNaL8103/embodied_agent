#!/usr/bin/env python3
"""Controlled contact-physics grasp-validation runner (resumable, bounded batches).

This tool runs the isolated physics-validation fixture. It uses ground-truth
object poses and test-only numerical IK and is not an autonomous manipulation
pipeline. Every attempt, including failures, is recorded as evidence under the
gitignored artifacts/simulation tree.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src/embodied_sim"))
sys.path.insert(0, str(REPO_ROOT / "src/embodied_eval"))
sys.path.insert(0, str(REPO_ROOT / "scripts/validation"))

from controlled_grasp_fixture import (  # noqa: E402
    FIXTURE_DISCLOSURE,
    DirectGraspFixture,
    FixtureThresholds,
    RosGraspFixture,
)

from embodied_eval.hashing import configuration_hash, episode_identity  # noqa: E402
from embodied_eval.trace import (  # noqa: E402
    TRACE_SCHEMA_VERSION,
    EpisodeRecord,
    EvaluationOutcome,
    TimingInfo,
    TraceRecorder,
    completed_episode_ids,
    new_run_id,
    utc_now_iso,
)
from embodied_sim.configuration import default_config_dir  # noqa: E402

DEFAULT_SCENARIO_BY_CATEGORY = {
    "cube": "grasp_validation_cube",
    "cylinder": "grasp_validation_cylinder",
}


def parse_seeds(raw: str | None, start: int, count: int) -> list[int]:
    if raw:
        return [int(item.strip()) for item in raw.split(",") if item.strip()]
    return [int(start) + i for i in range(int(count))]


def free_memory_mib() -> float | None:
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return float(parts[1]) / 1024.0
    return None


class SimProcess:
    """Manage an optional bounded sim_node launch subprocess for ROS mode."""

    def __init__(self, scenario: str, seed: int, rtf: float) -> None:
        self.scenario = scenario
        self.seed = seed
        self.rtf = rtf
        self.process: subprocess.Popen[str] | None = None
        self.log_handle: Any = None
        self.log_path: Path | None = None

    def start(self, log_path: Path, timeout_s: float = 25.0) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        self.log_handle = log_path.open("w", encoding="utf-8")
        command = (
            "source scripts/env.sh && exec ros2 launch embodied_bringup sim.launch.py "
            f"scenario:={self.scenario} seed:={self.seed} headless:=true viewer:=false "
            f"eval_mode:=true rtf:={self.rtf} camera_rate:=0.0"
        )
        self.process = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(REPO_ROOT),
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        timeout_value = max(1.0, timeout_s - 2.0)
        probe_script = (
            "source scripts/env.sh >/dev/null 2>&1 && "
            "python3 - <<'PY'\n"
            "import time, rclpy\n"
            "from rclpy.node import Node\n"
            "from embodied_interfaces.srv import ResetScenario\n"
            "rclpy.init()\n"
            "n=Node('sim_probe')\n"
            "c=n.create_client(ResetScenario,'/sim/reset_scenario')\n"
            f"deadline=time.monotonic()+{timeout_value}\n"
            "ok=False\n"
            "while time.monotonic() < deadline:\n"
            "    if c.wait_for_service(timeout_sec=0.5):\n"
            "        ok=True; break\n"
            "print('READY' if ok else 'NO')\n"
            "n.destroy_node(); rclpy.shutdown()\n"
            "PY"
        )
        probe = subprocess.Popen(
            ["bash", "-lc", probe_script],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        deadline = time.monotonic() + timeout_s
        try:
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(
                        f"sim_node launch exited early with code {self.process.returncode}; "
                        f"see {self.log_path}"
                    )
                if probe.poll() is not None:
                    output = probe.stdout.read() if probe.stdout is not None else ""
                    if "READY" in output:
                        return
                    break
                time.sleep(0.1)
        finally:
            if probe.poll() is None:
                probe.terminate()
                try:
                    probe.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    probe.kill()
        raise TimeoutError(f"sim_node did not become ready within {timeout_s} s")

    def stop(self, timeout_s: float = 8.0) -> None:
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(os.getpgid(self.process.pid), signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                    self.process.wait(timeout=3.0)
        if self.log_handle is not None:
            self.log_handle.close()


def episode_to_record(
    result: dict[str, Any],
    *,
    run_id: str,
    episode_index: int,
    attempt_type: str,
    episode_id: str,
    config_hash: str,
) -> EpisodeRecord:
    outcome = EvaluationOutcome(
        success=bool(result.get("success", False)),
        category=str(result.get("category", "")),
        reason=(
            "success"
            if result.get("success", False)
            else "; ".join(str(v) for v in result.get("failure_reasons", ["failed"]))
        ),
        metrics={
            k: result.get(k)
            for k in (
                "lift_height_m",
                "relative_displacement_m",
                "final_arm_error_rad",
                "contact",
                "phases",
            )
            if k in result
        },
        disqualifying_collisions=list(result.get("safety", {}).get("faults_seen", [])),
        detail={
            "mode": result.get("mode"),
            "fixture_disclosure": result.get("fixture_disclosure", FIXTURE_DISCLOSURE),
            "geometry": result.get("geometry"),
            "ik": result.get("ik"),
            "safety": result.get("safety"),
            "reset_after_episode": result.get("reset_after_episode"),
            "thresholds": result.get("thresholds"),
        },
    )
    timing = TimingInfo(
        sim_time_start_s=float(result.get("sim_time_start_s", 0.0)),
        sim_time_end_s=float(result.get("sim_time_end_s", 0.0)),
        wall_time_start_s=float(result.get("wall_time_start_s", 0.0)),
        wall_time_end_s=float(result.get("wall_time_end_s", 0.0)),
    )
    controller_events = []
    for phase_name, phase in (result.get("phases") or {}).items():
        if not isinstance(phase, dict):
            continue
        controller_events.append(
            {
                "schema_version": TRACE_SCHEMA_VERSION,
                "event_type": "controller_event",
                "controller": "gripper" if phase_name.startswith("gripper") else "arm",
                "phase": phase_name,
                "status": phase.get("status"),
                "error_code": phase.get("error_code"),
                "final_error_rad": phase.get("final_error_rad"),
                "position_m": phase.get("position_m"),
                "stalled": phase.get("stalled"),
                "reached_goal": phase.get("reached_goal"),
            }
        )
    safety_events = [
        {
            "schema_version": TRACE_SCHEMA_VERSION,
            "event_type": "safety_event",
            "states_seen": result.get("safety", {}).get("states_seen", []),
            "faults_seen": result.get("safety", {}).get("faults_seen", []),
        }
    ]
    return EpisodeRecord(
        episode_id=episode_id,
        run_id=run_id,
        scenario_name=str(result.get("scenario_name", "")),
        seed=int(result.get("seed", 0)),
        scenario_hash=str(result.get("scenario_hash", "")),
        config_hash=config_hash,
        reset_generation=int(result.get("reset_generation", 0)),
        episode_index=int(episode_index),
        category=str(result.get("category", "")),
        attempt_type=attempt_type,
        outcome=outcome,
        timing=timing,
        controller_events=controller_events,
        safety_events=safety_events,
        sim_time_s=float(result.get("sim_time_end_s", 0.0)),
    )


def write_summary(
    run_dir: Path,
    *,
    run_id: str,
    category: str,
    attempt_type: str,
    mode: str,
    planned: list[tuple[str, int]],
    results_by_id: dict[str, dict[str, Any]],
    thresholds: FixtureThresholds,
    config_hash: str,
    complete: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    completed = [eid for eid, _ in planned if eid in results_by_id]
    remaining = [eid for eid, _ in planned if eid not in results_by_id]
    successes = sum(1 for eid in completed if results_by_id[eid].get("success"))
    entries = []
    for eid, seed in planned:
        if eid not in results_by_id:
            entries.append({"episode_id": eid, "seed": seed, "status": "NOT_RUN"})
        else:
            r = results_by_id[eid]
            entries.append(
                {
                    "episode_id": eid,
                    "seed": seed,
                    "status": "SUCCEEDED" if r.get("success") else "FAILED",
                    "lift_height_m": r.get("lift_height_m"),
                    "relative_displacement_m": r.get("relative_displacement_m"),
                    "final_arm_error_rad": r.get("final_arm_error_rad"),
                    "failure_reasons": r.get("failure_reasons", []),
                }
            )
    summary = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "run_id": run_id,
        "category": category,
        "attempt_type": attempt_type,
        "mode": mode,
        "scenario_name": planned[0][0].split(":")[0] if planned else "",
        "planned_episode_count": len(planned),
        "completed_episode_count": len(completed),
        "success_count": successes,
        "success_rate": (successes / len(completed)) if completed else None,
        "complete": bool(complete and not remaining),
        "remaining_episode_ids": remaining,
        "episode_ids": [eid for eid, _ in planned],
        "completed_episode_ids": completed,
        "episodes": entries,
        "thresholds": thresholds.__dict__,
        "config_hash": config_hash,
        "updated_at_utc": utc_now_iso(),
        "available_memory_mib": free_memory_mib(),
        "cpu_thermal_telemetry_available": False,
        "fixture_disclosure": FIXTURE_DISCLOSURE,
    }
    if extra:
        summary.update(extra)
    tmp = run_dir / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(run_dir / "summary.json")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=["cube", "cylinder"], required=True)
    parser.add_argument("--seeds", default=None, help="comma-separated development seeds")
    parser.add_argument("--start", type=int, default=1021)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--mode", choices=["direct", "ros"], default="direct")
    parser.add_argument("--attempt-type", choices=["calibration", "final"], default="calibration")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--cooldown-s", type=float, default=1.0)
    parser.add_argument(
        "--output-root", default=str(REPO_ROOT / "artifacts/simulation/grasp_validation")
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--rtf", type=float, default=1.0, help="sim_node real-time factor in ROS mode"
    )
    parser.add_argument(
        "--attach", action="store_true", help="attach to an already running sim_node"
    )
    parser.add_argument("--max-batches", type=int, default=0, help="stop after N batches (0=all)")
    args = parser.parse_args()

    if not 1 <= args.batch_size <= 5:
        print("ERROR: batch-size must be 1..5 for resource safety", file=sys.stderr)
        return 2
    config_dir = default_config_dir()
    thresholds = FixtureThresholds.load(config_dir)
    seeds = parse_seeds(args.seeds, args.start, args.count)
    scenario_name = DEFAULT_SCENARIO_BY_CATEGORY[args.category]
    planned = [
        (episode_identity(scenario_name, seed, args.category, index), seed)
        for index, seed in enumerate(seeds, start=1)
    ]
    config_hash = configuration_hash(
        [
            config_dir / "robot.yaml",
            config_dir / "simulation.yaml",
            config_dir / "objects.yaml",
            config_dir / "validation.yaml",
            config_dir / "scenarios" / f"{scenario_name}.yaml",
        ]
    )
    attempt_dir = Path(args.output_root) / args.attempt_type
    if args.run_id:
        run_id = args.run_id
        if (attempt_dir / run_id).exists() and not args.resume:
            print("ERROR: run directory exists; use --resume or a new --run-id", file=sys.stderr)
            return 2
    else:
        run_id = new_run_id(f"{args.category}-{args.mode}-{args.attempt_type}")
    run_dir = attempt_dir / run_id
    resume = bool(args.resume and (run_dir / "trace.jsonl").exists())
    existing_ids = completed_episode_ids(attempt_dir, run_id) if resume else set()
    results_by_id: dict[str, dict[str, Any]] = {}
    for eid in existing_ids:
        path = run_dir / "episodes" / f"{eid.replace(':', '_')}.json"
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            outcome = payload.get("outcome", {})
            results_by_id[eid] = {
                "success": outcome.get("success"),
                "failure_reasons": [outcome.get("reason", "failed")],
            }

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "category": args.category,
                "attempt_type": args.attempt_type,
                "mode": args.mode,
                "seeds": seeds,
                "batch_size": args.batch_size,
                "rtf": args.rtf,
                "thresholds": thresholds.__dict__,
                "config_hash": config_hash,
                "fixture_disclosure": FIXTURE_DISCLOSURE,
                "command": sys.argv,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    recorder = TraceRecorder(
        attempt_dir,
        run_id=run_id,
        metadata={
            "category": args.category,
            "attempt_type": args.attempt_type,
            "mode": args.mode,
            "seeds": seeds,
            "thresholds": thresholds.__dict__,
            "config_hash": config_hash,
            "fixture_disclosure": FIXTURE_DISCLOSURE,
        },
        resume=resume,
    )

    sim_process: SimProcess | None = None
    ros_fixture: RosGraspFixture | None = None
    direct_fixture: DirectGraspFixture | None = None
    ros_node = None
    incomplete_reason = None
    try:
        if args.mode == "ros":
            if not args.attach:
                sim_process = SimProcess(scenario_name, seeds[0], args.rtf)
                sim_process.start(run_dir / "sim_node.log")
            import rclpy
            from rclpy.node import Node

            rclpy.init()
            ros_node = Node("controlled_grasp_validation_client")
            ros_fixture = RosGraspFixture(
                config_dir=Path(config_dir),
                thresholds=thresholds,
                node=ros_node,
                rtf=args.rtf,
            )
            ros_fixture.wait_ready(timeout_s=25.0)
        else:
            direct_fixture = DirectGraspFixture(config_dir=config_dir, thresholds=thresholds)

        pending = [(eid, seed) for eid, seed in planned if eid not in results_by_id]
        batches_done = 0
        for batch_index in range(0, len(pending), args.batch_size):
            if args.max_batches and batches_done >= args.max_batches:
                incomplete_reason = f"stopped after {args.max_batches} batches by request"
                break
            batch = pending[batch_index : batch_index + args.batch_size]
            for eid, seed in batch:
                index = [pid for pid, _ in planned].index(eid) + 1
                start_wall = time.time()
                print(
                    f"[{run_id}] starting episode {index}/{len(planned)} {eid} "
                    f"mode={args.mode} attempt={args.attempt_type}",
                    flush=True,
                )
                try:
                    if args.mode == "ros":
                        assert ros_fixture is not None
                        result = ros_fixture.run_episode(args.category, seed)
                    else:
                        assert direct_fixture is not None
                        result = direct_fixture.run_episode(args.category, seed)
                except Exception as exc:  # noqa: BLE001
                    result = {
                        "episode_id": eid,
                        "scenario_name": scenario_name,
                        "seed": seed,
                        "category": args.category,
                        "mode": args.mode,
                        "success": False,
                        "failure_reasons": [f"runner_exception:{type(exc).__name__}:{exc}"],
                        "fixture_disclosure": FIXTURE_DISCLOSURE,
                    }
                if "scenario_hash" not in result or not result.get("scenario_hash"):
                    try:
                        from embodied_sim.configuration import configuration_hash as _ch
                        from embodied_sim.scenario_generator import ScenarioGenerator

                        scenario = ScenarioGenerator(config_dir).generate(scenario_name, seed)
                        result["scenario_hash"] = scenario.scenario_hash
                        result["config_hash"] = _ch(config_dir, scenario_name)
                    except Exception:  # noqa: BLE001
                        result.setdefault("scenario_hash", "")
                if "config_hash" not in result or not result.get("config_hash"):
                    result["config_hash"] = config_hash
                result["episode_id"] = eid
                record = episode_to_record(
                    result,
                    run_id=run_id,
                    episode_index=index,
                    attempt_type=args.attempt_type,
                    episode_id=eid,
                    config_hash=config_hash,
                )
                recorder.record_episode(record)
                results_by_id[eid] = result
                elapsed = time.time() - start_wall
                print(
                    f"[{run_id}] episode {eid}: "
                    f"{'SUCCESS' if result.get('success') else 'FAILURE'} "
                    f"lift={result.get('lift_height_m')} "
                    f"reasons={result.get('failure_reasons', [])} wall={elapsed:.2f}s",
                    flush=True,
                )
                write_summary(
                    run_dir,
                    run_id=run_id,
                    category=args.category,
                    attempt_type=args.attempt_type,
                    mode=args.mode,
                    planned=planned,
                    results_by_id=results_by_id,
                    thresholds=thresholds,
                    config_hash=config_hash,
                    complete=False,
                    extra={"incomplete_reason": incomplete_reason},
                )
                available = free_memory_mib()
                if available is not None and available < 400.0:
                    incomplete_reason = f"stopped due to low available memory: {available:.1f} MiB"
                    break
            batches_done += 1
            write_summary(
                run_dir,
                run_id=run_id,
                category=args.category,
                attempt_type=args.attempt_type,
                mode=args.mode,
                planned=planned,
                results_by_id=results_by_id,
                thresholds=thresholds,
                config_hash=config_hash,
                complete=False,
                extra={"incomplete_reason": incomplete_reason},
            )
            if incomplete_reason:
                break
            if args.cooldown_s > 0.0 and batch_index + args.batch_size < len(pending):
                print(f"[{run_id}] cooling break {args.cooldown_s:.1f}s", flush=True)
                time.sleep(args.cooldown_s)
        all_complete = all(eid in results_by_id for eid, _ in planned)
        summary = write_summary(
            run_dir,
            run_id=run_id,
            category=args.category,
            attempt_type=args.attempt_type,
            mode=args.mode,
            planned=planned,
            results_by_id=results_by_id,
            thresholds=thresholds,
            config_hash=config_hash,
            complete=all_complete,
            extra={"incomplete_reason": incomplete_reason},
        )
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "attempt_type": args.attempt_type,
                    "category": args.category,
                    "success_count": summary["success_count"],
                    "completed": summary["completed_episode_count"],
                    "planned": summary["planned_episode_count"],
                    "success_rate": summary["success_rate"],
                    "complete": summary["complete"],
                    "run_dir": str(run_dir),
                }
            ),
            flush=True,
        )
        return 0 if all_complete else 3
    finally:
        recorder.close()
        if ros_fixture is not None:
            try:
                ros_fixture._gt_client.destroy()
            except Exception:  # noqa: BLE001
                pass
        if ros_node is not None:
            try:
                import rclpy

                ros_node.destroy_node()
                if rclpy.ok():
                    rclpy.shutdown()
            except Exception:  # noqa: BLE001
                pass
        if sim_process is not None:
            sim_process.stop()


if __name__ == "__main__":
    raise SystemExit(main())
