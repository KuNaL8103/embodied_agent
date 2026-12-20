#!/usr/bin/env python3
"""Resumable frozen live-family manipulation validation runner.

Reuses the complete live ROS stack/client.  Each episode starts a fresh stack,
resets a development scenario, resolves targets from perception-derived scene
graphs only, executes catalog skills, performs targeted post-manipulation
observation, and records independent physical evaluation through the separate
evaluator-only ground-truth client when running with eval_mode=true.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "scripts/validation",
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

from skills_live_family_manifest import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    build_family_manifest,
    load_manifest,
    software_fingerprint,
    verify_manifest_payload,
    write_frozen_manifest,
)
from skills_live_validation import (  # noqa: E402
    SkillLiveClient,
    SkillLiveStack,
    _json_dump,
    _node_summary,
    _telemetry,
    select_observed_node,
)

TERMINAL_STATUSES = ("success", "failed", "timeout", "interrupted", "success_unverified")


class EpisodeTimeout(RuntimeError):
    pass


class IndependentEvaluationUnavailable(RuntimeError):
    pass


class _DeadlineAlarm:
    def __init__(self, seconds: float) -> None:
        self.seconds = max(0.5, float(seconds))
        self._previous: Any = None

    def __enter__(self) -> _DeadlineAlarm:
        def _handler(_signum: int, _frame: Any) -> None:
            raise EpisodeTimeout(f"episode deadline {self.seconds:.1f} s exceeded")

        self._previous = signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, self.seconds)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        if self._previous is not None:
            signal.signal(signal.SIGALRM, self._previous)


class ResourceSampler:
    """Lightweight process-tree/CPU/memory sampler for one episode stack."""

    def __init__(self, stack: SkillLiveStack, period_s: float = 1.0) -> None:
        self.stack = stack
        self.period_s = float(period_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []
        self._last_ticks: dict[int, float] = {}
        self._last_time: float | None = None

    @staticmethod
    def _tree(root_pid: int) -> list[int]:
        try:
            import psutil

            root = psutil.Process(root_pid)
            return [root.pid] + [child.pid for child in root.children(recursive=True)]
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _ticks(pid: int) -> float | None:
        try:
            parts = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()
            return (int(parts[13]) + int(parts[14])) / os.sysconf("SC_CLK_TCK")
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _process_label(pid: int, fallback: str) -> str:
        try:
            raw = (
                Path(f"/proc/{pid}/cmdline")
                .read_bytes()
                .replace(b"\x00", b" ")
                .decode("utf-8", "replace")
            )
        except Exception:  # noqa: BLE001
            raw = ""
        tokens = raw.split()
        for token in tokens:
            base = token.rsplit("/", 1)[-1]
            if base in (
                "sim_node",
                "safety_monitor_node",
                "perception_node",
                "scene_node",
                "motion_service_node",
                "skill_server_node",
                "inference_worker.py",
            ):
                return base
            if base.endswith(".py") and "scripts" in token:
                return base
        if "ros2" in raw and "launch" in raw:
            return "ros2_launch"
        return fallback

    def _sample(self) -> dict[str, Any]:
        now = time.monotonic()
        stack_pid = self.stack.process.pid if self.stack.process is not None else None
        pids = self._tree(stack_pid) if stack_pid is not None else []
        rss_mib = 0.0
        threads = 0
        affinities: dict[str, list[int]] = {}
        cur_ticks: dict[int, float] = {}
        cpu_cores = 0.0
        processes: dict[str, dict[str, Any]] = {}
        try:
            import psutil

            for pid in pids:
                proc = psutil.Process(pid)
                proc_rss = float(proc.memory_info().rss) / (1024.0 * 1024.0)
                proc_threads = int(proc.num_threads())
                rss_mib += proc_rss
                threads += proc_threads
                label = self._process_label(pid, str(proc.name()))
                entry = processes.setdefault(
                    label, {"cpu_cores": 0.0, "rss_mib": 0.0, "threads": 0, "pids": []}
                )
                entry["rss_mib"] = float(entry["rss_mib"]) + proc_rss
                entry["threads"] = int(entry["threads"]) + proc_threads
                entry["pids"].append(int(pid))
                value = self._ticks(pid)
                if value is not None:
                    cur_ticks[pid] = value
                    old = self._last_ticks.get(pid)
                    if old is not None and self._last_time is not None:
                        delta = max(0.0, value - old) / max(1e-6, now - self._last_time)
                        cpu_cores += delta
                        entry["cpu_cores"] = float(entry["cpu_cores"]) + delta
                try:
                    affinities[str(pid)] = sorted(int(v) for v in os.sched_getaffinity(pid))
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass
        self._last_ticks = cur_ticks
        self._last_time = now
        try:
            rss_mib = max(rss_mib, float(self.stack.sample_tree_rss_mib()))
        except Exception:  # noqa: BLE001
            pass
        mem_available = None
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                mem_available = float(line.split()[1]) / 1024.0
                break
        pressure_cpu = None
        try:
            for line in Path("/proc/pressure/cpu").read_text(encoding="utf-8").splitlines():
                if line.startswith("some"):
                    values = dict(part.split("=") for part in line.split()[1:])
                    pressure_cpu = float(values["avg10"])
                    break
        except Exception:  # noqa: BLE001
            pass
        return {
            "tree_process_count": len(pids),
            "tree_threads": threads,
            "tree_cpu_cores": round(cpu_cores, 3),
            "tree_rss_mib": round(rss_mib, 2),
            "processes": {
                label: {
                    "cpu_cores": round(float(values["cpu_cores"]), 3),
                    "rss_mib": round(float(values["rss_mib"]), 2),
                    "threads": int(values["threads"]),
                    "pids": list(values["pids"]),
                }
                for label, values in sorted(processes.items())
            },
            "load_average": [float(v) for v in os.getloadavg()],
            "mem_available_mib": mem_available,
            "pressure_cpu_some_avg10": pressure_cpu,
            "affinities": affinities,
        }

    def _loop(self) -> None:
        while not self._stop.wait(self.period_s):
            try:
                self.samples.append(self._sample())
            except Exception as exc:  # noqa: BLE001
                self.samples.append({"error": f"{type(exc).__name__}: {exc}"})

    def start(self) -> None:
        self._last_ticks = {}
        self._last_time = time.monotonic()
        self._thread = threading.Thread(
            target=self._loop, name="validation_resource_sampler", daemon=True
        )
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        valid = [item for item in self.samples if "error" not in item]
        if not valid:
            return {
                "samples": len(self.samples),
                "errors": [item["error"] for item in self.samples if "error" in item],
            }

        def _min_key(key: str) -> float | None:
            values = [float(item[key]) for item in valid if item.get(key) is not None]
            return round(min(values), 2) if values else None

        def _max_key(key: str, default: Any = None) -> Any:
            values = [item.get(key) for item in valid if item.get(key) is not None]
            if not values:
                return default
            return round(max(float(value) for value in values), 3)

        process_cpu_max: dict[str, float] = {}
        process_cpu_mean: dict[str, float] = {}
        process_rss_max: dict[str, float] = {}
        process_threads_max: dict[str, int] = {}
        process_counts: dict[str, int] = {}
        cpu_sums: dict[str, float] = {}
        for item in valid:
            for label, values in (item.get("processes") or {}).items():
                cpu = float(values.get("cpu_cores", 0.0))
                process_cpu_max[label] = max(process_cpu_max.get(label, 0.0), cpu)
                cpu_sums[label] = cpu_sums.get(label, 0.0) + cpu
                process_counts[label] = process_counts.get(label, 0) + 1
                process_rss_max[label] = max(
                    process_rss_max.get(label, 0.0), float(values.get("rss_mib", 0.0))
                )
                process_threads_max[label] = max(
                    process_threads_max.get(label, 0), int(values.get("threads", 0))
                )
        for label in process_cpu_max:
            process_cpu_mean[label] = round(cpu_sums[label] / max(1, process_counts[label]), 3)
        return {
            "samples": len(valid),
            "peak_tree_rss_mib": _max_key("tree_rss_mib", 0.0),
            "max_tree_cpu_cores": _max_key("tree_cpu_cores", 0.0),
            "mean_tree_cpu_cores": round(
                sum(float(item["tree_cpu_cores"]) for item in valid) / len(valid), 3
            ),
            "max_tree_threads": max(int(item["tree_threads"]) for item in valid),
            "min_mem_available_mib": _min_key("mem_available_mib"),
            "max_load1": round(max(float(item["load_average"][0]) for item in valid), 3),
            "max_pressure_cpu_some_avg10": _max_key("pressure_cpu_some_avg10"),
            "process_cpu_cores_max": {
                key: round(value, 3) for key, value in sorted(process_cpu_max.items())
            },
            "process_cpu_cores_mean": dict(sorted(process_cpu_mean.items())),
            "process_rss_mib_max": {
                key: round(value, 2) for key, value in sorted(process_rss_max.items())
            },
            "process_threads_max": dict(sorted(process_threads_max.items())),
            "last_affinities": valid[-1].get("affinities", {}),
            "samples_detail": valid[-3:],
        }


class IndependentEvaluatorClient:
    """Separate evaluation-only ROS client; autonomous nodes never use it."""

    def __init__(self, *, service_name: str = "/sim_eval/get_ground_truth") -> None:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node

        from embodied_eval.client import GroundTruthClient

        self._initialized_rclpy = False
        if not rclpy.ok():
            rclpy.init()
            self._initialized_rclpy = True
        self.node = Node(f"skills_independent_evaluator_{os.getpid()}_{int(time.time()) % 100000}")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self._spin_thread = threading.Thread(
            target=self._spin_loop, name="skills_evaluator_spin", daemon=True
        )
        self._spin_thread.start()
        self.client = GroundTruthClient(self.node, service_name)

    def _spin_loop(self) -> None:
        try:
            self.executor.spin()
        except Exception:  # noqa: BLE001
            pass

    def available(self, timeout_s: float = 5.0) -> bool:
        return bool(self.client.available(timeout_s=timeout_s))

    def snapshot(self, timeout_s: float = 5.0) -> dict[str, Any]:
        result = self.client.call(timeout_s=float(timeout_s), spin=False)
        return result.to_evaluation_snapshot()

    def close(self) -> None:
        try:
            self.executor.shutdown(timeout_sec=1.0)
        except Exception:  # noqa: BLE001
            pass
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=1.5)
        try:
            self.client.destroy()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if self._initialized_rclpy:
            import rclpy

            if rclpy.ok():
                rclpy.shutdown()


class GroundTruthTraceSampler:
    def __init__(
        self, evaluator: IndependentEvaluatorClient, period_s: float, deadline_s: float
    ) -> None:
        self.evaluator = evaluator
        self.period_s = float(period_s)
        self.deadline_s = float(deadline_s)
        self.samples: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_wall = time.monotonic()

    def start(self) -> None:
        self._started_wall = time.monotonic()
        self._thread = threading.Thread(
            target=self._loop, name="ground_truth_trace_sampler", daemon=True
        )
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if time.monotonic() - self._started_wall > self.deadline_s:
                break
            try:
                snapshot = self.evaluator.snapshot(timeout_s=2.0)
                if snapshot.get("success"):
                    self.samples.append(snapshot)
                else:
                    self.errors.append(str(snapshot.get("message", "snapshot unavailable")))
            except Exception as exc:  # noqa: BLE001
                self.errors.append(f"{type(exc).__name__}: {exc}")
            self._stop.wait(self.period_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)


def _substitute(value: Any, role_ids: dict[str, str]) -> Any:
    if isinstance(value, str):
        out = value
        for role, role_id in role_ids.items():
            out = out.replace("{" + role + "}", role_id)
        return out
    if isinstance(value, list):
        return [_substitute(item, role_ids) for item in value]
    if isinstance(value, dict):
        return {str(key): _substitute(item, role_ids) for key, item in value.items()}
    return value


def _case_path(run_root: Path, episode_id: str) -> Path:
    return run_root / "cases" / f"{episode_id}.json"


def _attempt_path(run_root: Path, episode_id: str, attempt: int) -> Path:
    return run_root / "attempts" / f"{episode_id}_attempt_{attempt:02d}.json"


def _log_path(run_root: Path, episode_id: str, attempt: int) -> Path:
    return run_root / "logs" / f"{episode_id}_attempt_{attempt:02d}.log"


def next_attempt_index(run_root: Path, episode_id: str) -> int:
    attempts_dir = run_root / "attempts"
    existing: list[int] = []
    if attempts_dir.is_dir():
        for path in attempts_dir.glob(f"{episode_id}_attempt_*.json"):
            try:
                existing.append(int(path.stem.rsplit("_attempt_", 1)[1]))
            except ValueError:
                continue
    return (max(existing) + 1) if existing else 1


def latest_case_record(run_root: Path, episode_id: str) -> dict[str, Any] | None:
    path = _case_path(run_root, episode_id)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def list_attempt_records(run_root: Path, episode_id: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    attempts_dir = run_root / "attempts"
    if not attempts_dir.is_dir():
        return out
    for path in sorted(attempts_dir.glob(f"{episode_id}_attempt_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["_path"] = str(path)
            out.append(data)
        except Exception:  # noqa: BLE001
            continue
    out.sort(key=lambda item: (int(item.get("attempt", 0)), str(item.get("_path", ""))))
    return out


def episode_state(manifest: dict[str, Any], run_root: Path, episode_id: str) -> dict[str, Any]:
    attempts = list_attempt_records(run_root, episode_id)
    latest = latest_case_record(run_root, episode_id)
    first = attempts[0] if attempts else None
    compatible = bool(
        latest is not None
        and str(latest.get("manifest_hash", "")) == str(manifest["manifest_hash"])
        and str(latest.get("software_version", "")) == str(manifest.get("software_version"))
    )
    status = str(latest.get("status")) if latest is not None else "not_run"
    if latest is not None and not compatible:
        status = "requalification_required"
    evaluation = latest.get("evaluation") if isinstance(latest, dict) else None
    return {
        "episode_id": episode_id,
        "status": status,
        "first_attempt_status": str(first.get("status")) if first else "not_run",
        "attempt_count": len(attempts),
        "attempt_statuses": [str(item.get("status")) for item in attempts],
        "latest": {
            "attempt": latest.get("attempt"),
            "status": latest.get("status"),
            "failure_stage": latest.get("failure_stage"),
            "case_wall_s": latest.get("case_wall_s"),
            "manifest_hash": latest.get("manifest_hash"),
            "software_version": latest.get("software_version"),
            "independent_evaluation_success": (
                evaluation.get("success") if isinstance(evaluation, dict) else None
            ),
        }
        if latest is not None
        else None,
        "compatible": compatible,
        "requalification_reason": (
            "manifest/software mismatch with current frozen manifest"
            if latest is not None and not compatible
            else None
        ),
    }


def aggregate_summary(manifest: dict[str, Any], run_root: Path) -> dict[str, Any]:
    states = [
        episode_state(manifest, run_root, str(case["episode_id"])) for case in manifest["cases"]
    ]
    by_id = {item["episode_id"]: item for item in states}
    families = []
    for spec in manifest["families"]:
        family = str(spec["family"])
        ids = [str(case["episode_id"]) for case in manifest["cases"] if case["family"] == family]
        statuses = [by_id[item]["status"] for item in ids]
        first_attempts = [by_id[item]["first_attempt_status"] for item in ids]
        retry_outcomes = [
            {
                "episode_id": item,
                "attempts": by_id[item]["attempt_statuses"],
                "first_attempt_status": by_id[item]["first_attempt_status"],
                "final_status": by_id[item]["status"],
            }
            for item in ids
            if by_id[item]["attempt_count"] > 1
        ]
        success_count = statuses.count("success")
        rate = (success_count / len(ids)) if ids else 0.0
        completed = sum(1 for status in statuses if status in TERMINAL_STATUSES)
        families.append(
            {
                "family": family,
                "episode_count": len(ids),
                "minimum_episodes": int(spec["minimum_episodes"]),
                "completed_episode_count": completed,
                "not_run_count": statuses.count("not_run"),
                "success_count": success_count,
                "failed_count": statuses.count("failed"),
                "timeout_count": statuses.count("timeout"),
                "interrupted_count": statuses.count("interrupted"),
                "requalification_required_count": statuses.count("requalification_required"),
                "success_unverified_count": statuses.count("success_unverified"),
                "success_rate_final": rate,
                "required_success_rate": float(spec["required_success_rate"]),
                "threshold_met": bool(
                    len(ids) >= int(spec["minimum_episodes"])
                    and statuses.count("not_run") == 0
                    and rate >= float(spec["required_success_rate"])
                ),
                "first_attempt_success_count": first_attempts.count("success"),
                "retry_outcomes": retry_outcomes,
                "episode_states": {item: by_id[item] for item in ids},
            }
        )
    counts: dict[str, int] = {}
    for item in states:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    return {
        "manifest_hash": manifest["manifest_hash"],
        "software_version": manifest.get("software_version"),
        "run_root": str(run_root),
        "total_episodes": len(states),
        "status_counts": counts,
        "all_complete": counts.get("not_run", 0) == 0
        and counts.get("interrupted", 0) == 0
        and counts.get("timeout", 0) == 0
        and counts.get("failed", 0) == 0
        and counts.get("requalification_required", 0) == 0
        and counts.get("success_unverified", 0) == 0,
        "families": families,
        "generated_wall_unix": time.time(),
    }


def select_episodes(
    manifest: dict[str, Any],
    run_root: Path,
    *,
    families: list[str] | None = None,
    episode_ids: list[str] | None = None,
    max_episodes: int = 0,
    retry_failed: bool = False,
    force: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    requested_families = set(families or [])
    requested_ids = set(episode_ids or [])
    known_families = {str(spec["family"]) for spec in manifest["families"]}
    if requested_families - known_families:
        raise RuntimeError(
            f"unknown family filter(s): {sorted(requested_families - known_families)}"
        )
    known_ids = {str(case["episode_id"]) for case in manifest["cases"]}
    if requested_ids - known_ids:
        raise RuntimeError(f"unknown episode_id(s): {sorted(requested_ids - known_ids)}")
    for case in manifest["cases"]:
        episode_id = str(case["episode_id"])
        if requested_families and str(case["family"]) not in requested_families:
            continue
        if requested_ids and episode_id not in requested_ids:
            continue
        state = episode_state(manifest, run_root, episode_id)
        status = state["status"]
        if status == "requalification_required":
            skipped.append(
                {
                    "episode_id": episode_id,
                    "reason": "requalification_required: previous result manifest/software mismatch",
                    "status": status,
                }
            )
            continue
        if status == "not_run":
            selected.append(case)
        elif status in ("success", "success_unverified"):
            if force:
                selected.append(case)
            else:
                skipped.append(
                    {"episode_id": episode_id, "reason": "already_terminal", "status": status}
                )
        elif retry_failed or force:
            selected.append(case)
        else:
            skipped.append(
                {
                    "episode_id": episode_id,
                    "reason": "failed_requires_--retry-failed_or_--force",
                    "status": status,
                }
            )
    if max_episodes > 0:
        limited = selected[: int(max_episodes)]
        for case in selected[int(max_episodes) :]:
            skipped.append(
                {
                    "episode_id": case["episode_id"],
                    "reason": "max_episodes_limit",
                    "status": "not_run",
                }
            )
        selected = limited
    return selected, skipped


def _boundary_ok(boundary: dict[str, Any], *, eval_mode: bool) -> tuple[bool, str]:
    if boundary.get("privileged_topics_present"):
        return False, f"privileged topics present: {boundary['privileged_topics_present']}"
    if boundary.get("autonomous_privileged_clients"):
        return (
            False,
            f"autonomous privileged clients present: {boundary['autonomous_privileged_clients']}",
        )
    if eval_mode:
        if "/sim_eval/get_ground_truth" not in boundary.get("privileged_services_present", []):
            return False, "evaluation ground-truth service missing in eval_mode"
    elif boundary.get("privileged_services_present"):
        return (
            False,
            f"privileged services present with eval_mode=false: {boundary['privileged_services_present']}",
        )
    return True, "ok"


def execute_episode(
    *,
    manifest: dict[str, Any],
    case: dict[str, Any],
    run_root: Path,
    attempt: int,
    eval_mode: bool,
    domain_id: int,
    startup_timeout_s: float,
) -> dict[str, Any]:
    started_wall = time.monotonic()
    record: dict[str, Any] = {
        "episode_id": str(case["episode_id"]),
        "episode_identifier": str(case["episode_id"]),
        "case": str(case["episode_id"]),
        "family": str(case["family"]),
        "scenario": str(case["scenario"]),
        "seed": int(case["seed"]),
        "manifest_hash": manifest["manifest_hash"],
        "software_version": manifest.get("software_version"),
        "config_hash": manifest.get("config_hashes", {}),
        "attempt": int(attempt),
        "eval_mode": bool(eval_mode),
        "mode": (
            "live_ros_eval_mode_true_independent_evaluator"
            if eval_mode
            else "live_ros_eval_mode_false_autonomous"
        ),
        "started_unix": time.time(),
        "status": "failed",
        "stages": {},
        "skills": [],
        "recoveries_before_case": 0,
        "telemetry_start": _telemetry(),
    }
    stack: SkillLiveStack | None = None
    client: SkillLiveClient | None = None
    evaluator: IndependentEvaluatorClient | None = None
    trace_sampler: GroundTruthTraceSampler | None = None
    resource_sampler: ResourceSampler | None = None
    trace_samples: list[dict[str, Any]] = []
    extra_failure_stage: str | None = None
    try:
        with _DeadlineAlarm(float(case["deadline_s"])):
            stack = SkillLiveStack(
                scenario=str(case["scenario"]),
                seed=int(case["seed"]),
                log_path=_log_path(run_root, str(case["episode_id"]), attempt),
                domain_id=int(domain_id),
                eval_mode=bool(eval_mode),
            )
            stack.start()
            resource_sampler = ResourceSampler(stack)
            resource_sampler.start()
            client = SkillLiveClient(stack)
            record["recoveries_before_case"] = len(client.recoveries)
            client.wait_ready(
                timeout_s=min(float(startup_timeout_s), max(5.0, float(case["deadline_s"]) * 0.4))
            )
            record["stages"]["reset"] = client.reset_scenario(
                str(case["scenario"]), int(case["seed"])
            )
            time.sleep(2.0)
            record["runtime_boundary"] = client.runtime_boundary()
            boundary_ok, boundary_reason = _boundary_ok(
                record["runtime_boundary"], eval_mode=bool(eval_mode)
            )
            record["runtime_boundary_check"] = {"ok": boundary_ok, "reason": boundary_reason}
            if not boundary_ok:
                extra_failure_stage = "runtime_boundary"
                raise RuntimeError(f"runtime privileged boundary check failed: {boundary_reason}")
            if eval_mode:
                evaluator = IndependentEvaluatorClient()
                if not evaluator.available(timeout_s=5.0):
                    raise IndependentEvaluationUnavailable(
                        "independent evaluator ground-truth service unavailable"
                    )
            update_attempts: list[dict[str, Any]] = []
            update: dict[str, Any] = {}
            for _attempt in range(3):
                update = client.update_scene(
                    reason=f"live_family_{case['episode_id']}",
                    mode="",
                    timeout_s=min(420.0, max(5.0, float(case["deadline_s"]) * 0.5)),
                )
                update_attempts.append(dict(update["record"]))
                failure_code = str(update["record"].get("failure_code", ""))
                if bool(update["record"].get("success")) or failure_code not in (
                    "MISSING_OBSERVATION",
                    "STALE_OBSERVATION",
                    "TF_UNAVAILABLE",
                ):
                    break
                time.sleep(1.5)
            record["stages"]["initial_scene_update"] = update["record"]
            record["stages"]["initial_scene_update_attempts"] = update_attempts
            graph = update["graph"]
            record["initial_observed_nodes"] = [
                _node_summary(item) for item in graph.get("objects", [])
            ]
            if not update["record"]["success"] or not update["record"]["planning_usable"]:
                extra_failure_stage = "initial_scene_update"
                raise RuntimeError(f"initial scene update failed: {update['record']}")
            record["stages"]["pre_skill_safety_recovery"] = client.ensure_safety_nominal(
                f"pre_skill_{case['episode_id']}"
            )
            role_ids: dict[str, str] = {}
            role_summaries: dict[str, dict[str, Any]] = {}
            for role in ("target", "destination", "reference", "support", "second_target"):
                if role not in case:
                    continue
                node = select_observed_node(
                    graph, case[role], context=f"{case['episode_id']}.{role}"
                )
                role_ids[role] = str(node["object_id"])
                role_summaries[role] = _node_summary(node)
            record["selected_roles"] = role_summaries
            record["selected_target"] = role_summaries.get("target", {})
            for role in ("destination", "reference", "support", "second_target"):
                if role in role_summaries:
                    key = "selected_reference" if role == "support" else f"selected_{role}"
                    record[key] = role_summaries[role]
            initial_snapshot = None
            if evaluator is not None:
                initial_snapshot = evaluator.snapshot(timeout_s=5.0)
                if not initial_snapshot.get("success"):
                    raise IndependentEvaluationUnavailable(
                        f"initial ground-truth snapshot unavailable: {initial_snapshot.get('message', '')}"
                    )
                record["evaluator_initial_stamp_s"] = initial_snapshot.get("stamp_sim_s")
                record["evaluator_initial_reset_generation"] = initial_snapshot.get(
                    "reset_generation"
                )
                trace_sampler = GroundTruthTraceSampler(
                    evaluator,
                    period_s=float(manifest.get("sample_trace_period_s", 0.25)),
                    deadline_s=float(case["deadline_s"]),
                )
                trace_sampler.start()
            for step_index, step in enumerate(case["sequence"]):
                if record["skills"] and not all(
                    bool(item.get("success")) for item in record["skills"]
                ):
                    record["skills_stopped_after_failure"] = True
                    break
                params = _substitute(step.get("parameters", {}), role_ids)
                target_id = role_ids.get(str(step.get("target_role", "")), "")
                reference_id = role_ids.get(str(step.get("reference_role", "")), "")
                skill_record = client.execute_skill(
                    skill=str(step["skill"]),
                    target_object_id=target_id,
                    reference_object_id=reference_id,
                    placement_relation=str(step.get("placement_relation", "")),
                    parameters=params,
                    timeout_s=min(900.0, max(5.0, float(case["deadline_s"]) * 0.7)),
                )
                record["skills"].append(skill_record)
                record["stages"][f"post_skill_{step_index}_safety_recovery"] = (
                    client.ensure_safety_nominal(f"post_skill_{step_index}_{case['episode_id']}")
                )
            targeted_queries = [str(q) for q in case.get("post_manipulation_queries", [])]
            record["post_manipulation_observation_success"] = not targeted_queries
            if targeted_queries:
                post_attempts: list[dict[str, Any]] = []
                post_update: dict[str, Any] = {"record": {}, "graph": {}}
                for _post_attempt in range(3):
                    try:
                        post_update = client.update_scene(
                            reason=f"post_manipulation_{case['episode_id']}",
                            mode="TARGETED",
                            queries=targeted_queries,
                            timeout_s=min(300.0, max(5.0, float(case["deadline_s"]) * 0.25)),
                        )
                        post_record = dict(post_update["record"])
                        post_attempts.append(post_record)
                        post_failure = str(post_record.get("failure_code", ""))
                        if bool(post_record.get("success")) or post_failure not in (
                            "MISSING_OBSERVATION",
                            "STALE_OBSERVATION",
                            "TF_UNAVAILABLE",
                        ):
                            break
                    except EpisodeTimeout:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        post_attempts.append(
                            {
                                "success": False,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                        break
                    time.sleep(1.5)
                record["stages"]["post_manipulation_observation_attempts"] = post_attempts
                record["stages"]["post_manipulation_observation"] = post_update["record"]
                record["post_manipulation_observation_success"] = bool(
                    post_update["record"].get("success")
                )
                if record["post_manipulation_observation_success"]:
                    record["post_manipulation_observed_nodes"] = [
                        _node_summary(item) for item in post_update["graph"].get("objects", [])
                    ]
            record["stages"]["post_skill_safety_recovery"] = client.ensure_safety_nominal(
                f"post_skill_{case['episode_id']}"
            )
            record["final_safety_status"] = dict(client.safety_status)
            record["final_monitor_status"] = dict(client.monitor_status)
            record["runtime_boundary_after"] = client.runtime_boundary()
            after_ok, after_reason = _boundary_ok(
                record["runtime_boundary_after"], eval_mode=bool(eval_mode)
            )
            record["runtime_boundary_after_check"] = {"ok": after_ok, "reason": after_reason}
            if trace_sampler is not None:
                trace_sampler.stop()
                trace_samples = list(trace_sampler.samples)
                record["evaluator_trace_samples"] = len(trace_samples)
                record["evaluator_trace_errors"] = list(trace_sampler.errors[:10])
            final_snapshot = None
            settled_snapshot = None
            if evaluator is not None:
                time.sleep(float(manifest.get("settle_observation_delay_s", 0.8)))
                final_snapshot = evaluator.snapshot(timeout_s=5.0)
                if not final_snapshot.get("success"):
                    raise IndependentEvaluationUnavailable(
                        f"final ground-truth snapshot unavailable: {final_snapshot.get('message', '')}"
                    )
                time.sleep(0.5)
                settled_snapshot = evaluator.snapshot(timeout_s=5.0)
                if not settled_snapshot.get("success"):
                    raise IndependentEvaluationUnavailable(
                        f"settled ground-truth snapshot unavailable: {settled_snapshot.get('message', '')}"
                    )
                record["evaluator_final_stamp_s"] = final_snapshot.get("stamp_sim_s")
                record["evaluator_settled_stamp_s"] = settled_snapshot.get("stamp_sim_s")
                record["evaluator_final_reset_generation"] = final_snapshot.get("reset_generation")
                record["evaluator_initial_snapshot"] = initial_snapshot
                record["evaluator_final_snapshot"] = final_snapshot
                record["evaluator_settled_snapshot"] = settled_snapshot
            skills_ok = bool(record["skills"]) and all(
                bool(item.get("success")) for item in record["skills"]
            )
            safety_ok = (
                str(client.safety_status.get("state")) == "NOMINAL"
                and not bool(client.safety_status.get("estop_engaged"))
                and str(client.monitor_status.get("state")) in ("NOMINAL", "WARNING")
            )
            boundary_ok = bool(
                (record.get("runtime_boundary_check") or {}).get("ok")
                and (record.get("runtime_boundary_after_check") or {}).get("ok")
            )
            post_obs_ok = bool(record.get("post_manipulation_observation_success"))
            record["skill_reported_success"] = skills_ok
            record["safety_ok"] = safety_ok
            record["post_observation_ok"] = post_obs_ok
            if eval_mode:
                from embodied_eval.manipulation_metrics import evaluate_episode

                evaluation = evaluate_episode(
                    {"family": case["family"], "evaluation": case.get("evaluation", {})},
                    initial_snapshot=initial_snapshot,
                    final_snapshot=final_snapshot,
                    settled_snapshot=settled_snapshot,
                    sample_trace=trace_samples,
                    skill_results=record["skills"],
                    safety=record.get("final_safety_status"),
                )
                record["evaluation"] = evaluation
                independent_ok = bool(evaluation.get("success"))
                record["independent_evaluation_success"] = independent_ok
                if skills_ok and safety_ok and boundary_ok and post_obs_ok and independent_ok:
                    record["status"] = "success"
                else:
                    record["status"] = "failed"
                    record["failure_stage"] = (
                        "skill_execution"
                        if not skills_ok
                        else "safety_state"
                        if not safety_ok
                        else "runtime_boundary"
                        if not boundary_ok
                        else "post_manipulation_observation"
                        if not post_obs_ok
                        else "independent_evaluation"
                    )
            else:
                record["evaluation"] = {
                    "evaluator": "embodied_eval.manipulation_metrics",
                    "status": "NOT_EVALUATED_EVAL_MODE_FALSE",
                    "success": None,
                    "reason": "evaluation-only ground-truth service disabled in eval_mode=false",
                }
                record["independent_evaluation_success"] = None
                if skills_ok and safety_ok and boundary_ok and post_obs_ok:
                    record["status"] = "success_unverified"
                else:
                    record["status"] = "failed"
                    record["failure_stage"] = (
                        "skill_execution"
                        if not skills_ok
                        else "safety_state"
                        if not safety_ok
                        else "runtime_boundary"
                        if not boundary_ok
                        else "post_manipulation_observation"
                    )
    except EpisodeTimeout as exc:
        record["status"] = "timeout"
        record["failure_stage"] = "deadline"
        record["error"] = str(exc)
    except KeyboardInterrupt:
        record["status"] = "interrupted"
        record["failure_stage"] = "interrupted"
        record["error"] = "interrupted by operator"
    except Exception as exc:  # noqa: BLE001
        record["status"] = "failed"
        record["failure_stage"] = extra_failure_stage or record.get("failure_stage", "exception")
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-4000:]
        if isinstance(exc, IndependentEvaluationUnavailable) and "evaluation" not in record:
            record["evaluation"] = {
                "success": False,
                "error": str(exc),
                "evaluator": "embodied_eval.manipulation_metrics",
            }
            record["independent_evaluation_success"] = False
    finally:
        if trace_sampler is not None:
            trace_sampler.stop()
        record["case_wall_s"] = float(time.monotonic() - started_wall)
        record["telemetry_end"] = _telemetry()
        if resource_sampler is not None:
            record["resources"] = resource_sampler.stop()
        if evaluator is not None:
            evaluator.close()
        if client is not None:
            record["recoveries_during_case"] = client.recoveries[
                int(record.get("recoveries_before_case", 0)) :
            ]
            record["safety_events"] = list(client.safety_events[-100:])
            record["simulation_diagnostics_end"] = dict(client.diagnostics.get("simulation", {}))
            record["rendering_diagnostics_end"] = dict(client.diagnostics.get("rendering", {}))
            record["diagnostics_end"] = {
                str(name): dict(values) for name, values in sorted(client.diagnostics.items())
            }
            record["camera_frames_observed"] = int(client.camera_frames)
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        if stack is not None:
            try:
                record["stack_returncode"] = stack.stop()
            except Exception as exc:  # noqa: BLE001
                record["stack_stop_error"] = f"{type(exc).__name__}: {exc}"
        # Remove transient non-JSON helpers if present.
        record.pop("_trace_snapshots", None)
        # Save attempt + latest case immediately and update summary.
        try:
            _json_dump(_attempt_path(run_root, str(case["episode_id"]), int(attempt)), record)
            _json_dump(_case_path(run_root, str(case["episode_id"])), record)
            _json_dump(run_root / "summary.json", aggregate_summary(manifest, run_root))
        except Exception as exc:  # noqa: BLE001
            record["artifact_write_error"] = f"{type(exc).__name__}: {exc}"
    return record


def _resolve_runs_root(manifest: dict[str, Any], override: str | None) -> Path:
    if override:
        return Path(override)
    template = str(
        manifest.get("artifact_locations", {}).get(
            "runs_root", "artifacts/manipulation_skills/live_validation/runs/{manifest_hash}"
        )
    )
    return REPO_ROOT / template.format(manifest_hash=manifest["manifest_hash"])


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    write_p = sub.add_parser("write-manifest")
    write_p.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    write_p.add_argument("--replace", action="store_true")
    verify_p = sub.add_parser("verify-manifest")
    verify_p.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    verify_p.add_argument("--allow-software-mismatch", action="store_true")
    list_p = sub.add_parser("list")
    list_p.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    list_p.add_argument("--runs-root", default="")
    list_p.add_argument("--family", default="")
    list_p.add_argument("--episode", default="", help="comma-separated episode ids")
    list_p.add_argument("--which", choices=["all", "pending", "completed"], default="all")
    list_p.add_argument("--json", action="store_true")
    run_p = sub.add_parser("run")
    run_p.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    run_p.add_argument("--runs-root", default="")
    run_p.add_argument("--family", default="", help="family or comma-separated families")
    run_p.add_argument("--episode", default="", help="episode id or comma-separated ids")
    run_p.add_argument("--max-episodes", type=int, default=0)
    run_p.add_argument("--retry-failed", action="store_true")
    run_p.add_argument("--force", action="store_true")
    run_p.add_argument("--eval-mode", choices=["privileged", "autonomous"], default="privileged")
    run_p.add_argument("--domain-id", type=int, default=90)
    run_p.add_argument("--startup-timeout-s", type=float, default=180.0)
    run_p.add_argument("--dry-run", action="store_true")
    run_p.add_argument("--allow-software-mismatch", action="store_true")
    summary_p = sub.add_parser("summary")
    summary_p.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    summary_p.add_argument("--runs-root", default="")
    summary_p.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "write-manifest":
        manifest = build_family_manifest()
        report = write_frozen_manifest(manifest, Path(args.manifest), replace=bool(args.replace))
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "verify-manifest":
        manifest = load_manifest(Path(args.manifest))
        verification = verify_manifest_payload(manifest)
        fingerprint = software_fingerprint(manifest)
        print(
            json.dumps(
                {"verification": verification, "software": fingerprint},
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if (fingerprint["compatible"] or args.allow_software_mismatch) else 1

    manifest = load_manifest(Path(args.manifest))
    verify_manifest_payload(manifest)
    runs_root = _resolve_runs_root(manifest, getattr(args, "runs_root", ""))

    if args.command == "list":
        families = _parse_csv(getattr(args, "family", ""))
        episodes = _parse_csv(getattr(args, "episode", ""))
        states = []
        for case in manifest["cases"]:
            episode_id = str(case["episode_id"])
            if families and str(case["family"]) not in families:
                continue
            if episodes and episode_id not in episodes:
                continue
            state = episode_state(manifest, runs_root, episode_id)
            if args.which == "pending" and state["status"] in (
                "success",
                "failed",
                "timeout",
                "interrupted",
            ):
                continue
            if args.which == "completed" and state["status"] in ("not_run",):
                continue
            states.append(state)
        if args.json:
            print(
                json.dumps(
                    {"runs_root": str(runs_root), "states": states}, indent=2, sort_keys=True
                )
            )
        else:
            for state in states:
                print(
                    f"{state['episode_id']}: {state['status']} "
                    f"(attempts={state['attempt_count']} first={state['first_attempt_status']})"
                )
        return 0

    if args.command == "summary":
        summary = aggregate_summary(manifest, runs_root)
        _json_dump(runs_root / "summary.json", summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.command == "run":
        fingerprint = software_fingerprint(manifest)
        if not fingerprint["compatible"] and not args.allow_software_mismatch:
            print(
                json.dumps(
                    {"error": "manifest/software fingerprint mismatch", "software": fingerprint},
                    indent=2,
                    sort_keys=True,
                ),
                file=sys.stderr,
            )
            return 3
        eval_mode = args.eval_mode == "privileged"
        if eval_mode and not bool(manifest.get("eval_mode_for_independent_evaluation", False)):
            raise RuntimeError("manifest does not authorize eval_mode=true independent evaluation")
        selected, skipped = select_episodes(
            manifest,
            runs_root,
            families=_parse_csv(args.family),
            episode_ids=_parse_csv(args.episode),
            max_episodes=int(args.max_episodes),
            retry_failed=bool(args.retry_failed),
            force=bool(args.force),
        )
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "runs_root": str(runs_root),
                        "selected": [case["episode_id"] for case in selected],
                        "skipped": skipped,
                        "total_selected": len(selected),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if not selected:
            print(
                json.dumps(
                    {
                        "event": "no_pending_episodes",
                        "runs_root": str(runs_root),
                        "skipped": skipped,
                    }
                )
            )
            return 0
        runs_root.mkdir(parents=True, exist_ok=True)
        completed_all = True
        for case in selected:
            episode_id = str(case["episode_id"])
            attempt = next_attempt_index(runs_root, episode_id)
            print(
                json.dumps(
                    {
                        "event": "episode_start",
                        "episode_id": episode_id,
                        "family": case["family"],
                        "seed": case["seed"],
                        "scenario": case["scenario"],
                        "attempt": attempt,
                        "eval_mode": eval_mode,
                        "deadline_s": case["deadline_s"],
                    }
                ),
                flush=True,
            )
            record = execute_episode(
                manifest=manifest,
                case=case,
                run_root=runs_root,
                attempt=attempt,
                eval_mode=eval_mode,
                domain_id=int(args.domain_id),
                startup_timeout_s=float(args.startup_timeout_s),
            )
            print(
                json.dumps(
                    {
                        "event": "episode_complete",
                        "episode_id": episode_id,
                        "status": record.get("status"),
                        "attempt": attempt,
                        "failure_stage": record.get("failure_stage"),
                        "skill_outcomes": [
                            item.get("outcome") for item in record.get("skills", [])
                        ],
                        "independent_evaluation_success": record.get(
                            "independent_evaluation_success"
                        ),
                        "case_wall_s": round(float(record.get("case_wall_s", 0.0)), 2),
                    }
                ),
                flush=True,
            )
            if record.get("status") not in ("success", "success_unverified"):
                completed_all = False
            if record.get("status") == "interrupted":
                return 130
        summary = aggregate_summary(manifest, runs_root)
        _json_dump(runs_root / "summary.json", summary)
        print(json.dumps({"event": "run_summary", "summary": summary}), flush=True)
        return 0 if completed_all else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
