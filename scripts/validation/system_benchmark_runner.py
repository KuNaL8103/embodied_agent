#!/usr/bin/env python3
"""Resumable, bounded full-system benchmark runner and independent evaluator driver.

The runner validates frozen versioned manifests, selects a bounded batch
(default 1, hard maximum 3 episodes), preserves every attempt in a unique
run directory, checkpoints immediately after each episode, enforces
manifest/software/config compatibility on resume, and writes an aggregate
report with explicit first-attempt/retry/final denominators.

Live episodes use the unified ``embodied_bringup/system.launch.py`` bringup
and the user-facing ``scripts/instruction_cli.py`` CLI.  Independent evaluation
supports evaluator-only ground-truth snapshots in explicit evaluation mode and,
for ``eval_mode=false`` qualification, a fresh post-instruction public scene
graph (no privileged interfaces or ground truth on the autonomous path).
Autonomous nodes never receive evaluator data.  Operator resets are never
performed automatically by the executive or ordinary benchmark runner; only
the qualification-only startup recovery helper may perform one explicit
startup reset before instruction submission under the documented policy.

This runner never executes the large frozen cohorts by itself; bounded
selection flags (``--max-episodes``, ``--episode-id``, ``--family``,
``--profile``) and explicit retry flags are required for any live run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for relative in ("src/embodied_eval", "scripts", "scripts/validation"):
    path = str(ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

from embodied_eval.benchmark_manifest import (  # noqa: E402
    ALLOWED_EXECUTION_MODES,
    ManifestError,
    episode_allowed_in_mode,
    load_manifest_file,
    manifest_compatible_with_record,
)
from embodied_eval.system_metrics import (  # noqa: E402
    aggregate_system_metrics,
    evaluate_system_episode,
    load_trace_events_file,
)

TERMINAL_STATUSES = (
    "success",
    "safe_termination",
    "clarification_or_rejection",
    "fault_handling_success",
    "invalid_benchmark_case",
    "failed",
    "timeout",
    "cancelled",
    "safety_stopped",
    "error",
    "interrupted",
)
RETRYABLE_STATUSES = ("failed", "timeout", "interrupted", "cancelled", "safety_stopped", "error")
SUCCESS_STATUSES = (
    "success",
    "safe_termination",
    "clarification_or_rejection",
    "fault_handling_success",
    "invalid_benchmark_case",
)
MAX_BATCH_SIZE = 3
DEFAULT_BATCH_SIZE = 1
FAILURE_CATEGORIES = (
    "HOST_SCHEDULING_STALL",
    "SAFETY_LATCHED",
    "READINESS_TIMEOUT",
    "STARTUP_RACE",
    "CODE_FAILURE",
    "FAULT_PROBE_NOT_INVOKED",
    "OTHER",
)
DEFAULT_RUNTIME_PROFILE: dict[str, Any] = {
    "camera_rate_hz": 0.25,
    "camera_width": 640,
    "camera_height": 480,
    "rtf": 1.0,
    "planner_timeout_s": 300.0,
    "planner_keep_alive": "10m",
    "perception_timeout_s": 420.0,
    "scene_timeout_s": 420.0,
    "observation_wait_timeout_s": 60.0,
    "action_result_timeout_margin_s": 10.0,
    "executive_tick_period_s": 0.02,
    "auxiliary_nice": 10,
    "preflight_canary_s": 10.0,
    "thread_env": {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "LP_NUM_THREADS": "2",
        "OPENCV_FOR_THREADS_NUM": "1",
    },
}


def load_runtime_profile(repo_root: Path | str = ROOT) -> dict[str, Any]:
    """Load the committed benchmark runtime tuning profile with validated defaults."""

    profile = json.loads(json.dumps(DEFAULT_RUNTIME_PROFILE))
    path = Path(repo_root) / "config" / "benchmark_runtime.yaml"
    if path.is_file():
        try:
            import yaml

            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            block = data.get("benchmark_runtime", data) if isinstance(data, dict) else {}
            if isinstance(block, dict):
                for key, value in block.items():
                    if key in ("schema_version",):
                        continue
                    if key == "thread_env" and isinstance(value, dict):
                        profile["thread_env"].update(
                            {str(k): str(v) for k, v in value.items() if v is not None}
                        )
                    elif key in profile:
                        profile[key] = value
        except Exception:  # noqa: BLE001
            pass
    return profile


def _planning_llm_settings(repo_root: Path | str = ROOT) -> dict[str, Any]:
    defaults = {
        "model": "qwen2.5:1.5b-instruct",
        "num_thread": 6,
        "num_ctx": 4096,
        "keep_alive": "0",
    }
    try:
        import yaml

        data = yaml.safe_load(
            (Path(repo_root) / "config" / "planning.yaml").read_text(encoding="utf-8")
        )
        llm = data.get("task_planning", {}).get("llm", {}) if isinstance(data, dict) else {}
        if isinstance(llm, dict):
            for key in defaults:
                if key in llm and llm[key] is not None:
                    defaults[key] = llm[key]
    except Exception:  # noqa: BLE001
        pass
    return defaults


def _runtime_subprocess_env(profile: dict[str, Any]) -> dict[str, str]:
    env = {str(k): str(v) for k, v in os.environ.items()}
    for key, value in dict(profile.get("thread_env") or {}).items():
        env[str(key)] = str(value)
    return env


def _stack_process_audit(launch_process: Any) -> list[dict[str, Any]]:
    """Record actual per-process affinity, nice value and thread count after readiness."""

    rows: list[dict[str, Any]] = []
    try:
        import psutil

        pids: list[int] = []
        for root_pid in getattr(launch_process, "pids", lambda: [])():
            try:
                proc = psutil.Process(int(root_pid))
                pids.append(proc.pid)
                pids.extend(int(child.pid) for child in proc.children(recursive=True))
            except Exception:  # noqa: BLE001
                continue
        for pid in sorted(set(pids)):
            try:
                proc = psutil.Process(pid)
                affinity = sorted(int(cpu) for cpu in proc.cpu_affinity())
                rows.append(
                    {
                        "pid": int(pid),
                        "name": str(proc.name()),
                        "nice": int(proc.nice()),
                        "affinity_cpus": affinity,
                        "threads": int(proc.num_threads()),
                        "cmdline": " ".join(proc.cmdline())[:240],
                    }
                )
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        pass
    return rows


class _StreamGapTracker:
    """Track actual inter-arrival wall gaps for observed ROS streams."""

    def __init__(self, *, threshold_s: float = 0.5) -> None:
        self.threshold_s = float(threshold_s)
        self._lock = threading.Lock()
        self._last: dict[str, float] = {}
        self._stats: dict[str, dict[str, Any]] = {}

    def record(self, topic: str, now: float | None = None) -> None:
        timestamp = time.monotonic() if now is None else float(now)
        key = str(topic)
        with self._lock:
            last = self._last.get(key)
            self._last[key] = timestamp
            entry = self._stats.setdefault(
                key,
                {
                    "samples": 0,
                    "max_gap_s": 0.0,
                    "gaps_over_0_5s": 0,
                    "gaps_over_1_0s": 0,
                },
            )
            entry["samples"] += 1
            if last is not None:
                gap = max(0.0, timestamp - last)
                entry["max_gap_s"] = max(float(entry["max_gap_s"]), gap)
                if gap >= 0.5:
                    entry["gaps_over_0_5s"] += 1
                if gap >= 1.0:
                    entry["gaps_over_1_0s"] += 1

    def summary(self) -> dict[str, Any]:
        with self._lock:
            topics = {
                topic: {
                    "samples": int(entry["samples"]),
                    "max_gap_s": round(float(entry["max_gap_s"]), 4),
                    "gaps_over_0_5s": int(entry["gaps_over_0_5s"]),
                    "gaps_over_1_0s": int(entry["gaps_over_1_0s"]),
                }
                for topic, entry in sorted(self._stats.items())
            }
        return {
            "threshold_s": self.threshold_s,
            "topics": topics,
            "max_gap_s": max((item["max_gap_s"] for item in topics.values()), default=0.0),
        }


class ReadinessFailure(RuntimeError):
    """Structured readiness failure with actual safety state and category hints."""

    def __init__(
        self,
        category: str,
        message: str,
        *,
        status: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category if category in FAILURE_CATEGORIES else "OTHER"
        self.status = dict(status or {})
        self.history = list(history or [])


class PreflightFailure(RuntimeError):
    """Host preflight blocked before launching the unified stack."""

    def __init__(self, category: str, message: str, *, preflight: dict[str, Any]) -> None:
        super().__init__(message)
        self.category = category if category in FAILURE_CATEGORIES else "OTHER"
        self.preflight = dict(preflight)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _available_cpus() -> list[int]:
    try:
        return sorted(int(value) for value in os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        return list(range(os.cpu_count() or 1))


def _parse_cpu_list(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in str(spec).split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start, end = token.split("-", 1)
            cpus.extend(range(int(start), int(end) + 1))
        else:
            cpus.append(int(token))
    return sorted(set(cpus))


def _resolve_cpu_spec(spec: str | None) -> list[int]:
    """Resolve auto/off/explicit CPU list with a safe fallback on small hosts."""

    available = _available_cpus()
    text = str(spec if spec is not None else "auto").strip().lower()
    if text in ("", "none", "off", "disabled"):
        return []
    if text == "auto":
        return available[1:] if len(available) >= 8 else []
    requested = _parse_cpu_list(text)
    invalid = [cpu for cpu in requested if cpu not in available]
    if invalid or not requested:
        raise ValueError(f"requested CPUs {spec!r} are not available; allowed CPUs: {available}")
    return requested


def _cpu_arg(cpus: list[int]) -> str:
    return ",".join(str(cpu) for cpu in cpus)


def _harness_cpu_mask(
    auxiliary_cpus: list[int],
    safety_cpu: int | None,
    available_cpus: list[int] | None = None,
) -> list[int]:
    """Return auxiliary CPUs usable by benchmark harness/CLI/launch processes.

    Harness processes (runner, launch parent, instruction CLI, evaluator ROS
    client) must stay off the reserved safety CPU when the >=8-CPU placement
    topology is active.  Smaller hosts keep their default affinity.
    """

    source = _available_cpus() if available_cpus is None else available_cpus
    available = sorted(int(cpu) for cpu in source)
    if len(available) < 8:
        return []
    allowed = set(available)
    mask = sorted(
        {
            int(cpu)
            for cpu in auxiliary_cpus
            if int(cpu) in allowed and (safety_cpu is None or int(cpu) != int(safety_cpu))
        }
    )
    if not mask or len(mask) >= len(available):
        return []
    return mask


def _apply_harness_affinity(
    auxiliary_cpus: list[int],
    safety_cpu: int | None,
    *,
    available_cpus: list[int] | None = None,
) -> dict[str, Any]:
    """Pin the calling benchmark harness process off the reserved safety CPU."""

    original = _available_cpus()
    resolved_available = original if available_cpus is None else available_cpus
    mask = _harness_cpu_mask(auxiliary_cpus, safety_cpu, available_cpus=resolved_available)
    report: dict[str, Any] = {
        "enabled": False,
        "original_cpus": original,
        "cpus": [],
        "safety_cpu": safety_cpu,
        "reason": "",
    }
    if not mask:
        report["reason"] = (
            "requires >=8 available logical CPUs with a non-empty auxiliary CPU "
            "subset excluding the safety CPU"
        )
        return report
    try:
        os.sched_setaffinity(0, set(mask))
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report
    report.update({"enabled": True, "cpus": mask, "reason": "harness pinned off safety CPU"})
    return report


def shlex_quote(value: str) -> str:
    return shlex.quote(value)


def _memory_info_mib() -> dict[str, float | None]:
    values: dict[str, float | None] = {
        "mem_total_mib": None,
        "mem_available_mib": None,
        "swap_total_mib": None,
        "swap_free_mib": None,
    }
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            key = parts[0].rstrip(":")
            value = float(parts[1]) / 1024.0
            if key == "MemTotal":
                values["mem_total_mib"] = round(value, 2)
            elif key == "MemAvailable":
                values["mem_available_mib"] = round(value, 2)
            elif key == "SwapTotal":
                values["swap_total_mib"] = round(value, 2)
            elif key == "SwapFree":
                values["swap_free_mib"] = round(value, 2)
    except Exception:  # noqa: BLE001
        pass
    return values


def _cpu_pressure() -> dict[str, float] | None:
    try:
        lines = Path("/proc/pressure/cpu").read_text(encoding="utf-8").splitlines()
    except Exception:  # noqa: BLE001
        return None
    result: dict[str, float] = {}
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        kind = parts[0]
        values = dict(part.split("=", 1) for part in parts[1:] if "=" in part)
        for key in ("avg10", "avg60", "avg300"):
            if key in values:
                result[f"{kind}_{key}"] = round(float(values[key]), 3)
    return result or None


def _process_rows(tokens: tuple[str, ...]) -> list[dict[str, Any]]:
    """Return current-user processes whose command line matches any token."""

    rows: list[dict[str, Any]] = []
    try:
        import psutil

        excluded = {os.getpid()}
        try:
            excluded.update(int(parent.pid) for parent in psutil.Process(os.getpid()).parents())
        except Exception:  # noqa: BLE001
            excluded.add(os.getppid())
        for proc in psutil.process_iter(["pid", "cmdline", "name"]):
            try:
                pid = int(proc.info["pid"])
                if pid in excluded:
                    continue
                cmdline = " ".join(proc.info.get("cmdline") or [])
                name = str(proc.info.get("name") or "")
            except Exception:  # noqa: BLE001
                continue
            lowered = cmdline.lower()
            if not any(
                token.lower() in lowered or token.lower() == name.lower() for token in tokens
            ):
                continue
            try:
                nice = int(proc.nice())
            except Exception:  # noqa: BLE001
                nice = None
            try:
                affinity = sorted(int(v) for v in proc.cpu_affinity())
            except Exception:  # noqa: BLE001
                affinity = []
            rows.append(
                {
                    "pid": pid,
                    "name": name,
                    "nice": nice,
                    "affinity": affinity,
                    "cmdline": cmdline[:300],
                }
            )
    except Exception:  # noqa: BLE001
        pass
    return sorted(rows, key=lambda item: int(item["pid"]))


_AUTONOMY_PATTERNS = (
    "embodied_sim/lib/embodied_sim/sim_node",
    "embodied_motion/lib/embodied_motion/safety_monitor_node",
    "embodied_motion/lib/embodied_motion/motion_service_node",
    "embodied_perception/lib/embodied_perception/perception_node",
    "embodied_scene/lib/embodied_scene/scene_node",
    "embodied_skills/lib/embodied_skills/skill_server_node",
    "embodied_task_planning/lib/embodied_task_planning/task_planner_node",
    "embodied_executive/lib/embodied_executive/executive_node",
    "embodied_bringup/lib/embodied_bringup/system_readiness_probe",
)
_HARNESS_PATTERNS = (
    "scripts/instruction_cli.py",
    "scripts/validation/system_benchmark_runner.py",
    "scripts/validation/system_qualification.py",
    "ros2 launch embodied_bringup",
)
_OLLAMA_PATTERNS = ("ollama serve", "ollama runner", "/ollama")


def _autonomy_processes() -> list[dict[str, Any]]:
    rows = _process_rows(_AUTONOMY_PATTERNS + _HARNESS_PATTERNS)
    return sorted(rows, key=lambda item: int(item["pid"]))


def _ollama_processes() -> list[dict[str, Any]]:
    return _process_rows(_OLLAMA_PATTERNS)


def _is_ollama_process(name: str, cmdline: str) -> bool:
    """Match the Ollama server and its spawned llama-server runner processes."""

    lowered_name = str(name or "").lower()
    lowered_cmd = str(cmdline or "").lower()
    return bool(
        lowered_name.startswith("ollama")
        or lowered_name.startswith("llama-server")
        or "ollama serve" in lowered_cmd
        or "ollama runner" in lowered_cmd
        or "/ollama/" in lowered_cmd
        or "llama-server" in lowered_cmd
    )


def _apply_ollama_placement(cpus: list[int], nice_level: int) -> dict[str, Any]:
    """Apply documented CPU affinity/priority tuning to the local Ollama server threads."""

    report: dict[str, Any] = {
        "enabled": bool(cpus or nice_level > 0),
        "requested_cpus": list(cpus),
        "requested_nice": int(nice_level),
        "processes_before": _ollama_processes(),
        "applied": [],
        "errors": [],
    }
    if not cpus and nice_level <= 0:
        return report
    try:
        import psutil

        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                pid = int(proc.info["pid"])
                if pid in (os.getpid(), os.getppid()):
                    continue
                cmdline = " ".join(proc.info.get("cmdline") or []).lower()
                name = str(proc.info.get("name") or "").lower()
                if not _is_ollama_process(name, cmdline):
                    continue
                targets = [pid]
                try:
                    targets.extend(int(thread.id) for thread in proc.threads())
                except Exception:  # noqa: BLE001
                    pass
                targets = sorted(set(targets))
                applied_threads = 0
                for tid in targets:
                    try:
                        if cpus:
                            os.sched_setaffinity(tid, set(cpus))
                        if nice_level > 0:
                            os.setpriority(os.PRIO_PROCESS, tid, int(nice_level))
                        applied_threads += 1
                    except Exception as exc:  # noqa: BLE001
                        report["errors"].append(
                            {"pid": pid, "tid": tid, "error": f"{type(exc).__name__}: {exc}"}
                        )
                report["applied"].append(
                    {"pid": pid, "name": name, "threads_updated": applied_threads}
                )
            except Exception:  # noqa: BLE001
                continue
    except Exception as exc:  # noqa: BLE001
        report["errors"].append({"error": f"{type(exc).__name__}: {exc}"})
    report["processes_after"] = _ollama_processes()
    return report


def _ollama_loaded_models() -> dict[str, Any]:
    try:
        import urllib.request

        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=4.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = [
            {
                "name": str(item.get("name", "") or item.get("model", "")),
                "size_vram": item.get("size_vram"),
                "size": item.get("size"),
                "expires_at": item.get("expires_at"),
            }
            for item in payload.get("models", [])
            if isinstance(item, dict)
        ]
        return {"ok": True, "models": models, "raw": payload}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "models": [], "error": f"{type(exc).__name__}: {exc}"}


def _unload_loaded_ollama_models(loaded: dict[str, Any]) -> dict[str, Any]:
    actions: list[dict[str, Any]] = []
    for item in list(loaded.get("models", []) or []):
        name = str(item.get("name", "") or "")
        if not name:
            continue
        started = time.monotonic()
        try:
            completed = subprocess.run(
                ["ollama", "stop", name],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            actions.append(
                {
                    "model": name,
                    "returncode": int(completed.returncode),
                    "stderr": completed.stderr.strip()[:300],
                    "wall_s": round(time.monotonic() - started, 3),
                }
            )
        except Exception as exc:  # noqa: BLE001
            actions.append({"model": name, "error": f"{type(exc).__name__}: {exc}"})
    return {
        "actions": actions,
        "loaded_after": _ollama_loaded_models(),
    }


class _HostSchedulerMonitor:
    """Per-CPU wall-clock scheduler-gap monitor for bounded host-stall evidence."""

    def __init__(self, period_s: float = 0.02, gap_threshold_s: float = 0.25) -> None:
        self.period_s = float(period_s)
        self.gap_threshold_s = float(gap_threshold_s)
        self.periods: dict[int, list[float]] = {}
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self.started_at: float | None = None
        self.stopped_at: float | None = None

    def _worker(self, cpu: int) -> None:
        try:
            os.sched_setaffinity(threading.get_native_id(), {int(cpu)})
        except Exception:  # noqa: BLE001
            pass
        last = time.monotonic()
        periods: list[float] = []
        while not self._stop.wait(self.period_s):
            now = time.monotonic()
            periods.append(max(0.0, now - last))
            last = now
        with self._lock:
            self.periods[int(cpu)] = periods

    def start(self) -> None:
        self.started_at = time.monotonic()
        for cpu in _available_cpus():
            thread = threading.Thread(
                target=self._worker,
                args=(int(cpu),),
                name=f"host_scheduler_monitor_cpu{cpu}",
                daemon=True,
            )
            self._threads.append(thread)
            thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self.stopped_at = time.monotonic()
        max_by_cpu: dict[str, float] = {}
        gaps_by_cpu: dict[str, list[float]] = {}
        all_gaps: list[float] = []
        for cpu, periods in sorted(self.periods.items()):
            values = [round(float(v), 4) for v in periods]
            gaps = [
                {
                    "elapsed_offset_s": round(float(sum(periods[:index])), 4),
                    "gap_s": round(float(g), 4),
                }
                for index, g in enumerate(periods)
                if g >= self.gap_threshold_s
            ]
            max_by_cpu[str(cpu)] = round(max(values), 4) if values else 0.0
            gaps_by_cpu[str(cpu)] = gaps[-50:]
            all_gaps.extend(periods)
        max_gap = round(max(all_gaps), 4) if all_gaps else 0.0
        return {
            "period_s": self.period_s,
            "gap_threshold_s": self.gap_threshold_s,
            "wall_s": round(
                (self.stopped_at or time.monotonic())
                - (self.started_at or (self.stopped_at or time.monotonic())),
                3,
            ),
            "samples": len(all_gaps),
            "max_gap_s": max_gap,
            "max_gap_by_cpu_s": max_by_cpu,
            "gaps_over_threshold": {cpu: gaps for cpu, gaps in gaps_by_cpu.items() if gaps},
            "global_stall_detected": bool(max_gap >= 0.5),
        }


def _canary_scheduler(duration_s: float) -> dict[str, Any]:
    monitor = _HostSchedulerMonitor()
    monitor.start()
    time.sleep(max(0.2, float(duration_s)))
    return monitor.stop()


def _preflight_assessment(
    preflight: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Return (blocking_reasons, warnings) from a host preflight snapshot."""

    blockers: list[str] = []
    warnings: list[str] = []
    memory = preflight.get("mem_available_mib")
    if memory is not None and float(memory) < 2500.0:
        blockers.append(f"available_memory_low:{float(memory):.0f}MiB<2500MiB")
    swap_free = preflight.get("swap_free_mib")
    swap_total = preflight.get("swap_total_mib")
    if (
        swap_free is not None
        and swap_total is not None
        and float(swap_total) > 0.0
        and float(swap_free) < 256.0
    ):
        blockers.append(f"swap_free_low:{float(swap_free):.0f}MiB<256MiB")
    load1 = float((preflight.get("load_average") or {}).get("1m", 0.0) or 0.0)
    cpus = max(1, int(preflight.get("logical_cpus") or 1))
    if load1 > max(6.0, 0.75 * cpus):
        blockers.append(f"host_load_high:load1={load1:.2f}>{max(6.0, 0.75 * cpus):.2f}")
    runnable = preflight.get("runnable_processes")
    runnable_count = None
    if isinstance(runnable, str) and "/" in runnable:
        try:
            runnable_count = int(runnable.split("/", 1)[0])
        except ValueError:
            runnable_count = None
    if runnable_count is not None and runnable_count > max(3, cpus // 2):
        blockers.append(f"host_runqueue_high:runnable={runnable_count}>{max(3, cpus // 2)}")
    pressure = preflight.get("cpu_pressure") or {}
    if isinstance(pressure, dict):
        some_avg10 = pressure.get("some_avg10")
        if some_avg10 is not None and float(some_avg10) > 35.0:
            blockers.append(f"cpu_pressure_high:some_avg10={float(some_avg10):.1f}")
    if preflight.get("autonomy_processes"):
        blockers.append(
            "stray_autonomy_or_harness_processes:"
            + ",".join(str(item.get("pid")) for item in preflight["autonomy_processes"])
        )
    loaded = preflight.get("ollama_loaded_models") or {}
    if loaded.get("ok") and loaded.get("models"):
        blockers.append(
            "stray_loaded_ollama_models:"
            + ",".join(str(item.get("name")) for item in loaded["models"])
        )
    canary = preflight.get("scheduler_canary") or {}
    if canary and float(canary.get("max_gap_s", 0.0) or 0.0) >= 0.75:
        blockers.append(f"host_scheduling_stall_canary:max_gap={canary['max_gap_s']}s")
    elif canary and float(canary.get("max_gap_s", 0.0) or 0.0) >= 0.5:
        warnings.append(f"host_scheduling_gap_canary:max_gap={canary['max_gap_s']}s")
    if not preflight.get("thermal", {}).get("available", False):
        warnings.append("cpu_thermal_telemetry_unavailable_in_wsl2")
    return blockers, warnings


def _host_preflight(*, canary_s: float = 0.0) -> dict[str, Any]:
    load1, load5, load15 = os.getloadavg()
    runnable = None
    try:
        fields = Path("/proc/loadavg").read_text(encoding="utf-8").split()
        runnable = str(fields[3]) if len(fields) > 3 else None
    except Exception:  # noqa: BLE001
        pass
    memory = _memory_info_mib()
    autonomy = _autonomy_processes()
    ollama = _ollama_processes()
    daemons = _process_rows(("ros2cli.daemon.daemonize",))
    loaded_models = _ollama_loaded_models()
    preflight: dict[str, Any] = {
        "timestamp_utc": _utc_now(),
        "logical_cpus": os.cpu_count(),
        "available_cpus": _available_cpus(),
        **memory,
        "load_average": {
            "1m": round(float(load1), 3),
            "5m": round(float(load5), 3),
            "15m": round(float(load15), 3),
        },
        "runnable_processes": runnable,
        "cpu_pressure": _cpu_pressure(),
        "autonomy_processes": autonomy,
        "previous_stacks_clean": not autonomy,
        "ollama_processes": ollama,
        "ollama_loaded_models": loaded_models,
        "ros2_daemon_processes": [
            {"pid": row["pid"], "cmdline": row["cmdline"]} for row in daemons
        ],
        "thermal": _thermal_status(),
        "gpu": "not_used_cpu_only",
    }
    if loaded_models.get("models"):
        preflight["ollama_loaded_models_cleanup"] = _unload_loaded_ollama_models(loaded_models)
        preflight["ollama_loaded_models"] = _ollama_loaded_models()
    if float(canary_s) > 0.0:
        preflight["scheduler_canary"] = _canary_scheduler(float(canary_s))
    blockers, warnings = _preflight_assessment(preflight)
    preflight["blocking_reasons"] = blockers
    preflight["warnings"] = warnings
    preflight["ok"] = not blockers
    return preflight


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_run_root(manifest: dict[str, Any], override: str | None) -> Path:
    if override:
        return Path(override)
    template = str(
        manifest.get("artifact_locations", {}).get(
            "runs_root", "artifacts/benchmarks/runs/{manifest_hash}"
        )
    )
    resolved = template.replace("{manifest_hash}", str(manifest.get("manifest_hash", "unknown")))
    path = Path(resolved)
    return path if path.is_absolute() else ROOT / path


def _attempt_path(run_root: Path, episode_id: str, attempt: int) -> Path:
    # Attempt files include a unique suffix at write time through next_attempt_index.
    return run_root / "attempts" / f"{episode_id}__attempt_{int(attempt):02d}.json"


def _unique_attempt_path(run_root: Path, episode_id: str, attempt: int) -> Path:
    base = run_root / "attempts" / f"{episode_id}__attempt_{int(attempt):02d}"
    candidate = base.with_suffix(".json")
    if not candidate.exists():
        return candidate
    return base.with_name(base.name + f"__{uuid.uuid4().hex[:8]}").with_suffix(".json")


def _case_path(run_root: Path, episode_id: str) -> Path:
    return run_root / "cases" / f"{episode_id}.json"


def next_attempt_index(run_root: Path, episode_id: str) -> int:
    attempts_dir = run_root / "attempts"
    if not attempts_dir.is_dir():
        return 1
    existing: list[int] = []
    for path in attempts_dir.glob(f"{episode_id}__attempt_*.json"):
        stem = path.stem
        marker = "__attempt_"
        if marker not in stem:
            continue
        token = stem.split(marker, 1)[1].split("__", 1)[0]
        try:
            existing.append(int(token))
        except ValueError:
            continue
    return (max(existing) + 1) if existing else 1


def list_attempt_records(run_root: Path, episode_id: str) -> list[dict[str, Any]]:
    attempts_dir = run_root / "attempts"
    if not attempts_dir.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(attempts_dir.glob(f"{episode_id}__attempt_*.json")):
        try:
            data = _read_json(path)
        except Exception:  # noqa: BLE001
            continue
        data["_path"] = str(path)
        records.append(data)
    records.sort(key=lambda item: (int(item.get("attempt", 0) or 0), str(item.get("_path", ""))))
    return records


def latest_case_record(run_root: Path, episode_id: str) -> dict[str, Any] | None:
    path = _case_path(run_root, episode_id)
    if not path.is_file():
        return None
    try:
        return _read_json(path)
    except Exception:  # noqa: BLE001
        return None


def episode_state(manifest: dict[str, Any], run_root: Path, episode_id: str) -> dict[str, Any]:
    attempts = list_attempt_records(run_root, episode_id)
    latest = latest_case_record(run_root, episode_id)
    if latest is None and attempts:
        latest = attempts[-1]
    first = attempts[0] if attempts else None
    compatible = True
    reason = None
    if latest is not None:
        compatible, reason = manifest_compatible_with_record(manifest, latest)
    status = str(latest.get("status", "error")) if latest is not None else "not_run"
    if latest is not None and not compatible:
        status = "requalification_required"
    return {
        "episode_id": episode_id,
        "status": status,
        "outcome_category": latest.get("outcome_category") if latest is not None else None,
        "first_attempt_status": str(first.get("status", "not_run")) if first else "not_run",
        "attempt_count": len(attempts),
        "attempt_statuses": [str(item.get("status", "error")) for item in attempts],
        "latest": {
            "attempt": latest.get("attempt"),
            "status": latest.get("status"),
            "episode_outcome": latest.get("episode_outcome"),
            "outcome_category": latest.get("outcome_category"),
            "failure_category": latest.get("failure_category"),
            "task_success": latest.get("task_success"),
            "independent_task_success": latest.get("independent_task_success"),
            "expected_outcome_satisfied": latest.get("expected_outcome_satisfied"),
            "wall_seconds": latest.get("wall_seconds"),
            "manifest_hash": latest.get("manifest_hash"),
            "required_software_hash": latest.get("required_software_hash"),
            "required_config_hash": latest.get("required_config_hash"),
            "required_software_version": latest.get("required_software_version"),
            "evaluation": latest.get("evaluation"),
        }
        if latest is not None
        else None,
        "compatible": compatible,
        "requalification_reason": reason,
    }


def _parse_csv_values(values: list[str]) -> list[str]:
    out: list[str] = []
    for value in values or []:
        for item in str(value).split(","):
            token = item.strip()
            if token:
                out.append(token)
    return out


def select_episodes(
    manifest: dict[str, Any],
    run_root: Path,
    *,
    profile: str | None = None,
    suite: str | None = None,
    families: list[str] | None = None,
    episode_ids: list[str] | None = None,
    max_episodes: int = DEFAULT_BATCH_SIZE,
    retry_failed: bool = False,
    force: bool = False,
    resume: bool = True,
    execution_mode: str = "development",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(max_episodes, int) or isinstance(max_episodes, bool):
        raise ValueError("max_episodes must be an integer between 1 and 3")
    if max_episodes < 1 or max_episodes > MAX_BATCH_SIZE:
        raise ValueError(
            f"bounded batch requires 1 <= max_episodes <= {MAX_BATCH_SIZE}, got {max_episodes}"
        )
    if execution_mode not in ALLOWED_EXECUTION_MODES:
        raise ValueError(f"unknown execution mode {execution_mode!r}")
    if suite and str(manifest.get("suite")) != suite:
        raise ValueError(
            f"suite filter {suite!r} does not match manifest suite {manifest.get('suite')!r}"
        )
    if profile and str(manifest.get("profile")) != profile:
        raise ValueError(
            f"profile filter {profile!r} does not match manifest profile {manifest.get('profile')!r}"
        )
    episodes = list(manifest.get("episodes", []))
    known_ids = {str(item["episode_id"]) for item in episodes}
    requested_ids = set(episode_ids or [])
    if requested_ids - known_ids:
        raise ValueError(f"unknown episode_id(s): {sorted(requested_ids - known_ids)}")
    known_families = {str(item["family"]) for item in episodes}
    requested_families = set(families or [])
    if requested_families - known_families:
        raise ValueError(f"unknown family filter(s): {sorted(requested_families - known_families)}")
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for episode in episodes:
        episode_id = str(episode["episode_id"])
        if requested_ids and episode_id not in requested_ids:
            continue
        if requested_families and str(episode["family"]) not in requested_families:
            continue
        if not episode_allowed_in_mode(episode, execution_mode):
            skipped.append(
                {
                    "episode_id": episode_id,
                    "reason": (
                        f"held_out episode disallowed in execution_mode={execution_mode!r}; "
                        "use held_out_evaluation only"
                    ),
                    "status": "held_out_gated",
                }
            )
            continue
        state = episode_state(manifest, run_root, episode_id)
        status = state["status"]
        if status == "requalification_required":
            if force:
                # An explicit force run requalifies an episode under the new
                # manifest while preserving every older attempt file.
                selected.append(episode)
            else:
                skipped.append(
                    {
                        "episode_id": episode_id,
                        "reason": f"requalification_required: {state.get('requalification_reason')}",
                        "status": status,
                    }
                )
            continue
        if not resume and state["attempt_count"] > 0 and not force:
            skipped.append(
                {
                    "episode_id": episode_id,
                    "reason": "existing attempts require --resume or --force",
                    "status": status,
                }
            )
            continue
        if status == "not_run":
            selected.append(episode)
        elif status in SUCCESS_STATUSES:
            if force:
                selected.append(episode)
            else:
                skipped.append(
                    {"episode_id": episode_id, "reason": "already_terminal", "status": status}
                )
        elif status in RETRYABLE_STATUSES:
            if force:
                selected.append(episode)
            elif retry_failed:
                max_attempts = int(episode.get("retry_policy", {}).get("max_attempts", 1))
                retry_policy = dict(episode.get("retry_policy", {}) or {})
                retry_on = {str(item).lower() for item in (retry_policy.get("retry_on", []) or [])}
                latest_record = latest_case_record(run_root, episode_id) or {}
                has_new_category = "outcome_category" in latest_record
                if has_new_category and str(status).lower() not in retry_on:
                    skipped.append(
                        {
                            "episode_id": episode_id,
                            "reason": (
                                f"not_retryable_under_policy (status={status}, "
                                f"retry_on={sorted(retry_on)})"
                            ),
                            "status": status,
                        }
                    )
                elif state["attempt_count"] >= max_attempts:
                    skipped.append(
                        {
                            "episode_id": episode_id,
                            "reason": (
                                f"retry_policy_exhausted ({state['attempt_count']}/"
                                f"{max_attempts}); use --force for an explicit additional attempt"
                            ),
                            "status": status,
                        }
                    )
                else:
                    selected.append(episode)
            else:
                skipped.append(
                    {
                        "episode_id": episode_id,
                        "reason": "failed_requires_--retry-failed_or_--force",
                        "status": status,
                    }
                )
        else:
            skipped.append(
                {
                    "episode_id": episode_id,
                    "reason": "unrecognized_status_requires_--force",
                    "status": status,
                }
            )
    if len(selected) > max_episodes:
        for episode in selected[max_episodes:]:
            skipped.append(
                {
                    "episode_id": episode["episode_id"],
                    "reason": "max_episodes_limit",
                    "status": "not_run",
                }
            )
        selected = selected[:max_episodes]
    return selected, skipped


def aggregate_run_summary(manifest: dict[str, Any], run_root: Path) -> dict[str, Any]:
    episodes = list(manifest.get("episodes", []))
    episode_ids = [str(item["episode_id"]) for item in episodes]
    states = {
        episode_id: episode_state(manifest, run_root, episode_id) for episode_id in episode_ids
    }
    compatible_records: list[dict[str, Any]] = []
    for episode_id in episode_ids:
        for record in list_attempt_records(run_root, episode_id):
            ok, _reason = manifest_compatible_with_record(manifest, record)
            if ok:
                compatible_records.append(record)
    aggregation = aggregate_system_metrics(
        compatible_records, manifest=manifest, scheduled_episode_ids=episode_ids
    )
    status_counts: dict[str, int] = {}
    for state in states.values():
        status_counts[state["status"]] = status_counts.get(state["status"], 0) + 1
    complete = (
        len(states) > 0
        and status_counts.get("not_run", 0) == 0
        and status_counts.get("requalification_required", 0) == 0
        and all(state["status"] in TERMINAL_STATUSES for state in states.values())
    )
    return {
        "runner": "embodied_eval.system_benchmark_runner",
        "manifest_id": manifest.get("manifest_id"),
        "manifest_hash": manifest.get("manifest_hash"),
        "software_version": manifest.get("software_version"),
        "required_software_version": manifest.get("required_software_version"),
        "required_software_hash": manifest.get("required_software_hash"),
        "required_config_hash": manifest.get("required_config_hash"),
        "run_root": str(run_root),
        "total_episodes": len(episode_ids),
        "status_counts": dict(sorted(status_counts.items())),
        "complete": bool(complete),
        "episode_states": states,
        "aggregation": aggregation,
        "generated_utc": _utc_now(),
        "generated_wall_unix": time.time(),
    }


# --------------------------------------------------------------- ROS helpers
def _ollama_status() -> dict[str, Any]:
    try:
        import urllib.request

        import yaml

        config = yaml.safe_load((ROOT / "config/planning.yaml").read_text(encoding="utf-8"))
        llm = config["task_planning"]["llm"]
        endpoint = str(llm["endpoint"]).rstrip("/")
        model = str(llm["model"])
        expected = str(llm["expected_digest"]).lower()
        with urllib.request.urlopen(f"{endpoint}/api/tags", timeout=4.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = {str(item.get("name")): item for item in payload.get("models", [])}
        found = models.get(model)
        digest = str(found.get("digest", "")) if found else ""
        return {
            "ok": bool(found) and digest.lower() == expected,
            "endpoint": endpoint,
            "model": model,
            "expected_digest": expected,
            "found_digest": digest,
            "available_models": sorted(models),
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _warm_ollama_model(
    timeout_s: float = 180.0,
    *,
    keep_alive: str = "10m",
    num_thread: int | None = None,
    num_ctx: int | None = None,
) -> dict[str, Any]:
    try:
        import urllib.request

        import yaml

        config = yaml.safe_load((ROOT / "config/planning.yaml").read_text(encoding="utf-8"))
        llm = config["task_planning"]["llm"]
        endpoint = str(llm["endpoint"]).rstrip("/")
        model = str(llm["model"])
        threads = int(num_thread if num_thread is not None else llm.get("num_thread", 6))
        context = int(num_ctx if num_ctx is not None else llm.get("num_ctx", 4096))
        payload = {
            "model": model,
            "prompt": "",
            "stream": False,
            "keep_alive": str(keep_alive),
            "options": {
                "num_thread": threads,
                "num_gpu": 0,
                "num_ctx": context,
            },
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{endpoint}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        with urllib.request.urlopen(request, timeout=float(timeout_s)) as response:
            raw = response.read().decode("utf-8")
        return {
            "ok": True,
            "model": model,
            "wall_s": round(time.monotonic() - started, 3),
            "response_chars": len(raw),
            "options": dict(payload["options"]),
            "keep_alive": str(keep_alive),
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _memory_available_mib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / 1024.0
    except Exception:  # noqa: BLE001
        return None
    return None


def _thermal_status() -> dict[str, Any]:
    readings = []
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            readings.append(float((zone / "temp").read_text(encoding="utf-8").strip()) / 1000.0)
        except Exception:  # noqa: BLE001
            continue
    return {
        "available": bool(readings),
        "readings_c": readings,
        "status": "available" if readings else "unavailable_in_wsl2",
    }


def _parse_proc_stat_ticks(stat_text: str) -> float | None:
    """Parse utime+stime (seconds) from /proc/<pid>/stat robustly.

    The comm field can contain spaces and parentheses; locate the final ')' so
    field indexing remains correct for all process names.
    """

    close = stat_text.rfind(")")
    if close < 0:
        return None
    remainder = stat_text[close + 1 :].split()
    # remainder[0] is field 3 (state); utime/stime are fields 14/15.
    if len(remainder) < 13:
        return None
    try:
        return (int(remainder[11]) + int(remainder[12])) / float(os.sysconf("SC_CLK_TCK"))
    except Exception:  # noqa: BLE001
        return None


class _ResourceSampler:
    def __init__(self, root_pids: list[int], period_s: float = 1.0) -> None:
        self.root_pids = [int(pid) for pid in root_pids if pid]
        self.period_s = float(period_s)
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_ticks: dict[int, tuple[float, float]] = {}
        self._last_cpu_times: dict[str, tuple[float, float]] | None = None

    def _descendants(self, pid: int) -> list[int]:
        try:
            import psutil

            proc = psutil.Process(pid)
            return [proc.pid] + [child.pid for child in proc.children(recursive=True)]
        except Exception:  # noqa: BLE001
            return [pid]

    def _read_proc_ticks(self, pid: int) -> tuple[float, float] | None:
        """Read process CPU ticks and a post-read timestamp.

        Timing the read *after* reading /proc/<pid>/stat prevents a host/VM
        scheduling pause during the sample from inflating the inferred CPU-core
        count above the machine's logical CPU count.
        """

        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            ticks = _parse_proc_stat_ticks(stat_text)
            if ticks is None:
                return None
            return ticks, time.monotonic()
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _read_cpu_times() -> dict[str, tuple[float, float]]:
        times: dict[str, tuple[float, float]] = {}
        try:
            for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if not parts or not parts[0].startswith("cpu") or parts[0] == "cpu":
                    continue
                values = [float(v) for v in parts[1:]]
                if len(values) < 5:
                    continue
                total = float(sum(values))
                idle = float(values[3] + values[4])
                times[parts[0]] = (total, idle)
        except Exception:  # noqa: BLE001
            pass
        return times

    def _sample(self) -> dict[str, Any]:
        cpu_times = self._read_cpu_times()
        cpu_busy: dict[str, float] = {}
        if self._last_cpu_times is not None:
            for cpu, (total, idle) in cpu_times.items():
                old = self._last_cpu_times.get(cpu)
                if old is None:
                    continue
                dt = total - old[0]
                di = idle - old[1]
                if dt > 0.0:
                    cpu_busy[cpu] = round(max(0.0, min(1.0, (dt - di) / dt)), 4)
        self._last_cpu_times = cpu_times
        pids: list[int] = []
        for root_pid in self.root_pids:
            for pid in self._descendants(root_pid):
                if pid not in pids:
                    pids.append(pid)
        rss_mib = 0.0
        threads = 0
        cpu_cores = 0.0
        cur_ticks: dict[int, tuple[float, float]] = {}
        try:
            import psutil
        except Exception:  # noqa: BLE001
            psutil = None
        for pid in pids:
            if psutil is not None:
                try:
                    proc = psutil.Process(pid)
                    rss_mib += float(proc.memory_info().rss) / (1024.0 * 1024.0)
                    threads += int(proc.num_threads())
                except Exception:  # noqa: BLE001
                    pass
            sample = self._read_proc_ticks(pid)
            if sample is None:
                continue
            value, sampled_at = sample
            cur_ticks[pid] = (value, sampled_at)
            old = self._last_ticks.get(pid)
            if old is not None:
                elapsed = sampled_at - old[1]
                if elapsed > 0.0:
                    cpu_cores += max(0.0, value - old[0]) / elapsed
        self._last_ticks = cur_ticks
        load1, load5, load15 = os.getloadavg()
        return {
            "timestamp_unix": time.time(),
            "tree_process_count": len(pids),
            "tree_threads": threads,
            "tree_cpu_cores": round(cpu_cores, 3),
            "tree_rss_mib": round(rss_mib, 2),
            "load_average": [load1, load5, load15],
            "mem_available_mib": _memory_available_mib(),
            "cpu_busy_fraction_by_cpu": cpu_busy,
        }

    def _loop(self) -> None:
        while not self._stop.wait(self.period_s):
            try:
                self.samples.append(self._sample())
            except Exception as exc:  # noqa: BLE001
                self.samples.append({"error": f"{type(exc).__name__}: {exc}"})

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._loop, name="system_benchmark_sampler", daemon=True
        )
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        valid = [item for item in self.samples if "error" not in item]
        if not valid:
            return {"samples": len(self.samples)}

        def _values(key: str) -> list[float]:
            return [
                float(item[key])
                for item in valid
                if item.get(key) is not None and isinstance(item.get(key), (int, float))
            ]

        rss_values = _values("tree_rss_mib")
        cpu_values = _values("tree_cpu_cores")
        mem_values = _values("mem_available_mib")
        load_values = [
            float(item["load_average"][0])
            for item in valid
            if isinstance(item.get("load_average"), list) and item["load_average"]
        ]
        thread_values = _values("tree_threads")
        process_values = _values("tree_process_count")
        cpu_busy_series: dict[str, list[float]] = {}
        system_busy: list[float] = []
        for item in valid:
            per_cpu = item.get("cpu_busy_fraction_by_cpu")
            if not isinstance(per_cpu, dict) or not per_cpu:
                continue
            clean = {str(k): float(v) for k, v in per_cpu.items() if isinstance(v, (int, float))}
            if not clean:
                continue
            for cpu, fraction in clean.items():
                cpu_busy_series.setdefault(cpu, []).append(fraction)
            system_busy.append(sum(clean.values()) / len(clean))
        return {
            "samples": len(self.samples),
            "peak_tree_rss_mib": round(max(rss_values), 2) if rss_values else None,
            "peak_cpu_cores": round(max(cpu_values), 3) if cpu_values else None,
            "peak_tree_threads": int(max(thread_values)) if thread_values else None,
            "peak_tree_process_count": int(max(process_values)) if process_values else None,
            "min_mem_available_mib": round(min(mem_values), 2) if mem_values else None,
            "peak_load1": round(max(load_values), 3) if load_values else None,
            "peak_system_cpu_busy_fraction": (round(max(system_busy), 4) if system_busy else None),
            "peak_cpu_busy_fraction_by_cpu": {
                cpu: round(max(values), 4) for cpu, values in sorted(cpu_busy_series.items())
            },
            "mean_cpu_busy_fraction_by_cpu": {
                cpu: round(sum(values) / len(values), 4)
                for cpu, values in sorted(cpu_busy_series.items())
            },
            "thermal": _thermal_status(),
        }


class RosSystemClient:
    """Evaluator-side ROS client for independent ground truth, snapshots and faults."""

    def __init__(
        self,
        *,
        label: str,
        ros_domain_id: int | None = None,
        create_eval_clients: bool = True,
    ) -> None:
        if ros_domain_id is not None:
            os.environ["ROS_DOMAIN_ID"] = str(int(ros_domain_id))
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

        from embodied_eval.client import GroundTruthClient
        from embodied_interfaces.action import UpdateScene
        from embodied_interfaces.msg import SafetyStatus
        from embodied_interfaces.srv import (
            GetBehaviorTreeSnapshot,
            GetSceneGraph,
            GetSkillState,
            InjectSimFault,
        )

        self.initialized_rclpy = False
        if not rclpy.ok():
            rclpy.init()
            self.initialized_rclpy = True
        self._rclpy = rclpy
        self.node = Node(f"system_benchmark_client_{uuid.uuid4().hex[:8]}")
        self._stream_gaps = _StreamGapTracker()
        latched = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.latest_safety: Any = None
        self.latest_monitor: Any = None
        self.system_ready = False
        self.joint_states_received = 0
        self.latest_joint_positions: list[float] = []
        self.latest_joint_velocities: list[float] = []
        self.latest_joint_velocity_max = 0.0
        self._joint_lock = threading.Lock()
        self.node.create_subscription(
            SafetyStatus, "/safety/status", lambda msg: setattr(self, "latest_safety", msg), latched
        )
        self.node.create_subscription(
            SafetyStatus,
            "/safety/monitor_status",
            lambda msg: setattr(self, "latest_monitor", msg),
            latched,
        )
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Bool

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.node.create_subscription(JointState, "/joint_states", self._on_joint_state, sensor_qos)
        try:
            from rosgraph_msgs.msg import Clock

            self.node.create_subscription(
                Clock,
                "/clock",
                lambda _msg: self._stream_gaps.record("/clock"),
                sensor_qos,
            )
        except Exception:  # noqa: BLE001
            pass
        try:
            from tf2_msgs.msg import TFMessage

            self.node.create_subscription(
                TFMessage,
                "/tf",
                lambda _msg: self._stream_gaps.record("/tf"),
                QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT),
            )
        except Exception:  # noqa: BLE001
            pass
        self.node.create_subscription(
            Bool,
            "/system/ready",
            lambda msg: setattr(self, "system_ready", bool(msg.data)),
            latched,
        )
        self.create_eval_clients = bool(create_eval_clients)
        self.gt_client = (
            GroundTruthClient(self.node, "/sim_eval/get_ground_truth")
            if self.create_eval_clients
            else None
        )
        # Public/system interfaces are available in both eval_mode=false and
        # explicit evaluation mode; only gt/fault clients are eval-mode gated.
        from rclpy.action import ActionClient

        self.snapshot_client = self.node.create_client(GetBehaviorTreeSnapshot, "/bt/snapshot")
        self.get_graph_client = self.node.create_client(GetSceneGraph, "/scene/get_graph")
        self.skill_state_client = self.node.create_client(GetSkillState, "/skills/get_state")
        self.update_scene_client = ActionClient(self.node, UpdateScene, "/scene/update")
        self._UpdateScene = UpdateScene
        self.fault_client = (
            self.node.create_client(InjectSimFault, "/sim_eval/inject_fault")
            if self.create_eval_clients
            else None
        )
        self.last_readiness_history: list[dict[str, Any]] = []
        self.feedback_callback: Any = None
        try:
            from embodied_interfaces.action._execute_skill import ExecuteSkill_FeedbackMessage

            self.node.create_subscription(
                ExecuteSkill_FeedbackMessage,
                "/skills/execute/_action/feedback",
                self._on_skill_feedback,
                QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE),
            )
        except Exception:  # noqa: BLE001
            pass
        self.tf_buffer: Any = None
        self.tf_listener: Any = None
        try:
            from tf2_ros import Buffer, TransformListener

            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self.node)
        except Exception:  # noqa: BLE001
            pass
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self._spin_stop = threading.Event()
        self._spin_thread = threading.Thread(
            target=self._spin, name="system_benchmark_ros_spin", daemon=True
        )
        self._spin_thread.start()

    def _spin(self) -> None:
        while not self._spin_stop.is_set():
            try:
                self.executor.spin_once(timeout_sec=0.02)
            except Exception:  # noqa: BLE001
                if self._spin_stop.is_set():
                    break
                time.sleep(0.01)

    def _on_joint_state(self, message: Any) -> None:
        self.joint_states_received += 1
        self._stream_gaps.record("/joint_states")
        try:
            positions = [float(v) for v in message.position]
            velocities = [float(v) for v in message.velocity]
            max_velocity = max((abs(v) for v in velocities), default=0.0)
            with self._joint_lock:
                self.latest_joint_positions = positions
                self.latest_joint_velocities = velocities
                self.latest_joint_velocity_max = max_velocity
        except Exception:  # noqa: BLE001
            pass

    def _on_skill_feedback(self, message: Any) -> None:
        callback = self.feedback_callback
        if callback is None:
            return
        try:
            phase = str(message.feedback.phase)
            target = str(message.feedback.target_object_id)
            status = str(message.feedback.status)
        except Exception:  # noqa: BLE001
            return
        try:
            callback(phase, target, status)
        except Exception:  # noqa: BLE001
            pass

    def readiness(self) -> dict[str, Any]:
        safety_state = str(getattr(self.latest_safety, "state", "UNKNOWN") or "UNKNOWN")
        monitor_state = str(getattr(self.latest_monitor, "state", "UNKNOWN") or "UNKNOWN")
        safety_estop = bool(getattr(self.latest_safety, "estop_engaged", False))
        monitor_estop = bool(getattr(self.latest_monitor, "estop_engaged", False))
        safety_faults = [str(v) for v in getattr(self.latest_safety, "active_faults", []) or []]
        monitor_faults = [str(v) for v in getattr(self.latest_monitor, "active_faults", []) or []]
        return {
            "system_ready": bool(self.system_ready),
            "safety_state": safety_state,
            "monitor_state": monitor_state,
            "safety_estop_engaged": safety_estop,
            "monitor_estop_engaged": monitor_estop,
            "safety_active_faults": safety_faults,
            "monitor_active_faults": monitor_faults,
            "safety_message": str(getattr(self.latest_safety, "message", "") or ""),
            "monitor_message": str(getattr(self.latest_monitor, "message", "") or ""),
            "safety_latched": bool(
                safety_estop
                or monitor_estop
                or safety_state in ("ESTOP", "FAULT")
                or monitor_state in ("ESTOP", "FAULT")
            ),
            "joint_states_received": int(self.joint_states_received),
            "ground_truth_available": bool(
                self.gt_client.available(timeout_s=0.2) if self.gt_client is not None else False
            ),
        }

    def wait_ready(
        self,
        timeout_s: float,
        *,
        require_ground_truth: bool | None = None,
        launch_process: Any = None,
    ) -> dict[str, Any]:
        if require_ground_truth is None:
            require_ground_truth = bool(self.create_eval_clients)
        started = time.monotonic()
        deadline = started + float(timeout_s)
        history: list[dict[str, Any]] = []
        last_signature: tuple[Any, ...] | None = None
        last_history_wall = 0.0
        last: dict[str, Any] = {}
        while time.monotonic() < deadline:
            last = self.readiness()
            now = time.monotonic()
            signature = (
                last["system_ready"],
                last["safety_state"],
                last["monitor_state"],
                last["safety_estop_engaged"],
                last["monitor_estop_engaged"],
                last["joint_states_received"] > 0,
                last["ground_truth_available"],
            )
            if (
                signature != last_signature
                or last_history_wall == 0.0
                or now - last_history_wall >= 1.0
            ):
                history.append(
                    {
                        "elapsed_s": round(now - started, 3),
                        "system_ready": last["system_ready"],
                        "safety_state": last["safety_state"],
                        "monitor_state": last["monitor_state"],
                        "safety_estop_engaged": last["safety_estop_engaged"],
                        "monitor_estop_engaged": last["monitor_estop_engaged"],
                        "safety_active_faults": list(last["safety_active_faults"]),
                        "monitor_active_faults": list(last["monitor_active_faults"]),
                        "joint_states_received": last["joint_states_received"],
                        "ground_truth_available": last["ground_truth_available"],
                    }
                )
                last_signature = signature
                last_history_wall = now
            if launch_process is not None:
                proc = getattr(launch_process, "system_process", None)
                if proc is not None and proc.poll() is not None:
                    self.last_readiness_history = history
                    raise ReadinessFailure(
                        "CODE_FAILURE",
                        f"system launch exited early with code {proc.returncode}",
                        status=last,
                        history=history,
                    )
            if bool(last.get("safety_latched")):
                self.last_readiness_history = history
                raise ReadinessFailure(
                    "SAFETY_LATCHED",
                    "independent safety latch during readiness: "
                    f"safety={last['safety_state']} estop={last['safety_estop_engaged']} "
                    f"faults={last['safety_active_faults']} message={last['safety_message']!r}; "
                    f"monitor={last['monitor_state']} estop={last['monitor_estop_engaged']} "
                    f"faults={last['monitor_active_faults']}",
                    status=last,
                    history=history,
                )
            if (
                last["system_ready"]
                and last["safety_state"] == "NOMINAL"
                and last["monitor_state"] in ("NOMINAL", "WARNING")
                and not last["safety_estop_engaged"]
                and not last["monitor_estop_engaged"]
                and last["joint_states_received"] > 0
                and (not require_ground_truth or last["ground_truth_available"])
            ):
                last["readiness_history"] = history
                self.last_readiness_history = history
                return last
            time.sleep(0.1)
        self.last_readiness_history = history
        category = (
            "STARTUP_RACE"
            if any(item.get("system_ready") for item in history)
            else ("READINESS_TIMEOUT")
        )
        raise ReadinessFailure(
            category,
            f"unified system did not become ready within {timeout_s:.1f} s: "
            f"{json.dumps(last, sort_keys=True)}",
            status=last,
            history=history,
        )

    def stream_gap_summary(self) -> dict[str, Any]:
        return self._stream_gaps.summary()

    def snapshot(self, timeout_s: float = 5.0) -> dict[str, Any]:
        if self.gt_client is None:
            return {"success": False, "message": "evaluation clients not created"}
        result = self.gt_client.call(timeout_s=float(timeout_s), spin=False)
        return result.to_evaluation_snapshot()

    def safety_summary(self) -> dict[str, Any]:
        safety = self.latest_safety
        monitor = self.latest_monitor
        return {
            "state": str(getattr(safety, "state", "UNKNOWN") or "UNKNOWN"),
            "estop_engaged": bool(getattr(safety, "estop_engaged", False)),
            "active_faults": [str(item) for item in getattr(safety, "active_faults", [])],
            "message": str(getattr(safety, "message", "") or ""),
            "monitor_state": str(getattr(monitor, "state", "UNKNOWN") or "UNKNOWN"),
            "monitor_estop_engaged": bool(getattr(monitor, "estop_engaged", False)),
            "monitor_active_faults": [str(item) for item in getattr(monitor, "active_faults", [])],
            "monitor_message": str(getattr(monitor, "message", "") or ""),
            "joint_states_received": int(self.joint_states_received),
            "latest_joint_velocity_max_rad_s": round(float(self.latest_joint_velocity_max), 5),
        }

    def get_scene_graph(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        from embodied_interfaces.srv import GetSceneGraph

        if not self.get_graph_client.wait_for_service(timeout_sec=min(3.0, timeout_s)):
            return {"success": False, "message": "scene get_graph service unavailable", "graph": {}}
        request = GetSceneGraph.Request()
        request.request_id = f"eval-graph-{uuid.uuid4().hex[:8]}"
        request.require_planning_usable = False
        future = self.get_graph_client.call_async(request)
        deadline = time.monotonic() + float(timeout_s)
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            return {"success": False, "message": "scene get_graph service timeout", "graph": {}}
        response = future.result()
        graph: dict[str, Any] = {}
        raw = str(getattr(response, "graph_json", "") or "")
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    graph = parsed
            except json.JSONDecodeError:
                graph = {}
        return {
            "success": bool(response.available) and bool(graph),
            "message": str(response.message),
            "available": bool(response.available),
            "planning_usable": bool(getattr(response, "planning_usable", False)),
            "freshness_state": str(getattr(response, "freshness_state", "") or ""),
            "scene_version": int(getattr(response, "scene_version", 0) or 0),
            "reset_generation": int(getattr(response, "reset_generation", 0) or 0),
            "graph": graph,
        }

    def update_scene(
        self,
        *,
        reason: str,
        mode: str = "",
        queries: list[str] | None = None,
        force_refresh: bool = True,
        timeout_s: float = 420.0,
    ) -> dict[str, Any]:
        if not self.update_scene_client.wait_for_server(timeout_sec=5.0):
            return {
                "record": {
                    "success": False,
                    "completion_status": "FAILED",
                    "failure_code": "SCENE_ACTION_UNAVAILABLE",
                    "error_message": "scene/update action unavailable",
                },
                "graph": {},
            }
        goal = self._UpdateScene.Goal()
        goal.reason = str(reason)
        goal.force_refresh = bool(force_refresh)
        goal.mode = str(mode or "")
        goal.queries = [str(q) for q in (queries or [])]
        started = time.monotonic()
        send_future = self.update_scene_client.send_goal_async(goal)
        while not send_future.done() and time.monotonic() - started < 10.0:
            time.sleep(0.02)
        if not send_future.done():
            return {
                "record": {
                    "success": False,
                    "completion_status": "FAILED",
                    "failure_code": "GOAL_NOT_ACCEPTED",
                    "error_message": "scene update goal acceptance timeout",
                },
                "graph": {},
            }
        handle = send_future.result()
        if handle is None or not bool(handle.accepted):
            return {
                "record": {
                    "success": False,
                    "completion_status": "FAILED",
                    "failure_code": "GOAL_REJECTED",
                    "error_message": "scene update goal rejected",
                },
                "graph": {},
            }
        result_future = handle.get_result_async()
        while not result_future.done():
            if time.monotonic() - started > float(timeout_s):
                try:
                    handle.cancel_goal_async()
                except Exception:  # noqa: BLE001
                    pass
                return {
                    "record": {
                        "success": False,
                        "completion_status": "TIMEOUT",
                        "failure_code": "SCENE_UPDATE_TIMEOUT",
                        "error_message": f"scene update timed out after {timeout_s}s",
                        "wall_latency_s": round(time.monotonic() - started, 3),
                    },
                    "graph": {},
                }
            time.sleep(0.02)
        wrapped = result_future.result()
        result = wrapped.result
        wall = round(time.monotonic() - started, 3)
        graph: dict[str, Any] = {}
        raw = str(getattr(result, "graph_json", "") or "")
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    graph = parsed
            except json.JSONDecodeError:
                graph = {}
        metadata = graph.get("metadata", {}) if isinstance(graph.get("metadata"), dict) else {}
        return {
            "record": {
                "success": bool(result.success),
                "completion_status": str(result.completion_status),
                "failure_code": str(result.failure_code),
                "error_message": str(result.error_message),
                "wall_latency_s": wall,
                "scene_version": metadata.get("scene_version"),
                "reset_generation": metadata.get("reset_generation"),
                "observation_id": metadata.get("observation_id"),
                "freshness_state": metadata.get("scene_freshness"),
                "planning_usable": bool(metadata.get("planning_usable", False)),
                "processing_status": metadata.get("processing_status"),
                "source_mode": metadata.get("source_mode"),
                "warnings": metadata.get("warnings", []),
                "stage_timings_s": metadata.get("stage_timings_s", {}),
            },
            "graph": graph,
        }

    def get_skill_state(self, timeout_s: float = 5.0) -> dict[str, Any]:
        from embodied_interfaces.srv import GetSkillState

        if not self.skill_state_client.wait_for_service(timeout_sec=min(3.0, timeout_s)):
            return {
                "available": False,
                "busy": True,
                "holding_state": {},
                "message": "skill state service unavailable",
            }
        request = GetSkillState.Request()
        request.request_id = f"eval-state-{uuid.uuid4().hex[:8]}"
        future = self.skill_state_client.call_async(request)
        deadline = time.monotonic() + float(timeout_s)
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            return {
                "available": False,
                "busy": True,
                "holding_state": {},
                "message": "skill state service timeout",
            }
        response = future.result()
        holding: dict[str, Any] = {}
        raw = str(getattr(response, "holding_state_json", "") or "")
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    holding = parsed
            except json.JSONDecodeError:
                holding = {}
        return {
            "available": bool(getattr(response, "available", False)),
            "busy": bool(getattr(response, "busy", False)),
            "active_skill": str(getattr(response, "active_skill", "") or ""),
            "holding_state": holding,
            "state": str(holding.get("state", "UNKNOWN") or "UNKNOWN").upper(),
            "scene_version": int(getattr(response, "scene_version", 0) or 0),
            "reset_generation": int(getattr(response, "reset_generation", 0) or 0),
            "message": str(getattr(response, "message", "") or ""),
        }

    def robot_stationary(
        self,
        *,
        window_s: float = 0.2,
        tolerance_rad: float = 0.01,
        max_velocity_rad_s: float = 0.05,
    ) -> dict[str, Any]:
        with self._joint_lock:
            first = list(self.latest_joint_positions)
        if not first:
            return {"stationary": False, "reason": "no_joint_state", "max_delta_rad": None}
        time.sleep(float(window_s))
        with self._joint_lock:
            second = list(self.latest_joint_positions)
            velocity = float(self.latest_joint_velocity_max)
        if not second or len(second) != len(first):
            return {"stationary": False, "reason": "joint_state_unavailable", "max_delta_rad": None}
        max_delta = max(abs(a - b) for a, b in zip(first, second, strict=False))
        stationary = bool(max_delta <= tolerance_rad and velocity <= max_velocity_rad_s)
        return {
            "stationary": stationary,
            "max_delta_rad": round(max_delta, 6),
            "max_velocity_rad_s": round(velocity, 6),
            "window_s": float(window_s),
            "tolerance_rad": float(tolerance_rad),
            "max_velocity_limit_rad_s": float(max_velocity_rad_s),
        }

    def executive_idle(self, timeout_s: float = 5.0) -> dict[str, Any]:
        snapshot = self.call_snapshot("", timeout_s=timeout_s)
        if not snapshot.get("available"):
            return {
                "idle": True,
                "available": False,
                "reason": snapshot.get("message", ""),
            }
        tree_status = str(snapshot.get("tree_status", "")).upper()
        idle = tree_status in ("", "IDLE", "SUCCESS", "FAILURE", "INVALID")
        return {"idle": idle, "available": True, "tree_status": tree_status}

    def call_snapshot(self, task_id: str = "", timeout_s: float = 5.0) -> dict[str, Any]:
        from embodied_interfaces.srv import GetBehaviorTreeSnapshot

        if self.snapshot_client is None:
            return {"available": False, "message": "snapshot client not created"}
        if not self.snapshot_client.wait_for_service(timeout_sec=min(3.0, timeout_s)):
            return {"available": False, "message": "snapshot service unavailable"}
        request = GetBehaviorTreeSnapshot.Request()
        request.task_id = str(task_id or "")
        future = self.snapshot_client.call_async(request)
        deadline = time.monotonic() + float(timeout_s)
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            return {"available": False, "message": "snapshot service timeout"}
        response = future.result()
        return {
            "available": bool(response.available),
            "task_id": str(response.task_id),
            "tree_status": str(response.tree_status),
            "snapshot_text": str(response.snapshot_text),
            "snapshot_json": str(response.snapshot_json),
            "context_json": str(response.context_json),
            "trace_id": str(response.trace_id),
            "message": str(response.message),
            "available_now": True,
        }

    def call_sim_fault(
        self,
        *,
        fault_type: str,
        object_id: str = "",
        position_m: list[float] | None = None,
        orientation_xyzw: list[float] | None = None,
        linear_velocity_m_s: list[float] | None = None,
        angular_velocity_rad_s: list[float] | None = None,
        duration_s: float = 0.0,
        reason: str = "",
        timeout_s: float = 6.0,
    ) -> dict[str, Any]:
        from embodied_interfaces.srv import InjectSimFault

        if self.fault_client is None:
            return {"success": False, "message": "evaluation fault client not created"}
        if not self.fault_client.wait_for_service(timeout_sec=timeout_s):
            return {"success": False, "message": "evaluation fault service unavailable"}
        request = InjectSimFault.Request()
        request.fault_type = fault_type
        request.object_id = object_id
        request.position_m = [float(value) for value in (position_m or [])]
        request.orientation_xyzw = [float(value) for value in (orientation_xyzw or [])]
        request.linear_velocity_m_s = [float(value) for value in (linear_velocity_m_s or [])]
        request.angular_velocity_rad_s = [float(value) for value in (angular_velocity_rad_s or [])]
        request.duration_s = float(duration_s)
        request.reason = reason or "system benchmark evaluation fault"
        future = self.fault_client.call_async(request)
        deadline = time.monotonic() + float(timeout_s)
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            return {"success": False, "message": "evaluation fault service timeout"}
        response = future.result()
        return {
            "success": bool(response.success),
            "message": str(response.message),
            "reset_generation": int(response.reset_generation),
            "sim_time_s": float(response.sim_time_s),
        }

    def lookup_tf(self, target_frame: str, source_frame: str = "world") -> dict[str, Any] | None:
        if self.tf_buffer is None:
            return None
        try:
            from rclpy.time import Time

            transform = self.tf_buffer.lookup_transform(target_frame, source_frame, Time())
            t = transform.transform.translation
            q = transform.transform.rotation
            return {
                "translation": [float(t.x), float(t.y), float(t.z)],
                "rotation_xyzw": [float(q.x), float(q.y), float(q.z), float(q.w)],
            }
        except Exception:  # noqa: BLE001
            return None

    def runtime_boundary(self) -> dict[str, Any]:
        services = sorted(
            name
            for name, _types in self.node.get_service_names_and_types()
            if "/sim_eval" in name or "/eval/" in name
        )
        topics = sorted(
            name
            for name, _types in self.node.get_topic_names_and_types()
            if "/sim_eval" in name or "/eval/" in name
        )
        autonomous_nodes = (
            "sim_node",
            "safety_monitor_node",
            "perception_node",
            "scene_node",
            "motion_service_node",
            "skill_server_node",
            "task_planner_node",
            "executive_node",
            "system_readiness_node",
        )
        privileged_clients: dict[str, list[str]] = {}
        for node_name in autonomous_nodes:
            try:
                clients = self.node.get_client_names_and_types_by_node(node_name, "/")
            except Exception:  # noqa: BLE001
                continue
            found = sorted(
                name for name, _types in clients if "/sim_eval" in name or "/eval/" in name
            )
            if found:
                privileged_clients[node_name] = found
        return {
            "privileged_services_present": services,
            "privileged_topics_present": topics,
            "autonomous_nodes_checked": list(autonomous_nodes),
            "autonomous_privileged_clients": privileged_clients,
        }

    def close(self) -> None:
        self._spin_stop.set()
        try:
            self.executor.shutdown(timeout_sec=1.0)
        except Exception:  # noqa: BLE001
            pass
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=1.5)
        if self.gt_client is not None:
            try:
                self.gt_client.destroy()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        # Keep the rclpy context alive for the process lifetime so multiple
        # bounded episodes can run in one invocation without repeated
        # init/shutdown DDS discovery churn; nodes are fully destroyed above.
        self.initialized_rclpy = False


class _GroundTruthTraceSampler:
    def __init__(self, client: RosSystemClient, period_s: float = 0.25) -> None:
        self.client = client
        self.period_s = float(period_s)
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                snapshot = self.client.snapshot(timeout_s=2.0)
                if snapshot.get("success"):
                    self.samples.append(snapshot)
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(self.period_s)

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._loop, name="system_benchmark_trace_sampler", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)


class SystemLaunchProcess:
    def __init__(
        self,
        *,
        episode: dict[str, Any],
        run_dir: Path,
        ros_domain_id: int,
        log_overrides: dict[str, Any] | None = None,
    ) -> None:
        self.episode = episode
        self.run_dir = run_dir
        self.log_dir = run_dir / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.ros_domain_id = int(ros_domain_id)
        self.system_process: subprocess.Popen[str] | None = None
        self.system_log: Path = self.log_dir / "system_launch.log"
        self._system_handle: Any = None
        self.proxy_processes: list[dict[str, Any]] = []
        self.log_overrides = dict(log_overrides or {})

    def _spawn_proxy(
        self,
        name: str,
        command: str,
        *,
        subprocess_env: dict[str, str] | None = None,
    ) -> None:
        log_path = self.log_dir / f"{name}.log"
        handle = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            [
                "bash",
                "-lc",
                "source scripts/env.sh && "
                f"export ROS_DOMAIN_ID={self.ros_domain_id} && exec {command}",
            ],
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            env=subprocess_env,
        )
        self.proxy_processes.append(
            {
                "name": name,
                "process": process,
                "log_handle": handle,
                "log_path": log_path,
                "command": command,
            }
        )

    def build_launch_arguments(
        self,
        *,
        eval_mode: bool,
        auxiliary_cpus: str | None = None,
        safety_core_placement: str = "auto",
        runtime_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        profile = dict(runtime_profile or load_runtime_profile())
        llm = _planning_llm_settings()
        scenario = str(self.episode["scenario"])
        seed = int(self.episode["seed"])
        configuration = self.episode.get("configuration", {})
        resolved_aux_cpus = (
            _cpu_arg(_resolve_cpu_spec("auto")) if auxiliary_cpus is None else str(auxiliary_cpus)
        )
        return {
            "scenario": scenario,
            "seed": seed,
            "headless": "true",
            "viewer": "false",
            "eval_mode": "true" if eval_mode else "false",
            "rtf": float(profile.get("rtf", 1.0)),
            "camera_rate": float(profile.get("camera_rate_hz", 0.25)),
            "camera_width": int(profile.get("camera_width", 640)),
            "camera_height": int(profile.get("camera_height", 480)),
            "resource_profile": "cpu_only",
            "planner_model": str(configuration.get("planner_model", llm.get("model", ""))),
            "planner_timeout_s": float(profile.get("planner_timeout_s", 300.0)),
            "planner_keep_alive": str(profile.get("planner_keep_alive", "10m")),
            "planner_num_thread": int(llm.get("num_thread", 6)),
            "perception_timeout": float(profile.get("perception_timeout_s", 420.0)),
            "scene_timeout": float(profile.get("scene_timeout_s", 420.0)),
            "observation_wait_timeout": float(profile.get("observation_wait_timeout_s", 60.0)),
            "action_result_timeout_margin_s": float(
                profile.get("action_result_timeout_margin_s", 10.0)
            ),
            "enable_trace": "true",
            "executive_tick_period_s": float(profile.get("executive_tick_period_s", 0.02)),
            "auxiliary_nice": int(profile.get("auxiliary_nice", 10)),
            "auxiliary_cpus": resolved_aux_cpus,
            "safety_core_placement": str(safety_core_placement or "auto"),
            "rviz": "false",
        }

    def start(
        self,
        *,
        eval_mode: bool,
        injection_metadata_path: Path,
        attempt_id: str,
        auxiliary_cpus: str | None = None,
        safety_core_placement: str = "auto",
        runtime_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        scenario = str(self.episode["scenario"])
        seed = int(self.episode["seed"])
        configuration = self.episode.get("configuration", {})
        fault = (self.episode.get("experimental_conditions") or {}).get("fault_injection")
        protocol = fault.get("protocol", {}) if isinstance(fault, dict) else {}
        profile = dict(runtime_profile or load_runtime_profile())
        launch_args = self.build_launch_arguments(
            eval_mode=eval_mode,
            auxiliary_cpus=auxiliary_cpus,
            safety_core_placement=safety_core_placement,
            runtime_profile=profile,
        )
        subprocess_env = _runtime_subprocess_env(profile)
        _ = (scenario, seed, configuration)
        proxy_commands: list[tuple[str, str]] = []
        if isinstance(protocol.get("perception_proxy"), dict):
            cfg = protocol["perception_proxy"]
            proxy_commands.append(
                (
                    "perception_fault_proxy",
                    "python3 -m embodied_eval.fault_injection --mode perception "
                    "--proxy-name /fault_eval/perception/detect --target-name /perception/detect "
                    f"--trigger-at {int(cfg.get('trigger_at', 1))} "
                    f"--trigger-count {int(cfg.get('trigger_count', 1))} "
                    f"--record-path {injection_metadata_path} --episode-id {attempt_id} "
                    f"--injection-type {fault.get('injection_type', 'temporary_perception_failure')}",
                )
            )
            launch_args["scene_detect_action"] = "/fault_eval/perception/detect"
        if isinstance(protocol.get("planner_proxy"), dict):
            cfg = protocol["planner_proxy"]
            proxy_commands.append(
                (
                    "planner_fault_proxy",
                    "python3 -m embodied_eval.fault_injection --mode planner "
                    "--proxy-name /planner/plan_task --target-name /planner/real_plan_task "
                    f"--trigger-at {int(cfg.get('trigger_at', 1))} "
                    f"--trigger-count {int(cfg.get('trigger_count', 1))} "
                    f"--mode-filter {cfg.get('mode_filter', 'PLAN')} "
                    f"--corruption-kind {cfg.get('corruption_kind', 'unknown_object_id')} "
                    f"--record-path {injection_metadata_path} --episode-id {attempt_id} "
                    f"--injection-type {fault.get('injection_type', 'invalid_llm_plan')}",
                )
            )
            launch_args["planner_node_action_name"] = "/planner/real_plan_task"
        if isinstance(protocol.get("scene_proxy"), dict):
            cfg = protocol["scene_proxy"]
            obstacle_args = ""
            if cfg.get("mutation") == "obstacle":
                position = cfg.get("obstacle_position_m") or [0.5, 0.0, 0.31]
                size = cfg.get("obstacle_size_m") or [0.12, 0.12, 0.10]
                obstacle_args = (
                    " --obstacle-position "
                    + ",".join(f"{float(value):.5f}" for value in position)
                    + " --obstacle-size "
                    + ",".join(f"{float(value):.5f}" for value in size)
                )
            proxy_commands.append(
                (
                    "scene_graph_fault_proxy",
                    "python3 -m embodied_eval.fault_injection --mode scene "
                    "--proxy-name /scene/get_graph --target-name /scene/real_get_graph "
                    f"--trigger-at {int(cfg.get('trigger_at', 2))} "
                    f"--trigger-count {int(cfg.get('trigger_count', 1))} "
                    f"--scene-mutation {cfg.get('mutation', 'stale')}{obstacle_args} "
                    f"--record-path {injection_metadata_path} --episode-id {attempt_id} "
                    f"--injection-type {fault.get('injection_type', 'stale_scene')}",
                )
            )
            launch_args["scene_get_graph_service"] = "/scene/real_get_graph"
        if isinstance(protocol.get("plan_fault"), str) and protocol["plan_fault"]:
            # Plan-boundary physical faults are deferred to the dedicated
            # qualification harness until a unified plan-boundary hook exists;
            # fail honestly rather than silently executing without the fault.
            raise RuntimeError(
                f"fault protocol plan_fault={protocol['plan_fault']!r} is not supported by the "
                "unified-launch runner backend"
            )
        for name, command in proxy_commands:
            self._spawn_proxy(name, command, subprocess_env=subprocess_env)
        if proxy_commands:
            time.sleep(0.6)
        arg_text = " ".join(
            f"{key}:={shlex_quote(str(value).lower() if isinstance(value, bool) else str(value))}"
            for key, value in launch_args.items()
        )
        command = f"ros2 launch embodied_bringup system.launch.py {arg_text}"
        self._system_handle = self.system_log.open("w", encoding="utf-8")
        self.system_process = subprocess.Popen(
            [
                "bash",
                "-lc",
                "source scripts/env.sh && "
                f"export ROS_DOMAIN_ID={self.ros_domain_id} && exec {command}",
            ],
            cwd=str(ROOT),
            stdout=self._system_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            env=subprocess_env,
        )
        return {
            "launch_command": command,
            "launch_arguments": launch_args,
            "system_pid": self.system_process.pid,
            "proxy_commands": [item[1] for item in proxy_commands],
            "runtime_profile": profile,
            "thread_env": dict(profile.get("thread_env") or {}),
            "log_overrides": self.log_overrides,
        }

    def pids(self) -> list[int]:
        pids = []
        if self.system_process is not None:
            pids.append(self.system_process.pid)
        for proxy in self.proxy_processes:
            if proxy["process"].poll() is None:
                pids.append(proxy["process"].pid)
        return [pid for pid in pids if pid]

    @staticmethod
    def _tail(path: Path, chars: int = 2000) -> str:
        try:
            return path.read_text(encoding="utf-8")[-chars:]
        except OSError:
            return ""

    def live_logs(self) -> dict[str, Any]:
        logs: dict[str, Any] = {}
        if self.system_process is not None:
            logs["system_launch"] = {
                "path": str(self.system_log),
                "returncode": self.system_process.poll(),
                "tail": self._tail(self.system_log),
            }
        for proxy in self.proxy_processes:
            logs[str(proxy["name"])] = {
                "path": str(proxy["log_path"]),
                "returncode": proxy["process"].poll(),
                "tail": self._tail(proxy["log_path"], 1000),
            }
        return logs

    def stop(self) -> dict[str, Any]:
        records = []
        if self.system_process is not None:
            records.append(
                {
                    "name": "system_launch",
                    "process": self.system_process,
                    "log_handle": self._system_handle,
                }
            )
        for proxy in self.proxy_processes:
            records.append(
                {
                    "name": proxy["name"],
                    "process": proxy["process"],
                    "log_handle": proxy["log_handle"],
                }
            )
        for record in reversed(records):
            process = record["process"]
            if process.poll() is None:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGINT)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 8.0
        for record in records:
            process = record["process"]
            if process.poll() is None:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
        for record in records:
            process = record["process"]
            if process.poll() is None:
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=2.0)
                    except Exception:  # noqa: BLE001
                        pass
            try:
                record["log_handle"].close()
            except Exception:  # noqa: BLE001
                pass
        return {"returncodes": {record["name"]: record["process"].returncode for record in records}}


def _find_gt_object(gt: dict[str, Any], *, category: str, color: str) -> dict[str, Any] | None:
    for item in gt.get("objects", []) or []:
        if (
            str(item.get("category", "")).lower() == category.lower()
            and str(item.get("color", "")).lower() == color.lower()
        ):
            return item
    return None


def _camera_position() -> list[float]:
    try:
        import yaml

        data = yaml.safe_load((ROOT / "config/cameras.yaml").read_text(encoding="utf-8"))
        return [float(value) for value in data["cameras"]["external_rgbd"]["position_m"]]
    except Exception:  # noqa: BLE001
        return [1.15, -0.48, 0.88]


def _clamp_xy(position: list[float], *, margin: float = 0.08) -> list[float]:
    return [
        max(0.12, min(0.78, float(position[0]))),
        max(0.01, min(0.86, float(position[1]))),
        float(position[2]),
    ]


def _read_text_tail(path: Path, max_chars: int = 200000) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-int(max_chars) :]


def _extract_host_stall_evidence(log_text: str) -> dict[str, Any]:
    import re

    gaps = [float(match) for match in re.findall(r"scheduling gap observed: ([0-9.]+) s", log_text)]
    slow_phases: list[dict[str, Any]] = []
    for phase, value in re.findall(r"slow ROS/sim phase ([A-Za-z0-9_]+): ([0-9.]+) s", log_text):
        slow_phases.append({"phase": phase, "elapsed_s": round(float(value), 3)})
    max_gap = max(gaps) if gaps else 0.0
    max_slow = max((item["elapsed_s"] for item in slow_phases), default=0.0)
    stale_markers = (
        "joint_state_stale",
        "clock_stall",
        "clock_stale",
        "joint state age",
        "clock age",
    )
    lowered = log_text.lower()
    stale_marker_present = any(marker in lowered for marker in stale_markers)
    host_stall_detected = bool(max_gap >= 0.5 or max_slow >= 0.5 or stale_marker_present)
    return {
        "host_stall_detected": host_stall_detected,
        "max_scheduling_gap_s": max_gap,
        "scheduling_gap_count": len(gaps),
        "scheduling_gaps_s": gaps[:50],
        "max_slow_phase_s": max_slow,
        "slow_phase_events": slow_phases[:100],
        "stale_marker_present": stale_marker_present,
    }


def _classify_readiness_failure(
    exc: ReadinessFailure,
    launch_process: SystemLaunchProcess | None,
    log_text: str,
    client: RosSystemClient | None = None,
    scheduler_summary: dict[str, Any] | None = None,
) -> tuple[str, list[str], dict[str, Any]]:
    stall = _extract_host_stall_evidence(log_text)
    if scheduler_summary:
        stall["scheduler_monitor"] = scheduler_summary
        if bool(scheduler_summary.get("global_stall_detected")):
            stall["host_stall_detected"] = True
        if float(scheduler_summary.get("max_gap_s", 0.0) or 0.0) > float(
            stall.get("max_scheduling_gap_s", 0.0) or 0.0
        ):
            stall["max_scheduling_gap_s"] = float(scheduler_summary["max_gap_s"])
    status = exc.status if isinstance(exc.status, dict) else {}
    safety_active = list(status.get("safety_active_faults") or [])
    monitor_active = list(status.get("monitor_active_faults") or [])
    safety_message = str(status.get("safety_message", "") or "")
    monitor_message = str(status.get("monitor_message", "") or "")
    if client is not None:
        if not safety_active:
            safety_active = list(
                getattr(getattr(client, "latest_safety", None), "active_faults", []) or []
            )
        if not monitor_active:
            monitor_active = list(
                getattr(getattr(client, "latest_monitor", None), "active_faults", []) or []
            )
        if not safety_message:
            safety_message = str(
                getattr(getattr(client, "latest_safety", None), "message", "") or ""
            )
        if not monitor_message:
            monitor_message = str(
                getattr(getattr(client, "latest_monitor", None), "message", "") or ""
            )
    combined_faults = safety_active + monitor_active
    stale_latch = any(
        token in " ".join(combined_faults + [safety_message, monitor_message]).lower()
        for token in ("joint_state_stale", "clock_stall", "clock_stale", "stale")
    )
    if exc.category == "SAFETY_LATCHED":
        if stall["host_stall_detected"] or stale_latch:
            return "HOST_SCHEDULING_STALL", ["SAFETY_LATCHED"], stall
        return "SAFETY_LATCHED", [], stall
    proc = getattr(launch_process, "system_process", None) if launch_process is not None else None
    if proc is not None and proc.poll() is not None:
        return "CODE_FAILURE", [], stall
    if exc.category in ("READINESS_TIMEOUT", "STARTUP_RACE"):
        if stall["host_stall_detected"]:
            return "READINESS_TIMEOUT", ["HOST_SCHEDULING_STALL"], stall
        return exc.category, [], stall
    return exc.category, [], stall


def _classify_generic_failure(
    exc: Exception,
    launch_process: SystemLaunchProcess | None,
    log_text: str,
    scheduler_summary: dict[str, Any] | None = None,
) -> tuple[str, list[str], dict[str, Any]]:
    stall = _extract_host_stall_evidence(log_text)
    if scheduler_summary:
        stall["scheduler_monitor"] = scheduler_summary
        if bool(scheduler_summary.get("global_stall_detected")):
            stall["host_stall_detected"] = True
        if float(scheduler_summary.get("max_gap_s", 0.0) or 0.0) > float(
            stall.get("max_scheduling_gap_s", 0.0) or 0.0
        ):
            stall["max_scheduling_gap_s"] = float(scheduler_summary["max_gap_s"])
    proc = getattr(launch_process, "system_process", None) if launch_process is not None else None
    if proc is not None and proc.poll() not in (None, 0):
        return "CODE_FAILURE", [], stall
    message = str(exc).lower()
    if "launch exited early" in message or "configuration" in message or "traceback" in message:
        return "CODE_FAILURE", [], stall
    if stall["host_stall_detected"]:
        return "HOST_SCHEDULING_STALL", ["HOST_SCHEDULING_STALL"], stall
    return "OTHER", [], stall


def _classify_episode_failure(
    *,
    result_payload: dict[str, Any],
    final_safety: dict[str, Any],
    stall_evidence: dict[str, Any],
) -> tuple[str, list[str]]:
    status = str(result_payload.get("status", "") or "").upper()
    error_code = str(result_payload.get("error_code", "") or "").upper()
    message = str(result_payload.get("message", "") or "")
    safety_text = " ".join(
        [
            str(final_safety.get("message", "") or ""),
            str(final_safety.get("monitor_message", "") or ""),
            " ".join(str(item) for item in final_safety.get("active_faults", []) or []),
            " ".join(str(item) for item in final_safety.get("monitor_active_faults", []) or []),
            message,
        ]
    ).lower()
    safety_latched = bool(
        status == "ESTOPPED"
        or error_code in ("ESTOPPED", "SAFETY_NOT_NOMINAL")
        or final_safety.get("estop_engaged")
        or final_safety.get("monitor_estop_engaged")
        or "safety" in status.lower()
    )
    stale_marker = any(
        token in safety_text
        for token in (
            "stale",
            "clock_stall",
            "clock has not advanced",
            "monitor_estop",
            "safety monitor",
        )
    )
    if safety_latched:
        if bool(stall_evidence.get("host_stall_detected")) or stale_marker:
            return "HOST_SCHEDULING_STALL", ["SAFETY_LATCHED"]
        return "SAFETY_LATCHED", []
    if status in ("ERROR", "") and (
        error_code in ("CLI_NO_RESULT", "CLI_RESULT_UNREADABLE", "CLI_WAIT_TIMEOUT")
    ):
        return "CODE_FAILURE", []
    if bool(stall_evidence.get("host_stall_detected")):
        return "OTHER", ["HOST_SCHEDULING_STALL"]
    return "OTHER", []


_PRE_SUBMISSION_INFRA_ERROR_CODES = frozenset(
    {
        "SYSTEM_NOT_READY",
        "CLI_ERROR",
        "CLI_INTERRUPTED",
        "CLI_NO_RESULT",
        "CLI_RESULT_UNREADABLE",
        "GOAL_NOT_ACCEPTED",
        "GOAL_REJECTED",
    }
)


def _pre_submission_infrastructure_failure(result_payload: dict[str, Any]) -> bool:
    if not isinstance(result_payload, dict):
        return False
    if _instruction_was_submitted(result_payload):
        return False
    error_code = str(result_payload.get("error_code", "") or "").upper()
    return error_code in _PRE_SUBMISSION_INFRA_ERROR_CODES


def _fault_probe_invoked(episode: dict[str, Any], records: Any) -> tuple[bool, bool]:
    conditions = episode.get("experimental_conditions") or {}
    fault = conditions.get("fault_injection") if isinstance(conditions, dict) else None
    configured = isinstance(fault, dict)
    items = (
        [item for item in records if isinstance(item, dict)] if isinstance(records, list) else []
    )
    if configured:
        expected_type = str(fault.get("injection_type", "") or "")
        invoked = any(
            bool(item.get("injected", True))
            and str(item.get("event", "") or "") != "outcome"
            and (not expected_type or str(item.get("injection_type", "") or "") == expected_type)
            for item in items
        )
        return True, bool(invoked)
    invoked = any(
        bool(item.get("injected", True)) and str(item.get("event", "") or "") != "outcome"
        for item in items
    )
    return False, bool(invoked or records)


def _instruction_was_submitted(result_payload: dict[str, Any]) -> bool:
    """Distinguish CLI pre-submission failures from executive goal submission."""

    if not isinstance(result_payload, dict):
        return False
    error_code = str(result_payload.get("error_code", "") or "").upper()
    task_id = str(result_payload.get("task_id", "") or "")
    trace_id = str(result_payload.get("trace_id", "") or "")
    if (
        error_code
        in (
            "SYSTEM_NOT_READY",
            "CLI_ERROR",
            "CLI_INTERRUPTED",
            "GOAL_NOT_ACCEPTED",
            "GOAL_REJECTED",
        )
        and not task_id
        and not trace_id
    ):
        return False
    return bool(result_payload.get("status"))


_INFRASTRUCTURE_CATEGORIES = frozenset(
    {
        "HOST_SCHEDULING_STALL",
        "READINESS_TIMEOUT",
        "STARTUP_RACE",
        "FAULT_PROBE_NOT_INVOKED",
    }
)


def _exception_outcome_category(
    category: str,
    secondary: list[str],
    stall_evidence: dict[str, Any] | None,
    *,
    preflight_failure: bool = False,
) -> str:
    """Classify generic episode exceptions as infrastructure vs task failure."""

    stall = stall_evidence if isinstance(stall_evidence, dict) else {}
    if (
        preflight_failure
        or str(category) in _INFRASTRUCTURE_CATEGORIES
        or any(str(item) in _INFRASTRUCTURE_CATEGORIES for item in secondary)
        or bool(stall.get("host_stall_detected"))
    ):
        return "infrastructure_interruption"
    return "task_failure"


def _new_attempt_run_dir(run_root: Path, episode_id: str, attempt: int) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    unique = uuid.uuid4().hex[:8]
    path = run_root / "attempt_runs" / episode_id / f"attempt_{attempt:02d}_{stamp}_{unique}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "logs").mkdir(exist_ok=True)
    return path


def execute_episode(
    *,
    manifest: dict[str, Any],
    episode: dict[str, Any],
    run_root: Path,
    attempt: int,
    ros_domain_id: int = 86,
    startup_timeout_s: float = 180.0,
    qualification_mode: bool = False,
    auxiliary_cpus: str = "auto",
    ollama_cpus: str = "auto",
    ollama_nice: int = 10,
    allow_startup_operator_reset: bool = False,
    preflight_canary_s: float = 5.0,
    safety_core_placement: str = "auto",
) -> dict[str, Any]:
    started = time.monotonic()
    episode_id = str(episode["episode_id"])
    run_dir = _new_attempt_run_dir(run_root, episode_id, attempt)
    attempt_uid = f"{episode_id}__a{attempt:02d}__{run_dir.name.rsplit('_', 1)[-1]}"
    injection_metadata_path = run_dir / "injection_metadata.jsonl"
    configuration = (
        episode.get("configuration", {}) if isinstance(episode.get("configuration"), dict) else {}
    )
    runtime_profile = load_runtime_profile()
    planning_llm = _planning_llm_settings()
    if "eval_mode" in configuration:
        eval_mode = bool(configuration.get("eval_mode"))
    elif "eval_mode_for_independent_evaluation" in configuration:
        eval_mode = bool(configuration.get("eval_mode_for_independent_evaluation"))
    else:
        eval_mode = True
    evidence_mode = str(
        configuration.get(
            "independent_evaluation_mode",
            "evaluator_ground_truth" if eval_mode else "public_scene_graph_fresh_observation",
        )
    )
    record: dict[str, Any] = {
        "validation_kind": "system_benchmark_episode_v1",
        "manifest_id": manifest.get("manifest_id"),
        "manifest_hash": manifest.get("manifest_hash"),
        "required_software_hash": manifest.get("required_software_hash"),
        "required_config_hash": manifest.get("required_config_hash"),
        "required_software_version": manifest.get("required_software_version"),
        "software_version": manifest.get("software_version"),
        "episode_id": episode_id,
        "suite": episode.get("suite"),
        "profile": episode.get("profile"),
        "family": episode.get("family"),
        "split": episode.get("split"),
        "seed": episode.get("seed"),
        "scenario": episode.get("scenario"),
        "instruction": episode.get("instruction"),
        "case_kind": episode.get("case_kind"),
        "attempt": int(attempt),
        "attempt_uid": attempt_uid,
        "run_dir": str(run_dir),
        "timestamp_utc": _utc_now(),
        "status": "running",
        "episode_outcome": None,
        "task_success": False,
        "independent_task_success": False,
        "expected_outcome_satisfied": None,
        "evaluation_ground_truth_enabled": eval_mode,
        "eval_mode": eval_mode,
        "evidence_mode": evidence_mode,
        "autonomous_packages_eval_mode": False,
        "planner_mode": "real_local_ollama_qwen2.5_1.5b_instruct",
        "resource_profile": str(configuration.get("resource_profile", "cpu_only")),
        "preflight": {},
        "harness_overrides": {
            "runtime_profile": "config/benchmark_runtime.yaml",
            "camera_rate_hz": float(runtime_profile.get("camera_rate_hz", 0.25)),
            "camera_resolution": [
                int(runtime_profile.get("camera_width", 640)),
                int(runtime_profile.get("camera_height", 480)),
            ],
            "rtf": float(runtime_profile.get("rtf", 1.0)),
            "eval_mode": eval_mode,
            "evidence_mode": evidence_mode,
            "planner_timeout_s": float(runtime_profile.get("planner_timeout_s", 300.0)),
            "planner_keep_alive": str(runtime_profile.get("planner_keep_alive", "10m")),
            "planner_num_thread": int(planning_llm.get("num_thread", 6)),
            "perception_timeout_s": float(runtime_profile.get("perception_timeout_s", 420.0)),
            "scene_timeout_s": float(runtime_profile.get("scene_timeout_s", 420.0)),
            "observation_wait_timeout_s": float(
                runtime_profile.get("observation_wait_timeout_s", 60.0)
            ),
            "action_result_timeout_margin_s": float(
                runtime_profile.get("action_result_timeout_margin_s", 10.0)
            ),
            "auxiliary_nice": int(runtime_profile.get("auxiliary_nice", 10)),
            "thread_env": dict(runtime_profile.get("thread_env") or {}),
            "cpu_only": True,
            "model_unload_after_episode": True,
            "operator_resets_performed_by_runner": False,
            "operator_startup_reset_policy": (
                "qualification_only_bounded_startup_host_pause_before_instruction"
                if qualification_mode and allow_startup_operator_reset
                else "disabled"
            ),
        },
        "operator_resets": [],
        "startup_safety_latches": [],
        "failure_category": None,
        "secondary_failure_categories": [],
        "outcome_category": None,
        "fault_injection": [],
        "failures": [],
        "cli_invoked": False,
        "instruction_submitted": False,
    }
    launch_process: SystemLaunchProcess | None = None
    client: RosSystemClient | None = None
    trace_sampler: _GroundTruthTraceSampler | None = None
    resource_sampler: _ResourceSampler | None = None
    scheduler_monitor: _HostSchedulerMonitor | None = None
    scheduler_summary: dict[str, Any] | None = None
    cli_process: subprocess.Popen[str] | None = None
    harness_affinity: dict[str, Any] | None = None

    def _scheduler_stop() -> dict[str, Any] | None:
        nonlocal scheduler_summary, scheduler_monitor
        if scheduler_summary is None and scheduler_monitor is not None:
            scheduler_summary = scheduler_monitor.stop()
        return scheduler_summary

    try:
        host = _host_preflight(canary_s=float(preflight_canary_s))
        record["preflight"]["host"] = host
        memory = host.get("mem_available_mib")
        record["preflight"]["memory_available_mib"] = memory
        record["preflight"]["blocking_reasons"] = list(host.get("blocking_reasons", []))
        record["preflight"]["warnings"] = list(host.get("warnings", []))
        record["preflight"]["thermal"] = host.get("thermal", _thermal_status())
        if not host.get("ok", True):
            category = (
                "HOST_SCHEDULING_STALL"
                if any(
                    "scheduling_stall" in reason or "runqueue" in reason or "load" in reason
                    for reason in host.get("blocking_reasons", [])
                )
                else "OTHER"
            )
            raise PreflightFailure(
                category,
                "host preflight blocked before launch: "
                + "; ".join(host.get("blocking_reasons", [])),
                preflight=host,
            )
        aux_list = _resolve_cpu_spec(auxiliary_cpus)
        safety_text = str(safety_core_placement).strip().lower()
        available_cpus_now = _available_cpus()
        safety_cpu_selected: int | None = None
        if safety_text == "auto":
            safety_cpu_selected = available_cpus_now[0]
        elif safety_text not in ("disabled", "off", "false", "none", ""):
            try:
                safety_cpu_selected = int(safety_text)
            except ValueError:
                safety_cpu_selected = None
        if safety_cpu_selected is not None and aux_list:
            aux_list = [cpu for cpu in aux_list if cpu != safety_cpu_selected]
        aux_arg = _cpu_arg(aux_list) if aux_list else "off"
        ollama_list = _resolve_cpu_spec(ollama_cpus)
        record["preflight"]["runtime_tuning"] = {
            "runtime_profile": "config/benchmark_runtime.yaml",
            "camera_rate_hz": float(runtime_profile.get("camera_rate_hz", 0.25)),
            "camera_resolution": [
                int(runtime_profile.get("camera_width", 640)),
                int(runtime_profile.get("camera_height", 480)),
            ],
            "rtf": float(runtime_profile.get("rtf", 1.0)),
            "planner_timeout_s": float(runtime_profile.get("planner_timeout_s", 300.0)),
            "planner_keep_alive": str(runtime_profile.get("planner_keep_alive", "10m")),
            "planner_num_thread": int(planning_llm.get("num_thread", 6)),
            "planner_num_thread_source": "committed config/planning.yaml",
            "perception_timeout_s": float(runtime_profile.get("perception_timeout_s", 420.0)),
            "scene_timeout_s": float(runtime_profile.get("scene_timeout_s", 420.0)),
            "observation_wait_timeout_s": float(
                runtime_profile.get("observation_wait_timeout_s", 60.0)
            ),
            "action_result_timeout_margin_s": float(
                runtime_profile.get("action_result_timeout_margin_s", 10.0)
            ),
            "executive_tick_period_s": float(runtime_profile.get("executive_tick_period_s", 0.02)),
            "auxiliary_nice": int(runtime_profile.get("auxiliary_nice", 10)),
            "auxiliary_cpus": aux_arg,
            "safety_core_placement": str(safety_core_placement),
            "ollama_cpus": _cpu_arg(ollama_list) if ollama_list else "off",
            "ollama_nice": int(ollama_nice),
            "thread_env": dict(runtime_profile.get("thread_env") or {}),
        }
        record["harness_overrides"]["auxiliary_cpus"] = aux_arg
        record["harness_overrides"]["safety_core_placement"] = str(safety_core_placement)
        record["harness_overrides"]["ollama_cpus"] = _cpu_arg(ollama_list) if ollama_list else "off"
        record["harness_overrides"]["ollama_nice"] = int(ollama_nice)
        uses_real_planner = not bool(configuration.get("non_executing_symbolic_boundary"))
        if uses_real_planner and (ollama_list or int(ollama_nice) > 0):
            placement = _apply_ollama_placement(ollama_list, int(ollama_nice))
            record["preflight"]["ollama_placement"] = placement
        if uses_real_planner:
            ollama = _ollama_status()
            record["preflight"]["ollama"] = ollama
            if not ollama.get("ok"):
                raise RuntimeError(
                    f"selected local Ollama model unavailable/digest mismatch: {ollama}"
                )
            warm = _warm_ollama_model(
                keep_alive=str(runtime_profile.get("planner_keep_alive", "10m")),
                num_thread=int(planning_llm.get("num_thread", 6)),
                num_ctx=int(planning_llm.get("num_ctx", 4096)),
            )
            record["preflight"]["ollama_warmup"] = warm
            if not warm.get("ok"):
                raise RuntimeError(f"selected local Ollama model warmup failed: {warm}")
            record["preflight"]["ollama_loaded_models_after_warmup"] = _ollama_loaded_models()
            # Re-apply after model load so any newly spawned runner threads inherit
            # affinity/nice explicitly rather than relying on parent inheritance.
            if ollama_list or int(ollama_nice) > 0:
                record["preflight"]["ollama_placement_after_warmup"] = _apply_ollama_placement(
                    ollama_list, int(ollama_nice)
                )
        if configuration.get("execute_robot_motion") is False:
            raise RuntimeError(
                "non-executing ablation/symbolic episode encountered in live runner; "
                "execute via dedicated symbolic/evaluator boundary tooling"
            )
        safety_core_placement = str(safety_core_placement)
        if safety_core_placement not in ("auto", "disabled", "off", "false", "none"):
            try:
                explicit = int(safety_core_placement)
            except ValueError as exc:
                raise RuntimeError(
                    f"invalid safety_core_placement {safety_core_placement!r}"
                ) from exc
            if explicit not in _available_cpus():
                raise RuntimeError(
                    f"safety_core_placement CPU {explicit} not in allowed CPUs {_available_cpus()}"
                )
        scheduler_monitor = _HostSchedulerMonitor()
        scheduler_monitor.start()
        launch_process = SystemLaunchProcess(
            episode=episode,
            run_dir=run_dir,
            ros_domain_id=int(ros_domain_id),
        )
        launch_info = launch_process.start(
            eval_mode=eval_mode,
            injection_metadata_path=injection_metadata_path,
            attempt_id=attempt_uid,
            auxiliary_cpus=aux_arg,
            safety_core_placement=safety_core_placement,
            runtime_profile=runtime_profile,
        )
        record["launch"] = launch_info
        # Keep the harness/main thread off the reserved safety CPU only after
        # the launch parent has inherited the full CPU set; sim_node and
        # safety_monitor_node require that full mask to select CPU0 themselves.
        harness_affinity = _apply_harness_affinity(aux_list, safety_cpu_selected)
        record["preflight"]["harness_affinity"] = harness_affinity
        record["harness_overrides"]["harness_cpu_affinity"] = (
            _cpu_arg(list(harness_affinity["cpus"])) if harness_affinity.get("enabled") else "off"
        )
        client = RosSystemClient(
            label=attempt_uid,
            ros_domain_id=int(ros_domain_id),
            create_eval_clients=eval_mode,
        )
        startup_reset_helper: Any = None
        if qualification_mode and allow_startup_operator_reset:
            from qualification_startup_reset import QualificationStartupReset

            startup_reset_helper = QualificationStartupReset(client.node)
        readiness_started = time.monotonic()
        max_startup_cycles = 2 if qualification_mode and allow_startup_operator_reset else 1
        readiness: dict[str, Any] | None = None
        last_readiness_exc: ReadinessFailure | None = None
        for startup_cycle in range(max_startup_cycles):
            remaining = max(1.0, float(startup_timeout_s) - (time.monotonic() - readiness_started))
            try:
                readiness = client.wait_ready(
                    remaining,
                    require_ground_truth=eval_mode,
                    launch_process=launch_process,
                )
                break
            except ReadinessFailure as exc:
                last_readiness_exc = exc
                log_text = _read_text_tail(launch_process.system_log)
                category, secondary, stall = _classify_readiness_failure(
                    exc, launch_process, log_text, client, _scheduler_stop()
                )
                latch_details = {
                    "category": exc.category,
                    "message": str(exc),
                    "status": exc.status,
                    "readiness_history": exc.history,
                    "host_stall_evidence": stall,
                }
                record["readiness_failure"] = latch_details
                if (
                    startup_cycle == 0
                    and qualification_mode
                    and allow_startup_operator_reset
                    and startup_reset_helper is not None
                    and exc.category == "SAFETY_LATCHED"
                    and category == "HOST_SCHEDULING_STALL"
                    and not record["instruction_submitted"]
                ):
                    reset_record = startup_reset_helper.attempt(
                        client,
                        reason=(
                            "operator startup recovery after external host-pause monitor latch "
                            "before instruction submission (qualification only)"
                        ),
                    )
                    record["startup_safety_latches"].append(latch_details)
                    record["operator_resets"].append(reset_record)
                    if bool(reset_record.get("safe_to_reset")) and bool(
                        reset_record.get("success")
                    ):
                        record["operator_reset_note"] = (
                            "Explicit operator safety reset used only during startup readiness "
                            "before any instruction submission after a verified external host-pause "
                            "monitor latch; robot stationary, skill idle/empty and executive idle "
                            "were confirmed first. The executive/CLI/readiness probe never resets "
                            "e-stops; no reset is permitted during active instruction/motion."
                        )
                        last_readiness_exc = None
                        # Restart host-gap monitoring for the remainder of the attempt.
                        scheduler_monitor = _HostSchedulerMonitor()
                        scheduler_monitor.start()
                        scheduler_summary = None
                        continue
                record["failure_category"] = category
                record["secondary_failure_categories"] = secondary
                record["host_stall_evidence"] = stall
                raise
        if readiness is None:
            # Should only be reachable if the bounded startup reset loop did not complete.
            exc = last_readiness_exc or ReadinessFailure("READINESS_TIMEOUT", "readiness failed")
            raise exc
        record["readiness"] = readiness
        record["readiness_history"] = readiness.get("readiness_history", [])
        record["runtime_process_audit_ready"] = _stack_process_audit(launch_process)
        record["runtime_boundary"] = client.runtime_boundary()
        boundary = record["runtime_boundary"]
        if boundary.get("privileged_topics_present"):
            raise RuntimeError(
                f"privileged topics present during evaluation run: {boundary['privileged_topics_present']}"
            )
        if boundary.get("autonomous_privileged_clients"):
            raise RuntimeError(
                "autonomous privileged clients present: "
                f"{boundary['autonomous_privileged_clients']}"
            )
        if eval_mode:
            if "/sim_eval/get_ground_truth" not in boundary.get("privileged_services_present", []):
                raise RuntimeError("evaluation ground-truth service missing in eval_mode=true run")
        elif boundary.get("privileged_services_present") or boundary.get(
            "privileged_topics_present"
        ):
            raise RuntimeError(
                "privileged evaluation interfaces present in eval_mode=false run: "
                f"{boundary.get('privileged_services_present')}"
            )
        initial_snapshot: dict[str, Any] | None = None
        if eval_mode:
            initial_snapshot = client.snapshot(timeout_s=6.0)
            if not initial_snapshot.get("success"):
                raise RuntimeError(
                    f"initial ground-truth snapshot unavailable: "
                    f"{initial_snapshot.get('message', '')}"
                )
            record["initial_snapshot"] = initial_snapshot
        # Inject pre-instruction setup faults (evaluation-only; requires eval_mode).
        fault = (episode.get("experimental_conditions") or {}).get("fault_injection")
        protocol = fault.get("protocol", {}) if isinstance(fault, dict) else {}
        if isinstance(protocol, dict) and protocol.get("setup") in (
            "occlude_target",
            "unreachable_target",
        ):
            if not eval_mode or initial_snapshot is None:
                raise RuntimeError(
                    "evaluation setup fault requires eval_mode=true evaluator ground truth"
                )
            setup_kind = str(protocol["setup"])
            target = _find_gt_object(initial_snapshot, category="cube", color="red")
            container = _find_gt_object(initial_snapshot, category="container", color="blue")
            if target is None:
                raise RuntimeError("red cube not found for setup fault")
            target_id = str(target["object_id"])
            base_pos = list(target["pose"]["position_m"])
            orientation = list(target["pose"]["orientation_xyzw"])
            if setup_kind == "unreachable_target":
                new_pos = [0.77, 0.40, base_pos[2]]
            else:
                if container is None:
                    raise RuntimeError("blue container not found for occlusion setup")
                cam = _camera_position()
                cpos = list(container["pose"]["position_m"])
                dx = cpos[0] - cam[0]
                dy = cpos[1] - cam[1]
                norm = max(1e-6, math.hypot(dx, dy))
                new_pos = _clamp_xy(
                    [cpos[0] + dx / norm * 0.16, cpos[1] + dy / norm * 0.16, base_pos[2]]
                )
            fault_result = client.call_sim_fault(
                fault_type="displace_object",
                object_id=target_id,
                position_m=new_pos,
                orientation_xyzw=orientation,
                reason=f"{episode_id} pre-instruction setup fault",
            )
            record["setup_fault"] = {
                "setup_kind": setup_kind,
                "object_id": target_id,
                "position_m": new_pos,
                "response": fault_result,
            }
            _record_fault_injection(
                injection_metadata_path,
                fault=fault,
                attempt_id=attempt_uid,
                trigger=str(fault.get("trigger", setup_kind)),
                details={
                    "mechanism": f"sim_eval_displace_object/{setup_kind}",
                    "response": fault_result,
                },
            )
        # Monitor-triggered fault injection hooks.
        monitor_kind = ""
        spare_object: dict[str, Any] | None = None
        if isinstance(protocol, dict) and protocol.get("monitor"):
            monitor_kind = str(protocol["monitor"])
        if monitor_kind == "unexpected_collision" and initial_snapshot is not None:
            for item in initial_snapshot.get("objects", []) or []:
                if str(item.get("category", "")).lower() == "cylinder":
                    spare_object = item
                    break
        injection_fired = {"fired": False}
        monitor_threads: list[threading.Thread] = []
        cancel_event = {"requested": False}
        cli_holder: dict[str, Any] = {}

        def _trigger_monitor(kind: str) -> None:
            if kind == "grasp_slip":
                response = client.call_sim_fault(
                    fault_type="open_gripper",
                    duration_s=1.2,
                    reason="grasp_slip evaluation injection during lift",
                )
                _record_fault_injection(
                    injection_metadata_path,
                    fault=fault,
                    attempt_id=attempt_uid,
                    trigger="skill feedback phase execute_collision_aware_lift",
                    details={"mechanism": "sim_eval_open_gripper", "response": response},
                )
            elif kind == "unexpected_collision":
                transform = client.lookup_tf("world", "panda_link5")
                if spare_object is None or transform is None:
                    _record_fault_injection(
                        injection_metadata_path,
                        fault=fault,
                        attempt_id=attempt_uid,
                        trigger="first skill motion feedback phase",
                        details={"mechanism": "unavailable", "transform": transform},
                    )
                    return
                pose = transform["translation"]
                response = client.call_sim_fault(
                    fault_type="displace_object",
                    object_id=str(spare_object["object_id"]),
                    position_m=pose,
                    reason="unexpected_collision evaluation injection into robot link",
                )
                _record_fault_injection(
                    injection_metadata_path,
                    fault=fault,
                    attempt_id=attempt_uid,
                    trigger="first skill motion feedback phase",
                    details={
                        "mechanism": "sim_eval_displace_into_robot_link5",
                        "object_id": str(spare_object["object_id"]),
                        "position_m": pose,
                        "response": response,
                    },
                )
            elif kind == "user_cancellation":
                cancel_event["requested"] = True
                process = cli_holder.get("process")
                if process is not None and process.poll() is None:
                    try:
                        process.send_signal(signal.SIGINT)
                    except Exception:  # noqa: BLE001
                        pass
                _record_fault_injection(
                    injection_metadata_path,
                    fault=fault,
                    attempt_id=attempt_uid,
                    trigger="first active skill feedback message",
                    details={"mechanism": "cli_sigint_cancellation"},
                )

        def _on_feedback(phase: str, _target_id: str, _status: str) -> None:
            if not monitor_kind or injection_fired["fired"]:
                return
            should_fire = False
            if monitor_kind == "grasp_slip" and "lift" in phase.lower():
                should_fire = True
            elif monitor_kind == "unexpected_collision" and phase.lower().startswith("execute_"):
                should_fire = True
            elif monitor_kind == "user_cancellation":
                should_fire = True
            if should_fire:
                injection_fired["fired"] = True
                thread = threading.Thread(
                    target=_trigger_monitor, args=(monitor_kind,), daemon=True
                )
                monitor_threads.append(thread)
                thread.start()

        if monitor_kind:
            client.feedback_callback = _on_feedback
        if eval_mode:
            trace_sampler = _GroundTruthTraceSampler(client, period_s=0.25)
            trace_sampler.start()
        else:
            pre_graph = client.get_scene_graph(timeout_s=5.0)
            pre_graph_data = pre_graph.get("graph") if isinstance(pre_graph, dict) else {}
            pre_meta = (
                pre_graph_data.get("metadata", {}) if isinstance(pre_graph_data, dict) else {}
            )
            record["pre_instruction_public_scene_graph"] = {
                "success": bool(pre_graph.get("success")),
                "available": bool(pre_graph.get("available")),
                "message": str(pre_graph.get("message", "")),
                "planning_usable": bool(pre_graph.get("planning_usable")),
                "freshness_state": str(pre_graph.get("freshness_state", "")),
                "scene_version": int(pre_graph.get("scene_version", 0) or 0),
                "reset_generation": int(pre_graph.get("reset_generation", 0) or 0),
                "observation_id": str(pre_meta.get("observation_id", "") or ""),
            }
        if launch_process.system_process is not None:
            resource_sampler = _ResourceSampler(launch_process.pids(), period_s=1.0)
            resource_sampler.start()
        deadline_s = float(episode.get("deadline_s", 1500.0))
        cli_timeout = max(1.0, min(deadline_s, 1500.0))
        cli_result_path = run_dir / "cli_result.json"
        cli_stdout_path = run_dir / "cli_stdout.txt"
        cli_stderr_path = run_dir / "cli_stderr.log"
        instruction_id = f"bench-{episode_id}-a{attempt:02d}-{uuid.uuid4().hex[:6]}"
        cli_cmd = [
            sys.executable,
            str(ROOT / "scripts/instruction_cli.py"),
            "--instruction",
            str(episode.get("instruction", "") or ""),
            "--instruction-id",
            instruction_id,
            "--timeout",
            f"{cli_timeout:.1f}",
            "--readiness-timeout",
            f"{min(120.0, deadline_s):.1f}",
            "--json",
            "--save-result",
            str(cli_result_path),
        ]
        cli_started = time.monotonic()
        record["cli_invoked"] = True
        with (
            cli_stdout_path.open("w", encoding="utf-8") as stdout_handle,
            cli_stderr_path.open("w", encoding="utf-8") as stderr_handle,
        ):
            cli_env = _runtime_subprocess_env(runtime_profile)
            cli_env["ROS_DOMAIN_ID"] = str(ros_domain_id)
            cli_process = subprocess.Popen(
                cli_cmd,
                cwd=str(ROOT),
                stdout=stdout_handle,
                stderr=stderr_handle,
                text=True,
                start_new_session=False,
                env=cli_env,
            )
            cli_holder["process"] = cli_process
            try:
                cli_returncode = cli_process.wait(timeout=cli_timeout + 90.0)
            except subprocess.TimeoutExpired:
                try:
                    cli_process.send_signal(signal.SIGINT)
                    cli_process.wait(timeout=15.0)
                except Exception:  # noqa: BLE001
                    try:
                        cli_process.kill()
                    except Exception:  # noqa: BLE001
                        pass
                cli_returncode = cli_process.returncode
        cli_wall = time.monotonic() - cli_started
        for thread in monitor_threads:
            thread.join(timeout=2.0)
        record["cli"] = {
            "command": " ".join(cli_cmd),
            "exit_code": cli_returncode,
            "wall_seconds": round(cli_wall, 3),
            "result_path": str(cli_result_path),
            "stdout_path": str(cli_stdout_path),
            "stderr_path": str(cli_stderr_path),
            "instruction_id": instruction_id,
        }
        result_payload: dict[str, Any]
        if cli_result_path.is_file():
            try:
                result_payload = _read_json(cli_result_path)
            except Exception:  # noqa: BLE001
                result_payload = {
                    "success": False,
                    "status": "FAILED",
                    "error_code": "CLI_RESULT_UNREADABLE",
                    "message": "CLI result JSON unreadable",
                }
        else:
            stdout_text = (
                cli_stdout_path.read_text(encoding="utf-8") if cli_stdout_path.is_file() else ""
            )
            try:
                result_payload = json.loads(stdout_text)
            except Exception:  # noqa: BLE001
                result_payload = {
                    "success": False,
                    "status": "FAILED",
                    "error_code": "CLI_NO_RESULT",
                    "message": f"CLI produced no result (exit={cli_returncode})",
                }
        if not result_payload.get("instruction_id"):
            result_payload["instruction_id"] = instruction_id
        record["instruction_submitted"] = _instruction_was_submitted(result_payload)
        record["result"] = result_payload
        trace_path = str(result_payload.get("trace_path", "") or "")
        trace_exists = bool(trace_path) and Path(trace_path).is_dir()
        record["trace_events"] = load_trace_events_file(trace_path) if trace_exists else []
        record["trace_path_exists"] = trace_exists
        snapshot_payload = client.call_snapshot(
            str(result_payload.get("task_id", "") or ""), timeout_s=5.0
        )
        record["behavior_tree_snapshot"] = snapshot_payload
        final_snapshot: dict[str, Any] | None = None
        settled_snapshot: dict[str, Any] | None = None
        trace_samples: list[dict[str, Any]] = []
        public_scene_fetch: dict[str, Any] | None = None
        public_scene_graph: dict[str, Any] | None = None
        if eval_mode:
            if trace_sampler is not None:
                trace_sampler.stop()
                trace_samples = list(trace_sampler.samples)
            record["evaluator_trace_samples"] = len(trace_samples)
            time.sleep(0.8)
            final_snapshot = client.snapshot(timeout_s=6.0)
            if not final_snapshot.get("success"):
                raise RuntimeError(
                    f"final ground-truth snapshot unavailable: {final_snapshot.get('message', '')}"
                )
            time.sleep(0.5)
            settled_snapshot = client.snapshot(timeout_s=6.0)
            if not settled_snapshot.get("success"):
                raise RuntimeError(
                    f"settled ground-truth snapshot unavailable: "
                    f"{settled_snapshot.get('message', '')}"
                )
            record["final_snapshot"] = final_snapshot
            record["settled_snapshot"] = settled_snapshot
        else:
            if trace_sampler is not None:
                trace_sampler.stop()
            pre_graph = record.get("pre_instruction_public_scene_graph") or {}
            graph_fetch = client.get_scene_graph(timeout_s=8.0)
            graph_after = (
                dict(graph_fetch.get("graph", {}))
                if isinstance(graph_fetch.get("graph"), dict)
                else {}
            )
            after_metadata = (
                graph_after.get("metadata", {}) if isinstance(graph_after, dict) else {}
            )
            after_observation = str(after_metadata.get("observation_id", "") or "")
            pre_observation = str(
                (pre_graph.get("observation_id") if isinstance(pre_graph, dict) else "") or ""
            )
            after_version = int(after_metadata.get("scene_version", 0) or 0)
            post_change_verified = bool(
                graph_fetch.get("success")
                and graph_after
                and after_metadata
                and (
                    not bool(pre_graph.get("available"))
                    or pre_observation != after_observation
                    or int(pre_graph.get("scene_version", 0) or 0) != after_version
                )
            )
            graph_fresh_usable = bool(
                graph_fetch.get("success")
                and graph_after
                and after_metadata
                and post_change_verified
                and str(after_metadata.get("processing_status", "")) == "OK"
                and bool(after_metadata.get("planning_usable", False))
                and str(after_metadata.get("scene_freshness", "")) in ("CURRENT", "STABLE_AGED")
                and str(after_metadata.get("source_mode", "")) == "live_ros"
                and after_observation
            )
            update_record: dict[str, Any] = {}
            update_graph: dict[str, Any] = {}
            evaluator_requested_update = False
            if graph_fresh_usable:
                public_scene_graph = graph_after
                fetch_success = True
                fetch_message = (
                    "latest post-instruction public scene graph is fresh and planning usable "
                    f"(scene_version={after_version}, freshness={after_metadata.get('scene_freshness')})"
                )
                mechanism = "public_latest_post_instruction_scene_graph"
            else:
                evaluator_requested_update = True
                update_result = client.update_scene(
                    reason="independent_eval_final_public_observation",
                    mode="",
                    timeout_s=min(420.0, max(10.0, deadline_s * 0.4)),
                    force_refresh=True,
                )
                update_record = update_result.get("record", {}) or {}
                update_graph = (
                    update_result.get("graph", {})
                    if isinstance(update_result.get("graph"), dict)
                    else {}
                )
                if update_record.get("success") and update_graph:
                    public_scene_graph = update_graph
                    fetch_success = True
                    mechanism = "public_fresh_scene_update_after_instruction"
                    fetch_message = (
                        "fresh public scene update completed "
                        f"({update_record.get('completion_status')})"
                    )
                    updated_meta = update_graph.get("metadata", {}) or {}
                    post_change_verified = bool(
                        updated_meta.get("planning_usable", False)
                        and str(updated_meta.get("scene_freshness", ""))
                        in ("CURRENT", "STABLE_AGED")
                    )
                else:
                    public_scene_graph = {}
                    fetch_success = False
                    mechanism = "public_fresh_scene_update_after_instruction"
                    fetch_message = (
                        update_record.get("error_message")
                        or update_record.get("failure_code")
                        or update_record.get("completion_status")
                        or "fresh public scene update failed"
                    )
            public_scene_fetch = {
                "success": bool(fetch_success),
                "message": str(fetch_message),
                "mechanism": mechanism,
                "post_instruction_change_verified": bool(post_change_verified),
                "evaluator_requested_fresh_update": bool(evaluator_requested_update),
                "fresh_update": update_record,
                "initial_graph_service": {
                    "success": bool(graph_fetch.get("success")),
                    "message": str(graph_fetch.get("message", "")),
                    "available": bool(graph_fetch.get("available")),
                    "planning_usable": bool(graph_fetch.get("planning_usable")),
                    "freshness_state": str(graph_fetch.get("freshness_state", "")),
                    "scene_version": int(graph_fetch.get("scene_version", 0) or 0),
                    "reset_generation": int(graph_fetch.get("reset_generation", 0) or 0),
                    "metadata": {
                        "scene_freshness": str(after_metadata.get("scene_freshness", "")),
                        "planning_usable": bool(after_metadata.get("planning_usable", False)),
                        "processing_status": str(after_metadata.get("processing_status", "")),
                        "observation_id": after_observation,
                    },
                },
                "privileged_ground_truth_used": False,
            }
            record["independent_public_scene_fetch"] = public_scene_fetch
            record["independent_public_scene_graph_metadata"] = (
                public_scene_graph.get("metadata", {})
                if isinstance(public_scene_graph, dict)
                else {}
            )
        final_safety = client.safety_summary()
        record["final_safety"] = final_safety
        record["runtime_boundary_after"] = client.runtime_boundary()
        boundary_after = record["runtime_boundary_after"]
        if boundary_after.get("privileged_topics_present") or boundary_after.get(
            "autonomous_privileged_clients"
        ):
            record["failures"].append(f"runtime boundary violation after episode: {boundary_after}")
        if not eval_mode and boundary_after.get("privileged_services_present"):
            record["failures"].append(
                "privileged services present after eval_mode=false episode: "
                f"{boundary_after.get('privileged_services_present')}"
            )
        if resource_sampler is not None:
            record["resources"] = resource_sampler.stop()
        fault_records = _load_injection_records(injection_metadata_path)
        record["fault_injection"] = fault_records
        injection_metadata = fault_records if fault_records else None
        evaluation = evaluate_system_episode(
            episode,
            result=result_payload,
            initial_snapshot=initial_snapshot,
            final_snapshot=final_snapshot,
            settled_snapshot=settled_snapshot,
            sample_trace=trace_samples if eval_mode else None,
            skill_results=None,
            safety=final_safety,
            trace_events=record["trace_events"],
            resources=record.get("resources"),
            fault_injection_metadata=injection_metadata,
            wall_seconds=cli_wall,
            trace_path_exists=trace_exists,
            evidence_mode=evidence_mode,
            public_final_scene_graph=public_scene_graph if not eval_mode else None,
            public_scene_fetch_record=public_scene_fetch if not eval_mode else None,
        )
        pre_submission_infra = _pre_submission_infrastructure_failure(result_payload)
        if pre_submission_infra:
            record["cli_pre_submission_infrastructure_failure"] = True
        record["evaluation"] = evaluation
        _write_json(run_dir / "independent_evaluation.json", evaluation)
        record["independent_evaluation_path"] = str(run_dir / "independent_evaluation.json")
        record["independent_evaluation_success"] = bool(evaluation.get("task_success"))
        record["independent_task_success"] = bool(evaluation.get("task_success"))
        record["expected_outcome_satisfied"] = evaluation.get("expected_outcome_satisfied")
        record["episode_outcome"] = evaluation.get("episode_outcome")
        record["outcome_category"] = evaluation.get("outcome_category")
        record["task_success"] = bool(evaluation.get("task_success"))
        record["status"] = str(evaluation.get("episode_outcome") or "error")
        if record["status"] == "error":
            record["status"] = "failed"
        if pre_submission_infra:
            record["status"] = "error"
            record["episode_outcome"] = "error"
            record["outcome_category"] = "infrastructure_interruption"
        record["failures"] = list(record.get("failures", [])) + list(evaluation.get("failures", []))
        record["logs"] = launch_process.live_logs()
        stalled_summary = _scheduler_stop()
        if stalled_summary is not None:
            record["scheduler_monitor"] = stalled_summary
        stall_evidence = _extract_host_stall_evidence(_read_text_tail(launch_process.system_log))
        if stalled_summary is not None:
            stall_evidence["scheduler_monitor"] = stalled_summary
            if bool(stalled_summary.get("global_stall_detected")):
                stall_evidence["host_stall_detected"] = True
            if float(stalled_summary.get("max_gap_s", 0.0) or 0.0) > float(
                stall_evidence.get("max_scheduling_gap_s", 0.0) or 0.0
            ):
                stall_evidence["max_scheduling_gap_s"] = float(stalled_summary["max_gap_s"])
        record["host_stall_evidence"] = stall_evidence
        if record.get("status") in ("failed", "safety_stopped", "timeout", "cancelled", "error"):
            category, secondary = _classify_episode_failure(
                result_payload=result_payload,
                final_safety=final_safety,
                stall_evidence=stall_evidence,
            )
            if pre_submission_infra and category == "OTHER":
                category = "READINESS_TIMEOUT"
            record["failure_category"] = category
            record["secondary_failure_categories"] = secondary
        else:
            record["failure_category"] = None
            record["secondary_failure_categories"] = []
        fault_configured, probe_invoked = _fault_probe_invoked(episode, fault_records)
        record["fault_probe_guard"] = {
            "required": bool(fault_configured),
            "invoked": bool(probe_invoked),
            "records": len(fault_records),
        }
        if fault_configured and not probe_invoked:
            record["outcome_category"] = "infrastructure_interruption"
            record["status"] = "error"
            record["episode_outcome"] = "error"
            if record.get("failure_category") in (None, "OTHER"):
                record["failure_category"] = "FAULT_PROBE_NOT_INVOKED"
                record["secondary_failure_categories"] = list(
                    record.get("secondary_failure_categories") or []
                ) + ["FAULT_PROBE_NOT_INVOKED"]
            record["fault_probe_guard"]["classified_as"] = "infrastructure_interruption"
            record["expected_outcome_satisfied"] = False
            record["task_success"] = False
            record["independent_task_success"] = False
            record["error"] = "fault probe not invoked/recorded for evaluation fault episode"
            record["failures"] = list(record.get("failures", [])) + [
                "fault probe not invoked/recorded for evaluation fault-handling episode"
            ]
        infra_category = str(record.get("failure_category", "") or "").upper()
        if (
            pre_submission_infra
            or infra_category
            in (
                "HOST_SCHEDULING_STALL",
                "READINESS_TIMEOUT",
                "STARTUP_RACE",
                "CODE_FAILURE",
                "FAULT_PROBE_NOT_INVOKED",
            )
            or record.get("operator_resets")
            or record.get("status") in ("timeout", "cancelled")
        ):
            record["outcome_category"] = "infrastructure_interruption"
        if record.get("outcome_category") is None:
            record["outcome_category"] = (
                "task_success" if record.get("task_success") else "task_failure"
            )
    except ReadinessFailure as exc:
        log_text = _read_text_tail(launch_process.system_log) if launch_process else ""
        stalled_summary = _scheduler_stop()
        if stalled_summary is not None:
            record["scheduler_monitor"] = stalled_summary
        category, secondary, stall = _classify_readiness_failure(
            exc, launch_process, log_text, client, stalled_summary
        )
        record["readiness_failure"] = {
            "category": exc.category,
            "message": str(exc),
            "status": exc.status,
            "readiness_history": exc.history,
            "host_stall_evidence": stall,
        }
        record["readiness_history"] = exc.history
        record["failure_category"] = category
        record["secondary_failure_categories"] = secondary
        record["host_stall_evidence"] = stall
        record["status"] = "error"
        record["episode_outcome"] = "error"
        record["outcome_category"] = "infrastructure_interruption"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-4000:]
        record["failures"].append(record["error"])
    except Exception as exc:  # noqa: BLE001
        log_text = _read_text_tail(launch_process.system_log) if launch_process else ""
        stalled_summary = _scheduler_stop()
        if stalled_summary is not None:
            record["scheduler_monitor"] = stalled_summary
        category, secondary, stall = _classify_generic_failure(
            exc, launch_process, log_text, stalled_summary
        )
        if isinstance(exc, PreflightFailure):
            category = exc.category
            record["preflight"]["host"] = exc.preflight
        record["failure_category"] = category
        record["secondary_failure_categories"] = secondary
        record["host_stall_evidence"] = stall
        record["status"] = "error"
        record["episode_outcome"] = "error"
        record["outcome_category"] = _exception_outcome_category(
            category,
            secondary,
            stall,
            preflight_failure=isinstance(exc, PreflightFailure),
        )
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-4000:]
        record["failures"].append(record["error"])
    finally:
        try:
            stalled_summary = _scheduler_stop()
            if stalled_summary is not None and "scheduler_monitor" not in record:
                record["scheduler_monitor"] = stalled_summary
        except Exception:  # noqa: BLE001
            pass
        if trace_sampler is not None:
            try:
                trace_sampler.stop()
            except Exception:  # noqa: BLE001
                pass
        if resource_sampler is not None and "resources" not in record:
            try:
                record["resources"] = resource_sampler.stop()
            except Exception:  # noqa: BLE001
                pass
        if client is not None:
            try:
                record["runtime_boundary_final"] = client.runtime_boundary()
            except Exception:  # noqa: BLE001
                pass
            try:
                record["stream_gap_evidence"] = client.stream_gap_summary()
            except Exception:  # noqa: BLE001
                pass
            try:
                if launch_process is not None:
                    record["runtime_process_audit_final"] = _stack_process_audit(launch_process)
            except Exception:  # noqa: BLE001
                pass
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        if launch_process is not None:
            try:
                record["shutdown"] = launch_process.stop()
            except Exception as exc:  # noqa: BLE001
                record["shutdown_error"] = f"{type(exc).__name__}: {exc}"
            try:
                record["logs_final"] = launch_process.live_logs()
            except Exception:  # noqa: BLE001
                pass
        # Model unload after live episode (resource safety); never affects safety state.
        try:
            subprocess.run(
                ["ollama", "stop", "qwen2.5:1.5b-instruct"],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
        except Exception:  # noqa: BLE001
            pass
        if harness_affinity is not None and harness_affinity.get("enabled"):
            try:
                os.sched_setaffinity(
                    0, set(harness_affinity.get("original_cpus") or _available_cpus())
                )
                harness_affinity["restored"] = True
            except Exception as exc:  # noqa: BLE001
                harness_affinity["restore_error"] = f"{type(exc).__name__}: {exc}"
        if not record.get("outcome_category"):
            failure_categories = {
                str(record.get("failure_category", "") or ""),
                *[str(item) for item in record.get("secondary_failure_categories", []) or []],
            }
            stall = record.get("host_stall_evidence")
            if failure_categories & _INFRASTRUCTURE_CATEGORIES or (
                isinstance(stall, dict) and bool(stall.get("host_stall_detected"))
            ):
                record["outcome_category"] = "infrastructure_interruption"
            elif record.get("task_success"):
                record["outcome_category"] = "task_success"
            elif record.get("status") == "not_run":
                record["outcome_category"] = "not_run"
            else:
                record["outcome_category"] = "task_failure"
        record["wall_seconds"] = round(time.monotonic() - started, 3)
        record["timestamp_finished_utc"] = _utc_now()
        record_path = _unique_attempt_path(run_root, episode_id, attempt)
        record["attempt_record_path"] = str(record_path)
        _write_json(record_path, record)
        _write_json(_case_path(run_root, episode_id), record)
        try:
            _write_json(run_root / "summary.json", aggregate_run_summary(manifest, run_root))
        except Exception as exc:  # noqa: BLE001
            record["summary_write_error"] = f"{type(exc).__name__}: {exc}"
    return record


def _record_fault_injection(
    metadata_path: Path,
    *,
    fault: Any,
    attempt_id: str,
    trigger: str,
    details: dict[str, Any],
) -> None:
    try:
        from embodied_eval.fault_injection import FaultInjectionRecorder, FaultInjectionSpec

        if not isinstance(fault, dict):
            return
        recorder = FaultInjectionRecorder(metadata_path)
        spec = FaultInjectionSpec(
            injection_type=str(fault.get("injection_type", "unknown")),
            trigger=trigger,
            episode_id=attempt_id,
            expected_recovery=str(fault.get("expected_recovery", "")),
            enabled=True,
        )
        recorder.record_trigger(spec, details=details)
    except Exception:  # noqa: BLE001
        pass


def _load_injection_records(path: Path) -> list[dict[str, Any]]:
    try:
        from embodied_eval.fault_injection import FaultInjectionRecorder

        return list(FaultInjectionRecorder.load(path))
    except Exception:  # noqa: BLE001
        if not path.is_file():
            return []
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return records


def _load_manifest_for_cli(args: argparse.Namespace, *, verify_live: bool) -> dict[str, Any]:
    manifest, _summary = load_manifest_file(
        args.manifest,
        execution_mode=str(args.execution_mode),
        verify_live=verify_live,
        repo_root=ROOT,
    )
    if (
        str(manifest.get("suite")) == "full_system_instruction"
        and str(manifest.get("profile")) == "smoke"
    ):
        from benchmark_protocol_validation import assert_manifest_protocol

        assert_manifest_protocol(manifest, repo_root=ROOT)
    return manifest


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", required=True)
    common.add_argument("--run-root", default="")
    common.add_argument(
        "--execution-mode",
        choices=list(ALLOWED_EXECUTION_MODES),
        default="development",
        help="development mode rejects held-out seeds; held_out_evaluation is explicit",
    )

    list_parser = sub.add_parser("list", parents=[common], help="List episode states")
    list_parser.add_argument("--pending", action="store_true", help="Show only not_run episodes")
    list_parser.add_argument("--which", choices=["all", "pending", "done", "failed"], default="all")
    list_parser.add_argument("--profile", default="")
    list_parser.add_argument("--suite", default="")
    list_parser.add_argument("--family", action="append", default=[])
    list_parser.add_argument("--episode-id", action="append", default=[])
    list_parser.add_argument("--json", action="store_true")

    summary_parser = sub.add_parser("summary", parents=[common], help="Aggregate run summary")
    summary_parser.add_argument("--write", action="store_true")

    preflight_parser = sub.add_parser(
        "preflight", help="Inspect host readiness/overload before launching the unified stack"
    )
    preflight_parser.add_argument("--canary-s", type=float, default=10.0)

    run_parser = sub.add_parser("run", parents=[common], help="Run a bounded batch")
    run_parser.add_argument("--profile", default="")
    run_parser.add_argument("--suite", default="")
    run_parser.add_argument("--family", action="append", default=[])
    run_parser.add_argument("--episode-id", action="append", default=[])
    run_parser.add_argument(
        "--max-episodes",
        "--batch-size",
        dest="max_episodes",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Bounded batch size 1-{MAX_BATCH_SIZE} (default {DEFAULT_BATCH_SIZE})",
    )
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume existing runs (default true); never overwrites preserved attempts",
    )
    run_parser.add_argument("--retry-failed", action="store_true")
    run_parser.add_argument("--force", action="store_true")
    run_parser.add_argument("--list-pending", action="store_true")
    run_parser.add_argument("--skip-live-hash-check", action="store_true")
    run_parser.add_argument("--ros-domain-id", type=int, default=86)
    run_parser.add_argument("--startup-timeout-s", type=float, default=180.0)
    run_parser.add_argument("--qualification-mode", action="store_true")
    run_parser.add_argument("--auxiliary-cpus", default="auto")
    run_parser.add_argument("--safety-core-placement", default="auto")
    run_parser.add_argument("--ollama-cpus", default="auto")
    run_parser.add_argument("--ollama-nice", type=int, default=10)
    run_parser.add_argument("--preflight-canary-s", type=float, default=10.0)
    run_parser.add_argument(
        "--allow-startup-operator-reset",
        action="store_true",
        help=(
            "Qualification-only: permit at most one explicit operator safety reset during "
            "startup readiness after a verified host-pause latch before any instruction"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "list":
        try:
            manifest = _load_manifest_for_cli(args, verify_live=False)
            run_root = _resolve_run_root(manifest, args.run_root or None)
            families = _parse_csv_values(args.family)
            episode_ids = _parse_csv_values(args.episode_id)
            states = []
            for episode in manifest["episodes"]:
                episode_id = str(episode["episode_id"])
                if families and str(episode["family"]) not in families:
                    continue
                if episode_ids and episode_id not in episode_ids:
                    continue
                state = episode_state(manifest, run_root, episode_id)
                state["family"] = episode["family"]
                state["split"] = episode["split"]
                state["seed"] = episode["seed"]
                state["lead"] = episode.get("instruction", "")
                states.append(state)
            which = "pending" if args.pending else args.which
            if which == "pending":
                states = [item for item in states if item["status"] == "not_run"]
            elif which == "done":
                states = [item for item in states if item["status"] in SUCCESS_STATUSES]
            elif which == "failed":
                states = [item for item in states if item["status"] in RETRYABLE_STATUSES]
            payload = {
                "manifest_id": manifest["manifest_id"],
                "manifest_hash": manifest["manifest_hash"],
                "run_root": str(run_root),
                "which": which,
                "count": len(states),
                "states": states,
            }
            if args.json:
                _print_json(payload)
            else:
                for item in states:
                    print(
                        f"{item['episode_id']}\t{item['status']}\t"
                        f"attempts={item['attempt_count']}\tfamily={item['family']}"
                    )
            return 0
        except (ManifestError, ValueError, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "summary":
        try:
            manifest = _load_manifest_for_cli(args, verify_live=False)
            run_root = _resolve_run_root(manifest, args.run_root or None)
            summary = aggregate_run_summary(manifest, run_root)
            if args.write:
                _write_json(run_root / "summary.json", summary)
            _print_json(summary)
            return 0
        except (ManifestError, ValueError, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "preflight":
        try:
            preflight = _host_preflight(canary_s=float(args.canary_s))
            _print_json(preflight)
            return 0 if preflight.get("ok") else 1
        except Exception as exc:  # noqa: BLE001
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
    if args.command == "run":
        try:
            manifest = _load_manifest_for_cli(args, verify_live=not bool(args.skip_live_hash_check))
            if bool(args.allow_startup_operator_reset) and (
                not bool(args.qualification_mode)
                or str(manifest.get("suite")) != "system_integration_qualification_v1"
            ):
                raise ValueError(
                    "--allow-startup-operator-reset is restricted to qualification mode with "
                    "the system_integration_qualification_v1 manifest"
                )
            run_root = _resolve_run_root(manifest, args.run_root or None)
            families = _parse_csv_values(args.family)
            episode_ids = _parse_csv_values(args.episode_id)
            selected, skipped = select_episodes(
                manifest,
                run_root,
                profile=args.profile or None,
                suite=args.suite or None,
                families=families,
                episode_ids=episode_ids,
                max_episodes=int(args.max_episodes),
                retry_failed=bool(args.retry_failed),
                force=bool(args.force),
                resume=bool(args.resume),
                execution_mode=str(args.execution_mode),
            )
        except (ManifestError, ValueError, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        selection_payload = {
            "manifest_id": manifest["manifest_id"],
            "manifest_hash": manifest["manifest_hash"],
            "run_root": str(run_root),
            "execution_mode": args.execution_mode,
            "max_episodes": int(args.max_episodes),
            "selected": [item["episode_id"] for item in selected],
            "total_selected": len(selected),
            "skipped": skipped,
            "skipped_count": len(skipped),
            "dry_run": bool(args.dry_run or args.list_pending),
        }
        if args.dry_run or args.list_pending:
            _print_json(selection_payload)
            return 0
        if not selected:
            _print_json(
                {"run_completed": False, "reason": "no_episodes_selected", **selection_payload}
            )
            return 0
        results = []
        for episode in selected:
            attempt = next_attempt_index(run_root, str(episode["episode_id"]))
            record = execute_episode(
                manifest=manifest,
                episode=episode,
                run_root=run_root,
                attempt=attempt,
                ros_domain_id=int(args.ros_domain_id),
                startup_timeout_s=float(args.startup_timeout_s),
                qualification_mode=bool(args.qualification_mode),
                auxiliary_cpus=str(args.auxiliary_cpus),
                safety_core_placement=str(args.safety_core_placement),
                ollama_cpus=str(args.ollama_cpus),
                ollama_nice=int(args.ollama_nice),
                allow_startup_operator_reset=bool(args.allow_startup_operator_reset),
                preflight_canary_s=float(args.preflight_canary_s),
            )
            results.append(
                {
                    "episode_id": record["episode_id"],
                    "attempt": record["attempt"],
                    "status": record["status"],
                    "episode_outcome": record.get("episode_outcome"),
                    "outcome_category": record.get("outcome_category"),
                    "failure_category": record.get("failure_category"),
                    "task_success": record.get("task_success"),
                    "expected_outcome_satisfied": record.get("expected_outcome_satisfied"),
                    "wall_seconds": record.get("wall_seconds"),
                    "attempt_record_path": record.get("attempt_record_path"),
                    "error": record.get("error"),
                }
            )
        summary = aggregate_run_summary(manifest, run_root)
        _write_json(run_root / "summary.json", summary)
        _print_json(
            {
                "run_completed": True,
                "selection": selection_payload,
                "results": results,
                "summary_path": str(run_root / "summary.json"),
                "aggregation": summary["aggregation"],
            }
        )
        return 0 if all(item["status"] in TERMINAL_STATUSES for item in results) else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
