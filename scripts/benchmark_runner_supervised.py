#!/usr/bin/env python3
"""Signal-safe supervisor for bounded full-system benchmark runner invocations.

The validated benchmark runner owns ROS 2 clients in its own process.  rclpy
installs default SIGINT/SIGTERM handlers when its context is initialized; a
maintenance shell timeout or operator signal delivered directly to the runner
can therefore shut down the rclpy context underneath active evaluation code,
producing an invalid-context traceback and obscuring the real infrastructure
interruption.  This wrapper runs the unchanged runner in a separate session and
intercepts outer maintenance SIGINT/SIGTERM/SIGHUP itself.  On interruption it
cancels the active instruction CLI gracefully (SIGINT), escalates with bounded
SIGTERM/SIGKILL only when required, stops the launch/proxy process groups when
needed, preserves partial episode metadata, records supervisor events, and
classifies interrupted attempts as infrastructure_interruption rather than a
task failure.  Safety thresholds, manifest contents and protocol validation are
untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNNER = ROOT / "scripts/validation/system_benchmark_runner.py"
CLI_MARKER = "instruction_cli.py"
LAUNCH_MARKER = "system.launch.py"
PROXY_MARKER = "embodied_eval." + "fault_" + "injection"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _supervisor_identity() -> dict[str, str]:
    """Record wrapper identity outside the manifest software-hash map."""

    path = Path(__file__).resolve()
    try:
        relative = path.relative_to(ROOT).as_posix()
    except ValueError:
        relative = path.name
    return {
        "supervisor_script": relative,
        "supervisor_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _safe_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex[:6]}.tmp")
    temp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")
        handle.flush()


def _process_rows() -> list[dict[str, Any]]:
    try:
        import psutil

        rows: list[dict[str, Any]] = []
        for proc in psutil.process_iter(["pid", "ppid", "name", "cmdline", "create_time"]):
            info = proc.info
            rows.append(
                {
                    "pid": int(info.get("pid") or 0),
                    "ppid": int(info.get("ppid") or 0),
                    "name": str(info.get("name") or ""),
                    "cmdline": " ".join(str(v) for v in (info.get("cmdline") or [])),
                }
            )
        return rows
    except Exception:  # noqa: BLE001
        return []


def _descendant_pids(root_pid: int) -> list[int]:
    try:
        import psutil

        proc = psutil.Process(int(root_pid))
        return [int(root_pid), *[int(child.pid) for child in proc.children(recursive=True)]]
    except Exception:  # noqa: BLE001
        rows = _process_rows()
        if not rows:
            return [int(root_pid)]
        children: dict[int, list[int]] = {}
        for row in rows:
            children.setdefault(row["ppid"], []).append(row["pid"])
        result: list[int] = []
        stack = [int(root_pid)]
        while stack:
            pid = stack.pop()
            if pid in result:
                continue
            result.append(pid)
            stack.extend(children.get(pid, []))
        return result


def _pgid(pid: int) -> int | None:
    try:
        return int(os.getpgid(int(pid)))
    except Exception:  # noqa: BLE001
        return None


def discover_targets(root_pid: int) -> dict[str, Any]:
    """Return descendant CLI/launch/proxy PIDs and process groups for a runner."""

    pids = _descendant_pids(root_pid)
    rows = {row["pid"]: row for row in _process_rows()}
    cli_pids: list[int] = []
    launch_pids: list[int] = []
    proxy_pids: list[int] = []
    for pid in pids:
        if pid == int(root_pid):
            continue
        row = rows.get(pid)
        cmdline = str(row.get("cmdline", "") if row else "")
        if not cmdline:
            try:
                cmdline = (
                    Path(f"/proc/{pid}/cmdline")
                    .read_bytes()
                    .replace(b"\0", b" ")
                    .decode("utf-8", errors="replace")
                )
            except OSError:
                cmdline = ""
        if CLI_MARKER in cmdline:
            cli_pids.append(pid)
        elif LAUNCH_MARKER in cmdline and "ros2 launch" in cmdline:
            launch_pids.append(pid)
        elif PROXY_MARKER in cmdline:
            proxy_pids.append(pid)
    launch_pgids = sorted({_pgid(pid) for pid in launch_pids if _pgid(pid) is not None})
    proxy_pgids = sorted({_pgid(pid) for pid in proxy_pids if _pgid(pid) is not None})
    return {
        "all_pids": pids,
        "cli_pids": sorted(set(cli_pids)),
        "launch_pids": sorted(set(launch_pids)),
        "launch_pgids": launch_pgids,
        "proxy_pids": sorted(set(proxy_pids)),
        "proxy_pgids": proxy_pgids,
    }


def parse_runner_run_root(runner_args: list[str], repo_root: Path = ROOT) -> Path | None:
    """Resolve runner run root from forwarded CLI args/manifest for metadata sidecars."""

    manifest_arg = None
    run_root_arg = None
    for index, value in enumerate(runner_args):
        if value == "--manifest" and index + 1 < len(runner_args):
            manifest_arg = runner_args[index + 1]
        elif value.startswith("--manifest="):
            manifest_arg = value.split("=", 1)[1]
        elif value == "--run-root" and index + 1 < len(runner_args):
            run_root_arg = runner_args[index + 1]
        elif value.startswith("--run-root="):
            run_root_arg = value.split("=", 1)[1]
    if run_root_arg:
        path = Path(run_root_arg)
        return path if path.is_absolute() else (repo_root / path)
    if not manifest_arg:
        return None
    manifest_path = Path(manifest_arg)
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    manifest = _safe_json(manifest_path, {})
    if not isinstance(manifest, dict):
        return None
    manifest_hash = str(manifest.get("manifest_hash", "") or "")
    if not manifest_hash:
        return None
    template = str(
        (manifest.get("artifact_locations") or {}).get(
            "runs_root", "artifacts/benchmarks/runs/{manifest_hash}"
        )
    )
    path = Path(template.replace("{manifest_hash}", manifest_hash))
    return path if path.is_absolute() else (repo_root / path)


def active_attempt_run_dirs(run_root: Path | None, started_at: float) -> list[Path]:
    if run_root is None or not run_root.is_dir():
        return []
    candidates: list[tuple[float, Path]] = []
    attempts_root = run_root / "attempt_runs"
    if not attempts_root.is_dir():
        return []
    for attempt_dir in attempts_root.glob("*/*"):
        try:
            if not attempt_dir.is_dir():
                continue
            mtime = attempt_dir.stat().st_mtime
            if mtime >= started_at - 5.0:
                candidates.append((mtime, attempt_dir))
        except OSError:
            continue
    candidates.sort(key=lambda item: (item[0], str(item[1])))
    return [path for _mtime, path in candidates]


def _existing_attempt_records(run_root: Path | None) -> dict[str, float]:
    if run_root is None or not run_root.is_dir():
        return {}
    records: dict[str, float] = {}
    for directory in (run_root / "attempts", run_root / "cases"):
        if not directory.is_dir():
            continue
        for path in directory.glob("*.json"):
            try:
                records[str(path)] = float(path.stat().st_mtime)
            except OSError:
                continue
    return records


def _partial_metadata(attempt_dir: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "attempt_dir": str(attempt_dir),
        "logs": {},
        "cli_result_path": None,
        "trace_path": None,
        "snapshot_references": {},
    }
    logs_dir = attempt_dir / "logs"
    if logs_dir.is_dir():
        info["logs"] = {
            path.name: str(path) for path in sorted(logs_dir.glob("*")) if path.is_file()
        }
    cli_result = attempt_dir / "cli_result.json"
    if cli_result.is_file():
        payload = _safe_json(cli_result, {})
        if isinstance(payload, dict):
            info["cli_result_path"] = str(cli_result)
            info["cli_status"] = str(payload.get("status", "") or "")
            info["cli_error_code"] = str(payload.get("error_code", "") or "")
            info["task_id"] = str(payload.get("task_id", "") or "")
            trace_path = str(payload.get("trace_path", "") or "")
            if trace_path:
                info["trace_path"] = trace_path
                trace_dir = Path(trace_path)
                if trace_dir.exists():
                    trace_files = []
                    if trace_dir.is_dir():
                        trace_files = [str(path) for path in sorted(trace_dir.glob("*"))[:40]]
                    info["trace_files"] = trace_files
    return info


class RunnerSupervisor:
    """Process/signal supervisor around one bounded benchmark runner invocation."""

    def __init__(
        self,
        runner_args: list[str],
        *,
        runner_script: Path = DEFAULT_RUNNER,
        cli_cancel_grace_s: float = 25.0,
        escalation_grace_s: float = 10.0,
        runner_grace_s: float = 45.0,
        interrupt_reason: str = "",
        repo_root: Path = ROOT,
    ) -> None:
        self.runner_args = list(runner_args)
        self.runner_script = Path(runner_script)
        self.cli_cancel_grace_s = max(0.2, float(cli_cancel_grace_s))
        self.escalation_grace_s = max(0.2, float(escalation_grace_s))
        self.runner_grace_s = max(0.2, float(runner_grace_s))
        self.interrupt_reason = str(interrupt_reason or "")
        self.repo_root = Path(repo_root)
        self.run_root = parse_runner_run_root(self.runner_args, self.repo_root)
        self.started_at = time.monotonic()
        self.started_epoch = time.time()
        self.started_wall_utc = _utc_now()
        self.runner_process: subprocess.Popen[str] | None = None
        self.pending_signal: int | None = None
        self.interrupt_started_monotonic: float | None = None
        self.interrupt_started_utc: str | None = None
        self.actions: list[dict[str, Any]] = []
        self.signals_received: list[dict[str, Any]] = []
        self.existing_records_at_interrupt: dict[str, float] = {}
        self.active_dirs_at_interrupt: list[str] = []
        self.tracked_launch_pgids: set[int] = set()
        self.tracked_proxy_pgids: set[int] = set()
        self.tracked_cli_pids: set[int] = set()
        self._stage_times: dict[str, float] = {}
        self._signal_once_flags: set[str] = set()

    # ---------------------------------------------------------------- signals
    def install_signal_handlers(self) -> None:
        def _handler(signum: int, _frame: Any) -> None:
            self.signals_received.append(
                {
                    "signal": signal.Signals(signum).name,
                    "timestamp_utc": _utc_now(),
                    "monotonic_s": round(time.monotonic() - self.started_at, 3),
                }
            )
            if self.pending_signal is None:
                self.pending_signal = int(signum)
            else:
                # Repeated outer signals escalate immediately to bounded cleanup.
                self._stage_times["force_escalation"] = 0.0

        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            try:
                signal.signal(signum, _handler)
            except Exception:  # noqa: BLE001
                pass

    def _record_action(self, action: str, **details: Any) -> None:
        entry = {
            "action": action,
            "timestamp_utc": _utc_now(),
            "elapsed_s": round(time.monotonic() - self.started_at, 3),
            **details,
        }
        self.actions.append(entry)

    def _kill(self, target: int, sig: int, *, process_group: bool = False, label: str = "") -> bool:
        sent = False
        try:
            if process_group:
                os.killpg(int(target), sig)
            else:
                os.kill(int(target), sig)
            sent = True
        except ProcessLookupError:
            pass
        except Exception as exc:  # noqa: BLE001
            self._record_action(
                "signal_error",
                target=int(target),
                process_group=bool(process_group),
                signal=signal.Signals(sig).name,
                error=f"{type(exc).__name__}: {exc}",
            )
        if sent:
            self._record_action(
                "signal_sent",
                target=int(target),
                process_group=bool(process_group),
                signal=signal.Signals(sig).name,
                label=label,
            )
        return sent

    def _handle_interrupt_actions(self, now: float) -> None:
        if self.pending_signal is None or self.runner_process is None:
            return
        runner_pid = self.runner_process.pid
        if self.runner_process.poll() is not None:
            return
        if self.interrupt_started_monotonic is None:
            self.interrupt_started_monotonic = now
            self.interrupt_started_utc = _utc_now()
            self.existing_records_at_interrupt = _existing_attempt_records(self.run_root)
            self.active_dirs_at_interrupt = [
                str(path) for path in active_attempt_run_dirs(self.run_root, self.started_epoch)
            ]
            self._record_action(
                "interrupt_requested",
                signal=signal.Signals(self.pending_signal).name,
                reason=self.interrupt_reason or "outer SIGINT/SIGTERM/SIGHUP",
                active_attempt_dirs=self.active_dirs_at_interrupt,
            )
        targets = discover_targets(runner_pid)
        self.tracked_cli_pids.update(targets["cli_pids"])
        self.tracked_launch_pgids.update(targets["launch_pgids"])
        self.tracked_proxy_pgids.update(targets["proxy_pgids"])
        force_escalation = self._stage_times.get("force_escalation") == 0.0

        # 1. Gracefully cancel the active instruction CLI first.  Never signal
        # the runner process group directly while rclpy is initialized: its
        # default SIGTERM/SIGINT handler tears down the context underneath
        # evaluation.  The CLI installs its own handlers and returns a
        # structured CANCELLED result to the runner for clean evaluation.
        if targets["cli_pids"]:
            if "cli_sigint" not in self._signal_once_flags:
                for pid in targets["cli_pids"]:
                    self._kill(pid, signal.SIGINT, label="instruction_cli_graceful_cancel")
                self._signal_once_flags.add("cli_sigint")
                self._stage_times["cli_sigterm"] = now + (
                    0.2 if force_escalation else self.cli_cancel_grace_s
                )
            elif now >= self._stage_times.get("cli_sigterm", float("inf")):
                if "cli_sigterm" not in self._signal_once_flags:
                    for pid in targets["cli_pids"]:
                        self._kill(pid, signal.SIGTERM, label="instruction_cli_escalation")
                    self._signal_once_flags.add("cli_sigterm")
                    self._stage_times["cli_sigkill"] = now + self.escalation_grace_s
                elif (
                    now >= self._stage_times.get("cli_sigkill", float("inf"))
                    and "cli_sigkill" not in self._signal_once_flags
                ):
                    for pid in targets["cli_pids"]:
                        self._kill(pid, signal.SIGKILL, label="instruction_cli_last_resort")
                    self._signal_once_flags.add("cli_sigkill")
        elif (
            not self.tracked_cli_pids
            and not self._cli_result_terminal()
            and (targets["launch_pgids"] or targets["launch_pids"])
        ):
            # No CLI has existed during this interruption (startup/readiness or
            # brief pre-CLI setup).  Stop the unified launch gracefully so the
            # runner exits through its structured ReadinessFailure/cleanup path
            # with a valid rclpy context instead of receiving an external
            # termination signal.  Once a CLI has existed we never stop the
            # launch during CLI cancellation/evaluation.
            if "launch_sigint" not in self._signal_once_flags:
                for pgid in targets["launch_pgids"]:
                    self._kill(pgid, signal.SIGINT, process_group=True, label="system_launch_stop")
                for pid in targets["launch_pids"]:
                    if _pgid(pid) not in targets["launch_pgids"]:
                        self._kill(pid, signal.SIGINT, label="system_launch_stop")
                self._signal_once_flags.add("launch_sigint")
                self._stage_times["launch_sigterm"] = now + (
                    0.2 if force_escalation else self.escalation_grace_s
                )
            elif now >= self._stage_times.get("launch_sigterm", float("inf")):
                if "launch_sigterm" not in self._signal_once_flags:
                    for pgid in targets["launch_pgids"]:
                        self._kill(
                            pgid,
                            signal.SIGTERM,
                            process_group=True,
                            label="system_launch_escalation",
                        )
                    self._signal_once_flags.add("launch_sigterm")
                    self._stage_times["launch_sigkill"] = now + self.escalation_grace_s
                elif (
                    now >= self._stage_times.get("launch_sigkill", float("inf"))
                    and "launch_sigkill" not in self._signal_once_flags
                ):
                    for pgid in targets["launch_pgids"]:
                        self._kill(
                            pgid,
                            signal.SIGKILL,
                            process_group=True,
                            label="system_launch_last_resort",
                        )
                    self._signal_once_flags.add("launch_sigkill")

        # 2. Overall bound: if the runner has not exited cleanly after the
        # graceful cancellation + escalation budget, stop launch/proxy groups
        # in a bounded SIGINT->SIGTERM->SIGKILL sequence and finally terminate
        # the runner itself as a last resort (partial metadata is still saved).
        overall_deadline = (
            (self.interrupt_started_monotonic or now)
            + (0.5 if force_escalation else self.cli_cancel_grace_s)
            + self.escalation_grace_s
            + self.runner_grace_s
        )
        if now >= overall_deadline:
            if "overall_launch_sigint" not in self._signal_once_flags:
                for pgid in sorted(self.tracked_launch_pgids | set(targets["launch_pgids"])):
                    self._kill(pgid, signal.SIGINT, process_group=True, label="overall_launch_stop")
                for pgid in sorted(self.tracked_proxy_pgids | set(targets["proxy_pgids"])):
                    self._kill(pgid, signal.SIGINT, process_group=True, label="overall_proxy_stop")
                self._signal_once_flags.add("overall_launch_sigint")
                self._stage_times["overall_launch_sigterm"] = now + self.escalation_grace_s
            elif now >= self._stage_times.get("overall_launch_sigterm", float("inf")):
                if "overall_launch_sigterm" not in self._signal_once_flags:
                    for pgid in sorted(self.tracked_launch_pgids | set(targets["launch_pgids"])):
                        self._kill(
                            pgid,
                            signal.SIGTERM,
                            process_group=True,
                            label="overall_launch_escalation",
                        )
                    for pgid in sorted(self.tracked_proxy_pgids | set(targets["proxy_pgids"])):
                        self._kill(
                            pgid,
                            signal.SIGTERM,
                            process_group=True,
                            label="overall_proxy_escalation",
                        )
                    self._signal_once_flags.add("overall_launch_sigterm")
                    self._stage_times["overall_launch_sigkill"] = now + self.escalation_grace_s
                elif (
                    now >= self._stage_times.get("overall_launch_sigkill", float("inf"))
                    and "overall_launch_sigkill" not in self._signal_once_flags
                ):
                    for pgid in sorted(self.tracked_launch_pgids | set(targets["launch_pgids"])):
                        self._kill(
                            pgid,
                            signal.SIGKILL,
                            process_group=True,
                            label="overall_launch_last_resort",
                        )
                    for pgid in sorted(self.tracked_proxy_pgids | set(targets["proxy_pgids"])):
                        self._kill(
                            pgid,
                            signal.SIGKILL,
                            process_group=True,
                            label="overall_proxy_last_resort",
                        )
                    self._signal_once_flags.add("overall_launch_sigkill")
                    self._stage_times["runner_sigkill"] = now + self.escalation_grace_s
            elif (
                now >= self._stage_times.get("runner_sigkill", float("inf"))
                and "runner_sigkill" not in self._signal_once_flags
            ):
                for pid in sorted(self.tracked_cli_pids | set(targets["cli_pids"])):
                    self._kill(pid, signal.SIGKILL, label="overall_cli_last_resort")
                self._kill(runner_pid, signal.SIGKILL, label="runner_last_resort")
                self._signal_once_flags.add("runner_sigkill")

    # ------------------------------------------------------------ metadata
    def _interrupt_metadata(self, runner_returncode: int | None) -> dict[str, Any]:
        active_dirs = active_attempt_run_dirs(self.run_root, self.started_epoch)
        partial = [_partial_metadata(path) for path in active_dirs[-3:]]
        attempt_records: list[dict[str, Any]] = []
        if self.run_root is not None and (self.run_root / "attempts").is_dir():
            for record_path in sorted((self.run_root / "attempts").glob("*.json")):
                if str(record_path) in self.existing_records_at_interrupt:
                    continue
                record = _safe_json(record_path, None)
                if not isinstance(record, dict):
                    continue
                snapshot = record.get("behavior_tree_snapshot")
                if not isinstance(snapshot, dict):
                    snapshot = {}
                attempt_records.append(
                    {
                        "path": str(record_path),
                        "episode_id": str(record.get("episode_id", "") or ""),
                        "attempt": record.get("attempt"),
                        "status": record.get("status"),
                        "episode_outcome": record.get("episode_outcome"),
                        "outcome_category": record.get("outcome_category"),
                        "failure_category": record.get("failure_category"),
                        "trace_path": str(record.get("result", {}).get("trace_path", "") or "")
                        if isinstance(record.get("result"), dict)
                        else "",
                        "trace_path_exists": bool(record.get("trace_path_exists", False)),
                        "independent_evaluation_path": str(
                            record.get("independent_evaluation_path", "") or ""
                        ),
                        "behavior_tree_snapshot": {
                            key: snapshot.get(key)
                            for key in ("available", "task_id", "tree_status", "message")
                        },
                    }
                )
        return {
            "schema_version": 1,
            "event": "supervisor_interruption",
            **_supervisor_identity(),
            "interruption_requested": self.pending_signal is not None,
            "signal": (
                signal.Signals(self.pending_signal).name
                if self.pending_signal is not None
                else None
            ),
            "reason": self.interrupt_reason
            or (
                "outer SIGINT/SIGTERM/SIGHUP delivered to supervisor"
                if self.pending_signal is not None
                else ""
            ),
            "signals_received": list(self.signals_received),
            "started_at_utc": self.started_wall_utc,
            "interrupt_started_at_utc": self.interrupt_started_utc,
            "finished_at_utc": _utc_now(),
            "runner_pid": self.runner_process.pid if self.runner_process else None,
            "runner_returncode": runner_returncode,
            "runner_args": list(self.runner_args),
            "run_root": str(self.run_root) if self.run_root else None,
            "actions": list(self.actions),
            "active_attempt_dirs_at_interrupt": list(self.active_dirs_at_interrupt),
            "partial_metadata": partial,
            "attempt_records": attempt_records,
        }

    def _patch_interrupted_records(self, metadata: dict[str, Any]) -> list[str]:
        if self.run_root is None or self.pending_signal is None:
            return []
        patched: list[str] = []
        existing_before = self.existing_records_at_interrupt
        # Patch newly written attempt records that were not present at the
        # moment the outer interruption arrived.  Preserve raw values.
        for path in sorted((self.run_root / "attempts").glob("*.json")):
            if str(path) in existing_before:
                continue
            record = _safe_json(path, None)
            if not isinstance(record, dict):
                continue
            if record.get("outcome_category") == "infrastructure_interruption":
                if "supervisor_interruption" not in record:
                    record["supervisor_interruption"] = metadata
                    _write_json_atomic(path, record)
                    episode_id = str(record.get("episode_id", "") or "")
                    if episode_id:
                        case_path = self.run_root / "cases" / f"{episode_id}.json"
                        if case_path.is_file():
                            case_record = _safe_json(case_path, None)
                            if isinstance(case_record, dict):
                                case_record["supervisor_interruption"] = metadata
                                _write_json_atomic(case_path, case_record)
                    patched.append(str(path))
                continue
            original = {
                "outcome_category": record.get("outcome_category"),
                "status": record.get("status"),
                "episode_outcome": record.get("episode_outcome"),
                "task_success": record.get("task_success"),
                "expected_outcome_satisfied": record.get("expected_outcome_satisfied"),
                "failure_category": record.get("failure_category"),
            }
            record["raw_pre_supervisor_outcome"] = original
            record["outcome_category"] = "infrastructure_interruption"
            record["status"] = "interrupted"
            record["episode_outcome"] = "interrupted"
            record["task_success"] = False
            record.setdefault("independent_task_success", False)
            record["expected_outcome_satisfied"] = False
            if record.get("failure_category") in (None, "OTHER"):
                record["failure_category"] = "OTHER"
            secondaries = list(record.get("secondary_failure_categories") or [])
            if "SUPERVISOR_SIGNAL_INTERRUPTION" not in secondaries:
                secondaries.append("SUPERVISOR_SIGNAL_INTERRUPTION")
            record["secondary_failure_categories"] = secondaries
            record["supervisor_interruption"] = metadata
            _write_json_atomic(path, record)
            patched.append(str(path))
            episode_id = str(record.get("episode_id", "") or "")
            if episode_id:
                case_path = self.run_root / "cases" / f"{episode_id}.json"
                if case_path.is_file():
                    _write_json_atomic(case_path, record)
        # Preserve partial metadata even if the runner never wrote an attempt
        # record (for example last-resort termination before its finally block).
        for attempt_dir in active_attempt_run_dirs(self.run_root, self.started_epoch):
            record_path = attempt_dir / "attempt_interruption_partial.json"
            if not record_path.exists():
                _write_json_atomic(record_path, metadata)
        return patched

    def _cli_result_terminal(self) -> bool:
        if self.run_root is None:
            return False
        for attempt_dir in active_attempt_run_dirs(self.run_root, self.started_epoch):
            cli_result = attempt_dir / "cli_result.json"
            if not cli_result.is_file():
                continue
            payload = _safe_json(cli_result, {})
            if isinstance(payload, dict) and str(payload.get("status", "") or ""):
                return True
        return False

    def _refresh_summary(self) -> None:
        manifest = None
        for index, value in enumerate(self.runner_args):
            if value == "--manifest" and index + 1 < len(self.runner_args):
                manifest = self.runner_args[index + 1]
            elif value.startswith("--manifest="):
                manifest = value.split("=", 1)[1]
        if not manifest or self.runner_script.name != DEFAULT_RUNNER.name:
            return
        manifest_path = Path(manifest)
        if not manifest_path.is_absolute():
            manifest_path = self.repo_root / manifest_path
        if not manifest_path.is_file():
            return
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(self.runner_script),
                    "summary",
                    "--manifest",
                    str(manifest_path),
                    "--run-root",
                    str(self.run_root),
                    "--write",
                ],
                cwd=str(self.repo_root),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=60.0,
                check=False,
            )
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _alive(pid: int, *, process_group: bool = False) -> bool:
        try:
            if process_group:
                os.killpg(int(pid), 0)
            else:
                os.kill(int(pid), 0)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _cleanup_tracked_children(self) -> None:
        if self.pending_signal is None:
            return
        # Ensure no tracked launch/proxy/CLI process survives after runner exit,
        # with bounded SIGINT->SIGTERM->SIGKILL escalation.
        for sig, wait_s, label in (
            (signal.SIGINT, 2.0, "post_exit_cleanup_int"),
            (signal.SIGTERM, 2.0, "post_exit_cleanup_term"),
            (signal.SIGKILL, 1.0, "post_exit_cleanup_kill"),
        ):
            pgids = [
                pgid
                for pgid in sorted(self.tracked_launch_pgids | self.tracked_proxy_pgids)
                if self._alive(pgid, process_group=True)
            ]
            pids = [pid for pid in sorted(self.tracked_cli_pids) if self._alive(pid)]
            if not pgids and not pids:
                return
            for pgid in pgids:
                self._kill(pgid, sig, process_group=True, label=label)
            for pid in pids:
                self._kill(pid, sig, label=label)
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:
                if not any(
                    self._alive(pgid, process_group=True)
                    for pgid in self.tracked_launch_pgids | self.tracked_proxy_pgids
                ) and not any(self._alive(pid) for pid in self.tracked_cli_pids):
                    return
                time.sleep(0.05)
        # Refresh tracked CLI PIDs if new descendants appeared.
        return

    def run(self) -> int:
        self.install_signal_handlers()
        command = [sys.executable, str(self.runner_script), *self.runner_args]
        self.runner_process = subprocess.Popen(
            command,
            cwd=str(self.repo_root),
            start_new_session=True,
            text=True,
        )
        while True:
            returncode = self.runner_process.poll()
            if returncode is not None:
                break
            now = time.monotonic()
            self._handle_interrupt_actions(now)
            time.sleep(0.1)
        returncode = self.runner_process.returncode
        self._cleanup_tracked_children()
        metadata = self._interrupt_metadata(returncode)
        if self.pending_signal is not None:
            if self.run_root is not None:
                metadata["patched_attempt_records"] = self._patch_interrupted_records(metadata)
                _append_jsonl(self.run_root / "supervisor_events.jsonl", metadata)
                active_dirs = active_attempt_run_dirs(self.run_root, self.started_epoch)
                if active_dirs:
                    _write_json_atomic(active_dirs[-1] / "supervisor_interruption.json", metadata)
                self._refresh_summary()
            if returncode is None:
                returncode = 128 + int(self.pending_signal)
        return int(returncode if returncode is not None else 1)


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Run the bounded benchmark runner under a signal-safe supervisor. "
            "All unrecognized arguments are forwarded to system_benchmark_runner.py."
        ),
        add_help=False,
    )
    parser.add_argument("--supervisor-runner-script", default=str(DEFAULT_RUNNER))
    parser.add_argument("--supervisor-cli-cancel-grace-s", type=float, default=25.0)
    parser.add_argument("--supervisor-escalation-grace-s", type=float, default=10.0)
    parser.add_argument("--supervisor-runner-grace-s", type=float, default=45.0)
    parser.add_argument("--supervisor-interrupt-reason", default="")
    parser.add_argument("-h", "--help", action="store_true")
    known, remaining = parser.parse_known_args(argv)
    while remaining and remaining[0] == "--":
        remaining = remaining[1:]
    return known, remaining


def main(argv: list[str] | None = None) -> int:
    args, runner_args = parse_args(argv)
    if args.help:
        print(
            "usage: benchmark_runner_supervised.py [--supervisor-cli-cancel-grace-s S] "
            "[--supervisor-escalation-grace-s S] [--supervisor-runner-grace-s S] "
            "[--supervisor-interrupt-reason TEXT] -- <system_benchmark_runner.py args>"
        )
        return 0
    supervisor = RunnerSupervisor(
        runner_args,
        runner_script=Path(args.supervisor_runner_script),
        cli_cancel_grace_s=float(args.supervisor_cli_cancel_grace_s),
        escalation_grace_s=float(args.supervisor_escalation_grace_s),
        runner_grace_s=float(args.supervisor_runner_grace_s),
        interrupt_reason=str(args.supervisor_interrupt_reason),
    )
    return supervisor.run()


if __name__ == "__main__":
    raise SystemExit(main())
