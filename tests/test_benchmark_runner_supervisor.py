"""Unit/integration tests for the signal-safe benchmark runner supervisor."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_runner_supervised as supervisor_mod  # noqa: E402

pytestmark = pytest.mark.unit


def _write_fake_cli(path: Path, marker_dir: Path, *, ignore_sigint: bool = False) -> None:
    text = textwrap.dedent(
        f"""
        import json, signal, sys, time
        from pathlib import Path
        marker = Path({str(marker_dir)!r})
        signals = []
        def record(name):
            signals.append(name)
            (marker / 'cli_signals.json').write_text(json.dumps(signals))
        def on_int(signum, frame):
            record('SIGINT')
            if {ignore_sigint!r}:
                return
            time.sleep(0.05)
            (marker / 'cli_exit.json').write_text(json.dumps({{'status': 'CANCELLED'}}))
            raise SystemExit(7)
        def on_term(signum, frame):
            record('SIGTERM')
            (marker / 'cli_exit.json').write_text(json.dumps({{'status': 'CANCELLED'}}))
            raise SystemExit(7)
        signal.signal(signal.SIGINT, on_int)
        signal.signal(signal.SIGTERM, on_term)
        (marker / 'cli_started.json').write_text(json.dumps({{'pid': __import__('os').getpid()}}))
        while True:
            time.sleep(0.05)
        """
    )
    path.write_text(text, encoding="utf-8")


def _write_fake_runner(path: Path, marker_dir: Path, *, launch_mode: bool = False) -> None:
    if launch_mode:
        runner_body = f"""
        import json, os, signal, subprocess, sys, time
        from pathlib import Path
        marker = Path({str(marker_dir)!r})
        run_root = Path(sys.argv[sys.argv.index('--run-root') + 1])
        attempt_dir = run_root / 'attempt_runs' / 'ep_startup' / 'attempt_01_fake'
        (attempt_dir / 'logs').mkdir(parents=True, exist_ok=True)
        (attempt_dir / 'logs' / 'system_launch.log').write_text('launch log\\n')
        signals_seen = []
        def on_signal(signum, frame):
            signals_seen.append(signal.Signals(signum).name)
            (marker / 'runner_signals.json').write_text(json.dumps(signals_seen))
        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)
        launch_script = marker / 'system.launch.py'
        launch_proc = subprocess.Popen(
            [sys.executable, str(launch_script), 'ros2', 'launch', 'system.launch.py'],
            start_new_session=True,
        )
        time.sleep(0.25)
        (marker / 'launch_started.json').write_text(json.dumps({{'pid': launch_proc.pid}}))
        launch_proc.wait()
        record = {{
            'episode_id': 'ep_startup',
            'attempt': 1,
            'outcome_category': 'task_failure',
            'status': 'error',
            'episode_outcome': 'error',
            'task_success': False,
            'failure_category': 'OTHER',
        }}
        (run_root / 'attempts').mkdir(parents=True, exist_ok=True)
        (run_root / 'cases').mkdir(parents=True, exist_ok=True)
        (run_root / 'attempts' / 'ep_startup__attempt_01.json').write_text(json.dumps(record))
        (run_root / 'cases' / 'ep_startup.json').write_text(json.dumps(record))
        (marker / 'runner_done.json').write_text(json.dumps({{'returncode': 0}}))
        """
    else:
        runner_body = f"""
        import json, os, signal, subprocess, sys, time
        from pathlib import Path
        marker = Path({str(marker_dir)!r})
        run_root = Path(sys.argv[sys.argv.index('--run-root') + 1])
        attempt_dir = run_root / 'attempt_runs' / 'ep_startup' / 'attempt_01_fake'
        (attempt_dir / 'logs').mkdir(parents=True, exist_ok=True)
        (attempt_dir / 'logs' / 'system_launch.log').write_text('launch log\\n')
        (attempt_dir / 'operator_marker.txt').write_text('partial')
        signals_seen = []
        def on_signal(signum, frame):
            signals_seen.append(signal.Signals(signum).name)
            (marker / 'runner_signals.json').write_text(json.dumps(signals_seen))
        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)
        cli_script = marker / 'instruction_cli.py'
        cli = subprocess.Popen([sys.executable, str(cli_script)], start_new_session=False)
        (marker / 'runner_started.json').write_text(json.dumps({{'cli_pid': cli.pid, 'runner_pid': os.getpid()}}))
        cli.wait(timeout=30)
        record = {{
            'episode_id': 'ep_startup',
            'attempt': 1,
            'outcome_category': 'task_failure',
            'status': 'error',
            'episode_outcome': 'error',
            'task_success': False,
            'expected_outcome_satisfied': False,
            'failure_category': 'OTHER',
        }}
        (run_root / 'attempts').mkdir(parents=True, exist_ok=True)
        (run_root / 'cases').mkdir(parents=True, exist_ok=True)
        (run_root / 'attempts' / 'ep_startup__attempt_01.json').write_text(json.dumps(record))
        (run_root / 'cases' / 'ep_startup.json').write_text(json.dumps(record))
        (marker / 'runner_done.json').write_text(json.dumps({{'returncode': 0}}))
        """
    path.write_text(textwrap.dedent(runner_body), encoding="utf-8")


def _wait_for(path: Path, timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {path}")


def test_supervisor_sigterm_cancels_cli_and_classifies_infrastructure_metadata(tmp_path):
    marker = tmp_path / "marker"
    marker.mkdir()
    run_root = tmp_path / "runs"
    fake_cli = marker / "instruction_cli.py"
    _write_fake_cli(fake_cli, marker)
    fake_runner = tmp_path / "fake_runner.py"
    _write_fake_runner(fake_runner, marker)
    proc = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "scripts/benchmark_runner_supervised.py"),
            "--supervisor-runner-script",
            str(fake_runner),
            "--supervisor-cli-cancel-grace-s",
            "3",
            "--supervisor-escalation-grace-s",
            "1",
            "--supervisor-runner-grace-s",
            "5",
            "--supervisor-interrupt-reason",
            "maintenance_timeout_test",
            "--",
            "run",
            "--run-root",
            str(run_root),
        ],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait_for(marker / "cli_started.json")
    t0 = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    out, err = proc.communicate(timeout=15)
    assert proc.returncode == 0, (out, err)
    assert time.monotonic() - t0 < 12
    assert json.loads((marker / "cli_signals.json").read_text()) == ["SIGINT"]
    assert not (marker / "runner_signals.json").exists()
    record_path = run_root / "attempts" / "ep_startup__attempt_01.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["outcome_category"] == "infrastructure_interruption"
    assert record["status"] == "interrupted"
    assert record["episode_outcome"] == "interrupted"
    assert record["raw_pre_supervisor_outcome"]["outcome_category"] == "task_failure"
    assert record["supervisor_interruption"]["signal"] == "SIGTERM"
    assert record["supervisor_interruption"]["reason"] == "maintenance_timeout_test"
    assert record["supervisor_interruption"]["supervisor_script"] == (
        "scripts/benchmark_runner_supervised.py"
    )
    assert len(record["supervisor_interruption"]["supervisor_sha256"]) == 64
    assert "SUPERVISOR_SIGNAL_INTERRUPTION" in record["secondary_failure_categories"]
    case = json.loads((run_root / "cases" / "ep_startup.json").read_text(encoding="utf-8"))
    assert case["outcome_category"] == "infrastructure_interruption"
    events = [
        json.loads(line)
        for line in (run_root / "supervisor_events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert events and events[-1]["event"] == "supervisor_interruption"
    assert events[-1]["partial_metadata"]
    assert events[-1]["active_attempt_dirs_at_interrupt"] == [
        str(run_root / "attempt_runs" / "ep_startup" / "attempt_01_fake")
    ]
    assert events[-1]["attempt_records"]
    assert events[-1]["attempt_records"][0]["path"].endswith("ep_startup__attempt_01.json")
    assert "behavior_tree_snapshot" in events[-1]["attempt_records"][0]
    active_dir = run_root / "attempt_runs" / "ep_startup" / "attempt_01_fake"
    assert (active_dir / "operator_marker.txt").is_file()
    assert (active_dir / "logs" / "system_launch.log").is_file()
    assert (active_dir / "supervisor_interruption.json").is_file()
    assert (active_dir / "attempt_interruption_partial.json").is_file()
    actions = [
        item["action"] + ":" + str(item.get("signal", "")) + ":" + str(item.get("label", ""))
        for item in events[-1]["actions"]
    ]
    assert any("instruction_cli_graceful_cancel" in item for item in actions)


def test_supervisor_escalates_sigint_to_sigterm_for_stuck_cli(tmp_path):
    marker = tmp_path / "marker"
    marker.mkdir()
    run_root = tmp_path / "runs"
    _write_fake_cli(marker / "instruction_cli.py", marker, ignore_sigint=True)
    fake_runner = tmp_path / "fake_runner.py"
    _write_fake_runner(fake_runner, marker)
    proc = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "scripts/benchmark_runner_supervised.py"),
            "--supervisor-runner-script",
            str(fake_runner),
            "--supervisor-cli-cancel-grace-s",
            "0.4",
            "--supervisor-escalation-grace-s",
            "0.4",
            "--supervisor-runner-grace-s",
            "3",
            "--",
            "run",
            "--run-root",
            str(run_root),
        ],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait_for(marker / "cli_started.json")
    proc.send_signal(signal.SIGTERM)
    out, err = proc.communicate(timeout=15)
    assert proc.returncode == 0, (out, err)
    assert json.loads((marker / "cli_signals.json").read_text()) == ["SIGINT", "SIGTERM"]
    assert not (marker / "runner_signals.json").exists()
    record = json.loads(
        (run_root / "attempts" / "ep_startup__attempt_01.json").read_text(encoding="utf-8")
    )
    assert record["outcome_category"] == "infrastructure_interruption"
    actions = [
        item["action"] + ":" + str(item.get("signal", "")) + ":" + str(item.get("label", ""))
        for item in record["supervisor_interruption"]["actions"]
    ]
    assert any("instruction_cli_graceful_cancel" in item and "SIGINT" in item for item in actions)
    assert any("instruction_cli_escalation" in item and "SIGTERM" in item for item in actions)


def test_supervisor_startup_interrupt_stops_launch_process_group_gracefully(tmp_path):
    marker = tmp_path / "marker"
    marker.mkdir()
    run_root = tmp_path / "runs"
    launch_script = marker / "system.launch.py"
    launch_script.write_text(
        textwrap.dedent(
            f"""
            import json, signal, time
            from pathlib import Path
            marker = Path({str(marker)!r})
            signals = []
            def on_int(signum, frame):
                signals.append('SIGINT')
                (marker / 'launch_signals.json').write_text(json.dumps(signals))
                raise SystemExit(0)
            signal.signal(signal.SIGINT, on_int)
            (marker / 'launch_started.json').write_text(json.dumps({{'pid': __import__('os').getpid()}}))
            while True:
                time.sleep(0.05)
            """
        ),
        encoding="utf-8",
    )
    fake_runner = tmp_path / "fake_runner.py"
    _write_fake_runner(fake_runner, marker, launch_mode=True)
    proc = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "scripts/benchmark_runner_supervised.py"),
            "--supervisor-runner-script",
            str(fake_runner),
            "--supervisor-cli-cancel-grace-s",
            "1",
            "--supervisor-escalation-grace-s",
            "1",
            "--supervisor-runner-grace-s",
            "3",
            "--",
            "run",
            "--run-root",
            str(run_root),
        ],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait_for(marker / "launch_started.json")
    proc.send_signal(signal.SIGTERM)
    out, err = proc.communicate(timeout=15)
    assert proc.returncode == 0, (out, err)
    assert json.loads((marker / "launch_signals.json").read_text()) == ["SIGINT"]
    assert not (marker / "runner_signals.json").exists()
    record = json.loads(
        (run_root / "attempts" / "ep_startup__attempt_01.json").read_text(encoding="utf-8")
    )
    assert record["outcome_category"] == "infrastructure_interruption"
    assert record["status"] == "interrupted"


def test_supervisor_parse_wrapper_args_and_run_root_resolution(tmp_path):
    manifest = {
        "manifest_hash": "abc123",
        "artifact_locations": {
            "runs_root": "artifacts/benchmarks/runs/{manifest_hash}",
        },
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    run_root = supervisor_mod.parse_runner_run_root(
        ["run", "--manifest", str(manifest_path)], repo_root=tmp_path
    )
    assert run_root == tmp_path / "artifacts/benchmarks/runs/abc123"
    args, remaining = supervisor_mod.parse_args(
        [
            "--supervisor-cli-cancel-grace-s",
            "1.5",
            "--supervisor-interrupt-reason",
            "outer",
            "run",
            "--run-root",
            "/tmp/example",
        ]
    )
    assert args.supervisor_cli_cancel_grace_s == 1.5
    assert args.supervisor_interrupt_reason == "outer"
    assert remaining == ["run", "--run-root", "/tmp/example"]
    args_sep, remaining_sep = supervisor_mod.parse_args(
        ["--supervisor-escalation-grace-s", "2", "--", "list", "--pending"]
    )
    assert args_sep.supervisor_escalation_grace_s == 2.0
    assert remaining_sep == ["list", "--pending"]


def test_supervisor_active_attempt_dirs_excludes_old_sessions(tmp_path):
    run_root = tmp_path / "runs"
    old_dir = run_root / "attempt_runs" / "old_ep" / "attempt_01_old"
    new_dir = run_root / "attempt_runs" / "new_ep" / "attempt_01_new"
    old_dir.mkdir(parents=True)
    new_dir.mkdir(parents=True)
    old_time = time.time() - 3600
    os.utime(old_dir, (old_time, old_time))
    os.utime(old_dir.parent, (old_time, old_time))
    started_epoch = time.time() - 5
    active = supervisor_mod.active_attempt_run_dirs(run_root, started_epoch)
    assert active == [new_dir]


def test_supervisor_identity_records_outer_wrapper_hash():
    import hashlib

    identity = supervisor_mod._supervisor_identity()
    assert identity["supervisor_script"] == "scripts/benchmark_runner_supervised.py"
    expected = hashlib.sha256(
        (ROOT / "scripts/benchmark_runner_supervised.py").read_bytes()
    ).hexdigest()
    assert identity["supervisor_sha256"] == expected
