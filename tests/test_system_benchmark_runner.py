"""Unit/dry-run tests for the resumable full-system benchmark runner."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/validation"))
sys.path.insert(0, str(ROOT / "src/embodied_eval"))

import benchmark_manifests as builder  # noqa: E402
import system_benchmark_runner as runner  # noqa: E402

from embodied_eval.benchmark_manifest import ManifestError  # noqa: E402

pytestmark = pytest.mark.unit


def _compat_fields(manifest: dict) -> dict:
    return {
        "manifest_hash": manifest["manifest_hash"],
        "required_software_hash": manifest["required_software_hash"],
        "required_config_hash": manifest["required_config_hash"],
        "required_software_version": manifest["required_software_version"],
    }


def _fake_attempt(
    manifest: dict,
    episode_id: str,
    *,
    attempt: int,
    status: str,
    task_success: bool,
    expected_satisfied: bool | None = None,
) -> dict:
    episode_outcome = (
        "success"
        if task_success
        else ("safe_termination" if status == "safe_termination" else "failed")
    )
    return {
        **_compat_fields(manifest),
        "episode_id": episode_id,
        "attempt": attempt,
        "status": status,
        "episode_outcome": episode_outcome,
        "task_success": task_success,
        "independent_task_success": task_success,
        "expected_outcome_satisfied": (
            task_success if expected_satisfied is None else expected_satisfied
        ),
        "evaluation": {
            "episode_id": episode_id,
            "episode_outcome": episode_outcome,
            "task_success": task_success,
            "expected_outcome_satisfied": (
                task_success if expected_satisfied is None else expected_satisfied
            ),
            "metrics": {},
            "checks": {},
        },
        "wall_seconds": 10.0,
    }


def _write_manifest(tmp_path: Path, manifest: dict) -> Path:
    path = tmp_path / "manifest.json"
    builder.write_manifest(manifest, path)
    return path


def test_runner_dry_run_list_pending_and_bounded_batch_limits(tmp_path, capsys):
    manifest = builder.build_full_system_manifest("smoke", builder.hash_bindings())
    manifest_path = _write_manifest(tmp_path, manifest)
    run_root = tmp_path / "runs"
    code = runner.main(
        [
            "run",
            "--manifest",
            str(manifest_path),
            "--run-root",
            str(run_root),
            "--family",
            "single_object_pick_place",
            "--dry-run",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["total_selected"] == 1  # default bounded batch size 1
    assert payload["max_episodes"] == 1
    assert payload["selected"] == [manifest["episodes"][0]["episode_id"]]
    assert payload["skipped_count"] >= 1
    assert any(item["reason"] == "max_episodes_limit" for item in payload["skipped"])
    assert not run_root.exists() or not (run_root / "attempts").exists()

    code = runner.main(
        [
            "run",
            "--manifest",
            str(manifest_path),
            "--run-root",
            str(run_root),
            "--max-episodes",
            "3",
            "--dry-run",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_selected"] == 3
    assert payload["selected"] == [item["episode_id"] for item in manifest["episodes"][:3]]

    for bad_size in ("0", "4"):
        code = runner.main(
            [
                "run",
                "--manifest",
                str(manifest_path),
                "--run-root",
                str(run_root),
                "--max-episodes",
                bad_size,
                "--dry-run",
            ]
        )
        assert code == 2
        assert "bounded batch" in capsys.readouterr().err

    selected_id = manifest["episodes"][4]["episode_id"]
    code = runner.main(
        [
            "run",
            "--manifest",
            str(manifest_path),
            "--run-root",
            str(run_root),
            "--episode-id",
            selected_id,
            "--list-pending",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["selected"] == [selected_id]
    assert payload["dry_run"] is True

    code = runner.main(
        [
            "list",
            "--manifest",
            str(manifest_path),
            "--run-root",
            str(run_root),
            "--pending",
            "--json",
        ]
    )
    assert code == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] == 12
    assert all(state["status"] == "not_run" for state in listed["states"])


def test_runner_rejects_held_out_use_in_development_mode(tmp_path, capsys):
    standard = builder.build_full_system_manifest("standard", builder.hash_bindings())
    manifest_path = _write_manifest(tmp_path, standard)
    code = runner.main(
        [
            "run",
            "--manifest",
            str(manifest_path),
            "--run-root",
            str(tmp_path / "runs"),
            "--dry-run",
        ]
    )
    assert code == 2
    assert "held-out" in capsys.readouterr().err
    code = runner.main(
        [
            "run",
            "--manifest",
            str(manifest_path),
            "--run-root",
            str(tmp_path / "runs"),
            "--execution-mode",
            "held_out_evaluation",
            "--dry-run",
            "--max-episodes",
            "2",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_selected"] == 2
    known = {ep["episode_id"] for ep in standard["episodes"]}
    assert all(episode_id in known for episode_id in payload["selected"])


def test_runner_resume_retry_accounting_and_attempt_preservation(tmp_path):
    manifest = builder.build_full_system_manifest("smoke", builder.hash_bindings())
    run_root = tmp_path / "runs"
    episodes = manifest["episodes"]
    e_success = episodes[0]["episode_id"]
    e_failed = episodes[1]["episode_id"]
    e_retried = episodes[2]["episode_id"]
    e_requal = episodes[3]["episode_id"]

    runner._write_json(
        runner._attempt_path(run_root, e_success, 1),
        _fake_attempt(manifest, e_success, attempt=1, status="success", task_success=True),
    )
    runner._write_json(
        runner._case_path(run_root, e_success),
        _fake_attempt(manifest, e_success, attempt=1, status="success", task_success=True),
    )
    runner._write_json(
        runner._attempt_path(run_root, e_failed, 1),
        _fake_attempt(manifest, e_failed, attempt=1, status="failed", task_success=False),
    )
    runner._write_json(
        runner._case_path(run_root, e_failed),
        _fake_attempt(manifest, e_failed, attempt=1, status="failed", task_success=False),
    )
    failed_first = _fake_attempt(
        manifest, e_retried, attempt=1, status="failed", task_success=False
    )
    success_retry = _fake_attempt(
        manifest, e_retried, attempt=2, status="success", task_success=True
    )
    runner._write_json(runner._attempt_path(run_root, e_retried, 1), failed_first)
    runner._write_json(runner._attempt_path(run_root, e_retried, 2), success_retry)
    runner._write_json(runner._case_path(run_root, e_retried), success_retry)
    incompatible = _fake_attempt(manifest, e_requal, attempt=1, status="success", task_success=True)
    incompatible["manifest_hash"] = "0" * 64
    runner._write_json(runner._attempt_path(run_root, e_requal, 1), incompatible)
    runner._write_json(runner._case_path(run_root, e_requal), incompatible)

    state = runner.episode_state(manifest, run_root, e_retried)
    assert state["first_attempt_status"] == "failed"
    assert state["status"] == "success"
    assert state["attempt_count"] == 2
    assert runner.episode_state(manifest, run_root, e_requal)["status"] == (
        "requalification_required"
    )
    assert len(runner.list_attempt_records(run_root, e_retried)) == 2
    assert runner.next_attempt_index(run_root, e_retried) == 3
    assert runner.next_attempt_index(run_root, e_success) == 2

    selected, skipped = runner.select_episodes(manifest, run_root, max_episodes=3)
    assert len(selected) == 3  # remaining not_run (12 - 4)
    assert e_success not in {item["episode_id"] for item in selected}
    assert e_failed not in {item["episode_id"] for item in selected}
    assert e_retried not in {item["episode_id"] for item in selected}
    assert e_requal not in {item["episode_id"] for item in selected}
    assert any(
        item["episode_id"] == e_requal and "requalification_required" in item["reason"]
        for item in skipped
    )
    assert any(
        item["episode_id"] == e_failed and item["reason"].startswith("failed_requires")
        for item in skipped
    )

    selected_retry, _ = runner.select_episodes(
        manifest, run_root, retry_failed=True, max_episodes=3
    )
    selected_retry_ids = [item["episode_id"] for item in selected_retry]
    assert e_failed in selected_retry_ids
    assert len(selected_retry_ids) <= 3
    assert e_retried not in selected_retry_ids
    assert e_success not in selected_retry_ids
    # A second exhausted attempt prevents automatic retry under retry policy.
    second_failed = _fake_attempt(
        manifest, e_failed, attempt=2, status="failed", task_success=False
    )
    runner._write_json(runner._attempt_path(run_root, e_failed, 2), second_failed)
    runner._write_json(runner._case_path(run_root, e_failed), second_failed)
    selected_retry, skipped_retry = runner.select_episodes(
        manifest, run_root, retry_failed=True, max_episodes=3
    )
    assert e_failed not in {item["episode_id"] for item in selected_retry}
    assert any(
        item["episode_id"] == e_failed and "retry_policy_exhausted" in item["reason"]
        for item in skipped_retry
    )
    selected_force, _ = runner.select_episodes(manifest, run_root, force=True, max_episodes=3)
    assert {item["episode_id"] for item in selected_force} >= {e_success, e_failed, e_retried}

    summary = runner.aggregate_run_summary(manifest, run_root)
    assert summary["complete"] is False
    assert summary["total_episodes"] == 12
    assert summary["status_counts"]["success"] == 2
    assert summary["status_counts"]["failed"] == 1
    assert summary["status_counts"]["requalification_required"] == 1
    assert summary["status_counts"]["not_run"] == 8
    aggregation = summary["aggregation"]
    assert aggregation["denominators"]["scheduled_episodes"] == 12
    assert aggregation["denominators"]["evaluated_episodes"] == 3
    assert aggregation["denominators"]["not_run_episodes"] == 9
    assert aggregation["end_to_end"]["first_attempt_task_success"]["numerator"] == 1
    assert aggregation["end_to_end"]["final_task_success"]["numerator"] == 2
    assert aggregation["retry_accounting"]["episodes_with_retries"] == 2
    assert aggregation["aggregation_status"] == "PARTIAL"

    runner._write_json(run_root / "summary.json", summary)
    saved = json.loads((run_root / "summary.json").read_text(encoding="utf-8"))
    assert saved["total_episodes"] == 12
    # Unique attempt paths never overwrite an existing attempt file.
    first_path = runner._unique_attempt_path(run_root, "unique_episode", 1)
    runner._write_json(first_path, {"attempt": 1})
    second_path = runner._unique_attempt_path(run_root, "unique_episode", 1)
    assert second_path != first_path
    assert first_path.is_file()


def test_runner_summary_cli_and_manifest_tamper_rejection(tmp_path, capsys):
    manifest = builder.build_qualification_manifest(builder.hash_bindings())
    manifest_path = _write_manifest(tmp_path, manifest)
    run_root = tmp_path / "runs"
    code = runner.main(
        [
            "run",
            "--manifest",
            str(manifest_path),
            "--run-root",
            str(run_root),
            "--dry-run",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_selected"] == 1
    code = runner.main(
        [
            "summary",
            "--manifest",
            str(manifest_path),
            "--run-root",
            str(run_root),
        ]
    )
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["aggregation"]["aggregation_status"] == "NOT_RUN"
    assert summary["manifest_id"] == "system_integration_qualification_v1"
    tampered = copy.deepcopy(manifest)
    tampered["episodes"][0]["instruction"] = "Do something else."
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    code = runner.main(
        [
            "run",
            "--manifest",
            str(tampered_path),
            "--run-root",
            str(run_root),
            "--dry-run",
        ]
    )
    assert code == 2
    assert "manifest_hash mismatch" in capsys.readouterr().err
    with pytest.raises(ManifestError):
        runner._load_manifest_for_cli(
            type(
                "Args",
                (),
                {"manifest": str(tampered_path), "execution_mode": "development"},
            )(),
            verify_live=False,
        )
