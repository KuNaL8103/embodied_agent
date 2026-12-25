"""Unit/dry-run tests for the resumable full-system benchmark runner."""

from __future__ import annotations

import copy
import json
import os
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


def test_force_requalifies_incompatible_manifest_and_preserves_old_attempt(tmp_path):
    manifest = builder.build_qualification_manifest(builder.hash_bindings())
    run_root = tmp_path / "runs"
    episode_id = manifest["episodes"][0]["episode_id"]
    old = _fake_attempt(manifest, episode_id, attempt=1, status="error", task_success=False)
    old["manifest_hash"] = "0" * 64
    runner._write_json(runner._attempt_path(run_root, episode_id, 1), old)
    runner._write_json(runner._case_path(run_root, episode_id), old)
    assert runner.episode_state(manifest, run_root, episode_id)["status"] == (
        "requalification_required"
    )
    selected, skipped = runner.select_episodes(manifest, run_root)
    assert selected == []
    assert any(item["status"] == "requalification_required" for item in skipped)
    selected_force, _ = runner.select_episodes(manifest, run_root, force=True)
    assert [item["episode_id"] for item in selected_force] == [episode_id]
    assert runner.next_attempt_index(run_root, episode_id) == 2
    stored = json.loads(runner._attempt_path(run_root, episode_id, 1).read_text(encoding="utf-8"))
    assert stored["manifest_hash"] == "0" * 64


def test_episode_failure_classification_distinguishes_host_pause_safety_and_other():
    stalled = {
        "status": "ESTOPPED",
        "error_code": "ESTOPPED",
        "message": "emergency stop latched: controller aborted",
    }
    safety = {
        "estop_engaged": True,
        "monitor_estop_engaged": True,
        "message": "joint_state_stale: joint state age 4.14 s wall",
        "monitor_message": "monitor state=ESTOP",
        "active_faults": [],
        "monitor_active_faults": ["monitor_estop_request"],
    }
    category, secondary = runner._classify_episode_failure(
        result_payload=stalled,
        final_safety=safety,
        stall_evidence={"host_stall_detected": False},
    )
    assert category == "HOST_SCHEDULING_STALL"
    assert secondary == ["SAFETY_LATCHED"]

    category, secondary = runner._classify_episode_failure(
        result_payload={"status": "ESTOPPED", "message": "contact latch"},
        final_safety={
            "estop_engaged": True,
            "monitor_estop_engaged": False,
            "message": "emergency stop latched: robot_object_contact",
            "monitor_message": "",
            "active_faults": [],
            "monitor_active_faults": [],
        },
        stall_evidence={"host_stall_detected": False},
    )
    assert category == "SAFETY_LATCHED"
    assert secondary == []

    category, secondary = runner._classify_episode_failure(
        result_payload={"status": "FAILED", "error_code": "PRECONDITION_FAILED"},
        final_safety={"state": "NOMINAL"},
        stall_evidence={"host_stall_detected": False},
    )
    assert category == "OTHER"
    assert secondary == []


def test_host_preflight_assessment_blocks_low_memory_load_stray_and_canary(tmp_path):
    base = {
        "mem_available_mib": 6000.0,
        "swap_total_mib": 4096.0,
        "swap_free_mib": 3000.0,
        "load_average": {"1m": 1.0},
        "logical_cpus": 8,
        "runnable_processes": "1/500",
        "cpu_pressure": {"some_avg10": 1.0},
        "autonomy_processes": [],
        "ollama_loaded_models": {"ok": True, "models": []},
        "scheduler_canary": {"max_gap_s": 0.1},
        "thermal": {"available": False},
    }
    blockers, warnings = runner._preflight_assessment(base)
    assert blockers == []
    assert any("thermal" in item for item in warnings)

    low_memory = dict(base, mem_available_mib=1000.0)
    blockers, _ = runner._preflight_assessment(low_memory)
    assert any(item.startswith("available_memory_low") for item in blockers)

    high_load = dict(base, load_average={"1m": 9.0}, runnable_processes="8/900")
    blockers, _ = runner._preflight_assessment(high_load)
    assert any(item.startswith("host_load_high") for item in blockers)
    assert any(item.startswith("host_runqueue_high") for item in blockers)

    stray = dict(
        base,
        autonomy_processes=[{"pid": 123, "cmdline": "sim_node"}],
        ollama_loaded_models={"ok": True, "models": [{"name": "qwen2.5:1.5b-instruct"}]},
        scheduler_canary={"max_gap_s": 1.2},
    )
    blockers, _ = runner._preflight_assessment(stray)
    assert any(item.startswith("stray_autonomy_or_harness_processes") for item in blockers)
    assert any(item.startswith("stray_loaded_ollama_models") for item in blockers)
    assert any(item.startswith("host_scheduling_stall_canary") for item in blockers)
    assert tmp_path.exists()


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


def test_instruction_submission_metadata_distinguishes_cli_readiness_failures():
    readiness_failure = {
        "status": "FAILED",
        "error_code": "SYSTEM_NOT_READY",
        "task_id": "",
        "trace_id": "",
        "message": "system not ready within 120.0 s",
    }
    assert runner._instruction_was_submitted(readiness_failure) is False
    assert (
        runner._instruction_was_submitted(
            {"status": "FAILED", "error_code": "CLI_ERROR", "task_id": "", "trace_id": ""}
        )
        is False
    )
    assert (
        runner._instruction_was_submitted(
            {"status": "FAILED", "error_code": "GOAL_REJECTED", "task_id": "", "trace_id": ""}
        )
        is False
    )
    assert (
        runner._instruction_was_submitted(
            {"status": "SUCCESS", "error_code": "", "task_id": "task-1", "trace_id": "t"}
        )
        is True
    )
    assert (
        runner._instruction_was_submitted(
            {"status": "ESTOPPED", "error_code": "ESTOPPED", "task_id": "task-1", "trace_id": "t"}
        )
        is True
    )
    assert (
        runner._instruction_was_submitted(
            {"status": "TIMEOUT", "error_code": "CLI_WAIT_TIMEOUT", "task_id": "", "trace_id": ""}
        )
        is True
    )


def test_committed_runtime_profile_is_loaded_and_wired_into_launch_arguments(tmp_path):
    profile = runner.load_runtime_profile(ROOT)
    assert profile["camera_rate_hz"] == 0.25
    assert profile["camera_width"] == 640 and profile["camera_height"] == 480
    assert profile["thread_env"]["OMP_NUM_THREADS"] == "1"
    assert profile["thread_env"]["OPENCV_FOR_THREADS_NUM"] == "1"
    assert profile["thread_env"]["LP_NUM_THREADS"] == "2"
    assert profile["planner_keep_alive"] == "10m"

    episode = {
        "episode_id": "ep",
        "scenario": "basic_pick_place",
        "seed": 1001,
        "configuration": {"planner_model": "qwen2.5:1.5b-instruct"},
    }
    launch = runner.SystemLaunchProcess(episode=episode, run_dir=tmp_path / "run", ros_domain_id=99)
    args = launch.build_launch_arguments(
        eval_mode=True,
        auxiliary_cpus="1,2,3,4,5,6,7",
        safety_core_placement="auto",
        runtime_profile=profile,
    )
    assert args["eval_mode"] == "true"
    assert args["camera_rate"] == 0.25
    assert args["camera_width"] == 640 and args["camera_height"] == 480
    assert args["planner_timeout_s"] == 300.0
    assert args["planner_keep_alive"] == "10m"
    assert args["planner_num_thread"] == 6
    assert args["perception_timeout"] == 420.0
    assert args["scene_timeout"] == 420.0
    assert args["observation_wait_timeout"] == 60.0
    assert args["action_result_timeout_margin_s"] == 10.0
    assert args["executive_tick_period_s"] == 0.02
    assert args["auxiliary_nice"] == 10
    assert args["auxiliary_cpus"] == "1,2,3,4,5,6,7"
    assert args["safety_core_placement"] == "auto"
    assert args["rviz"] == "false"

    env = runner._runtime_subprocess_env(profile)
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["OPENCV_FOR_THREADS_NUM"] == "1"
    assert env["LP_NUM_THREADS"] == "2"


def test_stream_gap_tracker_records_interarrival_gaps_and_summary():
    tracker = runner._StreamGapTracker(threshold_s=0.5)
    tracker.record("/clock", now=10.0)
    tracker.record("/clock", now=10.1)
    tracker.record("/clock", now=11.3)
    tracker.record("/joint_states", now=1.0)
    tracker.record("/joint_states", now=1.02)
    summary = (
        tracker.stream_gap_summary()
        if hasattr(tracker, "stream_gap_summary")
        else tracker.summary()
    )
    assert summary["topics"]["/clock"]["samples"] == 3
    assert summary["topics"]["/clock"]["max_gap_s"] == 1.2
    assert summary["topics"]["/clock"]["gaps_over_0_5s"] == 1
    assert summary["topics"]["/clock"]["gaps_over_1_0s"] == 1
    assert summary["topics"]["/joint_states"]["max_gap_s"] == 0.02
    assert summary["max_gap_s"] == 1.2


def test_fault_probe_guard_and_pre_submission_infrastructure_classification():
    episode = {
        "experimental_conditions": {
            "fault_injection": {
                "injection_type": "temporary_perception_failure",
                "protocol": {"perception_proxy": {"trigger_at": 1, "trigger_count": 1}},
            }
        }
    }
    configured, invoked = runner._fault_probe_invoked(episode, [])
    assert configured is True and invoked is False
    records = [
        {
            "event": "trigger",
            "injected": True,
            "injection_type": "temporary_perception_failure",
        }
    ]
    configured, invoked = runner._fault_probe_invoked(episode, records)
    assert configured is True and invoked is True
    wrong_type = [{"event": "trigger", "injected": True, "injection_type": "invalid_llm_plan"}]
    assert runner._fault_probe_invoked(episode, wrong_type) == (True, False)

    assert runner._pre_submission_infrastructure_failure(
        {"status": "FAILED", "error_code": "SYSTEM_NOT_READY", "task_id": "", "trace_id": ""}
    )
    assert not runner._pre_submission_infrastructure_failure(
        {"status": "FAILED", "error_code": "PRECONDITION_FAILED", "task_id": "", "trace_id": ""}
    )
    assert not runner._pre_submission_infrastructure_failure(
        {"status": "FAILED", "error_code": "SYSTEM_NOT_READY", "task_id": "task-1"}
    )


def test_new_outcome_category_records_honor_retry_policy_and_category_accounting(tmp_path):
    manifest = builder.build_full_system_manifest("smoke", builder.hash_bindings())
    run_root = tmp_path / "runs"
    first = manifest["episodes"][0]["episode_id"]
    second = manifest["episodes"][1]["episode_id"]
    failed_record = _fake_attempt(manifest, first, attempt=1, status="failed", task_success=False)
    failed_record["outcome_category"] = "task_failure"
    runner._write_json(runner._attempt_path(run_root, first, 1), failed_record)
    runner._write_json(runner._case_path(run_root, first), failed_record)
    timeout_record = _fake_attempt(manifest, second, attempt=1, status="error", task_success=False)
    timeout_record["outcome_category"] = "infrastructure_interruption"
    timeout_record["failure_category"] = "HOST_SCHEDULING_STALL"
    runner._write_json(runner._attempt_path(run_root, second, 1), timeout_record)
    runner._write_json(runner._case_path(run_root, second), timeout_record)

    selected, skipped = runner.select_episodes(
        manifest, run_root, retry_failed=True, max_episodes=3
    )
    selected_ids = {item["episode_id"] for item in selected}
    assert first not in selected_ids
    assert any(
        item["episode_id"] == first and "not_retryable_under_policy" in item["reason"]
        for item in skipped
    )
    # The infrastructure retry is selected under error retry_on; not_run episodes fill the batch.
    assert second in selected_ids
    assert len(selected) == 3
    summary = runner.aggregate_run_summary(manifest, run_root)
    categories = summary["aggregation"]["outcome_category_counts"]
    assert categories["task_failure"] == 1
    assert categories["infrastructure_interruption"] == 1
    assert summary["aggregation"]["first_attempt_outcome_category_counts"]["task_failure"] == 1


def test_exception_outcome_category_marks_host_stall_and_secondary_as_infrastructure():
    assert (
        runner._exception_outcome_category(
            "HOST_SCHEDULING_STALL", [], {"host_stall_detected": True}
        )
        == "infrastructure_interruption"
    )
    assert (
        runner._exception_outcome_category("OTHER", ["HOST_SCHEDULING_STALL"], {})
        == "infrastructure_interruption"
    )
    assert (
        runner._exception_outcome_category("OTHER", [], {"host_stall_detected": True})
        == "infrastructure_interruption"
    )
    assert (
        runner._exception_outcome_category("OTHER", [], {"host_stall_detected": False})
        == "task_failure"
    )
    assert (
        runner._exception_outcome_category("OTHER", [], {}, preflight_failure=True)
        == "infrastructure_interruption"
    )


def test_classify_generic_failure_marks_host_stall_primary():
    category, secondary, stall = runner._classify_generic_failure(
        RuntimeError("evaluation client interrupted"),
        launch_process=None,
        log_text="safety monitor scheduling gap observed: 2.5 s",
        scheduler_summary={"max_gap_s": 2.7, "global_stall_detected": True},
    )
    assert category == "HOST_SCHEDULING_STALL"
    assert secondary == ["HOST_SCHEDULING_STALL"]
    assert stall["host_stall_detected"] is True


def test_runner_load_rejects_protocol_invalid_smoke_manifest(tmp_path):
    import embodied_eval.benchmark_manifest as manifest_mod

    manifest = builder.build_full_system_manifest("smoke", builder.hash_bindings())
    bad = copy.deepcopy(manifest)
    bad["episodes"][0]["evaluation_criteria"]["selectors"]["target"]["color"] = "green"
    bad = manifest_mod.finalize_manifest(bad)
    path = tmp_path / "protocol_bad_smoke.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol validation failed"):
        runner._load_manifest_for_cli(
            type("Args", (), {"manifest": str(path), "execution_mode": "development"})(),
            verify_live=False,
        )


def test_proc_stat_parser_handles_spaces_and_parentheses_in_comm():
    raw = Path("/proc/self/stat").read_text(encoding="utf-8")
    expected = runner._parse_proc_stat_ticks(raw)
    assert expected is not None and expected >= 0.0
    close = raw.rfind(")")
    start = raw.find("(")
    modified = raw[: start + 1] + "odd (comm name)" + raw[close:]
    assert runner._parse_proc_stat_ticks(modified) == expected


def test_resource_sampler_uses_post_read_timestamps_and_never_exceeds_host_cpus(monkeypatch):
    sampler = runner._ResourceSampler([12345], period_s=1.0)
    monkeypatch.setattr(sampler, "_descendants", lambda _pid: [111, 222])
    samples = iter([(10.0, 100.0), (20.0, 100.0), (11.0, 105.0), (21.0, 105.0)])
    monkeypatch.setattr(sampler, "_read_proc_ticks", lambda _pid: next(samples))
    first = sampler._sample()
    second = sampler._sample()
    assert first["tree_cpu_cores"] == 0.0
    # Each PID accrued 1 CPU second across a 5 s stalled sampling interval.
    assert second["tree_cpu_cores"] == 0.4
    assert second["tree_cpu_cores"] <= (os.cpu_count() or 1)


def test_ollama_process_matcher_includes_spawned_llama_server_runner():
    assert runner._is_ollama_process("ollama", "/opt/example/.local/bin/ollama serve")
    assert runner._is_ollama_process(
        "llama-server", "/opt/example/.local/opt/lib/ollama/llama-server --model x"
    )
    assert runner._is_ollama_process("python3", "/tmp/ollama/llama-server --port 1")
    assert not runner._is_ollama_process("python3", "python3 scripts/instruction_cli.py")


def test_harness_cpu_mask_excludes_safety_cpu_and_requires_eight_cpus():
    eight = list(range(8))
    assert runner._harness_cpu_mask([1, 2, 3, 4, 5, 6, 7], 0, eight) == [1, 2, 3, 4, 5, 6, 7]
    assert runner._harness_cpu_mask([0, 1, 2, 3, 4, 5, 6, 7], 0, eight) == [1, 2, 3, 4, 5, 6, 7]
    assert runner._harness_cpu_mask([1, 2, 3, 4], 0, eight) == [1, 2, 3, 4]
    assert runner._harness_cpu_mask([0, 1, 2, 3, 4, 5, 6, 7], None, eight) == []
    assert runner._harness_cpu_mask([1, 2, 3], 0, [0, 1, 2, 3]) == []
    assert runner._harness_cpu_mask([1, 2], 0, []) == []


def test_apply_harness_affinity_pins_runner_off_safety_cpu(monkeypatch):
    calls: list[tuple[int, set[int]]] = []

    def fake_affinity(target: int, mask: set[int]) -> None:
        calls.append((target, set(mask)))

    monkeypatch.setattr(runner.os, "sched_setaffinity", fake_affinity)
    report = runner._apply_harness_affinity([1, 2, 3, 4, 5, 6, 7], 0, available_cpus=list(range(8)))
    assert report["enabled"] is True
    assert report["cpus"] == [1, 2, 3, 4, 5, 6, 7]
    assert calls == [(0, {1, 2, 3, 4, 5, 6, 7})]

    calls.clear()
    disabled = runner._apply_harness_affinity([1, 2, 3], 0, available_cpus=[0, 1, 2, 3])
    assert disabled["enabled"] is False
    assert calls == []


def test_runtime_profile_disables_tokenizer_rayon_thread_pool():
    profile = runner.load_runtime_profile(ROOT)
    assert profile["thread_env"]["TOKENIZERS_PARALLELISM"] == "false"
    assert runner._runtime_subprocess_env(profile)["TOKENIZERS_PARALLELISM"] == "false"
