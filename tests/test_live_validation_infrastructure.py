"""Unit/dry-run tests for frozen live-family manifest and resumable runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/validation"))
sys.path.insert(0, str(ROOT / "src/embodied_eval"))

from skills_live_family_manifest import (  # noqa: E402
    CALIBRATION_SEEDS,
    HOLD_OUT,
    PILOT_CASES,
    build_family_manifest,
    canonical_hash,
    software_fingerprint,
    verify_manifest_payload,
    write_frozen_manifest,
)
from skills_live_family_runner import (  # noqa: E402
    aggregate_summary,
    episode_state,
    select_episodes,
)
from skills_live_family_runner import main as runner_main  # noqa: E402

pytestmark = pytest.mark.unit


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _fake_record(manifest: dict, case: dict, *, attempt: int, status: str) -> dict:
    return {
        "episode_id": case["episode_id"],
        "family": case["family"],
        "scenario": case["scenario"],
        "seed": case["seed"],
        "manifest_hash": manifest["manifest_hash"],
        "software_version": manifest["software_version"],
        "attempt": attempt,
        "status": status,
        "failure_stage": None if status == "success" else "skill_execution",
        "evaluation": {
            "success": status == "success",
            "evaluator": "embodied_eval.manipulation_metrics",
        },
        "case_wall_s": 1.0,
    }


def test_frozen_family_manifest_counts_seeds_and_hash():
    manifest = build_family_manifest()
    verification = verify_manifest_payload(manifest)
    assert verification["total_episodes"] == 80
    counts = verification["family_counts"]
    assert counts["container_pick_place"] == 30
    assert counts["relative_placement"] == 10
    assert counts["two_block_stack"] == 10
    assert counts["three_block_stack"] == 10
    assert counts["push_region"] == 10
    assert counts["grasp_slip_stress"] == 10
    assert manifest["figures"]["nominal_family_episode_count"] == 70
    assert manifest["figures"]["slip_experiment_episode_count"] == 10
    container = [case for case in manifest["cases"] if case["family"] == "container_pick_place"]
    assert sum(1 for case in container if case["target"]["shapes"] == ["box"]) == 16
    assert sum(1 for case in container if case["target"]["shapes"] == ["cylinder"]) == 14
    # All episodes development-only and separated from pilot/calibration cases.
    ids = set()
    for case in manifest["cases"]:
        assert case["episode_id"] not in ids
        ids.add(case["episode_id"])
        seed = int(case["seed"])
        assert 1001 <= seed <= 1060
        assert seed not in HOLD_OUT
        assert seed not in CALIBRATION_SEEDS
        assert (case["scenario"], seed) not in PILOT_CASES
        assert case["post_manipulation_queries"]
        assert case["sequence"]
        assert case["evaluation"]["selectors"]
        assert float(case["deadline_s"]) > 0.0
    # Deterministic across builds.
    assert build_family_manifest()["manifest_hash"] == manifest["manifest_hash"]
    assert (
        canonical_hash({k: v for k, v in manifest.items() if k != "manifest_hash"})
        == manifest["manifest_hash"]
    )
    fingerprint = software_fingerprint(manifest)
    assert fingerprint["compatible"] is True, fingerprint


def test_manifest_tamper_detection_and_freeze_archive(tmp_path):
    manifest = build_family_manifest()
    tampered = json.loads(json.dumps(manifest))
    tampered["cases"][0]["seed"] = 1011  # pilot-contaminated seed
    with pytest.raises(RuntimeError):
        verify_manifest_payload(tampered)
    path = tmp_path / "manifest/frozen_manifest.json"
    first = write_frozen_manifest(manifest, path)
    assert first["written"] is True
    unchanged = write_frozen_manifest(manifest, path)
    assert unchanged["written"] is False and unchanged["unchanged"] is True
    changed = build_family_manifest()
    changed["cases"][0]["description"] += " (changed)"
    changed["manifest_hash"] = canonical_hash(
        {k: v for k, v in changed.items() if k != "manifest_hash"}
    )
    with pytest.raises(RuntimeError):
        write_frozen_manifest(changed, path, replace=False)
    replaced = write_frozen_manifest(changed, path, replace=True)
    assert replaced["written"] is True
    assert replaced["previous_manifest_hash"] == manifest["manifest_hash"]
    assert (
        tmp_path / "manifest/archive" / f"frozen_manifest_{manifest['manifest_hash']}.json"
    ).is_file()
    assert (tmp_path / "manifest/manifest_history.jsonl").is_file()
    # Original manifest file was not silently overwritten before explicit replace.
    archived = json.loads(
        (
            tmp_path / "manifest/archive" / f"frozen_manifest_{manifest['manifest_hash']}.json"
        ).read_text()
    )
    assert archived["manifest_hash"] == manifest["manifest_hash"]


def test_runner_selection_resume_retry_and_accounting(tmp_path):
    manifest = build_family_manifest()
    run_root = tmp_path / "run"
    cases = manifest["cases"]
    by_family = {spec["family"]: spec for spec in manifest["families"]}
    assert len(by_family["container_pick_place"]["episode_ids"]) == 30

    selected, skipped = select_episodes(manifest, run_root)
    assert len(selected) == 80 and not skipped
    selected, skipped = select_episodes(
        manifest, run_root, families=["container_pick_place"], max_episodes=3
    )
    assert [c["episode_id"] for c in selected] == by_family["container_pick_place"]["episode_ids"][
        :3
    ]
    assert any(item["reason"] == "max_episodes_limit" for item in skipped)
    selected, _ = select_episodes(
        manifest, run_root, episode_ids=[cases[5]["episode_id"], cases[7]["episode_id"]]
    )
    assert {c["episode_id"] for c in selected} == {cases[5]["episode_id"], cases[7]["episode_id"]}

    success_case = cases[0]
    failed_case = cases[1]
    retry_case = cases[2]
    # First success result.
    for path in (
        run_root / "attempts" / f"{success_case['episode_id']}_attempt_01.json",
        run_root / "cases" / f"{success_case['episode_id']}.json",
    ):
        _write_json(path, _fake_record(manifest, success_case, attempt=1, status="success"))
    # Failed result for second episode.
    for path in (
        run_root / "attempts" / f"{failed_case['episode_id']}_attempt_01.json",
        run_root / "cases" / f"{failed_case['episode_id']}.json",
    ):
        _write_json(path, _fake_record(manifest, failed_case, attempt=1, status="failed"))
    # Failed then successful retry for third episode; first attempt preserved.
    _write_json(
        run_root / "attempts" / f"{retry_case['episode_id']}_attempt_01.json",
        _fake_record(manifest, retry_case, attempt=1, status="failed"),
    )
    _write_json(
        run_root / "attempts" / f"{retry_case['episode_id']}_attempt_02.json",
        _fake_record(manifest, retry_case, attempt=2, status="success"),
    )
    _write_json(
        run_root / "cases" / f"{retry_case['episode_id']}.json",
        _fake_record(manifest, retry_case, attempt=2, status="success"),
    )
    state = episode_state(manifest, run_root, retry_case["episode_id"])
    assert state["first_attempt_status"] == "failed"
    assert state["status"] == "success"
    assert state["attempt_count"] == 2
    # Default resume skips all existing results including failures.
    selected, skipped = select_episodes(manifest, run_root)
    selected_ids = {c["episode_id"] for c in selected}
    assert success_case["episode_id"] not in selected_ids
    assert failed_case["episode_id"] not in selected_ids
    assert len(selected) == 77
    # Explicit retry selects failed but not successful unless forced.
    selected, _ = select_episodes(manifest, run_root, retry_failed=True)
    ids = {c["episode_id"] for c in selected}
    assert failed_case["episode_id"] in ids
    assert success_case["episode_id"] not in ids
    assert retry_case["episode_id"] not in ids
    # Force explicitly reruns success too.
    selected, _ = select_episodes(manifest, run_root, force=True)
    assert len(selected) == 80
    # Aggregate accounting distinguishes first attempt, retry and final.
    summary = aggregate_summary(manifest, run_root)
    container = next(
        item for item in summary["families"] if item["family"] == "container_pick_place"
    )
    assert container["success_count"] == 2
    assert container["failed_count"] == 1
    assert container["first_attempt_success_count"] == 1
    assert container["not_run_count"] == 27
    assert container["threshold_met"] is False
    retry = {item["episode_id"]: item for item in container["retry_outcomes"]}
    assert retry[retry_case["episode_id"]]["first_attempt_status"] == "failed"
    assert retry[retry_case["episode_id"]]["final_status"] == "success"
    # Manifest/software mismatch marks previous result for requalification.
    other = build_family_manifest()
    other["cases"][0]["description"] += " changed"
    other["manifest_hash"] = canonical_hash(
        {k: v for k, v in other.items() if k != "manifest_hash"}
    )
    mismatched = episode_state(other, run_root, success_case["episode_id"])
    assert mismatched["status"] == "requalification_required"
    selected, skipped = select_episodes(other, run_root)
    assert success_case["episode_id"] not in {c["episode_id"] for c in selected}
    assert any(item["status"] == "requalification_required" for item in skipped)


def test_runner_cli_dry_run_list_and_summary_without_starting_stack(tmp_path, capsys):
    manifest = build_family_manifest()
    manifest_path = tmp_path / "manifest/frozen_manifest.json"
    write_frozen_manifest(manifest, manifest_path)
    runs_root = tmp_path / "runs"
    code = runner_main(
        [
            "run",
            "--manifest",
            str(manifest_path),
            "--runs-root",
            str(runs_root),
            "--family",
            "relative_placement",
            "--max-episodes",
            "3",
            "--dry-run",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["total_selected"] == 3
    assert (
        payload["selected"]
        == [
            case["episode_id"]
            for case in manifest["cases"]
            if case["family"] == "relative_placement"
        ][:3]
    )
    code = runner_main(
        [
            "list",
            "--manifest",
            str(manifest_path),
            "--runs-root",
            str(runs_root),
            "--which",
            "pending",
            "--json",
        ]
    )
    assert code == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed["states"]) == 80
    assert all(state["status"] == "not_run" for state in listed["states"])
    code = runner_main(["summary", "--manifest", str(manifest_path), "--runs-root", str(runs_root)])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["total_episodes"] == 80
    assert summary["status_counts"] == {"not_run": 80}
