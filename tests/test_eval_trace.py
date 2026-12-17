"""Unit tests for evaluation hashing, trace schema, and resumable evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from embodied_eval.hashing import (
    canonical_hash,
    configuration_hash,
    episode_identity,
    physical_state_hash,
    scenario_identity_hash,
)
from embodied_eval.trace import (
    EPISODE_SCHEMA_VERSION,
    TRACE_SCHEMA_VERSION,
    ControllerEvent,
    EpisodeRecord,
    EvaluationOutcome,
    SafetyEventRecord,
    TimingInfo,
    TraceRecorder,
    completed_episode_ids,
    load_trace_events,
    new_run_id,
)
from embodied_sim.state_snapshot import physical_state_hash as sim_physical_state_hash

pytestmark = pytest.mark.unit


def test_hashing_utilities_are_canonical_and_match_simulation_state_hash():
    payload_a = {"b": 2, "a": [1, 2, 3]}
    payload_b = {"a": [1, 2, 3], "b": 2}
    assert canonical_hash(payload_a) == canonical_hash(payload_b)
    assert len(scenario_identity_hash("basic_pick_place", 1001, payload_a)) == 64
    qpos = np.array([0.1, 0.2, 0.3], dtype=float)
    qvel = np.array([0.01, -0.02, 0.03], dtype=float)
    assert physical_state_hash(qpos, qvel, 1.5) == sim_physical_state_hash(qpos, qvel, 1.5)
    assert physical_state_hash(qpos, qvel, 1.5) != physical_state_hash(qpos, qvel, 1.6)
    assert episode_identity("grasp_validation_cube", 1021, "cube", 1) == (
        "grasp_validation_cube:cube:seed1021:ep001"
    )
    files = [Path(__file__), Path(__file__)]
    assert len(configuration_hash(files)) == 64
    with pytest.raises(FileNotFoundError):
        configuration_hash([Path("/nonexistent/config.yaml")])


def test_trace_recorder_versioned_jsonl_resume_and_no_overwrite(tmp_path):
    run_id = new_run_id("test")
    recorder = TraceRecorder(tmp_path, run_id=run_id, metadata={"mode": "unit"})
    recorder.record_controller_event(
        ControllerEvent(
            goal_id="g1",
            controller="arm",
            event="goal_finished",
            status="SUCCEEDED",
            sim_time_s=1.0,
            wall_time_s=10.0,
            reset_generation=0,
            error_code=0,
        )
    )
    recorder.record_safety_event(
        SafetyEventRecord(
            kind="estop_triggered",
            state="ESTOP",
            estop_engaged=True,
            detail="test",
            sim_time_s=2.0,
            wall_time_s=11.0,
            reset_generation=0,
        )
    )
    outcome = EvaluationOutcome(
        success=True,
        category="cube",
        reason="success",
        metrics={"lift_height_m": 0.149},
    )
    timing = TimingInfo(0.0, 1.0, 100.0, 101.0)
    episode = EpisodeRecord(
        episode_id="grasp_validation_cube:cube:seed1021:ep001",
        run_id=run_id,
        scenario_name="grasp_validation_cube",
        seed=1021,
        scenario_hash="abc",
        config_hash="def",
        reset_generation=1,
        episode_index=1,
        category="cube",
        attempt_type="calibration",
        outcome=outcome,
        timing=timing,
    )
    evidence_path = recorder.record_episode(episode)
    assert evidence_path.is_file()
    with pytest.raises(FileExistsError):
        recorder.record_episode(episode)
    recorder.close()
    events = load_trace_events(tmp_path / run_id / "trace.jsonl")
    assert events[0]["event_type"] == "run_started"
    assert events[0]["schema_version"] == TRACE_SCHEMA_VERSION
    assert any(e["event_type"] == "controller_event" for e in events)
    assert any(e["event_type"] == "safety_event" for e in events)
    episode_event = next(e for e in events if e["event_type"] == "episode_result")
    assert episode_event["episode_id"] == episode.episode_id
    assert episode_event["success"] is True
    payload = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == EPISODE_SCHEMA_VERSION
    assert payload["outcome"]["success"] is True
    assert payload["timing"]["sim_duration_s"] == pytest.approx(1.0)
    assert timed_rtf(payload) == pytest.approx(1.0)
    assert completed_episode_ids(tmp_path, run_id) == {episode.episode_id}

    # A new recorder must refuse to overwrite an existing run without resume.
    with pytest.raises(FileExistsError):
        TraceRecorder(tmp_path, run_id=run_id, metadata={"mode": "unit"})
    resumed = TraceRecorder(tmp_path, run_id=run_id, resume=True)
    resumed.record({"event_type": "note", "value": 1})
    resumed.close()
    events_after = load_trace_events(tmp_path / run_id / "trace.jsonl")
    assert len(events_after) == len(events) + 3  # run_resumed + note + run_finished
    assert any(e["event_type"] == "run_resumed" for e in events_after)


def timed_rtf(payload: dict) -> float:
    timing = payload["timing"]
    return timing["sim_duration_s"] / timing["wall_duration_s"]


def test_failed_and_successful_attempts_preserved_separately(tmp_path):
    recorder = TraceRecorder(tmp_path, run_id="run-a")
    failure = EpisodeRecord(
        episode_id="ep-failed",
        run_id="run-a",
        scenario_name="grasp_validation_cube",
        seed=1021,
        scenario_hash="h",
        config_hash="c",
        reset_generation=1,
        episode_index=1,
        category="cube",
        attempt_type="final",
        outcome=EvaluationOutcome(False, "cube", "lift failed"),
        timing=TimingInfo(0.0, 1.0, 100.0, 101.0),
    )
    success = EpisodeRecord(
        episode_id="ep-success",
        run_id="run-a",
        scenario_name="grasp_validation_cube",
        seed=1022,
        scenario_hash="h",
        config_hash="c",
        reset_generation=2,
        episode_index=2,
        category="cube",
        attempt_type="final",
        outcome=EvaluationOutcome(True, "cube", "success"),
        timing=TimingInfo(0.0, 1.0, 102.0, 103.0),
    )
    failure_path = recorder.record_episode(failure)
    success_path = recorder.record_episode(success)
    recorder.close()
    assert failure_path != success_path
    assert json.loads(failure_path.read_text())["outcome"]["success"] is False
    assert json.loads(success_path.read_text())["outcome"]["success"] is True
    assert completed_episode_ids(tmp_path, "run-a") == {"ep-failed", "ep-success"}
