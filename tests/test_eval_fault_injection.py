"""Unit tests for evaluation-only fault-injection metadata and corruption helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from planning_test_utils import (  # noqa: E402
    make_container,
    make_graph,
    make_node,
    plan_payload,
)

from embodied_eval.fault_injection import (  # noqa: E402
    EXPECTED_RECOVERY_PATHS,
    FAULT_TYPES,
    FaultInjectionRecord,
    FaultInjectionRecorder,
    FaultInjectionSpec,
    RequestTrigger,
    corrupt_plan_result_fields,
    corrupt_stale_scene_graph_json,
    inject_obstacle_into_scene_graph_json,
)
from embodied_scene.graph import SceneGraphModel  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.mock]


def test_fault_spec_covers_eleven_scenarios_and_validates():
    assert len(FAULT_TYPES) == 11
    assert set(FAULT_TYPES) == set(EXPECTED_RECOVERY_PATHS)
    spec = FaultInjectionSpec(
        injection_type="grasp_slip",
        trigger="after first lift begins",
        episode_id="ep-1",
        parameters={"object_id": "obj"},
    )
    assert spec.enabled is False
    assert spec.evaluation_only is True
    assert "GRASP_SLIP" in spec.expected_recovery
    assert spec.to_dict()["evaluation_only"] is True
    with pytest.raises(ValueError):
        FaultInjectionSpec(injection_type="unknown", trigger="x", episode_id="ep-1")
    with pytest.raises(ValueError):
        FaultInjectionSpec(injection_type="grasp_slip", trigger="x", episode_id="")


def test_fault_recorder_persists_trigger_and_outcome_metadata(tmp_path):
    path = tmp_path / "faults.jsonl"
    recorder = FaultInjectionRecorder(path)
    spec = FaultInjectionSpec(
        injection_type="stale_scene",
        trigger="second scene graph fetch",
        episode_id="ep-stale",
        enabled=True,
    )
    trigger = recorder.record_trigger(spec, details={"call": 2})
    recorder.record_outcome(trigger, "SUCCESS", details={"recovered": True})
    records = FaultInjectionRecorder.load(path)
    assert len(records) == 2
    assert records[0]["injection_type"] == "stale_scene"
    assert records[0]["injected"] is True
    assert records[0]["actual_outcome"] == ""
    assert records[1]["event"] == "outcome"
    assert records[1]["actual_outcome"] == "SUCCESS"
    assert records[1]["details"]["recovered"] is True
    assert records[0]["evaluation_only"] is True


def test_request_trigger_counts_only_matching_modes_and_bounds_injections():
    trigger = RequestTrigger(trigger_at=2, trigger_count=2, mode_filter="PLAN")
    assert trigger.check("EXTRACT_QUERIES")[0] is False
    matched = [trigger.check("PLAN") for _ in range(5)]
    assert [item[0] for item in matched] == [False, True, True, False, False]
    assert trigger.injections == 2


def test_plan_corruption_preserves_outer_success_claim_and_invalid_content():
    plan = plan_payload(
        steps=[
            {"skill": "pick", "parameters": {"target_object_id": "r1"}},
            {
                "skill": "place",
                "parameters": {"destination": {"kind": "container", "container_object_id": "c1"}},
            },
        ],
        goal_predicates=[{"predicate": "inside", "subject_ids": ["r1"], "object_id": "c1"}],
        constraints=[{"kind": "place_in_container", "object_ids": ["r1"], "object_id": "c1"}],
    )
    for kind in ("malformed_json", "unsupported_action", "unknown_object_id"):
        plan_json, result_json = corrupt_plan_result_fields(
            corruption_kind=kind, plan_public=plan, result_payload=plan
        )
        if kind == "malformed_json":
            with pytest.raises(json.JSONDecodeError):
                json.loads(plan_json)
            with pytest.raises(json.JSONDecodeError):
                json.loads(result_json)
        else:
            parsed_plan = json.loads(plan_json)
            parsed_result = json.loads(result_json)
            assert parsed_plan["status"] == "PLAN"
            assert parsed_result["status"] == "PLAN"
            if kind == "unsupported_action":
                assert parsed_plan["steps"][0]["skill"] == "fly_to_moon"
                assert parsed_result["steps"][0]["skill"] == "fly_to_moon"
            else:
                assert (
                    parsed_plan["steps"][0]["parameters"]["target_object_id"] == "ghost_object_999"
                )
                assert (
                    parsed_result["steps"][0]["parameters"]["target_object_id"]
                    == "ghost_object_999"
                )
    with pytest.raises(ValueError):
        corrupt_plan_result_fields(corruption_kind="other", plan_public=plan, result_payload=plan)


def test_stale_scene_graph_corruption_sets_explicit_stale_metadata():
    graph = {
        "schema_version": "1.0",
        "scene_id": "scene-1",
        "metadata": {
            "scene_id": "scene-1",
            "scene_version": 3,
            "reset_generation": 0,
            "scene_freshness": "CURRENT",
            "planning_usable": True,
            "scene_quality": "NOMINAL",
            "warnings": [],
        },
        "objects": [],
        "relations": [],
        "abstentions": [],
    }
    corrupted = json.loads(corrupt_stale_scene_graph_json(json.dumps(graph)))
    assert corrupted["metadata"]["scene_freshness"] == "STALE"
    assert corrupted["metadata"]["planning_usable"] is False
    assert corrupted["metadata"]["scene_quality"] == "INVALID"
    assert any("stale" in warning for warning in corrupted["metadata"]["warnings"])
    assert graph["metadata"]["scene_freshness"] == "CURRENT"


def test_injected_obstacle_scene_graph_is_schema_valid_and_flagged():
    graph = make_graph(
        [
            make_container("c1", color="blue", position=(0.55, 0.30, 0.30)),
            make_node("r1", label="cube", color="red", position=(0.35, -0.10, 0.28)),
        ]
    )
    original = graph.canonical_json()
    raw = inject_obstacle_into_scene_graph_json(
        original,
        position_m=[0.35, -0.10, 0.28],
        size_m=[0.11, 0.11, 0.12],
        object_id="eval_obstacle_test",
    )
    parsed = SceneGraphModel.from_json(raw)
    ids = {node.object_id for node in parsed.objects}
    assert "eval_obstacle_test" in ids
    assert {"c1", "r1"}.issubset(ids)
    obstacle = next(node for node in parsed.objects if node.object_id == "eval_obstacle_test")
    assert obstacle.label == "unknown_obstacle"
    assert parsed.metadata.planning_usable is True
    assert parsed.metadata.scene_freshness == "CURRENT"
    assert any("eval_obstacle_test" in warning for warning in parsed.metadata.warnings), (
        "injected obstacle must remain explicitly evaluator-labelled"
    )
    # Injection must not mutate the source graph payload.
    SceneGraphModel.from_json(original)
    assert "eval_obstacle_test" not in original


def test_fault_record_serialization_has_evaluator_fields():
    record = FaultInjectionRecord(
        injection_type="user_cancellation",
        trigger_condition="cancel after first skill dispatch",
        episode_id="ep-cancel",
        expected_recovery="CANCELLED",
        actual_outcome="CANCELLED",
        details={"step_index": 0},
    )
    payload = record.to_dict()
    assert payload["trigger_condition"] == "cancel after first skill dispatch"
    assert payload["episode_id"] == "ep-cancel"
    assert payload["actual_outcome"] == "CANCELLED"
    assert payload["injected"] is True
