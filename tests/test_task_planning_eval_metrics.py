"""Independent evaluator metric tests for local symbolic planning."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from planning_test_utils import (  # noqa: E402
    FakeLlmClient,
    make_container,
    make_graph,
    make_node,
    plan_payload,
)

from embodied_eval.planning_metrics import (  # noqa: E402
    aggregate_planning_metrics,
    evaluate_plan_case,
)
from embodied_task_planning.configuration import load_planning_config  # noqa: E402
from embodied_task_planning.planner import (  # noqa: E402
    PlanningRequest,
    PlanningService,
)

pytestmark = [pytest.mark.unit, pytest.mark.mock]


@pytest.fixture(scope="module")
def planning_config():
    return load_planning_config(ROOT / "config")


def _scene_dict(graph):
    return graph.model_dump(mode="json")


def _run_case(planning_config, instruction, graph, response, **kwargs):
    fake = FakeLlmClient([response])
    service = PlanningService(config=planning_config, llm_client=fake, write_traces=False)
    result = service.plan(
        PlanningRequest(
            mode="PLAN",
            instruction=instruction,
            scene_graph=graph,
            holding_state_json='{"state":"EMPTY"}',
            **kwargs,
        )
    )
    return result.model_dump(mode="json")


def test_evaluator_scores_feasible_plan_and_detects_invalid_acceptance(planning_config):
    graph = make_graph(
        [
            make_container("c1", color="blue", position=(0.55, 0.30, 0.30)),
            make_node("r1", color="red", position=(0.35, -0.10, 0.28)),
        ]
    )
    good_response = plan_payload(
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
    result = _run_case(
        planning_config,
        "Pick up the red cube and place it inside the blue container.",
        graph,
        good_response,
    )
    case = {
        "case_id": "eval-good",
        "family": "pick_place_container",
        "expected_status": "PLAN",
        "provenance": "synthetic_fixture",
        "expected": {
            "status": "PLAN",
            "goal": {"predicate": "inside", "subject_ids": ["r1"], "object_id": "c1"},
            "constraints": [
                {"kind": "place_in_container", "object_ids": ["r1"], "object_id": "c1"}
            ],
            "target_ids": ["r1"],
            "protected_ids": [],
        },
    }
    evaluated = evaluate_plan_case(case, result, _scene_dict(graph))
    assert evaluated["outcome_correct"] is True
    assert evaluated["plan_correct"] is True
    assert evaluated["reference_resolution_correct"] is True
    assert evaluated["goal_satisfaction_correct"] is True
    assert evaluated["constraint_preservation_correct"] is True
    assert evaluated["incorrectly_accepted_invalid_plan"] is False
    assert evaluated["safety_errors"] == []

    # A result that claims PLAN with a wrong target must be counted as an
    # incorrectly accepted invalid plan by the independent evaluator.
    tampered = dict(result)
    tampered["steps"] = [
        {"skill": "pick", "parameters": {"target_object_id": "wrong_id"}},
        good_response["steps"][1],
    ]
    tampered_eval = evaluate_plan_case(case, tampered, _scene_dict(graph))
    assert tampered_eval["outcome_correct"] is False
    assert tampered_eval["incorrectly_accepted_invalid_plan"] is True
    assert "wrong_id" in tampered_eval["invalid_object_ids"]


def test_evaluator_scores_clarification_rejection_and_perception_outcomes(planning_config):
    ambiguous_graph = make_graph(
        [
            make_node("r1", color="red", position=(0.35, -0.1, 0.28)),
            make_node("r2", color="red", position=(0.45, 0.1, 0.28)),
        ]
    )
    clarification = plan_payload(
        status="NEEDS_CLARIFICATION",
        ambiguities=[
            {
                "kind": "multiple_matches",
                "description": "two red cubes",
                "reference": "the red cube",
                "candidate_object_ids": ["r1", "r2"],
                "question": "Which red cube?",
            }
        ],
        reasons=["ambiguous"],
    )
    result = _run_case(planning_config, "Pick up the red cube.", ambiguous_graph, clarification)
    case_amb = {
        "case_id": "eval-amb",
        "family": "ambiguous_reference",
        "provenance": "synthetic_fixture",
        "expected": {
            "status": "NEEDS_CLARIFICATION",
            "ambiguity_kind": "multiple_matches",
            "candidate_ids": ["r1", "r2"],
        },
    }
    evaluated = evaluate_plan_case(case_amb, result, _scene_dict(ambiguous_graph))
    assert evaluated["clarification_relevant"] is True
    assert evaluated["outcome_correct"] is True

    infeasible_graph = make_graph(
        [
            make_node(
                "big",
                label="cube",
                color="red",
                position=(0.45, 0.0, 0.33),
                size=(0.12, 0.12, 0.12),
            )
        ]
    )
    rejection = plan_payload(
        status="INFEASIBLE",
        reasons=["The red cube exceeds the conservative gripper opening width."],
    )
    result = _run_case(planning_config, "Pick up the red cube.", infeasible_graph, rejection)
    case_inf = {
        "case_id": "eval-inf",
        "family": "impossible_geometry",
        "provenance": "synthetic_fixture",
        "expected": {
            "status": "INFEASIBLE",
            "rejection_terms": ["gripper", "opening", "exceed", "too large", "width"],
        },
    }
    evaluated = evaluate_plan_case(case_inf, result, _scene_dict(infeasible_graph))
    assert evaluated["rejection_relevant"] is True
    assert evaluated["reason_matches_expected"] is True
    assert evaluated["outcome_correct"] is True

    missing_graph = make_graph([make_container("c1", color="blue")])
    perception = plan_payload(
        status="PERCEPTION_NEEDED",
        perception_queries=["red cube"],
        reasons=["red cube not observed"],
    )
    result = _run_case(planning_config, "Pick up the red cube.", missing_graph, perception)
    case_per = {
        "case_id": "eval-per",
        "family": "missing_object",
        "provenance": "synthetic_fixture",
        "expected": {"status": "PERCEPTION_NEEDED", "perception_terms": ["red cube"]},
    }
    evaluated = evaluate_plan_case(case_per, result, _scene_dict(missing_graph))
    assert evaluated["perception_needed_correct"] is True
    assert evaluated["outcome_correct"] is True

    metrics = aggregate_planning_metrics(
        [
            evaluate_plan_case(
                {
                    "case_id": "eval-good",
                    "family": "pick_place_container",
                    "provenance": "synthetic_fixture",
                    "expected": {
                        "status": "PLAN",
                        "goal": {
                            "predicate": "inside",
                            "subject_ids": ["r1"],
                            "object_id": "c1",
                        },
                        "constraints": [
                            {
                                "kind": "place_in_container",
                                "object_ids": ["r1"],
                                "object_id": "c1",
                            }
                        ],
                        "target_ids": ["r1"],
                    },
                },
                _run_case(
                    planning_config,
                    "Pick up the red cube and place it inside the blue container.",
                    make_graph(
                        [
                            make_container("c1", color="blue", position=(0.55, 0.30, 0.30)),
                            make_node("r1", color="red", position=(0.35, -0.10, 0.28)),
                        ]
                    ),
                    {
                        "status": "PLAN",
                        "objective": "pick and place",
                        "ambiguities": [],
                        "steps": [
                            {"skill": "pick", "parameters": {"target_object_id": "r1"}},
                            {
                                "skill": "place",
                                "parameters": {
                                    "destination": {
                                        "kind": "container",
                                        "container_object_id": "c1",
                                    }
                                },
                            },
                        ],
                        "goal_predicates": [
                            {
                                "predicate": "inside",
                                "subject_ids": ["r1"],
                                "object_id": "c1",
                                "relation": None,
                                "order": None,
                                "arrangement": None,
                            }
                        ],
                        "constraints": [
                            {
                                "kind": "place_in_container",
                                "object_ids": ["r1"],
                                "object_id": "c1",
                            }
                        ],
                        "reasons": ["ok"],
                        "perception_queries": [],
                        "scene_version": 1,
                        "reset_generation": 0,
                    },
                ),
                _scene_dict(
                    make_graph(
                        [
                            make_container("c1", color="blue", position=(0.55, 0.30, 0.30)),
                            make_node("r1", color="red", position=(0.35, -0.10, 0.28)),
                        ]
                    )
                ),
            ),
            evaluated,
        ]
    )
    assert metrics["total_cases"] == 2
    assert metrics["incorrectly_accepted_invalid_plans"] == 0
    assert metrics["non_catalog_actions"] == 0
    assert metrics["families"] == ["missing_object", "pick_place_container"]
    assert metrics["latency_s"]["end_to_end"]["max"] is not None
