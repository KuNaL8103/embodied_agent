#!/usr/bin/env python3
"""Genuine bounded qualification runner for the behavior-tree executive.

Subcommands:
  preflight   report resources, thermal telemetry, Ollama readiness and cases.
  list-cases  show nominal and fault qualification case catalog.
  nominal     run one genuine live nominal instruction with real local models.
  fault       run one genuine live fault-recovery scenario (bounded).
  summarize   aggregate recorded case attempts.
  plan-server internal deterministic PlanTask injection server for fault scenarios.

Evidence is written under ``artifacts/executive/qualification`` (gitignored).
Runs are intentionally single-case/bounded; checkpoints are written immediately
after every case and failed attempts are preserved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "src/embodied_eval",
    "src/embodied_executive",
    "src/embodied_scene",
    "src/embodied_skills",
    "src/embodied_task_planning",
    "src/embodied_sim",
    "src/embodied_motion",
):
    path = str(ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

ARTIFACTS = ROOT / "artifacts/executive/qualification"
DEFAULT_INSTRUCTION = "Pick up the red cube and place it inside the blue container."
RELATIVE_INSTRUCTION = "Pick up the red cube and place it to the left of the green cylinder."

NOMINAL_CASES: dict[str, dict[str, Any]] = {
    "nominal_pick_place_container": {
        "scenario": "basic_pick_place",
        "seed": 1012,
        "instruction": DEFAULT_INSTRUCTION,
        "deadline_s": 1500.0,
        "description": "genuine local-model pick/place into container",
    },
    "nominal_relative_placement": {
        "scenario": "spatial_placement",
        "seed": 1049,
        "instruction": RELATIVE_INSTRUCTION,
        "deadline_s": 1500.0,
        "description": "genuine local-model relative left-of placement",
    },
}

FAULT_CASES: dict[str, dict[str, Any]] = {
    "grasp_failure": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": DEFAULT_INSTRUCTION,
        "eval_mode": True,
        "injection": "physical target displacement at plan response causing initial no-contact grasp",
        "trigger": "deterministic plan response boundary before first skill dispatch",
        "deadline_s": 900.0,
        "plan_fault": "displace_target",
    },
    "grasp_slip": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": DEFAULT_INSTRUCTION,
        "eval_mode": True,
        "injection": "controlled physical gripper release while lifting held object",
        "trigger": "skill feedback phase execute_collision_aware_lift",
        "deadline_s": 900.0,
        "monitor": "grasp_slip",
    },
    "object_displacement": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": DEFAULT_INSTRUCTION,
        "eval_mode": True,
        "injection": "physical destination-container displacement at plan response",
        "trigger": "deterministic plan response boundary after observation",
        "deadline_s": 900.0,
        "plan_fault": "displace_container",
    },
    "temporary_perception_failure": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": DEFAULT_INSTRUCTION,
        "eval_mode": False,
        "injection": "temporary perception action failure for bounded requests",
        "trigger": "DetectObjects action proxy request 1",
        "deadline_s": 1200.0,
        "perception_proxy": {"trigger_at": 1, "trigger_count": 1},
    },
    "occlusion": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": DEFAULT_INSTRUCTION,
        "eval_mode": True,
        "injection": "physical controlled occluder placement before observation",
        "trigger": "pre-instruction evaluation displacement behind observed container",
        "deadline_s": 900.0,
        "setup": "occlude_target",
    },
    "unreachable_grasp": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": DEFAULT_INSTRUCTION,
        "eval_mode": True,
        "injection": "legitimate geometric/workspace unreachable target position before observation",
        "trigger": "pre-instruction evaluation displacement to conservative-unreachable workspace",
        "deadline_s": 900.0,
        "setup": "unreachable_target",
    },
    "obstructed_motion": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": DEFAULT_INSTRUCTION,
        "eval_mode": True,
        "injection": "synthetic planning obstacle introduced in isolated scene graph transport",
        "trigger": "GetSceneGraph service proxy responses",
        "deadline_s": 900.0,
        "scene_proxy": {
            "mutation": "obstacle",
            # Call 1 is the pre-observation fetch (no graph available yet),
            # call 2 is the executive's background cache fetch after graph
            # publication, and call 3 is the skill's initial graph fetch.
            "trigger_at": 2,
            "trigger_count": 2,
        },
    },
    "unexpected_collision": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": DEFAULT_INSTRUCTION,
        "eval_mode": True,
        "injection": "controlled physical object contact with robot link during motion",
        "trigger": "first skill motion feedback phase",
        "deadline_s": 900.0,
        "monitor": "unexpected_collision",
    },
    "stale_scene": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": DEFAULT_INSTRUCTION,
        "eval_mode": False,
        "injection": "stale/invalidated scene response at GetSceneGraph service boundary",
        "trigger": "GetSceneGraph service proxy request 2",
        "deadline_s": 900.0,
        "scene_proxy": {
            "mutation": "stale",
            "trigger_at": 2,
            "trigger_count": 1,
        },
    },
    "invalid_llm_plan": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": DEFAULT_INSTRUCTION,
        "eval_mode": False,
        "injection": "corrupted planner response at PlanTask transport boundary (outer success preserved)",
        "trigger": "PlanTask proxy PLAN request 1",
        "deadline_s": 900.0,
        "planner_proxy": {
            "trigger_at": 1,
            "trigger_count": 1,
            "mode_filter": "PLAN",
            "corruption_kind": "unknown_object_id",
        },
        "plan_fault": None,
    },
    "user_cancellation": {
        "scenario": "basic_pick_place",
        "seed": 1011,
        "instruction": DEFAULT_INSTRUCTION,
        "eval_mode": False,
        "injection": "user cancels ExecuteInstruction during active skill execution",
        "trigger": "first active skill feedback message",
        "deadline_s": 600.0,
        "monitor": "user_cancellation",
    },
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _harness_metadata() -> dict[str, Any]:
    config_files = (
        "executive.yaml",
        "planning.yaml",
        "skills.yaml",
        "scene.yaml",
        "perception.yaml",
        "motion.yaml",
        "safety.yaml",
        "simulation.yaml",
        "robot.yaml",
        "objects.yaml",
    )
    return {
        "committed_config_hashes": {
            f"config/{name}": _sha256_file(ROOT / "config" / name) for name in config_files
        },
        "harness_overrides": {
            "camera_rate_hz": 0.25,
            "camera_resolution": [640, 480],
            "rtf": 1.0,
            "scene_node": {
                "perception_timeout_s": 420.0,
                "observation_wait_timeout_s": 60.0,
                "action_result_timeout_margin_s": 10.0,
                "resource_profile": "cpu_only",
            },
            "perception_node": {"default_timeout_s": 420.0, "resource_profile": "cpu_only"},
            "task_planner_node": {"timeout_s": 300.0, "keep_alive": "10m"},
            "executive_node": {"tick_period_s": 0.02, "trace_enabled": True},
            "process_priority": (
                "auxiliary nodes nice 10; sim_node and safety_monitor_node default priority "
                "on reserved safety CPU via runtime affinity"
            ),
            "external_ollama_host_tuning": (
                "ollama serve tasks pinned to CPUs 1-7 on the 8-logical-CPU host so the "
                "reserved safety CPU0 is not contended by local LLM threads; model/digest "
                "remain the committed qwen2.5:1.5b-instruct defaults"
            ),
            "operator_safety_recovery": (
                "bounded explicit /safety/reset after host-pause monitor latches occurring "
                "before any nominal step completes (holding state confirmed safe); nominal "
                "cases only; the executive never clears e-stops and every failed execution "
                "attempt is preserved"
            ),
        },
    }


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


def _memory_mib() -> dict[str, float | None]:
    total = available = None
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            total = float(line.split()[1]) / 1024.0
        elif line.startswith("MemAvailable:"):
            available = float(line.split()[1]) / 1024.0
    return {"mem_total_mib": total, "mem_available_mib": available}


def _ollama_models() -> dict[str, Any]:
    try:
        from embodied_task_planning.configuration import load_planning_config

        config = load_planning_config(ROOT / "config")
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"config load failed: {exc}"}
    endpoint = config.llm.endpoint.rstrip("/")
    try:
        with urllib.request.urlopen(f"{endpoint}/api/tags", timeout=4.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "endpoint": endpoint,
            "error": f"ollama tags failed: {type(exc).__name__}: {exc}",
        }
    models = {str(item.get("name")): item for item in payload.get("models", [])}
    selected = models.get(config.llm.model)
    digest = str(selected.get("digest", "")) if selected else ""
    return {
        "ok": bool(selected) and digest.lower() == config.llm.expected_digest.lower(),
        "endpoint": endpoint,
        "selected_model": config.llm.model,
        "expected_digest": config.llm.expected_digest,
        "found_digest": digest,
        "available_models": sorted(models),
    }


def _warm_ollama_model(timeout_s: float = 180.0) -> dict[str, Any]:
    """Load the selected local planner model once before a nominal live run."""

    try:
        from embodied_task_planning.configuration import load_planning_config

        config = load_planning_config(ROOT / "config")
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"config load failed: {exc}"}
    endpoint = config.llm.endpoint.rstrip("/")
    body = json.dumps(
        {
            "model": config.llm.model,
            "prompt": "",
            "stream": False,
            "keep_alive": "10m",
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{endpoint}/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=float(timeout_s)) as response:
            raw = response.read().decode("utf-8")
        parsed = json.loads(raw) if raw.strip() else {}
        return {
            "ok": True,
            "model": config.llm.model,
            "endpoint": endpoint,
            "wall_s": round(time.monotonic() - started, 3),
            "response": parsed if isinstance(parsed, dict) else {},
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "model": config.llm.model,
            "endpoint": endpoint,
            "wall_s": round(time.monotonic() - started, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }


def preflight() -> dict[str, Any]:
    load1, load5, load15 = os.getloadavg()
    memory = _memory_mib()
    thermal = _thermal_status()
    ollama = _ollama_models()
    report = {
        "timestamp_utc": _utc_now(),
        "logical_cpus": os.cpu_count(),
        "load_average": {"1m": load1, "5m": load5, "15m": load15},
        **memory,
        "thermal": thermal,
        "gpu": "cpu_only_no_gpu_enabled",
        "ollama": ollama,
        "nominal_cases": list(NOMINAL_CASES),
        "fault_cases": list(FAULT_CASES),
        "estimated_durations_s": {
            "nominal_live_real_models": "600-1500 per case (bounded)",
            "fault_deterministic_plan_real_perception": "240-900 per case (bounded)",
        },
    }
    _write_json(ARTIFACTS / "preflight.json", report)
    return report


# ---------------------------------------------------------- deterministic plan server
def _extract_result_payload() -> dict[str, Any]:
    return {
        "status": "EXTRACTED",
        "intent_family": "pick_place_container",
        "requires_perception": False,
        "resolution_status": "PLAN",
        "references": [],
        "resolved_references": [],
        "perception_queries": [],
        "constraints": [],
        "reasons": ["deterministic_plan_injection_extraction"],
        "generation": {"llm_called": False, "repair_count": 0},
    }


def _find_object(graph: dict[str, Any], *, label: str, color: str) -> dict[str, Any] | None:
    for node in graph.get("objects", []) or []:
        labels = {str(node.get("label", "")).lower()} | {
            str(alias).lower() for alias in node.get("aliases", []) or []
        }
        node_color = str(node.get("color", "")).lower()
        if label.lower() in labels and (not color or node_color == color.lower()):
            if bool(node.get("geometry_valid", True)) and str(
                node.get("visibility_state", "VISIBLE")
            ).upper() in ("VISIBLE", ""):
                return node
    return None


def _plan_payload_from_request(request: Any) -> tuple[str, str, str, str]:
    """Return (outcome, plan_json, result_json, clarification_json)."""

    result_payload: dict[str, Any]
    try:
        graph = json.loads(str(request.scene_graph_json or "{}"))
    except json.JSONDecodeError:
        graph = {}
    version = int(graph.get("metadata", {}).get("scene_version", 0))
    generation = int(graph.get("metadata", {}).get("reset_generation", 0))
    target = _find_object(graph, label="cube", color="red")
    destination = _find_object(graph, label="container", color="blue")
    if target is None or destination is None:
        missing = []
        if target is None:
            missing.append("red cube")
        if destination is None:
            missing.append("blue container")
        payload = {
            "status": "PERCEPTION_NEEDED",
            "ambiguities": [],
            "steps": [],
            "goal_predicates": [],
            "constraints": [],
            "reasons": ["missing observed object(s): " + ", ".join(missing)],
            "perception_queries": missing,
            "scene_version": version,
            "reset_generation": generation,
            "generation": {"llm_called": False, "repair_count": 0},
        }
        return (
            "PERCEPTION_NEEDED",
            "",
            json.dumps(payload, sort_keys=True),
            "{}",
        )
    target_id = str(target["object_id"])
    destination_id = str(destination["object_id"])
    plan = {
        "status": "PLAN",
        "objective": "Place the red cube inside the blue container.",
        "ambiguities": [],
        "steps": [
            {"skill": "pick", "parameters": {"target_object_id": target_id}},
            {
                "skill": "place",
                "parameters": {
                    "destination": {
                        "kind": "container",
                        "container_object_id": destination_id,
                    }
                },
            },
        ],
        "goal_predicates": [
            {
                "predicate": "inside",
                "subject_ids": [target_id],
                "object_id": destination_id,
                "relation": None,
                "order": None,
                "arrangement": None,
            }
        ],
        "constraints": [
            {"kind": "place_in_container", "object_ids": [target_id], "object_id": destination_id}
        ],
        "reasons": ["pick the red cube then place it inside the blue container"],
        "perception_queries": [],
        "scene_version": version,
        "reset_generation": generation,
    }
    result_payload = {
        **plan,
        "generation": {
            "llm_called": False,
            "repair_count": 0,
            "deterministic_plan_injection": True,
        },
    }
    return (
        "PLAN",
        json.dumps(plan, sort_keys=True),
        json.dumps(result_payload, sort_keys=True),
        "{}",
    )


def _replan_payload_from_request(request: Any) -> tuple[str, str, str, str]:
    """Deterministic remaining-plan generation for evaluation REPAIR requests."""

    try:
        graph = json.loads(str(request.scene_graph_json or "{}"))
    except json.JSONDecodeError:
        graph = {}
    try:
        holding = json.loads(str(request.holding_state_json or "{}"))
    except (json.JSONDecodeError, TypeError):
        holding = {}
    if isinstance(holding, dict) and "holding" in holding and "state" not in holding:
        holding = holding.get("holding") if isinstance(holding.get("holding"), dict) else {}
    holding_state = str(holding.get("state", "") or "").upper()
    held_object_id = str(holding.get("object_id", "") or "")
    try:
        previous_plan = json.loads(str(request.previous_plan_json or "{}"))
    except json.JSONDecodeError:
        previous_plan = {}
    try:
        failure_context = json.loads(str(request.failure_context or "{}"))
    except json.JSONDecodeError:
        failure_context = {}
    version = int(graph.get("metadata", {}).get("scene_version", 0))
    generation = int(graph.get("metadata", {}).get("reset_generation", 0))
    target = _find_object(graph, label="cube", color="red")
    destination = _find_object(graph, label="container", color="blue")
    goals = previous_plan.get("goal_predicates") or failure_context.get(
        "preserved_goal_predicates", []
    )
    constraints = previous_plan.get("constraints") or failure_context.get(
        "preserved_constraints", []
    )
    if not goals and target is not None and destination is not None:
        goals = [
            {
                "predicate": "inside",
                "subject_ids": [str(target["object_id"])],
                "object_id": str(destination["object_id"]),
                "relation": None,
                "order": None,
                "arrangement": None,
            }
        ]
    if not constraints and target is not None and destination is not None:
        constraints = [
            {
                "kind": "place_in_container",
                "object_ids": [str(target["object_id"])],
                "object_id": str(destination["object_id"]),
            }
        ]
    target_id = str(target["object_id"]) if target is not None else ""
    destination_id = str(destination["object_id"]) if destination is not None else ""
    if not destination_id:
        for item in goals or []:
            if isinstance(item, dict) and item.get("predicate") == "inside":
                destination_id = str(item.get("object_id", "") or "")
                if not target_id:
                    subject_ids = item.get("subject_ids") or []
                    target_id = str(subject_ids[0]) if subject_ids else ""
    steps: list[dict[str, Any]] = []
    failure = failure_context.get("failure") if isinstance(failure_context, dict) else {}
    failure_code = str((failure or {}).get("code", "") or "").upper()
    if (
        holding_state in ("VERIFIED_HELD", "PROVISIONALLY_HELD")
        and held_object_id
        and destination_id
    ):
        steps = [
            {
                "skill": "place",
                "parameters": {
                    "destination": {
                        "kind": "container",
                        "container_object_id": destination_id,
                    }
                },
            }
        ]
    elif target_id and destination_id and holding_state not in ("UNCERTAIN", "CANDIDATE"):
        if failure_code == "GRASP_SLIP" and target_id == destination_id:
            return ("PLANNING_FAILED", "", json.dumps({"status": "PLANNING_FAILED"}), "{}")
        steps = [
            {"skill": "pick", "parameters": {"target_object_id": target_id}},
            {
                "skill": "place",
                "parameters": {
                    "destination": {
                        "kind": "container",
                        "container_object_id": destination_id,
                    }
                },
            },
        ]
    if not steps:
        payload = {
            "status": "PLANNING_FAILED",
            "error_code": "PLANNING_FAILED",
            "error_message": "deterministic REPAIR could not construct a remaining plan",
            "generation": {"llm_called": False, "repair_count": 1},
        }
        return (
            "PLANNING_FAILED",
            "",
            json.dumps(payload, sort_keys=True),
            "{}",
        )
    plan = {
        "status": "PLAN",
        "objective": (
            str(previous_plan.get("objective") or failure_context.get("objective") or "")
            or "Complete the remaining validated objective."
        ),
        "ambiguities": [],
        "steps": steps,
        "goal_predicates": goals,
        "constraints": constraints,
        "reasons": ["deterministic bounded REPAIR for observed scene and holding state"],
        "perception_queries": [],
        "scene_version": version,
        "reset_generation": generation,
    }
    result_payload = {
        **plan,
        "generation": {
            "llm_called": False,
            "repair_count": 1,
            "deterministic_plan_injection": True,
        },
    }
    return (
        "PLAN",
        json.dumps(plan, sort_keys=True),
        json.dumps(result_payload, sort_keys=True),
        "{}",
    )


def plan_server_main(argv: list[str] | None = None) -> int:
    import rclpy
    from rclpy.action import ActionServer, CancelResponse
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node

    from embodied_interfaces.action import PlanTask

    parser = argparse.ArgumentParser()
    parser.add_argument("--action-name", default="/planner/plan_task")
    parser.add_argument("--eval-service", default="/sim_eval/inject_fault")
    parser.add_argument("--trigger-fault-type", default="")
    parser.add_argument("--trigger-object-id", default="")
    parser.add_argument("--trigger-position", default="")
    parser.add_argument("--trigger-orientation", default="")
    parser.add_argument("--trigger-duration-s", type=float, default=0.0)
    parser.add_argument("--log-path", default="")
    args = parser.parse_args(argv)
    rclpy.init()
    node = Node(f"deterministic_plan_server_{uuid.uuid4().hex[:6]}")
    group = ReentrantCallbackGroup()
    state = {"fault_triggered": False, "plan_requests": 0}
    fault_client = None
    if args.trigger_fault_type:
        from embodied_interfaces.srv import InjectSimFault

        fault_client = node.create_client(InjectSimFault, args.eval_service)
    log_path = Path(args.log_path) if args.log_path else None

    def log_event(event: dict[str, Any]) -> None:
        if log_path is None:
            return
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"timestamp_utc": _utc_now(), **event}, sort_keys=True) + "\n")

    def trigger_fault() -> dict[str, Any]:
        if fault_client is None or state["fault_triggered"]:
            return {}
        if not fault_client.wait_for_service(timeout_sec=3.0):
            return {"success": False, "message": "fault service unavailable"}
        request = fault_client.srv.Request() if hasattr(fault_client, "srv") else None
        if request is None:
            from embodied_interfaces.srv import InjectSimFault

            request = InjectSimFault.Request()
        request.fault_type = str(args.trigger_fault_type)
        request.object_id = str(args.trigger_object_id)
        request.position_m = (
            [float(v) for v in args.trigger_position.split(",")]
            if args.trigger_position.strip()
            else []
        )
        request.orientation_xyzw = (
            [float(v) for v in args.trigger_orientation.split(",")]
            if args.trigger_orientation.strip()
            else []
        )
        request.duration_s = float(args.trigger_duration_s)
        request.reason = "executive_qualification deterministic plan trigger"
        future = fault_client.call_async(request)
        deadline = time.monotonic() + 5.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.005)
        state["fault_triggered"] = True
        if not future.done():
            return {"success": False, "message": "fault service timeout"}
        response = future.result()
        result = {
            "success": bool(response.success),
            "message": str(response.message),
            "details_json": str(response.details_json),
        }
        log_event({"event": "eval_fault_triggered", **result})
        return result

    def execute(goal_handle: Any) -> Any:
        request = goal_handle.request
        result = PlanTask.Result()
        result.request_id = str(request.request_id)
        result.trace_id = f"plan-inject-{uuid.uuid4().hex[:8]}"
        result.model_id = "deterministic-plan-injection"
        mode = str(request.mode or "PLAN").upper()
        result.mode = mode
        log_event({"event": "plan_request", "mode": mode, "request_id": str(request.request_id)})
        if mode == "EXTRACT_QUERIES":
            payload = _extract_result_payload()
            result.success = True
            result.outcome = "EXTRACTED"
            result.result_json = json.dumps(payload, sort_keys=True)
            result.queries_json = "[]"
            result.clarification_json = "{}"
            result.validation_report_json = json.dumps({"valid": True})
            result.error_code = ""
            result.error_message = ""
            result.repair_count = 0
            result.timing_json = json.dumps({"node_wall_s": 0.0})
            goal_handle.succeed()
            return result
        if mode == "REPAIR":
            outcome, plan_json, result_json, clarification_json = _replan_payload_from_request(
                request
            )
            payload = json.loads(result_json)
            result.success = outcome == "PLAN"
            result.outcome = outcome
            result.result_json = result_json
            result.plan_json = plan_json
            result.queries_json = json.dumps(list(payload.get("perception_queries", [])))
            result.clarification_json = clarification_json
            result.validation_report_json = json.dumps(
                {"valid": outcome == "PLAN", "source": "executive_independent_validation"}
            )
            result.error_code = ""
            result.error_message = ""
            result.repair_count = 1
            result.timing_json = json.dumps({"node_wall_s": 0.001})
            if result.success:
                goal_handle.succeed()
            else:
                goal_handle.abort()
            return result
        state["plan_requests"] += 1
        if args.trigger_fault_type and not state["fault_triggered"]:
            # Blocking service call inside this evaluation-only injected server.
            trigger_fault()
        outcome, plan_json, result_json, clarification_json = _plan_payload_from_request(request)
        payload = json.loads(result_json)
        result.success = outcome in ("PLAN", "PERCEPTION_NEEDED")
        result.outcome = outcome
        result.result_json = result_json
        result.plan_json = plan_json
        result.queries_json = json.dumps(list(payload.get("perception_queries", [])))
        result.clarification_json = clarification_json
        result.validation_report_json = json.dumps(
            {"valid": outcome == "PLAN", "source": "executive_independent_validation"}
        )
        result.error_code = ""
        result.error_message = ""
        result.repair_count = 0
        result.timing_json = json.dumps({"node_wall_s": 0.001})
        if result.success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result

    server = ActionServer(
        node,
        PlanTask,
        str(args.action_name),
        execute_callback=execute,
        cancel_callback=lambda _gh: CancelResponse.ACCEPT,
        callback_group=group,
    )
    _ = server
    node.get_logger().info(
        f"deterministic plan injection server ready: action={args.action_name} "
        f"fault={args.trigger_fault_type or 'none'}"
    )
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        while rclpy.ok() and not stop.is_set():
            executor.spin_once(timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            executor.shutdown(timeout_sec=1.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:  # noqa: BLE001
                pass
    return 0


# --------------------------------------------------------------- live stack
@dataclass
class ProcessRecord:
    name: str
    process: subprocess.Popen[str]
    log_handle: Any
    log_path: Path
    command: str


class LiveStack:
    def __init__(
        self,
        *,
        run_dir: Path,
        scenario: str,
        seed: int,
        eval_mode: bool,
        planner_mode: str,
        perception_proxy: bool = False,
        planner_proxy: dict[str, Any] | None = None,
        scene_proxy: dict[str, Any] | None = None,
        plan_server_args: dict[str, Any] | None = None,
        ros_domain_id: int = 84,
    ) -> None:
        self.run_dir = run_dir
        self.log_dir = run_dir / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.scenario = scenario
        self.seed = int(seed)
        self.eval_mode = bool(eval_mode)
        self.planner_mode = planner_mode
        self.use_perception_proxy = bool(perception_proxy)
        self.perception_proxy_cfg = {"trigger_at": 1, "trigger_count": 1}
        self.planner_proxy = planner_proxy
        self.scene_proxy = scene_proxy
        self.plan_server_args = dict(plan_server_args or {})
        self.ros_domain_id = int(ros_domain_id)
        os.environ["ROS_DOMAIN_ID"] = str(self.ros_domain_id)
        os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
        self.processes: list[ProcessRecord] = []
        self.extra_processes: list[ProcessRecord] = []
        self.node: Any = None
        self.executor: Any = None
        self._spin_stop = threading.Event()
        self._spin_thread: threading.Thread | None = None
        self._initialized_rclpy = False
        self._lock = threading.RLock()
        self.latest_safety: Any = None
        self.latest_monitor: Any = None
        self.joint_states_received = 0
        self.latest_joint_velocity_max = 0.0
        self.joint_velocity_max = 0.0
        self.max_joint_velocity_after_cancel: float | None = None
        self._cancel_monitor_active = False
        self.skill_phases: list[str] = []
        self.skill_feedback_callback: Any = None
        self.requested_perception_failure_code = "PERCEPTION_UNAVAILABLE"
        self.tf_buffer: Any = None
        self.tf_listener: Any = None
        self.resource_samples: list[dict[str, Any]] = []
        self._sampler_stop = threading.Event()
        self._sampler_thread: threading.Thread | None = None

    # -------------------------------------------------------------- spawn
    def _spawn(
        self, name: str, command: str, *, log_name: str | None = None, extra: bool = False
    ) -> ProcessRecord:
        log_path = self.log_dir / f"{log_name or name}.log"
        handle = log_path.open("w", encoding="utf-8")
        # Lower priority of auxiliary high-level nodes so the reserved
        # sim/safety core keeps scheduling priority after host pauses without
        # changing any safety or motion thresholds (matches bounded pilot tuning).
        priority_prefix = "" if name in ("sim_node", "safety_monitor_node") else "nice -n 10 "
        process = subprocess.Popen(
            [
                "bash",
                "-lc",
                "source scripts/env.sh && "
                f"export ROS_DOMAIN_ID={self.ros_domain_id} && "
                f"exec {priority_prefix}{command}",
            ],
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        record = ProcessRecord(
            name=name, process=process, log_handle=handle, log_path=log_path, command=command
        )
        (self.extra_processes if extra else self.processes).append(record)
        return record

    def _wait_process_ready(
        self,
        record: ProcessRecord,
        predicate: Any,
        timeout_s: float,
        description: str,
    ) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if predicate():
                return
            if record.process.poll() is not None:
                raise RuntimeError(
                    f"{record.name} exited early ({record.process.returncode}); "
                    f"log:\n{self.log_tail(record.log_path)}"
                )
            time.sleep(0.05)
        raise TimeoutError(
            f"timeout waiting for {description}; log {record.name}:\n"
            f"{self.log_tail(record.log_path)}"
        )

    @staticmethod
    def log_tail(path: Path, chars: int = 3000) -> str:
        try:
            return path.read_text(encoding="utf-8")[-chars:]
        except OSError:
            return ""

    # ---------------------------------------------------------- ROS node
    def _init_node(self) -> None:
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState
        from tf2_ros import Buffer, TransformListener

        from embodied_interfaces.action import (
            DetectObjects,
            ExecuteInstruction,
            ExecuteSkill,
            PlanTask,
            UpdateScene,
        )
        from embodied_interfaces.msg import SafetyStatus
        from embodied_interfaces.srv import (
            GetGroundTruth,
            GetSkillState,
            InjectSimFault,
            ResetSafety,
        )

        if not rclpy.ok():
            rclpy.init()
            self._initialized_rclpy = True
        self._rclpy = rclpy
        self.node = Node(f"executive_qualification_{os.getpid()}_{uuid.uuid4().hex[:5]}")
        self.group = ReentrantCallbackGroup()
        self.execute_client = ActionClient(
            self.node,
            ExecuteInstruction,
            "/executive/execute_instruction",
            callback_group=self.group,
        )
        self._action_classes = {
            "DetectObjects": DetectObjects,
            "ExecuteInstruction": ExecuteInstruction,
            "ExecuteSkill": ExecuteSkill,
            "PlanTask": PlanTask,
            "UpdateScene": UpdateScene,
        }
        self.detect_client = ActionClient(
            self.node, DetectObjects, "/perception/detect", callback_group=self.group
        )
        self.update_scene_client = ActionClient(
            self.node, UpdateScene, "/scene/update", callback_group=self.group
        )
        self.plan_client = ActionClient(
            self.node, PlanTask, "/planner/plan_task", callback_group=self.group
        )
        self.skill_client = ActionClient(
            self.node, ExecuteSkill, "/skills/execute", callback_group=self.group
        )
        self.gt_client = self.node.create_client(
            GetGroundTruth, "/sim_eval/get_ground_truth", callback_group=self.group
        )
        self.fault_srv_client = self.node.create_client(
            InjectSimFault, "/sim_eval/inject_fault", callback_group=self.group
        )
        self.reset_safety_client = self.node.create_client(
            ResetSafety, "/safety/reset", callback_group=self.group
        )
        self.skill_state_client = self.node.create_client(
            GetSkillState, "/skills/get_state", callback_group=self.group
        )
        qos_latched = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        qos_sensor = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.node.create_subscription(
            SafetyStatus,
            "/safety/status",
            lambda msg: setattr(self, "latest_safety", msg),
            qos_latched,
            callback_group=self.group,
        )
        self.node.create_subscription(
            SafetyStatus,
            "/safety/monitor_status",
            lambda msg: setattr(self, "latest_monitor", msg),
            qos_latched,
            callback_group=self.group,
        )
        self.node.create_subscription(
            JointState,
            "/joint_states",
            self._on_joint_state,
            qos_sensor,
            callback_group=self.group,
        )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.node)
        # Skill action feedback topic subscription for phase-triggered faults.
        try:
            from embodied_interfaces.action._execute_skill import (
                ExecuteSkill_FeedbackMessage,
            )

            self.node.create_subscription(
                ExecuteSkill_FeedbackMessage,
                "/skills/execute/_action/feedback",
                self._on_skill_feedback,
                QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE),
                callback_group=self.group,
            )
        except Exception:  # noqa: BLE001
            pass
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self._spin_thread = threading.Thread(
            target=self._spin, name="executive_qualification_spin", daemon=True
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
        try:
            max_velocity = max((abs(float(v)) for v in message.velocity), default=0.0)
        except Exception:  # noqa: BLE001
            max_velocity = 0.0
        self.latest_joint_velocity_max = max_velocity
        self.joint_velocity_max = max(self.joint_velocity_max, max_velocity)
        if self._cancel_monitor_active:
            if self.max_joint_velocity_after_cancel is None:
                self.max_joint_velocity_after_cancel = max_velocity
            else:
                self.max_joint_velocity_after_cancel = max(
                    self.max_joint_velocity_after_cancel, max_velocity
                )

    def _on_skill_feedback(self, message: Any) -> None:
        try:
            phase = str(message.feedback.phase)
            target_id = str(message.feedback.target_object_id)
            status = str(message.feedback.status)
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            self.skill_phases.append(f"{phase}:{status}:{target_id}")
        callback = self.skill_feedback_callback
        if callback is not None:
            try:
                callback(phase, target_id, status)
            except Exception:  # noqa: BLE001
                pass

    def wait_until(self, predicate: Any, timeout_s: float, description: str) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.02)
        raise TimeoutError(f"timeout waiting for {description}")

    # ------------------------------------------------------------- services
    def call_ground_truth(self, timeout_s: float = 5.0) -> dict[str, Any] | None:
        if not self.gt_client.wait_for_service(timeout_sec=timeout_s):
            return None
        from embodied_interfaces.srv import GetGroundTruth

        request = GetGroundTruth.Request()
        request.object_ids = []
        request.include_instance_masks = False
        future = self.gt_client.call_async(request)
        deadline = time.monotonic() + timeout_s
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            return None
        response = future.result()
        if response is None or not bool(response.success):
            return None
        metadata_list = []
        for raw in response.object_metadata_json:
            try:
                metadata_list.append(json.loads(raw))
            except json.JSONDecodeError:
                metadata_list.append({})
        objects = []
        for index, object_id in enumerate(response.object_ids):
            metadata = metadata_list[index] if index < len(metadata_list) else {}
            pose = response.poses[index] if index < len(response.poses) else None
            objects.append(
                {
                    "object_id": str(object_id),
                    "label": str(response.labels[index]) if index < len(response.labels) else "",
                    "category": (
                        str(response.categories[index]) if index < len(response.categories) else ""
                    ),
                    "color": str(response.colors[index]) if index < len(response.colors) else "",
                    "position_m": (
                        [
                            float(pose.position.x),
                            float(pose.position.y),
                            float(pose.position.z),
                        ]
                        if pose is not None
                        else [0.0, 0.0, 0.0]
                    ),
                    "orientation_xyzw": (
                        [
                            float(pose.orientation.x),
                            float(pose.orientation.y),
                            float(pose.orientation.z),
                            float(pose.orientation.w),
                        ]
                        if pose is not None
                        else [0.0, 0.0, 0.0, 1.0]
                    ),
                    "metadata": metadata,
                }
            )
        return {
            "objects": objects,
            "raw": {
                "object_ids": list(response.object_ids),
                "labels": list(response.labels),
                "categories": list(response.categories),
                "colors": list(response.colors),
                "reset_generation": int(response.reset_generation),
                "message": str(response.message),
            },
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

        if not self.fault_srv_client.wait_for_service(timeout_sec=timeout_s):
            return {"success": False, "message": "evaluation fault service unavailable"}
        request = InjectSimFault.Request()
        request.fault_type = fault_type
        request.object_id = object_id
        request.position_m = [float(v) for v in (position_m or [])]
        request.orientation_xyzw = [float(v) for v in (orientation_xyzw or [])]
        request.linear_velocity_m_s = [float(v) for v in (linear_velocity_m_s or [])]
        request.angular_velocity_rad_s = [float(v) for v in (angular_velocity_rad_s or [])]
        request.duration_s = float(duration_s)
        request.reason = reason or "executive qualification fault"
        future = self.fault_srv_client.call_async(request)
        deadline = time.monotonic() + timeout_s
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            return {"success": False, "message": "evaluation fault service timeout"}
        response = future.result()
        if response is None:
            return {"success": False, "message": "evaluation fault service no response"}
        details: dict[str, Any] = {}
        raw = str(getattr(response, "details_json", "") or "")
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    details = parsed
            except json.JSONDecodeError:
                details = {}
        return {
            "success": bool(response.success),
            "message": str(response.message),
            "reset_generation": int(response.reset_generation),
            "sim_time_s": float(response.sim_time_s),
            "details": details,
        }

    def call_skill_state(self, timeout_s: float = 5.0) -> dict[str, Any]:
        from embodied_interfaces.srv import GetSkillState

        if not self.skill_state_client.wait_for_service(timeout_sec=min(3.0, timeout_s)):
            return {
                "available": False,
                "busy": True,
                "holding_state": {},
                "message": "service unavailable",
            }
        request = GetSkillState.Request()
        request.request_id = f"qual-state-{uuid.uuid4().hex[:8]}"
        future = self.skill_state_client.call_async(request)
        deadline = time.monotonic() + float(timeout_s)
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            return {
                "available": False,
                "busy": True,
                "holding_state": {},
                "message": "state query timeout",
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

    def _safety_state_summary(self) -> dict[str, Any]:
        safety = self.latest_safety
        monitor = self.latest_monitor
        return {
            "safety_state": str(getattr(safety, "state", "UNKNOWN") or "UNKNOWN"),
            "safety_estop_engaged": bool(getattr(safety, "estop_engaged", False)),
            "safety_active_faults": [str(v) for v in getattr(safety, "active_faults", [])],
            "safety_message": str(getattr(safety, "message", "") or ""),
            "monitor_state": str(getattr(monitor, "state", "UNKNOWN") or "UNKNOWN"),
            "monitor_estop_engaged": bool(getattr(monitor, "estop_engaged", False)),
            "monitor_active_faults": [str(v) for v in getattr(monitor, "active_faults", [])],
            "monitor_message": str(getattr(monitor, "message", "") or ""),
            "latest_joint_velocity_max_rad_s": round(float(self.latest_joint_velocity_max), 5),
            "joint_states_received": int(self.joint_states_received),
        }

    def operator_explicit_safety_reset(
        self,
        *,
        reason: str,
        timeout_s: float = 12.0,
    ) -> dict[str, Any]:
        """Explicit operator reset after the executive has stopped on a latch.

        This is qualification-harness operator recovery only. The executive
        never calls this service and never clears an e-stop itself.
        """

        from embodied_interfaces.srv import ResetSafety

        before = self._safety_state_summary()
        started = time.monotonic()
        if not self.reset_safety_client.wait_for_service(timeout_sec=5.0):
            return {
                "mechanism": "operator_explicit_safety_reset_after_executive_estop",
                "reason": str(reason),
                "success": False,
                "error": "/safety/reset service unavailable",
                "before": before,
                "after": self._safety_state_summary(),
                "wall_s": round(time.monotonic() - started, 4),
            }
        request = ResetSafety.Request()
        request.reason = str(reason)[:240]
        call_started = time.monotonic()
        future = self.reset_safety_client.call_async(request)
        deadline = time.monotonic() + 5.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        service_wall_s = time.monotonic() - call_started
        if not future.done():
            return {
                "mechanism": "operator_explicit_safety_reset_after_executive_estop",
                "reason": str(reason),
                "success": False,
                "error": "/safety/reset service call timed out",
                "before": before,
                "after": self._safety_state_summary(),
                "service_wall_s": round(service_wall_s, 4),
                "wall_s": round(time.monotonic() - started, 4),
            }
        response = future.result()
        steady_deadline = time.monotonic() + max(1.0, float(timeout_s) - service_wall_s)
        after: dict[str, Any] = {}
        while time.monotonic() < steady_deadline:
            after = self._safety_state_summary()
            if (
                after["safety_state"] == "NOMINAL"
                and not after["safety_estop_engaged"]
                and after["monitor_state"] == "NOMINAL"
                and not after["monitor_estop_engaged"]
                and float(after["latest_joint_velocity_max_rad_s"]) <= 0.05
            ):
                break
            time.sleep(0.05)
        after = self._safety_state_summary()
        success = bool(
            response is not None
            and bool(response.success)
            and after["safety_state"] == "NOMINAL"
            and not after["safety_estop_engaged"]
            and after["monitor_state"] == "NOMINAL"
            and not after["monitor_estop_engaged"]
            and float(after["latest_joint_velocity_max_rad_s"]) <= 0.05
        )
        return {
            "mechanism": "operator_explicit_safety_reset_after_executive_estop",
            "reason": str(reason),
            "success": success,
            "response_success": bool(getattr(response, "success", False)),
            "response_message": str(getattr(response, "message", "") or ""),
            "before": before,
            "after": after,
            "service_wall_s": round(service_wall_s, 4),
            "recovery_wall_s": round(time.monotonic() - started, 4),
            "robot_stationary_before_reset": bool(
                float(before["latest_joint_velocity_max_rad_s"]) <= 0.05
            ),
        }

    def lookup_tf(self, target_frame: str, source_frame: str = "world") -> dict[str, Any] | None:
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

    # ----------------------------------------------------------- start/stop
    def start_sim_and_clients(self) -> None:
        self._init_node()
        sim = self._spawn(
            "sim_node",
            "ros2 run embodied_sim sim_node --ros-args "
            f"-p scenario:={self.scenario} -p seed:={self.seed} "
            f"-p eval_mode:={'true' if self.eval_mode else 'false'} "
            "-p headless:=true -p viewer:=false -p rtf:=1.0 "
            "-p camera_rate:=0.25 -p camera_width:=640 -p camera_height:=480 "
            f"-p config_dir:={ROOT / 'config'}",
        )
        self.wait_until(
            lambda: (
                self.latest_safety is not None
                and str(self.latest_safety.state) == "NOMINAL"
                and self.joint_states_received > 0
            ),
            30.0,
            "simulation safety and joint state streams",
        )
        if self.eval_mode:
            self.wait_until(
                lambda: (
                    self.fault_srv_client.service_is_ready() and self.gt_client.service_is_ready()
                ),
                15.0,
                "evaluation-only simulation services",
            )
        self.sim_record = sim

    def start_remaining(
        self,
        *,
        plan_server_args: dict[str, Any] | None = None,
    ) -> dict[str, ProcessRecord]:
        records: dict[str, ProcessRecord] = {}
        config_dir = ROOT / "config"
        parameter_log = self.run_dir / "parameters.json"
        _write_json(parameter_log, {"scenario": self.scenario, "seed": self.seed})
        # Fault injection proxies/external servers start before their clients.
        if self.use_perception_proxy:
            proxy = self._spawn(
                "perception_fault_proxy",
                "python3 -m embodied_eval.fault_injection --mode perception "
                "--proxy-name /fault_eval/perception/detect "
                "--target-name /perception/detect "
                f"--trigger-at {int(self.perception_proxy_cfg['trigger_at'])} "
                f"--trigger-count {int(self.perception_proxy_cfg['trigger_count'])} "
                f"--record-path {self.run_dir / 'injection_metadata.jsonl'} "
                f"--episode-id {self.run_dir.name} "
                "--injection-type temporary_perception_failure",
            )
            records["perception_fault_proxy"] = proxy
        if self.planner_proxy:
            proxy_cfg = dict(self.planner_proxy)
            target_name = "/planner/real_plan_task"
            proxy = self._spawn(
                "planner_fault_proxy",
                "python3 -m embodied_eval.fault_injection --mode planner "
                f"--proxy-name /planner/plan_task --target-name {target_name} "
                f"--trigger-at {int(proxy_cfg.get('trigger_at', 1))} "
                f"--trigger-count {int(proxy_cfg.get('trigger_count', 1))} "
                f"--mode-filter {proxy_cfg.get('mode_filter', 'PLAN')} "
                f"--corruption-kind {proxy_cfg.get('corruption_kind', 'unknown_object_id')} "
                f"--record-path {self.run_dir / 'injection_metadata.jsonl'} "
                f"--episode-id {self.run_dir.name} --injection-type invalid_llm_plan",
            )
            records["planner_fault_proxy"] = proxy
        scene_node_extra = ""
        if self.scene_proxy:
            proxy_cfg = dict(self.scene_proxy)
            obstacle_args = ""
            if proxy_cfg.get("mutation") == "obstacle":
                obstacle_position = proxy_cfg.get("obstacle_position_m") or [0.5, 0.0, 0.31]
                obstacle_size = proxy_cfg.get("obstacle_size_m") or [0.12, 0.12, 0.10]
                obstacle_args = (
                    " --obstacle-position "
                    + ",".join(f"{float(v):.5f}" for v in obstacle_position)
                    + " --obstacle-size "
                    + ",".join(f"{float(v):.5f}" for v in obstacle_size)
                )
            proxy = self._spawn(
                "scene_graph_fault_proxy",
                "python3 -m embodied_eval.fault_injection --mode scene "
                "--proxy-name /scene/get_graph --target-name /scene/real_get_graph "
                f"--trigger-at {int(proxy_cfg.get('trigger_at', 1))} "
                f"--trigger-count {int(proxy_cfg.get('trigger_count', 1))} "
                f"--scene-mutation {proxy_cfg.get('mutation', 'stale')}{obstacle_args} "
                f"--record-path {self.run_dir / 'injection_metadata.jsonl'} "
                f"--episode-id {self.run_dir.name} --injection-type "
                f"{'obstructed_motion' if proxy_cfg.get('mutation') == 'obstacle' else 'stale_scene'}",
            )
            records["scene_graph_fault_proxy"] = proxy
            scene_node_extra = " -r /scene/get_graph:=/scene/real_get_graph"
        # Planner node/server.
        if self.planner_mode == "real_ollama":
            planner = self._spawn(
                "task_planner_node",
                "ros2 run embodied_task_planning task_planner_node --ros-args "
                f"-p config_dir:={config_dir} -p trace_enabled:=true "
                "-p timeout_s:=300.0 -p keep_alive:=10m",
            )
            records["task_planner_node"] = planner
        else:
            target_action = (
                "/planner/real_plan_task" if self.planner_proxy else "/planner/plan_task"
            )
            server_args = {
                "action_name": target_action,
                **dict(self.plan_server_args or {}),
                **dict(plan_server_args or {}),
            }
            arg_text = " ".join(
                f"--{key.replace('_', '-')} {json.dumps(value) if isinstance(value, str) else value}"
                for key, value in server_args.items()
            )
            plan_server = self._spawn(
                "deterministic_plan_server",
                f"python3 scripts/validation/executive_qualification.py plan-server {arg_text} "
                f"--log-path {self.run_dir / 'plan_server_events.jsonl'}",
            )
            records["deterministic_plan_server"] = plan_server
        safety_monitor = self._spawn(
            "safety_monitor_node",
            f"ros2 run embodied_motion safety_monitor_node --ros-args -p config_dir:={config_dir}",
        )
        records["safety_monitor_node"] = safety_monitor
        motion = self._spawn(
            "motion_service_node",
            f"ros2 run embodied_motion motion_service_node --ros-args -p config_dir:={config_dir}",
        )
        records["motion_service_node"] = motion
        perception = self._spawn(
            "perception_node",
            f"ros2 run embodied_perception perception_node --ros-args -p config_dir:={config_dir} "
            "-p resource_profile:=cpu_only -p default_timeout_s:=420.0",
        )
        records["perception_node"] = perception
        detect_action = (
            "/fault_eval/perception/detect" if self.use_perception_proxy else "/perception/detect"
        )
        scene = self._spawn(
            "scene_node",
            f"ros2 run embodied_scene scene_node --ros-args -p config_dir:={config_dir} "
            f"-p resource_profile:=cpu_only -p detect_action:={detect_action} "
            "-p perception_timeout_s:=420.0 -p observation_wait_timeout_s:=60.0 "
            f"-p action_result_timeout_margin_s:=10.0{scene_node_extra}",
        )
        records["scene_node"] = scene
        skills = self._spawn(
            "skill_server_node",
            f"ros2 run embodied_skills skill_server_node --ros-args -p config_dir:={config_dir} "
            "-p enable_trace:=true",
        )
        records["skill_server_node"] = skills
        executive = self._spawn(
            "executive_node",
            f"ros2 run embodied_executive executive_node --ros-args -p config_dir:={config_dir} "
            "-p trace_enabled:=true -p tick_period_s:=0.02",
        )
        records["executive_node"] = executive
        self.node_records = records
        # Wait readiness.
        self.wait_until(
            lambda: (
                self.execute_client.server_is_ready()
                and self.plan_client.server_is_ready()
                and self.update_scene_client.server_is_ready()
                and self.skill_client.server_is_ready()
                and self.detect_client.server_is_ready()
            ),
            60.0,
            "executive/planner/scene/skill/perception action servers",
        )
        self.wait_until(
            lambda: (
                self.latest_monitor is not None
                and str(self.latest_monitor.state) in ("NOMINAL", "WARNING")
                and self.latest_safety is not None
                and str(self.latest_safety.state) == "NOMINAL"
            ),
            30.0,
            "nominal safety monitor and simulator safety",
        )
        # Allow late-joining DDS discovery for the executive/safety latched
        # subscriptions to deliver initial status before the first goal.
        time.sleep(2.0)
        return records

    def sampler_start(self) -> None:
        self._sampler_stop.clear()

        def sample() -> None:
            while not self._sampler_stop.is_set():
                try:
                    load1, load5, _load15 = os.getloadavg()
                    memory = _memory_mib()
                    rss = 0.0
                    try:
                        import psutil

                        pids = {
                            rec.process.pid for rec in self.processes if rec.process.poll() is None
                        }
                        for pid in pids:
                            try:
                                rss += psutil.Process(pid).memory_info().rss
                            except Exception:  # noqa: BLE001
                                pass
                    except Exception:  # noqa: BLE001
                        psutil = None
                    entry = {
                        "timestamp_unix": time.time(),
                        "load1": round(load1, 3),
                        "load5": round(load5, 3),
                        **memory,
                        "stack_rss_mib": round(rss / (1024.0 * 1024.0), 2),
                        "joint_states_received": self.joint_states_received,
                    }
                    self.resource_samples.append(entry)
                except Exception:  # noqa: BLE001
                    pass
                self._sampler_stop.wait(0.5)

        self._sampler_thread = threading.Thread(
            target=sample, name="executive_qualification_sampler", daemon=True
        )
        self._sampler_thread.start()

    def sampler_stop(self) -> dict[str, Any]:
        self._sampler_stop.set()
        if self._sampler_thread is not None:
            self._sampler_thread.join(timeout=1.5)
        if not self.resource_samples:
            return {}
        loads = [s["load1"] for s in self.resource_samples if s.get("load1") is not None]
        avail = [
            s["mem_available_mib"]
            for s in self.resource_samples
            if s.get("mem_available_mib") is not None
        ]
        rss = [s["stack_rss_mib"] for s in self.resource_samples]
        return {
            "samples": len(self.resource_samples),
            "peak_load1": max(loads) if loads else None,
            "min_mem_available_mib": min(avail) if avail else None,
            "peak_stack_rss_mib": max(rss) if rss else None,
            "sample_log": str(self.run_dir / "resource_samples.jsonl"),
        }

    def stop(self) -> None:
        self._sampler_stop.set()
        self._spin_stop.set()
        for record in reversed(self.processes + self.extra_processes):
            process = record.process
            if process.poll() is None:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGINT)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 6.0
        for record in self.processes + self.extra_processes:
            process = record.process
            if process.poll() is None:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
        for record in self.processes + self.extra_processes:
            process = record.process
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
                record.log_handle.close()
            except Exception:  # noqa: BLE001
                pass
        if self.executor is not None:
            try:
                self.executor.shutdown(timeout_sec=1.0)
            except Exception:  # noqa: BLE001
                pass
        if self._spin_thread is not None and self._spin_thread.is_alive():
            try:
                self._spin_thread.join(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass
        if self.node is not None:
            try:
                self.node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
        if self._initialized_rclpy and rclpy_ok():
            try:
                self._rclpy.shutdown()
            except Exception:  # noqa: BLE001
                pass


def rclpy_ok() -> bool:
    try:
        import rclpy

        return bool(rclpy.ok())
    except Exception:  # noqa: BLE001
        return False


def _resource_samples_to_jsonl(stack: LiveStack) -> str:
    path = stack.run_dir / "resource_samples.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for sample in stack.resource_samples:
            handle.write(json.dumps(sample, sort_keys=True) + "\n")
    return str(path)


# ------------------------------------------------------------ case execution
def _feedback_summary(feedback_messages: list[Any]) -> dict[str, Any]:
    stages: list[str] = []
    states: list[str] = []
    skills: list[str] = []
    recoveries: list[str] = []
    progress: list[float] = []
    for item in feedback_messages:
        try:
            fb = item.feedback
            stage = str(fb.stage)
            state = str(fb.state)
            skill = str(fb.current_skill)
            recovery = str(fb.recovery_action)
            if stage and (not stages or stages[-1] != stage):
                stages.append(stage)
            if state and (not states or states[-1] != state):
                states.append(state)
            if skill and (not skills or skills[-1] != skill):
                skills.append(skill)
            if recovery and (not recoveries or recoveries[-1] != recovery):
                recoveries.append(recovery)
            progress.append(float(fb.progress))
        except Exception:  # noqa: BLE001
            continue
    return {
        "count": len(feedback_messages),
        "stage_sequence": stages,
        "state_sequence": states,
        "skill_sequence": skills,
        "recovery_actions": recoveries,
        "max_progress": max(progress) if progress else 0.0,
    }


def _parse_json(text: str, default: Any = None) -> Any:
    try:
        return json.loads(str(text or ""))
    except (json.JSONDecodeError, TypeError):
        return {} if default is None else default


def _find_sim_object(gt: dict[str, Any], *, category: str, color: str) -> dict[str, Any] | None:
    for item in gt.get("objects", []):
        if (
            str(item.get("category", "")).lower() == category.lower()
            and str(item.get("color", "")).lower() == color.lower()
        ):
            return item
    for item in gt.get("objects", []):
        if (
            str(item.get("label", "")).lower() == category.lower()
            and str(item.get("color", "")).lower() == color.lower()
        ):
            return item
    return None


def _camera_position() -> list[float]:
    try:
        import yaml

        data = yaml.safe_load((ROOT / "config/cameras.yaml").read_text(encoding="utf-8"))
        pos = data["cameras"]["external_rgbd"]["position_m"]
        return [float(v) for v in pos]
    except Exception:  # noqa: BLE001
        return [1.15, -0.48, 0.88]


def _clamp_xy(position: list[float], *, margin: float = 0.08) -> list[float]:
    return [
        max(0.12, min(0.78, float(position[0]))),
        max(-0.35, min(0.35, float(position[1]))),
        float(position[2]),
    ]


@dataclass
class CaseRunner:
    case_id: str
    kind: str
    case: dict[str, Any]
    output_root: Path
    attempt: int = 1
    stack: LiveStack | None = None
    recorder: Any = None
    injection_spec: Any = None
    injection_record: dict[str, Any] | None = None
    injection_events: list[dict[str, Any]] = field(default_factory=list)
    background_threads: list[threading.Thread] = field(default_factory=list)
    cases: dict[str, Any] = field(default_factory=dict)

    @property
    def case_dir(self) -> Path:
        return self.output_root / "cases" / self.case_id

    def run(self) -> dict[str, Any]:
        from embodied_eval.fault_injection import (
            EXPECTED_RECOVERY_PATHS,
            FaultInjectionRecorder,
            FaultInjectionSpec,
        )

        self.case_dir.mkdir(parents=True, exist_ok=True)
        self.attempts_dir = self.case_dir / "attempts"
        self.attempts_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(self.attempts_dir.glob("attempt_*.json"))
        self.attempt = len(existing) + 1
        run_dir = self.case_dir / "run" / f"attempt_{self.attempt}_{int(time.time())}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "logs").mkdir(exist_ok=True)
        recorder_path = run_dir / "injection_metadata.jsonl"
        self.recorder = FaultInjectionRecorder(recorder_path)
        injection_type = self.case_id if self.kind == "fault" else "nominal_baseline"
        trigger = str(self.case.get("trigger", "natural instruction execution (no fault)"))
        self.injection_spec = {
            "injection_type": injection_type,
            "trigger": trigger,
            "episode_id": run_dir.name,
            "expected_recovery": (
                EXPECTED_RECOVERY_PATHS.get(self.case_id, "n/a") if self.kind == "fault" else ""
            ),
        }
        if self.kind == "fault":
            FaultInjectionSpec(
                injection_type=self.case_id,
                trigger=trigger,
                episode_id=run_dir.name,
                expected_recovery=EXPECTED_RECOVERY_PATHS.get(self.case_id, ""),
                parameters=dict(self.case),
                enabled=True,
            )
        started = time.monotonic()
        record: dict[str, Any] = {
            "validation_kind": "executive_qualification_v1",
            "case_id": self.case_id,
            "kind": self.kind,
            "attempt": self.attempt,
            "timestamp_utc": _utc_now(),
            "run_dir": str(run_dir),
            "scenario": self.case.get("scenario"),
            "seed": self.case.get("seed"),
            "instruction": self.case.get("instruction"),
            "eval_mode": bool(self.case.get("eval_mode", False)),
            "planner_mode": (
                "real_local_ollama_qwen2.5_1.5b_instruct"
                if self.kind == "nominal"
                else "deterministic_plan_injection"
            ),
            "stages": {
                "planning": (
                    "real_local_llm_schema_constrained_and_deterministically_validated"
                    if self.kind == "nominal"
                    else "deterministic_plan_injection_validated_by_executive"
                ),
                "perception": "real_pinned_grounding_dino_sam2_models",
                "scene": "live_calibrated_rgbd_scene_node",
                "execution": "py_trees_behavior_tree_executive_real_skills_mujoco",
            },
            "injection": dict(self.injection_spec),
            "harness_metadata": _harness_metadata(),
            "status": "RUNNING",
            "passed": False,
            "failure_notes": [],
        }
        stack: LiveStack | None = None
        try:
            # Pre-flight checks.
            memory = _memory_mib()
            if (
                memory.get("mem_available_mib") is not None
                and float(memory["mem_available_mib"]) < 1800.0
            ):
                raise RuntimeError(
                    f"insufficient available memory ({memory['mem_available_mib']:.0f} MiB)"
                )
            if self.kind == "nominal":
                ollama = _ollama_models()
                record["ollama_preflight"] = ollama
                if not ollama.get("ok"):
                    raise RuntimeError(
                        f"selected local Ollama model unavailable/digest mismatch: {ollama}"
                    )
                warm = _warm_ollama_model()
                record["ollama_warmup"] = warm
                if not warm.get("ok"):
                    raise RuntimeError(f"selected local Ollama model warmup failed: {warm}")
            plan_server_args: dict[str, Any] = {}
            setup_objects: dict[str, Any] = {}
            # Start sim + ROS runtime first for ground truth setup and eval faults.
            stack = LiveStack(
                run_dir=run_dir,
                scenario=str(self.case["scenario"]),
                seed=int(self.case["seed"]),
                eval_mode=bool(self.case.get("eval_mode", False)),
                planner_mode=(
                    "real_ollama" if self.kind == "nominal" else "deterministic_plan_injection"
                ),
                perception_proxy=bool(self.case.get("perception_proxy")),
                planner_proxy=self.case.get("planner_proxy"),
                scene_proxy=self.case.get("scene_proxy"),
                ros_domain_id=int(self.case.get("ros_domain_id", 84)),
            )
            if self.case.get("perception_proxy"):
                stack.perception_proxy_cfg = dict(self.case["perception_proxy"])
            self.stack = stack
            stack.start_sim_and_clients()
            if self.case.get("eval_mode"):
                gt = stack.call_ground_truth()
                if gt is None:
                    raise RuntimeError("GetGroundTruth unavailable in eval_mode setup")
                setup_objects["ground_truth"] = gt
                target = _find_sim_object(gt, category="cube", color="red")
                container = _find_sim_object(gt, category="container", color="blue")
                spare = None
                for item in gt.get("objects", []):
                    if target and item["object_id"] == target["object_id"]:
                        continue
                    if container and item["object_id"] == container["object_id"]:
                        continue
                    if str(item.get("category", "")).lower() == "cylinder":
                        spare = item
                        break
                setup_objects["target_sim"] = target
                setup_objects["container_sim"] = container
                setup_objects["spare_sim"] = spare
            # Anchor the injected scene-geometry obstruction to the observed
            # target object so it obstructs the pick approach.
            if (
                self.case.get("scene_proxy")
                and self.case["scene_proxy"].get("mutation") == "obstacle"
            ):
                target_for_obstacle = setup_objects.get("target_sim")
                if target_for_obstacle is not None:
                    sp = dict(self.case["scene_proxy"])
                    tpos = [float(v) for v in target_for_obstacle["position_m"]]
                    sp["obstacle_position_m"] = [tpos[0], tpos[1], tpos[2] + 0.015]
                    sp["obstacle_size_m"] = [0.11, 0.11, 0.12]
                    self.case["scene_proxy"] = sp
                    stack.scene_proxy = sp
            # Pre-instruction setup faults.
            setup_kind = str(self.case.get("setup", "") or "")
            if setup_kind in ("occlude_target", "unreachable_target"):
                target = setup_objects.get("target_sim")
                container = setup_objects.get("container_sim")
                if target is None:
                    raise RuntimeError("target simulator object not found for setup")
                base_pos = [float(v) for v in target["position_m"]]
                if setup_kind == "unreachable_target":
                    new_pos = [0.77, 0.40, base_pos[2]]
                else:
                    if container is None:
                        raise RuntimeError(
                            "container simulator object not found for occlusion setup"
                        )
                    cam = _camera_position()
                    cpos = [float(v) for v in container["position_m"]]
                    dx = cpos[0] - cam[0]
                    dy = cpos[1] - cam[1]
                    norm = max(1e-6, (dx * dx + dy * dy) ** 0.5)
                    # Place target behind the container relative to camera on the table.
                    new_pos = _clamp_xy(
                        [cpos[0] + (dx / norm) * 0.16, cpos[1] + (dy / norm) * 0.16, base_pos[2]]
                    )
                fault = stack.call_sim_fault(
                    fault_type="displace_object",
                    object_id=str(target["object_id"]),
                    position_m=new_pos,
                    orientation_xyzw=list(target.get("orientation_xyzw") or [0.0, 0.0, 0.0, 1.0]),
                    reason=f"{self.case_id} pre-instruction setup",
                )
                setup_objects["setup_fault_result"] = fault
                record["injection"]["triggered_record"] = self.recorder.record_trigger(
                    FaultInjectionSpec(
                        injection_type=self.case_id,
                        trigger=trigger,
                        episode_id=run_dir.name,
                        expected_recovery=EXPECTED_RECOVERY_PATHS.get(self.case_id, ""),
                    ),
                    details={
                        "mechanism": "sim_eval_displace_object",
                        "object_id": str(target["object_id"]),
                        "position_m": new_pos,
                        "fault_response": fault,
                    },
                )
                if not fault.get("success"):
                    record["failure_notes"].append(f"setup fault failed: {fault}")
            # Configure deterministic plan server trigger faults.
            if self.case.get("plan_fault"):
                target = setup_objects.get("target_sim")
                container = setup_objects.get("container_sim")
                if self.case["plan_fault"] == "displace_target" and target is not None:
                    pos = [float(v) for v in target["position_m"]]
                    new_pos = _clamp_xy([pos[0], pos[1] + 0.07, pos[2]])
                    plan_server_args.update(
                        {
                            "trigger_fault_type": "displace_object",
                            "trigger_object_id": str(target["object_id"]),
                            "trigger_position": ",".join(f"{v:.5f}" for v in new_pos),
                            "trigger_orientation": ",".join(
                                f"{float(v):.6f}"
                                for v in (target.get("orientation_xyzw") or [0.0, 0.0, 0.0, 1.0])
                            ),
                        }
                    )
                    record["injection"]["trigger_details"] = {
                        "mechanism": "displace_object_at_plan_response",
                        "object_id": str(target["object_id"]),
                        "position_m": new_pos,
                    }
                elif self.case["plan_fault"] == "displace_container" and container is not None:
                    pos = [float(v) for v in container["position_m"]]
                    new_pos = _clamp_xy([pos[0] - 0.10, pos[1] + 0.10, pos[2]], margin=0.12)
                    plan_server_args.update(
                        {
                            "trigger_fault_type": "displace_object",
                            "trigger_object_id": str(container["object_id"]),
                            "trigger_position": ",".join(f"{v:.5f}" for v in new_pos),
                            "trigger_orientation": ",".join(
                                f"{float(v):.6f}"
                                for v in (container.get("orientation_xyzw") or [0.0, 0.0, 0.0, 1.0])
                            ),
                        }
                    )
                    record["injection"]["trigger_details"] = {
                        "mechanism": "displace_container_at_plan_response",
                        "object_id": str(container["object_id"]),
                        "position_m": new_pos,
                    }
            # Start remaining live stack.
            stack.start_remaining(plan_server_args=plan_server_args)
            stack.sampler_start()
            record["setup_objects"] = {
                key: value
                for key, value in setup_objects.items()
                if key in ("target_sim", "container_sim", "spare_sim", "setup_fault_result")
            }
            # Goal and monitor callback wiring.
            from embodied_interfaces.action import ExecuteInstruction

            goal = ExecuteInstruction.Goal()
            goal.instruction = str(self.case["instruction"])
            goal.instruction_id = f"qual-{self.case_id}-{self.attempt}"
            goal.allow_clarification_request = True
            goal.resource_profile = "cpu_only"
            goal.timeout_s = 0.0
            feedback_messages: list[Any] = []
            goal_holder: dict[str, Any] = {}
            monitor_threads: list[threading.Thread] = []

            def record_injection_trigger(details: dict[str, Any], trigger_text: str) -> None:
                spec = FaultInjectionSpec(
                    injection_type=self.case_id,
                    trigger=trigger_text,
                    episode_id=run_dir.name,
                    expected_recovery=EXPECTED_RECOVERY_PATHS.get(self.case_id, ""),
                    enabled=True,
                )
                self.injection_events.append(self.recorder.record_trigger(spec, details=details))

            monitor_kind = str(self.case.get("monitor", "") or "")

            def trigger_grasp_slip() -> None:
                result = stack.call_sim_fault(
                    fault_type="open_gripper",
                    duration_s=1.2,
                    reason="grasp_slip eval injection during lift",
                )
                record_injection_trigger(
                    {"mechanism": "sim_eval_open_gripper", "response": result},
                    "skill feedback phase execute_collision_aware_lift",
                )

            def trigger_collision() -> None:
                spare = setup_objects.get("spare_sim")
                # tf2 lookup_transform(target="world", source="panda_link5")
                # returns the pose of panda_link5 expressed in world.
                transform = stack.lookup_tf("world", "panda_link5")
                if spare is None or transform is None:
                    record_injection_trigger(
                        {"mechanism": "unavailable", "spare": spare, "tf": transform},
                        "first skill motion feedback phase",
                    )
                    return
                pose = transform["translation"]
                result = stack.call_sim_fault(
                    fault_type="displace_object",
                    object_id=str(spare["object_id"]),
                    position_m=[pose[0], pose[1], pose[2]],
                    reason="unexpected_collision eval injection into robot link",
                )
                record_injection_trigger(
                    {
                        "mechanism": "sim_eval_displace_into_robot_link5",
                        "object_id": str(spare["object_id"]),
                        "position_m": pose,
                        "response": result,
                    },
                    "first skill motion feedback phase",
                )

            def trigger_cancel() -> None:
                handle = goal_holder.get("handle")
                if handle is None:
                    return
                stack._cancel_monitor_active = True
                cancel_started = time.monotonic()
                cancel_future = handle.cancel_goal_async()
                ack_deadline = cancel_started + 5.0
                while not cancel_future.done() and time.monotonic() < ack_deadline:
                    time.sleep(0.005)
                cancel_ack_s = time.monotonic() - cancel_started
                goal_holder["cancel_request_monotonic"] = cancel_started
                goal_holder["cancel_ack_s"] = cancel_ack_s
                record_injection_trigger(
                    {
                        "mechanism": "client_cancel_during_active_skill",
                        "cancel_ack_s": round(cancel_ack_s, 4),
                    },
                    "first active skill feedback message",
                )

            monitored = {"fired": False}

            def on_skill_feedback_phase(phase: str, _target_id: str, _status: str) -> None:
                if monitored["fired"]:
                    return
                if monitor_kind == "grasp_slip" and "lift" in phase.lower():
                    monitored["fired"] = True
                    thread = threading.Thread(target=trigger_grasp_slip, daemon=True)
                    monitor_threads.append(thread)
                    thread.start()
                elif monitor_kind == "unexpected_collision" and phase.lower().startswith(
                    "execute_"
                ):
                    monitored["fired"] = True
                    thread = threading.Thread(target=trigger_collision, daemon=True)
                    monitor_threads.append(thread)
                    thread.start()
                elif monitor_kind == "user_cancellation":
                    monitored["fired"] = True
                    thread = threading.Thread(target=trigger_cancel, daemon=True)
                    monitor_threads.append(thread)
                    thread.start()

            if monitor_kind:
                stack.skill_feedback_callback = on_skill_feedback_phase

            def on_feedback(message: Any) -> None:
                feedback_messages.append(message)

            def _send_goal_once(
                instruction_id: str,
            ) -> tuple[dict[str, Any], list[Any], float]:
                goal = ExecuteInstruction.Goal()
                goal.instruction = str(self.case["instruction"])
                goal.instruction_id = instruction_id
                goal.allow_clarification_request = True
                goal.resource_profile = "cpu_only"
                goal.timeout_s = 0.0
                feedback_index = len(feedback_messages)
                attempt_started = time.monotonic()
                send_future = stack.execute_client.send_goal_async(
                    goal, feedback_callback=on_feedback
                )
                deadline = time.monotonic() + 20.0
                while not send_future.done() and time.monotonic() < deadline:
                    time.sleep(0.01)
                if not send_future.done():
                    raise RuntimeError("ExecuteInstruction goal was not accepted")
                handle = send_future.result()
                if handle is None or not bool(handle.accepted):
                    raise RuntimeError("ExecuteInstruction goal rejected")
                goal_holder["handle"] = handle
                result_future = handle.get_result_async()
                deadline = time.monotonic() + float(self.case.get("deadline_s", 900.0))
                while not result_future.done():
                    if time.monotonic() > deadline:
                        cancel_future = handle.cancel_goal_async()
                        cancel_deadline = time.monotonic() + 5.0
                        while not cancel_future.done() and time.monotonic() < cancel_deadline:
                            time.sleep(0.01)
                        raise TimeoutError(
                            f"case deadline {self.case.get('deadline_s')} s exceeded; "
                            "goal cancellation requested"
                        )
                    if stack.processes and all(
                        rec.process.poll() is not None for rec in stack.processes
                    ):
                        raise RuntimeError("all stack processes exited before result")
                    time.sleep(0.02)
                for thread in monitor_threads:
                    thread.join(timeout=2.0)
                wrapped = result_future.result()
                result = wrapped.result
                payload = {
                    "success": bool(result.success),
                    "task_id": str(result.task_id),
                    "instruction_id": str(result.instruction_id),
                    "status": str(result.status),
                    "error_code": str(result.error_code),
                    "message": str(result.message),
                    "clarification_question": str(result.clarification_question),
                    "clarification": _parse_json(result.clarification_json),
                    "plan": _parse_json(result.plan_json),
                    "steps": _parse_json(result.steps_json, []),
                    "goal_verification": _parse_json(result.goal_verification_json),
                    "safety_outcome": _parse_json(result.safety_outcome_json),
                    "timing": _parse_json(result.timing_json),
                    "recovery_summary": _parse_json(result.recovery_summary_json),
                    "completed_steps": int(result.completed_steps),
                    "failed_steps": int(result.failed_steps),
                    "recovery_attempts": int(result.recovery_attempts),
                    "trace_id": str(result.trace_id),
                    "trace_path": str(result.trace_path),
                }
                return (
                    payload,
                    list(feedback_messages[feedback_index:]),
                    time.monotonic() - attempt_started,
                )

            result_payload: dict[str, Any] = {}
            result_feedback: list[Any] = []
            executions: list[dict[str, Any]] = []
            operator_recoveries: list[dict[str, Any]] = []
            # Operator-level recovery is bounded and used only for a nominal
            # pre-manipulation host-pause monitor latch. The executive itself
            # stops safely and never clears an e-stop.
            max_operator_recoveries = 4 if self.kind == "nominal" else 2
            for execution_index in range(max_operator_recoveries + 1):
                instruction_id = f"qual-{self.case_id}-{self.attempt}" + (
                    f"-exec{execution_index}" if execution_index else ""
                )
                result_payload, result_feedback, execution_wall = _send_goal_once(instruction_id)
                timing_counts = (
                    (result_payload.get("timing") or {}).get("counts", {})
                    if isinstance(result_payload.get("timing"), dict)
                    else {}
                )
                execution_record = {
                    "execution_index": execution_index,
                    "instruction_id": instruction_id,
                    "wall_seconds": round(execution_wall, 3),
                    "status": result_payload["status"],
                    "error_code": result_payload["error_code"],
                    "message": result_payload["message"],
                    "completed_steps": result_payload["completed_steps"],
                    "failed_steps": result_payload["failed_steps"],
                    "recovery_attempts": result_payload["recovery_attempts"],
                    "executed_skill_dispatches": int(
                        timing_counts.get("executed_skill_dispatches", 0) or 0
                    ),
                    "trace_id": result_payload["trace_id"],
                    "trace_path": result_payload["trace_path"],
                    "feedback": _feedback_summary(result_feedback),
                }
                executions.append(execution_record)
                if execution_index >= max_operator_recoveries:
                    break
                message_lower = str(result_payload.get("message", "")).lower()
                host_pause_marker = any(
                    token in message_lower
                    for token in (
                        "joint_state_stale",
                        "joint state age",
                        "clock_stall",
                        "clock_stale",
                        "clock age",
                    )
                )
                skill_state = stack.call_skill_state()
                holding_label = str(
                    skill_state.get("state")
                    or (
                        (result_payload.get("safety_outcome") or {})
                        .get("holding_state", {})
                        .get("state", "")
                    )
                    or ""
                ).upper()
                holding_safe = bool(
                    not bool(skill_state.get("busy", True))
                    and bool(skill_state.get("available", False))
                    and holding_label in ("EMPTY", "RELEASED", "LOST")
                )
                safety_terminal = bool(
                    result_payload["status"] == "ESTOPPED"
                    or (
                        result_payload["status"] == "FAILED"
                        and result_payload["error_code"] == "SAFETY_NOT_NOMINAL"
                    )
                )
                plan_fault_logged = False
                plan_events_probe = run_dir / "plan_server_events.jsonl"
                if plan_events_probe.is_file():
                    try:
                        plan_fault_logged = "eval_fault_triggered" in plan_events_probe.read_text(
                            encoding="utf-8"
                        )
                    except OSError:
                        plan_fault_logged = False
                fault_events_present = bool(
                    self.injection_events
                    or FaultInjectionRecorder.load(recorder_path)
                    or plan_fault_logged
                )
                operator_retry_allowed = bool(
                    self.kind == "nominal"
                    or not fault_events_present
                    or bool(self.case.get("setup"))
                )
                retryable = bool(
                    operator_retry_allowed
                    and safety_terminal
                    and int(result_payload["completed_steps"]) == 0
                    and host_pause_marker
                    and holding_safe
                    and float(stack.latest_joint_velocity_max) <= 0.05
                )
                if not retryable:
                    break
                reset_record = stack.operator_explicit_safety_reset(
                    reason=(
                        "pre-completion host-pause monitor latch; explicit operator reset "
                        "after executive stopped safely with holding state verified and "
                        "task velocity bounded (never auto-cleared by executive)"
                    )
                )
                operator_recoveries.append(
                    {
                        "failed_execution": execution_record,
                        "skill_state_before_reset": skill_state,
                        "reset": reset_record,
                    }
                )
                if not bool(reset_record.get("success")):
                    break
            result_wall = time.monotonic() - started
            sampler_summary = stack.sampler_stop()
            _resource_samples_to_jsonl(stack)
            record["sampler"] = (
                {**sampler_summary, "sample_log": str(run_dir / "resource_samples.jsonl")}
                if sampler_summary
                else {}
            )
            record["wall_seconds"] = round(result_wall, 3)
            record["result"] = result_payload
            record["feedback"] = _feedback_summary(result_feedback)
            record["executions"] = executions
            record["operator_recoveries"] = operator_recoveries
            if operator_recoveries:
                record["operator_recovery_note"] = (
                    "Explicit operator /safety/reset recoveries after pre-manipulation "
                    "host-pause safety-monitor latches (bounded; safety events disclosed); "
                    "each failed execution trace is preserved; the executive stopped safely "
                    "and never auto-cleared an e-stop."
                )
            record["skill_feedback_phases"] = list(stack.skill_phases)
            record["status"] = result_payload["status"]
            record["trace_path"] = result_payload["trace_path"]
            if goal_holder.get("cancel_request_monotonic") is not None:
                cancel_end = time.monotonic()
                record["cancellation_measurements"] = {
                    "cancel_goal_ack_wall_s": round(float(goal_holder.get("cancel_ack_s", 0.0)), 4),
                    "cancel_request_to_result_wall_s": round(
                        max(0.0, cancel_end - goal_holder["cancel_request_monotonic"]), 4
                    ),
                    "max_joint_velocity_after_cancel_rad_s": (
                        round(stack.max_joint_velocity_after_cancel, 4)
                        if stack.max_joint_velocity_after_cancel is not None
                        else None
                    ),
                    "note": (
                        "action cancellation acknowledgement is measured separately from "
                        "end-to-end cancellation result and joint-velocity observation"
                    ),
                }
            # Plan-server boundary triggers run in a separate process; import
            # their trigger log into this case's evaluator metadata record.
            plan_events_path = run_dir / "plan_server_events.jsonl"
            if plan_events_path.is_file():
                for line in plan_events_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        plan_event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if plan_event.get("event") != "eval_fault_triggered":
                        continue
                    if not bool(plan_event.get("success", False)):
                        continue
                    spec = FaultInjectionSpec(
                        injection_type=self.case_id,
                        trigger=trigger,
                        episode_id=run_dir.name,
                        expected_recovery=EXPECTED_RECOVERY_PATHS.get(self.case_id, ""),
                        enabled=True,
                    )
                    self.injection_events.append(
                        self.recorder.record_trigger(
                            spec,
                            trigger_condition="plan_response_boundary_fault_service",
                            details={
                                "mechanism": (
                                    record.get("injection", {}).get("trigger_details") or {}
                                ),
                                "plan_server_response": plan_event,
                            },
                        )
                    )
            # Injection metadata.
            injection_records = FaultInjectionRecorder.load(recorder_path)
            record["injection"]["records"] = injection_records
            record["injection"]["recorded"] = bool(injection_records or self.injection_events)
            record["injection"]["triggered"] = bool(
                injection_records and any(item.get("injected") for item in injection_records)
            )
            # Evaluation.
            passed, notes = _evaluate_case(self.kind, self.case_id, self.case, record)
            record["passed"] = bool(passed)
            record["evaluation"] = notes
            record["status_final"] = result_payload["status"]
            if not passed:
                record["failure_notes"].extend(notes.get("failure_notes", []))
            # Preserve logs summary tails.
            record["logs"] = {
                rec.name: {
                    "path": str(rec.log_path),
                    "returncode": rec.process.poll(),
                    "tail": stack.log_tail(rec.log_path, 1200),
                }
                for rec in stack.processes + stack.extra_processes
            }
            # Outcome metadata appended as a second evaluator line.
            if self.injection_events or injection_records:
                try:
                    first_trigger = (
                        self.injection_events[0] if self.injection_events else injection_records[0]
                    )
                    outcome_text = (
                        f"{result_payload['status']}:{result_payload['error_code']}"
                        f":success={result_payload['success']}"
                    )
                    self.recorder.record_outcome(
                        first_trigger,
                        outcome_text,
                        details={
                            "passed": bool(passed),
                            "recovery_attempts": result_payload["recovery_attempts"],
                            "completed_steps": result_payload["completed_steps"],
                        },
                    )
                    record["injection"]["records"] = FaultInjectionRecorder.load(recorder_path)
                except Exception:  # noqa: BLE001
                    pass
        except Exception as exc:  # noqa: BLE001
            record["status"] = "ERROR"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["traceback"] = traceback.format_exc()[-4000:]
            record["failure_notes"].append(record["error"])
            record["passed"] = False
        finally:
            if stack is not None:
                try:
                    record["sampler_final"] = stack.sampler_stop()
                    if stack.resource_samples:
                        _resource_samples_to_jsonl(stack)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    stack.stop()
                except Exception:  # noqa: BLE001
                    pass
                record["logs_final"] = {
                    rec.name: str(rec.log_path) for rec in stack.processes + stack.extra_processes
                }
            if self.kind == "nominal":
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
            record["wall_seconds_total"] = round(time.monotonic() - started, 3)
            _write_json(self.attempts_dir / f"attempt_{self.attempt}.json", record)
            _write_json(self.case_dir / "record.json", record)
        return record


def _evaluate_case(
    kind: str, case_id: str, case: dict[str, Any], record: dict[str, Any]
) -> tuple[bool, dict[str, Any]]:
    result = record.get("result") or {}
    notes: dict[str, Any] = {"failure_notes": []}
    if not result:
        notes["failure_notes"].append("no structured execution result recorded")
        return False, notes
    status = str(result.get("status", ""))
    goal = result.get("goal_verification") or {}
    recovery_summary = result.get("recovery_summary") or {}
    recovery_actions = [
        str(item.get("action", ""))
        for item in recovery_summary.get("records", [])
        if isinstance(item, dict)
    ]
    timing = result.get("timing") or {}
    notes.update(
        {
            "status": status,
            "error_code": result.get("error_code", ""),
            "goal_verification_status": goal.get("status", ""),
            "recovery_actions": recovery_actions,
            "completed_steps": result.get("completed_steps", 0),
            "recovery_attempts": result.get("recovery_attempts", 0),
            "trace_path": result.get("trace_path", ""),
        }
    )
    if timing.get("counts", {}).get("completed_steps") is not None:
        notes["timing_counts"] = timing.get("counts")
    if status in ("TIMEOUT", "ERROR"):
        notes["failure_notes"].append(f"unexpected terminal status {status}")
        return False, notes
    if kind == "nominal":
        if status != "SUCCESS" or not bool(result.get("success")):
            notes["failure_notes"].append(
                f"nominal case did not succeed: {status}: {result.get('error_code')} "
                f"{result.get('message')}"
            )
            return False, notes
        if goal.get("status") != "VERIFIED" or not bool(goal.get("verified")):
            notes["failure_notes"].append(
                f"goal verification not verified: {goal.get('status')} {goal.get('message')}"
            )
            return False, notes
        if int(result.get("completed_steps", 0)) < 2:
            notes["failure_notes"].append("nominal plan did not complete both steps")
            return False, notes
        return True, notes
    # Fault cases.
    injection = record.get("injection") or {}
    injection_triggered = bool(injection.get("recorded")) or any(
        item.get("injected") for item in injection.get("records", [])
    )
    if not injection_triggered and case_id not in ("user_cancellation", "unreachable_grasp"):
        notes["failure_notes"].append("fault injection trigger was not recorded")
        return False, notes
    trace_present = bool(result.get("trace_path")) and Path(str(result["trace_path"])).is_dir()
    if not trace_present:
        notes["failure_notes"].append("execution trace directory missing")
        return False, notes
    notes["injection_triggered"] = injection_triggered
    # Scenario-specific expectations: recoverable scenarios should succeed or end
    # in an explicit safe failure with recovery/terminal evidence; safety-critical
    # and cancellation scenarios must stop explicitly.
    if case_id == "temporary_perception_failure":
        if status != "SUCCESS":
            notes["failure_notes"].append(f"expected recovery success, got {status}")
            return False, notes
        return True, notes
    if case_id == "invalid_llm_plan":
        if status != "SUCCESS":
            notes["failure_notes"].append(f"expected bounded re-plan success, got {status}")
            return False, notes
        # Ensure corrupted plan never reached skill execution: trace must contain
        # plan_rejected event and skills must still be the valid pick/place pair.
        events = _load_trace_events(str(result.get("trace_path", "")))
        if not any(event.get("event_type") == "plan_rejected" for event in events):
            notes["failure_notes"].append("trace does not show deterministic plan rejection")
            return False, notes
        return True, notes
    if case_id == "user_cancellation":
        if status != "CANCELLED":
            notes["failure_notes"].append(f"expected CANCELLED, got {status}")
            return False, notes
        if not record.get("cancellation_measurements"):
            notes["failure_notes"].append("missing cancellation measurements")
            return False, notes
        return True, notes
    if case_id == "unexpected_collision":
        if status not in ("FAILED", "ESTOPPED"):
            notes["failure_notes"].append(f"expected safety-terminated failure, got {status}")
            return False, notes
        if not (
            "SAFETY" in str(result.get("error_code", ""))
            or status == "ESTOPPED"
            or str(result.get("error_code", "")) in ("COLLISION_EVENT",)
        ):
            notes["failure_notes"].append(
                f"unexpected collision error code {result.get('error_code')}"
            )
            return False, notes
        safety = result.get("safety_outcome") or {}
        if safety.get("estop_auto_cleared", False):
            notes["failure_notes"].append("estop must never auto-clear")
            return False, notes
        return True, notes
    if case_id == "unreachable_grasp":
        if status not in ("INFEASIBLE", "FAILED") or not str(
            result.get("error_code", "")
        ).startswith(("OBJECT_UNREACHABLE", "PRECONDITION_FAILED", "UNREACHABLE", "INVALID_PLAN")):
            notes["failure_notes"].append(
                f"expected explicit unreachable failure, got {status}:{result.get('error_code')}"
            )
            return False, notes
        return True, notes
    if case_id == "occlusion":
        if status not in ("PERCEPTION_NEEDED", "NEEDS_CLARIFICATION", "FAILED", "SUCCESS"):
            notes["failure_notes"].append(f"unexpected occlusion outcome {status}")
            return False, notes
        return True, notes
    # Other recoverable/fault scenarios: accept verified success or explicit
    # safe failure after the intended failure/recovery evidence exists.
    if status == "SUCCESS" and bool(result.get("success")) and goal.get("status") == "VERIFIED":
        if (
            case_id
            in (
                "grasp_failure",
                "grasp_slip",
                "object_displacement",
                "stale_scene",
                "obstructed_motion",
            )
            and not recovery_actions
        ):
            notes["failure_notes"].append(
                "task succeeded without observed recovery action after injected fault"
            )
            return False, notes
        return True, notes
    if status in ("FAILED", "INFEASIBLE", "PERCEPTION_NEEDED", "SCENE_CHANGED"):
        # Explicit safe failure is acceptable for fault scenarios.
        return True, notes
    notes["failure_notes"].append(
        f"fault scenario ended in unexpected status {status}:{result.get('error_code')}"
    )
    return False, notes


def _load_trace_events(trace_path: str) -> list[dict[str, Any]]:
    path = Path(trace_path) / "events.jsonl"
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def summarize_cases(output_root: Path) -> dict[str, Any]:
    cases_dir = output_root / "cases"
    summary: dict[str, Any] = {"cases": {}, "passed": [], "failed": [], "not_run": []}
    all_ids = list(NOMINAL_CASES) + list(FAULT_CASES)
    for case_id in all_ids:
        record_path = cases_dir / case_id / "record.json"
        if not record_path.is_file():
            summary["not_run"].append(case_id)
            continue
        record = _read_json(record_path)
        entry = {
            "status": record.get("status"),
            "passed": bool(record.get("passed")),
            "attempt": record.get("attempt"),
            "wall_seconds": record.get("wall_seconds"),
            "error_code": (record.get("result") or {}).get("error_code", ""),
            "goal_verification": ((record.get("result") or {}).get("goal_verification") or {}).get(
                "status", ""
            ),
            "recovery_actions": [
                item.get("action")
                for item in ((record.get("result") or {}).get("recovery_summary") or {}).get(
                    "records", []
                )
                if isinstance(item, dict)
            ],
            "record_path": str(record_path),
        }
        summary["cases"][case_id] = entry
        (summary["passed"] if entry["passed"] else summary["failed"]).append(case_id)
    summary["counts"] = {
        "total": len(all_ids),
        "passed": len(summary["passed"]),
        "failed": len(summary["failed"]),
        "not_run": len(summary["not_run"]),
    }
    _write_json(output_root / "summary.json", summary)
    return summary


def run_nominal_case(
    case_id: str,
    *,
    output_root: Path = ARTIFACTS,
    ros_domain_id: int = 84,
) -> dict[str, Any]:
    if case_id not in NOMINAL_CASES:
        raise SystemExit(f"unknown nominal case {case_id!r}; available: {list(NOMINAL_CASES)}")
    case = dict(NOMINAL_CASES[case_id])
    case["ros_domain_id"] = ros_domain_id
    runner = CaseRunner(case_id=case_id, kind="nominal", case=case, output_root=output_root)
    record = runner.run()
    summarize_cases(output_root)
    return record


def run_fault_case(
    case_id: str,
    *,
    output_root: Path = ARTIFACTS,
    ros_domain_id: int = 84,
) -> dict[str, Any]:
    if case_id not in FAULT_CASES:
        raise SystemExit(f"unknown fault case {case_id!r}; available: {list(FAULT_CASES)}")
    case = dict(FAULT_CASES[case_id])
    case["ros_domain_id"] = ros_domain_id
    runner = CaseRunner(case_id=case_id, kind="fault", case=case, output_root=output_root)
    record = runner.run()
    summarize_cases(output_root)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight")
    subparsers.add_parser("list-cases")
    subparsers.add_parser("summarize")
    for name in ("nominal", "fault"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--case", required=True)
        sub.add_argument("--output-root", default=str(ARTIFACTS))
        sub.add_argument("--ros-domain-id", type=int, default=84)
    plan_parser = subparsers.add_parser("plan-server")
    plan_parser.add_argument("--action-name", default="/planner/plan_task")
    plan_parser.add_argument("--eval-service", default="/sim_eval/inject_fault")
    plan_parser.add_argument("--trigger-fault-type", default="")
    plan_parser.add_argument("--trigger-object-id", default="")
    plan_parser.add_argument("--trigger-position", default="")
    plan_parser.add_argument("--trigger-orientation", default="")
    plan_parser.add_argument("--trigger-duration-s", type=float, default=0.0)
    plan_parser.add_argument("--log-path", default="")
    args, _unknown = parser.parse_known_args(argv)
    if args.command == "preflight":
        print(json.dumps(preflight(), indent=2, sort_keys=True))
        return 0
    if args.command == "list-cases":
        print(
            json.dumps(
                {
                    "nominal_cases": NOMINAL_CASES,
                    "fault_cases": FAULT_CASES,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "summarize":
        print(json.dumps(summarize_cases(ARTIFACTS), indent=2, sort_keys=True))
        return 0
    if args.command == "nominal":
        record = run_nominal_case(
            args.case,
            output_root=Path(args.output_root),
            ros_domain_id=int(args.ros_domain_id),
        )
        print(
            json.dumps(
                {
                    "case_id": record["case_id"],
                    "status": record["status"],
                    "passed": record["passed"],
                    "wall_seconds": record.get("wall_seconds"),
                    "error": record.get("error"),
                    "result": {
                        key: (record.get("result") or {}).get(key)
                        for key in ("status", "error_code", "message", "completed_steps")
                    },
                    "evaluation": record.get("evaluation"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if record.get("passed") else 1
    if args.command == "fault":
        record = run_fault_case(
            args.case,
            output_root=Path(args.output_root),
            ros_domain_id=int(args.ros_domain_id),
        )
        print(
            json.dumps(
                {
                    "case_id": record["case_id"],
                    "status": record["status"],
                    "passed": record["passed"],
                    "wall_seconds": record.get("wall_seconds"),
                    "error": record.get("error"),
                    "result": {
                        key: (record.get("result") or {}).get(key)
                        for key in ("status", "error_code", "message", "completed_steps")
                    },
                    "evaluation": record.get("evaluation"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if record.get("passed") else 1
    if args.command == "plan-server":
        original = list(argv) if argv is not None else sys.argv[1:]
        if "plan-server" in original:
            original = original[original.index("plan-server") + 1 :]
        return plan_server_main(original)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
