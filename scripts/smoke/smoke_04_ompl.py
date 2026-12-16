#!/usr/bin/env python3
"""Smoke Test 4: OMPL RRT-Connect planning in 7-D joint space with an obstacle region."""

from __future__ import annotations

import json
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
from ompl import base as ob  # noqa: E402
from ompl import geometric as og  # noqa: E402

from smoke_common import peak_rss_mib, write_result  # noqa: E402

OUT_DIR = REPO_ROOT / "artifacts/task_1/ompl"
COMMAND = "source scripts/env.sh && python3 scripts/smoke/smoke_04_ompl.py"

# Verified joint bounds (rad) of the Menagerie Franka Panda arm joints joint1..joint7.
JOINT_LOW = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
JOINT_HIGH = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]
START = [0.0, -0.5, 0.0, -2.0, 0.0, 2.0, 0.8]
GOAL = [1.0, 0.5, 0.5, -1.5, 0.5, 1.5, -0.5]
# Deliberate invalid region between start and goal to exercise the state-validity checker.
OBSTACLE_LOW = [0.25, -0.25, -0.25, -2.0, -0.25, 1.25, 0.0]
OBSTACLE_HIGH = [0.75, 0.25, 0.25, -1.7, 0.25, 1.75, 0.5]


def in_obstacle(values: list[float]) -> bool:
    return all(
        low <= value <= high
        for value, low, high in zip(values, OBSTACLE_LOW, OBSTACLE_HIGH, strict=True)
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()
    result = {
        "smoke_test": "smoke_04_ompl",
        "dependency": "OMPL official Python wheel (RRT-Connect)",
        "dependency_version": f"ompl {metadata.version('ompl')}",
        "command": COMMAND,
        "device_backend": "CPU",
        "expected_behavior": (
            "Plan a collision-free 7-DOF joint-space path with OMPL RRT-Connect between distinct "
            "start and goal states, respecting joint bounds and avoiding a simple invalid region."
        ),
        "observed_behavior": "",
        "runtime_sec": None,
        "memory": {},
        "status": "FAIL",
        "errors": [],
        "evidence": ["artifacts/task_1/ompl/result.json"],
        "measurements": {},
    }
    try:
        bounds = ob.RealVectorBounds(7)
        for index, (low, high) in enumerate(zip(JOINT_LOW, JOINT_HIGH, strict=True)):
            bounds.setLow(index, low)
            bounds.setHigh(index, high)
        space = ob.RealVectorStateSpace(7)
        space.setBounds(bounds)
        space.setup()

        start_state = space.allocState()
        space.copyFromReals(start_state, START)
        goal_state = space.allocState()
        space.copyFromReals(goal_state, GOAL)

        validation_stats = {"total_calls": 0, "invalid_calls": 0, "obstacle_rejections": 0}

        def is_valid(state) -> bool:
            validation_stats["total_calls"] += 1
            values = space.copyToReals(state)
            within = all(
                low <= value <= high
                for value, low, high in zip(values, JOINT_LOW, JOINT_HIGH, strict=True)
            )
            if not within:
                validation_stats["invalid_calls"] += 1
                return False
            if in_obstacle(values):
                validation_stats["invalid_calls"] += 1
                validation_stats["obstacle_rejections"] += 1
                return False
            return True

        assert is_valid(start_state), "start state must be valid"
        assert is_valid(goal_state), "goal state must be valid"
        midpoint = [(a + b) / 2.0 for a, b in zip(START, GOAL, strict=True)]
        assert in_obstacle(midpoint), (
            "synthetic invalid region must contain the start-goal midpoint"
        )
        # Explicitly confirm the invalid region is rejected by the checker.
        invalid_state = space.allocState()
        space.copyFromReals(invalid_state, midpoint)
        assert not is_valid(invalid_state), "state validity checker failed to reject obstacle state"

        setup = og.SimpleSetup(space)
        setup.setStateValidityChecker(is_valid)
        setup.setStartAndGoalStates(start_state, goal_state)
        planner = og.RRTConnect(setup.getSpaceInformation())
        planner.setRange(0.5)
        setup.setPlanner(planner)
        setup.setup()

        t0 = time.perf_counter()
        solve_status = setup.solve(2.0)
        planning_sec = time.perf_counter() - t0
        has_solution = bool(setup.haveSolutionPath())
        assert has_solution, f"OMPL failed to find a solution: {solve_status}"

        solution_path = setup.getSolutionPath()
        state_count = int(solution_path.getStateCount())
        path_length = float(solution_path.length())
        waypoints = []
        all_valid = True
        within_bounds = True
        for index in range(state_count):
            values = [float(v) for v in space.copyToReals(solution_path.getState(index))]
            waypoints.append(values)
            all_valid = all_valid and is_valid(solution_path.getState(index))
            within_bounds = within_bounds and all(
                low - 1e-9 <= value <= high + 1e-9
                for value, low, high in zip(values, JOINT_LOW, JOINT_HIGH, strict=True)
            )
        start_match = bool(np.allclose(waypoints[0], START, atol=1e-6))
        goal_match = bool(np.allclose(waypoints[-1], GOAL, atol=1e-6))
        no_obstacle_states = all(not in_obstacle(values) for values in waypoints)
        # Verify interpolated segments as well as waypoints stay outside the invalid region.
        segment_samples_checked = 0
        segment_invalid_samples = 0
        for first, second in zip(waypoints[:-1], waypoints[1:], strict=True):
            for alpha in np.linspace(0.0, 1.0, 21):
                interpolated = [
                    (1.0 - alpha) * a + alpha * b for a, b in zip(first, second, strict=True)
                ]
                sample_state = space.allocState()
                space.copyFromReals(sample_state, interpolated)
                segment_samples_checked += 1
                if not is_valid(sample_state):
                    segment_invalid_samples += 1
        assert all_valid, "solution path contains invalid states"
        assert within_bounds, "solution path leaves joint bounds"
        assert start_match and goal_match, "solution path endpoints do not match start/goal"
        assert no_obstacle_states, "solution path enters the invalid obstacle region"
        assert segment_invalid_samples == 0, (
            f"solution path interpolation enters the invalid region ({segment_invalid_samples} samples)"
        )
        assert validation_stats["obstacle_rejections"] >= 1, "validity checker was not exercised"

        path_data = {
            "planner": "RRTConnect",
            "planner_range": 0.5,
            "dimension": 7,
            "timeout_s": 2.0,
            "solve_status": str(solve_status),
            "solve_status_type": type(solve_status).__name__,
            "planning_runtime_sec": round(planning_sec, 6),
            "state_count": state_count,
            "path_length": path_length,
            "all_states_valid": all_valid,
            "within_joint_bounds": within_bounds,
            "start_match": start_match,
            "goal_match": goal_match,
            "obstacle_region": {"low": OBSTACLE_LOW, "high": OBSTACLE_HIGH},
            "segment_samples_checked": segment_samples_checked,
            "segment_invalid_samples": segment_invalid_samples,
            "start": START,
            "goal": GOAL,
            "joint_low": JOINT_LOW,
            "joint_high": JOINT_HIGH,
            "validation_stats": validation_stats,
            "waypoints": waypoints,
            "ompl_version": metadata.version("ompl"),
            "note": "OMPL 2.0.3 nanobind bindings may print shutdown leak diagnostics; planning exits 0.",
        }
        (OUT_DIR / "path.json").write_text(json.dumps(path_data, indent=2) + "\n", encoding="utf-8")
        result["evidence"].append("artifacts/task_1/ompl/path.json")
        result["measurements"] = {
            "planning_runtime_sec": round(planning_sec, 6),
            "state_count": state_count,
            "path_length": path_length,
            "validity_checker_calls": validation_stats["total_calls"],
            "obstacle_rejections": validation_stats["obstacle_rejections"],
            "all_states_valid": all_valid,
            "segment_samples_checked": segment_samples_checked,
            "segment_invalid_samples": segment_invalid_samples,
        }
        result["memory"] = {"peak_rss_mib": peak_rss_mib()}
        result["status"] = "PASS"
        result["observed_behavior"] = (
            f"OMPL RRT-Connect found a valid 7-DOF path with {state_count} states in "
            f"{planning_sec * 1000:.2f} ms; all states are inside bounds and outside the obstacle "
            f"region; validity checker rejected {validation_stats['obstacle_rejections']} obstacle samples."
        )
    except Exception as exc:  # noqa: BLE001
        result["status"] = "FAIL"
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["errors"].append(traceback.format_exc()[-2000:])
        result["observed_behavior"] = f"FAIL: {type(exc).__name__}: {exc}"
    finally:
        result["runtime_sec"] = round(time.perf_counter() - start_time, 3)
        result["memory"].setdefault("peak_rss_mib", peak_rss_mib())
        write_result(OUT_DIR / "result.json", result)
        print(
            json.dumps(
                {
                    "smoke_test": result["smoke_test"],
                    "status": result["status"],
                    "runtime_sec": result["runtime_sec"],
                }
            )
        )
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
